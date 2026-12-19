"""CUDA entry points for hybrid block sparse (HiBNM) weights on Ampere (SM8x) and Hopper (SM90)."""

import os
from typing import Optional

import torch

from .format import HybridBlockSparseWeight


def _validate_grouped_inputs(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    grouped_index: torch.Tensor,
    expected_a_dim: int,
) -> tuple[int, int, int]:
    if not isinstance(packed_weight, HybridBlockSparseWeight):
        raise TypeError("packed_weight must be a HybridBlockSparseWeight")
    if len(packed_weight.original_shape) != 3:
        raise ValueError("grouped GEMM requires packed weight shape [E, N, K]")
    if packed_weight.layout.block_h != 64 or packed_weight.layout.block_w != 64:
        raise ValueError("grouped GEMM currently requires block_h=block_w=64")
    if a.dim() != expected_a_dim:
        raise ValueError(
            f"activation must be {expected_a_dim}D, got shape {tuple(a.shape)}"
        )
    if a.dtype != torch.bfloat16:
        raise TypeError("activation must have dtype torch.bfloat16")
    if not a.is_cuda or not a.is_contiguous():
        raise ValueError("activation must be a contiguous CUDA tensor")

    experts, n, k = packed_weight.original_shape
    if a.shape[-1] != k:
        raise ValueError(f"activation K ({a.shape[-1]}) must match weight K ({k})")
    if grouped_index.shape != (experts,):
        raise ValueError(
            f"grouped index must have shape {(experts,)}, got {tuple(grouped_index.shape)}"
        )
    if grouped_index.dtype != torch.int32:
        raise TypeError("grouped index must have dtype torch.int32")
    if grouped_index.device != a.device or not grouped_index.is_contiguous():
        raise ValueError("grouped index must be contiguous on the activation device")

    packed_tensors = (
        packed_weight.block_selector,
        packed_weight.dense_values,
        packed_weight.sparse_values,
        packed_weight.sparse_metadata,
    )
    if packed_weight.dense_values.dtype != torch.bfloat16:
        raise TypeError("packed weight values must have dtype torch.bfloat16")
    if any(tensor.device != a.device for tensor in packed_tensors):
        raise ValueError("all packed tensors must be on the activation device")
    if any(not tensor.is_contiguous() for tensor in packed_tensors):
        raise ValueError("all packed tensors must be contiguous")
    return experts, n, k


def _prepare_out(
    shape: tuple[int, ...], a: torch.Tensor, out: Optional[torch.Tensor]
) -> torch.Tensor:
    if out is None:
        return torch.empty(shape, dtype=torch.bfloat16, device=a.device)
    if out.shape != shape or out.dtype != torch.bfloat16 or out.device != a.device or not out.is_contiguous():
        raise ValueError(f"out must be contiguous CUDA BF16 with shape {shape}")
    return out


def _require_hardware_metadata(
    a: torch.Tensor, packed_weight: HybridBlockSparseWeight
) -> torch.Tensor:
    metadata = packed_weight.hardware_metadata
    if metadata is None:
        raise ValueError("packed_weight does not contain lane-ready hardware metadata")
    if metadata.dtype != torch.int32 or metadata.device != a.device or not metadata.is_contiguous():
        raise ValueError("hardware_metadata must be contiguous CUDA int32 on activation device")
    return metadata


# ---------------------------------------------------------------------------
# Ampere (SM80/SM86/SM89) cp.async + multi-stage pipeline entrypoints
# ---------------------------------------------------------------------------

_SM80_DENSE_2D_BEST_CONFIGS = {
    (8, 4096, 12288): (32, 64, 2, 6),
    (8, 4096, 14336): (32, 64, 2, 6),
    (8, 5120, 13824): (32, 64, 2, 5),
    (8, 24576, 4096): (32, 64, 2, 1),
    (8, 27648, 5120): (32, 64, 2, 1),
    (8, 28672, 4096): (32, 64, 2, 1),
    (16, 4096, 12288): (32, 64, 2, 6),
    (16, 4096, 14336): (32, 64, 2, 6),
    (16, 5120, 13824): (32, 64, 2, 5),
    (16, 8192, 28672): (32, 64, 3, 3),
    (16, 24576, 4096): (32, 64, 3, 1),
    (16, 27648, 5120): (32, 64, 3, 1),
    (16, 28672, 4096): (32, 64, 3, 1),
    (16, 57344, 8192): (32, 64, 3, 1),
    (32, 4096, 12288): (32, 64, 3, 6),
    (32, 4096, 14336): (32, 64, 3, 6),
    (32, 5120, 13824): (32, 64, 3, 5),
    (32, 8192, 28672): (32, 64, 3, 3),
    (32, 24576, 4096): (32, 64, 3, 1),
    (32, 27648, 5120): (32, 64, 3, 1),
    (32, 28672, 4096): (32, 64, 3, 1),
    (32, 57344, 8192): (32, 64, 3, 1),
    (64, 4096, 12288): (64, 128, 3, 3),
    (64, 4096, 14336): (64, 64, 3, 5),
    (64, 5120, 13824): (64, 64, 3, 4),
    (64, 8192, 28672): (64, 128, 3, 3),
    (64, 24576, 4096): (64, 128, 3, 1),
    (64, 27648, 5120): (64, 128, 3, 1),
    (64, 28672, 4096): (64, 128, 3, 1),
    (64, 57344, 8192): (64, 64, 3, 1),
    (128, 4096, 12288): (128, 128, 3, 3),
    (128, 4096, 14336): (128, 128, 3, 3),
    (128, 5120, 13824): (128, 128, 3, 2),
    (128, 8192, 28672): (128, 128, 3, 3),
    (128, 24576, 4096): (128, 128, 3, 1),
    (128, 27648, 5120): (128, 128, 3, 1),
    (128, 28672, 4096): (128, 128, 3, 1),
    (128, 57344, 8192): (128, 128, 3, 1),
    (256, 4096, 12288): (256, 128, 3, 3),
    (256, 4096, 14336): (256, 128, 3, 3),
    (256, 5120, 13824): (256, 128, 3, 5),
    (256, 8192, 28672): (256, 128, 3, 5),
    (256, 24576, 4096): (256, 128, 3, 1),
    (256, 27648, 5120): (256, 128, 3, 1),
    (256, 28672, 4096): (256, 128, 3, 1),
    (256, 57344, 8192): (256, 128, 3, 1),
    (512, 4096, 12288): (256, 128, 3, 3),
    (512, 4096, 14336): (256, 128, 3, 3),
    (512, 5120, 13824): (256, 128, 3, 4),
    (512, 8192, 28672): (256, 128, 3, 4),
    (512, 24576, 4096): (256, 128, 3, 1),
    (512, 27648, 5120): (256, 128, 3, 1),
    (512, 28672, 4096): (256, 128, 3, 1),
    (512, 57344, 8192): (256, 128, 3, 1),
    (1024, 4096, 12288): (192, 128, 3, 1),
    (1024, 4096, 14336): (256, 128, 3, 4),
    (1024, 5120, 13824): (256, 128, 3, 2),
    (1024, 8192, 28672): (256, 128, 3, 2),
    (1024, 24576, 4096): (256, 128, 3, 1),
    (1024, 27648, 5120): (256, 128, 3, 1),
    (1024, 28672, 4096): (256, 128, 3, 1),
    (1024, 57344, 8192): (256, 128, 3, 1),
    (2048, 4096, 12288): (256, 128, 3, 2),
    (2048, 4096, 14336): (256, 128, 3, 2),
    (2048, 5120, 13824): (256, 128, 3, 1),
    (2048, 8192, 28672): (256, 128, 3, 1),
    (2048, 24576, 4096): (256, 128, 3, 1),
    (2048, 27648, 5120): (256, 128, 3, 1),
    (2048, 28672, 4096): (256, 128, 3, 1),
    (2048, 57344, 8192): (256, 128, 3, 1),
    (4096, 2048, 2816): (256, 128, 3, 1),
    (4096, 2048, 5632): (128, 128, 3, 1),
    (4096, 4096, 12288): (256, 128, 3, 1),
    (4096, 4096, 14336): (256, 128, 3, 1),
    (4096, 5120, 13824): (256, 128, 3, 1),
    (4096, 5632, 2048): (256, 128, 3, 1),
    (4096, 8192, 28672): (256, 128, 3, 1),
    (4096, 11264, 2048): (256, 128, 3, 1),
    (4096, 24576, 4096): (256, 128, 3, 1),
    (4096, 27648, 5120): (256, 128, 3, 1),
    (4096, 28672, 4096): (256, 128, 3, 1),
    (4096, 57344, 8192): (256, 128, 3, 1),
    (8192, 2048, 2816): (256, 128, 3, 1),
    (8192, 2048, 5632): (256, 128, 3, 1),
    (8192, 4096, 12288): (256, 128, 3, 1),
    (8192, 5632, 2048): (256, 128, 3, 1),
    (8192, 11264, 2048): (256, 128, 3, 1),
    (8192, 24576, 4096): (256, 128, 3, 1),
    (16384, 2048, 2816): (256, 128, 3, 1),
    (16384, 2048, 5632): (256, 128, 3, 1),
    (16384, 4096, 12288): (256, 128, 3, 1),
    (16384, 5632, 2048): (256, 128, 3, 1),
    (16384, 11264, 2048): (256, 128, 3, 1),
    (16384, 24576, 4096): (256, 128, 3, 1),
}

_SM80_DENSE_2D_V6_CONFIGS = {
    (8, 4096, 5120): (64, 128, 3, 1, 0, 3, 8, True),
    (8, 5120, 2048): (64, 128, 3, 1, 0, 2, 8, True),
    (8, 5120, 25600): (64, 128, 3, 1, 0, 3, 8, True),
    (8, 13824, 5120): (64, 128, 3, 0, 108, 0, 8, True),
    (8, 24576, 4096): (64, 128, 3, 0, 192, 0, 8, True),
    (8, 27648, 5120): (64, 128, 3, 0, 216, 0, 8, True),
    (8, 28672, 4096): (64, 128, 3, 0, 224, 0, 8, True),
    (8, 51200, 5120): (64, 128, 3, 0, 400, 0, 8, True),
    (16, 4096, 5120): (64, 128, 3, 1, 0, 3, 8, True),
    (16, 5120, 2048): (64, 128, 3, 1, 0, 2, 8, True),
    (16, 5120, 25600): (64, 128, 3, 1, 0, 3, 8, True),
    (16, 13824, 5120): (64, 128, 3, 0, 108, 0, 8, True),
    (16, 24576, 4096): (64, 128, 3, 0, 192, 0, 8, True),
    (16, 27648, 5120): (64, 128, 3, 0, 216, 0, 8, True),
    (16, 28672, 4096): (64, 128, 3, 0, 224, 0, 8, True),
    (16, 51200, 5120): (64, 128, 3, 0, 400, 0, 8, True),
    (32, 4096, 5120): (64, 128, 3, 1, 0, 3, 8, True),
    (32, 5120, 2048): (64, 128, 3, 1, 0, 2, 8, True),
    (32, 5120, 25600): (64, 128, 3, 1, 0, 3, 8, True),
    (32, 13824, 5120): (64, 128, 3, 0, 108, 0, 8, True),
    (32, 4096, 12288): (64, 128, 3, 1, 0, 3, 8, True),
    (32, 4096, 14336): (64, 128, 3, 1, 0, 3, 8, True),
    (32, 5120, 13824): (64, 128, 3, 1, 0, 3, 8, True),
    (32, 24576, 4096): (64, 128, 3, 0, 192, 0, 8, True),
    (32, 27648, 5120): (64, 128, 3, 0, 216, 0, 8, True),
    (32, 28672, 4096): (64, 128, 3, 0, 224, 0, 8, True),
    (32, 51200, 5120): (64, 128, 3, 0, 400, 0, 8, True),
    (64, 4096, 5120): (64, 128, 3, 1, 0, 3, 8, True),
    (64, 5120, 2048): (64, 128, 3, 1, 0, 2, 8, True),
    (64, 5120, 25600): (64, 128, 3, 1, 0, 3, 8, True),
    (64, 13824, 5120): (64, 128, 3, 0, 108, 0, 8, True),
    (64, 51200, 5120): (64, 128, 3, 0, 400, 0, 8, True),
    (64, 4096, 12288): (64, 128, 3, 1, 0, 3, 8, True),
    (64, 4096, 14336): (64, 128, 3, 1, 0, 3, 8, True),
    (64, 5120, 13824): (64, 128, 3, 1, 0, 3, 8, True),
    (64, 8192, 28672): (64, 128, 3, 1, 0, 3, 8, True),
    (64, 24576, 4096): (64, 128, 3, 0, 192, 0, 4, True),
    (64, 27648, 5120): (64, 128, 3, 0, 216, 0, 4, True),
    (64, 28672, 4096): (64, 128, 3, 0, 224, 0, 8, True),
    (64, 57344, 8192): (64, 128, 3, 0, 448, 0, 8, True),
    (128, 4096, 12288): (128, 128, 4, 1, 0, 3, 8, True),
    (128, 4096, 14336): (128, 128, 4, 1, 0, 3, 8, True),
    (128, 5120, 13824): (128, 128, 4, 1, 0, 2, 8, True),
    (128, 8192, 28672): (128, 256, 3, 1, 0, 3, 8, True),
    (128, 24576, 4096): (128, 256, 3, 0, 96, 0, 2, True),
    (128, 27648, 5120): (128, 256, 3, 0, 108, 0, 2, True),
    (128, 28672, 4096): (128, 128, 4, 2, 0, 108, 8, True),
    (128, 57344, 8192): (128, 256, 3, 2, 108, 108, 8, True),
    (256, 4096, 12288): (256, 128, 3, 0, 32, 0, 2, True),
    (256, 4096, 14336): (256, 128, 3, 0, 32, 0, 2, True),
    (256, 5120, 13824): (256, 128, 3, 0, 40, 0, 2, True),
    (256, 8192, 28672): (256, 128, 3, 0, 64, 0, 2, True),
    (256, 24576, 4096): (256, 128, 3, 0, 192, 0, 4, True),
    (256, 27648, 5120): (256, 128, 3, 0, 216, 0, 8, True),
    (256, 28672, 4096): (256, 128, 3, 0, 224, 0, 8, True),
    (256, 57344, 8192): (256, 128, 3, 0, 448, 0, 8, False),
    (512, 4096, 12288): (256, 128, 3, 0, 64, 0, 2, True),
    (512, 4096, 14336): (256, 128, 3, 0, 64, 0, 2, True),
    (512, 5120, 13824): (256, 128, 3, 0, 80, 0, 2, True),
    (512, 8192, 28672): (256, 128, 3, 0, 128, 0, 2, False),
    (512, 24576, 4096): (256, 128, 3, 0, 384, 0, 8, True),
    (512, 27648, 5120): (256, 128, 3, 0, 432, 0, 8, True),
    (512, 28672, 4096): (256, 128, 3, 0, 448, 0, 8, False),
    (512, 57344, 8192): (256, 128, 3, 0, 896, 0, 8, False),
    (1024, 4096, 12288): (128, 128, 4, 0, 256, 0, 2, False),
    (1024, 4096, 14336): (128, 128, 4, 0, 256, 0, 2, False),
    (1024, 5120, 13824): (128, 128, 4, 0, 320, 0, 2, False),
    (1024, 8192, 28672): (128, 256, 3, 0, 256, 0, 2, False),
    (1024, 24576, 4096): (128, 256, 3, 0, 768, 0, 8, False),
    (1024, 27648, 5120): (128, 256, 3, 0, 864, 0, 8, False),
    (1024, 28672, 4096): (128, 256, 3, 0, 896, 0, 8, False),
    (1024, 57344, 8192): (128, 256, 3, 0, 1792, 0, 8, False),
    (2048, 4096, 12288): (128, 256, 3, 0, 256, 0, 2, False),
    (2048, 4096, 14336): (128, 256, 3, 0, 256, 0, 2, False),
    (2048, 5120, 13824): (128, 256, 3, 0, 320, 0, 2, False),
    (2048, 8192, 28672): (128, 256, 3, 0, 512, 0, 2, False),
    (2048, 24576, 4096): (128, 256, 3, 0, 1536, 0, 8, False),
    (2048, 27648, 5120): (128, 256, 3, 0, 1728, 0, 8, False),
    (2048, 28672, 4096): (128, 256, 3, 0, 1792, 0, 8, False),
    (2048, 57344, 8192): (128, 256, 3, 0, 3584, 0, 8, False),
    (4096, 4096, 12288): (128, 256, 3, 0, 512, 0, 2, False),
    (4096, 4096, 14336): (128, 256, 3, 0, 512, 0, 2, False),
    (4096, 5120, 13824): (128, 256, 3, 0, 640, 0, 2, False),
    (4096, 8192, 28672): (128, 256, 3, 0, 1024, 0, 2, False),
    (4096, 24576, 4096): (128, 256, 3, 0, 3072, 0, 8, False),
    (4096, 27648, 5120): (128, 256, 3, 0, 3456, 0, 8, False),
    (4096, 28672, 4096): (128, 256, 3, 0, 3584, 0, 8, False),
    (4096, 57344, 8192): (128, 256, 3, 0, 7168, 0, 8, False),
    (8192, 24576, 4096): (128, 256, 3, 0, 6144, 0, 16, False),
    (8192, 4096, 12288): (128, 256, 3, 0, 1024, 0, 2, False),
    (8192, 28672, 4096): (128, 256, 3, 0, 7168, 0, 16, False),
    (8192, 4096, 14336): (128, 256, 3, 0, 1024, 0, 2, False),
    (8192, 27648, 5120): (128, 256, 3, 0, 6912, 0, 16, False),
    (8192, 5120, 13824): (128, 256, 3, 0, 1280, 0, 2, False),
    (8192, 57344, 8192): (128, 256, 3, 0, 14336, 0, 16, False),
    (8192, 8192, 28672): (128, 256, 3, 0, 2048, 0, 2, False),
    (16384, 24576, 4096): (128, 256, 3, 0, 12288, 0, 16, False),
    (16384, 4096, 12288): (128, 256, 3, 0, 2048, 0, 2, False),
    (16384, 28672, 4096): (128, 256, 3, 0, 14336, 0, 16, False),
    (16384, 4096, 14336): (128, 256, 3, 0, 2048, 0, 2, False),
    (16384, 27648, 5120): (128, 256, 3, 0, 13824, 0, 16, False),
    (16384, 5120, 13824): (128, 256, 3, 0, 2560, 0, 2, False),
    (16384, 57344, 8192): (128, 256, 3, 0, 28672, 0, 16, False),
    (16384, 8192, 28672): (128, 256, 3, 0, 4096, 0, 2, False),
    (4096, 51200, 5120): (128, 256, 3, 0, 6400, 0, 16, False),
    (4096, 5120, 25600): (128, 256, 3, 0, 640, 0, 2, False),
    (8192, 51200, 5120): (128, 256, 3, 0, 12800, 0, 16, False),
    (8192, 5120, 25600): (128, 256, 3, 0, 1280, 0, 2, False),
    (16384, 51200, 5120): (128, 256, 3, 0, 25600, 0, 16, False),
    (16384, 5120, 25600): (128, 256, 3, 0, 2560, 0, 2, False),
}


def _select_sm80_dense_2d_v6_heuristic(m: int, n: int, k: int, num_sms: int = 108):
    """General wave-aware SM80 V6 selector for unseen (M, N, K) shapes."""
    bg = k // 128
    max_sk = max(1, bg // 2)
    l2_a = (m * k * 2) <= (16 * 1024 * 1024)
    if m <= 64:
        bm, bn, stg = 64, 128, 3
    elif m <= 128:
        bm, bn, stg = 128, 128, 4
    elif m >= 2048 and n % 256 == 0:
        bm, bn, stg = 128, 256, 3
    else:
        bm, bn, stg = 256, 128, 3

    tot_tiles = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    gm = 2 if (m >= 2048 and n <= 8192) else 8
    if tot_tiles < num_sms and max_sk >= 2 and m <= 128:
        if bg >= 16 and tot_tiles * 3 <= 4 * num_sms:
            sk = min(max_sk, max(2, round((2 * num_sms) / max(tot_tiles, 1))))
            return (bm, bn, stg, 1, 0, sk, 8, l2_a)
    if m <= 128 and tot_tiles % num_sms != 0 and tot_tiles < 2 * num_sms and bg >= 8:
        dp_waves = max(0, (tot_tiles // num_sms) - (1 if (tot_tiles > num_sms and (tot_tiles % num_sms) * max_sk < num_sms) else 0))
        dp_t = dp_waves * num_sms
        rem_t = tot_tiles - dp_t
        if rem_t > 0 and rem_t * max_sk >= num_sms:
            return (bm, bn, stg, 2, dp_t, num_sms, 8, l2_a)
    return (bm, bn, stg, 0, tot_tiles, 0, gm, l2_a)


def describe_sm80_dense_2d_config(m: int, n: int, k: int) -> str:
    if (m, n, k) in _SM80_DENSE_2D_V6_CONFIGS:
        bm, bn, stg, smode, dp_t, sk_p, gm, l2_a = _SM80_DENSE_2D_V6_CONFIGS[(m, n, k)]
    elif (m, n, k) in _SM80_DENSE_2D_BEST_CONFIGS:
        tm, tn, ns, sk = _SM80_DENSE_2D_BEST_CONFIGS[(m, n, k)]
        return f"cp_async_bm{tm}_bn{tn}_s{ns}_sk{sk}"
    else:
        bm, bn, stg, smode, dp_t, sk_p, gm, l2_a = _select_sm80_dense_2d_v6_heuristic(m, n, k)
    tag = "dp" if smode == 0 else (f"sk{sk_p}" if smode == 1 else f"hsk_dp{dp_t}_sk{sk_p}")
    l2_tag = "_l2a" if l2_a else ""
    return f"v6_bm{bm}_bn{bn}_s{stg}_{tag}_gm{gm}{l2_tag}"


def hybrid_block_sparse_gemm_ampere_cp_async(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    out: Optional[torch.Tensor] = None,
    *,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    num_stages: Optional[int] = None,
    split_k: Optional[int] = None,
) -> torch.Tensor:
    """Run the Ampere (SM80/SM86/SM89) cp.async + multi-stage pipeline 2D BF16 HiBNM GEMM."""
    if not isinstance(packed_weight, HybridBlockSparseWeight):
        raise TypeError("packed_weight must be a HybridBlockSparseWeight")
    if len(packed_weight.original_shape) != 2:
        raise ValueError("2D GEMM requires packed weight shape [N, K]")
    if packed_weight.layout.block_h != 64 or packed_weight.layout.block_w != 64:
        raise ValueError("Ampere cp.async kernel requires block_h=block_w=64")
    if a.dim() != 2 or a.dtype != torch.bfloat16 or not a.is_cuda or not a.is_contiguous():
        raise ValueError("activation must be contiguous 2D CUDA BF16")
    n, k = packed_weight.original_shape
    if a.shape[1] != k:
        raise ValueError(f"activation K ({a.shape[1]}) must match weight K ({k})")
    metadata = _require_hardware_metadata(a, packed_weight)
    out = _prepare_out((a.shape[0], n), a, out)
    m = a.shape[0]

    sched_mode = -1
    dp_tiles = -1
    sk_param = 0
    group_m = 8
    l2_persist_a = False

    if tile_m is None and tile_n is None and num_stages is None and split_k is None:
        dev_cc = torch.cuda.get_device_capability(a.device)
        if dev_cc == (8, 0):
            if (
                packed_weight.layout.block_n == 1
                and packed_weight.layout.block_m == 2
                and (k // 64) <= 512
                and (m, n, k) in _SM80_DENSE_2D_V6_CONFIGS
            ):
                tile_m, tile_n, num_stages, sched_mode, dp_tiles, sk_param, group_m, l2_persist_a = (
                    _SM80_DENSE_2D_V6_CONFIGS[(m, n, k)]
                )
                split_k = 0
            elif (m, n, k) in _SM80_DENSE_2D_BEST_CONFIGS:
                tile_m, tile_n, num_stages, split_k = _SM80_DENSE_2D_BEST_CONFIGS[(m, n, k)]
            elif (
                packed_weight.layout.block_n == 1
                and packed_weight.layout.block_m == 2
                and (k // 64) <= 512
                and m >= 64
                and n >= 128
            ):
                tile_m, tile_n, num_stages, sched_mode, dp_tiles, sk_param, group_m, l2_persist_a = (
                    _select_sm80_dense_2d_v6_heuristic(m, n, k)
                )
                split_k = 0

    if tile_m is None:
        if m <= 32:
            tile_m = 32
        elif m <= 64:
            tile_m = 64
        elif m <= 128 and n >= 128:
            tile_m = 128
        elif m >= 256 and n >= 128 and torch.cuda.get_device_capability(a.device) == (8, 0):
            tile_m = 256
        elif m >= 256 and n >= 128:
            tile_m = 128
        else:
            tile_m = 64
    if tile_n is None:
        tile_n = 64 if tile_m == 32 else 128
    if num_stages is None:
        num_stages = 3 if (tile_n == 64 or tile_m == 256) else 2
    if split_k is None:
        split_k = 0

    import deep_gemm

    deep_gemm._C.hybrid_block_sparse_bf16_gemm_ampere_cp_async(
        a,
        packed_weight.block_selector,
        packed_weight.dense_values,
        packed_weight.sparse_values,
        metadata,
        out,
        packed_weight.layout.block_n,
        packed_weight.layout.block_m,
        tile_m,
        num_stages,
        tile_n,
        split_k,
        sched_mode,
        dp_tiles,
        sk_param,
        group_m,
        l2_persist_a,
    )
    return out


def hybrid_block_sparse_grouped_masked_ampere_cp_async(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    masked_m: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    expected_m: Optional[int] = None,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    num_stages: Optional[int] = None,
) -> torch.Tensor:
    """Run the Ampere (SM80/SM86/SM89) cp.async + multi-stage pipeline Grouped Masked BF16 HiBNM GEMM."""
    experts, n, _ = _validate_grouped_inputs(a, packed_weight, masked_m, 3)
    metadata = _require_hardware_metadata(a, packed_weight)
    if a.shape[0] != experts:
        raise ValueError(
            f"activation experts ({a.shape[0]}) must match weight experts ({experts})"
        )
    if expected_m is None:
        expected_m = a.shape[1]
    if tile_m is None:
        if expected_m <= 64:
            tile_m = 32
        elif expected_m >= 256 and n >= 128:
            tile_m = 128
        else:
            tile_m = 64
    if tile_n is None:
        tile_n = 64 if tile_m == 32 else 128
    if num_stages is None:
        num_stages = 2 if (tile_m == 32 and tile_n == 64) else (3 if (tile_n == 64 or (tile_m == 128 and tile_n == 128)) else 2)
    out = _prepare_out((experts, a.shape[1], n), a, out)

    import deep_gemm

    deep_gemm._C.hybrid_block_sparse_bf16_grouped_masked_ampere_cp_async(
        a,
        packed_weight.block_selector,
        packed_weight.dense_values,
        packed_weight.sparse_values,
        metadata,
        masked_m,
        out,
        packed_weight.layout.block_n,
        packed_weight.layout.block_m,
        tile_m,
        num_stages,
        tile_n,
    )
    return out


# ---------------------------------------------------------------------------
# Hopper (SM90) WGMMA + TMA production entrypoints
# ---------------------------------------------------------------------------

def hybrid_block_sparse_grouped_contiguous_wgmma_tma(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    grouped_layout: torch.Tensor,
    m_alignment: int,
    out: Optional[torch.Tensor] = None,
    active_tail_block: bool = False,
) -> torch.Tensor:
    """Run the fused Hopper WGMMA+TMA BF16 grouped GEMM with psum contiguous layout."""
    _, n, _ = _validate_grouped_inputs(a, packed_weight, grouped_layout, 2)
    metadata = _require_hardware_metadata(a, packed_weight)
    if not isinstance(m_alignment, int) or isinstance(m_alignment, bool) or m_alignment <= 0:
        raise ValueError("m_alignment must be a positive integer")
    out = _prepare_out((a.shape[0], n), a, out)

    import deep_gemm

    deep_gemm._C.hybrid_block_sparse_bf16_grouped_contiguous_wgmma_tma(
        a,
        packed_weight.block_selector,
        packed_weight.dense_values,
        packed_weight.sparse_values,
        packed_weight.sparse_metadata,
        metadata,
        grouped_layout,
        out,
        m_alignment,
        packed_weight.layout.block_n,
        packed_weight.layout.block_m,
        active_tail_block,
    )
    return out


def hybrid_block_sparse_grouped_masked_wgmma_tma(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    masked_m: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    expected_m: Optional[int] = None,
    use_active_expert_prebind: Optional[bool] = None,
    use_bitmask_selector_fast_path: Optional[bool] = None,
    scheduler_trace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the fused Hopper WGMMA+TMA BF16 grouped GEMM with masked expert counts."""
    experts, n, _ = _validate_grouped_inputs(a, packed_weight, masked_m, 3)
    metadata = _require_hardware_metadata(a, packed_weight)
    if a.shape[0] != experts:
        raise ValueError(f"activation experts ({a.shape[0]}) must match weight experts ({experts})")
    if a.shape[1] % 64 != 0:
        raise ValueError("masked activation capacity must be divisible by 64")
    if expected_m is None:
        expected_m = a.shape[1]
    if use_active_expert_prebind is None:
        use_active_expert_prebind = os.environ.get("SPARSE_GEMM_ACTIVE_EXPERT_PREBIND", "1") not in ("0", "false", "False")
    if use_bitmask_selector_fast_path is None:
        use_bitmask_selector_fast_path = os.environ.get("SPARSE_GEMM_BITMASK_SELECTOR_FAST_PATH", "1") not in ("0", "false", "False")
    out = _prepare_out((experts, a.shape[1], n), a, out)

    import deep_gemm

    deep_gemm._C.hybrid_block_sparse_bf16_grouped_masked_wgmma_tma(
        a,
        packed_weight.block_selector,
        packed_weight.dense_values,
        packed_weight.sparse_values,
        packed_weight.sparse_metadata,
        metadata,
        masked_m,
        out,
        expected_m,
        packed_weight.layout.block_n,
        packed_weight.layout.block_m,
        use_active_expert_prebind,
        use_bitmask_selector_fast_path,
        scheduler_trace,
    )
    return out


# ---------------------------------------------------------------------------
# Reference naive kernels
# ---------------------------------------------------------------------------

def hybrid_block_sparse_gemm_naive(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the naive reference BF16 2D HiBNM GEMM."""
    n, _ = packed_weight.original_shape
    out = _prepare_out((a.shape[0], n), a, out)
    import deep_gemm

    deep_gemm._C.hybrid_block_sparse_bf16_gemm_naive(
        a,
        packed_weight.block_selector,
        packed_weight.dense_values,
        packed_weight.sparse_values,
        packed_weight.sparse_metadata,
        out,
        packed_weight.layout.block_n,
        packed_weight.layout.block_m,
    )
    return out


def hybrid_block_sparse_grouped_contiguous_naive(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    grouped_layout: torch.Tensor,
    m_alignment: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the naive reference BF16 grouped contiguous HiBNM GEMM."""
    _, n, _ = _validate_grouped_inputs(a, packed_weight, grouped_layout, 2)
    out = _prepare_out((a.shape[0], n), a, out)
    import deep_gemm

    deep_gemm._C.hybrid_block_sparse_bf16_grouped_contiguous_naive(
        a,
        packed_weight.block_selector,
        packed_weight.dense_values,
        packed_weight.sparse_values,
        packed_weight.sparse_metadata,
        grouped_layout,
        out,
        m_alignment,
        packed_weight.layout.block_n,
        packed_weight.layout.block_m,
    )
    return out


def hybrid_block_sparse_grouped_masked_naive(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    masked_m: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the naive reference BF16 grouped masked HiBNM GEMM."""
    experts, n, _ = _validate_grouped_inputs(a, packed_weight, masked_m, 3)
    out = _prepare_out((experts, a.shape[1], n), a, out)
    import deep_gemm

    deep_gemm._C.hybrid_block_sparse_bf16_grouped_masked_naive(
        a,
        packed_weight.block_selector,
        packed_weight.dense_values,
        packed_weight.sparse_values,
        packed_weight.sparse_metadata,
        masked_m,
        out,
        packed_weight.layout.block_n,
        packed_weight.layout.block_m,
    )
    return out


# ---------------------------------------------------------------------------
# Unified architecture-aware dispatch (SM8x Ampere/Ada -> cp.async, SM90 -> WGMMA)
# ---------------------------------------------------------------------------

def _as_single_expert_view(packed_weight: HybridBlockSparseWeight) -> HybridBlockSparseWeight:
    """Zero-copy E=1 view of a 2D [N, K] HybridBlockSparseWeight for Hopper grouped kernels."""
    n, k = packed_weight.original_shape
    return HybridBlockSparseWeight(
        original_shape=(1, n, k),
        layout=packed_weight.layout,
        block_selector=packed_weight.block_selector.unsqueeze(0),
        dense_values=packed_weight.dense_values.unsqueeze(0),
        sparse_values=packed_weight.sparse_values.unsqueeze(0),
        sparse_metadata=packed_weight.sparse_metadata.unsqueeze(0),
        hardware_metadata=(
            packed_weight.hardware_metadata.unsqueeze(0)
            if packed_weight.hardware_metadata is not None
            else None
        ),
    )


def hybrid_block_sparse_gemm(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Architecture-aware 2D BF16 HiBNM GEMM (SM8x Ampere/Ada cp.async & SM90 Hopper WGMMA+TMA)."""
    major, _ = torch.cuda.get_device_capability(a.device)
    if major == 8:
        return hybrid_block_sparse_gemm_ampere_cp_async(a, packed_weight, out=out)
    if (
        major >= 9
        and packed_weight.hardware_metadata is not None
        and packed_weight.layout.block_h == 64
        and packed_weight.layout.block_w == 64
    ):
        m, k = a.shape
        n, wk = packed_weight.original_shape
        if k != wk:
            raise ValueError(f"activation K ({k}) must match weight K ({wk})")
        out = _prepare_out((m, n), a, out)
        packed_e1 = _as_single_expert_view(packed_weight)
        masked_m = torch.tensor([m], dtype=torch.int32, device=a.device)
        if m % 64 == 0:
            hybrid_block_sparse_grouped_masked_wgmma_tma(
                a.unsqueeze(0),
                packed_e1,
                masked_m,
                out=out.unsqueeze(0),
                expected_m=m,
            )
            return out
        m_pad = ((m + 63) // 64) * 64
        a_pad = torch.zeros((1, m_pad, k), dtype=a.dtype, device=a.device)
        a_pad[0, :m].copy_(a)
        out_pad = hybrid_block_sparse_grouped_masked_wgmma_tma(
            a_pad, packed_e1, masked_m, expected_m=m
        )
        out.copy_(out_pad[0, :m])
        return out
    return hybrid_block_sparse_gemm_naive(a, packed_weight, out=out)


def hybrid_block_sparse_grouped_masked(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    masked_m: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    expected_m: Optional[int] = None,
    use_active_expert_prebind: Optional[bool] = None,
    use_bitmask_selector_fast_path: Optional[bool] = None,
    scheduler_trace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Architecture-aware Grouped Masked BF16 HiBNM GEMM (SM8x Ampere/Ada / SM90 Hopper)."""
    major, _ = torch.cuda.get_device_capability(a.device)
    if major == 8:
        return hybrid_block_sparse_grouped_masked_ampere_cp_async(
            a, packed_weight, masked_m, out=out, expected_m=expected_m
        )
    return hybrid_block_sparse_grouped_masked_wgmma_tma(
        a,
        packed_weight,
        masked_m,
        out=out,
        expected_m=expected_m,
        use_active_expert_prebind=use_active_expert_prebind,
        use_bitmask_selector_fast_path=use_bitmask_selector_fast_path,
        scheduler_trace=scheduler_trace,
    )


def hybrid_block_sparse_grouped_contiguous(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    grouped_layout: torch.Tensor,
    m_alignment: int,
    out: Optional[torch.Tensor] = None,
    active_tail_block: int = -1,
) -> torch.Tensor:
    """Architecture-aware Grouped Contiguous BF16 HiBNM GEMM (SM8x Ampere/Ada / SM90 Hopper)."""
    major, _ = torch.cuda.get_device_capability(a.device)
    if major >= 9:
        return hybrid_block_sparse_grouped_contiguous_wgmma_tma(
            a,
            packed_weight,
            grouped_layout,
            m_alignment,
            out=out,
            active_tail_block=active_tail_block,
        )
    if major == 8:
        experts, n, k = _validate_grouped_inputs(a, packed_weight, grouped_layout, 2)
        metadata = _require_hardware_metadata(a, packed_weight)
        out = _prepare_out((a.shape[0], n), a, out)
        if a.shape[0] == 0:
            return out
        # Native SM80 CUDA grouped_contiguous kernel (zero CPU sync, zero copy loop!)
        if m_alignment % 256 == 0 and a.shape[0] % 256 == 0 and n >= 128 and torch.cuda.get_device_capability(a.device) == (8, 0):
            tile_m = 256
        elif m_alignment % 128 == 0 and a.shape[0] % 128 == 0 and n >= 128:
            tile_m = 128
        else:
            tile_m = 64
        tile_n = 128 if n >= 128 else 64
        num_stages = 3 if (torch.cuda.get_device_capability(a.device) == (8, 0) or tile_n == 64) else 2
        import deep_gemm
        deep_gemm._C.hybrid_block_sparse_bf16_grouped_contiguous_ampere_cp_async(
            a,
            packed_weight.block_selector,
            packed_weight.dense_values,
            packed_weight.sparse_values,
            metadata,
            grouped_layout,
            out,
            packed_weight.layout.block_n,
            packed_weight.layout.block_m,
            tile_m,
            num_stages,
            tile_n,
        )
        return out
    return hybrid_block_sparse_grouped_contiguous_naive(
        a, packed_weight, grouped_layout, m_alignment, out=out
    )

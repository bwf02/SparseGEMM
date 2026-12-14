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

def hybrid_block_sparse_gemm_ampere_cp_async(
    a: torch.Tensor,
    packed_weight: HybridBlockSparseWeight,
    out: Optional[torch.Tensor] = None,
    *,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    num_stages: Optional[int] = None,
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
    if tile_m is None:
        if m <= 32:
            tile_m = 32
        elif m >= 256 and n >= 128 and ((m + 127) // 128) * ((n + 127) // 128) >= 128:
            tile_m = 128
        else:
            tile_m = 64
    if tile_n is None:
        tile_n = 64 if tile_m == 32 else 128
    if num_stages is None:
        num_stages = 3 if (tile_n == 64 or (tile_m == 128 and tile_n == 128)) else 2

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
        if expected_m <= 32:
            tile_m = 32
        elif expected_m >= 256 and n >= 128:
            tile_m = 128
        else:
            tile_m = 64
    if tile_n is None:
        tile_n = 64 if tile_m == 32 else 128
    if num_stages is None:
        num_stages = 3 if (tile_n == 64 or (tile_m == 128 and tile_n == 128)) else 2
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
        out = _prepare_out((a.shape[0], n), a, out)
        ends = grouped_layout.to(dtype=torch.int64)
        starts = torch.zeros_like(ends)
        if experts > 1:
            starts[1:] = ends[:-1]
        counts = (ends - starts).clamp(min=0)
        max_m = int(counts.max().item()) if experts > 0 else 0
        if max_m == 0:
            return out
        # Pack contiguous slices into masked layout and invoke single Ampere grouped kernel.
        a_masked = torch.zeros((experts, max_m, k), dtype=a.dtype, device=a.device)
        starts_cpu = starts.tolist()
        counts_cpu = counts.tolist()
        for e, (s, c) in enumerate(zip(starts_cpu, counts_cpu)):
            if c > 0:
                a_masked[e, :c].copy_(a[s : s + c])
        out_masked = hybrid_block_sparse_grouped_masked_ampere_cp_async(
            a_masked,
            packed_weight,
            counts.to(dtype=torch.int32),
            expected_m=max_m,
        )
        for e, (s, c) in enumerate(zip(starts_cpu, counts_cpu)):
            if c > 0:
                out[s : s + c].copy_(out_masked[e, :c])
        return out
    return hybrid_block_sparse_grouped_contiguous_naive(
        a, packed_weight, grouped_layout, m_alignment, out=out
    )

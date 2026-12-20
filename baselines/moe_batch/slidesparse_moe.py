"""SlideSparse routed-expert execution for serving integration.

The caller supplies expert-padded activations and owns routing/combination.
Weight pruning is initialization work; activation expansion is always online.
"""

import os

import torch

from .moe_batch_baselines import (
    SlideSparseBatch,
    prune_2_of_8,
    slide_activation_2_of_8,
    slide_weight_2_of_8,
)


class SlideSparseProjection:
    def __init__(self, weight: torch.Tensor, *, offload_source: bool = False):
        self.chunk_m = int(os.environ.get("SLIDESPARSE_ACTIVATION_CHUNK_M", "0"))
        if self.chunk_m < 0 or self.chunk_m % 16:
            raise ValueError("SlideSparse activation chunk M must be zero or a positive multiple of 16")
        if weight.dtype != torch.bfloat16 or weight.ndim != 3 or not weight.is_cuda:
            raise ValueError("SlideSparse serving requires CUDA BF16 [experts,N,K]")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("SlideSparse weights must be prepared before capture")
        pruned = prune_2_of_8(weight.detach())
        self.orig_shape = tuple(pruned.shape)
        self.dtype = pruned.dtype
        self.device = weight.device
        expanded = slide_weight_2_of_8(pruned)
        if offload_source:
            self.weight = pruned.cpu()
            del pruned
        else:
            self.weight = pruned
        self.expanded_shape = tuple(expanded.shape)
        self.plans = {
            256: SlideSparseBatch(expanded, 256, allocate_output=False)
        }
        del expanded
        self.compressed = self.plans[256].compressed
        self.workspace = self.plans[256].workspace
        for dm in range(16, 256, 16):
            self.plans[dm] = SlideSparseBatch(
                None, dm, allocate_output=False,
                compressed_reference=self.compressed,
                workspace_reference=self.workspace,
                shape=self.expanded_shape,
                dtype=self.dtype,
                device=self.device,
            )
            self.workspace = self.plans[dm].workspace

    def __call__(self, activation: torch.Tensor) -> torch.Tensor:
        if activation.ndim != 3:
            raise ValueError("SlideSparse requires expert-padded [experts,M,K] input")
        if activation.shape[0] != self.orig_shape[0] or activation.shape[2] != self.orig_shape[2]:
            raise ValueError("SlideSparse activation and weight dimensions disagree")
        valid_m = activation.shape[1]
        if self.chunk_m and valid_m > self.chunk_m:
            output = torch.empty(
                (*activation.shape[:2], self.orig_shape[1]),
                device=activation.device, dtype=activation.dtype,
            )
            for start in range(0, valid_m, self.chunk_m):
                end = min(start + self.chunk_m, valid_m)
                output[:, start:end] = self(activation[:, start:end])
            return output
        m = (valid_m + 15) // 16 * 16
        if m != valid_m:
            activation = torch.nn.functional.pad(activation, (0, 0, 0, m - valid_m))
        if m not in self.plans:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"Warm up SlideSparse expert capacity M={m} before capture")
            self.plans[m] = SlideSparseBatch(
                None, m, allocate_output=False,
                compressed_reference=self.compressed,
                workspace_reference=self.workspace,
                shape=self.expanded_shape,
                dtype=self.dtype,
                device=self.device,
            )
            self.workspace = self.plans[m].workspace
        output = self.plans[m](slide_activation_2_of_8(activation))
        return output if m == valid_m else output[:, :valid_m]

    def close(self):
        for plan in self.plans.values():
            plan.close()
        self.plans.clear()

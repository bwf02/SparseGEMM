"""Hybrid dense-block and 2:4-block sparse (HiBNM) weight utilities and CUDA kernels."""

from .format import (
    HybridBlockSparseLayout,
    HybridBlockSparseWeight,
    dense_to_hybrid_block_sparse,
    hybrid_block_sparse_to_dense,
)
from .reference import (
    hybrid_block_sparse_gemm_ref,
    hybrid_block_sparse_grouped_contiguous_ref,
    hybrid_block_sparse_grouped_masked_ref,
)
from .kernel import (
    hybrid_block_sparse_gemm,
    hybrid_block_sparse_gemm_ampere_cp_async,
    hybrid_block_sparse_gemm_naive,
    hybrid_block_sparse_grouped_contiguous,
    hybrid_block_sparse_grouped_contiguous_naive,
    hybrid_block_sparse_grouped_contiguous_wgmma_tma,
    hybrid_block_sparse_grouped_masked,
    hybrid_block_sparse_grouped_masked_ampere_cp_async,
    hybrid_block_sparse_grouped_masked_naive,
    hybrid_block_sparse_grouped_masked_wgmma_tma,
)

__all__ = [
    "HybridBlockSparseLayout",
    "HybridBlockSparseWeight",
    "dense_to_hybrid_block_sparse",
    "hybrid_block_sparse_to_dense",
    "hybrid_block_sparse_gemm_ref",
    "hybrid_block_sparse_grouped_contiguous_ref",
    "hybrid_block_sparse_grouped_masked_ref",
    "hybrid_block_sparse_gemm",
    "hybrid_block_sparse_gemm_ampere_cp_async",
    "hybrid_block_sparse_gemm_naive",
    "hybrid_block_sparse_grouped_contiguous",
    "hybrid_block_sparse_grouped_contiguous_naive",
    "hybrid_block_sparse_grouped_contiguous_wgmma_tma",
    "hybrid_block_sparse_grouped_masked",
    "hybrid_block_sparse_grouped_masked_ampere_cp_async",
    "hybrid_block_sparse_grouped_masked_naive",
    "hybrid_block_sparse_grouped_masked_wgmma_tma",
]

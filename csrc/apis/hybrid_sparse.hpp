#pragma once

#include <torch/python.h>

#include "../jit/device_runtime.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm80/cp_async_grouped_dispatcher.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_contiguous_output128x64_nm12_persistent.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_contiguous_output64x128_nm12_stage2_single_wg.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_fused_output64x64.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_masked_output128x128_nm12_stage3_persistent.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_masked_output128x64_nm12_persistent.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_masked_output128x64_nm12_stage2_persistent_output_reuse_warp_handshake.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_masked_output128x64_nm12_stage4_full_tile_epilogue.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_masked_output32x64_nm12_stage4_adaptive.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_masked_output64x128_nm12_stage2.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_masked_output64x128_nm12_stage2_single_wg.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_masked_output64x64_nm12_fixed_stage2_masked_epilogue.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_masked_output64x64_nm12_stage2_three_cta_runtime_k.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_grouped_naive.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_naive.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_wgmma_tma_fused_stsm_persistent_lane_ready_group_stage_output64x64.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_wgmma_tma_fused_stsm_persistent_lane_ready_producer_metadata_copy_output128x64.hpp"
#include "../jit_kernels/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_dense_2d_splitk.hpp"
#include "../utils/exception.hpp"
#include "../utils/layout.hpp"

namespace deep_gemm::hybrid_sparse {

static void check_hybrid_grouped_common(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& sparse_metadata,
        const torch::Tensor& grouped_index,
        const torch::Tensor& d,
        const int block_n,
        const int block_m,
        const int num_experts,
        const int n,
        const int k) {
    DG_HOST_ASSERT(device_runtime->get_arch_major() == 9);
    DG_HOST_ASSERT(block_n > 0 and block_n <= block_m and block_m <= 63);
    DG_HOST_ASSERT(num_experts > 0 and n > 0 and k > 0);
    DG_HOST_ASSERT(n % 64 == 0);
    DG_HOST_ASSERT(k % (64 * block_m) == 0);

    DG_HOST_ASSERT(a.is_cuda() and block_selector.is_cuda());
    DG_HOST_ASSERT(dense_values.is_cuda() and sparse_values.is_cuda());
    DG_HOST_ASSERT(sparse_metadata.is_cuda() and grouped_index.is_cuda());
    DG_HOST_ASSERT(d.is_cuda());
    DG_HOST_ASSERT(a.is_contiguous() and block_selector.is_contiguous());
    DG_HOST_ASSERT(dense_values.is_contiguous() and sparse_values.is_contiguous());
    DG_HOST_ASSERT(sparse_metadata.is_contiguous() and grouped_index.is_contiguous());
    DG_HOST_ASSERT(d.is_contiguous());

    const auto device = a.get_device();
    DG_HOST_ASSERT(block_selector.get_device() == device);
    DG_HOST_ASSERT(dense_values.get_device() == device);
    DG_HOST_ASSERT(sparse_values.get_device() == device);
    DG_HOST_ASSERT(sparse_metadata.get_device() == device);
    DG_HOST_ASSERT(grouped_index.get_device() == device);
    DG_HOST_ASSERT(d.get_device() == device);

    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(dense_values.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(sparse_values.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(block_selector.scalar_type() == torch::kLong);
    DG_HOST_ASSERT(sparse_metadata.scalar_type() == torch::kByte);
    DG_HOST_ASSERT(grouped_index.scalar_type() == torch::kInt);
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16);

    const int block_rows = n / 64;
    const int block_groups = k / (64 * block_m);
    const int dense_count = block_m - block_n;
    const auto [selector_experts, selector_rows, selector_groups] =
        get_shape<3>(block_selector);
    DG_HOST_ASSERT(selector_experts == num_experts);
    DG_HOST_ASSERT(selector_rows == block_rows and selector_groups == block_groups);

    const auto [dense_experts, dense_rows, dense_groups, dense_slots, dense_h, dense_w] =
        get_shape<6>(dense_values);
    DG_HOST_ASSERT(dense_experts == num_experts and dense_rows == block_rows);
    DG_HOST_ASSERT(dense_groups == block_groups and dense_slots == dense_count);
    DG_HOST_ASSERT(dense_h == 64 and dense_w == 64);

    const auto [sparse_experts, sparse_rows, sparse_groups, sparse_slots, sparse_h, sparse_w] =
        get_shape<6>(sparse_values);
    DG_HOST_ASSERT(sparse_experts == num_experts and sparse_rows == block_rows);
    DG_HOST_ASSERT(sparse_groups == block_groups and sparse_slots == block_n);
    DG_HOST_ASSERT(sparse_h == 64 and sparse_w == 32);

    const auto [metadata_experts, metadata_rows, metadata_groups,
                metadata_slots, metadata_h, metadata_w] =
        get_shape<6>(sparse_metadata);
    DG_HOST_ASSERT(metadata_experts == num_experts and metadata_rows == block_rows);
    DG_HOST_ASSERT(metadata_groups == block_groups and metadata_slots == block_n);
    DG_HOST_ASSERT(metadata_h == 64 and metadata_w == 16);

    const auto [index_experts] = get_shape<1>(grouped_index);
    DG_HOST_ASSERT(index_experts == num_experts);
}

static void check_hybrid_grouped_lane_ready_common(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& sparse_metadata,
        const torch::Tensor& hardware_metadata,
        const torch::Tensor& grouped_index,
        const torch::Tensor& d,
        const int block_n,
        const int block_m,
        const int num_experts,
        const int n,
        const int k) {
    check_hybrid_grouped_common(
        a, block_selector, dense_values, sparse_values, sparse_metadata,
        grouped_index, d, block_n, block_m, num_experts, n, k);
    DG_HOST_ASSERT(hardware_metadata.is_cuda());
    DG_HOST_ASSERT(hardware_metadata.is_contiguous());
    DG_HOST_ASSERT(hardware_metadata.get_device() == a.get_device());
    DG_HOST_ASSERT(hardware_metadata.scalar_type() == torch::kInt);

    const int block_rows = n / 64;
    const int block_groups = k / (64 * block_m);
    const auto [metadata_experts, metadata_rows, metadata_groups,
                metadata_slots, metadata_k_tiles, metadata_warps,
                metadata_lanes] = get_shape<7>(hardware_metadata);
    DG_HOST_ASSERT(metadata_experts == num_experts);
    DG_HOST_ASSERT(metadata_rows == block_rows);
    DG_HOST_ASSERT(metadata_groups == block_groups);
    DG_HOST_ASSERT(metadata_slots == block_n);
    DG_HOST_ASSERT(metadata_k_tiles == 2 and metadata_warps == 4);
    DG_HOST_ASSERT(metadata_lanes == 16);
}

static void hybrid_block_sparse_bf16_gemm_ampere_cp_async(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& hardware_metadata,
        const torch::Tensor& d,
        const int block_n,
        const int block_m,
        const int tile_m,
        const int num_stages,
        const int tile_n,
        const int split_k,
        const int sched_mode = -1,
        const int dp_tiles = -1,
        const int sk_param = 0,
        const int group_m = 8,
        const bool l2_persist_a = false) {
    DG_HOST_ASSERT(a.dim() == 2 and d.dim() == 2);
    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16 and d.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(a.is_cuda() and d.is_cuda() and a.is_contiguous() and d.is_contiguous());
    const int m = static_cast<int>(a.size(0));
    const int k = static_cast<int>(a.size(1));
    const int n = static_cast<int>(d.size(1));
    DG_HOST_ASSERT(d.size(0) == m);
    sm80_hybrid_block_sparse_bf16_cp_async_launch(
        a, block_selector, dense_values, sparse_values, hardware_metadata,
        std::nullopt, d, m, n, k, 1, m, block_n, block_m, 0, tile_m, num_stages, tile_n, split_k,
        sched_mode, dp_tiles, sk_param, group_m, l2_persist_a);
}

static void reset_sm80_l2_persist() {
    reset_sm80_l2_persist_impl();
}


static void hybrid_block_sparse_bf16_grouped_contiguous_ampere_cp_async(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& hardware_metadata,
        const torch::Tensor& grouped_layout,
        const torch::Tensor& d,
        const int block_n,
        const int block_m,
        const int tile_m,
        const int num_stages,
        const int tile_n) {
    DG_HOST_ASSERT(a.dim() == 2 and d.dim() == 2 and grouped_layout.dim() == 1);
    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16 and d.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(grouped_layout.scalar_type() == torch::kInt32);
    DG_HOST_ASSERT(a.is_cuda() and d.is_cuda() and grouped_layout.is_cuda());
    DG_HOST_ASSERT(a.is_contiguous() and d.is_contiguous() and grouped_layout.is_contiguous());
    const int total_m = static_cast<int>(a.size(0));
    const int k = static_cast<int>(a.size(1));
    const int n = static_cast<int>(d.size(1));
    const int num_experts = static_cast<int>(grouped_layout.size(0));
    DG_HOST_ASSERT(d.size(0) == total_m);
    sm80_hybrid_block_sparse_bf16_cp_async_launch(
        a, block_selector, dense_values, sparse_values, hardware_metadata,
        grouped_layout, d, total_m, n, k, num_experts, total_m,
        block_n, block_m, 2, tile_m, num_stages, tile_n, 0);
}

static void hybrid_block_sparse_bf16_grouped_masked_ampere_cp_async(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& hardware_metadata,
        const torch::Tensor& masked_m,
        const torch::Tensor& d,
        const int block_n,
        const int block_m,
        const int tile_m,
        const int num_stages,
        const int tile_n) {
    DG_HOST_ASSERT(a.dim() == 3 and d.dim() == 3);
    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16 and d.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(a.is_cuda() and d.is_cuda() and a.is_contiguous() and d.is_contiguous());
    DG_HOST_ASSERT(masked_m.dim() == 1 and masked_m.scalar_type() == torch::kInt32);
    const int num_experts = static_cast<int>(a.size(0));
    const int capacity = static_cast<int>(a.size(1));
    const int k = static_cast<int>(a.size(2));
    const int n = static_cast<int>(d.size(2));
    DG_HOST_ASSERT(d.size(0) == num_experts and d.size(1) == capacity);
    DG_HOST_ASSERT(masked_m.size(0) == num_experts);
    sm80_hybrid_block_sparse_bf16_cp_async_launch(
        a, block_selector, dense_values, sparse_values, hardware_metadata,
        masked_m, d, capacity, n, k, num_experts, capacity, block_n, block_m, 1,
        tile_m, num_stages, tile_n);
}

static void hybrid_block_sparse_bf16_gemm_naive(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& sparse_metadata,
        const torch::Tensor& d,
        const int& block_n,
        const int& block_m) {
    DG_HOST_ASSERT(device_runtime->get_arch_major() == 9);
    DG_HOST_ASSERT(block_n > 0 and block_n <= block_m and block_m <= 63);

    DG_HOST_ASSERT(a.is_cuda() and block_selector.is_cuda());
    DG_HOST_ASSERT(dense_values.is_cuda() and sparse_values.is_cuda());
    DG_HOST_ASSERT(sparse_metadata.is_cuda() and d.is_cuda());
    DG_HOST_ASSERT(a.is_contiguous() and block_selector.is_contiguous());
    DG_HOST_ASSERT(dense_values.is_contiguous() and sparse_values.is_contiguous());
    DG_HOST_ASSERT(sparse_metadata.is_contiguous() and d.is_contiguous());
    const auto device = a.get_device();
    DG_HOST_ASSERT(block_selector.get_device() == device);
    DG_HOST_ASSERT(dense_values.get_device() == device);
    DG_HOST_ASSERT(sparse_values.get_device() == device);
    DG_HOST_ASSERT(sparse_metadata.get_device() == device);
    DG_HOST_ASSERT(d.get_device() == device);

    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(dense_values.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(sparse_values.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(block_selector.scalar_type() == torch::kLong);
    DG_HOST_ASSERT(sparse_metadata.scalar_type() == torch::kByte);
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16);

    const auto [m, k] = get_shape<2>(a);
    const auto [m_, n] = get_shape<2>(d);
    DG_HOST_ASSERT(m == m_ and m > 0 and n > 0 and k > 0);
    DG_HOST_ASSERT(n % 64 == 0);
    DG_HOST_ASSERT(k % (64 * block_m) == 0);

    const int block_rows = n / 64;
    const int block_groups = k / (64 * block_m);
    const int dense_count = block_m - block_n;
    const auto [selector_rows, selector_groups] = get_shape<2>(block_selector);
    DG_HOST_ASSERT(selector_rows == block_rows and selector_groups == block_groups);

    const auto [dense_rows, dense_groups, dense_slots, dense_h, dense_w] =
        get_shape<5>(dense_values);
    DG_HOST_ASSERT(dense_rows == block_rows and dense_groups == block_groups);
    DG_HOST_ASSERT(dense_slots == dense_count and dense_h == 64 and dense_w == 64);

    const auto [sparse_rows, sparse_groups, sparse_slots, sparse_h, sparse_w] =
        get_shape<5>(sparse_values);
    DG_HOST_ASSERT(sparse_rows == block_rows and sparse_groups == block_groups);
    DG_HOST_ASSERT(sparse_slots == block_n and sparse_h == 64 and sparse_w == 32);

    const auto [metadata_rows, metadata_groups, metadata_slots, metadata_h, metadata_w] =
        get_shape<5>(sparse_metadata);
    DG_HOST_ASSERT(metadata_rows == block_rows and metadata_groups == block_groups);
    DG_HOST_ASSERT(metadata_slots == block_n and metadata_h == 64 and metadata_w == 16);

    const auto partial_options = a.options().dtype(torch::kFloat);
    const auto dense_partial = torch::empty({m, n}, partial_options);
    const auto sparse_partial = torch::empty({m, n}, partial_options);
    sm90_hybrid_block_sparse_bf16_gemm_naive(
        a,
        block_selector,
        dense_values,
        sparse_values,
        sparse_metadata,
        dense_partial,
        sparse_partial,
        d,
        m,
        n,
        k,
        block_n,
        block_m);
}

static void hybrid_block_sparse_bf16_grouped_contiguous_naive(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& sparse_metadata,
        const torch::Tensor& grouped_layout,
        const torch::Tensor& d,
        const int& m_alignment,
        const int& block_n,
        const int& block_m) {
    const auto [total_m, k] = get_shape<2>(a);
    const auto [total_m_, n] = get_shape<2>(d);
    const auto [num_experts, selector_rows, selector_groups] =
        get_shape<3>(block_selector);
    static_cast<void>(selector_rows);
    static_cast<void>(selector_groups);
    DG_HOST_ASSERT(total_m == total_m_ and total_m > 0);
    DG_HOST_ASSERT(m_alignment > 0);
    check_hybrid_grouped_common(
        a, block_selector, dense_values, sparse_values, sparse_metadata,
        grouped_layout, d, block_n, block_m, num_experts, n, k);

    const auto partial_options = a.options().dtype(torch::kFloat);
    const auto dense_partial = torch::empty({total_m, n}, partial_options);
    const auto sparse_partial = torch::empty({total_m, n}, partial_options);
    sm90_hybrid_block_sparse_bf16_grouped_gemm_naive(
        a,
        block_selector,
        dense_values,
        sparse_values,
        sparse_metadata,
        grouped_layout,
        dense_partial,
        sparse_partial,
        d,
        total_m,
        n,
        k,
        num_experts,
        total_m,
        m_alignment,
        block_n,
        block_m,
        HybridSparseGroupedMode::Contiguous);
}

static void hybrid_block_sparse_bf16_grouped_masked_naive(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& sparse_metadata,
        const torch::Tensor& masked_m,
        const torch::Tensor& d,
        const int& block_n,
        const int& block_m) {
    const auto [num_experts, max_m, k] = get_shape<3>(a);
    const auto [num_experts_, max_m_, n] = get_shape<3>(d);
    DG_HOST_ASSERT(num_experts == num_experts_ and max_m == max_m_);
    DG_HOST_ASSERT(max_m > 0);
    check_hybrid_grouped_common(
        a, block_selector, dense_values, sparse_values, sparse_metadata,
        masked_m, d, block_n, block_m, num_experts, n, k);

    const auto partial_options = a.options().dtype(torch::kFloat);
    const auto dense_partial = torch::empty({num_experts, max_m, n}, partial_options);
    const auto sparse_partial = torch::empty({num_experts, max_m, n}, partial_options);
    sm90_hybrid_block_sparse_bf16_grouped_gemm_naive(
        a,
        block_selector,
        dense_values,
        sparse_values,
        sparse_metadata,
        masked_m,
        dense_partial,
        sparse_partial,
        d,
        num_experts * max_m,
        n,
        k,
        num_experts,
        max_m,
        1,
        block_n,
        block_m,
        HybridSparseGroupedMode::Masked);
}

static void hybrid_block_sparse_bf16_grouped_contiguous_wgmma_tma(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& sparse_metadata,
        const torch::Tensor& hardware_metadata,
        const torch::Tensor& grouped_layout,
        const torch::Tensor& d,
        const int& m_alignment,
        const int& block_n,
        const int& block_m,
        const int& active_tail_block) {
    const auto [total_m, k] = get_shape<2>(a);
    const auto [total_m_, n] = get_shape<2>(d);
    const auto [num_experts, selector_rows, selector_groups] =
        get_shape<3>(block_selector);
    static_cast<void>(selector_rows);
    static_cast<void>(selector_groups);
    DG_HOST_ASSERT(total_m == total_m_ and total_m > 0);
    DG_HOST_ASSERT(m_alignment > 0 and m_alignment % 64 == 0);
    check_hybrid_grouped_lane_ready_common(
        a, block_selector, dense_values, sparse_values, sparse_metadata,
        hardware_metadata, grouped_layout, d, block_n, block_m,
        num_experts, n, k);
    const bool use_output64x128_layout =
        block_m == 2 and (block_n == 1 or block_n == 2);
    if (use_output64x128_layout and
        (m_alignment == 64 or m_alignment == 128) and
        total_m == 1024 and num_experts > 1 and n % 128 == 0) {
        sm90_hybrid_block_sparse_bf16_grouped_contiguous_output64x128_nm12_stage2_single_wg(
            a, block_selector, dense_values, sparse_values,
            hardware_metadata, grouped_layout, d, total_m, num_experts,
            m_alignment, n, k, block_n, block_m, active_tail_block);
        return;
    }
    if (use_output64x128_layout and
        (m_alignment == 64 or m_alignment == 128) and
        total_m % 64 == 0 and (n == 1408 or n == 1536) and k == 2048) {
        sm90_hybrid_block_sparse_bf16_grouped_contiguous_output64x128_nm12_stage2_single_wg(
            a, block_selector, dense_values, sparse_values,
            hardware_metadata, grouped_layout, d, total_m, num_experts,
            m_alignment, n, k, block_n, block_m, active_tail_block);
        return;
    }
    if (use_output64x128_layout and
        (m_alignment == 64 or m_alignment == 128) and
        total_m % 64 == 0 and n == 2048 and (k == 640 or k == 768)) {
        sm90_hybrid_block_sparse_bf16_grouped_contiguous_output64x128_nm12_stage2_single_wg(
            a, block_selector, dense_values, sparse_values,
            hardware_metadata, grouped_layout, d, total_m, num_experts,
            m_alignment, n, k, block_n, block_m, active_tail_block);
        return;
    }
    if (block_n == 1 and block_m == 2 and
        m_alignment == 128 and total_m % 128 == 0) {
        sm90_hybrid_block_sparse_bf16_grouped_contiguous_output128x64_nm12_persistent(
            a, block_selector, dense_values, sparse_values,
            hardware_metadata, grouped_layout, d, total_m, num_experts,
            m_alignment, n, k, block_n, block_m);
        return;
    }
    sm90_hybrid_block_sparse_bf16_grouped_fused_output64x64(
        a, block_selector, dense_values, sparse_values, hardware_metadata,
        grouped_layout, d, total_m, n, k, num_experts, total_m,
        m_alignment, block_n, block_m, 0);
}

static void hybrid_block_sparse_bf16_grouped_masked_wgmma_tma(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& sparse_metadata,
        const torch::Tensor& hardware_metadata,
        const torch::Tensor& masked_m,
        const torch::Tensor& d,
        const int& expected_m,
        const int& block_n,
        const int& block_m,
        const bool& use_active_expert_prebind,
        const bool& use_bitmask_selector_fast_path,
        const std::optional<torch::Tensor>& scheduler_trace) {
    const auto [num_experts, max_m, k] = get_shape<3>(a);
    const auto [num_experts_, max_m_, n] = get_shape<3>(d);
    DG_HOST_ASSERT(num_experts == num_experts_ and max_m == max_m_);
    DG_HOST_ASSERT(max_m > 0 and max_m % 64 == 0);
    DG_HOST_ASSERT(expected_m > 0 and expected_m <= max_m);
    check_hybrid_grouped_lane_ready_common(
        a, block_selector, dense_values, sparse_values, sparse_metadata,
        hardware_metadata, masked_m, d, block_n, block_m,
        num_experts, n, k);
    if (block_n == 1 and block_m == 2 and max_m == 64) {
        const bool use_tiny_m_adaptive = expected_m <= 64;
        if (use_tiny_m_adaptive) {
            sm90_hybrid_block_sparse_bf16_grouped_masked_output32x64_nm12_stage4_adaptive(
                a, block_selector, dense_values, sparse_values,
                hardware_metadata, masked_m, d, num_experts, max_m,
                n, k, block_n, block_m, use_active_expert_prebind,
                use_bitmask_selector_fast_path,
                scheduler_trace);
        } else if (n == 1408 and k == 2048) {
            sm90_hybrid_block_sparse_bf16_grouped_masked_output64x64_nm12_fixed_stage2_masked_epilogue(
                a, block_selector, dense_values, sparse_values,
                hardware_metadata, masked_m, d, num_experts, max_m,
                n, k, block_n, block_m);
        } else if (n == 2048 and k == 1408) {
            sm90_hybrid_block_sparse_bf16_grouped_masked_output64x128_nm12_stage2_single_wg(
                a, block_selector, dense_values, sparse_values,
                hardware_metadata, masked_m, d, num_experts, max_m,
                n, k, block_n, block_m);
        } else {
            sm90_hybrid_block_sparse_bf16_grouped_masked_output64x128_nm12_stage2(
                a, block_selector, dense_values, sparse_values,
                hardware_metadata, masked_m, d, num_experts, max_m,
                n, k, block_n, block_m);
        }
        return;
    }
    if (block_n == 1 and block_m == 2 and max_m % 128 == 0) {
        if (max_m == 128 && n == 1408 && k == 2048) {
            sm90_hybrid_block_sparse_bf16_grouped_masked_output64x64_nm12_stage2_three_cta_runtime_k(
                a, block_selector, dense_values, sparse_values,
                hardware_metadata, masked_m, d, num_experts, max_m,
                n, k, block_n, block_m);
        } else if (max_m == 256 && n == 1408 && k == 2048) {
            sm90_hybrid_block_sparse_bf16_grouped_masked_output128x64_nm12_stage4_full_tile_epilogue(
                a, block_selector, dense_values, sparse_values,
                hardware_metadata, masked_m, d, num_experts, max_m,
                n, k, block_n, block_m);
        } else if (max_m == 256 && n == 1536 && k == 2048) {
            sm90_hybrid_block_sparse_bf16_grouped_masked_output128x128_nm12_stage3_persistent(
                a, block_selector, dense_values, sparse_values,
                hardware_metadata, masked_m, d, num_experts, max_m,
                n, k, block_n, block_m);
        } else if (max_m == 256) {
            sm90_hybrid_block_sparse_bf16_grouped_masked_output128x64_nm12_persistent(
                a, block_selector, dense_values, sparse_values,
                hardware_metadata, masked_m, d, num_experts, max_m,
                n, k, block_n, block_m);
        } else if (n % 128 == 0) {
            if (expected_m > 128) {
                sm90_hybrid_block_sparse_bf16_grouped_masked_output128x128_nm12_stage3_persistent(
                    a, block_selector, dense_values, sparse_values,
                    hardware_metadata, masked_m, d, num_experts, max_m,
                    n, k, block_n, block_m);
            } else {
                sm90_hybrid_block_sparse_bf16_grouped_masked_output128x64_nm12_stage2_persistent_output_reuse_warp_handshake(
                    a, block_selector, dense_values, sparse_values,
                    hardware_metadata, masked_m, d, num_experts, max_m,
                    n, k, block_n, block_m, -1);
                sm90_hybrid_block_sparse_bf16_grouped_masked_output128x128_nm12_stage3_persistent(
                    a, block_selector, dense_values, sparse_values,
                    hardware_metadata, masked_m, d, num_experts, max_m,
                    n, k, block_n, block_m, 1);
            }
        } else {
            sm90_hybrid_block_sparse_bf16_grouped_masked_output128x64_nm12_stage2_persistent_output_reuse_warp_handshake(
                a, block_selector, dense_values, sparse_values,
                hardware_metadata, masked_m, d, num_experts, max_m,
                n, k, block_n, block_m);
        }
        return;
    }
    sm90_hybrid_block_sparse_bf16_grouped_fused_output64x64(
        a, block_selector, dense_values, sparse_values, hardware_metadata,
        masked_m, d, num_experts * max_m, n, k, num_experts, max_m,
        64, block_n, block_m, 1);
}

static void register_apis(pybind11::module_& m) {
    // Ampere (SM80/SM86/SM89) cp.async + multi-stage pipeline
    m.def(
        "hybrid_block_sparse_bf16_gemm_ampere_cp_async",
        &hybrid_block_sparse_bf16_gemm_ampere_cp_async,
        pybind11::arg("a"),
        pybind11::arg("block_selector"),
        pybind11::arg("dense_values"),
        pybind11::arg("sparse_values"),
        pybind11::arg("hardware_metadata"),
        pybind11::arg("d"),
        pybind11::arg("block_n"),
        pybind11::arg("block_m"),
        pybind11::arg("tile_m") = 64,
        pybind11::arg("num_stages") = 2,
        pybind11::arg("tile_n") = 128,
        pybind11::arg("split_k") = 0,
        pybind11::arg("sched_mode") = -1,
        pybind11::arg("dp_tiles") = -1,
        pybind11::arg("sk_param") = 0,
        pybind11::arg("group_m") = 8,
        pybind11::arg("l2_persist_a") = false);
    m.def("reset_sm80_l2_persist", &reset_sm80_l2_persist);
    m.def(
        "hybrid_block_sparse_bf16_grouped_contiguous_ampere_cp_async",
        &hybrid_block_sparse_bf16_grouped_contiguous_ampere_cp_async,
        pybind11::arg("a"),
        pybind11::arg("block_selector"),
        pybind11::arg("dense_values"),
        pybind11::arg("sparse_values"),
        pybind11::arg("hardware_metadata"),
        pybind11::arg("grouped_layout"),
        pybind11::arg("d"),
        pybind11::arg("block_n") = 1,
        pybind11::arg("block_m") = 2,
        pybind11::arg("tile_m") = 128,
        pybind11::arg("num_stages") = 2,
        pybind11::arg("tile_n") = 128);
    m.def(
        "hybrid_block_sparse_bf16_grouped_masked_ampere_cp_async",
        &hybrid_block_sparse_bf16_grouped_masked_ampere_cp_async,
        pybind11::arg("a"),
        pybind11::arg("block_selector"),
        pybind11::arg("dense_values"),
        pybind11::arg("sparse_values"),
        pybind11::arg("hardware_metadata"),
        pybind11::arg("masked_m"),
        pybind11::arg("d"),
        pybind11::arg("block_n"),
        pybind11::arg("block_m"),
        pybind11::arg("tile_m") = 64,
        pybind11::arg("num_stages") = 2,
        pybind11::arg("tile_n") = 128);

    // Reference naive kernels
    m.def(
        "hybrid_block_sparse_bf16_gemm_naive",
        &hybrid_block_sparse_bf16_gemm_naive,
        pybind11::arg("a"),
        pybind11::arg("block_selector"),
        pybind11::arg("dense_values"),
        pybind11::arg("sparse_values"),
        pybind11::arg("sparse_metadata"),
        pybind11::arg("d"),
        pybind11::arg("block_n"),
        pybind11::arg("block_m"));
    m.def(
        "hybrid_block_sparse_bf16_grouped_contiguous_naive",
        &hybrid_block_sparse_bf16_grouped_contiguous_naive,
        pybind11::arg("a"),
        pybind11::arg("block_selector"),
        pybind11::arg("dense_values"),
        pybind11::arg("sparse_values"),
        pybind11::arg("sparse_metadata"),
        pybind11::arg("grouped_layout"),
        pybind11::arg("d"),
        pybind11::arg("m_alignment"),
        pybind11::arg("block_n"),
        pybind11::arg("block_m"));
    m.def(
        "hybrid_block_sparse_bf16_grouped_masked_naive",
        &hybrid_block_sparse_bf16_grouped_masked_naive,
        pybind11::arg("a"),
        pybind11::arg("block_selector"),
        pybind11::arg("dense_values"),
        pybind11::arg("sparse_values"),
        pybind11::arg("sparse_metadata"),
        pybind11::arg("masked_m"),
        pybind11::arg("d"),
        pybind11::arg("block_n"),
        pybind11::arg("block_m"));

    // Hopper (SM90) WGMMA + TMA production kernels
    m.def(
        "hybrid_block_sparse_bf16_grouped_contiguous_wgmma_tma",
        &hybrid_block_sparse_bf16_grouped_contiguous_wgmma_tma,
        pybind11::arg("a"),
        pybind11::arg("block_selector"),
        pybind11::arg("dense_values"),
        pybind11::arg("sparse_values"),
        pybind11::arg("sparse_metadata"),
        pybind11::arg("hardware_metadata"),
        pybind11::arg("grouped_layout"),
        pybind11::arg("d"),
        pybind11::arg("m_alignment"),
        pybind11::arg("block_n"),
        pybind11::arg("block_m"),
        pybind11::arg("active_tail_block"));
    m.def(
        "hybrid_block_sparse_bf16_grouped_masked_wgmma_tma",
        &hybrid_block_sparse_bf16_grouped_masked_wgmma_tma,
        pybind11::arg("a"),
        pybind11::arg("block_selector"),
        pybind11::arg("dense_values"),
        pybind11::arg("sparse_values"),
        pybind11::arg("sparse_metadata"),
        pybind11::arg("hardware_metadata"),
        pybind11::arg("masked_m"),
        pybind11::arg("d"),
        pybind11::arg("expected_m"),
        pybind11::arg("block_n"),
        pybind11::arg("block_m"),
        pybind11::arg("use_active_expert_prebind"),
        pybind11::arg("use_bitmask_selector_fast_path"),
        pybind11::arg("scheduler_trace") = pybind11::none());
    m.def(
        "hybrid_block_sparse_bf16_gemm_hopper_splitk",
        &sm90_hybrid_block_sparse_bf16_dense_2d_splitk,
        pybind11::arg("a"),
        pybind11::arg("block_selector"),
        pybind11::arg("dense_values"),
        pybind11::arg("sparse_values"),
        pybind11::arg("hardware_metadata"),
        pybind11::arg("d"),
        pybind11::arg("tile_m"),
        pybind11::arg("num_stages"),
        pybind11::arg("min_blocks"),
        pybind11::arg("wait_count"));
}

} // namespace deep_gemm::hybrid_sparse

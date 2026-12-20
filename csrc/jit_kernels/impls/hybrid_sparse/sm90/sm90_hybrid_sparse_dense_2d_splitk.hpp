#pragma once

#include "sm90_hybrid_sparse_wgmma_tma_fused_stsm_persistent_lane_ready_producer_metadata_copy_output128x64.hpp"

namespace deep_gemm {

class SM90HybridSparseDense2DSplitKRuntime final:
        public LaunchRuntime<SM90HybridSparseDense2DSplitKRuntime> {
public:
    struct Args {
        void* block_selector;
        void* hardware_metadata;
        CUtensorMap tensor_map_activation;
        CUtensorMap tensor_map_dense;
        CUtensorMap tensor_map_sparse;
        void* out_bf16;
        void* workspace_fp32;
        void* tile_ready;
        int m;
        int n;
        int k;
        int max_peers;
        int tile_m;
        int num_stages;
        int min_blocks;
        int wait_count;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_dense_2d_splitk.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(
        &sm90_hybrid_sparse_dense_2d_splitk_kernel<{}, {}, {}, {}>);
    (void)ptr;
}}
)",
            args.tile_m, args.num_stages, args.min_blocks, args.wait_count);
    }

    static void launch_impl(const KernelHandle& kernel,
                            const LaunchConfigHandle& config, Args args) {
        DG_CUDA_UNIFIED_CHECK(launch_kernel(
            kernel, config, args.block_selector, args.hardware_metadata,
            args.tensor_map_activation, args.tensor_map_dense,
            args.tensor_map_sparse, args.out_bf16, args.workspace_fp32,
            args.tile_ready, args.m, args.n, args.k, args.max_peers));
    }
};

static void sm90_hybrid_block_sparse_bf16_dense_2d_splitk(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& hardware_metadata,
        const torch::Tensor& d,
        const int tile_m,
        const int num_stages,
        const int min_blocks,
        const int wait_count) {
    DG_HOST_ASSERT(a.dim() == 2 && d.dim() == 2);
    DG_HOST_ASSERT(tile_m == 16 || tile_m == 32 || tile_m == 64);
    DG_HOST_ASSERT(min_blocks >= 1);
    const int m = static_cast<int>(a.size(0));
    const int k = static_cast<int>(a.size(1));
    const int n = static_cast<int>(d.size(1));
    DG_HOST_ASSERT(d.size(0) == m && n % 64 == 0 && k % 128 == 0);

    const int block_rows = n / 64;
    const int block_groups = k / 128;
    const int tiles_m = (m + tile_m - 1) / tile_m;
    const int tiles_n = n / 64;
    const int total_tiles = tiles_m * tiles_n;
    const int total_iters = total_tiles * block_groups;
    const int num_sms = device_runtime->get_num_sms();

    const int grid_x = std::min(total_iters, num_sms * min_blocks);
    const int iters_per_cta = std::max(1, total_iters / grid_x);
    const int max_peers = (block_groups + iters_per_cta - 1) / iters_per_cta + 2;

    const int stage_bytes =
        64 * 64 * sizeof(__nv_bfloat16) +
        64 * 32 * sizeof(__nv_bfloat16) +
        tile_m * 128 * sizeof(__nv_bfloat16) +
        128 * sizeof(std::uint32_t);
    const int control_bytes =
        2 * num_stages * sizeof(std::uint64_t) +
        num_stages * sizeof(std::uint64_t);
    const int out_offset = ((num_stages * stage_bytes + control_bytes + 127) / 128) * 128;
    const int out_bytes = tile_m * 64 * sizeof(float);
    const int smem_bytes = out_offset + out_bytes;

    const auto tma_act = make_tma_2d_desc(a, k, m, 128, tile_m, k, 128);
    const auto tma_dense = make_tma_2d_desc(
        dense_values, 64, block_rows * block_groups * 64, 64, 64, 64, 128);
    const auto tma_sparse = make_tma_2d_desc(
        sparse_values, 32, block_rows * block_groups * 64, 32, 64, 32, 64);

    static torch::Tensor cached_ws;
    static torch::Tensor cached_ready;
    const int64_t needed_ws = static_cast<int64_t>(total_tiles) * max_peers * tile_m * 64;
    if (!cached_ws.defined() || cached_ws.device() != a.device() ||
        cached_ws.numel() < needed_ws) {
        cached_ws = torch::empty(
            {needed_ws},
            torch::TensorOptions().dtype(torch::kFloat32).device(a.device()));
    }
    if (!cached_ready.defined() || cached_ready.device() != a.device() ||
        cached_ready.numel() < total_tiles) {
        cached_ready = torch::zeros(
            {total_tiles},
            torch::TensorOptions().dtype(torch::kInt32).device(a.device()));
    }

    const SM90HybridSparseDense2DSplitKRuntime::Args args = {
        .block_selector = block_selector.data_ptr(),
        .hardware_metadata = hardware_metadata.data_ptr(),
        .tensor_map_activation = tma_act,
        .tensor_map_dense = tma_dense,
        .tensor_map_sparse = tma_sparse,
        .out_bf16 = d.data_ptr(),
        .workspace_fp32 = cached_ws.data_ptr(),
        .tile_ready = cached_ready.data_ptr(),
        .m = m,
        .n = n,
        .k = k,
        .max_peers = max_peers,
        .tile_m = tile_m,
        .num_stages = num_stages,
        .min_blocks = min_blocks,
        .wait_count = wait_count,
        .launch_args = LaunchArgs(
            {grid_x, 1},
            160,
            smem_bytes),
    };
    const auto code = SM90HybridSparseDense2DSplitKRuntime::generate(args);
    const auto runtime = compiler->build("sm90_hybrid_sparse_dense_2d_streamk_v5", code);
    SM90HybridSparseDense2DSplitKRuntime::launch(runtime, args);
}

}  // namespace deep_gemm

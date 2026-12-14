#pragma once

#include "../../../../jit/compiler.hpp"
#include "../../../../jit/kernel_runtime.hpp"

namespace deep_gemm {

class SM80HybridSparseCpAsyncRuntime final:
        public LaunchRuntime<SM80HybridSparseCpAsyncRuntime> {
public:
    struct Args {
        void* a;
        void* block_selector;
        void* dense_values;
        void* sparse_values;
        void* hardware_metadata;
        void* masked_m;
        void* d;
        int total_m;
        int n;
        int k;
        int num_experts;
        int capacity;
        int m_blocks;
        int bm;
        int bn;
        int block_n;
        int block_m;
        int num_stages;
        int grouped_mode;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/hybrid_sparse/sm80/cp_async_grouped_gemm.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(
        &deep_gemm::sm80_hybrid_sparse_cp_async_kernel<{}, {}, {}, {}, {}, {}>);
    (void)ptr;
}}
)",
            args.bm, args.bn, args.block_n, args.block_m, args.num_stages, args.grouped_mode);
    }

    static void launch_impl(const KernelHandle& kernel,
                            const LaunchConfigHandle& config, Args args) {
        DG_CUDA_UNIFIED_CHECK(launch_kernel(
            kernel, config,
            args.a, args.block_selector, args.dense_values,
            args.sparse_values, args.hardware_metadata,
            args.masked_m, args.d,
            args.total_m, args.n, args.k,
            args.num_experts, args.capacity, args.m_blocks));
    }
};

static void sm80_hybrid_block_sparse_bf16_cp_async_launch(
        const torch::Tensor& a,
        const torch::Tensor& block_selector,
        const torch::Tensor& dense_values,
        const torch::Tensor& sparse_values,
        const torch::Tensor& hardware_metadata,
        const std::optional<torch::Tensor>& masked_m,
        const torch::Tensor& d,
        const int total_m,
        const int n,
        const int k,
        const int num_experts,
        const int capacity,
        const int block_n,
        const int block_m,
        const int grouped_mode,
        const int tile_m,
        const int num_stages,
        const int tile_n = 64) {
    DG_HOST_ASSERT(tile_m == 32 or tile_m == 64 or tile_m == 128);
    DG_HOST_ASSERT(tile_n == 64 or tile_n == 128);
    DG_HOST_ASSERT(num_stages >= 2 and num_stages <= 4);
    DG_HOST_ASSERT(n % 64 == 0 and k % (64 * block_m) == 0);

    const int num_threads = (tile_m == 128 or tile_n == 128) ? 256 : 128;
    const int n_subs = tile_n / 64;
    const int stage_bytes = tile_m * 64 * 2 + n_subs * 64 * 64 * 2;
    const int epilogue_bytes = tile_m * tile_n * 2;
    const int smem_bytes = std::max(num_stages * stage_bytes, epilogue_bytes);

    const int n_tiles = (n + tile_n - 1) / tile_n;
    const int m_dim = (grouped_mode == 1) ? capacity : total_m;
    const int m_blocks = (m_dim + tile_m - 1) / tile_m;
    const int grid_y = (grouped_mode == 1) ? (num_experts * m_blocks) : m_blocks;

    auto args = SM80HybridSparseCpAsyncRuntime::Args {
        .a = a.data_ptr(),
        .block_selector = block_selector.data_ptr(),
        .dense_values = dense_values.data_ptr(),
        .sparse_values = sparse_values.data_ptr(),
        .hardware_metadata = hardware_metadata.data_ptr(),
        .masked_m = masked_m.has_value() ? masked_m->data_ptr() : nullptr,
        .d = d.data_ptr(),
        .total_m = total_m,
        .n = n,
        .k = k,
        .num_experts = num_experts,
        .capacity = capacity,
        .m_blocks = m_blocks,
        .bm = tile_m,
        .bn = tile_n,
        .block_n = block_n,
        .block_m = block_m,
        .num_stages = num_stages,
        .grouped_mode = grouped_mode,
        .launch_args = LaunchArgs({n_tiles, grid_y}, num_threads, smem_bytes, 1, false),
    };

    const auto kernel_name = fmt::format(
        "sm80_hybrid_sparse_{}_bm{}_bn{}_nm{}_{}_s{}",
        grouped_mode == 1 ? "grouped_masked" : "gemm2d",
        tile_m, tile_n, block_n, block_m, num_stages);
    const auto runtime = compiler->build(
        kernel_name, SM80HybridSparseCpAsyncRuntime::generate(args));
    SM80HybridSparseCpAsyncRuntime::launch(runtime, args);
}

} // namespace deep_gemm

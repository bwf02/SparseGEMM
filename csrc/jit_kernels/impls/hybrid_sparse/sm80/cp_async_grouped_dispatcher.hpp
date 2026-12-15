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
        void* partial_out;
        int total_m;
        int n;
        int k;
        int num_experts;
        int capacity;
        int m_blocks;
        int split_k;
        int bm;
        int bn;
        int block_n;
        int block_m;
        int num_stages;
        int grouped_mode;
        bool use_split_k;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/hybrid_sparse/sm80/cp_async_grouped_gemm.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(
        &deep_gemm::sm80_hybrid_sparse_cp_async_kernel<{}, {}, {}, {}, {}, {}, {}>);
    (void)ptr;
}}
)",
            args.bm, args.bn, args.block_n, args.block_m, args.num_stages,
            args.grouped_mode, args.use_split_k ? "true" : "false");
    }

    static void launch_impl(const KernelHandle& kernel,
                            const LaunchConfigHandle& config, Args args) {
        DG_CUDA_UNIFIED_CHECK(launch_kernel(
            kernel, config,
            args.a, args.block_selector, args.dense_values,
            args.sparse_values, args.hardware_metadata,
            args.masked_m, args.d, args.partial_out,
            args.total_m, args.n, args.k,
            args.num_experts, args.capacity, args.m_blocks, args.split_k));
    }
};

class SM80HybridSparseBk32Runtime final:
        public LaunchRuntime<SM80HybridSparseBk32Runtime> {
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
        int block_n;
        int block_m;
        int grouped_mode;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/hybrid_sparse/sm80/cp_async_grouped_gemm.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(
        &deep_gemm::sm80_hybrid_sparse_bk32_128x128_kernel<{}, {}, {}, 12>);
    (void)ptr;
}}
)",
            args.block_n, args.block_m, args.grouped_mode);
    }

    static void launch_impl(const KernelHandle& kernel,
                            const LaunchConfigHandle& config, Args args) {
#if CUDART_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
#else
        lazy_cuFuncSetAttribute(kernel, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
#endif
        DG_CUDA_UNIFIED_CHECK(launch_kernel(
            kernel, config,
            args.a, args.block_selector, args.dense_values,
            args.sparse_values, args.hardware_metadata,
            args.masked_m, args.d,
            args.total_m, args.n, args.k,
            args.num_experts, args.capacity, args.m_blocks));
    }
};


class SM80HybridSparseBk64Runtime final:
        public LaunchRuntime<SM80HybridSparseBk64Runtime> {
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
        int block_n;
        int block_m;
        int grouped_mode;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/hybrid_sparse/sm80/cp_async_grouped_gemm.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(
        &deep_gemm::sm80_hybrid_sparse_bk64_256x128_kernel<{}, {}, {}, 8>);
    (void)ptr;
}}
)",
            args.block_n, args.block_m, args.grouped_mode);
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

class SM80SplitKReduceRuntime final:
        public LaunchRuntime<SM80SplitKReduceRuntime> {
public:
    struct Args {
        void* partial_out;
        void* d;
        int64_t total_elems;
        int split_k;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args&) {
        return R"(
#include <deep_gemm/impls/hybrid_sparse/sm80/cp_async_grouped_gemm.cuh>

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&deep_gemm::sm80_split_k_reduce_bf16_kernel<0>);
    (void)ptr;
}
)";
    }

    static void launch_impl(const KernelHandle& kernel,
                            const LaunchConfigHandle& config, Args args) {
        DG_CUDA_UNIFIED_CHECK(launch_kernel(
            kernel, config,
            args.partial_out, args.d, args.total_elems, args.split_k));
    }
};

static torch::Tensor& get_sm80_splitk_workspace(int64_t required_floats, const torch::Device& device) {
    static torch::Tensor workspace;
    if (!workspace.defined() || workspace.device() != device || workspace.numel() < required_floats) {
        workspace = torch::empty({required_floats}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    }
    return workspace;
}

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

    // On SM80 (A100, 164 KB SMEM), route large-M Prefill to 256x128 BK=64 3-stage (144 KB SMEM, 0 spills, 0 bank conflicts)
    if (tile_m == 128 and tile_n == 128) {
        const auto arch_pair = device_runtime->get_arch_pair();
        const int num_sms = device_runtime->get_num_sms();
        const int m_blocks_256 = (m_dim + 255) / 256;
        const int ctas_256 = n_tiles * ((grouped_mode == 1) ? (num_experts * m_blocks_256) : m_blocks_256);
        if (arch_pair.first == 8 and arch_pair.second == 0 and m_dim >= 256 and ctas_256 >= num_sms) {
            const int bk64_smem = 147456; // 144 KB
            const int grid_y = (grouped_mode == 1) ? (num_experts * m_blocks_256) : m_blocks_256;
            auto bargs = SM80HybridSparseBk64Runtime::Args {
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
                .m_blocks = m_blocks_256,
                .block_n = block_n,
                .block_m = block_m,
                .grouped_mode = grouped_mode,
                .launch_args = LaunchArgs({n_tiles, grid_y}, 256, bk64_smem, 1, false),
            };
            const auto kernel_name = fmt::format(
                "sm80_hybrid_sparse_bk64_{}_bm256_bn128_nm{}_{}_s3",
                grouped_mode == 1 ? "grouped_masked" : "gemm2d",
                block_n, block_m);
            const auto runtime = compiler->build(
                kernel_name, SM80HybridSparseBk64Runtime::generate(bargs));
            SM80HybridSparseBk64Runtime::launch(runtime, bargs);
            return;
        }
        const int bk32_smem = 49152;
        const int grid_y = (grouped_mode == 1) ? (num_experts * m_blocks) : m_blocks;
        auto bargs = SM80HybridSparseBk32Runtime::Args {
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
            .block_n = block_n,
            .block_m = block_m,
            .grouped_mode = grouped_mode,
            .launch_args = LaunchArgs({n_tiles, grid_y}, 256, bk32_smem, 1, false),
        };
        const auto kernel_name = fmt::format(
            "sm80_hybrid_sparse_bk32_{}_bm128_bn128_nm{}_{}_s3",
            grouped_mode == 1 ? "grouped_masked" : "gemm2d",
            block_n, block_m);
        const auto runtime = compiler->build(
            kernel_name, SM80HybridSparseBk32Runtime::generate(bargs));
        SM80HybridSparseBk32Runtime::launch(runtime, bargs);
        return;
    }

    // Auto Split-K for under-saturated small-M tall-K 2D GEMM (e.g., FFN down_proj)
    int split_k = 1;
    if (grouped_mode == 0) {
        const int base_ctas = n_tiles * m_blocks;
        const int num_sms = device_runtime->get_num_sms();
        const int total_k_blocks = k / 64;
        if (base_ctas < 2 * num_sms && total_k_blocks >= 32) {
            int target_sk = (2 * num_sms + base_ctas - 1) / base_ctas;
            int max_sk = std::min(8, total_k_blocks / 16);
            // Round to power-of-2-friendly factor <= max_sk
            split_k = std::max(1, std::min(target_sk, max_sk));
        }
    }
    const bool use_split_k = (split_k > 1);
    void* partial_ptr = nullptr;
    if (use_split_k) {
        const int64_t req = static_cast<int64_t>(split_k) * total_m * n;
        partial_ptr = get_sm80_splitk_workspace(req, a.device()).data_ptr();
    }

    const int grid_y = (grouped_mode == 1)
        ? (num_experts * m_blocks)
        : (m_blocks * split_k);

    auto args = SM80HybridSparseCpAsyncRuntime::Args {
        .a = a.data_ptr(),
        .block_selector = block_selector.data_ptr(),
        .dense_values = dense_values.data_ptr(),
        .sparse_values = sparse_values.data_ptr(),
        .hardware_metadata = hardware_metadata.data_ptr(),
        .masked_m = masked_m.has_value() ? masked_m->data_ptr() : nullptr,
        .d = d.data_ptr(),
        .partial_out = partial_ptr,
        .total_m = total_m,
        .n = n,
        .k = k,
        .num_experts = num_experts,
        .capacity = capacity,
        .m_blocks = m_blocks,
        .split_k = split_k,
        .bm = tile_m,
        .bn = tile_n,
        .block_n = block_n,
        .block_m = block_m,
        .num_stages = num_stages,
        .grouped_mode = grouped_mode,
        .use_split_k = use_split_k,
        .launch_args = LaunchArgs({n_tiles, grid_y}, num_threads, smem_bytes, 1, false),
    };

    const auto kernel_name = fmt::format(
        "sm80_hybrid_sparse_{}_bm{}_bn{}_nm{}_{}_s{}{}",
        grouped_mode == 1 ? "grouped_masked" : "gemm2d",
        tile_m, tile_n, block_n, block_m, num_stages,
        use_split_k ? "_splitk" : "");
    const auto runtime = compiler->build(
        kernel_name, SM80HybridSparseCpAsyncRuntime::generate(args));
    SM80HybridSparseCpAsyncRuntime::launch(runtime, args);

    if (use_split_k) {
        const int64_t total_elems = static_cast<int64_t>(total_m) * n;
        const int threads = 256;
        const int blocks = static_cast<int>((total_elems / 4 + threads - 1) / threads);
        auto rargs = SM80SplitKReduceRuntime::Args {
            .partial_out = partial_ptr,
            .d = d.data_ptr(),
            .total_elems = total_elems,
            .split_k = split_k,
            .launch_args = LaunchArgs(blocks, threads, 0, 1, false),
        };
        const auto rruntime = compiler->build(
            "sm80_split_k_reduce_bf16", SM80SplitKReduceRuntime::generate(rargs));
        SM80SplitKReduceRuntime::launch(rruntime, rargs);
    }
}

} // namespace deep_gemm

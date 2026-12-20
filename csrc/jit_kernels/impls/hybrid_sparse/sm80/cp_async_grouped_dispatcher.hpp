#pragma once

#include <unordered_set>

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
        bool use_aep;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/hybrid_sparse/sm80/cp_async_grouped_gemm.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(
        &deep_gemm::sm80_hybrid_sparse_cp_async_kernel<{}, {}, {}, {}, {}, {}, {}, {}>);
    (void)ptr;
}}
)",
            args.bm, args.bn, args.block_n, args.block_m, args.num_stages,
            args.grouped_mode, args.use_split_k ? "true" : "false",
            args.use_aep ? "true" : "false");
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
        static std::unordered_set<const void*> configured_kernels;
        const void* key = reinterpret_cast<const void*>(kernel);
        if (configured_kernels.find(key) == configured_kernels.end()) {
#if CUDART_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
#else
            lazy_cuFuncSetAttribute(kernel, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
#endif
            configured_kernels.insert(key);
        }
        DG_CUDA_UNIFIED_CHECK(launch_kernel(
            kernel, config,
            args.a, args.block_selector, args.dense_values,
            args.sparse_values, args.hardware_metadata,
            args.masked_m, args.d,
            args.total_m, args.n, args.k,
            args.num_experts, args.capacity, args.m_blocks));
    }
};

class SM80HybridSparseBk64S3Runtime final : public LaunchRuntime<SM80HybridSparseBk64S3Runtime> {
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
        int min_blocks;
        int block_n;
        int block_m;
        int grouped_mode;
        bool use_split_k;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/hybrid_sparse/sm80/cp_async_grouped_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(
        &deep_gemm::sm80_hybrid_sparse_bk64_s3_kernel<{}, {}, {}, {}, {}, {}>);
    (void)ptr;
}}
)",
            args.bm, args.min_blocks, args.block_n, args.block_m,
            args.grouped_mode, args.use_split_k ? "true" : "false");
    }

    static void launch_impl(const KernelHandle& kernel,
                            const LaunchConfigHandle& config, Args args) {
        DG_CUDA_UNIFIED_CHECK(launch_kernel(
            kernel, config,
            args.a, args.block_selector, args.dense_values, args.sparse_values,
            args.hardware_metadata, args.masked_m, args.d, args.partial_out,
            args.total_m, args.n, args.k, args.num_experts, args.capacity,
            args.m_blocks, args.split_k));
    }
};

class SM80SplitKReduceRuntime final : public LaunchRuntime<SM80SplitKReduceRuntime> {
public:
    struct Args {
        void* partial_out;
        void* d;
        int64_t total_elems;
        int split_k;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return R"(
#include <deep_gemm/impls/hybrid_sparse/sm80/cp_async_grouped_gemm.cuh>

using namespace deep_gemm;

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


class SM80Dense2DV6Runtime final : public LaunchRuntime<SM80Dense2DV6Runtime> {
public:
    struct Args {
        void* a;
        void* block_selector;
        void* dense_values;
        void* sparse_values;
        void* hardware_metadata;
        void* d;
        void* partial_out;
        void* tile_arrive;
        void* tile_ready;
        int total_m;
        int n;
        int k;
        int m_blocks;
        int n_tiles;
        int dp_tiles;
        int sk_param;
        int max_peers;
        int group_m;
        int bm;
        int bn;
        int num_stages;
        int min_blocks;
        int sched_mode;
        bool full_tile;
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/hybrid_sparse/sm80/cp_async_grouped_gemm.cuh>

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(
        &deep_gemm::sm80_v6::sm80_dense2d_v6_kernel<{}, {}, {}, {}, {}, {}>);
    (void)ptr;
}}
)",
            args.bm, args.bn, args.num_stages, args.min_blocks,
            args.sched_mode, args.full_tile ? "true" : "false");
    }

    static void launch_impl(const KernelHandle& kernel,
                            const LaunchConfigHandle& config, Args args) {
        static std::unordered_set<const void*> configured_kernels;
        const void* key = reinterpret_cast<const void*>(kernel);
        if (configured_kernels.find(key) == configured_kernels.end()) {
#if CUDART_VERSION >= 12080 and defined(DG_JIT_USE_RUNTIME_API)
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
#else
            lazy_cuFuncSetAttribute(kernel, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
#endif
            configured_kernels.insert(key);
        }
        DG_CUDA_UNIFIED_CHECK(launch_kernel(
            kernel, config,
            args.a, args.block_selector, args.dense_values, args.sparse_values,
            args.hardware_metadata, args.d, args.partial_out,
            args.tile_arrive, args.tile_ready,
            args.total_m, args.n, args.k, args.m_blocks, args.n_tiles,
            args.dp_tiles, args.sk_param, args.max_peers, args.group_m));
    }
};

static std::pair<void*, void*> get_sm80_v6_counters(int required_tiles, const torch::Device& device) {
    static torch::Tensor tile_arrive;
    static torch::Tensor tile_ready;
    const int alloc_tiles = std::max(required_tiles, 32768);
    if (!tile_arrive.defined() || tile_arrive.device() != device || tile_arrive.numel() < required_tiles) {
        tile_arrive = torch::zeros({alloc_tiles}, torch::TensorOptions().dtype(torch::kInt32).device(device));
        tile_ready  = torch::zeros({alloc_tiles}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    }
    return {tile_arrive.data_ptr(), tile_ready.data_ptr()};
}

struct SM80L2PersistState {
    size_t cur_limit = 0;
    const void* cur_ptr = nullptr;
    size_t cur_win = 0;
    cudaStream_t cur_stream = nullptr;
};

static SM80L2PersistState& get_sm80_l2_state() {
    static SM80L2PersistState st;
    return st;
}

static bool is_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
           status != cudaStreamCaptureStatusNone;
}

static void reset_sm80_l2_persist_impl() {
    auto& st = get_sm80_l2_state();
    if (st.cur_win != 0 || st.cur_limit != 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        if (is_stream_capturing(stream)) {
            return;
        }
        cudaStreamAttrValue attr = {};
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        if (st.cur_limit != 0) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
            st.cur_limit = 0;
        }
        st.cur_ptr = nullptr;
        st.cur_win = 0;
        st.cur_stream = nullptr;
    }
}

static void configure_sm80_l2_persist_a(const void* a_ptr, size_t a_bytes, bool enable) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (is_stream_capturing(stream)) {
        return;
    }
    if (!enable) {
        reset_sm80_l2_persist_impl();
        return;
    }
    auto& st = get_sm80_l2_state();
    const size_t win = std::min(a_bytes, static_cast<size_t>(16ULL * 1024 * 1024));
    if (st.cur_limit != win) {
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, win);
        st.cur_limit = win;
    }
    if (st.cur_ptr != a_ptr || st.cur_win != win || st.cur_stream != stream) {
        cudaStreamAttrValue attr = {};
        attr.accessPolicyWindow.base_ptr  = const_cast<void*>(a_ptr);
        attr.accessPolicyWindow.num_bytes = win;
        attr.accessPolicyWindow.hitRatio  = 1.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        st.cur_ptr = a_ptr;
        st.cur_win = win;
        st.cur_stream = stream;
    }
}

static torch::Tensor& get_sm80_splitk_workspace(int64_t required_floats, const torch::Device& device) {
    static torch::Tensor workspace;
    if (!workspace.defined() || workspace.device() != device || workspace.numel() < required_floats) {
        workspace = torch::empty({required_floats}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    }
    return workspace;
}

static void launch_sm80_splitk_reduce(void* partial_ptr, void* d_ptr, int64_t total_elems, int split_k) {
    const int threads = 256;
    const int blocks = static_cast<int>((total_elems / 4 + threads - 1) / threads);
    auto rargs = SM80SplitKReduceRuntime::Args {
        .partial_out = partial_ptr,
        .d = d_ptr,
        .total_elems = total_elems,
        .split_k = split_k,
        .launch_args = LaunchArgs(blocks, threads, 0, 1, false),
    };
    const auto rruntime = compiler->build(
        "sm80_split_k_reduce_bf16", SM80SplitKReduceRuntime::generate(rargs));
    SM80SplitKReduceRuntime::launch(rruntime, rargs);
}

static int compute_auto_split_k(int grouped_mode, int base_ctas, int num_sms, int k, int block_m, int split_k_override) {
    if (grouped_mode != 0) return 1;
    const int total_groups = k / (64 * block_m);
    const int max_legal_sk = std::max(1, total_groups / 2);
    if (split_k_override > 0) {
        return std::max(1, std::min(split_k_override, std::min(16, max_legal_sk)));
    }
    if (base_ctas < 2 * num_sms && total_groups >= 8) {
        int target_sk = (2 * num_sms + base_ctas - 1) / base_ctas;
        int max_sk = std::min(8, max_legal_sk);
        return std::max(1, std::min(target_sk, max_sk));
    }
    return 1;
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
        const int tile_n = 64,
        const int split_k_override = 0,
        const int sched_mode = -1,
        const int dp_tiles_arg = -1,
        const int sk_param_arg = 0,
        const int group_m_arg = 8,
        const bool l2_persist_a = false) {
    DG_HOST_ASSERT(tile_m == 32 or tile_m == 64 or tile_m == 128 or tile_m == 192 or tile_m == 256);
    DG_HOST_ASSERT(tile_n == 64 or tile_n == 128 or tile_n == 256);
    DG_HOST_ASSERT(num_stages >= 2 and num_stages <= 4);
    DG_HOST_ASSERT(n % 64 == 0 and k % (64 * block_m) == 0);

    const auto arch_pair = device_runtime->get_arch_pair();
    const int num_sms = device_runtime->get_num_sms();
    const int n_tiles = (n + tile_n - 1) / tile_n;
    const int m_dim = (grouped_mode == 1) ? capacity : total_m;

    // Configure or reset SM80 persisting L2 window for 2D activation matrix A
    if (arch_pair.first == 8 and arch_pair.second == 0) {
        configure_sm80_l2_persist_a(
            a.data_ptr(),
            static_cast<size_t>(a.numel()) * 2,
            (grouped_mode == 0) and l2_persist_a);
    }

    // SM80 (A100, 164 KB SMEM) Scoped Zero-Spill V6 2D HiBNM (1:2 64x64) path:
    // Supports BM in {64, 128, 192, 256}, BN in {64, 128, 256}, 3/4-stage, Pure DP + Uniform L2 Split-K + Hybrid Stream-K!
    if (arch_pair.first == 8 and arch_pair.second == 0 and grouped_mode == 0 and
        block_n == 1 and block_m == 2 and (k / 64) <= 512 and
        ((tile_n == 64 and (tile_m == 128 or tile_m == 256) and sched_mode >= 0) or
         ((tile_n == 128 or tile_n == 256) and (tile_m == 64 or tile_m == 128 or tile_m == 192 or tile_m == 256)))) {
        const int eff_bm = tile_m;
        const int eff_bn = (tile_n == 64) ? 64 : ((eff_bm == 128 and tile_n == 256) ? 256 : 128);
        const int eff_stages = ((eff_bn == 64 and num_stages == 4) or (eff_bm == 128 and eff_bn == 128 and num_stages == 4)) ? 4 : 3;
        const int min_blocks = (eff_bm == 64 or (eff_bm == 128 and eff_bn == 64 and eff_stages == 3)) ? 2 : 1;
        const int eff_m_blocks = (total_m + eff_bm - 1) / eff_bm;
        const int eff_n_tiles  = (n + eff_bn - 1) / eff_bn;
        const int total_tiles  = eff_m_blocks * eff_n_tiles;
        const bool full_tile   = (total_m % eff_bm == 0) and (n % eff_bn == 0);
        const int group_m      = (group_m_arg > 0) ? group_m_arg : 8;

        int eff_sched = sched_mode;
        int eff_dp_tiles = dp_tiles_arg;
        int eff_sk_param = sk_param_arg;
        if (eff_sched < 0) {
            const int auto_sk = compute_auto_split_k(0, total_tiles, num_sms, k, block_m, split_k_override);
            if (auto_sk > 1) {
                eff_sched = 1;
                eff_dp_tiles = 0;
                eff_sk_param = auto_sk;
            } else {
                eff_sched = 0;
                eff_dp_tiles = total_tiles;
                eff_sk_param = 0;
            }
        }

        int active_tiles = 0;
        int max_peers = 0;
        std::pair<int, int> grid_dim = {eff_n_tiles, eff_m_blocks};
        if (eff_sched == 0) {
            eff_dp_tiles = total_tiles;
            eff_sk_param = 0;
            grid_dim = {eff_n_tiles, eff_m_blocks};
        } else if (eff_sched == 1) {
            DG_HOST_ASSERT(eff_sk_param >= 2);
            active_tiles = total_tiles;
            max_peers = eff_sk_param - 1;
            grid_dim = {eff_n_tiles, eff_m_blocks * eff_sk_param};
        } else {
            DG_HOST_ASSERT(eff_sched == 2);
            active_tiles = total_tiles - eff_dp_tiles;
            DG_HOST_ASSERT(active_tiles > 0 and eff_sk_param > 0);
            DG_HOST_ASSERT(static_cast<int64_t>(active_tiles) * (k / 128) >= eff_sk_param);
            max_peers = (eff_sk_param + active_tiles - 1) / active_tiles + 2;
            grid_dim = {eff_dp_tiles + eff_sk_param, 1};
        }

        void* partial_ptr = nullptr;
        void* arrive_ptr  = nullptr;
        void* ready_ptr   = nullptr;
        if (eff_sched >= 1) {
            const int64_t req_floats = static_cast<int64_t>(std::max(active_tiles, 1)) * std::max(max_peers, 1) * eff_bm * eff_bn;
            partial_ptr = get_sm80_splitk_workspace(req_floats, a.device()).data_ptr();
            auto ctrs = get_sm80_v6_counters(active_tiles, a.device());
            arrive_ptr = ctrs.first;
            ready_ptr  = ctrs.second;
        }

        const int stage_smem = eff_stages * (eff_bm * 64 * 2 + (eff_bn / 64) * 8192) + 4096;
        const int epi_smem   = eff_bm * (eff_bn + 8) * 2 + 4096;
        const int smem_bytes = std::max(stage_smem, epi_smem);

        auto vargs = SM80Dense2DV6Runtime::Args {
            .a = a.data_ptr(),
            .block_selector = block_selector.data_ptr(),
            .dense_values = dense_values.data_ptr(),
            .sparse_values = sparse_values.data_ptr(),
            .hardware_metadata = hardware_metadata.data_ptr(),
            .d = d.data_ptr(),
            .partial_out = partial_ptr,
            .tile_arrive = arrive_ptr,
            .tile_ready = ready_ptr,
            .total_m = total_m,
            .n = n,
            .k = k,
            .m_blocks = eff_m_blocks,
            .n_tiles = eff_n_tiles,
            .dp_tiles = eff_dp_tiles,
            .sk_param = eff_sk_param,
            .max_peers = max_peers,
            .group_m = group_m,
            .bm = eff_bm,
            .bn = eff_bn,
            .num_stages = eff_stages,
            .min_blocks = min_blocks,
            .sched_mode = eff_sched,
            .full_tile = full_tile,
            .launch_args = LaunchArgs(grid_dim, 256, smem_bytes, 1, false),
        };
        const auto kernel_name = fmt::format(
            "sm80_dense2d_v6_bm{}_bn{}_s{}_m{}_{}",
            eff_bm, eff_bn, eff_stages, eff_sched, full_tile ? "full" : "tail");
        const auto runtime = compiler->build(kernel_name, SM80Dense2DV6Runtime::generate(vargs));
        SM80Dense2DV6Runtime::launch(runtime, vargs);
        return;
    }

    // SM80 (A100, 164 KB SMEM) unified 3-stage BK=64 path for BN=128 and BM in {64, 128, 256}!
    if (arch_pair.first == 8 and arch_pair.second == 0 and tile_n == 128 and (tile_m == 64 or tile_m == 128 or tile_m == 192 or tile_m == 256)) {
        int eff_bm = tile_m;
        // For MoE Masked (grouped_mode == 1), auto-promote 128 -> 256 when capacity >= 512 and enough CTAs fill 108 SMs!
        if (grouped_mode == 1 and eff_bm == 128 and m_dim >= 512) {
            const int m_blocks_256 = (m_dim + 255) / 256;
            if (n_tiles * num_experts * m_blocks_256 >= num_sms) {
                eff_bm = 256;
            }
        }
        const int eff_m_blocks = (m_dim + eff_bm - 1) / eff_bm;
        const int base_ctas = n_tiles * eff_m_blocks;
        const int split_k = compute_auto_split_k(grouped_mode, base_ctas, num_sms, k, block_m, split_k_override);
        const bool use_split_k = (split_k > 1);
        void* partial_ptr = use_split_k
            ? get_sm80_splitk_workspace(static_cast<int64_t>(split_k) * total_m * n, a.device()).data_ptr()
            : nullptr;

        const int min_blocks = (eff_bm == 64) ? 2 : 1;
        const int stage_smem = 3 * (eff_bm * 64 * 2 + 2 * 64 * 64 * 2) + 7168;
        const int epi_smem = use_split_k ? (eff_bm * 136 * 4) : (eff_bm * 136 * 2);
        const int smem_bytes = std::max(stage_smem, epi_smem);
        const int grid_y = (grouped_mode == 1) ? (num_experts * eff_m_blocks) : (eff_m_blocks * split_k);

        auto bargs = SM80HybridSparseBk64S3Runtime::Args {
            .a = a.data_ptr(), .block_selector = block_selector.data_ptr(),
            .dense_values = dense_values.data_ptr(), .sparse_values = sparse_values.data_ptr(),
            .hardware_metadata = hardware_metadata.data_ptr(),
            .masked_m = masked_m.has_value() ? masked_m->data_ptr() : nullptr,
            .d = d.data_ptr(), .partial_out = partial_ptr,
            .total_m = total_m, .n = n, .k = k, .num_experts = num_experts,
            .capacity = capacity, .m_blocks = eff_m_blocks, .split_k = split_k,
            .bm = eff_bm, .min_blocks = min_blocks,
            .block_n = block_n, .block_m = block_m,
            .grouped_mode = grouped_mode, .use_split_k = use_split_k,
            .launch_args = LaunchArgs({n_tiles, grid_y}, 256, smem_bytes, 1, false),
        };
        const auto kernel_name = fmt::format(
            "sm80_hybrid_sparse_bk64s3_{}_bm{}_bn128_nm{}_{}{}",
            grouped_mode == 1 ? "grouped_masked" : (grouped_mode == 2 ? "grouped_contiguous" : "gemm2d"),
            eff_bm, block_n, block_m, use_split_k ? "_splitk" : "");
        const auto runtime = compiler->build(kernel_name, SM80HybridSparseBk64S3Runtime::generate(bargs));
        SM80HybridSparseBk64S3Runtime::launch(runtime, bargs);
        if (use_split_k) {
            launch_sm80_splitk_reduce(partial_ptr, d.data_ptr(), static_cast<int64_t>(total_m) * n, split_k);
        }
        return;
    }

    // SM86/SM89 (100 KB SMEM) 128x128 BK=32 3-stage path
    const int eff_tm = (tile_m == 256) ? 128 : tile_m;
    const int m_blocks = (m_dim + eff_tm - 1) / eff_tm;
    if (eff_tm == 128 and tile_n == 128 and split_k_override <= 1) {
        const int bk32_smem = 49152;
        const int grid_y = (grouped_mode == 1) ? (num_experts * m_blocks) : m_blocks;
        auto bargs = SM80HybridSparseBk32Runtime::Args {
            .a = a.data_ptr(), .block_selector = block_selector.data_ptr(),
            .dense_values = dense_values.data_ptr(), .sparse_values = sparse_values.data_ptr(),
            .hardware_metadata = hardware_metadata.data_ptr(),
            .masked_m = masked_m.has_value() ? masked_m->data_ptr() : nullptr,
            .d = d.data_ptr(), .total_m = total_m, .n = n, .k = k,
            .num_experts = num_experts, .capacity = capacity, .m_blocks = m_blocks,
            .block_n = block_n, .block_m = block_m, .grouped_mode = grouped_mode,
            .launch_args = LaunchArgs({n_tiles, grid_y}, 256, bk32_smem, 1, false),
        };
        const auto kernel_name = fmt::format(
            "sm80_hybrid_sparse_bk32_{}_bm128_bn128_nm{}_{}_s3",
            grouped_mode == 1 ? "grouped_masked" : (grouped_mode == 2 ? "grouped_contiguous" : "gemm2d"), block_n, block_m);
        const auto runtime = compiler->build(kernel_name, SM80HybridSparseBk32Runtime::generate(bargs));
        SM80HybridSparseBk32Runtime::launch(runtime, bargs);
        return;
    }

    const int num_threads = (eff_tm == 128 or tile_n == 128) ? 256 : 128;
    const int n_subs = tile_n / 64;
    const int stage_bytes = eff_tm * 64 * 2 + n_subs * 64 * 64 * 2;
    const int epilogue_bytes = eff_tm * tile_n * 2;
    const int smem_bytes = std::max(num_stages * stage_bytes, epilogue_bytes);

    const int base_ctas = n_tiles * m_blocks;
    const int split_k = compute_auto_split_k(grouped_mode, base_ctas, num_sms, k, block_m, split_k_override);
    const bool use_split_k = (split_k > 1);
    void* partial_ptr = use_split_k ? get_sm80_splitk_workspace(static_cast<int64_t>(split_k) * total_m * n, a.device()).data_ptr() : nullptr;

    const char* aep_env = std::getenv("SPARSE_GEMM_SM80_AEP");
    const bool aep_enabled = (aep_env == nullptr) || (std::string(aep_env) != "0");
    const bool use_aep = aep_enabled && (grouped_mode == 1) && !use_split_k &&
                         (eff_tm == 32) && (tile_n == 64) && (num_experts <= 256);
    const int grid_x = use_aep ? (num_sms * 4) : n_tiles;
    const int grid_y = use_aep ? 1 : ((grouped_mode == 1) ? (num_experts * m_blocks) : (m_blocks * split_k));
    auto args = SM80HybridSparseCpAsyncRuntime::Args {
        .a = a.data_ptr(), .block_selector = block_selector.data_ptr(),
        .dense_values = dense_values.data_ptr(), .sparse_values = sparse_values.data_ptr(),
        .hardware_metadata = hardware_metadata.data_ptr(),
        .masked_m = masked_m.has_value() ? masked_m->data_ptr() : nullptr,
        .d = d.data_ptr(), .partial_out = partial_ptr,
        .total_m = total_m, .n = n, .k = k, .num_experts = num_experts,
        .capacity = capacity, .m_blocks = m_blocks, .split_k = split_k,
        .bm = eff_tm, .bn = tile_n, .block_n = block_n, .block_m = block_m,
        .num_stages = num_stages, .grouped_mode = grouped_mode,
        .use_split_k = use_split_k, .use_aep = use_aep,
        .launch_args = LaunchArgs({grid_x, grid_y}, num_threads, smem_bytes, 1, false),
    };

    const auto kernel_name = fmt::format(
        "sm80_hybrid_sparse_{}_bm{}_bn{}_nm{}_{}_s{}{}{}",
        grouped_mode == 1 ? "grouped_masked" : (grouped_mode == 2 ? "grouped_contiguous" : "gemm2d"),
        eff_tm, tile_n, block_n, block_m, num_stages,
        use_split_k ? "_splitk" : "",
        use_aep ? "_aep" : "");
    const auto runtime = compiler->build(kernel_name, SM80HybridSparseCpAsyncRuntime::generate(args));
    SM80HybridSparseCpAsyncRuntime::launch(runtime, args);
    if (use_split_k) launch_sm80_splitk_reduce(partial_ptr, d.data_ptr(), static_cast<int64_t>(total_m) * n, split_k);
}

} // namespace deep_gemm

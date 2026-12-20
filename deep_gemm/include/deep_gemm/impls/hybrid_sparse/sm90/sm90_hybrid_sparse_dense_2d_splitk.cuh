#pragma once

// Dedicated Hopper (SM90a) 2D HiBNM (1:2) Dense-LLM Stream-K GEMM kernel (v5):
// Based on winning v3 (BK=128, 160 threads, 2-4 CTAs/SM, TMA-first, Stream-K in-kernel reduce)
// + Epilogue SMEM reuse (fits num_stages=4 at M=64 mb=2 -> 230KB < 228KB? wait: 4*29184=116.7KB -> 233.4KB <= 233.47KB!)
// + Configurable kWaitCount (0 vs 1) to maximize prefetch depth when num_stages=3

#ifndef CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#endif
#include <deep_gemm/impls/hybrid_sparse/sm90/sm90_hybrid_sparse_wgmma_tma_fused_stsm.cuh>

template <int kTileM>
struct Dense2DSparseMMASelector;

template <>
struct Dense2DSparseMMASelector<16> {
    using type = cute::SM90::GMMA::SPARSE::GMMA_64x16x32_F32BF16BF16_SS<
        cute::GMMA::Major::K, cute::GMMA::Major::K>;
};

template <>
struct Dense2DSparseMMASelector<32> {
    using type = cute::SM90::GMMA::SPARSE::GMMA_64x32x32_F32BF16BF16_SS<
        cute::GMMA::Major::K, cute::GMMA::Major::K>;
};

template <>
struct Dense2DSparseMMASelector<64> {
    using type = cute::SM90::GMMA::SPARSE::GMMA_64x64x32_F32BF16BF16_SS<
        cute::GMMA::Major::K, cute::GMMA::Major::K>;
};

template <int kTileM, size_t... I>
__device__ __forceinline__ void dense2d_sparse_wgmma_impl(
        const unsigned long long desc_a, const unsigned long long desc_b,
        float* accumulator, const unsigned metadata, const bool accumulate,
        cute::index_sequence<I...>) {
    using SparseMMA = typename Dense2DSparseMMASelector<kTileM>::type;
    SparseMMA::fma(
        desc_a, desc_b, accumulator[I]..., metadata,
        accumulate ? cute::GMMA::ScaleOut::One : cute::GMMA::ScaleOut::Zero);
}

template <int kTileM>
__device__ __forceinline__ void dense2d_sparse_wgmma(
        const unsigned long long desc_a, const unsigned long long desc_b,
        float* accumulator, const unsigned metadata, const bool accumulate) {
    dense2d_sparse_wgmma_impl<kTileM>(
        desc_a, desc_b, accumulator, metadata, accumulate,
        cute::make_index_sequence<kTileM / 2>{});
}

template <int kPipelineStages>
__device__ __forceinline__ void dense2d_advance_pipeline(int& stage, unsigned& phase) {
    stage = (stage == kPipelineStages - 1) ? 0 : (stage + 1);
    phase ^= (stage == 0);
}

__device__ __host__ __forceinline__ int dense2d_cta_of_iter(
        const int iter, const int iters_per_cta, const int extra) {
    const int big_total = extra * (iters_per_cta + 1);
    if (iter < big_total) {
        return iter / (iters_per_cta + 1);
    }
    return extra + (iter - big_total) / iters_per_cta;
}

template <int kTileM, int kPipelineStages, int kMinBlocks, int kWaitCount>
__global__ __launch_bounds__(160, kMinBlocks)
void sm90_hybrid_sparse_dense_2d_splitk_kernel(
        const long long* __restrict__ block_selector,
        const unsigned* __restrict__ hardware_metadata,
        const __grid_constant__ cute::TmaDescriptor tensor_map_activation,
        const __grid_constant__ cute::TmaDescriptor tensor_map_dense,
        const __grid_constant__ cute::TmaDescriptor tensor_map_sparse,
        __nv_bfloat16* __restrict__ out_bf16,
        float* __restrict__ workspace_fp32,
        int* __restrict__ tile_ready,
        const int m, const int n, const int k, const int max_peers) {
    constexpr int kTileN = 64;
    constexpr int kAccumCount = kTileM / 2;

    constexpr int kDenseWeightBytes = 64 * 64 * sizeof(__nv_bfloat16);   // 8192 B
    constexpr int kSparseWeightBytes = 64 * 32 * sizeof(__nv_bfloat16);  // 4096 B
    constexpr int kActivationBytes = kTileM * 128 * sizeof(__nv_bfloat16);
    constexpr int kMetadataBytes = 128 * sizeof(unsigned);               // 512 B
    constexpr int kStageBytes =
        kDenseWeightBytes + kSparseWeightBytes + kActivationBytes + kMetadataBytes;
    constexpr int kTmaTxBytes =
        kDenseWeightBytes + kSparseWeightBytes + kActivationBytes;

    constexpr int kControlBytes =
        2 * kPipelineStages * sizeof(Barrier) +
        kPipelineStages * sizeof(unsigned long long);
    constexpr int kOutOffset =
        ((kPipelineStages * kStageBytes + kControlBytes + 127) / 128) * 128;

    const int block_groups = k / 128;
    const int tiles_m = (m + kTileM - 1) / kTileM;
    const int tiles_n = n / kTileN;
    const int total_tiles = tiles_m * tiles_n;
    const int total_iters = total_tiles * block_groups;
    const int num_ctas = static_cast<int>(gridDim.x);
    const int cta_id = static_cast<int>(blockIdx.x);

    const int iters_per_cta = total_iters / num_ctas;
    const int extra = total_iters - iters_per_cta * num_ctas;
    const int iter_start = cta_id * iters_per_cta + (cta_id < extra ? cta_id : extra);
    const int iter_end = iter_start + iters_per_cta + (cta_id < extra ? 1 : 0);
    if (iter_start >= iter_end) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    extern __shared__ __align__(1024) unsigned char smem[];
    auto stage_base = [&](const int s) { return smem + s * kStageBytes; };
    auto smem_dense = [&](const int s) { return reinterpret_cast<__nv_bfloat16*>(stage_base(s)); };
    auto smem_sparse = [&](const int s) { return reinterpret_cast<__nv_bfloat16*>(stage_base(s) + kDenseWeightBytes); };
    auto smem_act = [&](const int s) { return reinterpret_cast<__nv_bfloat16*>(stage_base(s) + kDenseWeightBytes + kSparseWeightBytes); };
    auto smem_meta = [&](const int s) { return reinterpret_cast<unsigned*>(stage_base(s) + kDenseWeightBytes + kSparseWeightBytes + kActivationBytes); };

    auto full_barrier = reinterpret_cast<Barrier*>(smem + kPipelineStages * kStageBytes);
    auto empty_barrier = full_barrier + kPipelineStages;
    auto stage_sel = reinterpret_cast<volatile unsigned long long*>(empty_barrier + kPipelineStages);

    if (warp == 4 && lane == 0) {
#pragma unroll
        for (int s = 0; s < kPipelineStages; ++s) {
            full_barrier[s].init(1);
            empty_barrier[s].init(4);
        }
        cutlass::arch::fence_barrier_init();
    }
    if (warp == 4 && cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_activation);
        cute::prefetch_tma_descriptor(&tensor_map_dense);
        cute::prefetch_tma_descriptor(&tensor_map_sparse);
    }
    __syncthreads();

    if (warp == 4) {
        const bool is_leader = cute::elect_one_sync();
        int stage = 0;
        unsigned phase = 0;

        int iter = iter_start;
        while (iter < iter_end) {
            const int tile_idx = iter / block_groups;
            const int bg_start = iter - tile_idx * block_groups;
            const int tile_end_iter = (tile_idx + 1) * block_groups;
            const int iter_next = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
            const int bg_end = iter_next - tile_idx * block_groups;

            const int tile_n = tile_idx / tiles_m;
            const int tile_m = tile_idx - tile_n * tiles_m;
            const int m_base = tile_m * kTileM;
            const long long row_bg_base = static_cast<long long>(tile_n) * block_groups;

#pragma unroll 1
            for (int bg = bg_start; bg < bg_end; ++bg) {
                const long long packed_block = row_bg_base + bg;
                if (is_leader) {
                    empty_barrier[stage].wait(phase ^ 1);
                    deep_gemm::tma::copy<64, 64, 128, cutlass::bfloat16_t>(
                        &tensor_map_dense, &full_barrier[stage],
                        reinterpret_cast<cutlass::bfloat16_t*>(smem_dense(stage)),
                        0, packed_block * 64);
                    deep_gemm::tma::copy<32, 64, 64, cutlass::bfloat16_t>(
                        &tensor_map_sparse, &full_barrier[stage],
                        reinterpret_cast<cutlass::bfloat16_t*>(smem_sparse(stage)),
                        0, packed_block * 64);
                    deep_gemm::tma::copy<128, kTileM, 128, cutlass::bfloat16_t>(
                        &tensor_map_activation, &full_barrier[stage],
                        reinterpret_cast<cutlass::bfloat16_t*>(smem_act(stage)),
                        bg * 128, m_base);
                }
                __syncwarp();
                reinterpret_cast<uint4*>(smem_meta(stage))[lane] =
                    reinterpret_cast<const uint4*>(hardware_metadata + packed_block * 128)[lane];
                if (is_leader) {
                    stage_sel[stage] = static_cast<unsigned long long>(block_selector[packed_block]);
                }
                __syncwarp();
                if (is_leader) {
                    full_barrier[stage].arrive_and_expect_tx(kTmaTxBytes);
                }
                dense2d_advance_pipeline<kPipelineStages>(stage, phase);
            }
            iter = iter_next;
        }
        return;
    }

    auto dense_desc = deep_gemm::mma::sm90::make_smem_desc(
        smem_dense(0), static_cast<int>(cute::GMMA::LayoutType::B128), 0, 1024);
    auto sparse_desc = deep_gemm::mma::sm90::make_smem_desc(
        smem_sparse(0), static_cast<int>(cute::GMMA::LayoutType::B64), 0, 512);
    auto act_desc = deep_gemm::mma::sm90::make_smem_desc(
        smem_act(0), static_cast<int>(cute::GMMA::LayoutType::B128), 0, 1024);
    const unsigned dense_lo = __shfl_sync(0xffffffff, dense_desc.reg32_[0], 0);
    const unsigned sparse_lo = __shfl_sync(0xffffffff, sparse_desc.reg32_[0], 0);
    const unsigned act_lo = __shfl_sync(0xffffffff, act_desc.reg32_[0], 0);

    using DenseMMA = typename deep_gemm::mma::sm90::BF16MMASelector<kTileM>::type;
    const int thread_in_meta_group = lane & 3;
    const int active_meta_lane = (lane >> 2) * 2 + thread_in_meta_group;
    const int n0 = warp * 16 + (lane >> 2);
    const int n1 = n0 + 8;
    const int tid = static_cast<int>(threadIdx.x);

    int stage = 0;
    unsigned phase = 0;

    int iter = iter_start;
    while (iter < iter_end) {
        const int tile_idx = iter / block_groups;
        const int bg_start = iter - tile_idx * block_groups;
        const int tile_end_iter = (tile_idx + 1) * block_groups;
        const int iter_next = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
        const int bg_end = iter_next - tile_idx * block_groups;

        const int tile_n = tile_idx / tiles_m;
        const int tile_m = tile_idx - tile_n * tiles_m;
        const int m_base = tile_m * kTileM;
        const int n_base = tile_n * kTileN;

        float acc[kAccumCount] = {};
        bool has_acc = false;
        int prev_stage = -1;

#pragma unroll 1
        for (int bg = bg_start; bg < bg_end; ++bg) {
            full_barrier[stage].wait(phase);
            const unsigned long long sel = stage_sel[stage];
            const unsigned stage_off = stage * (kStageBytes / 16);

#pragma unroll
            for (int i = 0; i < kAccumCount; ++i)
                deep_gemm::ptx::warpgroup_fence_operand(acc[i]);
            deep_gemm::ptx::warpgroup_arrive();

            auto issue_sparse = [&](const int local_block, const bool accum) {
#pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    unsigned meta = 0;
                    if (thread_in_meta_group < 2) {
                        meta = smem_meta(stage)[(kt * 4 + warp) * 16 + active_meta_lane];
                    }
                    sparse_desc.reg32_[0] = sparse_lo + stage_off + kt * 2;
                    act_desc.reg32_[0] = act_lo + stage_off + (local_block * kTileM * 64 + kt * 32) / 8;
                    dense2d_sparse_wgmma<kTileM>(sparse_desc.desc_, act_desc.desc_, acc, meta, accum || kt != 0);
                }
            };
            auto issue_dense = [&](const int local_block, const bool accum) {
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    dense_desc.reg32_[0] = dense_lo + stage_off + kt * 2;
                    act_desc.reg32_[0] = act_lo + stage_off + (local_block * kTileM * 64 + kt * 16) / 8;
                    DenseMMA::wgmma(dense_desc.desc_, act_desc.desc_, acc, accum || kt != 0);
                }
            };

            if ((sel & 1ULL) != 0) {
                issue_sparse(0, has_acc);
                issue_dense(1, true);
            } else {
                issue_dense(0, has_acc);
                issue_sparse(1, true);
            }

            deep_gemm::ptx::warpgroup_commit_batch();
#pragma unroll
            for (int i = 0; i < kAccumCount; ++i)
                deep_gemm::ptx::warpgroup_fence_operand(acc[i]);
            if constexpr (kWaitCount == 0) {
                deep_gemm::ptx::warpgroup_wait<0>();
                release_stage(&empty_barrier[stage]);
            } else {
                deep_gemm::ptx::warpgroup_wait<1>();
                if (prev_stage >= 0) {
                    release_stage(&empty_barrier[prev_stage]);
                }
                prev_stage = stage;
            }
            has_acc = true;
            dense2d_advance_pipeline<kPipelineStages>(stage, phase);
        }

        if constexpr (kWaitCount > 0) {
            deep_gemm::ptx::warpgroup_wait<0>();
            if (prev_stage >= 0) {
                release_stage(&empty_barrier[prev_stage]);
            }
        }

        const bool is_full_tile = (bg_start == 0 && bg_end == block_groups);
        if (is_full_tile) {
            auto* smem_out = reinterpret_cast<__nv_bfloat16*>(smem + kOutOffset);
#pragma unroll
            for (int atom = 0; atom < kTileM / 8; ++atom) {
                const int m0 = atom * 8 + (lane & 3) * 2;
                const int m1 = m0 + 1;
                smem_out[m0 * 64 + n0] = __float2bfloat16(acc[atom * 4 + 0]);
                smem_out[m1 * 64 + n0] = __float2bfloat16(acc[atom * 4 + 1]);
                smem_out[m0 * 64 + n1] = __float2bfloat16(acc[atom * 4 + 2]);
                smem_out[m1 * 64 + n1] = __float2bfloat16(acc[atom * 4 + 3]);
            }
            cutlass::arch::NamedBarrier::sync(128, 0);
            const int total_vecs = kTileM * 8;
            for (int v = tid; v < total_vecs; v += 128) {
                const int r = v >> 3;
                const int c8 = v & 7;
                const int gm = m_base + r;
                if (gm < m) {
                    reinterpret_cast<uint4*>(out_bf16 + static_cast<long long>(gm) * n + n_base)[c8] =
                        reinterpret_cast<const uint4*>(smem_out + r * 64)[c8];
                }
            }
            cutlass::arch::NamedBarrier::sync(128, 0);
        } else {
            auto* smem_f32 = reinterpret_cast<float*>(smem + kOutOffset);
#pragma unroll
            for (int atom = 0; atom < kTileM / 8; ++atom) {
                const int m0 = atom * 8 + (lane & 3) * 2;
                const int m1 = m0 + 1;
                smem_f32[m0 * 64 + n0] = acc[atom * 4 + 0];
                smem_f32[m1 * 64 + n0] = acc[atom * 4 + 1];
                smem_f32[m0 * 64 + n1] = acc[atom * 4 + 2];
                smem_f32[m1 * 64 + n1] = acc[atom * 4 + 3];
            }
            cutlass::arch::NamedBarrier::sync(128, 0);

            const int first_cta = dense2d_cta_of_iter(tile_idx * block_groups, iters_per_cta, extra);
            const int last_cta = dense2d_cta_of_iter((tile_idx + 1) * block_groups - 1, iters_per_cta, extra);
            const int num_peers = last_cta - first_cta;
            constexpr int kTileElems = kTileM * 64;
            constexpr int kTileVec4 = kTileElems / 4;
            float* tile_ws_base = workspace_fp32 + static_cast<long long>(tile_idx) * max_peers * kTileElems;

            if (cta_id > first_cta) {
                const int peer_slot = cta_id - first_cta - 1;
                float* peer_dst = tile_ws_base + static_cast<long long>(peer_slot) * kTileElems;
                for (int v = tid; v < kTileVec4; v += 128) {
                    reinterpret_cast<float4*>(peer_dst)[v] = reinterpret_cast<const float4*>(smem_f32)[v];
                }
                cutlass::arch::NamedBarrier::sync(128, 0);
                if (tid == 0) {
                    __threadfence();
                    atomicAdd(&tile_ready[tile_idx], 1);
                }
            } else {
                if (tid == 0) {
                    while (atomicAdd(&tile_ready[tile_idx], 0) < num_peers) {
                    }
                    __threadfence();
                    tile_ready[tile_idx] = 0;
                }
                cutlass::arch::NamedBarrier::sync(128, 0);

                for (int v = tid; v < kTileVec4; v += 128) {
                    float4 sum = reinterpret_cast<const float4*>(smem_f32)[v];
                    for (int p = 0; p < num_peers; ++p) {
                        const float4 pv = reinterpret_cast<const float4*>(
                            tile_ws_base + static_cast<long long>(p) * kTileElems)[v];
                        sum.x += pv.x;
                        sum.y += pv.y;
                        sum.z += pv.z;
                        sum.w += pv.w;
                    }
                    const int r = v >> 4;
                    const int c4 = v & 15;
                    const int gm = m_base + r;
                    if (gm < m) {
                        __nv_bfloat162 b0 = __float22bfloat162_rn({sum.x, sum.y});
                        __nv_bfloat162 b1 = __float22bfloat162_rn({sum.z, sum.w});
                        uint2 packed;
                        packed.x = *reinterpret_cast<const unsigned*>(&b0);
                        packed.y = *reinterpret_cast<const unsigned*>(&b1);
                        reinterpret_cast<uint2*>(out_bf16 + static_cast<long long>(gm) * n + n_base)[c4] = packed;
                    }
                }
                cutlass::arch::NamedBarrier::sync(128, 0);
            }
        }
        iter = iter_next;
    }
}

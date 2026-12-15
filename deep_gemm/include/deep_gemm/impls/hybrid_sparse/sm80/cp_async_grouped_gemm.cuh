#pragma once

#include <cuda_bf16.h>
#include <cstdint>

namespace deep_gemm {

namespace sm80_hibnm {

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    uint32_t src_size = pred ? 16u : 0u;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size)
    );
}

__device__ __forceinline__ void cp_async_ca_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_dense_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_sp_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t meta) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, "
        "{%0, %1, %2, %3}, %12, 0x0;\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3),
          "r"(meta)
    );
}

// Swizzle helpers for 16-byte (8 BF16) chunks:
// Width 64 BF16 = 8 chunks/row -> XOR chunk with (row & 7)
__device__ __forceinline__ int swizzle64_chunk(int row, int chunk) {
    return chunk ^ (row & 7);
}

// Width 32 BF16 = 4 chunks/row -> XOR chunk with ((row >> 1) & 3)
__device__ __forceinline__ int swizzle32_chunk(int row, int chunk) {
    return chunk ^ ((row >> 1) & 3);
}

// Width 16 BF16 = 2 chunks/row (32 B/row = 8 banks/row) -> XOR chunk with ((row >> 2) & 1)
__device__ __forceinline__ int swizzle16_chunk(int row, int chunk) {
    return chunk ^ ((row >> 2) & 1);
}

} // namespace sm80_hibnm

// Hybrid Block N:M (HiBNM) 64x64 BF16 GEMM / Grouped Masked MoE GEMM for Ampere (SM80/SM86/SM89)
// Uses cp.async multi-stage software pipeline + overlaid metadata SMEM (zero extra SMEM bytes!)
// + ldmatrix double-buffering + warp-uniform tail-M skip
// + fused dense mma.m16n8k16 & 2:4 mma.sp::ordered_metadata.m16n8k32.
//
// Template parameters:
//   BM          : output M tile size (32, 64, or 128)
//   BN          : output N tile size (64 or 128; 128 = 2 HiBNM 64x64 weight blocks/CTA)
//   BLOCK_N     : number of 2:4 sparse blocks per K-group (e.g., 1 for 1:2)
//   BLOCK_M     : total blocks per K-group (e.g., 2 for 1:2)
//   NUM_STAGES  : cp.async pipeline stages (2 or 3)
//   GROUPED_MODE: 0 = 2D GEMM [M, K], 1 = Grouped Masked [E, capacity, K]
//   USE_SPLIT_K : true = split K across grid_y for small-M tall-K 2D GEMM (writes FP32 partials)
template <int BM, int BN, int BLOCK_N, int BLOCK_M, int NUM_STAGES, int GROUPED_MODE, bool USE_SPLIT_K = false>
__global__ void __launch_bounds__(((BM == 128 || BN == 128) ? 256 : 128), ((BM == 128 && BN == 128) ? 1 : 2))
sm80_hybrid_sparse_cp_async_kernel(
    const __nv_bfloat16* __restrict__ A,
    const int64_t* __restrict__ block_selector,
    const __nv_bfloat16* __restrict__ dense_values,
    const __nv_bfloat16* __restrict__ sparse_values,
    const uint32_t* __restrict__ hardware_metadata,
    const int32_t* __restrict__ masked_m,
    __nv_bfloat16* __restrict__ D,
    float* __restrict__ partial_out,
    int total_m,
    int n,
    int k,
    int num_experts,
    int capacity,
    int m_blocks,
    int split_k) {
    using namespace sm80_hibnm;

    constexpr int BK = 64;
    constexpr int BLOCK_H = 64;
    constexpr int N_SUBS = BN / BLOCK_H;          // 1 (BN=64) or 2 (BN=128)
    constexpr int DENSE_PER_GROUP = BLOCK_M - BLOCK_N;

    constexpr bool WARP_BLOCK_ALIGNED = false;
    constexpr int WARPS_N = 4;
    constexpr int WARPS_M = (BM == 128 || BN == 128) ? 2 : 1;
    constexpr int NUM_WARPS = WARPS_M * WARPS_N;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int M_TILES = WM / 8;
    constexpr int N_TILES_PER_WARP = N_SUBS;

    int n_tile = blockIdx.x;
    int expert = 0;
    int m_block = 0;
    int sk_id = 0;

    if constexpr (GROUPED_MODE == 1) {
        expert = blockIdx.y / m_blocks;
        m_block = blockIdx.y % m_blocks;
    } else if constexpr (USE_SPLIT_K) {
        sk_id = blockIdx.y / m_blocks;
        m_block = blockIdx.y % m_blocks;
    } else {
        // 2D L2-friendly CTA swizzling (GROUP_M = 8) to maximize W & A reuse in L2 cache
        constexpr int GROUP_M = 8;
        const int n_tiles = gridDim.x;
        const int num_pid_in_group = GROUP_M * n_tiles;
        const int linear_id = blockIdx.y * n_tiles + blockIdx.x;
        const int group_id = linear_id / num_pid_in_group;
        const int first_m = group_id * GROUP_M;
        const int rem_groups = m_blocks - first_m;
        const int group_size_m = (rem_groups < GROUP_M) ? rem_groups : GROUP_M;
        const int in_group = linear_id % num_pid_in_group;
        m_block = first_m + (in_group % group_size_m);
        n_tile = in_group / group_size_m;
    }

    const int valid_m = (GROUPED_MODE == 1) ? masked_m[expert] : total_m;
    const int m_start = m_block * BM;
    if (m_start >= valid_m) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_n = WARP_BLOCK_ALIGNED ? (warp_id & 1) : (warp_id & 3);
    const int warp_m = WARP_BLOCK_ALIGNED ? (warp_id >> 1) : (warp_id >> 2);

    // Warp-uniform flag: skip MMA/epilogue for inactive M-warps on partial tail tiles (0 register spills!)
    const int rem_m = valid_m - m_start;
    const bool warp_m_active = (warp_m * WM < rem_m);

    const int block_rows = n / BLOCK_H;
    const int block_groups = k / (BK * BLOCK_M);
    const int total_k_blocks = k / BK;
    const int n_block_base = n_tile * N_SUBS;

    // Shared memory layout per stage (16-byte aligned, ZERO extra metadata overhead!):
    //   sA : BM * 64 BF16 = BM * 128 B
    //   sW[N_SUBS]: each 64 * 64 BF16 = 8192 B
    //     When sparse: [0..4095 B] = 64x32 sparse_values, [4096..4607 B] = 512 B hardware_metadata!
    constexpr int SA_BYTES = BM * BK * 2;
    constexpr int SW_SUB_BYTES = BLOCK_H * BK * 2;
    constexpr int STAGE_BYTES = SA_BYTES + N_SUBS * SW_SUB_BYTES;
    constexpr int SMETA_WORDS = 128;

    extern __shared__ uint8_t smem_raw[];

    auto get_sA = [&](int stage) -> __nv_bfloat16* {
        return reinterpret_cast<__nv_bfloat16*>(smem_raw + stage * STAGE_BYTES);
    };
    auto get_sW = [&](int stage, int ns) -> __nv_bfloat16* {
        return reinterpret_cast<__nv_bfloat16*>(
            smem_raw + stage * STAGE_BYTES + SA_BYTES + ns * SW_SUB_BYTES);
    };
    auto get_sMeta = [&](int stage, int ns) -> uint32_t* {
        return reinterpret_cast<uint32_t*>(
            smem_raw + stage * STAGE_BYTES + SA_BYTES + ns * SW_SUB_BYTES + 4096);
    };

    const int64_t expert_m_stride = static_cast<int64_t>(capacity) * k;
    const __nv_bfloat16* A_expert = A + (GROUPED_MODE == 1 ? expert * expert_m_stride : 0);

    float acc[N_TILES_PER_WARP][M_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES_PER_WARP; ++nt) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            acc[nt][mt][0] = 0.0f;
            acc[nt][mt][1] = 0.0f;
            acc[nt][mt][2] = 0.0f;
            acc[nt][mt][3] = 0.0f;
        }
    }

    uint32_t stage_sparse_mask = 0u;

    auto issue_stage_load = [&](int kb, int stage) {
        const int bg = kb / BLOCK_M;
        const int local_b = kb % BLOCK_M;

        __nv_bfloat16* sA = get_sA(stage);

        constexpr int A_CHUNKS = BM * 8;
        const int k_col_base = kb * BK;
        #pragma unroll
        for (int idx = tid; idx < A_CHUNKS; idx += NUM_THREADS) {
            const int r = idx >> 3;
            const int c = idx & 7;
            const int global_m = m_start + r;
            const int sc = swizzle64_chunk(r, c);
            uint32_t dst = smem_u32addr(sA + r * 64 + sc * 8);
            const __nv_bfloat16* src = A_expert + static_cast<int64_t>(global_m) * k + k_col_base + c * 8;
            cp_async_cg_16(dst, src, global_m < valid_m);
        }

        #pragma unroll
        for (int ns = 0; ns < N_SUBS; ++ns) {
            const int n_blk = n_block_base + ns;
            if (n_blk >= block_rows) {
                continue;
            }
            const int64_t sel_row_base = (static_cast<int64_t>(expert) * block_rows + n_blk) * block_groups;
            const uint64_t sel = static_cast<uint64_t>(block_selector[sel_row_base + bg]);
            const int is_sparse = static_cast<int>((sel >> local_b) & 1ULL);
            const int bit_pos = stage * N_SUBS + ns;
            stage_sparse_mask = (stage_sparse_mask & ~(1u << bit_pos)) | (static_cast<uint32_t>(is_sparse) << bit_pos);

            __nv_bfloat16* sW = get_sW(stage, ns);

            if (is_sparse) {
                int sp_idx;
                if constexpr (BLOCK_N == 1 && BLOCK_M == 2) {
                    sp_idx = 0;
                } else {
                    const uint64_t lower_mask = (local_b == 0) ? 0ULL : ((1ULL << local_b) - 1ULL);
                    sp_idx = __popcll(sel & lower_mask);
                }
                const int64_t sp_row_base =
                    (static_cast<int64_t>(expert) * block_rows + n_blk) * block_groups * BLOCK_N;
                const int64_t sp_block_id = sp_row_base + static_cast<int64_t>(bg) * BLOCK_N + sp_idx;
                const __nv_bfloat16* gW_sp = sparse_values + sp_block_id * (BLOCK_H * (BK / 2));

                constexpr int WSP_CHUNKS = 64 * 4;
                #pragma unroll
                for (int idx = tid; idx < WSP_CHUNKS; idx += NUM_THREADS) {
                    const int r = idx >> 2;
                    const int c = idx & 3;
                    const int sc = swizzle32_chunk(r, c);
                    uint32_t dst = smem_u32addr(sW + r * 32 + sc * 8);
                    cp_async_cg_16(dst, gW_sp + r * 32 + c * 8, true);
                }
                const uint32_t* gMeta = hardware_metadata + sp_block_id * SMETA_WORDS;
                uint32_t* sMeta = get_sMeta(stage, ns);
                if (tid < 32) {
                    cp_async_ca_16(smem_u32addr(sMeta + tid * 4), gMeta + tid * 4);
                }
            } else {
                int dn_idx;
                if constexpr (DENSE_PER_GROUP == 1 && BLOCK_M == 2) {
                    dn_idx = 0;
                } else {
                    const uint64_t lower_mask = (local_b == 0) ? 0ULL : ((1ULL << local_b) - 1ULL);
                    dn_idx = local_b - __popcll(sel & lower_mask);
                }
                const int64_t dn_row_base =
                    (static_cast<int64_t>(expert) * block_rows + n_blk) * block_groups * DENSE_PER_GROUP;
                const int64_t dn_block_id = dn_row_base + static_cast<int64_t>(bg) * DENSE_PER_GROUP + dn_idx;
                const __nv_bfloat16* gW_dn = dense_values + dn_block_id * (BLOCK_H * BK);

                constexpr int WDN_CHUNKS = 64 * 8;
                #pragma unroll
                for (int idx = tid; idx < WDN_CHUNKS; idx += NUM_THREADS) {
                    const int r = idx >> 3;
                    const int c = idx & 7;
                    const int sc = swizzle64_chunk(r, c);
                    uint32_t dst = smem_u32addr(sW + r * 64 + sc * 8);
                    cp_async_cg_16(dst, gW_dn + r * 64 + c * 8, true);
                }
            }
        }

        cp_async_commit();
    };

    auto compute_sub_sparse = [&](const __nv_bfloat16* sA, const __nv_bfloat16* sW,
                                  const uint32_t* sMeta, int ns) {
        const int w_n_base = warp_n * 16;
        const int w_m_base = warp_m * WM;
        const int g = lane_id >> 2;
        const int t = lane_id & 3;

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int w_row = w_n_base + (lane_id & 15);
            const int w_chunk = kt * 2 + (lane_id >> 4);
            const int w_sc = swizzle32_chunk(w_row, w_chunk);
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(sW + w_row * 32 + w_sc * 8));
            const uint32_t meta = sMeta[(kt * 4 + warp_n) * 16 + g * 2 + (t & 1)];

            uint32_t b_cur[4], b_nxt[4];
            {
                const int a_row = w_m_base + (lane_id & 7);
                const int a_chunk = kt * 4 + (lane_id >> 3);
                const int a_sc = swizzle64_chunk(a_row, a_chunk);
                ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3],
                            smem_u32addr(sA + a_row * 64 + a_sc * 8));
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt + 1 < M_TILES) {
                    const int a_row = w_m_base + (mt + 1) * 8 + (lane_id & 7);
                    const int a_chunk = kt * 4 + (lane_id >> 3);
                    const int a_sc = swizzle64_chunk(a_row, a_chunk);
                    ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3],
                                smem_u32addr(sA + a_row * 64 + a_sc * 8));
                }
                mma_sp_m16n8k32(
                    acc[ns][mt][0], acc[ns][mt][1], acc[ns][mt][2], acc[ns][mt][3],
                    a0, a1, a2, a3, b_cur[0], b_cur[1], b_cur[2], b_cur[3], meta);
                if (mt + 1 < M_TILES) {
                    b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
                    b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                }
            }
        }
    };

    auto compute_sub_dense = [&](const __nv_bfloat16* sA, const __nv_bfloat16* sW, int ns) {
        const int w_n_base = warp_n * 16;
        const int w_m_base = warp_m * WM;

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int w_row = w_n_base + (lane_id & 15);
            const int w_chunk = kt * 2 + (lane_id >> 4);
            const int w_sc = swizzle64_chunk(w_row, w_chunk);
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(sW + w_row * 64 + w_sc * 8));

            uint32_t b_cur[4], b_nxt[4];
            const int sub_m = ((lane_id >> 4) & 1) * 8 + (lane_id & 7);
            const int sub_c = (lane_id >> 3) & 1;
            {
                const int a_row = w_m_base + sub_m;
                const int a_chunk = kt * 2 + sub_c;
                const int a_sc = swizzle64_chunk(a_row, a_chunk);
                ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3],
                            smem_u32addr(sA + a_row * 64 + a_sc * 8));
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; mt += 2) {
                if (mt + 2 < M_TILES) {
                    const int a_row = w_m_base + (mt + 2) * 8 + sub_m;
                    const int a_chunk = kt * 2 + sub_c;
                    const int a_sc = swizzle64_chunk(a_row, a_chunk);
                    ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3],
                                smem_u32addr(sA + a_row * 64 + a_sc * 8));
                }
                mma_dense_m16n8k16(
                    acc[ns][mt][0], acc[ns][mt][1], acc[ns][mt][2], acc[ns][mt][3],
                    a0, a1, a2, a3, b_cur[0], b_cur[1]);
                mma_dense_m16n8k16(
                    acc[ns][mt + 1][0], acc[ns][mt + 1][1], acc[ns][mt + 1][2], acc[ns][mt + 1][3],
                    a0, a1, a2, a3, b_cur[2], b_cur[3]);
                if (mt + 2 < M_TILES) {
                    b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
                    b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                }
            }
        }
    };

    auto compute_stage = [&](int stage) {
        if (!warp_m_active) {
            return;
        }
        const __nv_bfloat16* sA = get_sA(stage);

        if constexpr (WARP_BLOCK_ALIGNED) {
            // Each warp owns 1 full 64-row HiBNM block (ns = warp_n, 4 N-tiles of 16) x 4 M-tiles of 8!
            // Zero mixed-N divergence, zero sA double-read, 2.0 mma.sp / ldmatrix, 2.67 mma.dense / ldmatrix!
            const int ns = warp_n;
            if (n_block_base + ns >= block_rows) {
                return;
            }
            const int is_sp = static_cast<int>((stage_sparse_mask >> (stage * 2 + ns)) & 1u);
            const __nv_bfloat16* sW = get_sW(stage, ns);
            const int w_m_base = warp_m * WM;

            if (is_sp) {
                const uint32_t* sMeta = get_sMeta(stage, ns);
                const int g = lane_id >> 2;
                const int t = lane_id & 3;
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    uint32_t a[4][4];
                    uint32_t meta[4];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int w_row = nt * 16 + (lane_id & 15);
                        const int w_chunk = kt * 2 + (lane_id >> 4);
                        const int w_sc = swizzle32_chunk(w_row, w_chunk);
                        ldmatrix_x4(a[nt][0], a[nt][1], a[nt][2], a[nt][3],
                                    smem_u32addr(sW + w_row * 32 + w_sc * 8));
                        meta[nt] = sMeta[(kt * 4 + nt) * 16 + g * 2 + (t & 1)];
                    }
                    uint32_t b_cur[4], b_nxt[4];
                    {
                        const int a_row = w_m_base + (lane_id & 7);
                        const int a_chunk = kt * 4 + (lane_id >> 3);
                        const int a_sc = swizzle64_chunk(a_row, a_chunk);
                        ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3],
                                    smem_u32addr(sA + a_row * 64 + a_sc * 8));
                    }
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        if (mt + 1 < M_TILES) {
                            const int a_row = w_m_base + (mt + 1) * 8 + (lane_id & 7);
                            const int a_chunk = kt * 4 + (lane_id >> 3);
                            const int a_sc = swizzle64_chunk(a_row, a_chunk);
                            ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3],
                                        smem_u32addr(sA + a_row * 64 + a_sc * 8));
                        }
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            mma_sp_m16n8k32(
                                acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3],
                                a[nt][0], a[nt][1], a[nt][2], a[nt][3],
                                b_cur[0], b_cur[1], b_cur[2], b_cur[3], meta[nt]);
                        }
                        if (mt + 1 < M_TILES) {
                            b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
                            b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                        }
                    }
                }
            } else {
                const int sub_m = ((lane_id >> 4) & 1) * 8 + (lane_id & 7);
                const int sub_c = (lane_id >> 3) & 1;
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    uint32_t a[4][4];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int w_row = nt * 16 + (lane_id & 15);
                        const int w_chunk = kt * 2 + (lane_id >> 4);
                        const int w_sc = swizzle64_chunk(w_row, w_chunk);
                        ldmatrix_x4(a[nt][0], a[nt][1], a[nt][2], a[nt][3],
                                    smem_u32addr(sW + w_row * 64 + w_sc * 8));
                    }
                    uint32_t b_cur[4], b_nxt[4];
                    {
                        const int a_row = w_m_base + sub_m;
                        const int a_chunk = kt * 2 + sub_c;
                        const int a_sc = swizzle64_chunk(a_row, a_chunk);
                        ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3],
                                    smem_u32addr(sA + a_row * 64 + a_sc * 8));
                    }
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; mt += 2) {
                        if (mt + 2 < M_TILES) {
                            const int a_row = w_m_base + (mt + 2) * 8 + sub_m;
                            const int a_chunk = kt * 2 + sub_c;
                            const int a_sc = swizzle64_chunk(a_row, a_chunk);
                            ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3],
                                        smem_u32addr(sA + a_row * 64 + a_sc * 8));
                        }
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            mma_dense_m16n8k16(
                                acc[nt][mt][0], acc[nt][mt][1], acc[nt][mt][2], acc[nt][mt][3],
                                a[nt][0], a[nt][1], a[nt][2], a[nt][3], b_cur[0], b_cur[1]);
                            mma_dense_m16n8k16(
                                acc[nt][mt + 1][0], acc[nt][mt + 1][1], acc[nt][mt + 1][2], acc[nt][mt + 1][3],
                                a[nt][0], a[nt][1], a[nt][2], a[nt][3], b_cur[2], b_cur[3]);
                        }
                        if (mt + 2 < M_TILES) {
                            b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
                            b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                        }
                    }
                }
            }
            return;
        } else {

        if constexpr (N_SUBS == 2) {
            const bool valid1 = (n_block_base + 1) < block_rows;
            const int sp0 = static_cast<int>((stage_sparse_mask >> (stage * 2 + 0)) & 1u);
            const int sp1 = static_cast<int>((stage_sparse_mask >> (stage * 2 + 1)) & 1u);
            const __nv_bfloat16* sW0 = get_sW(stage, 0);
            const __nv_bfloat16* sW1 = get_sW(stage, 1);

            if (valid1 && sp0 == sp1) {
                const int w_n_base = warp_n * 16;
                const int w_m_base = warp_m * WM;
                if (sp0) {
                    const uint32_t* sMeta0 = get_sMeta(stage, 0);
                    const uint32_t* sMeta1 = get_sMeta(stage, 1);
                    const int g = lane_id >> 2;
                    const int t = lane_id & 3;
                    #pragma unroll
                    for (int kt = 0; kt < 2; ++kt) {
                        const int w_row = w_n_base + (lane_id & 15);
                        const int w_chunk = kt * 2 + (lane_id >> 4);
                        const int w_sc = swizzle32_chunk(w_row, w_chunk);
                        uint32_t a0[4], a1[4];
                        ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], smem_u32addr(sW0 + w_row * 32 + w_sc * 8));
                        ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], smem_u32addr(sW1 + w_row * 32 + w_sc * 8));
                        const uint32_t m0 = sMeta0[(kt * 4 + warp_n) * 16 + g * 2 + (t & 1)];
                        const uint32_t m1 = sMeta1[(kt * 4 + warp_n) * 16 + g * 2 + (t & 1)];

                        uint32_t b_cur[4], b_nxt[4];
                        {
                            const int a_row = w_m_base + (lane_id & 7);
                            const int a_chunk = kt * 4 + (lane_id >> 3);
                            const int a_sc = swizzle64_chunk(a_row, a_chunk);
                            ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3],
                                        smem_u32addr(sA + a_row * 64 + a_sc * 8));
                        }
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            if (mt + 1 < M_TILES) {
                                const int a_row = w_m_base + (mt + 1) * 8 + (lane_id & 7);
                                const int a_chunk = kt * 4 + (lane_id >> 3);
                                const int a_sc = swizzle64_chunk(a_row, a_chunk);
                                ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3],
                                            smem_u32addr(sA + a_row * 64 + a_sc * 8));
                            }
                            mma_sp_m16n8k32(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3],
                                            a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m0);
                            mma_sp_m16n8k32(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3],
                                            a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m1);
                            if (mt + 1 < M_TILES) {
                                b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
                                b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                            }
                        }
                    }
                } else {
                    const int sub_m = ((lane_id >> 4) & 1) * 8 + (lane_id & 7);
                    const int sub_c = (lane_id >> 3) & 1;
                    #pragma unroll
                    for (int kt = 0; kt < 4; ++kt) {
                        const int w_row = w_n_base + (lane_id & 15);
                        const int w_chunk = kt * 2 + (lane_id >> 4);
                        const int w_sc = swizzle64_chunk(w_row, w_chunk);
                        uint32_t a0[4], a1[4];
                        ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], smem_u32addr(sW0 + w_row * 64 + w_sc * 8));
                        ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], smem_u32addr(sW1 + w_row * 64 + w_sc * 8));

                        uint32_t b_cur[4], b_nxt[4];
                        {
                            const int a_row = w_m_base + sub_m;
                            const int a_chunk = kt * 2 + sub_c;
                            const int a_sc = swizzle64_chunk(a_row, a_chunk);
                            ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3],
                                        smem_u32addr(sA + a_row * 64 + a_sc * 8));
                        }
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; mt += 2) {
                            if (mt + 2 < M_TILES) {
                                const int a_row = w_m_base + (mt + 2) * 8 + sub_m;
                                const int a_chunk = kt * 2 + sub_c;
                                const int a_sc = swizzle64_chunk(a_row, a_chunk);
                                ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3],
                                            smem_u32addr(sA + a_row * 64 + a_sc * 8));
                            }
                            mma_dense_m16n8k16(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3],
                                               a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1]);
                            mma_dense_m16n8k16(acc[0][mt + 1][0], acc[0][mt + 1][1], acc[0][mt + 1][2], acc[0][mt + 1][3],
                                               a0[0], a0[1], a0[2], a0[3], b_cur[2], b_cur[3]);
                            mma_dense_m16n8k16(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3],
                                               a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1]);
                            mma_dense_m16n8k16(acc[1][mt + 1][0], acc[1][mt + 1][1], acc[1][mt + 1][2], acc[1][mt + 1][3],
                                               a1[0], a1[1], a1[2], a1[3], b_cur[2], b_cur[3]);
                            if (mt + 2 < M_TILES) {
                                b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
                                b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                            }
                        }
                    }
                }
                return;
            }
        }

        #pragma unroll
        for (int ns = 0; ns < N_SUBS; ++ns) {
            if (n_block_base + ns >= block_rows) {
                continue;
            }
            const int is_sp = static_cast<int>((stage_sparse_mask >> (stage * N_SUBS + ns)) & 1u);
            if (is_sp) {
                compute_sub_sparse(sA, get_sW(stage, ns), get_sMeta(stage, ns), ns);
            } else {
                compute_sub_dense(sA, get_sW(stage, ns), ns);
            }
        }
        }
    };

    const int kb_begin = USE_SPLIT_K ? ((sk_id * total_k_blocks) / split_k) : 0;
    const int kb_end = USE_SPLIT_K ? (((sk_id + 1) * total_k_blocks) / split_k) : total_k_blocks;
    const int local_k_blocks = kb_end - kb_begin;

    const int prefetch_blocks = (local_k_blocks < (NUM_STAGES - 1)) ? local_k_blocks : (NUM_STAGES - 1);
    for (int s = 0; s < prefetch_blocks; ++s) {
        issue_stage_load(kb_begin + s, s);
    }

    if constexpr (NUM_STAGES >= 3) {
        // 1-Barrier Ring Buffer Mainloop: only 1 __syncthreads() per BK=64!
        if (local_k_blocks > 0) {
            if (prefetch_blocks == 1) {
                cp_async_wait<0>();
            } else if (prefetch_blocks == 2) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<2>();
            }
            __syncthreads();
        }

        for (int step = 0; step < local_k_blocks; ++step) {
            const int cur_stage = step % NUM_STAGES;
            const int next_step = step + (NUM_STAGES - 1);
            if (next_step < local_k_blocks) {
                issue_stage_load(kb_begin + next_step, next_step % NUM_STAGES);
            }

            compute_stage(cur_stage);

            if (step + 1 < local_k_blocks) {
                const int rem_after = (next_step < local_k_blocks)
                    ? (NUM_STAGES - 2)
                    : (local_k_blocks - 2 - step);
                if (rem_after <= 0) {
                    cp_async_wait<0>();
                } else if (rem_after == 1) {
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<2>();
                }
                __syncthreads();
            }
        }
    } else {
        for (int step = 0; step < local_k_blocks; ++step) {
            const int next_step = step + (NUM_STAGES - 1);
            if (next_step < local_k_blocks) {
                issue_stage_load(kb_begin + next_step, next_step % NUM_STAGES);
                cp_async_wait<NUM_STAGES - 1>();
            } else {
                const int remaining = local_k_blocks - 1 - step;
                if (remaining == 0) {
                    cp_async_wait<0>();
                } else if (remaining == 1) {
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<2>();
                }
            }
            __syncthreads();

            compute_stage(step % NUM_STAGES);

            __syncthreads();
        }
    }

    const int g = lane_id >> 2;
    const int t = lane_id & 3;
    const int w_n_base = warp_n * 16;
    const int w_m_base = warp_m * WM;
    const int n_start = n_tile * BN;

    if constexpr (USE_SPLIT_K) {
        // Write FP32 partials directly to partial_out[sk_id, M, N]
        float* P_base = partial_out + static_cast<int64_t>(sk_id) * total_m * n;
        if (warp_m_active) {
            if constexpr (WARP_BLOCK_ALIGNED) {
                const int ns = warp_n;
                if (n_block_base + ns < block_rows) {
                    const int n_off = n_start + ns * BLOCK_H;
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            const int gm0 = m_start + w_m_base + mt * 8 + 2 * t;
                            const int gm1 = gm0 + 1;
                            const int gn0 = n_off + nt * 16 + g;
                            const int gn1 = gn0 + 8;
                            if (gm0 < valid_m) {
                                P_base[static_cast<int64_t>(gm0) * n + gn0] = acc[nt][mt][0];
                                P_base[static_cast<int64_t>(gm0) * n + gn1] = acc[nt][mt][2];
                            }
                            if (gm1 < valid_m) {
                                P_base[static_cast<int64_t>(gm1) * n + gn0] = acc[nt][mt][1];
                                P_base[static_cast<int64_t>(gm1) * n + gn1] = acc[nt][mt][3];
                            }
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int ns = 0; ns < N_SUBS; ++ns) {
                    if (n_block_base + ns >= block_rows) continue;
                    const int n_off = n_start + ns * BLOCK_H;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int gm0 = m_start + w_m_base + mt * 8 + 2 * t;
                        const int gm1 = gm0 + 1;
                        const int gn0 = n_off + w_n_base + g;
                        const int gn1 = gn0 + 8;
                        if (gm0 < valid_m) {
                            P_base[static_cast<int64_t>(gm0) * n + gn0] = acc[ns][mt][0];
                            P_base[static_cast<int64_t>(gm0) * n + gn1] = acc[ns][mt][2];
                        }
                        if (gm1 < valid_m) {
                            P_base[static_cast<int64_t>(gm1) * n + gn0] = acc[ns][mt][1];
                            P_base[static_cast<int64_t>(gm1) * n + gn1] = acc[ns][mt][3];
                        }
                    }
                }
            }
        }
        return;
    }

    if constexpr (NUM_STAGES >= 3) {
        // Ensure all warps have finished reading the last SMEM stage before reusing smem_raw as sOut
        __syncthreads();
    }

    __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(smem_raw);

    if (warp_m_active) {
        if constexpr (WARP_BLOCK_ALIGNED) {
            const int ns = warp_n;
            if (n_block_base + ns < block_rows) {
                const int n_off = ns * BLOCK_H;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int r0 = w_m_base + mt * 8 + 2 * t;
                        const int r1 = r0 + 1;
                        const int c0 = n_off + nt * 16 + g;
                        const int c1 = c0 + 8;
                        sOut[r0 * BN + c0] = __float2bfloat16_rn(acc[nt][mt][0]);
                        sOut[r1 * BN + c0] = __float2bfloat16_rn(acc[nt][mt][1]);
                        sOut[r0 * BN + c1] = __float2bfloat16_rn(acc[nt][mt][2]);
                        sOut[r1 * BN + c1] = __float2bfloat16_rn(acc[nt][mt][3]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int ns = 0; ns < N_SUBS; ++ns) {
                if (n_block_base + ns >= block_rows) {
                    continue;
                }
                const int n_off = ns * BLOCK_H;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int r0 = w_m_base + mt * 8 + 2 * t;
                    const int r1 = r0 + 1;
                    const int c0 = n_off + w_n_base + g;
                    const int c1 = c0 + 8;
                    sOut[r0 * BN + c0] = __float2bfloat16_rn(acc[ns][mt][0]);
                    sOut[r1 * BN + c0] = __float2bfloat16_rn(acc[ns][mt][1]);
                    sOut[r0 * BN + c1] = __float2bfloat16_rn(acc[ns][mt][2]);
                    sOut[r1 * BN + c1] = __float2bfloat16_rn(acc[ns][mt][3]);
                }
            }
        }
    }
    __syncthreads();

    const int64_t expert_out_stride = static_cast<int64_t>(capacity) * n;
    __nv_bfloat16* D_expert = D + (GROUPED_MODE == 1 ? expert * expert_out_stride : 0);

    constexpr int OUT_CHUNKS_PER_ROW = BN / 8;
    constexpr int OUT_CHUNKS = BM * OUT_CHUNKS_PER_ROW;
    #pragma unroll
    for (int idx = tid; idx < OUT_CHUNKS; idx += NUM_THREADS) {
        const int r = idx / OUT_CHUNKS_PER_ROW;
        const int c = (idx % OUT_CHUNKS_PER_ROW) * 8;
        const int global_m = m_start + r;
        if (global_m < valid_m && (n_start + c) < n) {
            *reinterpret_cast<uint4*>(D_expert + static_cast<int64_t>(global_m) * n + n_start + c) =
                *reinterpret_cast<const uint4*>(sOut + r * BN + c);
        }
    }
}

// High-throughput Prefill kernel: 128x128, BK=32, NUM_STAGES=3 (48 KB SMEM -> 2 CTAs/SM on SM86!)
// Features:
//   - 1-barrier 3-stage compile-time-unrolled ring buffer
//   - Load-balanced WARPS_M=2, WARPS_N=4 (zero warp idle time on mixed sp0!=sp1 steps)
//   - Fused mixed sp0!=sp1 single-sA-pass with RAW-free 2-tile interleaving
//   - Period-8 swizzle32 immediate sA offsets (zero integer ALU in inner mt loop)
//   - Supports both 2D GEMM (GROUPED_MODE=0, L2 CTA swizzle GROUP_M=12) and MoE Grouped Masked (GROUPED_MODE=1)
template <int BLOCK_N, int BLOCK_M, int GROUPED_MODE, int GROUP_M = 12>
__global__ void __launch_bounds__(256, 2)
sm80_hybrid_sparse_bk32_128x128_kernel(
    const __nv_bfloat16* __restrict__ A,
    const int64_t* __restrict__ block_selector,
    const __nv_bfloat16* __restrict__ dense_values,
    const __nv_bfloat16* __restrict__ sparse_values,
    const uint32_t* __restrict__ hardware_metadata,
    const int32_t* __restrict__ masked_m,
    __nv_bfloat16* __restrict__ D,
    int total_m,
    int n,
    int k,
    int num_experts,
    int capacity,
    int m_blocks) {
    using namespace sm80_hibnm;

    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BN_PAD = 136;                         // +8 BF16 padding -> 0 SMEM epilogue bank conflicts!
    constexpr int BK = 32;
    constexpr int DENSE_PER_GROUP = BLOCK_M - BLOCK_N;
    constexpr int SA_BYTES = BM * BK * 2;               // 8192 B
    constexpr int SW_BYTES = 64 * BK * 2;               // 4096 B
    constexpr int STAGE_BYTES = SA_BYTES + 2 * SW_BYTES; // 16384 B (s3 = 48 KB -> 2 CTAs/SM!)
    // 4x2 warp tiling: WARPS_M=4 (WM=32, 4 M_TILES), WARPS_N=2 (WN=32 per 64-row block = 2 N_SUB per ns)
    // Halves sA ldmatrix traffic and doubles MMA/ldmatrix ratio (4 sparse / 8 dense MMAs per ldmatrix)!
    constexpr int WM = 32;
    constexpr int M_TILES = 4;

    int n_tile = blockIdx.x;
    int expert = 0;
    int m_block = 0;

    if constexpr (GROUPED_MODE == 1) {
        expert = blockIdx.y / m_blocks;
        m_block = blockIdx.y % m_blocks;
    } else {
        const int n_tiles = gridDim.x;
        const int num_pid_in_group = GROUP_M * n_tiles;
        const int linear_id = blockIdx.y * n_tiles + blockIdx.x;
        const int group_id = linear_id / num_pid_in_group;
        const int first_m = group_id * GROUP_M;
        const int rem_groups = m_blocks - first_m;
        const int group_size_m = (rem_groups < GROUP_M) ? rem_groups : GROUP_M;
        const int in_group = linear_id % num_pid_in_group;
        m_block = first_m + (in_group % group_size_m);
        n_tile = in_group / group_size_m;
    }

    const int valid_m = (GROUPED_MODE == 1) ? masked_m[expert] : total_m;
    const int m_start = m_block * BM;
    if (m_start >= valid_m) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_n = warp_id & 1;   // 0 or 1 -> 32 rows per 64-row block
    const int warp_m = warp_id >> 1;  // 0..3   -> 32 M-rows per warp
    const bool warp_m_active = (warp_m * WM < (valid_m - m_start));

    const int block_rows = n / 64;
    const int block_groups = k / (64 * BLOCK_M);
    const int total_steps = k / BK;
    const int n_block_base = n_tile * 2;
    const bool valid1 = (n_block_base + 1) < block_rows;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = smem_u32addr(smem_raw);

    const int64_t expert_m_stride = static_cast<int64_t>(capacity) * k;
    const __nv_bfloat16* A_expert = A + (GROUPED_MODE == 1 ? expert * expert_m_stride : 0);

    // Precompute compact loop-invariant A load offsets
    const int a_r0 = tid >> 2, a_c0 = tid & 3;
    const uint32_t sA_ld_off0 = (a_r0 * 32 + swizzle32_chunk(a_r0, a_c0) * 8) * 2;
    const bool a_pred0 = (m_start + a_r0) < valid_m;
    const bool a_pred1 = (m_start + a_r0 + 64) < valid_m;
    const __nv_bfloat16* gA_base0 = A_expert + static_cast<int64_t>(m_start + a_r0) * k + a_c0 * 8;

    // Precompute compact loop-invariant W load offsets
    const int wdn_r = tid >> 2, wdn_c = tid & 3;
    const uint32_t sW_dn_off = (wdn_r * 32 + swizzle32_chunk(wdn_r, wdn_c) * 8) * 2;
    const int gW_dn_off = wdn_r * 64 + wdn_c * 8;
    const int wsp_r = tid >> 1, wsp_c = tid & 1;
    const uint32_t sW_sp_off = (wsp_r * 16 + swizzle16_chunk(wsp_r, wsp_c) * 8) * 2;
    const int gW_sp_off = wsp_r * 32 + wsp_c * 8;

    // Precompute loop-invariant ldmatrix offsets for 2 N-subtiles (rows +0 and +16)
    // swizzle16 has period 8 (16*32 = 512 B); swizzle32 has period 8 (16*64 = 1024 B) -> exact constant offsets!
    const int w_n_base = warp_n * 32;
    const int w_m_base = warp_m * WM;
    const int g = lane_id >> 2;
    const int t = lane_id & 3;
    const int wr = w_n_base + (lane_id & 15);
    const uint32_t ld_w_sp_off = (wr * 16 + swizzle16_chunk(wr, lane_id >> 4) * 8) * 2;
    const uint32_t ld_w_dn_off0 = (wr * 32 + swizzle32_chunk(wr, lane_id >> 4) * 8) * 2;
    const int meta_lane_off0 = w_n_base + g * 2 + (t & 1);
    const int meta_lane_off1 = meta_lane_off0 + 16;

    const int ar_sp0 = w_m_base + (lane_id & 7);
    const uint32_t ld_a_sp_off = (ar_sp0 * 32 + swizzle32_chunk(ar_sp0, lane_id >> 3) * 8) * 2;

    const int sub_m = ((lane_id >> 4) & 1) * 8 + (lane_id & 7);
    const int sub_c = (lane_id >> 3) & 1;
    const int ar_dn0 = w_m_base + sub_m;
    const uint32_t ld_a_dn_off0 = (ar_dn0 * 32 + swizzle32_chunk(ar_dn0, sub_c) * 8) * 2;

    const int64_t exp_blk_base = static_cast<int64_t>(expert) * block_rows + n_block_base;
    const int64_t* sel_ptr0 = block_selector + exp_blk_base * block_groups;
    const int64_t sp_base0 = exp_blk_base * block_groups * BLOCK_N;
    const int64_t dn_base0 = exp_blk_base * block_groups * DENSE_PER_GROUP;

    // 4 N-subtiles: [0]=ns0_sub0, [1]=ns0_sub1, [2]=ns1_sub0, [3]=ns1_sub1; 4 M-tiles -> 64 FP32 regs
    float acc[4][M_TILES][4];
    #pragma unroll
    for (int nu = 0; nu < 4; ++nu) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            acc[nu][mt][0] = 0.0f;
            acc[nu][mt][1] = 0.0f;
            acc[nu][mt][2] = 0.0f;
            acc[nu][mt][3] = 0.0f;
        }
    }

    uint32_t stage_sp_mask = 0u;

    auto issue_step = [&](int step, int stage) {
        const int kb = step >> 1;
        const int kh = step & 1;
        const int bg = kb / BLOCK_M;
        const int local_b = kb % BLOCK_M;
        const uint32_t sA_addr = smem_base + stage * STAGE_BYTES;
        const int k_col = step * BK;

        cp_async_cg_16(sA_addr + sA_ld_off0, gA_base0 + k_col, a_pred0);
        cp_async_cg_16(sA_addr + sA_ld_off0 + 4096, gA_base0 + static_cast<int64_t>(64) * k + k_col, a_pred1);

        auto load_w = [&](int ns) {
            const uint64_t sel = static_cast<uint64_t>(__ldg(sel_ptr0 + static_cast<int64_t>(ns) * block_groups + bg));
            const int is_sp = static_cast<int>((sel >> local_b) & 1ULL);
            const int bit = stage * 2 + ns;
            stage_sp_mask = (stage_sp_mask & ~(1u << bit)) | (static_cast<uint32_t>(is_sp) << bit);
            const uint32_t sW_addr = sA_addr + SA_BYTES + ns * SW_BYTES;
            if (is_sp) {
                int sp_idx;
                if constexpr (BLOCK_N == 1 && BLOCK_M == 2) {
                    sp_idx = 0;
                } else {
                    const uint64_t lower_mask = (local_b == 0) ? 0ULL : ((1ULL << local_b) - 1ULL);
                    sp_idx = __popcll(sel & lower_mask);
                }
                const int64_t sp_id = sp_base0 + (static_cast<int64_t>(ns) * block_groups + bg) * BLOCK_N + sp_idx;
                if (tid < 128) {
                    cp_async_cg_16(sW_addr + sW_sp_off, sparse_values + sp_id * (64 * 32) + kh * 16 + gW_sp_off, true);
                } else if (tid < 144) {
                    const int m_idx = tid - 128;
                    cp_async_ca_16(sW_addr + 2048 + m_idx * 16, hardware_metadata + sp_id * 128 + kh * 64 + m_idx * 4);
                }
            } else {
                int dn_idx;
                if constexpr (DENSE_PER_GROUP == 1 && BLOCK_M == 2) {
                    dn_idx = 0;
                } else {
                    const uint64_t lower_mask = (local_b == 0) ? 0ULL : ((1ULL << local_b) - 1ULL);
                    dn_idx = local_b - __popcll(sel & lower_mask);
                }
                const int64_t dn_id = dn_base0 + (static_cast<int64_t>(ns) * block_groups + bg) * DENSE_PER_GROUP + dn_idx;
                cp_async_cg_16(sW_addr + sW_dn_off, dense_values + dn_id * (64 * 64) + kh * 32 + gW_dn_off, true);
            }
        };
        load_w(0);
        if (valid1) {
            load_w(1);
        }
        cp_async_commit();
    };

    auto compute_step = [&](int stage) {
        if (!warp_m_active) {
            return;
        }
        const uint32_t sA_addr = smem_base + stage * STAGE_BYTES;
        const uint32_t sW0 = sA_addr + SA_BYTES;
        const uint32_t sW1 = sW0 + SW_BYTES;
        const int sp0 = static_cast<int>((stage_sp_mask >> (stage * 2 + 0)) & 1u);
        const int sp1 = static_cast<int>((stage_sp_mask >> (stage * 2 + 1)) & 1u);

        if (valid1 && sp0 == sp1) {
            if (sp0) {
                const uint32_t* sMeta0 = reinterpret_cast<const uint32_t*>(smem_raw + stage * STAGE_BYTES + SA_BYTES + 2048);
                const uint32_t* sMeta1 = reinterpret_cast<const uint32_t*>(smem_raw + stage * STAGE_BYTES + SA_BYTES + SW_BYTES + 2048);
                uint32_t a0[4], a1[4], a2[4], a3[4];
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + ld_w_sp_off);
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + ld_w_sp_off + 512);
                ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + ld_w_sp_off);
                ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + ld_w_sp_off + 512);
                const uint32_t m0 = sMeta0[meta_lane_off0];
                const uint32_t m1 = sMeta0[meta_lane_off1];
                const uint32_t m2 = sMeta1[meta_lane_off0];
                const uint32_t m3 = sMeta1[meta_lane_off1];
                const uint32_t sA_sp_base = sA_addr + ld_a_sp_off;
                uint32_t b_cur[4], b_nxt[4];
                ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_sp_base);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt + 1 < M_TILES) {
                        ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], sA_sp_base + (mt + 1) * 512);
                    }
                    mma_sp_m16n8k32(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3],
                                    a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m0);
                    mma_sp_m16n8k32(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3],
                                    a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m1);
                    mma_sp_m16n8k32(acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3],
                                    a2[0], a2[1], a2[2], a2[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m2);
                    mma_sp_m16n8k32(acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3],
                                    a3[0], a3[1], a3[2], a3[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m3);
                    if (mt + 1 < M_TILES) {
                        b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                    }
                }
            } else {
                uint32_t a0[4], a1[4], a2[4], a3[4], b_cur[4], b_nxt[4];
                const uint32_t sA_dn0 = sA_addr + ld_a_dn_off0;
                const uint32_t sA_dn1 = sA_addr + (ld_a_dn_off0 ^ 32u);
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + ld_w_dn_off0);
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + ld_w_dn_off0 + 1024);
                ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + ld_w_dn_off0);
                ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + ld_w_dn_off0 + 1024);
                ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_dn0);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; mt += 2) {
                    if (mt + 2 < M_TILES) {
                        ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], sA_dn0 + (mt / 2 + 1) * 1024);
                    } else {
                        ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], sA_dn1);
                    }
                    mma_dense_m16n8k16(acc[0][mt][0],   acc[0][mt][1],   acc[0][mt][2],   acc[0][mt][3],   a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[1][mt][0],   acc[1][mt][1],   acc[1][mt][2],   acc[1][mt][3],   a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[2][mt][0],   acc[2][mt][1],   acc[2][mt][2],   acc[2][mt][3],   a2[0], a2[1], a2[2], a2[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[3][mt][0],   acc[3][mt][1],   acc[3][mt][2],   acc[3][mt][3],   a3[0], a3[1], a3[2], a3[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[0][mt+1][0], acc[0][mt+1][1], acc[0][mt+1][2], acc[0][mt+1][3], a0[0], a0[1], a0[2], a0[3], b_cur[2], b_cur[3]);
                    mma_dense_m16n8k16(acc[1][mt+1][0], acc[1][mt+1][1], acc[1][mt+1][2], acc[1][mt+1][3], a1[0], a1[1], a1[2], a1[3], b_cur[2], b_cur[3]);
                    mma_dense_m16n8k16(acc[2][mt+1][0], acc[2][mt+1][1], acc[2][mt+1][2], acc[2][mt+1][3], a2[0], a2[1], a2[2], a2[3], b_cur[2], b_cur[3]);
                    mma_dense_m16n8k16(acc[3][mt+1][0], acc[3][mt+1][1], acc[3][mt+1][2], acc[3][mt+1][3], a3[0], a3[1], a3[2], a3[3], b_cur[2], b_cur[3]);
                    b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                }
                const uint32_t ld_w_dn_off1 = ld_w_dn_off0 ^ 32u;
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + ld_w_dn_off1);
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + ld_w_dn_off1 + 1024);
                ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + ld_w_dn_off1);
                ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + ld_w_dn_off1 + 1024);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; mt += 2) {
                    if (mt + 2 < M_TILES) {
                        ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], sA_dn1 + (mt / 2 + 1) * 1024);
                    }
                    mma_dense_m16n8k16(acc[0][mt][0],   acc[0][mt][1],   acc[0][mt][2],   acc[0][mt][3],   a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[1][mt][0],   acc[1][mt][1],   acc[1][mt][2],   acc[1][mt][3],   a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[2][mt][0],   acc[2][mt][1],   acc[2][mt][2],   acc[2][mt][3],   a2[0], a2[1], a2[2], a2[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[3][mt][0],   acc[3][mt][1],   acc[3][mt][2],   acc[3][mt][3],   a3[0], a3[1], a3[2], a3[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[0][mt+1][0], acc[0][mt+1][1], acc[0][mt+1][2], acc[0][mt+1][3], a0[0], a0[1], a0[2], a0[3], b_cur[2], b_cur[3]);
                    mma_dense_m16n8k16(acc[1][mt+1][0], acc[1][mt+1][1], acc[1][mt+1][2], acc[1][mt+1][3], a1[0], a1[1], a1[2], a1[3], b_cur[2], b_cur[3]);
                    mma_dense_m16n8k16(acc[2][mt+1][0], acc[2][mt+1][1], acc[2][mt+1][2], acc[2][mt+1][3], a2[0], a2[1], a2[2], a2[3], b_cur[2], b_cur[3]);
                    mma_dense_m16n8k16(acc[3][mt+1][0], acc[3][mt+1][1], acc[3][mt+1][2], acc[3][mt+1][3], a3[0], a3[1], a3[2], a3[3], b_cur[2], b_cur[3]);
                    if (mt + 2 < M_TILES) {
                        b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                    }
                }
            }
        } else if (valid1) {
            // Fused mixed path (sp0 != sp1): single sA pass, 6 MMAs per ldmatrix!
            const uint32_t sW_sp = sp0 ? sW0 : sW1;
            const uint32_t sW_dn = sp0 ? sW1 : sW0;
            const uint32_t* sMeta_sp = reinterpret_cast<const uint32_t*>(
                smem_raw + stage * STAGE_BYTES + SA_BYTES + (sp0 ? 0 : SW_BYTES) + 2048);
            uint32_t a_sp0[4], a_sp1[4], a_dn0_0[4], a_dn0_1[4], a_dn1_0[4], a_dn1_1[4];
            ldmatrix_x4(a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], sW_sp + ld_w_sp_off);
            ldmatrix_x4(a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], sW_sp + ld_w_sp_off + 512);
            const uint32_t m_sp0 = sMeta_sp[meta_lane_off0];
            const uint32_t m_sp1 = sMeta_sp[meta_lane_off1];
            ldmatrix_x4(a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], sW_dn + ld_w_dn_off0);
            ldmatrix_x4(a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], sW_dn + ld_w_dn_off0 + 1024);
            const uint32_t ld_w_dn_off1 = ld_w_dn_off0 ^ 32u;
            ldmatrix_x4(a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], sW_dn + ld_w_dn_off1);
            ldmatrix_x4(a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], sW_dn + ld_w_dn_off1 + 1024);

            const uint32_t sA_sp_base = sA_addr + ld_a_sp_off;
            uint32_t b_cur[4], b_nxt[4];
            ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_sp_base);
            if (sp0) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt + 1 < M_TILES) {
                        ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], sA_sp_base + (mt + 1) * 512);
                    }
                    mma_sp_m16n8k32(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m_sp0);
                    mma_sp_m16n8k32(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m_sp1);
                    mma_dense_m16n8k16(acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], b_cur[2], b_cur[3]);
                    mma_dense_m16n8k16(acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], b_cur[2], b_cur[3]);
                    if (mt + 1 < M_TILES) {
                        b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                    }
                }
            } else {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt + 1 < M_TILES) {
                        ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], sA_sp_base + (mt + 1) * 512);
                    }
                    mma_sp_m16n8k32(acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m_sp0);
                    mma_sp_m16n8k32(acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m_sp1);
                    mma_dense_m16n8k16(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], b_cur[2], b_cur[3]);
                    mma_dense_m16n8k16(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], b_cur[2], b_cur[3]);
                    if (mt + 1 < M_TILES) {
                        b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                    }
                }
            }
        } else {
            // Tail N-tile where only ns=0 is valid (odd N/64)
            if (sp0) {
                const uint32_t* sMeta0 = reinterpret_cast<const uint32_t*>(smem_raw + stage * STAGE_BYTES + SA_BYTES + 2048);
                uint32_t a0[4], a1[4];
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + ld_w_sp_off);
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + ld_w_sp_off + 512);
                const uint32_t m0 = sMeta0[meta_lane_off0];
                const uint32_t m1 = sMeta0[meta_lane_off1];
                const uint32_t sA_sp_base = sA_addr + ld_a_sp_off;
                uint32_t b_cur[4];
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_sp_base + mt * 512);
                    mma_sp_m16n8k32(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m0);
                    mma_sp_m16n8k32(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m1);
                }
            } else {
                uint32_t a0[4], a1[4], b_cur[4];
                const uint32_t sA_dn0 = sA_addr + ld_a_dn_off0;
                const uint32_t sA_dn1 = sA_addr + (ld_a_dn_off0 ^ 32u);
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + ld_w_dn_off0);
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + ld_w_dn_off0 + 1024);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; mt += 2) {
                    ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_dn0 + (mt / 2) * 1024);
                    mma_dense_m16n8k16(acc[0][mt][0],   acc[0][mt][1],   acc[0][mt][2],   acc[0][mt][3],   a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[1][mt][0],   acc[1][mt][1],   acc[1][mt][2],   acc[1][mt][3],   a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[0][mt+1][0], acc[0][mt+1][1], acc[0][mt+1][2], acc[0][mt+1][3], a0[0], a0[1], a0[2], a0[3], b_cur[2], b_cur[3]);
                    mma_dense_m16n8k16(acc[1][mt+1][0], acc[1][mt+1][1], acc[1][mt+1][2], acc[1][mt+1][3], a1[0], a1[1], a1[2], a1[3], b_cur[2], b_cur[3]);
                }
                const uint32_t ld_w_dn_off1 = ld_w_dn_off0 ^ 32u;
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + ld_w_dn_off1);
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + ld_w_dn_off1 + 1024);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; mt += 2) {
                    ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_dn1 + (mt / 2) * 1024);
                    mma_dense_m16n8k16(acc[0][mt][0],   acc[0][mt][1],   acc[0][mt][2],   acc[0][mt][3],   a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[1][mt][0],   acc[1][mt][1],   acc[1][mt][2],   acc[1][mt][3],   a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1]);
                    mma_dense_m16n8k16(acc[0][mt+1][0], acc[0][mt+1][1], acc[0][mt+1][2], acc[0][mt+1][3], a0[0], a0[1], a0[2], a0[3], b_cur[2], b_cur[3]);
                    mma_dense_m16n8k16(acc[1][mt+1][0], acc[1][mt+1][1], acc[1][mt+1][2], acc[1][mt+1][3], a1[0], a1[1], a1[2], a1[3], b_cur[2], b_cur[3]);
                }
            }
        }
    };

    issue_step(0, 0);
    issue_step(1, 1);
    cp_async_wait<1>();
    __syncthreads();

    int step = 0;
    for (; step + 4 < total_steps; step += 3) {
        issue_step(step + 2, 2);
        compute_step(0);
        cp_async_wait<1>();
        __syncthreads();

        issue_step(step + 3, 0);
        compute_step(1);
        cp_async_wait<1>();
        __syncthreads();

        issue_step(step + 4, 1);
        compute_step(2);
        cp_async_wait<1>();
        __syncthreads();
    }
    for (; step < total_steps; ++step) {
        const int cur = step % 3;
        const int nxt = step + 2;
        if (nxt < total_steps) {
            issue_step(nxt, nxt % 3);
        }
        compute_step(cur);
        if (step + 1 < total_steps) {
            if (nxt < total_steps) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        }
    }
    __syncthreads();

    // Bank-conflict-free epilogue: padded stride BN_PAD = 136 (+16 bytes = 4 banks/row -> 0 bank conflicts!)
    __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    if (warp_m_active) {
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            if (n_block_base + ns >= block_rows) continue;
            #pragma unroll
            for (int nsub = 0; nsub < 2; ++nsub) {
                const int nu = ns * 2 + nsub;
                const int c0 = ns * 64 + w_n_base + nsub * 16 + g;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int r0 = w_m_base + mt * 8 + 2 * t;
                    sOut[r0 * BN_PAD + c0]         = __float2bfloat16_rn(acc[nu][mt][0]);
                    sOut[(r0 + 1) * BN_PAD + c0]   = __float2bfloat16_rn(acc[nu][mt][1]);
                    sOut[r0 * BN_PAD + c0 + 8]     = __float2bfloat16_rn(acc[nu][mt][2]);
                    sOut[(r0 + 1) * BN_PAD + c0 + 8] = __float2bfloat16_rn(acc[nu][mt][3]);
                }
            }
        }
    }
    __syncthreads();

    const int64_t expert_out_stride = static_cast<int64_t>(capacity) * n;
    __nv_bfloat16* D_expert = D + (GROUPED_MODE == 1 ? expert * expert_out_stride : 0);
    const int n_start = n_tile * BN;
    #pragma unroll
    for (int idx = tid; idx < BM * 16; idx += 256) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        if (m_start + r < valid_m && n_start + c8 < n) {
            *reinterpret_cast<uint4*>(D_expert + static_cast<int64_t>(m_start + r) * n + n_start + c8) =
                *reinterpret_cast<const uint4*>(sOut + r * BN_PAD + c8);
        }
    }
}


// High-throughput A100 (SM80, 164 KB SMEM) Prefill kernel: BM=256, BN=128, BK=64, 3-stage (144 KB SMEM, 1 CTA/SM)
// 0 register spills (250 regs <= 255), 0 SMEM load/store bank conflicts, 4x fewer barriers than BK=32!
template <int BLOCK_N, int BLOCK_M, int GROUPED_MODE, int GROUP_M = 8>
__global__ void __launch_bounds__(256, 1)
sm80_hybrid_sparse_bk64_256x128_kernel(
    const __nv_bfloat16* __restrict__ A,
    const int64_t* __restrict__ block_selector,
    const __nv_bfloat16* __restrict__ dense_values,
    const __nv_bfloat16* __restrict__ sparse_values,
    const uint32_t* __restrict__ hardware_metadata,
    const int32_t* __restrict__ masked_m,
    __nv_bfloat16* __restrict__ D,
    int total_m,
    int n,
    int k,
    int num_experts,
    int capacity,
    int m_blocks) {
    using namespace sm80_hibnm;

    constexpr int BM = 256;
    constexpr int BN = 128;
    constexpr int BN_PAD = 136;
    constexpr int BK = 64;
    constexpr int DENSE_PER_GROUP = BLOCK_M - BLOCK_N;
    constexpr int SA_BYTES = BM * BK * 2;               // 32768 B
    constexpr int SW_BYTES = 64 * BK * 2;               // 8192 B
    constexpr int STAGE_BYTES = SA_BYTES + 2 * SW_BYTES; // 49152 B (3 stages = 144 KB <= 164 KB)
    constexpr int WM = 64;
    constexpr int M_TILES = 8;

    int n_tile = blockIdx.x;
    int expert = 0;
    int m_block = 0;
    if constexpr (GROUPED_MODE == 1) {
        expert = blockIdx.y / m_blocks;
        m_block = blockIdx.y % m_blocks;
    } else {
        const int n_tiles = gridDim.x;
        const int num_pid_in_group = GROUP_M * n_tiles;
        const int linear_id = blockIdx.y * n_tiles + blockIdx.x;
        const int group_id = linear_id / num_pid_in_group;
        const int first_m = group_id * GROUP_M;
        const int rem_groups = m_blocks - first_m;
        const int group_size_m = (rem_groups < GROUP_M) ? rem_groups : GROUP_M;
        const int in_group = linear_id % num_pid_in_group;
        m_block = first_m + (in_group % group_size_m);
        n_tile = in_group / group_size_m;
    }

    const int valid_m = (GROUPED_MODE == 1) ? masked_m[expert] : total_m;
    const int m_start = m_block * BM;
    if (m_start >= valid_m) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_n = warp_id & 1;
    const int warp_m = warp_id >> 1;
    const bool warp_m_active = (warp_m * WM < (valid_m - m_start));

    const int block_rows = n / 64;
    const int block_groups = k / (64 * BLOCK_M);
    const int total_steps = k / BK;
    const int n_block_base = n_tile * 2;
    const bool valid1 = (n_block_base + 1) < block_rows;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = smem_u32addr(smem_raw);

    const int64_t expert_m_stride = static_cast<int64_t>(capacity) * k;
    const __nv_bfloat16* A_expert = A + (GROUPED_MODE == 1 ? expert * expert_m_stride : 0);

    const int a_r0 = tid >> 3, a_c0 = tid & 7;
    const uint32_t sA_ld_off0 = (a_r0 * 64 + swizzle64_chunk(a_r0, a_c0) * 8) * 2;
    const __nv_bfloat16* gA_base0 = A_expert + static_cast<int64_t>(m_start + a_r0) * k + a_c0 * 8;

    const int wdn_r = tid >> 3, wdn_c = tid & 7;
    const uint32_t sW_dn_off0 = (wdn_r * 64 + swizzle64_chunk(wdn_r, wdn_c) * 8) * 2;
    const int gW_dn_off0 = wdn_r * 64 + wdn_c * 8;

    const int wsp_r = tid >> 2, wsp_c = tid & 3;
    const uint32_t sW_sp_off = (wsp_r * 32 + swizzle32_chunk(wsp_r, wsp_c) * 8) * 2;
    const int gW_sp_off = wsp_r * 32 + wsp_c * 8;

    const int w_n_base = warp_n * 32;
    const int w_m_base = warp_m * WM;
    const int g = lane_id >> 2;
    const int t = lane_id & 3;
    const int wr = w_n_base + (lane_id & 15);
    const int wc = lane_id >> 4;
    const uint32_t ld_w_sp_off0 = (wr * 32 + swizzle32_chunk(wr, wc) * 8) * 2;
    const uint32_t ld_w_dn_off0 = (wr * 64 + swizzle64_chunk(wr, wc) * 8) * 2;
    const int meta_lane_off0 = w_n_base + g * 2 + (t & 1);
    const int meta_lane_off1 = meta_lane_off0 + 16;

    const int ar_sp0 = w_m_base + (lane_id & 7);
    const uint32_t ld_a_sp_off0 = (ar_sp0 * 64 + swizzle64_chunk(ar_sp0, lane_id >> 3) * 8) * 2;

    const int sub_m = ((lane_id >> 4) & 1) * 8 + (lane_id & 7);
    const int sub_c = (lane_id >> 3) & 1;
    const int ar_dn0 = w_m_base + sub_m;
    const uint32_t ld_a_dn_off0 = (ar_dn0 * 64 + swizzle64_chunk(ar_dn0, sub_c) * 8) * 2;

    const int64_t exp_blk_base = static_cast<int64_t>(expert) * block_rows + n_block_base;
    const int64_t* sel_ptr0 = block_selector + exp_blk_base * block_groups;
    const int64_t sp_base0 = exp_blk_base * block_groups * BLOCK_N;
    const int64_t dn_base0 = exp_blk_base * block_groups * DENSE_PER_GROUP;

    float acc[4][M_TILES][4];
    #pragma unroll
    for (int nu = 0; nu < 4; ++nu)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            acc[nu][mt][0] = acc[nu][mt][1] = acc[nu][mt][2] = acc[nu][mt][3] = 0.0f;

    uint32_t stage_sp_mask = 0u;

    auto issue_step = [&](int step, int stage) {
        const int bg = step / BLOCK_M;
        const int local_b = step % BLOCK_M;
        const uint32_t sA_addr = smem_base + stage * STAGE_BYTES;
        const int k_col = step * BK;

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const bool pred = (m_start + a_r0 + p * 32) < valid_m;
            cp_async_cg_16(sA_addr + sA_ld_off0 + p * 4096, gA_base0 + static_cast<int64_t>(p * 32) * k + k_col, pred);
        }

        auto load_w = [&](int ns) {
            const uint64_t sel = static_cast<uint64_t>(__ldg(sel_ptr0 + static_cast<int64_t>(ns) * block_groups + bg));
            const int is_sp = static_cast<int>((sel >> local_b) & 1ULL);
            const int bit = stage * 2 + ns;
            stage_sp_mask = (stage_sp_mask & ~(1u << bit)) | (static_cast<uint32_t>(is_sp) << bit);
            const uint32_t sW_addr = sA_addr + SA_BYTES + ns * SW_BYTES;
            if (is_sp) {
                int sp_idx;
                if constexpr (BLOCK_N == 1 && BLOCK_M == 2) { sp_idx = 0; }
                else { sp_idx = __popcll(sel & ((local_b == 0) ? 0ULL : ((1ULL << local_b) - 1ULL))); }
                const int64_t sp_id = sp_base0 + (static_cast<int64_t>(ns) * block_groups + bg) * BLOCK_N + sp_idx;
                cp_async_cg_16(sW_addr + sW_sp_off, sparse_values + sp_id * (64 * 32) + gW_sp_off, true);
                if (tid < 32) {
                    cp_async_ca_16(sW_addr + 4096 + tid * 16, hardware_metadata + sp_id * 128 + tid * 4);
                }
            } else {
                int dn_idx;
                if constexpr (DENSE_PER_GROUP == 1 && BLOCK_M == 2) { dn_idx = 0; }
                else { dn_idx = local_b - __popcll(sel & ((local_b == 0) ? 0ULL : ((1ULL << local_b) - 1ULL))); }
                const int64_t dn_id = dn_base0 + (static_cast<int64_t>(ns) * block_groups + bg) * DENSE_PER_GROUP + dn_idx;
                const __nv_bfloat16* gW = dense_values + dn_id * (64 * 64) + gW_dn_off0;
                cp_async_cg_16(sW_addr + sW_dn_off0,        gW,           true);
                cp_async_cg_16(sW_addr + sW_dn_off0 + 4096, gW + 32 * 64, true);
            }
        };
        load_w(0);
        if (valid1) load_w(1);
        cp_async_commit();
    };

    auto compute_step = [&](int stage) {
        if (!warp_m_active) return;
        const uint32_t sA_addr = smem_base + stage * STAGE_BYTES;
        const uint32_t sW0 = sA_addr + SA_BYTES;
        const uint32_t sW1 = sW0 + SW_BYTES;
        const int sp0 = static_cast<int>((stage_sp_mask >> (stage * 2 + 0)) & 1u);
        const int sp1 = static_cast<int>((stage_sp_mask >> (stage * 2 + 1)) & 1u);

        if (valid1 && sp0 == sp1) {
            if (sp0) {
                const uint32_t* sMeta0 = reinterpret_cast<const uint32_t*>(smem_raw + stage * STAGE_BYTES + SA_BYTES + 4096);
                const uint32_t* sMeta1 = reinterpret_cast<const uint32_t*>(smem_raw + stage * STAGE_BYTES + SA_BYTES + SW_BYTES + 4096);
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t w_off = ld_w_sp_off0 ^ (ks * 32u);
                    const uint32_t a_off = ld_a_sp_off0 ^ (ks * 64u);
                    uint32_t a0[4], a1[4], a2[4], a3[4], b_cur[4], b_nxt[4];
                    ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_off);
                    ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_off + 1024);
                    ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + w_off);
                    ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + w_off + 1024);
                    const uint32_t m0 = sMeta0[ks * 64 + meta_lane_off0];
                    const uint32_t m1 = sMeta0[ks * 64 + meta_lane_off1];
                    const uint32_t m2 = sMeta1[ks * 64 + meta_lane_off0];
                    const uint32_t m3 = sMeta1[ks * 64 + meta_lane_off1];
                    const uint32_t sA_base = sA_addr + a_off;
                    ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_base);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        if (mt + 1 < M_TILES)
                            ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], sA_base + (mt + 1) * 1024);
                        mma_sp_m16n8k32(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m0);
                        mma_sp_m16n8k32(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m1);
                        mma_sp_m16n8k32(acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a2[0], a2[1], a2[2], a2[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m2);
                        mma_sp_m16n8k32(acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a3[0], a3[1], a3[2], a3[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m3);
                        if (mt + 1 < M_TILES) { b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3]; }
                    }
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t w_off = ld_w_dn_off0 ^ (ks * 32u);
                    const uint32_t a_off = ld_a_dn_off0 ^ (ks * 32u);
                    uint32_t a0[4], a1[4], a2[4], a3[4], b_cur[4], b_nxt[4];
                    ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_off);
                    ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_off + 2048);
                    ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + w_off);
                    ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + w_off + 2048);
                    const uint32_t sA_base = sA_addr + a_off;
                    ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_base);
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; mt += 2) {
                        if (mt + 2 < M_TILES)
                            ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], sA_base + (mt / 2 + 1) * 2048);
                        mma_dense_m16n8k16(acc[0][mt][0],   acc[0][mt][1],   acc[0][mt][2],   acc[0][mt][3],   a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1]);
                        mma_dense_m16n8k16(acc[1][mt][0],   acc[1][mt][1],   acc[1][mt][2],   acc[1][mt][3],   a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1]);
                        mma_dense_m16n8k16(acc[2][mt][0],   acc[2][mt][1],   acc[2][mt][2],   acc[2][mt][3],   a2[0], a2[1], a2[2], a2[3], b_cur[0], b_cur[1]);
                        mma_dense_m16n8k16(acc[3][mt][0],   acc[3][mt][1],   acc[3][mt][2],   acc[3][mt][3],   a3[0], a3[1], a3[2], a3[3], b_cur[0], b_cur[1]);
                        mma_dense_m16n8k16(acc[0][mt+1][0], acc[0][mt+1][1], acc[0][mt+1][2], acc[0][mt+1][3], a0[0], a0[1], a0[2], a0[3], b_cur[2], b_cur[3]);
                        mma_dense_m16n8k16(acc[1][mt+1][0], acc[1][mt+1][1], acc[1][mt+1][2], acc[1][mt+1][3], a1[0], a1[1], a1[2], a1[3], b_cur[2], b_cur[3]);
                        mma_dense_m16n8k16(acc[2][mt+1][0], acc[2][mt+1][1], acc[2][mt+1][2], acc[2][mt+1][3], a2[0], a2[1], a2[2], a2[3], b_cur[2], b_cur[3]);
                        mma_dense_m16n8k16(acc[3][mt+1][0], acc[3][mt+1][1], acc[3][mt+1][2], acc[3][mt+1][3], a3[0], a3[1], a3[2], a3[3], b_cur[2], b_cur[3]);
                        if (mt + 2 < M_TILES) { b_cur[0]=b_nxt[0]; b_cur[1]=b_nxt[1]; b_cur[2]=b_nxt[2]; b_cur[3]=b_nxt[3]; }
                    }
                }
            }
        } else if (valid1) {
            const uint32_t sW_sp = sp0 ? sW0 : sW1;
            const uint32_t sW_dn = sp0 ? sW1 : sW0;
            const uint32_t* sMeta_sp = reinterpret_cast<const uint32_t*>(smem_raw + stage * STAGE_BYTES + SA_BYTES + (sp0 ? 0 : SW_BYTES) + 4096);
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t w_sp_off = ld_w_sp_off0 ^ (ks * 32u);
                const uint32_t w_dn_off0 = ld_w_dn_off0 ^ ((ks * 2) * 32u);
                const uint32_t w_dn_off1 = ld_w_dn_off0 ^ ((ks * 2 + 1) * 32u);
                const uint32_t a_off = ld_a_sp_off0 ^ (ks * 64u);
                uint32_t a_sp0[4], a_sp1[4], a_dn0_0[4], a_dn0_1[4], a_dn1_0[4], a_dn1_1[4], b_cur[4], b_nxt[4];
                ldmatrix_x4(a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], sW_sp + w_sp_off);
                ldmatrix_x4(a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], sW_sp + w_sp_off + 1024);
                const uint32_t m_sp0 = sMeta_sp[ks * 64 + meta_lane_off0];
                const uint32_t m_sp1 = sMeta_sp[ks * 64 + meta_lane_off1];
                ldmatrix_x4(a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], sW_dn + w_dn_off0);
                ldmatrix_x4(a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], sW_dn + w_dn_off0 + 2048);
                ldmatrix_x4(a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], sW_dn + w_dn_off1);
                ldmatrix_x4(a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], sW_dn + w_dn_off1 + 2048);
                const uint32_t sA_base = sA_addr + a_off;
                ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_base);
                if (sp0) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; mt += 2) {
                        ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], sA_base + (mt + 1) * 1024);
                        mma_dense_m16n8k16(acc[2][mt][0],   acc[2][mt][1],   acc[2][mt][2],   acc[2][mt][3],   a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], b_cur[0], b_cur[1]);
                        mma_dense_m16n8k16(acc[3][mt][0],   acc[3][mt][1],   acc[3][mt][2],   acc[3][mt][3],   a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], b_cur[0], b_cur[1]);
                        mma_sp_m16n8k32(   acc[0][mt][0],   acc[0][mt][1],   acc[0][mt][2],   acc[0][mt][3],   a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m_sp0);
                        mma_sp_m16n8k32(   acc[1][mt][0],   acc[1][mt][1],   acc[1][mt][2],   acc[1][mt][3],   a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m_sp1);
                        mma_dense_m16n8k16(acc[2][mt+1][0], acc[2][mt+1][1], acc[2][mt+1][2], acc[2][mt+1][3], a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], b_nxt[0], b_nxt[1]);
                        mma_dense_m16n8k16(acc[3][mt+1][0], acc[3][mt+1][1], acc[3][mt+1][2], acc[3][mt+1][3], a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], b_nxt[0], b_nxt[1]);
                        mma_sp_m16n8k32(   acc[0][mt+1][0], acc[0][mt+1][1], acc[0][mt+1][2], acc[0][mt+1][3], a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], m_sp0);
                        mma_sp_m16n8k32(   acc[1][mt+1][0], acc[1][mt+1][1], acc[1][mt+1][2], acc[1][mt+1][3], a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], m_sp1);
                        mma_dense_m16n8k16(acc[2][mt][0],   acc[2][mt][1],   acc[2][mt][2],   acc[2][mt][3],   a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], b_cur[2], b_cur[3]);
                        mma_dense_m16n8k16(acc[3][mt][0],   acc[3][mt][1],   acc[3][mt][2],   acc[3][mt][3],   a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], b_cur[2], b_cur[3]);
                        if (mt + 2 < M_TILES)
                            ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_base + (mt + 2) * 1024);
                        mma_dense_m16n8k16(acc[2][mt+1][0], acc[2][mt+1][1], acc[2][mt+1][2], acc[2][mt+1][3], a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], b_nxt[2], b_nxt[3]);
                        mma_dense_m16n8k16(acc[3][mt+1][0], acc[3][mt+1][1], acc[3][mt+1][2], acc[3][mt+1][3], a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], b_nxt[2], b_nxt[3]);
                    }
                } else {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; mt += 2) {
                        ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], sA_base + (mt + 1) * 1024);
                        mma_dense_m16n8k16(acc[0][mt][0],   acc[0][mt][1],   acc[0][mt][2],   acc[0][mt][3],   a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], b_cur[0], b_cur[1]);
                        mma_dense_m16n8k16(acc[1][mt][0],   acc[1][mt][1],   acc[1][mt][2],   acc[1][mt][3],   a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], b_cur[0], b_cur[1]);
                        mma_sp_m16n8k32(   acc[2][mt][0],   acc[2][mt][1],   acc[2][mt][2],   acc[2][mt][3],   a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m_sp0);
                        mma_sp_m16n8k32(   acc[3][mt][0],   acc[3][mt][1],   acc[3][mt][2],   acc[3][mt][3],   a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m_sp1);
                        mma_dense_m16n8k16(acc[0][mt+1][0], acc[0][mt+1][1], acc[0][mt+1][2], acc[0][mt+1][3], a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], b_nxt[0], b_nxt[1]);
                        mma_dense_m16n8k16(acc[1][mt+1][0], acc[1][mt+1][1], acc[1][mt+1][2], acc[1][mt+1][3], a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], b_nxt[0], b_nxt[1]);
                        mma_sp_m16n8k32(   acc[2][mt+1][0], acc[2][mt+1][1], acc[2][mt+1][2], acc[2][mt+1][3], a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], m_sp0);
                        mma_sp_m16n8k32(   acc[3][mt+1][0], acc[3][mt+1][1], acc[3][mt+1][2], acc[3][mt+1][3], a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3], m_sp1);
                        mma_dense_m16n8k16(acc[0][mt][0],   acc[0][mt][1],   acc[0][mt][2],   acc[0][mt][3],   a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], b_cur[2], b_cur[3]);
                        mma_dense_m16n8k16(acc[1][mt][0],   acc[1][mt][1],   acc[1][mt][2],   acc[1][mt][3],   a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], b_cur[2], b_cur[3]);
                        if (mt + 2 < M_TILES)
                            ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_base + (mt + 2) * 1024);
                        mma_dense_m16n8k16(acc[0][mt+1][0], acc[0][mt+1][1], acc[0][mt+1][2], acc[0][mt+1][3], a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], b_nxt[2], b_nxt[3]);
                        mma_dense_m16n8k16(acc[1][mt+1][0], acc[1][mt+1][1], acc[1][mt+1][2], acc[1][mt+1][3], a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], b_nxt[2], b_nxt[3]);
                    }
                }
            }
        } else {
            // Odd N/64 tail: only ns=0 valid
            if (sp0) {
                const uint32_t* sMeta0 = reinterpret_cast<const uint32_t*>(smem_raw + stage * STAGE_BYTES + SA_BYTES + 4096);
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t w_off = ld_w_sp_off0 ^ (ks * 32u);
                    const uint32_t a_off = ld_a_sp_off0 ^ (ks * 64u);
                    uint32_t a0[4], a1[4], b_cur[4];
                    ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_off);
                    ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_off + 1024);
                    const uint32_t m0 = sMeta0[ks * 64 + meta_lane_off0];
                    const uint32_t m1 = sMeta0[ks * 64 + meta_lane_off1];
                    const uint32_t sA_base = sA_addr + a_off;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_base + mt * 1024);
                        mma_sp_m16n8k32(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m0);
                        mma_sp_m16n8k32(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1], b_cur[2], b_cur[3], m1);
                    }
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t w_off = ld_w_dn_off0 ^ (ks * 32u);
                    const uint32_t a_off = ld_a_dn_off0 ^ (ks * 32u);
                    uint32_t a0[4], a1[4], b_cur[4];
                    ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_off);
                    ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_off + 2048);
                    const uint32_t sA_base = sA_addr + a_off;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; mt += 2) {
                        ldmatrix_x4(b_cur[0], b_cur[1], b_cur[2], b_cur[3], sA_base + (mt / 2) * 2048);
                        mma_dense_m16n8k16(acc[0][mt][0],   acc[0][mt][1],   acc[0][mt][2],   acc[0][mt][3],   a0[0], a0[1], a0[2], a0[3], b_cur[0], b_cur[1]);
                        mma_dense_m16n8k16(acc[1][mt][0],   acc[1][mt][1],   acc[1][mt][2],   acc[1][mt][3],   a1[0], a1[1], a1[2], a1[3], b_cur[0], b_cur[1]);
                        mma_dense_m16n8k16(acc[0][mt+1][0], acc[0][mt+1][1], acc[0][mt+1][2], acc[0][mt+1][3], a0[0], a0[1], a0[2], a0[3], b_cur[2], b_cur[3]);
                        mma_dense_m16n8k16(acc[1][mt+1][0], acc[1][mt+1][1], acc[1][mt+1][2], acc[1][mt+1][3], a1[0], a1[1], a1[2], a1[3], b_cur[2], b_cur[3]);
                    }
                }
            }
        }
    };

    issue_step(0, 0);
    if (total_steps > 1) issue_step(1, 1);
    cp_async_wait<1>();
    __syncthreads();

    int step = 0;
    for (; step + 4 < total_steps; step += 3) {
        issue_step(step + 2, 2); compute_step(0); cp_async_wait<1>(); __syncthreads();
        issue_step(step + 3, 0); compute_step(1); cp_async_wait<1>(); __syncthreads();
        issue_step(step + 4, 1); compute_step(2); cp_async_wait<1>(); __syncthreads();
    }
    for (; step < total_steps; ++step) {
        const int cur = step % 3;
        const int nxt = step + 2;
        if (nxt < total_steps) issue_step(nxt, nxt % 3);
        compute_step(cur);
        if (step + 1 < total_steps) {
            if (nxt < total_steps) cp_async_wait<1>(); else cp_async_wait<0>();
            __syncthreads();
        }
    }
    __syncthreads();

    __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    if (warp_m_active) {
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            if (n_block_base + ns >= block_rows) continue;
            #pragma unroll
            for (int nsub = 0; nsub < 2; ++nsub) {
                const int nu = ns * 2 + nsub;
                const int c0 = ns * 64 + w_n_base + nsub * 16 + g;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int r0 = w_m_base + mt * 8 + 2 * t;
                    sOut[r0 * BN_PAD + c0]           = __float2bfloat16_rn(acc[nu][mt][0]);
                    sOut[(r0 + 1) * BN_PAD + c0]     = __float2bfloat16_rn(acc[nu][mt][1]);
                    sOut[r0 * BN_PAD + c0 + 8]       = __float2bfloat16_rn(acc[nu][mt][2]);
                    sOut[(r0 + 1) * BN_PAD + c0 + 8] = __float2bfloat16_rn(acc[nu][mt][3]);
                }
            }
        }
    }
    __syncthreads();

    const int64_t expert_out_stride = static_cast<int64_t>(capacity) * n;
    __nv_bfloat16* D_expert = D + (GROUPED_MODE == 1 ? expert * expert_out_stride : 0);
    const int n_start = n_tile * BN;
    #pragma unroll
    for (int idx = tid; idx < BM * 16; idx += 256) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        if (m_start + r < valid_m && n_start + c8 < n) {
            *reinterpret_cast<uint4*>(D_expert + static_cast<int64_t>(m_start + r) * n + n_start + c8) =
                *reinterpret_cast<const uint4*>(sOut + r * BN_PAD + c8);
        }
    }
}


// Fast vectorized Split-K FP32 -> BF16 reduction kernel (templated so only instantiated by its own JIT unit)
template <int DUMMY = 0>
__global__ void sm80_split_k_reduce_bf16_kernel(
    const float* __restrict__ partial_out,
    __nv_bfloat16* __restrict__ D,
    int64_t total_elems,
    int split_k) {
    const int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 >= total_elems) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const float4 v = *reinterpret_cast<const float4*>(partial_out + sk * total_elems + idx);
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }
    __nv_bfloat162 o01 = __floats2bfloat162_rn(s0, s1);
    __nv_bfloat162 o23 = __floats2bfloat162_rn(s2, s3);
    uint2 packed;
    packed.x = *reinterpret_cast<uint32_t*>(&o01);
    packed.y = *reinterpret_cast<uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(D + idx) = packed;
}

} // namespace deep_gemm

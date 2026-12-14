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
template <int BM, int BN, int BLOCK_N, int BLOCK_M, int NUM_STAGES, int GROUPED_MODE>
__global__ void __launch_bounds__(((BM == 128 || BN == 128) ? 256 : 128), ((BM == 128 && BN == 128) ? 1 : 2))
sm80_hybrid_sparse_cp_async_kernel(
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

    constexpr int BK = 64;
    constexpr int BLOCK_H = 64;
    constexpr int N_SUBS = BN / BLOCK_H;          // 1 (BN=64) or 2 (BN=128)
    constexpr int DENSE_PER_GROUP = BLOCK_M - BLOCK_N;

    constexpr int WARPS_N = 4;                  // Each warp_n (0..3) directly matches hardware_metadata warp index!
    constexpr int WARPS_M = (BM == 128 || BN == 128) ? 2 : 1;
    constexpr int NUM_WARPS = WARPS_M * WARPS_N;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int M_TILES = WM / 8;

    const int n_tile = blockIdx.x;
    const int expert = (GROUPED_MODE == 1) ? (blockIdx.y / m_blocks) : 0;
    const int m_block = (GROUPED_MODE == 1) ? (blockIdx.y % m_blocks) : blockIdx.y;

    const int valid_m = (GROUPED_MODE == 1) ? masked_m[expert] : total_m;
    const int m_start = m_block * BM;
    if (m_start >= valid_m) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_n = warp_id & 3;
    const int warp_m = warp_id >> 2;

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

    float acc[N_SUBS][M_TILES][4];
    #pragma unroll
    for (int ns = 0; ns < N_SUBS; ++ns) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            acc[ns][mt][0] = 0.0f;
            acc[ns][mt][1] = 0.0f;
            acc[ns][mt][2] = 0.0f;
            acc[ns][mt][3] = 0.0f;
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
    };

    const int prefetch_blocks = (total_k_blocks < (NUM_STAGES - 1)) ? total_k_blocks : (NUM_STAGES - 1);
    for (int s = 0; s < prefetch_blocks; ++s) {
        issue_stage_load(s, s);
    }

    for (int kb = 0; kb < total_k_blocks; ++kb) {
        const int next_kb = kb + (NUM_STAGES - 1);
        if (next_kb < total_k_blocks) {
            issue_stage_load(next_kb, next_kb % NUM_STAGES);
            cp_async_wait<NUM_STAGES - 1>();
        } else {
            const int remaining = total_k_blocks - 1 - kb;
            if (remaining == 0) {
                cp_async_wait<0>();
            } else if (remaining == 1) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<2>();
            }
        }
        __syncthreads();

        compute_stage(kb % NUM_STAGES);

        __syncthreads();
    }

    __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    const int g = lane_id >> 2;
    const int t = lane_id & 3;
    const int w_n_base = warp_n * 16;
    const int w_m_base = warp_m * WM;

    if (warp_m_active) {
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
    __syncthreads();

    const int64_t expert_out_stride = static_cast<int64_t>(capacity) * n;
    __nv_bfloat16* D_expert = D + (GROUPED_MODE == 1 ? expert * expert_out_stride : 0);
    const int n_start = n_tile * BN;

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

} // namespace deep_gemm

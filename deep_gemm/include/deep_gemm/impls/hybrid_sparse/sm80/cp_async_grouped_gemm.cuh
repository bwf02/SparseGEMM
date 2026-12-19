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
    return chunk ^ (((row >> 1) & 1) << 1) ^ ((row >> 2) & 1);
}
__device__ __forceinline__ void ld_shared_u32(uint32_t& r, uint32_t smem_addr) {
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(r) : "r"(smem_addr));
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
__global__ void __launch_bounds__(((BM == 128 || BN == 128) ? 256 : 128), ((BM == 32 && BN == 64) ? 4 : ((BM == 128 && BN == 128) ? 1 : 2)))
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
    } else if constexpr (GROUPED_MODE == 2) {
        m_block = blockIdx.y;
        const int row0 = m_block * BM;
        int lo = 0, hi = num_experts - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (masked_m[mid] <= row0) lo = mid + 1;
            else hi = mid;
        }
        expert = lo;
        if (row0 >= masked_m[expert]) return;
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

    const int valid_m = (GROUPED_MODE >= 1) ? masked_m[expert] : total_m;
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

    __shared__ uint8_t sSel[256];
    const bool use_ssel = (GROUPED_MODE == 0 && N_SUBS == 1 && BLOCK_M == 2 && block_groups <= 256 && n_block_base < block_rows);
    if constexpr (GROUPED_MODE == 0 && N_SUBS == 1 && BLOCK_M == 2) {
        if (use_ssel) {
            const int64_t sel_row_base0 = static_cast<int64_t>(n_block_base) * block_groups;
            for (int g = tid; g < block_groups; g += NUM_THREADS) {
                sSel[g] = static_cast<uint8_t>(block_selector[sel_row_base0 + g]);
            }
            __syncthreads();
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
            uint64_t sel;
            if constexpr (GROUPED_MODE == 0 && N_SUBS == 1 && BLOCK_M == 2) {
                sel = use_ssel
                    ? static_cast<uint64_t>(sSel[bg])
                    : static_cast<uint64_t>(block_selector[static_cast<int64_t>(n_blk) * block_groups + bg]);
            } else {
                const int64_t sel_row_base = (static_cast<int64_t>(expert) * block_rows + n_blk) * block_groups;
                sel = static_cast<uint64_t>(block_selector[sel_row_base + bg]);
            }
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
                if (w_m_base + mt * 8 >= rem_m) break;
                if (mt + 1 < M_TILES && (w_m_base + (mt + 1) * 8 < rem_m)) {
                    const int a_row = w_m_base + (mt + 1) * 8 + (lane_id & 7);
                    const int a_chunk = kt * 4 + (lane_id >> 3);
                    const int a_sc = swizzle64_chunk(a_row, a_chunk);
                    ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3],
                                smem_u32addr(sA + a_row * 64 + a_sc * 8));
                }
                mma_sp_m16n8k32(
                    acc[ns][mt][0], acc[ns][mt][1], acc[ns][mt][2], acc[ns][mt][3],
                    a0, a1, a2, a3, b_cur[0], b_cur[1], b_cur[2], b_cur[3], meta);
                if (mt + 1 < M_TILES && (w_m_base + (mt + 1) * 8 < rem_m)) {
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
                if (w_m_base + mt * 8 >= rem_m) break;
                if (mt + 2 < M_TILES && (w_m_base + (mt + 2) * 8 < rem_m)) {
                    const int a_row = w_m_base + (mt + 2) * 8 + sub_m;
                    const int a_chunk = kt * 2 + sub_c;
                    const int a_sc = swizzle64_chunk(a_row, a_chunk);
                    ldmatrix_x4(b_nxt[0], b_nxt[1], b_nxt[2], b_nxt[3],
                                smem_u32addr(sA + a_row * 64 + a_sc * 8));
                }
                mma_dense_m16n8k16(
                    acc[ns][mt][0], acc[ns][mt][1], acc[ns][mt][2], acc[ns][mt][3],
                    a0, a1, a2, a3, b_cur[0], b_cur[1]);
                if (w_m_base + (mt + 1) * 8 < rem_m) {
                    mma_dense_m16n8k16(
                        acc[ns][mt + 1][0], acc[ns][mt + 1][1], acc[ns][mt + 1][2], acc[ns][mt + 1][3],
                        a0, a1, a2, a3, b_cur[2], b_cur[3]);
                }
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


// High-throughput A100 (SM80, 164 KB SMEM) Prefill kernel: BM=256, BN=128, BK=64, 3-stage (148 KB SMEM, 1 CTA/SM)
// V6: SMEM selector preload + true b[2][4] ping-pong + zero-bubble a-prefetch across ks + interleaved cp.async + 0 spills + 0 bank conflicts!
template <int BLOCK_N, int BLOCK_M, int GROUPED_MODE, bool USE_SPLIT_K = false, int GROUP_M = 8>
__global__ void __launch_bounds__(256, 1)
sm80_hybrid_sparse_bk64_256x128_kernel(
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

    constexpr int BM = 256, BN = 128, BK = 64, BN_PAD = 136;
    constexpr int DENSE_PER_GROUP = BLOCK_M - BLOCK_N;
    constexpr int SA_BYTES = BM * BK * 2;
    constexpr int SW_BYTES = 64 * BK * 2;
    constexpr int STAGE_BYTES = SA_BYTES + 2 * SW_BYTES; // 49152 B (x3 = 147456 B)
    constexpr int WM = 64, M_TILES = 8;

    int n_tile = blockIdx.x;
    int expert = 0;
    int m_block = 0;
    int sk_idx = 0;
    if constexpr (GROUPED_MODE == 1) {
        expert = blockIdx.y / m_blocks;
        m_block = blockIdx.y % m_blocks;
    } else if constexpr (USE_SPLIT_K) {
        sk_idx = blockIdx.y / m_blocks;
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
    const int full_steps = k / BK;
    int step_start = 0;
    int step_end = full_steps;
    if constexpr (USE_SPLIT_K) {
        const int steps_per_sk = (full_steps + split_k - 1) / split_k;
        step_start = sk_idx * steps_per_sk;
        step_end = (step_start + steps_per_sk < full_steps) ? (step_start + steps_per_sk) : full_steps;
        if (step_start >= step_end) return;
    }
    const int total_steps = step_end;
    const int n_block_base = n_tile * 2;
    const bool valid1 = (n_block_base + 1) < block_rows;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = smem_u32addr(smem_raw);
    uint8_t* sSel0 = smem_raw + 3 * STAGE_BYTES;
    uint8_t* sSel1 = sSel0 + 512;
    uint8_t* sIdx0 = sSel1 + 512;
    uint8_t* sIdx1 = sIdx0 + 512;

    const int64_t exp_blk_base = static_cast<int64_t>(expert) * block_rows + n_block_base;
    const int64_t* sel_ptr0 = block_selector + exp_blk_base * block_groups;
    for (int st = tid; st < full_steps; st += 256) {
        int bg = st / BLOCK_M, lb = st % BLOCK_M;
        uint64_t w0 = static_cast<uint64_t>(sel_ptr0[bg]);
        uint8_t sp0_b = static_cast<uint8_t>((w0 >> lb) & 1ULL);
        sSel0[st] = sp0_b;
        if constexpr (BLOCK_N == 1 && BLOCK_M == 2) {
            sIdx0[st] = 0;
        } else {
            uint64_t mask = (lb == 0) ? 0ULL : ((1ULL << lb) - 1ULL);
            int pop = __popcll(w0 & mask);
            sIdx0[st] = static_cast<uint8_t>(sp0_b ? pop : (lb - pop));
        }
        if (valid1) {
            uint64_t w1 = static_cast<uint64_t>(sel_ptr0[block_groups + bg]);
            uint8_t sp1_b = static_cast<uint8_t>((w1 >> lb) & 1ULL);
            sSel1[st] = sp1_b;
            if constexpr (BLOCK_N == 1 && BLOCK_M == 2) {
                sIdx1[st] = 0;
            } else {
                uint64_t mask = (lb == 0) ? 0ULL : ((1ULL << lb) - 1ULL);
                int pop = __popcll(w1 & mask);
                sIdx1[st] = static_cast<uint8_t>(sp1_b ? pop : (lb - pop));
            }
        } else {
            sSel1[st] = 0;
            sIdx1[st] = 0;
        }
    }
    __syncthreads();

    const int64_t expert_m_stride = static_cast<int64_t>(capacity) * k;
    const __nv_bfloat16* A_expert = A + (GROUPED_MODE == 1 ? expert * expert_m_stride : 0);

    const int a_r0 = tid >> 3, a_c0 = tid & 7;
    const uint32_t sA_ld_off0 = (a_r0 * 64 + swizzle64_chunk(a_r0, a_c0) * 8) * 2;
    const __nv_bfloat16* gA_base0 = A_expert + static_cast<int64_t>(m_start + a_r0) * k + a_c0 * 8;
    uint8_t a_pred_mask = 0;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        if (m_start + a_r0 + p * 32 < valid_m) a_pred_mask |= (1u << p);
    }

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

    const int64_t sp_base0 = exp_blk_base * block_groups * BLOCK_N;
    const int64_t dn_base0 = exp_blk_base * block_groups * DENSE_PER_GROUP;

    float acc[4][M_TILES][4];
    #pragma unroll
    for (int nu = 0; nu < 4; ++nu)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            acc[nu][mt][0] = acc[nu][mt][1] = acc[nu][mt][2] = acc[nu][mt][3] = 0.0f;

    auto issue_A_half = [&](int step, int stage, int half) {
        if (step >= total_steps) return;
        const uint32_t sA_addr = smem_base + stage * STAGE_BYTES;
        const int k_col = step * BK;
        const int p0 = half * 4;
        #pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
            const int p = p0 + dp;
            cp_async_cg_16(sA_addr + sA_ld_off0 + p * 4096,
                           gA_base0 + static_cast<int64_t>(p * 32) * k + k_col,
                           (a_pred_mask >> p) & 1u);
        }
    };

    auto issue_W_one = [&](int step, int stage, int ns) {
        if (step >= total_steps || (ns == 1 && !valid1)) return;
        const int bg = step / BLOCK_M;
        const int is_sp = (ns == 0) ? sSel0[step] : sSel1[step];
        const int lidx = (BLOCK_N == 1 && BLOCK_M == 2) ? 0 : ((ns == 0) ? sIdx0[step] : sIdx1[step]);
        const uint32_t sW_addr = smem_base + stage * STAGE_BYTES + SA_BYTES + ns * SW_BYTES;
        if (is_sp) {
            const int64_t sp_id = sp_base0 + (static_cast<int64_t>(ns) * block_groups + bg) * BLOCK_N + lidx;
            cp_async_cg_16(sW_addr + sW_sp_off, sparse_values + sp_id * (64 * 32) + gW_sp_off, true);
            if (tid < 32) {
                cp_async_ca_16(sW_addr + 4096 + tid * 16, hardware_metadata + sp_id * 128 + tid * 4);
            }
        } else {
            const int64_t dn_id = dn_base0 + (static_cast<int64_t>(ns) * block_groups + bg) * DENSE_PER_GROUP + lidx;
            const __nv_bfloat16* gW = dense_values + dn_id * (64 * 64) + gW_dn_off0;
            cp_async_cg_16(sW_addr + sW_dn_off0,        gW,           true);
            cp_async_cg_16(sW_addr + sW_dn_off0 + 4096, gW + 32 * 64, true);
        }
    };

    issue_A_half(step_start,     0, 0); issue_A_half(step_start,     0, 1); issue_W_one(step_start,     0, 0); issue_W_one(step_start,     0, 1); cp_async_commit();
    issue_A_half(step_start + 1, 1, 0); issue_A_half(step_start + 1, 1, 1); issue_W_one(step_start + 1, 1, 0); issue_W_one(step_start + 1, 1, 1); cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    auto compute_and_prefetch = [&](int cur_step, int cur_stage, int nxt_step, int nxt_stage) {
        const uint32_t sA_addr = smem_base + cur_stage * STAGE_BYTES;
        const uint32_t sW0 = sA_addr + SA_BYTES;
        const uint32_t sW1 = sW0 + SW_BYTES;
        const int sp0 = sSel0[cur_step];
        const int sp1 = sSel1[cur_step];

        if (valid1 && sp0 == sp1) {
            if (sp0) {
                const uint32_t* sMeta0 = reinterpret_cast<const uint32_t*>(smem_raw + cur_stage * STAGE_BYTES + SA_BYTES + 4096);
                const uint32_t* sMeta1 = reinterpret_cast<const uint32_t*>(smem_raw + cur_stage * STAGE_BYTES + SA_BYTES + SW_BYTES + 4096);
                uint32_t a0[4], a1[4], a2[4], a3[4], b[2][4];
                ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], sA_addr + ld_a_sp_off0);
                ldmatrix_x4(b[1][0], b[1][1], b[1][2], b[1][3], sA_addr + ld_a_sp_off0 + 1024);
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + ld_w_sp_off0);
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + ld_w_sp_off0 + 1024);
                ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + ld_w_sp_off0);
                ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + ld_w_sp_off0 + 1024);
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t m0 = sMeta0[ks * 64 + meta_lane_off0];
                    const uint32_t m1 = sMeta0[ks * 64 + meta_lane_off1];
                    const uint32_t m2 = sMeta1[ks * 64 + meta_lane_off0];
                    const uint32_t m3 = sMeta1[ks * 64 + meta_lane_off1];
                    const uint32_t sA_base = sA_addr + (ld_a_sp_off0 ^ (ks * 64u));
                    const uint32_t w_nxt = ld_w_sp_off0 ^ 32u;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int cur = mt & 1;
                        mma_sp_m16n8k32(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a0[0], a0[1], a0[2], a0[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m0);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_nxt);
                        mma_sp_m16n8k32(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a1[0], a1[1], a1[2], a1[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m1);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_nxt + 1024);
                        if (mt == 2) issue_A_half(nxt_step, nxt_stage, ks);
                        if (mt == 5) issue_W_one(nxt_step, nxt_stage, ks);
                        mma_sp_m16n8k32(acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a2[0], a2[1], a2[2], a2[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m2);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + w_nxt);
                        mma_sp_m16n8k32(acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a3[0], a3[1], a3[2], a3[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m3);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + w_nxt + 1024);
                        if (mt + 2 < M_TILES)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_base + (mt + 2) * 1024);
                        else if (ks == 0)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_addr + (ld_a_sp_off0 ^ 64u) + (mt - (M_TILES - 2)) * 1024);
                    }
                }
            } else {
                uint32_t a0[4], a1[4], a2[4], a3[4], b[2][4];
                ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], sA_addr + ld_a_dn_off0);
                ldmatrix_x4(b[1][0], b[1][1], b[1][2], b[1][3], sA_addr + ld_a_dn_off0 + 2048);
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + ld_w_dn_off0);
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + ld_w_dn_off0 + 2048);
                ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + ld_w_dn_off0);
                ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + ld_w_dn_off0 + 2048);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t sA_base = sA_addr + (ld_a_dn_off0 ^ (ks * 32u));
                    const uint32_t w_nxt = ld_w_dn_off0 ^ ((ks + 1) * 32u);
                    #pragma unroll
                    for (int mp = 0; mp < 4; ++mp) {
                        const int cur = mp & 1;
                        const int mt0 = mp * 2;
                        mma_dense_m16n8k16(acc[0][mt0][0],   acc[0][mt0][1],   acc[0][mt0][2],   acc[0][mt0][3],   a0[0], a0[1], a0[2], a0[3], b[cur][0], b[cur][1]);
                        mma_dense_m16n8k16(acc[1][mt0][0],   acc[1][mt0][1],   acc[1][mt0][2],   acc[1][mt0][3],   a1[0], a1[1], a1[2], a1[3], b[cur][0], b[cur][1]);
                        mma_dense_m16n8k16(acc[2][mt0][0],   acc[2][mt0][1],   acc[2][mt0][2],   acc[2][mt0][3],   a2[0], a2[1], a2[2], a2[3], b[cur][0], b[cur][1]);
                        mma_dense_m16n8k16(acc[3][mt0][0],   acc[3][mt0][1],   acc[3][mt0][2],   acc[3][mt0][3],   a3[0], a3[1], a3[2], a3[3], b[cur][0], b[cur][1]);
                        if (mp == 1 && ks == 0) issue_A_half(nxt_step, nxt_stage, 0);
                        if (mp == 1 && ks == 1) issue_A_half(nxt_step, nxt_stage, 1);
                        if (mp == 1 && ks == 2) issue_W_one(nxt_step, nxt_stage, 0);
                        if (mp == 1 && ks == 3) issue_W_one(nxt_step, nxt_stage, 1);
                        mma_dense_m16n8k16(acc[0][mt0+1][0], acc[0][mt0+1][1], acc[0][mt0+1][2], acc[0][mt0+1][3], a0[0], a0[1], a0[2], a0[3], b[cur][2], b[cur][3]);
                        if (mp == 3 && ks < 3) ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_nxt);
                        mma_dense_m16n8k16(acc[1][mt0+1][0], acc[1][mt0+1][1], acc[1][mt0+1][2], acc[1][mt0+1][3], a1[0], a1[1], a1[2], a1[3], b[cur][2], b[cur][3]);
                        if (mp == 3 && ks < 3) ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_nxt + 2048);
                        mma_dense_m16n8k16(acc[2][mt0+1][0], acc[2][mt0+1][1], acc[2][mt0+1][2], acc[2][mt0+1][3], a2[0], a2[1], a2[2], a2[3], b[cur][2], b[cur][3]);
                        if (mp == 3 && ks < 3) ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + w_nxt);
                        mma_dense_m16n8k16(acc[3][mt0+1][0], acc[3][mt0+1][1], acc[3][mt0+1][2], acc[3][mt0+1][3], a3[0], a3[1], a3[2], a3[3], b[cur][2], b[cur][3]);
                        if (mp == 3 && ks < 3) ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + w_nxt + 2048);
                        if (mp + 2 < 4)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_base + (mp + 2) * 2048);
                        else if (ks < 3)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_addr + (ld_a_dn_off0 ^ ((ks + 1) * 32u)) + (mp - 2) * 2048);
                    }
                }
            }
        } else if (valid1) {
            const uint32_t sW_sp = sp0 ? sW0 : sW1;
            const uint32_t sW_dn = sp0 ? sW1 : sW0;
            const uint32_t* sMeta_sp = reinterpret_cast<const uint32_t*>(smem_raw + cur_stage * STAGE_BYTES + SA_BYTES + (sp0 ? 0 : SW_BYTES) + 4096);
            uint32_t a_sp0[4], a_sp1[4], a_dn0_0[4], a_dn0_1[4], a_dn1_0[4], a_dn1_1[4], b[2][4];
            ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], sA_addr + ld_a_sp_off0);
            ldmatrix_x4(b[1][0], b[1][1], b[1][2], b[1][3], sA_addr + ld_a_sp_off0 + 1024);
            ldmatrix_x4(a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], sW_dn + ld_w_dn_off0);
            ldmatrix_x4(a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], sW_dn + ld_w_dn_off0 + 2048);
            ldmatrix_x4(a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], sW_sp + ld_w_sp_off0);
            ldmatrix_x4(a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], sW_sp + ld_w_sp_off0 + 1024);
            ldmatrix_x4(a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], sW_dn + (ld_w_dn_off0 ^ 32u));
            ldmatrix_x4(a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], sW_dn + (ld_w_dn_off0 ^ 32u) + 2048);
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t m_sp0 = sMeta_sp[ks * 64 + meta_lane_off0];
                const uint32_t m_sp1 = sMeta_sp[ks * 64 + meta_lane_off1];
                const uint32_t sA_base = sA_addr + (ld_a_sp_off0 ^ (ks * 64u));
                if (sp0) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int cur = mt & 1;
                        mma_dense_m16n8k16(acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], b[cur][0], b[cur][1]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], sW_dn + (ld_w_dn_off0 ^ 64u));
                        mma_dense_m16n8k16(acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], b[cur][0], b[cur][1]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], sW_dn + (ld_w_dn_off0 ^ 64u) + 2048);
                        if (mt == 2) issue_A_half(nxt_step, nxt_stage, ks);
                        if (mt == 5) issue_W_one(nxt_step, nxt_stage, ks);
                        mma_sp_m16n8k32(   acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m_sp0);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], sW_sp + (ld_w_sp_off0 ^ 32u));
                        mma_sp_m16n8k32(   acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m_sp1);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], sW_sp + (ld_w_sp_off0 ^ 32u) + 1024);
                        mma_dense_m16n8k16(acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], b[cur][2], b[cur][3]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], sW_dn + (ld_w_dn_off0 ^ 96u));
                        mma_dense_m16n8k16(acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], b[cur][2], b[cur][3]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], sW_dn + (ld_w_dn_off0 ^ 96u) + 2048);
                        if (mt + 2 < M_TILES)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_base + (mt + 2) * 1024);
                        else if (ks == 0)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_addr + (ld_a_sp_off0 ^ 64u) + (mt - (M_TILES - 2)) * 1024);
                    }
                } else {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int cur = mt & 1;
                        mma_dense_m16n8k16(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], b[cur][0], b[cur][1]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], sW_dn + (ld_w_dn_off0 ^ 64u));
                        mma_dense_m16n8k16(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], b[cur][0], b[cur][1]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], sW_dn + (ld_w_dn_off0 ^ 64u) + 2048);
                        if (mt == 2) issue_A_half(nxt_step, nxt_stage, ks);
                        if (mt == 5) issue_W_one(nxt_step, nxt_stage, ks);
                        mma_sp_m16n8k32(   acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m_sp0);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], sW_sp + (ld_w_sp_off0 ^ 32u));
                        mma_sp_m16n8k32(   acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m_sp1);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], sW_sp + (ld_w_sp_off0 ^ 32u) + 1024);
                        mma_dense_m16n8k16(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], b[cur][2], b[cur][3]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], sW_dn + (ld_w_dn_off0 ^ 96u));
                        mma_dense_m16n8k16(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], b[cur][2], b[cur][3]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], sW_dn + (ld_w_dn_off0 ^ 96u) + 2048);
                        if (mt + 2 < M_TILES)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_base + (mt + 2) * 1024);
                        else if (ks == 0)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_addr + (ld_a_sp_off0 ^ 64u) + (mt - (M_TILES - 2)) * 1024);
                    }
                }
            }
        } else {
            issue_A_half(nxt_step, nxt_stage, 0);
            issue_A_half(nxt_step, nxt_stage, 1);
            issue_W_one(nxt_step, nxt_stage, 0);
            if (sp0) {
                const uint32_t* sMeta0 = reinterpret_cast<const uint32_t*>(smem_raw + cur_stage * STAGE_BYTES + SA_BYTES + 4096);
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t a0[4], a1[4];
                    const uint32_t w_off = ld_w_sp_off0 ^ (ks * 32u);
                    ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_off);
                    ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_off + 1024);
                    const uint32_t m0 = sMeta0[ks * 64 + meta_lane_off0];
                    const uint32_t m1 = sMeta0[ks * 64 + meta_lane_off1];
                    const uint32_t sA_base = sA_addr + (ld_a_sp_off0 ^ (ks * 64u));
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint32_t b[4];
                        ldmatrix_x4(b[0], b[1], b[2], b[3], sA_base + mt * 1024);
                        mma_sp_m16n8k32(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a0[0], a0[1], a0[2], a0[3], b[0], b[1], b[2], b[3], m0);
                        mma_sp_m16n8k32(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a1[0], a1[1], a1[2], a1[3], b[0], b[1], b[2], b[3], m1);
                    }
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t a0[4], a1[4];
                    const uint32_t w_off = ld_w_dn_off0 ^ (ks * 32u);
                    ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_off);
                    ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_off + 2048);
                    const uint32_t sA_base = sA_addr + (ld_a_dn_off0 ^ (ks * 32u));
                    #pragma unroll
                    for (int mp = 0; mp < 4; ++mp) {
                        uint32_t b[4];
                        ldmatrix_x4(b[0], b[1], b[2], b[3], sA_base + mp * 2048);
                        const int mt0 = mp * 2;
                        mma_dense_m16n8k16(acc[0][mt0][0],   acc[0][mt0][1],   acc[0][mt0][2],   acc[0][mt0][3],   a0[0], a0[1], a0[2], a0[3], b[0], b[1]);
                        mma_dense_m16n8k16(acc[1][mt0][0],   acc[1][mt0][1],   acc[1][mt0][2],   acc[1][mt0][3],   a1[0], a1[1], a1[2], a1[3], b[0], b[1]);
                        mma_dense_m16n8k16(acc[0][mt0+1][0], acc[0][mt0+1][1], acc[0][mt0+1][2], acc[0][mt0+1][3], a0[0], a0[1], a0[2], a0[3], b[2], b[3]);
                        mma_dense_m16n8k16(acc[1][mt0+1][0], acc[1][mt0+1][1], acc[1][mt0+1][2], acc[1][mt0+1][3], a1[0], a1[1], a1[2], a1[3], b[2], b[3]);
                    }
                }
            }
        }
        if (nxt_step < total_steps) cp_async_commit();
    };

    int step = step_start;
    for (; step + 4 < total_steps; step += 3) {
        compute_and_prefetch(step,     0, step + 2, 2); cp_async_wait<1>(); __syncthreads();
        compute_and_prefetch(step + 1, 1, step + 3, 0); cp_async_wait<1>(); __syncthreads();
        compute_and_prefetch(step + 2, 2, step + 4, 1); cp_async_wait<1>(); __syncthreads();
    }
    for (; step < total_steps; ++step) {
        const int rel = step - step_start;
        const int cur = rel % 3;
        const int nxt = step + 2;
        compute_and_prefetch(step, cur, nxt, (rel + 2) % 3);
        if (step + 1 < total_steps) {
            if (nxt < total_steps) cp_async_wait<1>(); else cp_async_wait<0>();
            __syncthreads();
        }
    }
    __syncthreads();

    if constexpr (USE_SPLIT_K) {
        float* P_slice = partial_out + static_cast<int64_t>(sk_idx) * total_m * n;
        const int n_start = n_tile * BN;
        if (warp_m_active) {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (n_block_base + ns >= block_rows) continue;
                #pragma unroll
                for (int nsub = 0; nsub < 2; ++nsub) {
                    const int nu = ns * 2 + nsub;
                    const int c0 = n_start + ns * 64 + w_n_base + nsub * 16 + g;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int r0 = m_start + w_m_base + mt * 8 + 2 * t;
                        if (r0 < valid_m) {
                            if (c0 < n)     P_slice[static_cast<int64_t>(r0) * n + c0]     = acc[nu][mt][0];
                            if (c0 + 8 < n) P_slice[static_cast<int64_t>(r0) * n + c0 + 8] = acc[nu][mt][2];
                        }
                        if (r0 + 1 < valid_m) {
                            if (c0 < n)     P_slice[static_cast<int64_t>(r0 + 1) * n + c0]     = acc[nu][mt][1];
                            if (c0 + 8 < n) P_slice[static_cast<int64_t>(r0 + 1) * n + c0 + 8] = acc[nu][mt][3];
                        }
                    }
                }
            }
        }
    } else {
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
}

// Mid-M (M=128..256) SM80 kernel: BM=128, BN=128, BK=64, 2 stages (66 KB SMEM) -> 2 CTAs/SM = 4 warps/SMSP, 0 spills for 1:2!
template <int BLOCK_N, int BLOCK_M, int GROUPED_MODE, bool USE_SPLIT_K = false, int GROUP_M = 8>
__global__ void __launch_bounds__(256, 2)
sm80_hybrid_sparse_bk64_128x128_s2_kernel(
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

    constexpr int BM = 128, BN = 128, BK = 64, BN_PAD = 136;
    constexpr int DENSE_PER_GROUP = BLOCK_M - BLOCK_N;
    constexpr int SA_BYTES = BM * BK * 2;               // 16384 B
    constexpr int SW_BYTES = 64 * BK * 2;               // 8192 B
    constexpr int STAGE_BYTES = SA_BYTES + 2 * SW_BYTES; // 32768 B (x2 = 65536 B -> 2 CTAs/SM!)
    constexpr int WM = 32, M_TILES = 4;

    int n_tile = blockIdx.x;
    int expert = 0;
    int m_block = 0;
    int sk_idx = 0;
    if constexpr (GROUPED_MODE == 1) {
        expert = blockIdx.y / m_blocks;
        m_block = blockIdx.y % m_blocks;
    } else if constexpr (GROUPED_MODE == 2) {
        m_block = blockIdx.y;
        const int row0 = m_block * BM;
        int lo = 0, hi = num_experts - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (masked_m[mid] <= row0) lo = mid + 1;
            else hi = mid;
        }
        expert = lo;
        if (row0 >= masked_m[expert]) return;
    } else if constexpr (USE_SPLIT_K) {
        sk_idx = blockIdx.y / m_blocks;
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

    const int valid_m = (GROUPED_MODE >= 1) ? masked_m[expert] : total_m;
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
    const int full_steps = k / BK;
    int step_start = 0;
    int step_end = full_steps;
    if constexpr (USE_SPLIT_K) {
        const int steps_per_sk = (full_steps + split_k - 1) / split_k;
        step_start = sk_idx * steps_per_sk;
        step_end = (step_start + steps_per_sk < full_steps) ? (step_start + steps_per_sk) : full_steps;
        if (step_start >= step_end) return;
    }
    const int total_steps = step_end;
    const int n_block_base = n_tile * 2;
    const bool valid1 = (n_block_base + 1) < block_rows;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = smem_u32addr(smem_raw);
    uint8_t* sSel0 = smem_raw + 2 * STAGE_BYTES;
    uint8_t* sSel1 = sSel0 + 512;
    uint8_t* sIdx0 = sSel1 + 512;
    uint8_t* sIdx1 = sIdx0 + 512;

    const int64_t exp_blk_base = static_cast<int64_t>(expert) * block_rows + n_block_base;
    const int64_t* sel_ptr0 = block_selector + exp_blk_base * block_groups;
    for (int st = tid; st < full_steps; st += 256) {
        int bg = st / BLOCK_M, lb = st % BLOCK_M;
        uint64_t w0 = static_cast<uint64_t>(sel_ptr0[bg]);
        uint8_t sp0_b = static_cast<uint8_t>((w0 >> lb) & 1ULL);
        sSel0[st] = sp0_b;
        if constexpr (BLOCK_N == 1 && BLOCK_M == 2) {
            sIdx0[st] = 0;
        } else {
            uint64_t mask = (lb == 0) ? 0ULL : ((1ULL << lb) - 1ULL);
            int pop = __popcll(w0 & mask);
            sIdx0[st] = static_cast<uint8_t>(sp0_b ? pop : (lb - pop));
        }
        if (valid1) {
            uint64_t w1 = static_cast<uint64_t>(sel_ptr0[block_groups + bg]);
            uint8_t sp1_b = static_cast<uint8_t>((w1 >> lb) & 1ULL);
            sSel1[st] = sp1_b;
            if constexpr (BLOCK_N == 1 && BLOCK_M == 2) {
                sIdx1[st] = 0;
            } else {
                uint64_t mask = (lb == 0) ? 0ULL : ((1ULL << lb) - 1ULL);
                int pop = __popcll(w1 & mask);
                sIdx1[st] = static_cast<uint8_t>(sp1_b ? pop : (lb - pop));
            }
        } else {
            sSel1[st] = 0;
            sIdx1[st] = 0;
        }
    }
    __syncthreads();

    const int64_t expert_m_stride = static_cast<int64_t>(capacity) * k;
    const __nv_bfloat16* A_expert = A + (GROUPED_MODE == 1 ? expert * expert_m_stride : 0);

    const int a_r0 = tid >> 3, a_c0 = tid & 7;
    const uint32_t sA_ld_off0 = (a_r0 * 64 + swizzle64_chunk(a_r0, a_c0) * 8) * 2;
    const __nv_bfloat16* gA_base0 = A_expert + static_cast<int64_t>(m_start + a_r0) * k + a_c0 * 8;
    uint8_t a_pred_mask = 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (m_start + a_r0 + p * 32 < valid_m) a_pred_mask |= (1u << p);
    }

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

    const int64_t sp_base0 = exp_blk_base * block_groups * BLOCK_N;
    const int64_t dn_base0 = exp_blk_base * block_groups * DENSE_PER_GROUP;

    float acc[4][M_TILES][4];
    #pragma unroll
    for (int nu = 0; nu < 4; ++nu)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            acc[nu][mt][0] = acc[nu][mt][1] = acc[nu][mt][2] = acc[nu][mt][3] = 0.0f;

    auto issue_stage = [&](int step, int stage) {
        if (step >= total_steps) return;
        const uint32_t base = smem_base + stage * STAGE_BYTES;
        const int k_col = step * BK;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            cp_async_cg_16(base + sA_ld_off0 + p * 4096,
                           gA_base0 + static_cast<int64_t>(p * 32) * k + k_col,
                           (a_pred_mask >> p) & 1u);
        }
        const int bg = step / BLOCK_M;
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            if (ns == 1 && !valid1) continue;
            const uint32_t sW = base + SA_BYTES + ns * SW_BYTES;
            const int is_sp = (ns == 0) ? sSel0[step] : sSel1[step];
            const int lidx = (BLOCK_N == 1 && BLOCK_M == 2) ? 0 : ((ns == 0) ? sIdx0[step] : sIdx1[step]);
            if (is_sp) {
                const int64_t sp_id = sp_base0 + (static_cast<int64_t>(ns) * block_groups + bg) * BLOCK_N + lidx;
                cp_async_cg_16(sW + sW_sp_off, sparse_values + sp_id * (64 * 32) + gW_sp_off, true);
                if (tid < 32)
                    cp_async_ca_16(sW + 4096 + tid * 16, hardware_metadata + sp_id * 128 + tid * 4);
            } else {
                const int64_t dn_id = dn_base0 + (static_cast<int64_t>(ns) * block_groups + bg) * DENSE_PER_GROUP + lidx;
                const __nv_bfloat16* gW = dense_values + dn_id * (64 * 64) + gW_dn_off0;
                cp_async_cg_16(sW + sW_dn_off0,        gW,           true);
                cp_async_cg_16(sW + sW_dn_off0 + 4096, gW + 32 * 64, true);
            }
        }
        cp_async_commit();
    };

    issue_stage(step_start, 0);
    cp_async_wait<0>();
    __syncthreads();

    auto compute_step = [&](int cur_step, int cur_stage, int nxt_step, int nxt_stage) {
        issue_stage(nxt_step, nxt_stage);
        const uint32_t sA_addr = smem_base + cur_stage * STAGE_BYTES;
        const uint32_t sW0 = sA_addr + SA_BYTES;
        const uint32_t sW1 = sW0 + SW_BYTES;
        const int sp0 = sSel0[cur_step];
        const int sp1 = sSel1[cur_step];

        if (valid1 && sp0 == sp1) {
            if (sp0) {
                const uint32_t* sMeta0 = reinterpret_cast<const uint32_t*>(smem_raw + cur_stage * STAGE_BYTES + SA_BYTES + 4096);
                const uint32_t* sMeta1 = reinterpret_cast<const uint32_t*>(smem_raw + cur_stage * STAGE_BYTES + SA_BYTES + SW_BYTES + 4096);
                uint32_t a0[4], a1[4], a2[4], a3[4], b[2][4];
                ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], sA_addr + ld_a_sp_off0);
                ldmatrix_x4(b[1][0], b[1][1], b[1][2], b[1][3], sA_addr + ld_a_sp_off0 + 1024);
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + ld_w_sp_off0);
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + ld_w_sp_off0 + 1024);
                ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + ld_w_sp_off0);
                ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + ld_w_sp_off0 + 1024);
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t m0 = sMeta0[ks * 64 + meta_lane_off0];
                    const uint32_t m1 = sMeta0[ks * 64 + meta_lane_off1];
                    const uint32_t m2 = sMeta1[ks * 64 + meta_lane_off0];
                    const uint32_t m3 = sMeta1[ks * 64 + meta_lane_off1];
                    const uint32_t sA_base = sA_addr + (ld_a_sp_off0 ^ (ks * 64u));
                    const uint32_t w_nxt = ld_w_sp_off0 ^ 32u;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int cur = mt & 1;
                        mma_sp_m16n8k32(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a0[0], a0[1], a0[2], a0[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m0);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_nxt);
                        mma_sp_m16n8k32(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a1[0], a1[1], a1[2], a1[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m1);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_nxt + 1024);
                        mma_sp_m16n8k32(acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a2[0], a2[1], a2[2], a2[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m2);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + w_nxt);
                        mma_sp_m16n8k32(acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a3[0], a3[1], a3[2], a3[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m3);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + w_nxt + 1024);
                        if (mt + 2 < M_TILES)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_base + (mt + 2) * 1024);
                        else if (ks == 0)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_addr + (ld_a_sp_off0 ^ 64u) + (mt - (M_TILES - 2)) * 1024);
                    }
                }
            } else {
                uint32_t a0[4], a1[4], a2[4], a3[4], b[2][4];
                ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], sA_addr + ld_a_dn_off0);
                ldmatrix_x4(b[1][0], b[1][1], b[1][2], b[1][3], sA_addr + ld_a_dn_off0 + 2048);
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + ld_w_dn_off0);
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + ld_w_dn_off0 + 2048);
                ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + ld_w_dn_off0);
                ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + ld_w_dn_off0 + 2048);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t w_nxt = ld_w_dn_off0 ^ ((ks + 1) * 32u);
                    #pragma unroll
                    for (int mp = 0; mp < 2; ++mp) {
                        const int mt0 = mp * 2;
                        mma_dense_m16n8k16(acc[0][mt0][0],   acc[0][mt0][1],   acc[0][mt0][2],   acc[0][mt0][3],   a0[0], a0[1], a0[2], a0[3], b[mp][0], b[mp][1]);
                        mma_dense_m16n8k16(acc[1][mt0][0],   acc[1][mt0][1],   acc[1][mt0][2],   acc[1][mt0][3],   a1[0], a1[1], a1[2], a1[3], b[mp][0], b[mp][1]);
                        mma_dense_m16n8k16(acc[2][mt0][0],   acc[2][mt0][1],   acc[2][mt0][2],   acc[2][mt0][3],   a2[0], a2[1], a2[2], a2[3], b[mp][0], b[mp][1]);
                        mma_dense_m16n8k16(acc[3][mt0][0],   acc[3][mt0][1],   acc[3][mt0][2],   acc[3][mt0][3],   a3[0], a3[1], a3[2], a3[3], b[mp][0], b[mp][1]);
                        mma_dense_m16n8k16(acc[0][mt0+1][0], acc[0][mt0+1][1], acc[0][mt0+1][2], acc[0][mt0+1][3], a0[0], a0[1], a0[2], a0[3], b[mp][2], b[mp][3]);
                        if (mp == 1 && ks < 3) ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_nxt);
                        mma_dense_m16n8k16(acc[1][mt0+1][0], acc[1][mt0+1][1], acc[1][mt0+1][2], acc[1][mt0+1][3], a1[0], a1[1], a1[2], a1[3], b[mp][2], b[mp][3]);
                        if (mp == 1 && ks < 3) ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_nxt + 2048);
                        mma_dense_m16n8k16(acc[2][mt0+1][0], acc[2][mt0+1][1], acc[2][mt0+1][2], acc[2][mt0+1][3], a2[0], a2[1], a2[2], a2[3], b[mp][2], b[mp][3]);
                        if (mp == 1 && ks < 3) ldmatrix_x4(a2[0], a2[1], a2[2], a2[3], sW1 + w_nxt);
                        mma_dense_m16n8k16(acc[3][mt0+1][0], acc[3][mt0+1][1], acc[3][mt0+1][2], acc[3][mt0+1][3], a3[0], a3[1], a3[2], a3[3], b[mp][2], b[mp][3]);
                        if (mp == 1 && ks < 3) ldmatrix_x4(a3[0], a3[1], a3[2], a3[3], sW1 + w_nxt + 2048);
                        if (ks < 3)
                            ldmatrix_x4(b[mp][0], b[mp][1], b[mp][2], b[mp][3], sA_addr + (ld_a_dn_off0 ^ ((ks + 1) * 32u)) + mp * 2048);
                    }
                }
            }
        } else if (valid1) {
            const uint32_t sW_sp = sp0 ? sW0 : sW1;
            const uint32_t sW_dn = sp0 ? sW1 : sW0;
            const uint32_t* sMeta_sp = reinterpret_cast<const uint32_t*>(smem_raw + cur_stage * STAGE_BYTES + SA_BYTES + (sp0 ? 0 : SW_BYTES) + 4096);
            uint32_t a_sp0[4], a_sp1[4], a_dn0_0[4], a_dn0_1[4], a_dn1_0[4], a_dn1_1[4], b[2][4];
            ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], sA_addr + ld_a_sp_off0);
            ldmatrix_x4(b[1][0], b[1][1], b[1][2], b[1][3], sA_addr + ld_a_sp_off0 + 1024);
            ldmatrix_x4(a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], sW_dn + ld_w_dn_off0);
            ldmatrix_x4(a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], sW_dn + ld_w_dn_off0 + 2048);
            ldmatrix_x4(a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], sW_sp + ld_w_sp_off0);
            ldmatrix_x4(a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], sW_sp + ld_w_sp_off0 + 1024);
            ldmatrix_x4(a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], sW_dn + (ld_w_dn_off0 ^ 32u));
            ldmatrix_x4(a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], sW_dn + (ld_w_dn_off0 ^ 32u) + 2048);
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t m_sp0 = sMeta_sp[ks * 64 + meta_lane_off0];
                const uint32_t m_sp1 = sMeta_sp[ks * 64 + meta_lane_off1];
                const uint32_t sA_base = sA_addr + (ld_a_sp_off0 ^ (ks * 64u));
                if (sp0) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int cur = mt & 1;
                        mma_dense_m16n8k16(acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], b[cur][0], b[cur][1]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], sW_dn + (ld_w_dn_off0 ^ 64u));
                        mma_dense_m16n8k16(acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], b[cur][0], b[cur][1]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], sW_dn + (ld_w_dn_off0 ^ 64u) + 2048);
                        mma_sp_m16n8k32(   acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m_sp0);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], sW_sp + (ld_w_sp_off0 ^ 32u));
                        mma_sp_m16n8k32(   acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m_sp1);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], sW_sp + (ld_w_sp_off0 ^ 32u) + 1024);
                        mma_dense_m16n8k16(acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], b[cur][2], b[cur][3]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], sW_dn + (ld_w_dn_off0 ^ 96u));
                        mma_dense_m16n8k16(acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], b[cur][2], b[cur][3]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], sW_dn + (ld_w_dn_off0 ^ 96u) + 2048);
                        if (mt + 2 < M_TILES)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_base + (mt + 2) * 1024);
                        else if (ks == 0)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_addr + (ld_a_sp_off0 ^ 64u) + (mt - (M_TILES - 2)) * 1024);
                    }
                } else {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int cur = mt & 1;
                        mma_dense_m16n8k16(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], b[cur][0], b[cur][1]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn0_0[0], a_dn0_0[1], a_dn0_0[2], a_dn0_0[3], sW_dn + (ld_w_dn_off0 ^ 64u));
                        mma_dense_m16n8k16(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], b[cur][0], b[cur][1]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn0_1[0], a_dn0_1[1], a_dn0_1[2], a_dn0_1[3], sW_dn + (ld_w_dn_off0 ^ 64u) + 2048);
                        mma_sp_m16n8k32(   acc[2][mt][0], acc[2][mt][1], acc[2][mt][2], acc[2][mt][3], a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m_sp0);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_sp0[0], a_sp0[1], a_sp0[2], a_sp0[3], sW_sp + (ld_w_sp_off0 ^ 32u));
                        mma_sp_m16n8k32(   acc[3][mt][0], acc[3][mt][1], acc[3][mt][2], acc[3][mt][3], a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], b[cur][0], b[cur][1], b[cur][2], b[cur][3], m_sp1);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_sp1[0], a_sp1[1], a_sp1[2], a_sp1[3], sW_sp + (ld_w_sp_off0 ^ 32u) + 1024);
                        mma_dense_m16n8k16(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], b[cur][2], b[cur][3]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn1_0[0], a_dn1_0[1], a_dn1_0[2], a_dn1_0[3], sW_dn + (ld_w_dn_off0 ^ 96u));
                        mma_dense_m16n8k16(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], b[cur][2], b[cur][3]);
                        if (mt == M_TILES - 1 && ks == 0) ldmatrix_x4(a_dn1_1[0], a_dn1_1[1], a_dn1_1[2], a_dn1_1[3], sW_dn + (ld_w_dn_off0 ^ 96u) + 2048);
                        if (mt + 2 < M_TILES)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_base + (mt + 2) * 1024);
                        else if (ks == 0)
                            ldmatrix_x4(b[cur][0], b[cur][1], b[cur][2], b[cur][3], sA_addr + (ld_a_sp_off0 ^ 64u) + (mt - (M_TILES - 2)) * 1024);
                    }
                }
            }
        } else {
            if (sp0) {
                const uint32_t* sMeta0 = reinterpret_cast<const uint32_t*>(smem_raw + cur_stage * STAGE_BYTES + SA_BYTES + 4096);
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t a0[4], a1[4];
                    const uint32_t w_off = ld_w_sp_off0 ^ (ks * 32u);
                    ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_off);
                    ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_off + 1024);
                    const uint32_t m0 = sMeta0[ks * 64 + meta_lane_off0];
                    const uint32_t m1 = sMeta0[ks * 64 + meta_lane_off1];
                    const uint32_t sA_base = sA_addr + (ld_a_sp_off0 ^ (ks * 64u));
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint32_t b[4];
                        ldmatrix_x4(b[0], b[1], b[2], b[3], sA_base + mt * 1024);
                        mma_sp_m16n8k32(acc[0][mt][0], acc[0][mt][1], acc[0][mt][2], acc[0][mt][3], a0[0], a0[1], a0[2], a0[3], b[0], b[1], b[2], b[3], m0);
                        mma_sp_m16n8k32(acc[1][mt][0], acc[1][mt][1], acc[1][mt][2], acc[1][mt][3], a1[0], a1[1], a1[2], a1[3], b[0], b[1], b[2], b[3], m1);
                    }
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t a0[4], a1[4];
                    const uint32_t w_off = ld_w_dn_off0 ^ (ks * 32u);
                    ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], sW0 + w_off);
                    ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], sW0 + w_off + 2048);
                    const uint32_t sA_base = sA_addr + (ld_a_dn_off0 ^ (ks * 32u));
                    #pragma unroll
                    for (int mp = 0; mp < 2; ++mp) {
                        uint32_t b[4];
                        ldmatrix_x4(b[0], b[1], b[2], b[3], sA_base + mp * 2048);
                        const int mt0 = mp * 2;
                        mma_dense_m16n8k16(acc[0][mt0][0],   acc[0][mt0][1],   acc[0][mt0][2],   acc[0][mt0][3],   a0[0], a0[1], a0[2], a0[3], b[0], b[1]);
                        mma_dense_m16n8k16(acc[1][mt0][0],   acc[1][mt0][1],   acc[1][mt0][2],   acc[1][mt0][3],   a1[0], a1[1], a1[2], a1[3], b[0], b[1]);
                        mma_dense_m16n8k16(acc[0][mt0+1][0], acc[0][mt0+1][1], acc[0][mt0+1][2], acc[0][mt0+1][3], a0[0], a0[1], a0[2], a0[3], b[2], b[3]);
                        mma_dense_m16n8k16(acc[1][mt0+1][0], acc[1][mt0+1][1], acc[1][mt0+1][2], acc[1][mt0+1][3], a1[0], a1[1], a1[2], a1[3], b[2], b[3]);
                    }
                }
            }
        }
    };

    int step = step_start;
    for (; step + 2 < total_steps; step += 2) {
        compute_step(step,     0, step + 1, 1); cp_async_wait<0>(); __syncthreads();
        compute_step(step + 1, 1, step + 2, 0); cp_async_wait<0>(); __syncthreads();
    }
    for (; step < total_steps; ++step) {
        const int rel = step - step_start;
        compute_step(step, rel & 1, step + 1, (rel + 1) & 1);
        if (step + 1 < total_steps) { cp_async_wait<0>(); __syncthreads(); }
    }
    __syncthreads();

    if constexpr (USE_SPLIT_K) {
        float* P_slice = partial_out + static_cast<int64_t>(sk_idx) * total_m * n;
        const int n_start = n_tile * BN;
        if (warp_m_active) {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (n_block_base + ns >= block_rows) continue;
                #pragma unroll
                for (int nsub = 0; nsub < 2; ++nsub) {
                    const int nu = ns * 2 + nsub;
                    const int c0 = n_start + ns * 64 + w_n_base + nsub * 16 + g;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int r0 = m_start + w_m_base + mt * 8 + 2 * t;
                        if (r0 < valid_m) {
                            if (c0 < n)     P_slice[static_cast<int64_t>(r0) * n + c0]     = acc[nu][mt][0];
                            if (c0 + 8 < n) P_slice[static_cast<int64_t>(r0) * n + c0 + 8] = acc[nu][mt][2];
                        }
                        if (r0 + 1 < valid_m) {
                            if (c0 < n)     P_slice[static_cast<int64_t>(r0 + 1) * n + c0]     = acc[nu][mt][1];
                            if (c0 + 8 < n) P_slice[static_cast<int64_t>(r0 + 1) * n + c0 + 8] = acc[nu][mt][3];
                        }
                    }
                }
            }
        }
    } else {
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
}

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


// Unified 3-Stage SM80 BK=64 HiBNM Kernel Family:
//   BM=64  (MIN_BLOCKS=2,  73 KB SMEM -> 2 CTAs/SM, ~124 regs, 0 spills)
//   BM=128 (MIN_BLOCKS=1,  97 KB SMEM -> 1 CTA/SM,  ~180 regs, 0 spills)
//   BM=256 (MIN_BLOCKS=1, 149 KB SMEM -> 1 CTA/SM,  ~247 regs, 0 spills)
// Supports GROUPED_MODE=0 (2D Dense GEMM + Split-K), GROUPED_MODE=1 (MoE Masked), GROUPED_MODE=2 (MoE Contiguous).
template <int BM, int MIN_BLOCKS, int BLOCK_N, int BLOCK_M, int GROUPED_MODE, bool USE_SPLIT_K = false, int GROUP_M = 8>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
sm80_hybrid_sparse_bk64_s3_kernel(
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

    constexpr int BN = 128, BK = 64, BN_PAD = 136, MAX_STEPS = 576;
    constexpr int DENSE_PER_GROUP = BLOCK_M - BLOCK_N;
    constexpr int SA = BM * BK * 2;
    constexpr int SW = 64 * BK * 2;
    constexpr int STG = SA + 2 * SW;
    constexpr int WM = BM / 4;
    constexpr int M_TILES = WM / 8;
    constexpr int M_PAIRS = M_TILES / 2;
    constexpr int B_BUF_MIX = (M_TILES == 8) ? 4 : M_TILES;
    constexpr int A_PASSES = BM / 32;

    int n_tile = blockIdx.x;
    int expert = 0;
    int m_block = 0;

    if constexpr (GROUPED_MODE == 1) {
        expert = blockIdx.y / m_blocks;
        m_block = blockIdx.y % m_blocks;
    } else if constexpr (GROUPED_MODE == 2) {
        m_block = blockIdx.y;
        const int row0 = m_block * BM;
        const int m_align = (capacity > 0 && capacity <= 512) ? capacity : BM;
        int lo = 0, hi = num_experts - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (masked_m[mid] <= row0) lo = mid + 1;
            else hi = mid;
        }
        expert = lo;
        const int prev_end = (expert > 0) ? masked_m[expert - 1] : 0;
        const int aligned_start = ((prev_end + m_align - 1) / m_align) * m_align;
        if (row0 < aligned_start || row0 >= masked_m[expert]) return;
    } else {
        const int n_tiles = gridDim.x;
        const int ry = USE_SPLIT_K ? (blockIdx.y % m_blocks) : blockIdx.y;
        const int lin = ry * n_tiles + blockIdx.x;
        const int gid = lin / (GROUP_M * n_tiles), fm = gid * GROUP_M;
        const int gsm = (m_blocks - fm < GROUP_M) ? (m_blocks - fm) : GROUP_M;
        const int ing = lin % (GROUP_M * n_tiles);
        m_block = fm + (ing % gsm);
        n_tile = ing / gsm;
    }

    const int valid_m = (GROUPED_MODE >= 1) ? masked_m[expert] : total_m;
    if (m_block * BM >= valid_m) return;

    extern __shared__ uint8_t smem[];
    const uint32_t sb = smem_u32addr(smem);
    uint16_t* sSt  = reinterpret_cast<uint16_t*>(smem + 3 * STG);
    uint16_t* sId0 = sSt + 4 * MAX_STEPS;
    uint16_t* sId1 = sId0 + MAX_STEPS;
    int* sCnt      = reinterpret_cast<int*>(sId1 + MAX_STEPS);

    // Phase 0: Warp 0 partitions K-steps into 4 homogeneous lists via __ballot_sync
    {
        const int tid = threadIdx.x, wid = tid >> 5, lid = tid & 31;
        const int block_rows = n >> 6, block_groups = k / (64 * BLOCK_M);
        int step_begin = 0, step_end = k >> 6;
        if constexpr (USE_SPLIT_K) {
            const int sk_idx = blockIdx.y / m_blocks;
            const int gps = (block_groups + split_k - 1) / split_k;
            const int gb = sk_idx * gps, ge = (gb + gps < block_groups) ? (gb + gps) : block_groups;
            step_begin = gb * BLOCK_M;
            step_end = ge * BLOCK_M;
            if (step_begin >= step_end) {
                float* dst = partial_out + static_cast<int64_t>(sk_idx) * total_m * n;
                const int m_start = m_block * BM, n_start = n_tile * BN;
                for (int idx = tid; idx < BM * 32; idx += 256) {
                    const int r = idx >> 5, c4 = (idx & 31) * 4;
                    if (m_start + r < valid_m && n_start + c4 < n)
                        *reinterpret_cast<float4*>(dst + static_cast<int64_t>(m_start + r) * n + n_start + c4) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
                return;
            }
        }
        if (wid == 0) {
            const int nb0 = n_tile * 2;
            const bool valid1 = (nb0 + 1) < block_rows;
            const int64_t expert_sel_off = (GROUPED_MODE >= 1) ? (static_cast<int64_t>(expert) * block_rows * block_groups) : 0;
            const int64_t* sel_ptr0 = block_selector + expert_sel_off + static_cast<int64_t>(nb0) * block_groups;
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            for (int base = step_begin; base < step_end; base += 32) {
                const int st = base + lid;
                int mode = -1;
                if (st < step_end) {
                    const int bg = st / BLOCK_M, lb = st % BLOCK_M;
                    const uint64_t u0 = static_cast<uint64_t>(sel_ptr0[bg]);
                    const int p0 = static_cast<int>((u0 >> lb) & 1ULL);
                    const uint64_t lm = (lb == 0) ? 0ULL : ((1ULL << lb) - 1ULL);
                    const int pop0 = __popcll(u0 & lm);
                    sId0[st] = static_cast<uint16_t>(p0 ? (bg * BLOCK_N + pop0) : (bg * DENSE_PER_GROUP + (lb - pop0)));
                    int p1 = 0;
                    if (valid1) {
                        const uint64_t u1 = static_cast<uint64_t>(sel_ptr0[block_groups + bg]);
                        p1 = static_cast<int>((u1 >> lb) & 1ULL);
                        const int pop1 = __popcll(u1 & lm);
                        sId1[st] = static_cast<uint16_t>(p1 ? (bg * BLOCK_N + pop1) : (bg * DENSE_PER_GROUP + (lb - pop1)));
                    } else {
                        sId1[st] = 0;
                        p1 = p0;
                    }
                    mode = (p1 << 1) | p0;
                }
                const uint32_t m0 = __ballot_sync(0xffffffffu, mode == 0);
                const uint32_t m1 = __ballot_sync(0xffffffffu, mode == 1);
                const uint32_t m2 = __ballot_sync(0xffffffffu, mode == 2);
                const uint32_t m3 = __ballot_sync(0xffffffffu, mode == 3);
                const uint32_t low = (lid == 0) ? 0u : ((1u << lid) - 1u);
                if (mode == 0) sSt[0 * MAX_STEPS + c0 + __popc(m0 & low)] = static_cast<uint16_t>(st);
                if (mode == 1) sSt[1 * MAX_STEPS + c1 + __popc(m1 & low)] = static_cast<uint16_t>(st);
                if (mode == 2) sSt[2 * MAX_STEPS + c2 + __popc(m2 & low)] = static_cast<uint16_t>(st);
                if (mode == 3) sSt[3 * MAX_STEPS + c3 + __popc(m3 & low)] = static_cast<uint16_t>(st);
                c0 += __popc(m0); c1 += __popc(m1); c2 += __popc(m2); c3 += __popc(m3);
            }
            if (lid == 0) { sCnt[0] = c0; sCnt[1] = c1; sCnt[2] = c2; sCnt[3] = c3; }
        }
    }
    __syncthreads();

    float acc[4][M_TILES][4] = {0};

    // ==================== LOOP A: MODE 3 (BOTH_SPARSE — 0 bank conflicts, 0 spills, full b[M_TILES][4]!) ====================
    if (sCnt[3] > 0) {
        const int cnt3 = sCnt[3];
        const int tid = threadIdx.x, wid = tid >> 5, lid = tid & 31, wn = wid & 1, wm = wid >> 1;
        const int m_start = m_block * BM, nb0 = n_tile * 2, block_rows = n >> 6;
        const bool valid1 = (nb0 + 1) < block_rows;
        const int sp_blocks_per_row = (k / (64 * BLOCK_M)) * BLOCK_N;
        const int64_t exp_a_off = (GROUPED_MODE == 1) ? (static_cast<int64_t>(expert) * capacity * k) : 0;
        const int64_t exp_w_row = ((GROUPED_MODE >= 1) ? (static_cast<int64_t>(expert) * block_rows) : 0) + nb0;

        uint8_t apred = 0;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) if (m_start + (tid >> 3) + p * 32 < valid_m) apred |= (1u << p);

        const uint32_t sA_ld0 = sb + ((tid >> 3) * 64 + swizzle64_chunk(tid >> 3, tid & 7) * 8) * 2;
        const __nv_bfloat16* gA0 = A + exp_a_off + static_cast<int64_t>(m_start + (tid >> 3)) * k + (tid & 7) * 8;
        const int64_t stride_A32_bytes = 64LL * k;
        const uint32_t sW_sp0 = ((tid >> 2) * 32 + swizzle32_chunk(tid >> 2, tid & 3) * 8) * 2;
        const __nv_bfloat16* gW_sp_base = sparse_values + exp_w_row * sp_blocks_per_row * 2048 + ((tid >> 2) * 32 + (tid & 3) * 8);
        const uint32_t* gM_base = hardware_metadata + exp_w_row * sp_blocks_per_row * 128 + tid * 4;

        const int wnb = wn * 32, wmb = wm * WM;
        const int wr = wnb + (lid & 15), wc = lid >> 4;
        const uint32_t ldw_sp0 = (wr * 32 + swizzle32_chunk(wr, wc) * 8) * 2;
        const int ml0 = wnb + (lid >> 2) * 2 + (lid & 1);
        const uint32_t lda_sp0 = ((wmb + (lid & 7)) * 64 + swizzle64_chunk(wmb + (lid & 7), lid >> 3) * 8) * 2;
        const uint16_t* lst3 = sSt + 3 * MAX_STEPS;

        auto cp_A_half = [&](int st, int stage, int half) __attribute__((always_inline)) {
            constexpr int HP = A_PASSES / 2;
            const int p0 = half * HP;
            uint32_t sAp = sA_ld0 + stage * STG + p0 * 4096;
            const __nv_bfloat16* gAp = gA0 + static_cast<int64_t>(p0 * 32) * k + st * 64;
            #pragma unroll
            for (int dp = 0; dp < HP; ++dp) {
                cp_async_cg_16(sAp, gAp, (apred >> (p0 + dp)) & 1u);
                sAp += 4096;
                asm volatile("add.s64 %0, %0, %1;\n" : "+l"(gAp) : "l"(stride_A32_bytes));
            }
        };
        auto cp_W_sp = [&](int id, int stage, int ns) __attribute__((always_inline)) {
            const uint32_t sW = sb + stage * STG + SA + ns * SW;
            const int64_t blk_off = static_cast<int64_t>(ns) * sp_blocks_per_row + id;
            cp_async_cg_16(sW + sW_sp0, gW_sp_base + blk_off * 2048, true);
            if (tid < 32) cp_async_ca_16(sW + 4096 + tid * 16, gM_base + blk_off * 128);
        };
        auto ld_full3 = [&](int idx, int stage) __attribute__((always_inline)) {
            if (idx < cnt3) {
                const int st = lst3[idx];
                cp_A_half(st, stage, 0); cp_A_half(st, stage, 1);
                cp_W_sp(sId0[st], stage, 0);
                if (valid1) cp_W_sp(sId1[st], stage, 1);
            }
            cp_async_commit();
        };
        ld_full3(0, 0); ld_full3(1, 1);
        cp_async_wait<1>(); __syncthreads();

        uint32_t a[2][4][4], b[M_TILES][4], mr[2][4];
        #pragma unroll
        for (int q = 0; q < M_TILES; ++q) ldmatrix_x4(b[q][0],b[q][1],b[q][2],b[q][3], sb + lda_sp0 + q * 1024);
        ldmatrix_x4(a[0][0][0],a[0][0][1],a[0][0][2],a[0][0][3], sb + SA + ldw_sp0);
        ldmatrix_x4(a[0][1][0],a[0][1][1],a[0][1][2],a[0][1][3], sb + SA + ldw_sp0 + 1024);
        ldmatrix_x4(a[0][2][0],a[0][2][1],a[0][2][2],a[0][2][3], sb + SA + SW + ldw_sp0);
        ldmatrix_x4(a[0][3][0],a[0][3][1],a[0][3][2],a[0][3][3], sb + SA + SW + ldw_sp0 + 1024);
        ld_shared_u32(mr[0][0], sb + SA + 4096 + ml0*4); ld_shared_u32(mr[0][1], sb + SA + 4096 + (ml0+16)*4);
        ld_shared_u32(mr[0][2], sb + SA + SW + 4096 + ml0*4); ld_shared_u32(mr[0][3], sb + SA + SW + 4096 + (ml0+16)*4);

        auto step3 = [&](int idx, int CUR, int NXT, int LD) __attribute__((always_inline)) {
            const uint32_t sC = sb + CUR * STG, sN = sb + NXT * STG;
            const int lidx = idx + 2;
            const int lst = (lidx < cnt3) ? static_cast<int>(lst3[lidx]) : 0;
            const bool hn = (idx + 1 < cnt3);

            ld_shared_u32(mr[1][0], sC + SA + 4096 + (64 + ml0)*4); ld_shared_u32(mr[1][1], sC + SA + 4096 + (80 + ml0)*4);
            ld_shared_u32(mr[1][2], sC + SA + SW + 4096 + (64 + ml0)*4); ld_shared_u32(mr[1][3], sC + SA + SW + 4096 + (80 + ml0)*4);
            ldmatrix_x4(a[1][0][0],a[1][0][1],a[1][0][2],a[1][0][3], sC + SA + (ldw_sp0 ^ 32u));
            ldmatrix_x4(a[1][1][0],a[1][1][1],a[1][1][2],a[1][1][3], sC + SA + (ldw_sp0 ^ 32u) + 1024);
            ldmatrix_x4(a[1][2][0],a[1][2][1],a[1][2][2],a[1][2][3], sC + SA + SW + (ldw_sp0 ^ 32u));
            ldmatrix_x4(a[1][3][0],a[1][3][1],a[1][3][2],a[1][3][3], sC + SA + SW + (ldw_sp0 ^ 32u) + 1024);

            #pragma unroll
            for (int mp = 0; mp < M_PAIRS; ++mp) {
                const int i0 = mp * 2, i1 = mp * 2 + 1;
                #pragma unroll
                for (int nu = 0; nu < 4; ++nu) {
                    mma_sp_m16n8k32(acc[nu][i0][0],acc[nu][i0][1],acc[nu][i0][2],acc[nu][i0][3], a[0][nu][0],a[0][nu][1],a[0][nu][2],a[0][nu][3], b[i0][0],b[i0][1],b[i0][2],b[i0][3], mr[0][nu]);
                    mma_sp_m16n8k32(acc[nu][i1][0],acc[nu][i1][1],acc[nu][i1][2],acc[nu][i1][3], a[0][nu][0],a[0][nu][1],a[0][nu][2],a[0][nu][3], b[i1][0],b[i1][1],b[i1][2],b[i1][3], mr[0][nu]);
                }
                ldmatrix_x4(b[i0][0],b[i0][1],b[i0][2],b[i0][3], sC + (lda_sp0 ^ 64u) + i0 * 1024);
                ldmatrix_x4(b[i1][0],b[i1][1],b[i1][2],b[i1][3], sC + (lda_sp0 ^ 64u) + i1 * 1024);
                if (mp == 0 && lidx < cnt3) { cp_A_half(lst, LD, 0); if constexpr (M_PAIRS == 1) { cp_A_half(lst, LD, 1); cp_W_sp(sId0[lst], LD, 0); if (valid1) cp_W_sp(sId1[lst], LD, 1); } }
                if constexpr (M_PAIRS >= 2) {
                    if (mp == 1 && lidx < cnt3) { cp_A_half(lst, LD, 1); if constexpr (M_PAIRS == 2) { cp_W_sp(sId0[lst], LD, 0); if (valid1) cp_W_sp(sId1[lst], LD, 1); } }
                }
                if constexpr (M_PAIRS >= 3) {
                    if (mp == 2 && lidx < cnt3) { cp_W_sp(sId0[lst], LD, 0); if constexpr (M_PAIRS == 3) { if (valid1) cp_W_sp(sId1[lst], LD, 1); } }
                }
                if constexpr (M_PAIRS >= 4) {
                    if (mp == 3 && lidx < cnt3 && valid1) cp_W_sp(sId1[lst], LD, 1);
                }
                if (mp == M_PAIRS - 1) cp_async_commit();
            }

            if (hn) {
                cp_async_wait<1>(); __syncthreads();
                ld_shared_u32(mr[0][0], sN + SA + 4096 + ml0*4); ld_shared_u32(mr[0][1], sN + SA + 4096 + (ml0+16)*4);
                ld_shared_u32(mr[0][2], sN + SA + SW + 4096 + ml0*4); ld_shared_u32(mr[0][3], sN + SA + SW + 4096 + (ml0+16)*4);
                ldmatrix_x4(a[0][0][0],a[0][0][1],a[0][0][2],a[0][0][3], sN + SA + ldw_sp0);
                ldmatrix_x4(a[0][1][0],a[0][1][1],a[0][1][2],a[0][1][3], sN + SA + ldw_sp0 + 1024);
                ldmatrix_x4(a[0][2][0],a[0][2][1],a[0][2][2],a[0][2][3], sN + SA + SW + ldw_sp0);
                ldmatrix_x4(a[0][3][0],a[0][3][1],a[0][3][2],a[0][3][3], sN + SA + SW + ldw_sp0 + 1024);
            }

            #pragma unroll
            for (int mp = 0; mp < M_PAIRS; ++mp) {
                const int i0 = mp * 2, i1 = mp * 2 + 1;
                #pragma unroll
                for (int nu = 0; nu < 4; ++nu) {
                    mma_sp_m16n8k32(acc[nu][i0][0],acc[nu][i0][1],acc[nu][i0][2],acc[nu][i0][3], a[1][nu][0],a[1][nu][1],a[1][nu][2],a[1][nu][3], b[i0][0],b[i0][1],b[i0][2],b[i0][3], mr[1][nu]);
                    mma_sp_m16n8k32(acc[nu][i1][0],acc[nu][i1][1],acc[nu][i1][2],acc[nu][i1][3], a[1][nu][0],a[1][nu][1],a[1][nu][2],a[1][nu][3], b[i1][0],b[i1][1],b[i1][2],b[i1][3], mr[1][nu]);
                }
                if (hn) {
                    ldmatrix_x4(b[i0][0],b[i0][1],b[i0][2],b[i0][3], sN + lda_sp0 + i0 * 1024);
                    ldmatrix_x4(b[i1][0],b[i1][1],b[i1][2],b[i1][3], sN + lda_sp0 + i1 * 1024);
                }
            }
        };
        for (int i = 0; i < cnt3; i += 3) {
            step3(i, 0, 1, 2);
            if (i + 1 >= cnt3) break;
            step3(i + 1, 1, 2, 0);
            if (i + 2 >= cnt3) break;
            step3(i + 2, 2, 0, 1);
        }
        cp_async_wait<0>(); __syncthreads();
    }

    // ==================== LOOP B: MODE 0 (BOTH_DENSE — DOUBLE-BUFFERED a[2][4][4] AND b[2][M_PAIRS][4], INTERLEAVED cp.async!) ====================
    if (sCnt[0] > 0) {
        const int cnt0 = sCnt[0];
        const int tid = threadIdx.x, wid = tid >> 5, lid = tid & 31, wn = wid & 1, wm = wid >> 1;
        const int m_start = m_block * BM, nb0 = n_tile * 2, block_rows = n >> 6;
        const bool valid1 = (nb0 + 1) < block_rows;
        const int dn_blocks_per_row = (k / (64 * BLOCK_M)) * DENSE_PER_GROUP;
        const int64_t exp_a_off = (GROUPED_MODE == 1) ? (static_cast<int64_t>(expert) * capacity * k) : 0;
        const int64_t exp_w_row = ((GROUPED_MODE >= 1) ? (static_cast<int64_t>(expert) * block_rows) : 0) + nb0;

        uint8_t apred = 0;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) if (m_start + (tid >> 3) + p * 32 < valid_m) apred |= (1u << p);

        const uint32_t sA_ld0 = sb + ((tid >> 3) * 64 + swizzle64_chunk(tid >> 3, tid & 7) * 8) * 2;
        const __nv_bfloat16* gA0 = A + exp_a_off + static_cast<int64_t>(m_start + (tid >> 3)) * k + (tid & 7) * 8;
        const int64_t stride_A32_bytes = 64LL * k;
        const uint32_t sW_dn0 = ((tid >> 3) * 64 + swizzle64_chunk(tid >> 3, tid & 7) * 8) * 2;
        const __nv_bfloat16* gW_dn_base = dense_values + exp_w_row * dn_blocks_per_row * 4096 + ((tid >> 3) * 64 + (tid & 7) * 8);

        const int wnb = wn * 32, wmb = wm * WM;
        const int wr = wnb + (lid & 15), wc = lid >> 4;
        const uint32_t ldw_dn0 = (wr * 64 + swizzle64_chunk(wr, wc) * 8) * 2;
        const int sub_m = ((lid >> 4) & 1) * 8 + (lid & 7), sub_c = (lid >> 3) & 1;
        const uint32_t lda_dn0 = ((wmb + sub_m) * 64 + swizzle64_chunk(wmb + sub_m, sub_c) * 8) * 2;
        const uint16_t* lst0 = sSt;

        auto cp_A_half = [&](int st, int stage, int half) __attribute__((always_inline)) {
            constexpr int HP = A_PASSES / 2;
            const int p0 = half * HP;
            uint32_t sAp = sA_ld0 + stage * STG + p0 * 4096;
            const __nv_bfloat16* gAp = gA0 + static_cast<int64_t>(p0 * 32) * k + st * 64;
            #pragma unroll
            for (int dp = 0; dp < HP; ++dp) {
                cp_async_cg_16(sAp, gAp, (apred >> (p0 + dp)) & 1u);
                sAp += 4096;
                asm volatile("add.s64 %0, %0, %1;\n" : "+l"(gAp) : "l"(stride_A32_bytes));
            }
        };
        auto cp_W_dn = [&](int id, int stage, int ns) __attribute__((always_inline)) {
            const uint32_t sW = sb + stage * STG + SA + ns * SW;
            const __nv_bfloat16* gW = gW_dn_base + (static_cast<int64_t>(ns) * dn_blocks_per_row + id) * 4096;
            cp_async_cg_16(sW + sW_dn0,        gW,        true);
            cp_async_cg_16(sW + sW_dn0 + 4096, gW + 2048, true);
        };
        auto ld_full0 = [&](int idx, int stage) __attribute__((always_inline)) {
            if (idx < cnt0) {
                const int st = lst0[idx];
                cp_A_half(st, stage, 0); cp_A_half(st, stage, 1);
                cp_W_dn(sId0[st], stage, 0);
                if (valid1) cp_W_dn(sId1[st], stage, 1);
            }
            cp_async_commit();
        };
        ld_full0(0, 0); ld_full0(1, 1);
        cp_async_wait<1>(); __syncthreads();

        uint32_t a[2][4][4], b[2][M_PAIRS][4];
        #pragma unroll
        for (int mp = 0; mp < M_PAIRS; ++mp) ldmatrix_x4(b[0][mp][0],b[0][mp][1],b[0][mp][2],b[0][mp][3], sb + lda_dn0 + mp * 2048);
        ldmatrix_x4(a[0][0][0],a[0][0][1],a[0][0][2],a[0][0][3], sb + SA + ldw_dn0);
        ldmatrix_x4(a[0][1][0],a[0][1][1],a[0][1][2],a[0][1][3], sb + SA + ldw_dn0 + 2048);
        ldmatrix_x4(a[0][2][0],a[0][2][1],a[0][2][2],a[0][2][3], sb + SA + SW + ldw_dn0);
        ldmatrix_x4(a[0][3][0],a[0][3][1],a[0][3][2],a[0][3][3], sb + SA + SW + ldw_dn0 + 2048);

        auto step0 = [&](int idx, int CUR, int NXT, int LD) __attribute__((always_inline)) {
            const uint32_t sC = sb + CUR * STG, sN = sb + NXT * STG;
            const int lidx = idx + 2;
            const int lst = (lidx < cnt0) ? static_cast<int>(lst0[lidx]) : 0;
            const bool hn = (idx + 1 < cnt0);

            #pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const int ca = ks & 1, na = 1 - ca;
                const uint32_t wnxt = ldw_dn0 ^ ((ks + 1) * 32u);
                const uint32_t bnxt = lda_dn0 ^ ((ks + 1) * 32u);

                #pragma unroll
                for (int mp = 0; mp < M_PAIRS; ++mp) {
                    const int i0 = mp * 2, i1 = mp * 2 + 1;
                    #pragma unroll
                    for (int nu = 0; nu < 4; ++nu) {
                        mma_dense_m16n8k16(acc[nu][i0][0],acc[nu][i0][1],acc[nu][i0][2],acc[nu][i0][3], a[ca][nu][0],a[ca][nu][1],a[ca][nu][2],a[ca][nu][3], b[ca][mp][0],b[ca][mp][1]);
                        mma_dense_m16n8k16(acc[nu][i1][0],acc[nu][i1][1],acc[nu][i1][2],acc[nu][i1][3], a[ca][nu][0],a[ca][nu][1],a[ca][nu][2],a[ca][nu][3], b[ca][mp][2],b[ca][mp][3]);
                    }
                    if (mp < 4) {
                        const uint32_t w_addr = sC + SA + (mp >= 2 ? SW : 0) + wnxt + ((mp & 1) ? 2048 : 0);
                        ldmatrix_x4(a[na][mp][0],a[na][mp][1],a[na][mp][2],a[na][mp][3], w_addr);
                    }
                    ldmatrix_x4(b[na][mp][0],b[na][mp][1],b[na][mp][2],b[na][mp][3], sC + bnxt + mp * 2048);

                    if (ks == 0 && mp == 0 && lidx < cnt0) cp_A_half(lst, LD, 0);
                    if (ks == 0 && mp == (M_PAIRS > 1 ? 1 : 0) && lidx < cnt0) cp_A_half(lst, LD, 1);
                    if (ks == 1 && mp == 0 && lidx < cnt0) cp_W_dn(sId0[lst], LD, 0);
                    if (ks == 1 && mp == (M_PAIRS > 1 ? 1 : 0)) {
                        if (lidx < cnt0 && valid1) cp_W_dn(sId1[lst], LD, 1);
                        cp_async_commit();
                    }
                }
                if constexpr (M_PAIRS < 4) {
                    #pragma unroll
                    for (int q = M_PAIRS; q < 4; ++q) {
                        const uint32_t w_addr = sC + SA + (q >= 2 ? SW : 0) + wnxt + ((q & 1) ? 2048 : 0);
                        ldmatrix_x4(a[na][q][0],a[na][q][1],a[na][q][2],a[na][q][3], w_addr);
                    }
                }
            }

            if (hn) { cp_async_wait<1>(); __syncthreads(); }

            #pragma unroll
            for (int mp = 0; mp < M_PAIRS; ++mp) {
                const int i0 = mp * 2, i1 = mp * 2 + 1;
                #pragma unroll
                for (int nu = 0; nu < 4; ++nu) {
                    mma_dense_m16n8k16(acc[nu][i0][0],acc[nu][i0][1],acc[nu][i0][2],acc[nu][i0][3], a[1][nu][0],a[1][nu][1],a[1][nu][2],a[1][nu][3], b[1][mp][0],b[1][mp][1]);
                    mma_dense_m16n8k16(acc[nu][i1][0],acc[nu][i1][1],acc[nu][i1][2],acc[nu][i1][3], a[1][nu][0],a[1][nu][1],a[1][nu][2],a[1][nu][3], b[1][mp][2],b[1][mp][3]);
                }
                if (hn) {
                    if (mp < 4) {
                        const uint32_t w_addr = sN + SA + (mp >= 2 ? SW : 0) + ldw_dn0 + ((mp & 1) ? 2048 : 0);
                        ldmatrix_x4(a[0][mp][0],a[0][mp][1],a[0][mp][2],a[0][mp][3], w_addr);
                    }
                    ldmatrix_x4(b[0][mp][0],b[0][mp][1],b[0][mp][2],b[0][mp][3], sN + lda_dn0 + mp * 2048);
                }
            }
            if constexpr (M_PAIRS < 4) {
                if (hn) {
                    #pragma unroll
                    for (int q = M_PAIRS; q < 4; ++q) {
                        const uint32_t w_addr = sN + SA + (q >= 2 ? SW : 0) + ldw_dn0 + ((q & 1) ? 2048 : 0);
                        ldmatrix_x4(a[0][q][0],a[0][q][1],a[0][q][2],a[0][q][3], w_addr);
                    }
                }
            }
        };
        for (int i = 0; i < cnt0; i += 3) {
            step0(i, 0, 1, 2);
            if (i + 1 >= cnt0) break;
            step0(i + 1, 1, 2, 0);
            if (i + 2 >= cnt0) break;
            step0(i + 2, 2, 0, 1);
        }
        cp_async_wait<0>(); __syncthreads();
    }

    // ==================== LOOPS C & D: MIXED MODES 1 & 2 (FULL DOUBLE-BUFFERED a_sp, a_dn0, a_dn1, b — ZERO SPILLS!) ====================
    #pragma unroll 1
    for (int mode_id = 1; mode_id <= 2; ++mode_id) {
        const int cntm = sCnt[mode_id];
        if (cntm <= 0) continue;
        const bool sp_is_0 = (mode_id == 1);
        const int tid = threadIdx.x, wid = tid >> 5, lid = tid & 31, wn = wid & 1, wm = wid >> 1;
        const int m_start = m_block * BM, nb0 = n_tile * 2, block_rows = n >> 6;
        const int block_groups = k / (64 * BLOCK_M);
        const int sp_ns = sp_is_0 ? 0 : 1, dn_ns = sp_is_0 ? 1 : 0;
        const uint32_t sp_sw_off = SA + sp_ns * SW, dn_sw_off = SA + dn_ns * SW;
        const int64_t exp_a_off = (GROUPED_MODE == 1) ? (static_cast<int64_t>(expert) * capacity * k) : 0;
        const int64_t exp_w_row = ((GROUPED_MODE >= 1) ? (static_cast<int64_t>(expert) * block_rows) : 0) + nb0;

        uint8_t apred = 0;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) if (m_start + (tid >> 3) + p * 32 < valid_m) apred |= (1u << p);

        const uint32_t sA_ld0 = sb + ((tid >> 3) * 64 + swizzle64_chunk(tid >> 3, tid & 7) * 8) * 2;
        const __nv_bfloat16* gA0 = A + exp_a_off + static_cast<int64_t>(m_start + (tid >> 3)) * k + (tid & 7) * 8;
        const int64_t stride_A32_bytes = 64LL * k;
        const uint32_t sW_sp0 = ((tid >> 2) * 32 + swizzle32_chunk(tid >> 2, tid & 3) * 8) * 2;
        const __nv_bfloat16* gW_sp_base = sparse_values + (exp_w_row + sp_ns) * (block_groups * BLOCK_N) * 2048 + ((tid >> 2) * 32 + (tid & 3) * 8);
        const uint32_t* gM_base = hardware_metadata + (exp_w_row + sp_ns) * (block_groups * BLOCK_N) * 128 + tid * 4;
        const uint32_t sW_dn0 = ((tid >> 3) * 64 + swizzle64_chunk(tid >> 3, tid & 7) * 8) * 2;
        const __nv_bfloat16* gW_dn_base = dense_values + (exp_w_row + dn_ns) * (block_groups * DENSE_PER_GROUP) * 4096 + ((tid >> 3) * 64 + (tid & 7) * 8);

        const int wnb = wn * 32, wmb = wm * WM;
        const int wr = wnb + (lid & 15), wc = lid >> 4;
        const uint32_t ldw_sp0 = (wr * 32 + swizzle32_chunk(wr, wc) * 8) * 2;
        const uint32_t ldw_dn0 = (wr * 64 + swizzle64_chunk(wr, wc) * 8) * 2;
        const int ml0 = wnb + (lid >> 2) * 2 + (lid & 1);
        const uint32_t lda_sp0 = ((wmb + (lid & 7)) * 64 + swizzle64_chunk(wmb + (lid & 7), lid >> 3) * 8) * 2;
        const uint16_t* lstm = sSt + mode_id * MAX_STEPS;

        auto cp_A_half = [&](int st, int stage, int half) __attribute__((always_inline)) {
            constexpr int HP = A_PASSES / 2;
            const int p0 = half * HP;
            uint32_t sAp = sA_ld0 + stage * STG + p0 * 4096;
            const __nv_bfloat16* gAp = gA0 + static_cast<int64_t>(p0 * 32) * k + st * 64;
            #pragma unroll
            for (int dp = 0; dp < HP; ++dp) {
                cp_async_cg_16(sAp, gAp, (apred >> (p0 + dp)) & 1u);
                sAp += 4096;
                asm volatile("add.s64 %0, %0, %1;\n" : "+l"(gAp) : "l"(stride_A32_bytes));
            }
        };
        auto cp_W_sp_m = [&](int id, int stage) __attribute__((always_inline)) {
            const uint32_t sW = sb + stage * STG + sp_sw_off;
            cp_async_cg_16(sW + sW_sp0, gW_sp_base + static_cast<int64_t>(id) * 2048, true);
            if (tid < 32) cp_async_ca_16(sW + 4096 + tid * 16, gM_base + static_cast<int64_t>(id) * 128);
        };
        auto cp_W_dn_m = [&](int id, int stage) __attribute__((always_inline)) {
            const uint32_t sW = sb + stage * STG + dn_sw_off;
            const __nv_bfloat16* gW = gW_dn_base + static_cast<int64_t>(id) * 4096;
            cp_async_cg_16(sW + sW_dn0,        gW,        true);
            cp_async_cg_16(sW + sW_dn0 + 4096, gW + 2048, true);
        };
        auto ld_fullm = [&](int idx, int stage) __attribute__((always_inline)) {
            if (idx < cntm) {
                const int st = lstm[idx];
                cp_A_half(st, stage, 0); cp_A_half(st, stage, 1);
                cp_W_sp_m(sp_is_0 ? sId0[st] : sId1[st], stage);
                cp_W_dn_m(sp_is_0 ? sId1[st] : sId0[st], stage);
            }
            cp_async_commit();
        };
        ld_fullm(0, 0); ld_fullm(1, 1);
        cp_async_wait<1>(); __syncthreads();

        uint32_t b[B_BUF_MIX][4], a_sp[2][2][4], a_dn0[2][2][4], a_dn1[2][2][4], mr[2][2];
        #pragma unroll
        for (int q = 0; q < B_BUF_MIX; ++q) ldmatrix_x4(b[q][0],b[q][1],b[q][2],b[q][3], sb + lda_sp0 + q * 1024);
        ld_shared_u32(mr[0][0], sb + sp_sw_off + 4096 + ml0*4); ld_shared_u32(mr[0][1], sb + sp_sw_off + 4096 + (ml0+16)*4);
        ldmatrix_x4(a_sp[0][0][0],a_sp[0][0][1],a_sp[0][0][2],a_sp[0][0][3], sb + sp_sw_off + ldw_sp0);
        ldmatrix_x4(a_sp[0][1][0],a_sp[0][1][1],a_sp[0][1][2],a_sp[0][1][3], sb + sp_sw_off + ldw_sp0 + 1024);
        ldmatrix_x4(a_dn0[0][0][0],a_dn0[0][0][1],a_dn0[0][0][2],a_dn0[0][0][3], sb + dn_sw_off + ldw_dn0);
        ldmatrix_x4(a_dn0[0][1][0],a_dn0[0][1][1],a_dn0[0][1][2],a_dn0[0][1][3], sb + dn_sw_off + ldw_dn0 + 2048);
        ldmatrix_x4(a_dn1[0][0][0],a_dn1[0][0][1],a_dn1[0][0][2],a_dn1[0][0][3], sb + dn_sw_off + (ldw_dn0 ^ 32u));
        ldmatrix_x4(a_dn1[0][1][0],a_dn1[0][1][1],a_dn1[0][1][2],a_dn1[0][1][3], sb + dn_sw_off + (ldw_dn0 ^ 32u) + 2048);

        auto mma_mixed_pair = [&](int buf, int i0, int i1, int b0, int b1) __attribute__((always_inline)) {
            if (sp_is_0) {
                mma_sp_m16n8k32(acc[0][i0][0],acc[0][i0][1],acc[0][i0][2],acc[0][i0][3], a_sp[buf][0][0],a_sp[buf][0][1],a_sp[buf][0][2],a_sp[buf][0][3], b[b0][0],b[b0][1],b[b0][2],b[b0][3], mr[buf][0]);
                mma_sp_m16n8k32(acc[0][i1][0],acc[0][i1][1],acc[0][i1][2],acc[0][i1][3], a_sp[buf][0][0],a_sp[buf][0][1],a_sp[buf][0][2],a_sp[buf][0][3], b[b1][0],b[b1][1],b[b1][2],b[b1][3], mr[buf][0]);
                mma_sp_m16n8k32(acc[1][i0][0],acc[1][i0][1],acc[1][i0][2],acc[1][i0][3], a_sp[buf][1][0],a_sp[buf][1][1],a_sp[buf][1][2],a_sp[buf][1][3], b[b0][0],b[b0][1],b[b0][2],b[b0][3], mr[buf][1]);
                mma_sp_m16n8k32(acc[1][i1][0],acc[1][i1][1],acc[1][i1][2],acc[1][i1][3], a_sp[buf][1][0],a_sp[buf][1][1],a_sp[buf][1][2],a_sp[buf][1][3], b[b1][0],b[b1][1],b[b1][2],b[b1][3], mr[buf][1]);
                mma_dense_m16n8k16(acc[2][i0][0],acc[2][i0][1],acc[2][i0][2],acc[2][i0][3], a_dn0[buf][0][0],a_dn0[buf][0][1],a_dn0[buf][0][2],a_dn0[buf][0][3], b[b0][0],b[b0][1]);
                mma_dense_m16n8k16(acc[2][i1][0],acc[2][i1][1],acc[2][i1][2],acc[2][i1][3], a_dn0[buf][0][0],a_dn0[buf][0][1],a_dn0[buf][0][2],a_dn0[buf][0][3], b[b1][0],b[b1][1]);
                mma_dense_m16n8k16(acc[3][i0][0],acc[3][i0][1],acc[3][i0][2],acc[3][i0][3], a_dn0[buf][1][0],a_dn0[buf][1][1],a_dn0[buf][1][2],a_dn0[buf][1][3], b[b0][0],b[b0][1]);
                mma_dense_m16n8k16(acc[3][i1][0],acc[3][i1][1],acc[3][i1][2],acc[3][i1][3], a_dn0[buf][1][0],a_dn0[buf][1][1],a_dn0[buf][1][2],a_dn0[buf][1][3], b[b1][0],b[b1][1]);
                mma_dense_m16n8k16(acc[2][i0][0],acc[2][i0][1],acc[2][i0][2],acc[2][i0][3], a_dn1[buf][0][0],a_dn1[buf][0][1],a_dn1[buf][0][2],a_dn1[buf][0][3], b[b0][2],b[b0][3]);
                mma_dense_m16n8k16(acc[2][i1][0],acc[2][i1][1],acc[2][i1][2],acc[2][i1][3], a_dn1[buf][0][0],a_dn1[buf][0][1],a_dn1[buf][0][2],a_dn1[buf][0][3], b[b1][2],b[b1][3]);
                mma_dense_m16n8k16(acc[3][i0][0],acc[3][i0][1],acc[3][i0][2],acc[3][i0][3], a_dn1[buf][1][0],a_dn1[buf][1][1],a_dn1[buf][1][2],a_dn1[buf][1][3], b[b0][2],b[b0][3]);
                mma_dense_m16n8k16(acc[3][i1][0],acc[3][i1][1],acc[3][i1][2],acc[3][i1][3], a_dn1[buf][1][0],a_dn1[buf][1][1],a_dn1[buf][1][2],a_dn1[buf][1][3], b[b1][2],b[b1][3]);
            } else {
                mma_dense_m16n8k16(acc[0][i0][0],acc[0][i0][1],acc[0][i0][2],acc[0][i0][3], a_dn0[buf][0][0],a_dn0[buf][0][1],a_dn0[buf][0][2],a_dn0[buf][0][3], b[b0][0],b[b0][1]);
                mma_dense_m16n8k16(acc[0][i1][0],acc[0][i1][1],acc[0][i1][2],acc[0][i1][3], a_dn0[buf][0][0],a_dn0[buf][0][1],a_dn0[buf][0][2],a_dn0[buf][0][3], b[b1][0],b[b1][1]);
                mma_dense_m16n8k16(acc[1][i0][0],acc[1][i0][1],acc[1][i0][2],acc[1][i0][3], a_dn0[buf][1][0],a_dn0[buf][1][1],a_dn0[buf][1][2],a_dn0[buf][1][3], b[b0][0],b[b0][1]);
                mma_dense_m16n8k16(acc[1][i1][0],acc[1][i1][1],acc[1][i1][2],acc[1][i1][3], a_dn0[buf][1][0],a_dn0[buf][1][1],a_dn0[buf][1][2],a_dn0[buf][1][3], b[b1][0],b[b1][1]);
                mma_sp_m16n8k32(acc[2][i0][0],acc[2][i0][1],acc[2][i0][2],acc[2][i0][3], a_sp[buf][0][0],a_sp[buf][0][1],a_sp[buf][0][2],a_sp[buf][0][3], b[b0][0],b[b0][1],b[b0][2],b[b0][3], mr[buf][0]);
                mma_sp_m16n8k32(acc[2][i1][0],acc[2][i1][1],acc[2][i1][2],acc[2][i1][3], a_sp[buf][0][0],a_sp[buf][0][1],a_sp[buf][0][2],a_sp[buf][0][3], b[b1][0],b[b1][1],b[b1][2],b[b1][3], mr[buf][0]);
                mma_sp_m16n8k32(acc[3][i0][0],acc[3][i0][1],acc[3][i0][2],acc[3][i0][3], a_sp[buf][1][0],a_sp[buf][1][1],a_sp[buf][1][2],a_sp[buf][1][3], b[b0][0],b[b0][1],b[b0][2],b[b0][3], mr[buf][1]);
                mma_sp_m16n8k32(acc[3][i1][0],acc[3][i1][1],acc[3][i1][2],acc[3][i1][3], a_sp[buf][1][0],a_sp[buf][1][1],a_sp[buf][1][2],a_sp[buf][1][3], b[b1][0],b[b1][1],b[b1][2],b[b1][3], mr[buf][1]);
                mma_dense_m16n8k16(acc[0][i0][0],acc[0][i0][1],acc[0][i0][2],acc[0][i0][3], a_dn1[buf][0][0],a_dn1[buf][0][1],a_dn1[buf][0][2],a_dn1[buf][0][3], b[b0][2],b[b0][3]);
                mma_dense_m16n8k16(acc[0][i1][0],acc[0][i1][1],acc[0][i1][2],acc[0][i1][3], a_dn1[buf][0][0],a_dn1[buf][0][1],a_dn1[buf][0][2],a_dn1[buf][0][3], b[b1][2],b[b1][3]);
                mma_dense_m16n8k16(acc[1][i0][0],acc[1][i0][1],acc[1][i0][2],acc[1][i0][3], a_dn1[buf][1][0],a_dn1[buf][1][1],a_dn1[buf][1][2],a_dn1[buf][1][3], b[b0][2],b[b0][3]);
                mma_dense_m16n8k16(acc[1][i1][0],acc[1][i1][1],acc[1][i1][2],acc[1][i1][3], a_dn1[buf][1][0],a_dn1[buf][1][1],a_dn1[buf][1][2],a_dn1[buf][1][3], b[b1][2],b[b1][3]);
            }
        };

        auto stepm = [&](int idx, int CUR, int NXT, int LD) __attribute__((always_inline)) {
            const uint32_t sC = sb + CUR * STG, sN = sb + NXT * STG;
            const int lidx = idx + 2;
            const int lst = (lidx < cntm) ? static_cast<int>(lstm[lidx]) : 0;
            const bool hn = (idx + 1 < cntm);

            ld_shared_u32(mr[1][0], sC + sp_sw_off + 4096 + (64 + ml0)*4); ld_shared_u32(mr[1][1], sC + sp_sw_off + 4096 + (80 + ml0)*4);
            ldmatrix_x4(a_sp[1][0][0],a_sp[1][0][1],a_sp[1][0][2],a_sp[1][0][3], sC + sp_sw_off + (ldw_sp0 ^ 32u));
            ldmatrix_x4(a_sp[1][1][0],a_sp[1][1][1],a_sp[1][1][2],a_sp[1][1][3], sC + sp_sw_off + (ldw_sp0 ^ 32u) + 1024);
            ldmatrix_x4(a_dn0[1][0][0],a_dn0[1][0][1],a_dn0[1][0][2],a_dn0[1][0][3], sC + dn_sw_off + (ldw_dn0 ^ 64u));
            ldmatrix_x4(a_dn0[1][1][0],a_dn0[1][1][1],a_dn0[1][1][2],a_dn0[1][1][3], sC + dn_sw_off + (ldw_dn0 ^ 64u) + 2048);
            ldmatrix_x4(a_dn1[1][0][0],a_dn1[1][0][1],a_dn1[1][0][2],a_dn1[1][0][3], sC + dn_sw_off + (ldw_dn0 ^ 96u));
            ldmatrix_x4(a_dn1[1][1][0],a_dn1[1][1][1],a_dn1[1][1][2],a_dn1[1][1][3], sC + dn_sw_off + (ldw_dn0 ^ 96u) + 2048);

            #pragma unroll
            for (int mp = 0; mp < M_PAIRS; ++mp) {
                const int i0 = mp * 2, i1 = mp * 2 + 1;
                const int b0 = i0 % B_BUF_MIX, b1 = i1 % B_BUF_MIX;
                mma_mixed_pair(0, i0, i1, b0, b1);
                if (i0 + B_BUF_MIX < M_TILES) {
                    ldmatrix_x4(b[b0][0],b[b0][1],b[b0][2],b[b0][3], sC + lda_sp0 + (i0 + B_BUF_MIX) * 1024);
                    ldmatrix_x4(b[b1][0],b[b1][1],b[b1][2],b[b1][3], sC + lda_sp0 + (i1 + B_BUF_MIX) * 1024);
                } else {
                    ldmatrix_x4(b[b0][0],b[b0][1],b[b0][2],b[b0][3], sC + (lda_sp0 ^ 64u) + (i0 + B_BUF_MIX - M_TILES) * 1024);
                    ldmatrix_x4(b[b1][0],b[b1][1],b[b1][2],b[b1][3], sC + (lda_sp0 ^ 64u) + (i1 + B_BUF_MIX - M_TILES) * 1024);
                }
                if (mp == 0 && lidx < cntm) { cp_A_half(lst, LD, 0); if constexpr (M_PAIRS == 1) { cp_A_half(lst, LD, 1); cp_W_sp_m(sp_is_0 ? sId0[lst] : sId1[lst], LD); cp_W_dn_m(sp_is_0 ? sId1[lst] : sId0[lst], LD); } }
                if constexpr (M_PAIRS >= 2) {
                    if (mp == 1 && lidx < cntm) { cp_A_half(lst, LD, 1); if constexpr (M_PAIRS == 2) { cp_W_sp_m(sp_is_0 ? sId0[lst] : sId1[lst], LD); cp_W_dn_m(sp_is_0 ? sId1[lst] : sId0[lst], LD); } }
                }
                if constexpr (M_PAIRS >= 3) {
                    if (mp == 2 && lidx < cntm) { cp_W_sp_m(sp_is_0 ? sId0[lst] : sId1[lst], LD); if constexpr (M_PAIRS == 3) cp_W_dn_m(sp_is_0 ? sId1[lst] : sId0[lst], LD); }
                }
                if constexpr (M_PAIRS >= 4) {
                    if (mp == 3 && lidx < cntm) cp_W_dn_m(sp_is_0 ? sId1[lst] : sId0[lst], LD);
                }
                if (mp == M_PAIRS - 1) cp_async_commit();
            }

            if (hn) {
                cp_async_wait<1>(); __syncthreads();
                ld_shared_u32(mr[0][0], sN + sp_sw_off + 4096 + ml0*4); ld_shared_u32(mr[0][1], sN + sp_sw_off + 4096 + (ml0+16)*4);
                ldmatrix_x4(a_sp[0][0][0],a_sp[0][0][1],a_sp[0][0][2],a_sp[0][0][3], sN + sp_sw_off + ldw_sp0);
                ldmatrix_x4(a_sp[0][1][0],a_sp[0][1][1],a_sp[0][1][2],a_sp[0][1][3], sN + sp_sw_off + ldw_sp0 + 1024);
                ldmatrix_x4(a_dn0[0][0][0],a_dn0[0][0][1],a_dn0[0][0][2],a_dn0[0][0][3], sN + dn_sw_off + ldw_dn0);
                ldmatrix_x4(a_dn0[0][1][0],a_dn0[0][1][1],a_dn0[0][1][2],a_dn0[0][1][3], sN + dn_sw_off + ldw_dn0 + 2048);
                ldmatrix_x4(a_dn1[0][0][0],a_dn1[0][0][1],a_dn1[0][0][2],a_dn1[0][0][3], sN + dn_sw_off + (ldw_dn0 ^ 32u));
                ldmatrix_x4(a_dn1[0][1][0],a_dn1[0][1][1],a_dn1[0][1][2],a_dn1[0][1][3], sN + dn_sw_off + (ldw_dn0 ^ 32u) + 2048);
            }

            #pragma unroll
            for (int mp = 0; mp < M_PAIRS; ++mp) {
                const int i0 = mp * 2, i1 = mp * 2 + 1;
                const int b0 = i0 % B_BUF_MIX, b1 = i1 % B_BUF_MIX;
                mma_mixed_pair(1, i0, i1, b0, b1);
                if (i0 + B_BUF_MIX < M_TILES) {
                    ldmatrix_x4(b[b0][0],b[b0][1],b[b0][2],b[b0][3], sC + (lda_sp0 ^ 64u) + (i0 + B_BUF_MIX) * 1024);
                    ldmatrix_x4(b[b1][0],b[b1][1],b[b1][2],b[b1][3], sC + (lda_sp0 ^ 64u) + (i1 + B_BUF_MIX) * 1024);
                } else if (hn) {
                    ldmatrix_x4(b[b0][0],b[b0][1],b[b0][2],b[b0][3], sN + lda_sp0 + (i0 + B_BUF_MIX - M_TILES) * 1024);
                    ldmatrix_x4(b[b1][0],b[b1][1],b[b1][2],b[b1][3], sN + lda_sp0 + (i1 + B_BUF_MIX - M_TILES) * 1024);
                }
            }
        };
        for (int i = 0; i < cntm; i += 3) {
            stepm(i, 0, 1, 2);
            if (i + 1 >= cntm) break;
            stepm(i + 1, 1, 2, 0);
            if (i + 2 >= cntm) break;
            stepm(i + 2, 2, 0, 1);
        }
        cp_async_wait<0>(); __syncthreads();
    }

    // Epilogue: recompute thread indices fresh so 0 regs stay alive across mainloops!
    {
        const int tid = threadIdx.x, wid = tid >> 5, lid = tid & 31;
        const int wnb = (wid & 1) * 32, wmb = (wid >> 1) * WM, g = lid >> 2, t = lid & 3;
        const int m_start = m_block * BM, n_start = n_tile * BN, nb0 = n_tile * 2, block_rows = n >> 6;
        if constexpr (USE_SPLIT_K) {
            float* sOutF = reinterpret_cast<float*>(smem);
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (nb0 + ns >= block_rows) continue;
                #pragma unroll
                for (int nsub = 0; nsub < 2; ++nsub) {
                    const int nu = ns * 2 + nsub, c0 = ns * 64 + wnb + nsub * 16 + g;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int r0 = wmb + mt * 8 + 2 * t;
                        sOutF[r0 * BN_PAD + c0]       = acc[nu][mt][0];
                        sOutF[(r0 + 1) * BN_PAD + c0] = acc[nu][mt][1];
                        sOutF[r0 * BN_PAD + c0 + 8]   = acc[nu][mt][2];
                        sOutF[(r0+1)*BN_PAD + c0 + 8] = acc[nu][mt][3];
                    }
                }
            }
            __syncthreads();
            const int sk_idx = blockIdx.y / m_blocks;
            float* dst = partial_out + static_cast<int64_t>(sk_idx) * total_m * n;
            #pragma unroll 4
            for (int idx = tid; idx < BM * 32; idx += 256) {
                const int r = idx >> 5, c4 = (idx & 31) * 4;
                if (m_start + r < valid_m && n_start + c4 < n)
                    *reinterpret_cast<float4*>(dst + static_cast<int64_t>(m_start + r) * n + n_start + c4) = *reinterpret_cast<const float4*>(sOutF + r * BN_PAD + c4);
            }
        } else {
            __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(smem);
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                if (nb0 + ns >= block_rows) continue;
                #pragma unroll
                for (int nsub = 0; nsub < 2; ++nsub) {
                    const int nu = ns * 2 + nsub, c0 = ns * 64 + wnb + nsub * 16 + g;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int r0 = wmb + mt * 8 + 2 * t;
                        sOut[r0 * BN_PAD + c0]       = __float2bfloat16_rn(acc[nu][mt][0]);
                        sOut[(r0 + 1) * BN_PAD + c0] = __float2bfloat16_rn(acc[nu][mt][1]);
                        sOut[r0 * BN_PAD + c0 + 8]   = __float2bfloat16_rn(acc[nu][mt][2]);
                        sOut[(r0+1)*BN_PAD + c0 + 8] = __float2bfloat16_rn(acc[nu][mt][3]);
                    }
                }
            }
            __syncthreads();
            const int64_t exp_out_off = (GROUPED_MODE == 1) ? (static_cast<int64_t>(expert) * capacity * n) : 0;
            __nv_bfloat16* D_out = D + exp_out_off;
            #pragma unroll 4
            for (int idx = tid; idx < BM * 16; idx += 256) {
                const int r = idx >> 4, c8 = (idx & 15) * 8;
                if (m_start + r < valid_m && n_start + c8 < n)
                    *reinterpret_cast<uint4*>(D_out + static_cast<int64_t>(m_start + r) * n + n_start + c8) = *reinterpret_cast<const uint4*>(sOut + r * BN_PAD + c8);
            }
        }
    }
}


namespace sm80_v6 {

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16_fast(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16_pred(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    uint32_t sz = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(sz));
}

__device__ __forceinline__ void cp_async_ca_4_fast(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_8_fast(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_16_fast(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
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
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void ld_shared_u32(uint32_t& r, uint32_t smem_addr) {
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(r) : "r"(smem_addr));
}

__device__ __forceinline__ uint16_t ld_shared_u16_val(uint32_t smem_addr) {
    uint32_t r;
    asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(r) : "r"(smem_addr));
    return static_cast<uint16_t>(r);
}

__device__ __forceinline__ void mma_dense_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(meta));
}

__device__ __forceinline__ int swizzle64_chunk(int row, int chunk) {
    return chunk ^ (row & 7);
}

__device__ __forceinline__ int swizzle32_chunk(int row, int chunk) {
    return chunk ^ (((row >> 1) & 1) << 1) ^ ((row >> 2) & 1);
}

__device__ __forceinline__ void swizzle_tile_idx(
    int lin, int m_blocks, int n_tiles, int group_m, int& m_block, int& n_tile) {
    const int num_pid_in_group = group_m * n_tiles;
    const int gid = lin / num_pid_in_group;
    const int fm = gid * group_m;
    const int gsm = (m_blocks - fm < group_m) ? (m_blocks - fm) : group_m;
    const int ing = lin % num_pid_in_group;
    m_block = fm + (ing % gsm);
    n_tile  = ing / gsm;
}

struct TrueTag  { static constexpr bool value = true; };
struct FalseTag { static constexpr bool value = false; };

// SCHED_MODE:
//   0 = Pure Data-Parallel (single tile per CTA, 0 atomics, no outer loop!)
//   1 = Uniform L2 Split-K (single K-slice of single tile per CTA, no outer loop, self-resetting L2 epilogue!)
//   2 = PPoPP'23 Hybrid Stream-K (dp_tiles full DP waves + sk_ctas Stream-K tail waves using pure uint32_t div -> 0 stack frame!)
template <int BM, int BN, int NUM_STAGES, int MIN_BLOCKS, int SCHED_MODE, bool FULL_TILE>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
sm80_dense2d_v6_kernel(
    const __nv_bfloat16* __restrict__ A,
    const int64_t* __restrict__ block_selector,
    const __nv_bfloat16* __restrict__ dense_values,
    const __nv_bfloat16* __restrict__ sparse_values,
    const uint32_t* __restrict__ hardware_metadata,
    __nv_bfloat16* __restrict__ D,
    float* __restrict__ partial_out,
    int32_t* __restrict__ tile_arrive,
    int32_t* __restrict__ tile_ready,
    int total_m,
    int n,
    int k,
    int m_blocks,
    int n_tiles,
    int dp_tiles,
    int sk_param,   // split_k (for SCHED_MODE==1) or sk_ctas (for SCHED_MODE==2)
    int max_peers,
    int group_m) {

    constexpr int N_SUBS = BN / 64;                  // 1 (BN=64), 2 (BN=128), or 4 (BN=256)
    constexpr int WARPS_N = (BN == 256) ? 4 : ((BN == 128) ? 2 : 1);
    constexpr int WARPS_M = 8 / WARPS_N;
    constexpr int SUBS_PER_NS = 4 / N_SUBS;          // 4 (BN=64), 2 (BN=128), or 1 (BN=256)
    constexpr int WM = BM / WARPS_M;                 // 16, 32, 48, 64
    constexpr int M_TILES = WM / 8;                  // 2, 4, 6, 8
    constexpr int M_PAIRS = M_TILES / 2;             // 1, 2, 3, 4
    constexpr int A_PASSES = BM / 32;                // 2, 4, 6, 8
    constexpr int SA = BM * 64 * 2;
    constexpr int SW = 8192;
    constexpr int STG = SA + N_SUBS * SW;
    constexpr int BN_PAD = BN + 8;
    constexpr int MAX_STEPS = 512;
    constexpr uint8_t ALL_SP_MASK = (1u << N_SUBS) - 1u;

    extern __shared__ uint8_t smem[];
    uint16_t* sSt   = reinterpret_cast<uint16_t*>(smem + NUM_STAGES * STG);
    uint8_t*  sMask = reinterpret_cast<uint8_t*>(sSt + 3 * MAX_STEPS);
    int32_t*  sCtrl = reinterpret_cast<int32_t*>(sMask + MAX_STEPS);

    if (threadIdx.x == 0) {
        const uint32_t bg_u = static_cast<uint32_t>(k >> 7);
        if constexpr (SCHED_MODE == 0) {
            int mb, nt;
            const int lin = blockIdx.y * n_tiles + blockIdx.x;
            swizzle_tile_idx(lin, m_blocks, n_tiles, group_m, mb, nt);
            sCtrl[4]  = mb;
            sCtrl[5]  = nt;
            sCtrl[6]  = 0;
            sCtrl[10] = static_cast<int>(bg_u * 2u);
        } else if constexpr (SCHED_MODE == 1) {
            const int sk_idx = blockIdx.y / m_blocks;
            const int mb     = blockIdx.y % m_blocks;
            const int nt     = blockIdx.x;
            const int split_k = sk_param;
            const int gps = (static_cast<int>(bg_u) + split_k - 1) / split_k;
            const int gb  = sk_idx * gps;
            const int ge  = (gb + gps < static_cast<int>(bg_u)) ? (gb + gps) : static_cast<int>(bg_u);
            sCtrl[4]  = mb;
            sCtrl[5]  = nt;
            sCtrl[6]  = gb * 2;
            sCtrl[7]  = mb * n_tiles + nt;
            sCtrl[8]  = split_k;
            sCtrl[10] = ge * 2;
        } else {
            const int cta = blockIdx.x;
            if (cta < dp_tiles) {
                int mb, nt;
                swizzle_tile_idx(cta, m_blocks, n_tiles, group_m, mb, nt);
                sCtrl[4]  = mb;
                sCtrl[5]  = nt;
                sCtrl[6]  = 0;
                sCtrl[7]  = 0;
                sCtrl[8]  = 1;
                sCtrl[9]  = 0;
                sCtrl[10] = static_cast<int>(bg_u * 2u);
            } else {
                // Pure 32-bit unsigned division (max product <= 6.7e8 << 4.29e9 -> 0 __div64 stack frame!)
                const uint32_t sk_id = static_cast<uint32_t>(cta - dp_tiles);
                const uint32_t sk_ctas_u = static_cast<uint32_t>(sk_param);
                const uint32_t sk_tiles_u = static_cast<uint32_t>(m_blocks * n_tiles - dp_tiles);
                const uint32_t total_iters = sk_tiles_u * bg_u;
                const uint32_t it_b = (total_iters * sk_id) / sk_ctas_u;
                const uint32_t it_e = (total_iters * (sk_id + 1u)) / sk_ctas_u;
                if (it_b >= it_e) {
                    sCtrl[4] = m_blocks;
                    sCtrl[9] = 0;
                } else {
                    const uint32_t loc_t = it_b / bg_u;
                    const uint32_t gb = it_b - loc_t * bg_u;
                    const uint32_t g0 = loc_t * bg_u;
                    const uint32_t g1 = g0 + bg_u;
                    const uint32_t ge = (it_e < g1) ? (it_e - g0) : bg_u;
                    const uint32_t c_first = ((g0 + 1u) * sk_ctas_u + total_iters - 1u) / total_iters - 1u;
                    const uint32_t c_last  = (g1 * sk_ctas_u - 1u) / total_iters;
                    int mb, nt;
                    swizzle_tile_idx(dp_tiles + static_cast<int>(loc_t), m_blocks, n_tiles, group_m, mb, nt);
                    const uint32_t nxt_it = g0 + ge;
                    sCtrl[4]  = mb;
                    sCtrl[5]  = nt;
                    sCtrl[6]  = static_cast<int>(gb * 2u);
                    sCtrl[7]  = static_cast<int>(loc_t);
                    sCtrl[8]  = static_cast<int>(c_last - c_first + 1u);
                    sCtrl[9]  = (nxt_it < it_e) ? 1 : 0;
                    sCtrl[10] = static_cast<int>(ge * 2u);
                    sCtrl[11] = static_cast<int>(nxt_it);
                    sCtrl[12] = static_cast<int>(it_e);
                }
            }
        }
    }
    __syncthreads();

    #pragma unroll 1
    do {
        if (sCtrl[4] * BM >= total_m) return;

        // ==================== PHASE 0: ALL-256-THREAD PARALLEL PRELOAD + 3-WARP COMPACTION ====================
        {
            const int tid = threadIdx.x, wid = tid >> 5, lid = tid & 31;
            const int block_rows = n >> 6, block_groups = k >> 7;
            const int step_begin = sCtrl[6];
            const int step_end   = sCtrl[10];
            const int num_steps  = step_end - step_begin;
            const int nb0        = sCtrl[5] * N_SUBS;

            for (int s = tid; s < num_steps; s += 256) {
                const int st = step_begin + s;
                const int bg = st >> 1, lb = st & 1;
                uint8_t mb = 0;
                #pragma unroll
                for (int ns = 0; ns < N_SUBS; ++ns) {
                    int sp = 0;
                    if (FULL_TILE || (nb0 + ns < block_rows)) {
                        const uint64_t sel = static_cast<uint64_t>(
                            block_selector[static_cast<int64_t>(nb0 + ns) * block_groups + bg]);
                        sp = static_cast<int>((sel >> lb) & 1ULL);
                    } else {
                        sp = mb & 1;
                    }
                    mb |= static_cast<uint8_t>(sp << ns);
                }
                sMask[s] = mb;
            }
            __syncthreads();

            if (wid < 3) {
                int cnt = 0;
                const uint32_t low = (lid == 0) ? 0u : ((1u << lid) - 1u);
                for (int base = 0; base < num_steps; base += 32) {
                    const int s = base + lid;
                    bool match = false;
                    if (s < num_steps) {
                        const uint8_t mb = sMask[s];
                        if (wid == 0)      match = (mb == ALL_SP_MASK);
                        else if (wid == 1) match = (mb == 0u);
                        else               match = (mb != 0u && mb != ALL_SP_MASK);
                    }
                    const uint32_t ballot = __ballot_sync(0xffffffffu, match);
                    if (match) {
                        sSt[wid * MAX_STEPS + cnt + __popc(ballot & low)] = static_cast<uint16_t>(step_begin + s);
                    }
                    cnt += __popc(ballot);
                }
                if (lid == 0) sCtrl[wid] = cnt;
            }
        }
        __syncthreads();

        float acc[4][M_TILES][4];
        #pragma unroll
        for (int nu = 0; nu < 4; ++nu)
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
                acc[nu][mt][0] = acc[nu][mt][1] = acc[nu][mt][2] = acc[nu][mt][3] = 0.0f;

        // ==================== LOOP A: ALL_SPARSE (pure 8-HMMA.SP .reuse inner loop + symmetric metadata + fast add.s64!) ====================
        if (sCtrl[0] > 0) {
            const int cnt = sCtrl[0];
            const int tid = threadIdx.x, wid = tid >> 5, lid = tid & 31;
            const int wn = wid & (WARPS_N - 1), wm = wid / WARPS_N;
            const int m_start = sCtrl[4] * BM, nb0 = sCtrl[5] * N_SUBS;
            const int block_rows = n >> 6, block_groups = k >> 7;
            const uint32_t sb = smem_u32addr(smem);
            const uint32_t sSt_addr = sb + NUM_STAGES * STG;

            uint8_t apred = 0;
            if constexpr (!FULL_TILE) {
                #pragma unroll
                for (int p = 0; p < A_PASSES; ++p)
                    if (m_start + (tid >> 3) + p * 32 < total_m) apred |= static_cast<uint8_t>(1u << p);
            }

            const uint32_t sA_ld0 = sb + ((tid >> 3) * 64 + swizzle64_chunk(tid >> 3, tid & 7) * 8) * 2;
            const __nv_bfloat16* gA0 = A + static_cast<int64_t>(m_start + (tid >> 3)) * k + (tid & 7) * 8;
            const int64_t stride_A32_bytes = 64LL * k;
            const uint32_t sW_sp0 = ((tid >> 2) * 32 + swizzle32_chunk(tid >> 2, tid & 3) * 8) * 2;
            const __nv_bfloat16* gW_sp_base = sparse_values + static_cast<int64_t>(nb0) * block_groups * 2048 + ((tid >> 2) * 32 + (tid & 3) * 8);

            // All-256-thread symmetric metadata (BN=64: tid<128 loads 4B; BN=128: 4B/thread; BN=256: 8B/thread)
            constexpr int M_SHIFT = (N_SUBS == 4) ? 6 : 7;
            constexpr int M_ELEMS = (N_SUBS == 4) ? 2 : 1;
            const int ns_m = (N_SUBS == 1) ? 0 : (tid >> M_SHIFT);
            const int m_u32 = (tid & ((1 << M_SHIFT) - 1)) * M_ELEMS;
            const uint32_t sM_sym0 = SA + ns_m * SW + 4096 + m_u32 * 4;
            const uint32_t* gM_sym_base = hardware_metadata + static_cast<int64_t>(nb0 + ns_m) * block_groups * 128 + m_u32;

            const int wnb = wn * (64 / WARPS_N), wmb = wm * WM;
            const int wr = wnb + (lid & 15), wc = lid >> 4;
            const uint32_t ldw_sp0 = (wr * 32 + swizzle32_chunk(wr, wc) * 8) * 2;
            const int ml0 = wnb + (lid >> 2) * 2 + (lid & 1);
            const uint32_t lda_sp0 = ((wmb + (lid & 7)) * 64 + swizzle64_chunk(wmb + (lid & 7), lid >> 3) * 8) * 2;

            auto cp_A_half = [&](int st, int stage, int half) __attribute__((always_inline)) {
                constexpr int HP = A_PASSES / 2;
                const int p0 = half * HP;
                uint32_t sAp = sA_ld0 + stage * STG + p0 * 4096;
                const __nv_bfloat16* gAp = gA0 + static_cast<int64_t>(p0 * 32) * k + st * 64;
                #pragma unroll
                for (int dp = 0; dp < HP; ++dp) {
                    if constexpr (FULL_TILE) cp_async_cg_16_fast(sAp, gAp);
                    else                     cp_async_cg_16_pred(sAp, gAp, (apred >> (p0 + dp)) & 1u);
                    sAp += 4096;
                    asm volatile("add.s64 %0, %0, %1;\n" : "+l"(gAp) : "l"(stride_A32_bytes));
                }
            };
            auto cp_W_sp_all = [&](int bg, int stage) __attribute__((always_inline)) {
                #pragma unroll
                for (int ns = 0; ns < N_SUBS; ++ns) {
                    if (FULL_TILE || (nb0 + ns < block_rows)) {
                        const uint32_t sW = sb + stage * STG + SA + ns * SW + sW_sp0;
                        const int64_t blk_off = static_cast<int64_t>(ns) * block_groups + bg;
                        cp_async_cg_16_fast(sW, gW_sp_base + blk_off * 2048);
                    }
                }
                if (FULL_TILE || (nb0 + ns_m < block_rows)) {
                    const uint32_t sM = sb + stage * STG + sM_sym0;
                    if constexpr (N_SUBS == 1) {
                        if (tid < 128) cp_async_ca_4_fast(sM, gM_sym_base + static_cast<int64_t>(bg) * 128);
                    } else if constexpr (N_SUBS == 2) {
                        cp_async_ca_4_fast(sM, gM_sym_base + static_cast<int64_t>(bg) * 128);
                    } else {
                        cp_async_ca_8_fast(sM, gM_sym_base + static_cast<int64_t>(bg) * 128);
                    }
                }
            };
            auto ld_full = [&](int idx, int stage) __attribute__((always_inline)) {
                if (idx < cnt) {
                    const int st = ld_shared_u16_val(sSt_addr + idx * 2);
                    cp_A_half(st, stage, 0);
                    cp_A_half(st, stage, 1);
                    cp_W_sp_all(st >> 1, stage);
                }
                cp_async_commit();
            };

            #pragma unroll
            for (int stg = 0; stg < NUM_STAGES - 1; ++stg) ld_full(stg, stg);
            cp_async_wait<NUM_STAGES - 2>(); __syncthreads();

            uint32_t a[2][4][4], b[M_TILES][4], mr[2][4];
            #pragma unroll
            for (int q = 0; q < M_TILES; ++q) ldmatrix_x4(b[q][0], b[q][1], b[q][2], b[q][3], sb + lda_sp0 + q * 1024);
            #pragma unroll
            for (int ns = 0; ns < N_SUBS; ++ns)
                #pragma unroll
                for (int sub = 0; sub < SUBS_PER_NS; ++sub) {
                    const int nu = ns * SUBS_PER_NS + sub;
                    const uint32_t sW = sb + SA + ns * SW;
                    ldmatrix_x4(a[0][nu][0], a[0][nu][1], a[0][nu][2], a[0][nu][3], sW + ldw_sp0 + sub * 1024);
                    ld_shared_u32(mr[0][nu], sW + 4096 + (ml0 + sub * 16) * 4);
                }

            auto load_sp_w_half = [&](uint32_t sBase, int buf, uint32_t k_xor, int m_off, int half) __attribute__((always_inline)) {
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int nu = half * 2 + u;
                    const int ns = nu / SUBS_PER_NS, sub = nu % SUBS_PER_NS;
                    const uint32_t sW = sBase + SA + ns * SW;
                    ld_shared_u32(mr[buf][nu], sW + 4096 + (m_off + ml0 + sub * 16) * 4);
                    ldmatrix_x4(a[buf][nu][0], a[buf][nu][1], a[buf][nu][2], a[buf][nu][3], sW + (ldw_sp0 ^ k_xor) + sub * 1024);
                }
            };

            auto step_sp = [&](int idx, int CUR, int NXT, int LD, auto has_ld_tag, auto has_nx_tag) __attribute__((always_inline)) {
                constexpr bool HAS_LD = decltype(has_ld_tag)::value;
                constexpr bool HAS_NX = decltype(has_nx_tag)::value;
                const uint32_t sC = sb + CUR * STG, sN = sb + NXT * STG;
                const int lst_ld = HAS_LD ? static_cast<int>(ld_shared_u16_val(sSt_addr + (idx + NUM_STAGES - 1) * 2)) : 0;

                // Split 8 SMEM reads into 4 before mp=0 + 4 after mp=0 (when M_PAIRS >= 2)!
                load_sp_w_half(sC, 1, 32u, 64, 0);
                if constexpr (M_PAIRS == 1) load_sp_w_half(sC, 1, 32u, 64, 1);

                #pragma unroll
                for (int mp = 0; mp < M_PAIRS; ++mp) {
                    const int i0 = mp * 2, i1 = mp * 2 + 1;
                    // PURE 8-HMMA.SP inner loop -> preserves SASS .reuse operand collector cache!
                    #pragma unroll
                    for (int nu = 0; nu < 4; ++nu) {
                        mma_sp_m16n8k32(acc[nu][i0][0], acc[nu][i0][1], acc[nu][i0][2], acc[nu][i0][3], a[0][nu][0], a[0][nu][1], a[0][nu][2], a[0][nu][3], b[i0][0], b[i0][1], b[i0][2], b[i0][3], mr[0][nu]);
                        mma_sp_m16n8k32(acc[nu][i1][0], acc[nu][i1][1], acc[nu][i1][2], acc[nu][i1][3], a[0][nu][0], a[0][nu][1], a[0][nu][2], a[0][nu][3], b[i1][0], b[i1][1], b[i1][2], b[i1][3], mr[0][nu]);
                    }
                    if constexpr (M_PAIRS >= 2) {
                        if (mp == 0) load_sp_w_half(sC, 1, 32u, 64, 1);
                    }
                    ldmatrix_x4(b[i0][0], b[i0][1], b[i0][2], b[i0][3], sC + (lda_sp0 ^ 64u) + i0 * 1024);
                    ldmatrix_x4(b[i1][0], b[i1][1], b[i1][2], b[i1][3], sC + (lda_sp0 ^ 64u) + i1 * 1024);

                    if constexpr (HAS_LD) {
                        if constexpr (M_PAIRS == 1) {
                            cp_A_half(lst_ld, LD, 0); cp_A_half(lst_ld, LD, 1);
                            cp_W_sp_all(lst_ld >> 1, LD); cp_async_commit();
                        } else if constexpr (M_PAIRS == 2) {
                            if (mp == 0) { cp_A_half(lst_ld, LD, 0); cp_A_half(lst_ld, LD, 1); }
                            if (mp == 1) { cp_W_sp_all(lst_ld >> 1, LD); cp_async_commit(); }
                        } else {
                            if (mp == 0) cp_A_half(lst_ld, LD, 0);
                            if (mp == 1) cp_A_half(lst_ld, LD, 1);
                            if (mp == 2) { cp_W_sp_all(lst_ld >> 1, LD); cp_async_commit(); }
                        }
                    }
                }

                // ks = 1: keep 2 post-barrier MPs when M_PAIRS >= 3 so post-barrier SMEM loads split in half!
                constexpr int POST_MP = (M_PAIRS >= 3) ? 2 : 1;
                constexpr int SPLIT_MP = M_PAIRS - POST_MP;
                #pragma unroll
                for (int mp = 0; mp < SPLIT_MP; ++mp) {
                    const int i0 = mp * 2, i1 = mp * 2 + 1;
                    #pragma unroll
                    for (int nu = 0; nu < 4; ++nu) {
                        mma_sp_m16n8k32(acc[nu][i0][0], acc[nu][i0][1], acc[nu][i0][2], acc[nu][i0][3], a[1][nu][0], a[1][nu][1], a[1][nu][2], a[1][nu][3], b[i0][0], b[i0][1], b[i0][2], b[i0][3], mr[1][nu]);
                        mma_sp_m16n8k32(acc[nu][i1][0], acc[nu][i1][1], acc[nu][i1][2], acc[nu][i1][3], a[1][nu][0], a[1][nu][1], a[1][nu][2], a[1][nu][3], b[i1][0], b[i1][1], b[i1][2], b[i1][3], mr[1][nu]);
                    }
                }

                if constexpr (HAS_NX) {
                    if constexpr (HAS_LD) cp_async_wait<NUM_STAGES - 2>();
                    else                  cp_async_wait<0>();
                    __syncthreads();
                    load_sp_w_half(sN, 0, 0u, 0, 0);
                    if constexpr (POST_MP == 1) {
                        load_sp_w_half(sN, 0, 0u, 0, 1);
                        #pragma unroll
                        for (int mp = 0; mp < SPLIT_MP; ++mp) {
                            ldmatrix_x4(b[mp*2][0],   b[mp*2][1],   b[mp*2][2],   b[mp*2][3],   sN + lda_sp0 + (mp*2) * 1024);
                            ldmatrix_x4(b[mp*2+1][0], b[mp*2+1][1], b[mp*2+1][2], b[mp*2+1][3], sN + lda_sp0 + (mp*2+1) * 1024);
                        }
                    }
                }

                #pragma unroll
                for (int mp = SPLIT_MP; mp < M_PAIRS; ++mp) {
                    const int i0 = mp * 2, i1 = mp * 2 + 1;
                    #pragma unroll
                    for (int nu = 0; nu < 4; ++nu) {
                        mma_sp_m16n8k32(acc[nu][i0][0], acc[nu][i0][1], acc[nu][i0][2], acc[nu][i0][3], a[1][nu][0], a[1][nu][1], a[1][nu][2], a[1][nu][3], b[i0][0], b[i0][1], b[i0][2], b[i0][3], mr[1][nu]);
                        mma_sp_m16n8k32(acc[nu][i1][0], acc[nu][i1][1], acc[nu][i1][2], acc[nu][i1][3], a[1][nu][0], a[1][nu][1], a[1][nu][2], a[1][nu][3], b[i1][0], b[i1][1], b[i1][2], b[i1][3], mr[1][nu]);
                    }
                    if constexpr (HAS_NX) {
                        if constexpr (POST_MP == 2) {
                            if (mp == SPLIT_MP) {
                                load_sp_w_half(sN, 0, 0u, 0, 1);
                                #pragma unroll
                                for (int q = 0; q < 2 * SPLIT_MP; ++q) {
                                    ldmatrix_x4(b[q][0], b[q][1], b[q][2], b[q][3], sN + lda_sp0 + q * 1024);
                                }
                            }
                        }
                        ldmatrix_x4(b[i0][0], b[i0][1], b[i0][2], b[i0][3], sN + lda_sp0 + i0 * 1024);
                        ldmatrix_x4(b[i1][0], b[i1][1], b[i1][2], b[i1][3], sN + lda_sp0 + i1 * 1024);
                    }
                }
            };

            const int main_end = cnt - (NUM_STAGES - 1);
            int i = 0;
            if constexpr (NUM_STAGES == 3) {
                for (; i + 2 < main_end; i += 3) {
                    step_sp(i,     0, 1, 2, TrueTag{}, TrueTag{});
                    step_sp(i + 1, 1, 2, 0, TrueTag{}, TrueTag{});
                    step_sp(i + 2, 2, 0, 1, TrueTag{}, TrueTag{});
                }
                for (; i < main_end; ++i)  step_sp(i, i % 3, (i + 1) % 3, (i + 2) % 3, TrueTag{}, TrueTag{});
                for (; i < cnt - 1; ++i)   step_sp(i, i % 3, (i + 1) % 3, 0, FalseTag{}, TrueTag{});
                if (i < cnt)               step_sp(i, i % 3, 0, 0, FalseTag{}, FalseTag{});
            } else {
                for (; i + 3 < main_end; i += 4) {
                    step_sp(i,     0, 1, 3, TrueTag{}, TrueTag{});
                    step_sp(i + 1, 1, 2, 0, TrueTag{}, TrueTag{});
                    step_sp(i + 2, 2, 3, 1, TrueTag{}, TrueTag{});
                    step_sp(i + 3, 3, 0, 2, TrueTag{}, TrueTag{});
                }
                for (; i < main_end; ++i)  step_sp(i, i & 3, (i + 1) & 3, (i + 3) & 3, TrueTag{}, TrueTag{});
                for (; i < cnt - 1; ++i)   step_sp(i, i & 3, (i + 1) & 3, 0, FalseTag{}, TrueTag{});
                if (i < cnt)               step_sp(i, i & 3, 0, 0, FalseTag{}, FalseTag{});
            }
            cp_async_wait<0>(); __syncthreads();
        }

        // ==================== LOOP B: ALL_DENSE (pure 8-HMMA .reuse inner loop + between-MP MIO spread + ks=0 commit!) ====================
        if (sCtrl[1] > 0) {
            const int cnt = sCtrl[1];
            const int tid = threadIdx.x, wid = tid >> 5, lid = tid & 31;
            const int wn = wid & (WARPS_N - 1), wm = wid / WARPS_N;
            const int m_start = sCtrl[4] * BM, nb0 = sCtrl[5] * N_SUBS;
            const int block_rows = n >> 6, block_groups = k >> 7;
            const uint32_t sb = smem_u32addr(smem);
            const uint32_t sSt_dn_addr = sb + NUM_STAGES * STG + MAX_STEPS * 2;

            uint8_t apred = 0;
            if constexpr (!FULL_TILE) {
                #pragma unroll
                for (int p = 0; p < A_PASSES; ++p)
                    if (m_start + (tid >> 3) + p * 32 < total_m) apred |= static_cast<uint8_t>(1u << p);
            }

            const uint32_t sA_ld0 = sb + ((tid >> 3) * 64 + swizzle64_chunk(tid >> 3, tid & 7) * 8) * 2;
            const __nv_bfloat16* gA0 = A + static_cast<int64_t>(m_start + (tid >> 3)) * k + (tid & 7) * 8;
            const int64_t stride_A32_bytes = 64LL * k;
            const uint32_t sW_dn0 = ((tid >> 3) * 64 + swizzle64_chunk(tid >> 3, tid & 7) * 8) * 2;
            const __nv_bfloat16* gW_dn_base = dense_values + static_cast<int64_t>(nb0) * block_groups * 4096 + ((tid >> 3) * 64 + (tid & 7) * 8);

            const int wnb = wn * (64 / WARPS_N), wmb = wm * WM;
            const int wr = wnb + (lid & 15), wc = lid >> 4;
            const uint32_t ldw_dn0 = (wr * 64 + swizzle64_chunk(wr, wc) * 8) * 2;
            const int sub_m = ((lid >> 4) & 1) * 8 + (lid & 7), sub_c = (lid >> 3) & 1;
            const uint32_t lda_dn0 = ((wmb + sub_m) * 64 + swizzle64_chunk(wmb + sub_m, sub_c) * 8) * 2;

            auto cp_A_half = [&](int st, int stage, int half) __attribute__((always_inline)) {
                constexpr int HP = A_PASSES / 2;
                const int p0 = half * HP;
                uint32_t sAp = sA_ld0 + stage * STG + p0 * 4096;
                const __nv_bfloat16* gAp = gA0 + static_cast<int64_t>(p0 * 32) * k + st * 64;
                #pragma unroll
                for (int dp = 0; dp < HP; ++dp) {
                    if constexpr (FULL_TILE) cp_async_cg_16_fast(sAp, gAp);
                    else                     cp_async_cg_16_pred(sAp, gAp, (apred >> (p0 + dp)) & 1u);
                    sAp += 4096;
                    asm volatile("add.s64 %0, %0, %1;\n" : "+l"(gAp) : "l"(stride_A32_bytes));
                }
            };
            auto cp_W_dn_half = [&](int bg, int stage, int whalf) __attribute__((always_inline)) {
                if constexpr (N_SUBS == 1) {
                    if (FULL_TILE || (nb0 < block_rows)) {
                        const uint32_t sW = sb + stage * STG + SA;
                        const __nv_bfloat16* gW = gW_dn_base + static_cast<int64_t>(bg) * 4096;
                        if (whalf == 0) cp_async_cg_16_fast(sW + sW_dn0,        gW);
                        else            cp_async_cg_16_fast(sW + sW_dn0 + 4096, gW + 2048);
                    }
                } else {
                    constexpr int NS_HALF = N_SUBS / 2;
                    #pragma unroll
                    for (int d = 0; d < NS_HALF; ++d) {
                        const int ns = whalf * NS_HALF + d;
                        if (FULL_TILE || (nb0 + ns < block_rows)) {
                            const uint32_t sW = sb + stage * STG + SA + ns * SW;
                            const __nv_bfloat16* gW = gW_dn_base + (static_cast<int64_t>(ns) * block_groups + bg) * 4096;
                            cp_async_cg_16_fast(sW + sW_dn0,        gW);
                            cp_async_cg_16_fast(sW + sW_dn0 + 4096, gW + 2048);
                        }
                    }
                }
            };
            auto ld_full = [&](int idx, int stage) __attribute__((always_inline)) {
                if (idx < cnt) {
                    const int st = ld_shared_u16_val(sSt_dn_addr + idx * 2);
                    cp_A_half(st, stage, 0); cp_A_half(st, stage, 1);
                    cp_W_dn_half(st >> 1, stage, 0); cp_W_dn_half(st >> 1, stage, 1);
                }
                cp_async_commit();
            };

            #pragma unroll
            for (int stg = 0; stg < NUM_STAGES - 1; ++stg) ld_full(stg, stg);
            cp_async_wait<NUM_STAGES - 2>(); __syncthreads();

            uint32_t a[2][4][4], b[2][M_PAIRS][4];
            #pragma unroll
            for (int mp = 0; mp < M_PAIRS; ++mp) ldmatrix_x4(b[0][mp][0], b[0][mp][1], b[0][mp][2], b[0][mp][3], sb + lda_dn0 + mp * 2048);
            #pragma unroll
            for (int ns = 0; ns < N_SUBS; ++ns)
                #pragma unroll
                for (int sub = 0; sub < SUBS_PER_NS; ++sub) {
                    const int nu = ns * SUBS_PER_NS + sub;
                    ldmatrix_x4(a[0][nu][0], a[0][nu][1], a[0][nu][2], a[0][nu][3], sb + SA + ns * SW + ldw_dn0 + sub * 2048);
                }

            auto load_dn_a_half = [&](uint32_t sBase, int buf, uint32_t w_off, int half) __attribute__((always_inline)) {
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int nu = half * 2 + u;
                    const int ns = nu / SUBS_PER_NS, sub = nu % SUBS_PER_NS;
                    ldmatrix_x4(a[buf][nu][0], a[buf][nu][1], a[buf][nu][2], a[buf][nu][3], sBase + SA + ns * SW + w_off + sub * 2048);
                }
            };

            auto step_dn = [&](int idx, int CUR, int NXT, int LD, auto has_ld_tag, auto has_nx_tag) __attribute__((always_inline)) {
                constexpr bool HAS_LD = decltype(has_ld_tag)::value;
                constexpr bool HAS_NX = decltype(has_nx_tag)::value;
                const uint32_t sC = sb + CUR * STG, sN = sb + NXT * STG;
                const int lst_ld = HAS_LD ? static_cast<int>(ld_shared_u16_val(sSt_dn_addr + (idx + NUM_STAGES - 1) * 2)) : 0;

                #pragma unroll
                for (int ks = 0; ks < 3; ++ks) {
                    const int ca = ks & 1, na = 1 - ca;
                    const uint32_t wnxt = ldw_dn0 ^ ((ks + 1) * 32u);
                    const uint32_t bnxt = lda_dn0 ^ ((ks + 1) * 32u);

                    // Split 4-LDSM burst into 2 before mp=0 + 2 after mp=0 (when M_PAIRS >= 2)!
                    load_dn_a_half(sC, na, wnxt, 0);
                    if constexpr (M_PAIRS == 1) load_dn_a_half(sC, na, wnxt, 1);

                    #pragma unroll
                    for (int mp = 0; mp < M_PAIRS; ++mp) {
                        const int i0 = mp * 2, i1 = mp * 2 + 1;
                        // PURE 8-HMMA inner loop -> preserves SASS .reuse register operand cache!
                        #pragma unroll
                        for (int nu = 0; nu < 4; ++nu) {
                            mma_dense_m16n8k16(acc[nu][i0][0], acc[nu][i0][1], acc[nu][i0][2], acc[nu][i0][3], a[ca][nu][0], a[ca][nu][1], a[ca][nu][2], a[ca][nu][3], b[ca][mp][0], b[ca][mp][1]);
                            mma_dense_m16n8k16(acc[nu][i1][0], acc[nu][i1][1], acc[nu][i1][2], acc[nu][i1][3], a[ca][nu][0], a[ca][nu][1], a[ca][nu][2], a[ca][nu][3], b[ca][mp][2], b[ca][mp][3]);
                        }
                        if constexpr (M_PAIRS >= 2) {
                            if (mp == 0) load_dn_a_half(sC, na, wnxt, 1);
                        }
                        ldmatrix_x4(b[na][mp][0], b[na][mp][1], b[na][mp][2], b[na][mp][3], sC + bnxt + mp * 2048);

                        if constexpr (HAS_LD) {
                            if constexpr (M_PAIRS >= 4) {
                                // Commit LD by end of ks=0 (+48 HMMA earlier than V4, max 3-4 MIO per mp!)
                                if (ks == 0 && mp == 0) cp_A_half(lst_ld, LD, 0);
                                if (ks == 0 && mp == 1) cp_A_half(lst_ld, LD, 1);
                                if (ks == 0 && mp == 2) cp_W_dn_half(lst_ld >> 1, LD, 0);
                                if (ks == 0 && mp == 3) { cp_W_dn_half(lst_ld >> 1, LD, 1); cp_async_commit(); }
                            } else if constexpr (M_PAIRS == 3) {
                                if (ks == 0 && mp == 0) cp_A_half(lst_ld, LD, 0);
                                if (ks == 0 && mp == 1) cp_A_half(lst_ld, LD, 1);
                                if (ks == 0 && mp == 2) cp_W_dn_half(lst_ld >> 1, LD, 0);
                                if (ks == 1 && mp == 0) { cp_W_dn_half(lst_ld >> 1, LD, 1); cp_async_commit(); }
                            } else {
                                if (ks == 0 && mp == 0) cp_A_half(lst_ld, LD, 0);
                                if (ks == 0 && mp == (M_PAIRS > 1 ? 1 : 0)) cp_A_half(lst_ld, LD, 1);
                                if (ks == 1 && mp == 0) cp_W_dn_half(lst_ld >> 1, LD, 0);
                                if (ks == 1 && mp == (M_PAIRS > 1 ? 1 : 0)) { cp_W_dn_half(lst_ld >> 1, LD, 1); cp_async_commit(); }
                            }
                        }
                    }
                }

                // ks = 3: run mp=0 before barrier when M_PAIRS >= 3 (+8 HMMA more cp.async flight time!)
                constexpr int PRE_BAR_MP = (M_PAIRS >= 3) ? 1 : 0;
                #pragma unroll
                for (int mp = 0; mp < PRE_BAR_MP; ++mp) {
                    const int i0 = mp * 2, i1 = mp * 2 + 1;
                    #pragma unroll
                    for (int nu = 0; nu < 4; ++nu) {
                        mma_dense_m16n8k16(acc[nu][i0][0], acc[nu][i0][1], acc[nu][i0][2], acc[nu][i0][3], a[1][nu][0], a[1][nu][1], a[1][nu][2], a[1][nu][3], b[1][mp][0], b[1][mp][1]);
                        mma_dense_m16n8k16(acc[nu][i1][0], acc[nu][i1][1], acc[nu][i1][2], acc[nu][i1][3], a[1][nu][0], a[1][nu][1], a[1][nu][2], a[1][nu][3], b[1][mp][2], b[1][mp][3]);
                    }
                }

                if constexpr (HAS_NX) {
                    if constexpr (HAS_LD) cp_async_wait<NUM_STAGES - 2>();
                    else                  cp_async_wait<0>();
                    __syncthreads();
                    load_dn_a_half(sN, 0, ldw_dn0, 0);
                    if constexpr (M_PAIRS == 1) load_dn_a_half(sN, 0, ldw_dn0, 1);
                }

                #pragma unroll
                for (int mp = PRE_BAR_MP; mp < M_PAIRS; ++mp) {
                    const int i0 = mp * 2, i1 = mp * 2 + 1;
                    #pragma unroll
                    for (int nu = 0; nu < 4; ++nu) {
                        mma_dense_m16n8k16(acc[nu][i0][0], acc[nu][i0][1], acc[nu][i0][2], acc[nu][i0][3], a[1][nu][0], a[1][nu][1], a[1][nu][2], a[1][nu][3], b[1][mp][0], b[1][mp][1]);
                        mma_dense_m16n8k16(acc[nu][i1][0], acc[nu][i1][1], acc[nu][i1][2], acc[nu][i1][3], a[1][nu][0], a[1][nu][1], a[1][nu][2], a[1][nu][3], b[1][mp][2], b[1][mp][3]);
                    }
                    if constexpr (HAS_NX) {
                        if constexpr (M_PAIRS >= 2) {
                            if (mp == PRE_BAR_MP) {
                                load_dn_a_half(sN, 0, ldw_dn0, 1);
                                if constexpr (PRE_BAR_MP == 1) {
                                    ldmatrix_x4(b[0][0][0], b[0][0][1], b[0][0][2], b[0][0][3], sN + lda_dn0);
                                }
                            }
                        }
                        ldmatrix_x4(b[0][mp][0], b[0][mp][1], b[0][mp][2], b[0][mp][3], sN + lda_dn0 + mp * 2048);
                    }
                }
            };

            const int main_end = cnt - (NUM_STAGES - 1);
            int i = 0;
            if constexpr (NUM_STAGES == 3) {
                for (; i + 2 < main_end; i += 3) {
                    step_dn(i,     0, 1, 2, TrueTag{}, TrueTag{});
                    step_dn(i + 1, 1, 2, 0, TrueTag{}, TrueTag{});
                    step_dn(i + 2, 2, 0, 1, TrueTag{}, TrueTag{});
                }
                for (; i < main_end; ++i)  step_dn(i, i % 3, (i + 1) % 3, (i + 2) % 3, TrueTag{}, TrueTag{});
                for (; i < cnt - 1; ++i)   step_dn(i, i % 3, (i + 1) % 3, 0, FalseTag{}, TrueTag{});
                if (i < cnt)               step_dn(i, i % 3, 0, 0, FalseTag{}, FalseTag{});
            } else {
                for (; i + 3 < main_end; i += 4) {
                    step_dn(i,     0, 1, 3, TrueTag{}, TrueTag{});
                    step_dn(i + 1, 1, 2, 0, TrueTag{}, TrueTag{});
                    step_dn(i + 2, 2, 3, 1, TrueTag{}, TrueTag{});
                    step_dn(i + 3, 3, 0, 2, TrueTag{}, TrueTag{});
                }
                for (; i < main_end; ++i)  step_dn(i, i & 3, (i + 1) & 3, (i + 3) & 3, TrueTag{}, TrueTag{});
                for (; i < cnt - 1; ++i)   step_dn(i, i & 3, (i + 1) & 3, 0, FalseTag{}, TrueTag{});
                if (i < cnt)               step_dn(i, i & 3, 0, 0, FalseTag{}, FalseTag{});
            }
            cp_async_wait<0>(); __syncthreads();
        }

        // ==================== LOOP M: MIXED STEPS (eliminated at compile time when N_SUBS == 1!) ====================
        if constexpr (N_SUBS > 1) if (sCtrl[2] > 0) {
            const int cnt = sCtrl[2];
            const int tid = threadIdx.x, wid = tid >> 5, lid = tid & 31;
            const int wn = wid & (WARPS_N - 1), wm = wid / WARPS_N;
            const int m_start = sCtrl[4] * BM, nb0 = sCtrl[5] * N_SUBS;
            const int step_begin = sCtrl[6];
            const int block_rows = n >> 6, block_groups = k >> 7;
            const uint32_t sb = smem_u32addr(smem);

            uint8_t apred = 0;
            if constexpr (!FULL_TILE) {
                #pragma unroll
                for (int p = 0; p < A_PASSES; ++p)
                    if (m_start + (tid >> 3) + p * 32 < total_m) apred |= static_cast<uint8_t>(1u << p);
            }

            const uint32_t sA_ld0 = sb + ((tid >> 3) * 64 + swizzle64_chunk(tid >> 3, tid & 7) * 8) * 2;
            const __nv_bfloat16* gA0 = A + static_cast<int64_t>(m_start + (tid >> 3)) * k + (tid & 7) * 8;
            const int64_t stride_A32_bytes = 64LL * k;
            const uint32_t sW_sp0 = ((tid >> 2) * 32 + swizzle32_chunk(tid >> 2, tid & 3) * 8) * 2;
            const __nv_bfloat16* gW_sp_base = sparse_values + static_cast<int64_t>(nb0) * block_groups * 2048 + ((tid >> 2) * 32 + (tid & 3) * 8);
            const uint32_t* gM_base = hardware_metadata + static_cast<int64_t>(nb0) * block_groups * 128 + lid * 4;
            const uint32_t sW_dn0 = ((tid >> 3) * 64 + swizzle64_chunk(tid >> 3, tid & 7) * 8) * 2;
            const __nv_bfloat16* gW_dn_base = dense_values + static_cast<int64_t>(nb0) * block_groups * 4096 + ((tid >> 3) * 64 + (tid & 7) * 8);
            const uint32_t* gM_sym_base = hardware_metadata + static_cast<int64_t>(nb0) * block_groups * 128 + (tid & 127);

            const int wnb = wn * (64 / WARPS_N), wmb = wm * WM;
            const int wr = wnb + (lid & 15), wc = lid >> 4;
            const uint32_t ldw_sp0 = (wr * 32 + swizzle32_chunk(wr, wc) * 8) * 2;
            const uint32_t ldw_dn0 = (wr * 64 + swizzle64_chunk(wr, wc) * 8) * 2;
            const int ml0 = wnb + (lid >> 2) * 2 + (lid & 1);
            const uint32_t lda_sp0 = ((wmb + (lid & 7)) * 64 + swizzle64_chunk(wmb + (lid & 7), lid >> 3) * 8) * 2;
            const uint16_t* lst = sSt + 2 * MAX_STEPS;

            auto ld_mix_A = [&](int st, int stage) __attribute__((always_inline)) {
                uint32_t sAp = sA_ld0 + stage * STG;
                const __nv_bfloat16* gAp = gA0 + st * 64;
                #pragma unroll
                for (int p = 0; p < A_PASSES; ++p) {
                    if constexpr (FULL_TILE) cp_async_cg_16_fast(sAp, gAp);
                    else                     cp_async_cg_16_pred(sAp, gAp, (apred >> p) & 1u);
                    sAp += 4096;
                    asm volatile("add.s64 %0, %0, %1;\n" : "+l"(gAp) : "l"(stride_A32_bytes));
                }
            };
            auto ld_mix_W = [&](int bg, uint8_t mb_ld, int stage, int ns) __attribute__((always_inline)) {
                if (FULL_TILE || (nb0 + ns < block_rows)) {
                    const uint32_t sW = sb + stage * STG + SA + ns * SW;
                    const int64_t blk = static_cast<int64_t>(ns) * block_groups + bg;
                    if ((mb_ld >> ns) & 1u) {
                        cp_async_cg_16_fast(sW + sW_sp0, gW_sp_base + blk * 2048);
                        if constexpr (N_SUBS == 2) {
                            if (tid < 128) cp_async_ca_4_fast(sW + 4096 + tid * 4, gM_sym_base + blk * 128);
                        } else {
                            if (wid == (4 + ns)) cp_async_ca_16_fast(sW + 4096 + lid * 16, gM_base + blk * 128);
                        }
                    } else {
                        cp_async_cg_16_fast(sW + sW_dn0,        gW_dn_base + blk * 4096);
                        cp_async_cg_16_fast(sW + sW_dn0 + 4096, gW_dn_base + blk * 4096 + 2048);
                    }
                }
            };
            auto ld_mix = [&](int idx, int stage) {
                if (idx < cnt) {
                    const int st = lst[idx];
                    const uint8_t mb_ld = sMask[st - step_begin];
                    ld_mix_A(st, stage);
                    #pragma unroll
                    for (int ns = 0; ns < N_SUBS; ++ns) ld_mix_W(st >> 1, mb_ld, stage, ns);
                }
                cp_async_commit();
            };

            for (int stg = 0; stg < NUM_STAGES - 1; ++stg) ld_mix(stg, stg);
            cp_async_wait<NUM_STAGES - 2>(); __syncthreads();

            uint32_t b_tile[M_TILES][4];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                ldmatrix_x4(b_tile[mt][0], b_tile[mt][1], b_tile[mt][2], b_tile[mt][3], sb + lda_sp0 + mt * 1024);
            }

            uint32_t w0[2][4], w1[2][4];
            uint32_t mr[2];
            auto load_w = [&](uint32_t sBase, uint8_t mask, int ks, int nu, int slot) __attribute__((always_inline)) {
                const int ns = nu / SUBS_PER_NS;
                const int sub = nu % SUBS_PER_NS;
                const uint32_t sW = sBase + SA + ns * SW;
                if ((mask >> ns) & 1u) {
                    ldmatrix_x4(w0[slot][0], w0[slot][1], w0[slot][2], w0[slot][3], sW + (ldw_sp0 ^ (ks * 32u)) + sub * 1024);
                    ld_shared_u32(mr[slot], sW + 4096 + (ks * 64 + ml0 + sub * 16) * 4);
                } else {
                    ldmatrix_x4(w0[slot][0], w0[slot][1], w0[slot][2], w0[slot][3], sW + (ldw_dn0 ^ ((ks * 2) * 32u)) + sub * 2048);
                    ldmatrix_x4(w1[slot][0], w1[slot][1], w1[slot][2], w1[slot][3], sW + (ldw_dn0 ^ ((ks * 2 + 1) * 32u)) + sub * 2048);
                }
            };
            auto run_nu = [&](int nu, int slot, bool sp, bool reload_b, uint32_t b_base) __attribute__((always_inline)) {
                if (sp) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        mma_sp_m16n8k32(acc[nu][mt][0], acc[nu][mt][1], acc[nu][mt][2], acc[nu][mt][3],
                                        w0[slot][0], w0[slot][1], w0[slot][2], w0[slot][3],
                                        b_tile[mt][0], b_tile[mt][1], b_tile[mt][2], b_tile[mt][3], mr[slot]);
                        if (reload_b) {
                            ldmatrix_x4(b_tile[mt][0], b_tile[mt][1], b_tile[mt][2], b_tile[mt][3], b_base + mt * 1024);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        mma_dense_m16n8k16(acc[nu][mt][0], acc[nu][mt][1], acc[nu][mt][2], acc[nu][mt][3],
                                           w0[slot][0], w0[slot][1], w0[slot][2], w0[slot][3], b_tile[mt][0], b_tile[mt][1]);
                        mma_dense_m16n8k16(acc[nu][mt][0], acc[nu][mt][1], acc[nu][mt][2], acc[nu][mt][3],
                                           w1[slot][0], w1[slot][1], w1[slot][2], w1[slot][3], b_tile[mt][2], b_tile[mt][3]);
                        if (reload_b) {
                            ldmatrix_x4(b_tile[mt][0], b_tile[mt][1], b_tile[mt][2], b_tile[mt][3], b_base + mt * 1024);
                        }
                    }
                }
            };

            auto load_w_tag = [&](uint32_t sBase, auto sp_tag, int ks, int nu, int slot) __attribute__((always_inline)) {
                constexpr bool SP = decltype(sp_tag)::value;
                const int ns = nu / SUBS_PER_NS;
                const int sub = nu % SUBS_PER_NS;
                const uint32_t sW = sBase + SA + ns * SW;
                if constexpr (SP) {
                    ldmatrix_x4(w0[slot][0], w0[slot][1], w0[slot][2], w0[slot][3], sW + (ldw_sp0 ^ (ks * 32u)) + sub * 1024);
                    ld_shared_u32(mr[slot], sW + 4096 + (ks * 64 + ml0 + sub * 16) * 4);
                } else {
                    ldmatrix_x4(w0[slot][0], w0[slot][1], w0[slot][2], w0[slot][3], sW + (ldw_dn0 ^ ((ks * 2) * 32u)) + sub * 2048);
                    ldmatrix_x4(w1[slot][0], w1[slot][1], w1[slot][2], w1[slot][3], sW + (ldw_dn0 ^ ((ks * 2 + 1) * 32u)) + sub * 2048);
                }
            };
            auto run_nu_tag = [&](int nu, int slot, auto sp_tag, bool reload_b, uint32_t b_base) __attribute__((always_inline)) {
                constexpr bool SP = decltype(sp_tag)::value;
                if constexpr (SP) {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        mma_sp_m16n8k32(acc[nu][mt][0], acc[nu][mt][1], acc[nu][mt][2], acc[nu][mt][3],
                                        w0[slot][0], w0[slot][1], w0[slot][2], w0[slot][3],
                                        b_tile[mt][0], b_tile[mt][1], b_tile[mt][2], b_tile[mt][3], mr[slot]);
                        if (reload_b) {
                            ldmatrix_x4(b_tile[mt][0], b_tile[mt][1], b_tile[mt][2], b_tile[mt][3], b_base + mt * 1024);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        mma_dense_m16n8k16(acc[nu][mt][0], acc[nu][mt][1], acc[nu][mt][2], acc[nu][mt][3],
                                           w0[slot][0], w0[slot][1], w0[slot][2], w0[slot][3], b_tile[mt][0], b_tile[mt][1]);
                        mma_dense_m16n8k16(acc[nu][mt][0], acc[nu][mt][1], acc[nu][mt][2], acc[nu][mt][3],
                                           w1[slot][0], w1[slot][1], w1[slot][2], w1[slot][3], b_tile[mt][2], b_tile[mt][3]);
                        if (reload_b) {
                            ldmatrix_x4(b_tile[mt][0], b_tile[mt][1], b_tile[mt][2], b_tile[mt][3], b_base + mt * 1024);
                        }
                    }
                }
            };

            uint8_t mb = sMask[lst[0] - step_begin];
            load_w(sb, mb, 0, 0, 0);

            for (int i = 0; i < cnt; ++i) {
                const int cur_stg = i % NUM_STAGES;
                const int ld_stg  = (i + NUM_STAGES - 1) % NUM_STAGES;
                const bool has_ld = (i + NUM_STAGES - 1 < cnt);
                const bool has_nx = (i + 1 < cnt);
                const int st_ld   = has_ld ? static_cast<int>(lst[i + NUM_STAGES - 1]) : 0;
                const uint8_t mb_ld = has_ld ? sMask[st_ld - step_begin] : 0;
                const uint32_t sC = sb + cur_stg * STG;

                if constexpr (N_SUBS == 2) {
                    auto cp_A_mix_half = [&](int st, int stage, int half) __attribute__((always_inline)) {
                        constexpr int HP = A_PASSES / 2;
                        const int p0 = half * HP;
                        uint32_t sAp = sA_ld0 + stage * STG + p0 * 4096;
                        const __nv_bfloat16* gAp = gA0 + static_cast<int64_t>(p0 * 32) * k + st * 64;
                        #pragma unroll
                        for (int dp = 0; dp < HP; ++dp) {
                            if constexpr (FULL_TILE) cp_async_cg_16_fast(sAp, gAp);
                            else                     cp_async_cg_16_pred(sAp, gAp, (apred >> (p0 + dp)) & 1u);
                            sAp += 4096;
                            asm volatile("add.s64 %0, %0, %1;\n" : "+l"(gAp) : "l"(stride_A32_bytes));
                        }
                    };
                    // 26-reg zero-spill M_PAIRS .reuse inner loop for N_SUBS == 2 (1 sparse subblock = 10 regs, 1 dense subblock = 16 regs!)
                    auto run_step_ns2 = [&](auto sp0_tag) __attribute__((always_inline)) {
                        constexpr bool SP0 = decltype(sp0_tag)::value;
                        constexpr int NS_SP = SP0 ? 0 : 1;
                        constexpr int NS_DN = SP0 ? 1 : 0;
                        constexpr int NU_SP0 = NS_SP * 2;
                        constexpr int NU_DN0 = NS_DN * 2;

                        uint32_t wsp[2][4], wdn0[2][4], wdn1[2][4];
                        uint32_t msp[2];

                        auto load_all_w = [&](uint32_t sBase, int ks) __attribute__((always_inline)) {
                            const uint32_t sW_sp = sBase + SA + NS_SP * SW;
                            const uint32_t sW_dn = sBase + SA + NS_DN * SW;
                            #pragma unroll
                            for (int sub = 0; sub < 2; ++sub) {
                                ld_shared_u32(msp[sub], sW_sp + 4096 + (ks * 64 + ml0 + sub * 16) * 4);
                                ldmatrix_x4(wsp[sub][0], wsp[sub][1], wsp[sub][2], wsp[sub][3], sW_sp + (ldw_sp0 ^ (ks * 32u)) + sub * 1024);
                                ldmatrix_x4(wdn0[sub][0], wdn0[sub][1], wdn0[sub][2], wdn0[sub][3], sW_dn + (ldw_dn0 ^ ((ks * 2) * 32u)) + sub * 2048);
                                ldmatrix_x4(wdn1[sub][0], wdn1[sub][1], wdn1[sub][2], wdn1[sub][3], sW_dn + (ldw_dn0 ^ ((ks * 2 + 1) * 32u)) + sub * 2048);
                            }
                        };
                        auto run_mp = [&](int mp) __attribute__((always_inline)) {
                            const int i0 = mp * 2, i1 = mp * 2 + 1;
                            // Pure 12-HMMA inner block -> full SASS .reuse on b_tile[i0] & b_tile[i1] across all 4 nu!
                            #pragma unroll
                            for (int sub = 0; sub < 2; ++sub) {
                                mma_sp_m16n8k32(acc[NU_SP0 + sub][i0][0], acc[NU_SP0 + sub][i0][1], acc[NU_SP0 + sub][i0][2], acc[NU_SP0 + sub][i0][3],
                                                wsp[sub][0], wsp[sub][1], wsp[sub][2], wsp[sub][3],
                                                b_tile[i0][0], b_tile[i0][1], b_tile[i0][2], b_tile[i0][3], msp[sub]);
                                mma_sp_m16n8k32(acc[NU_SP0 + sub][i1][0], acc[NU_SP0 + sub][i1][1], acc[NU_SP0 + sub][i1][2], acc[NU_SP0 + sub][i1][3],
                                                wsp[sub][0], wsp[sub][1], wsp[sub][2], wsp[sub][3],
                                                b_tile[i1][0], b_tile[i1][1], b_tile[i1][2], b_tile[i1][3], msp[sub]);
                            }
                            #pragma unroll
                            for (int sub = 0; sub < 2; ++sub) {
                                mma_dense_m16n8k16(acc[NU_DN0 + sub][i0][0], acc[NU_DN0 + sub][i0][1], acc[NU_DN0 + sub][i0][2], acc[NU_DN0 + sub][i0][3],
                                                   wdn0[sub][0], wdn0[sub][1], wdn0[sub][2], wdn0[sub][3], b_tile[i0][0], b_tile[i0][1]);
                                mma_dense_m16n8k16(acc[NU_DN0 + sub][i0][0], acc[NU_DN0 + sub][i0][1], acc[NU_DN0 + sub][i0][2], acc[NU_DN0 + sub][i0][3],
                                                   wdn1[sub][0], wdn1[sub][1], wdn1[sub][2], wdn1[sub][3], b_tile[i0][2], b_tile[i0][3]);
                                mma_dense_m16n8k16(acc[NU_DN0 + sub][i1][0], acc[NU_DN0 + sub][i1][1], acc[NU_DN0 + sub][i1][2], acc[NU_DN0 + sub][i1][3],
                                                   wdn0[sub][0], wdn0[sub][1], wdn0[sub][2], wdn0[sub][3], b_tile[i1][0], b_tile[i1][1]);
                                mma_dense_m16n8k16(acc[NU_DN0 + sub][i1][0], acc[NU_DN0 + sub][i1][1], acc[NU_DN0 + sub][i1][2], acc[NU_DN0 + sub][i1][3],
                                                   wdn1[sub][0], wdn1[sub][1], wdn1[sub][2], wdn1[sub][3], b_tile[i1][2], b_tile[i1][3]);
                            }
                        };

                        // ks = 0: load 26 weight regs, run M_PAIRS with spread cp.async + ks=1 b_tile reload
                        load_all_w(sC, 0);
                        #pragma unroll
                        for (int mp = 0; mp < M_PAIRS; ++mp) {
                            run_mp(mp);
                            const int i0 = mp * 2, i1 = mp * 2 + 1;
                            ldmatrix_x4(b_tile[i0][0], b_tile[i0][1], b_tile[i0][2], b_tile[i0][3], sC + (lda_sp0 ^ 64u) + i0 * 1024);
                            ldmatrix_x4(b_tile[i1][0], b_tile[i1][1], b_tile[i1][2], b_tile[i1][3], sC + (lda_sp0 ^ 64u) + i1 * 1024);
                            if (has_ld) {
                                if constexpr (M_PAIRS >= 4) {
                                    if (mp == 0) cp_A_mix_half(st_ld, ld_stg, 0);
                                    if (mp == 1) cp_A_mix_half(st_ld, ld_stg, 1);
                                    if (mp == 2) ld_mix_W(st_ld >> 1, mb_ld, ld_stg, 0);
                                    if (mp == 3) { ld_mix_W(st_ld >> 1, mb_ld, ld_stg, 1); cp_async_commit(); }
                                } else {
                                    if (mp == 0) {
                                        cp_A_mix_half(st_ld, ld_stg, 0);
                                        cp_A_mix_half(st_ld, ld_stg, 1);
                                        ld_mix_W(st_ld >> 1, mb_ld, ld_stg, 0);
                                        ld_mix_W(st_ld >> 1, mb_ld, ld_stg, 1);
                                        cp_async_commit();
                                    }
                                }
                            }
                        }

                        // ks = 1: load 26 weight regs, then barrier BEFORE last mp to hide next-stage b_tile reload!
                        load_all_w(sC, 1);
                        constexpr int PRE_BAR = (M_PAIRS >= 2) ? (M_PAIRS - 1) : 0;
                        #pragma unroll
                        for (int mp = 0; mp < PRE_BAR; ++mp) run_mp(mp);

                        uint32_t sN = 0;
                        if (has_nx) {
                            if (has_ld) cp_async_wait<NUM_STAGES - 2>();
                            else        cp_async_wait<0>();
                            __syncthreads();
                            sN = sb + ((i + 1) % NUM_STAGES) * STG;
                            mb = sMask[lst[i + 1] - step_begin];
                            #pragma unroll
                            for (int mp = 0; mp < PRE_BAR; ++mp) {
                                const int i0 = mp * 2, i1 = mp * 2 + 1;
                                ldmatrix_x4(b_tile[i0][0], b_tile[i0][1], b_tile[i0][2], b_tile[i0][3], sN + lda_sp0 + i0 * 1024);
                                ldmatrix_x4(b_tile[i1][0], b_tile[i1][1], b_tile[i1][2], b_tile[i1][3], sN + lda_sp0 + i1 * 1024);
                            }
                        }
                        #pragma unroll
                        for (int mp = PRE_BAR; mp < M_PAIRS; ++mp) {
                            run_mp(mp);
                            if (has_nx) {
                                const int i0 = mp * 2, i1 = mp * 2 + 1;
                                ldmatrix_x4(b_tile[i0][0], b_tile[i0][1], b_tile[i0][2], b_tile[i0][3], sN + lda_sp0 + i0 * 1024);
                                ldmatrix_x4(b_tile[i1][0], b_tile[i1][1], b_tile[i1][2], b_tile[i1][3], sN + lda_sp0 + i1 * 1024);
                            }
                        }
                    };
                    if (mb & 1u) run_step_ns2(TrueTag{});
                    else         run_step_ns2(FalseTag{});
                } else {
                    // ks = 0: ping-pong w[0]/w[1] across nu=0..3, overlap cp.async + ks=1 b_tile reload
                    load_w(sC, mb, 0, 1, 1);
                    if (has_ld) ld_mix_A(st_ld, ld_stg);
                    run_nu(0, 0, (mb >> (0 / SUBS_PER_NS)) & 1u, false, 0);

                    load_w(sC, mb, 0, 2, 0);
                    if (has_ld) {
                        #pragma unroll
                        for (int ns_l = 0; ns_l < N_SUBS; ++ns_l) ld_mix_W(st_ld >> 1, mb_ld, ld_stg, ns_l);
                        cp_async_commit();
                    }
                    run_nu(1, 1, (mb >> (1 / SUBS_PER_NS)) & 1u, false, 0);

                    load_w(sC, mb, 0, 3, 1);
                    run_nu(2, 0, (mb >> (2 / SUBS_PER_NS)) & 1u, false, 0);

                    load_w(sC, mb, 1, 0, 0);
                    run_nu(3, 1, (mb >> (3 / SUBS_PER_NS)) & 1u, true, sC + (lda_sp0 ^ 64u));

                    // ks = 1: ping-pong w[0]/w[1], move barrier BEFORE nu=3 to hide next-stage w[0] & b_tile loads!
                    load_w(sC, mb, 1, 1, 1);
                    run_nu(0, 0, (mb >> (0 / SUBS_PER_NS)) & 1u, false, 0);

                    load_w(sC, mb, 1, 2, 0);
                    run_nu(1, 1, (mb >> (1 / SUBS_PER_NS)) & 1u, false, 0);

                    load_w(sC, mb, 1, 3, 1);
                    run_nu(2, 0, (mb >> (2 / SUBS_PER_NS)) & 1u, false, 0);

                    uint32_t sN = 0;
                    const bool sp3 = (mb >> (3 / SUBS_PER_NS)) & 1u;
                    if (has_nx) {
                        if (has_ld) cp_async_wait<NUM_STAGES - 2>();
                        else        cp_async_wait<0>();
                        __syncthreads();
                        sN = sb + ((i + 1) % NUM_STAGES) * STG;
                        mb = sMask[lst[i + 1] - step_begin];
                        load_w(sN, mb, 0, 0, 0);
                    }
                    run_nu(3, 1, sp3, has_nx, sN + lda_sp0);
                }
            }
            cp_async_wait<0>(); __syncthreads();
        }

        // ==================== EPILOGUE ====================
        {
            const int tid = threadIdx.x, wid = tid >> 5, lid = tid & 31;
            const int wn = wid & (WARPS_N - 1), wm = wid / WARPS_N;
            const int wnb = wn * (64 / WARPS_N), wmb = wm * WM;
            const int m_start = sCtrl[4] * BM, n_start = sCtrl[5] * BN;
            const int g = lid >> 2, t = lid & 3;
            constexpr int ACC_VEC4 = 4 * M_TILES;
            bool skip_bf16_write = false;

            if constexpr (SCHED_MODE >= 1) {
                const int num_peers = sCtrl[8];
                if (SCHED_MODE == 1 || num_peers > 1) {
                    const int loc_tile = sCtrl[7];
                    if (tid == 0) sCtrl[3] = atomicAdd(&tile_arrive[loc_tile], 1);
                    __syncthreads();
                    const int my_slot = sCtrl[3];

                    if (my_slot < num_peers - 1) {
                        float4* p_out = reinterpret_cast<float4*>(partial_out)
                            + (static_cast<int64_t>(loc_tile) * max_peers + my_slot) * (256 * ACC_VEC4) + tid;
                        #pragma unroll
                        for (int nu = 0; nu < 4; ++nu)
                            #pragma unroll
                            for (int mt = 0; mt < M_TILES; ++mt)
                                p_out[(nu * M_TILES + mt) * 256] = make_float4(
                                    acc[nu][mt][0], acc[nu][mt][1], acc[nu][mt][2], acc[nu][mt][3]);
                        __syncthreads();
                        if (tid == 0) {
                            __threadfence();
                            atomicAdd(&tile_ready[loc_tile], 1);
                        }
                        if constexpr (SCHED_MODE == 1) return;
                        skip_bf16_write = true;
                    } else {
                        if (tid == 0) {
                            asm volatile("st.global.cg.b32 [%0], 0;\n" :: "l"(tile_arrive + loc_tile) : "memory");
                            int rdy = 0;
                            do {
                                asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(rdy) : "l"(tile_ready + loc_tile) : "memory");
                            } while (rdy != (num_peers - 1));
                            asm volatile("st.global.cg.b32 [%0], 0;\n" :: "l"(tile_ready + loc_tile) : "memory");
                        }
                        __syncthreads();

                        for (int peer = 0; peer < num_peers - 1; ++peer) {
                            const float4* p_in = reinterpret_cast<const float4*>(partial_out)
                                + (static_cast<int64_t>(loc_tile) * max_peers + peer) * (256 * ACC_VEC4) + tid;
                            #pragma unroll
                            for (int nu = 0; nu < 4; ++nu)
                                #pragma unroll
                                for (int mt = 0; mt < M_TILES; ++mt) {
                                    const float4 v = p_in[(nu * M_TILES + mt) * 256];
                                    acc[nu][mt][0] += v.x;
                                    acc[nu][mt][1] += v.y;
                                    acc[nu][mt][2] += v.z;
                                    acc[nu][mt][3] += v.w;
                                }
                        }
                    }
                }
            }

            if (!skip_bf16_write) {
                __nv_bfloat16* sOut = reinterpret_cast<__nv_bfloat16*>(smem);
                #pragma unroll
                for (int ns = 0; ns < N_SUBS; ++ns) {
                    #pragma unroll
                    for (int sub = 0; sub < SUBS_PER_NS; ++sub) {
                        const int nu = ns * SUBS_PER_NS + sub;
                        const int c0 = ns * 64 + wnb + sub * 16 + g;
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            const int r0 = wmb + mt * 8 + 2 * t;
                            sOut[r0 * BN_PAD + c0]           = __float2bfloat16_rn(acc[nu][mt][0]);
                            sOut[(r0 + 1) * BN_PAD + c0]     = __float2bfloat16_rn(acc[nu][mt][1]);
                            sOut[r0 * BN_PAD + c0 + 8]       = __float2bfloat16_rn(acc[nu][mt][2]);
                            sOut[(r0 + 1) * BN_PAD + c0 + 8] = __float2bfloat16_rn(acc[nu][mt][3]);
                        }
                    }
                }
                __syncthreads();
                constexpr int ROW_V8 = BN / 8;
                #pragma unroll
                for (int idx = tid; idx < BM * ROW_V8; idx += 256) {
                    const int r = idx / ROW_V8, c8 = (idx % ROW_V8) * 8;
                    if (FULL_TILE || (m_start + r < total_m && n_start + c8 < n)) {
                        *reinterpret_cast<uint4*>(D + static_cast<int64_t>(m_start + r) * n + n_start + c8) =
                            *reinterpret_cast<const uint4*>(sOut + r * BN_PAD + c8);
                    }
                }
            }

            if constexpr (SCHED_MODE < 2) {
                return;
            } else {
                if (sCtrl[9] == 0) return;
                __syncthreads();
                if (tid == 0) {
                    const uint32_t bg_u = static_cast<uint32_t>(k >> 7);
                    const uint32_t sk_ctas_u = static_cast<uint32_t>(sk_param);
                    const uint32_t sk_tiles_u = static_cast<uint32_t>(m_blocks * n_tiles - dp_tiles);
                    const uint32_t total_iters = sk_tiles_u * bg_u;
                    const uint32_t it_b = static_cast<uint32_t>(sCtrl[11]);
                    const uint32_t it_e = static_cast<uint32_t>(sCtrl[12]);
                    const uint32_t loc_t = it_b / bg_u;
                    const uint32_t gb = it_b - loc_t * bg_u;
                    const uint32_t g0 = loc_t * bg_u;
                    const uint32_t g1 = g0 + bg_u;
                    const uint32_t ge = (it_e < g1) ? (it_e - g0) : bg_u;
                    const uint32_t c_first = ((g0 + 1u) * sk_ctas_u + total_iters - 1u) / total_iters - 1u;
                    const uint32_t c_last  = (g1 * sk_ctas_u - 1u) / total_iters;
                    int mb, nt;
                    swizzle_tile_idx(dp_tiles + static_cast<int>(loc_t), m_blocks, n_tiles, group_m, mb, nt);
                    const uint32_t nxt_it = g0 + ge;
                    sCtrl[4]  = mb;
                    sCtrl[5]  = nt;
                    sCtrl[6]  = static_cast<int>(gb * 2u);
                    sCtrl[7]  = static_cast<int>(loc_t);
                    sCtrl[8]  = static_cast<int>(c_last - c_first + 1u);
                    sCtrl[9]  = (nxt_it < it_e) ? 1 : 0;
                    sCtrl[10] = static_cast<int>(ge * 2u);
                    sCtrl[11] = static_cast<int>(nxt_it);
                }
                __syncthreads();
            }
        }
    } while (SCHED_MODE == 2);
}

} // namespace sm80_v6

} // namespace deep_gemm

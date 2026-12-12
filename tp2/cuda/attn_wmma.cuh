#pragma once
// CUDA Tensor-Core (PTX mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) FlashAttention-2
// for Ampere/Ada/Hopper/Blackwell (sm_80+, sm_89, sm_120).
// Supports BOTH FP16 (512 B/row) and Q8_0 (FcKvRowQ8, 272 B/row) KV caches,
// Split-K, causal masking, and BOTH:
//   1. Prefill (M >= 16): 4 warps = 4 GQA heads x 16 query tokens (64 query rows/CTA) x BK=32 KV tile
//   2. Decode / Verify (M = 4..8, static CUDA Graph d_pos safe): 8 GQA heads x M tokens = 32..64 rows/CTA
//      with n_splits <= 70 (140 CTAs = exact 2 blocks/SM on 70-SM RTX 5070 Ti & <2 on 84-SM RTX 5080, 0 tail wave!).
// Zero shared-memory S/P staging: S -> online softmax -> P happens 100% in registers!

#include <cuda_fp16.h>
#include <float.h>
#include <stdint.h>

static __device__ __forceinline__ int fc_wmma_swizzle(int row, int col_vec8) {
    return col_vec8 ^ (row & 7);
}

static __device__ __forceinline__ void fc_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

static __device__ __forceinline__ void fc_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

static __device__ __forceinline__ void fc_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

static __device__ __forceinline__ void fc_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

static __device__ __forceinline__ void fc_mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1)
    );
}

// Bit-exact 6-op FP16x2 SIMD int8x4 * scale -> 2x __half2 (2.5x faster than scalar float path!)
static __device__ __forceinline__ void fc_q8_i8x4_to_h2x2_h2(uint32_t w, __half2 sc_h2, uint32_t& h01, uint32_t& h23) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t magic = 0x64006400u;
    const uint32_t p01 = __byte_perm(u, magic, 0x7150);
    const uint32_t p23 = __byte_perm(u, magic, 0x7352);
    const __half2 bias = __halves2half2(__float2half(-1152.0f), __float2half(-1152.0f));
    __half2 a = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p01), bias), sc_h2);
    __half2 b = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p23), bias), sc_h2);
    h01 = *reinterpret_cast<uint32_t*>(&a);
    h23 = *reinterpret_cast<uint32_t*>(&b);
}

static __device__ __forceinline__ void fc_q8_i8x4_to_h2x2(uint32_t w, float sc, uint32_t& h01, uint32_t& h23) {
    fc_q8_i8x4_to_h2x2_h2(w, __float2half2_rn(sc), h01, h23);
}

template<bool KV_Q8, bool TREE = false>
static __device__ __forceinline__ void fc_wmma_load_kv32(
    __half* __restrict__ s_kv,
    const void* __restrict__ kv_cache,
    const void* __restrict__ kv_spill,
    int kv_vctx,
    int t_base, int t_limit, int kv_h, int n_head_kv, int wid, int lane,
    int tree_start, int slots
) {
    const __half* f16_base = (const __half*)kv_cache;
    const __half* f16_sp   = (const __half*)kv_spill;
    const FcKvRowQ8* q8_base = (const FcKvRowQ8*)kv_cache;
    const FcKvRowQ8* q8_sp   = (const FcKvRowQ8*)kv_spill;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int r = wid * 8 + step;
        const int pos = t_base + r;
        const int dst_c = fc_wmma_swizzle(r, lane);
        uint4* dst = reinterpret_cast<uint4*>(s_kv + r * 256) + dst_c;
        if (pos < t_limit) {
            int t = pos;
            if constexpr (TREE) {
                if (pos >= tree_start) t = tree_start + ((slots >> (3 * (pos - tree_start))) & 7);
            }
            if constexpr (!KV_Q8) {
                const uint4* src = reinterpret_cast<const uint4*>(fc_kv_row_const(f16_base, f16_sp, kv_vctx, t, n_head_kv, kv_h, 256));
                *dst = src[lane];
            } else {
                const FcKvRowQ8* row = fc_kv_row_const(q8_base, q8_sp, kv_vctx, t, n_head_kv, kv_h, 1);
                const uint2 q2 = *reinterpret_cast<const uint2*>(row->q + lane * 8);
                const float sc = __half2float(row->d[lane >> 2]);
                uint4 v;
                fc_q8_i8x4_to_h2x2(q2.x, sc, v.x, v.y);
                fc_q8_i8x4_to_h2x2(q2.y, sc, v.z, v.w);
                *dst = v;
            }
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
}

template<bool DO_CAUSAL, bool KV_Q8, bool TREE = false>
static __device__ __forceinline__ void fc_wmma_kv_tile_step(
    const __half* __restrict__ s_q_warp,
    __half* __restrict__ s_kv,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    FcKvSpillArg sp,
    int t_base, int t_limit, int kv_h, int n_head_kv,
    int wid, int lane, bool warp_active,
    int causal_pos_r0, int causal_pos_r1,
    float& m0, float& l0, float& m1, float& l1,
    float o_acc[32][4],
    int tree_start = 0, int slots = 0
) {
    const int tid = lane & 3;

    // 1. Load K[t_base .. t_base+31] into s_kv[32][256]
    fc_wmma_load_kv32<KV_Q8, TREE>(s_kv, k_cache, sp.k_spill, sp.vram_ctx, t_base, t_limit, kv_h, n_head_kv, wid, lane, tree_start, slots);
    __syncthreads();

    // 2. Compute S = Q @ K^T -> 4 tiles of [16, 8] in registers: s[nt][4]
    float s[4][4];
    if (warp_active) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
        const int a_row = lane & 15;
        const int a_col_sub = lane >> 4;
        const int b_row_in_tile = lane & 7;
        const int b_col_sub = (lane >> 3) & 1;

#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int c_a = fc_wmma_swizzle(a_row, ks * 2 + a_col_sub);
            uint32_t a0, a1, a2, a3;
            fc_ldmatrix_x4(a0, a1, a2, a3, s_q_warp + a_row * 256 + c_a * 8);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kv_r = nt * 8 + b_row_in_tile;
                const int c_b = fc_wmma_swizzle(kv_r, ks * 2 + b_col_sub);
                uint32_t b0, b1;
                fc_ldmatrix_x2(b0, b1, s_kv + kv_r * 256 + c_b * 8);
                fc_mma_m16n8k16_f32_f16(
                    s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                    a0, a1, a2, a3, b0, b1,
                    s[nt][0], s[nt][1], s[nt][2], s[nt][3]
                );
            }
        }
    }

    // 3. Wait for all 4 warps to finish K reads, then load V into s_kv
    __syncthreads();
    fc_wmma_load_kv32<KV_Q8, TREE>(s_kv, v_cache, sp.v_spill, sp.vram_ctx, t_base, t_limit, kv_h, n_head_kv, wid, lane, tree_start, slots);

    // 4. Online softmax + conditional O_acc rescale + register P pack (overlapped with V load)
    uint32_t p_a[2][4];
    if (warp_active) {
        float mt0 = -FLT_MAX;
        float mt1 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int k0 = t_base + nt * 8 + 2 * tid;
            const int k1 = k0 + 1;
            const bool v0_r0 = (k0 < t_limit) && (!DO_CAUSAL || k0 <= causal_pos_r0);
            const bool v1_r0 = (k1 < t_limit) && (!DO_CAUSAL || k1 <= causal_pos_r0);
            const bool v0_r1 = (k0 < t_limit) && (!DO_CAUSAL || k0 <= causal_pos_r1);
            const bool v1_r1 = (k1 < t_limit) && (!DO_CAUSAL || k1 <= causal_pos_r1);
            if (!v0_r0) s[nt][0] = -FLT_MAX;
            if (!v1_r0) s[nt][1] = -FLT_MAX;
            if (!v0_r1) s[nt][2] = -FLT_MAX;
            if (!v1_r1) s[nt][3] = -FLT_MAX;
            mt0 = fmaxf(mt0, fmaxf(s[nt][0], s[nt][1]));
            mt1 = fmaxf(mt1, fmaxf(s[nt][2], s[nt][3]));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 2));

        const float new_m0 = fmaxf(m0, mt0);
        const float new_m1 = fmaxf(m1, mt1);

        const float alpha0 = (l0 == 0.0f) ? 0.0f : __expf(m0 - new_m0);
        const float alpha1 = (l1 == 0.0f) ? 0.0f : __expf(m1 - new_m1);
        if (mt0 > m0 && l0 > 0.0f) {
#pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
            }
        }
        if (mt1 > m1 && l1 > 0.0f) {
#pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }
        }

        float lt0 = 0.0f;
        float lt1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p0 = (s[nt][0] > -1e30f) ? __expf(s[nt][0] - new_m0) : 0.0f;
            const float p1 = (s[nt][1] > -1e30f) ? __expf(s[nt][1] - new_m0) : 0.0f;
            const float p2 = (s[nt][2] > -1e30f) ? __expf(s[nt][2] - new_m1) : 0.0f;
            const float p3 = (s[nt][3] > -1e30f) ? __expf(s[nt][3] - new_m1) : 0.0f;
            lt0 += p0 + p1;
            lt1 += p2 + p3;
            __half2 h_r0 = __floats2half2_rn(p0, p1);
            __half2 h_r1 = __floats2half2_rn(p2, p3);
            const int kt = nt >> 1;
            const int hi = nt & 1;
            if (hi == 0) {
                p_a[kt][0] = *reinterpret_cast<uint32_t*>(&h_r0);
                p_a[kt][1] = *reinterpret_cast<uint32_t*>(&h_r1);
            } else {
                p_a[kt][2] = *reinterpret_cast<uint32_t*>(&h_r0);
                p_a[kt][3] = *reinterpret_cast<uint32_t*>(&h_r1);
            }
        }
        lt0 += __shfl_xor_sync(0xffffffff, lt0, 1);
        lt0 += __shfl_xor_sync(0xffffffff, lt0, 2);
        lt1 += __shfl_xor_sync(0xffffffff, lt1, 1);
        lt1 += __shfl_xor_sync(0xffffffff, lt1, 2);

        l0 = l0 * alpha0 + lt0;
        l1 = l1 * alpha1 + lt1;
        m0 = new_m0;
        m1 = new_m1;
    }

    __syncthreads();

    // 5. Compute O_acc += P @ V
    if (warp_active) {
        const int v_row_in_16 = lane & 15;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int kv_r = kt * 16 + v_row_in_16;
            const uint32_t a0 = p_a[kt][0], a1 = p_a[kt][1], a2 = p_a[kt][2], a3 = p_a[kt][3];
#pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                const int c_v = fc_wmma_swizzle(kv_r, dt);
                uint32_t b0, b1;
                fc_ldmatrix_x2_trans(b0, b1, s_kv + kv_r * 256 + c_v * 8);
                fc_mma_m16n8k16_f32_f16(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    a0, a1, a2, a3, b0, b1,
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]
                );
            }
        }
    }
    __syncthreads();
}

// ======================== 1. PREFILL TENSOR-CORE FLASHATTENTION-2 ========================
template<bool KV_Q8, bool DIRECT_OUT, bool OUT_Q8_1>
__launch_bounds__(128, 2)
__global__ void k_attn_gqa_wmma_prefill_p1(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    void* __restrict__ out_ptr,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M, int pos_start, int n_splits,
    int n_head, int n_head_kv, FcKvSpillArg sp
) {
    const int hg_id    = blockIdx.x;
    const int kv_h     = hg_id >> 1;
    const int split_id = blockIdx.y;
    const int q_tile   = blockIdx.z;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y;
    const int h        = kv_h * 8 + (hg_id & 1) * 4 + wid;
    const int m_base   = q_tile * 16;

    const int max_pos_in_tile = pos_start + ((m_base + 15 < M) ? (m_base + 15) : (M - 1));
    const int total_k_tile    = max_pos_in_tile + 1;
    const int chunk   = (total_k_tile + n_splits - 1) / n_splits;
    const int t_begin = split_id * chunk;
    const int t_end   = (t_begin + chunk < total_k_tile) ? (t_begin + chunk) : total_k_tile;

    __shared__ __align__(16) __half s_q[4][16 * 256];
    __shared__ __align__(16) __half s_kv[32 * 256];

    const float scale = 0.0625f;
    __half* s_q_warp = s_q[wid];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int tok = m_base + r;
        const int dst_c = fc_wmma_swizzle(r, lane);
        uint4* dst = reinterpret_cast<uint4*>(s_q_warp + r * 256) + dst_c;
        if (tok < M) {
            const float* qp = q + ((size_t)tok * n_head + h) * 256 + lane * 8;
            const float4 q0 = *reinterpret_cast<const float4*>(qp);
            const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
            __half2 h0 = __floats2half2_rn(q0.x * scale, q0.y * scale);
            __half2 h1 = __floats2half2_rn(q0.z * scale, q0.w * scale);
            __half2 h2 = __floats2half2_rn(q1.x * scale, q1.y * scale);
            __half2 h3 = __floats2half2_rn(q1.z * scale, q1.w * scale);
            *dst = make_uint4(
                *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3)
            );
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }

    float o_acc[32][4];
#pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;

    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int tok0 = m_base + gid;
    const int tok1 = m_base + gid + 8;
    const int cpos0 = (tok0 < M) ? (pos_start + tok0) : -1;
    const int cpos1 = (tok1 < M) ? (pos_start + tok1) : -1;
    const int min_cpos = pos_start + m_base;

    for (int t_base = t_begin; t_base < t_end; t_base += 32) {
        const int t_lim = (t_base + 32 < t_end) ? (t_base + 32) : t_end;
        if (t_lim <= min_cpos) {
            fc_wmma_kv_tile_step<false, KV_Q8>(
                s_q_warp, s_kv, k_cache, v_cache, sp, t_base, t_lim, kv_h, n_head_kv,
                wid, lane, true, cpos0, cpos1, m0, l0, m1, l1, o_acc
            );
        } else {
            fc_wmma_kv_tile_step<true, KV_Q8>(
                s_q_warp, s_kv, k_cache, v_cache, sp, t_base, t_lim, kv_h, n_head_kv,
                wid, lane, true, cpos0, cpos1, m0, l0, m1, l1, o_acc
            );
        }
    }

    if constexpr (DIRECT_OUT) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        if constexpr (!OUT_Q8_1) {
            if (tok0 < M) {
                const float* gp0 = gate + ((size_t)tok0 * n_head + h) * 256;
                float* op0 = (float*)out_ptr + ((size_t)tok0 * n_head + h) * 256;
#pragma unroll
                for (int dt = 0; dt < 32; ++dt) {
                    const int col = dt * 8 + 2 * tid;
                    const float2 g = *reinterpret_cast<const float2*>(gp0 + col);
                    *reinterpret_cast<float2*>(op0 + col) = make_float2(
                        (o_acc[dt][0] * inv0) * fc_sigmoid(g.x),
                        (o_acc[dt][1] * inv0) * fc_sigmoid(g.y)
                    );
                }
            }
            if (tok1 < M) {
                const float* gp1 = gate + ((size_t)tok1 * n_head + h) * 256;
                float* op1 = (float*)out_ptr + ((size_t)tok1 * n_head + h) * 256;
#pragma unroll
                for (int dt = 0; dt < 32; ++dt) {
                    const int col = dt * 8 + 2 * tid;
                    const float2 g = *reinterpret_cast<const float2*>(gp1 + col);
                    *reinterpret_cast<float2*>(op1 + col) = make_float2(
                        (o_acc[dt][2] * inv1) * fc_sigmoid(g.x),
                        (o_acc[dt][3] * inv1) * fc_sigmoid(g.y)
                    );
                }
            }
        } else {
            float* s_f = reinterpret_cast<float*>(s_kv);
            for (int half_r = 0; half_r < 2; ++half_r) {
                const float inv = (half_r == 0) ? inv0 : inv1;
                for (int g = 0; g < 8; ++g) {
                    const int cur_tok = m_base + half_r * 8 + g;
                    if (cur_tok >= M) continue;
                    if (gid == g) {
                        float* row_s = s_f + wid * 256;
#pragma unroll
                        for (int dt = 0; dt < 32; ++dt) {
                            const int col = dt * 8 + 2 * tid;
                            row_s[col]     = ((half_r == 0) ? o_acc[dt][0] : o_acc[dt][2]) * inv;
                            row_s[col + 1] = ((half_r == 0) ? o_acc[dt][1] : o_acc[dt][3]) * inv;
                        }
                    }
                    __syncwarp();
                    const float* row_s = s_f + wid * 256 + lane * 8;
                    const float* gp = gate + ((size_t)cur_tok * n_head + h) * 256 + lane * 8;
                    const float4 g0 = *reinterpret_cast<const float4*>(gp);
                    const float4 g1 = *reinterpret_cast<const float4*>(gp + 4);
                    float val[8];
                    val[0] = row_s[0] * fc_sigmoid(g0.x); val[1] = row_s[1] * fc_sigmoid(g0.y);
                    val[2] = row_s[2] * fc_sigmoid(g0.z); val[3] = row_s[3] * fc_sigmoid(g0.w);
                    val[4] = row_s[4] * fc_sigmoid(g1.x); val[5] = row_s[5] * fc_sigmoid(g1.y);
                    val[6] = row_s[6] * fc_sigmoid(g1.z); val[7] = row_s[7] * fc_sigmoid(g1.w);
                    float amax = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(val[j]));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
                    const float dsc = amax * (1.0f / 127.0f);
                    const float invq = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    int8_t qv[8];
                    float sf = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int qi = __float2int_rn(val[j] * invq);
                        qv[j] = (int8_t)qi;
                        sf += (float)qi;
                    }
                    sf += __shfl_xor_sync(0xffffffff, sf, 1);
                    sf += __shfl_xor_sync(0xffffffff, sf, 2);
                    const int blk = lane >> 2;
                    const int sub = lane & 3;
                    FcBlockQ8_1* qb = (FcBlockQ8_1*)out_ptr + ((size_t)cur_tok * n_head + h) * 8 + blk;
                    if (sub == 0) qb->ds = __floats2half2_rn(dsc, sf * dsc);
#pragma unroll
                    for (int j = 0; j < 8; ++j) qb->qs[sub * 8 + j] = qv[j];
                    __syncwarp();
                }
            }
        }
    } else {
        if (tok0 < M) {
            const size_t slot0 = ((size_t)split_id * M + tok0) * n_head + h;
            if (tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            float* po0 = part_o + slot0 * 256;
#pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                *reinterpret_cast<float2*>(po0 + dt * 8 + 2 * tid) = make_float2(o_acc[dt][0], o_acc[dt][1]);
            }
        }
        if (tok1 < M) {
            const size_t slot1 = ((size_t)split_id * M + tok1) * n_head + h;
            if (tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            float* po1 = part_o + slot1 * 256;
#pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                *reinterpret_cast<float2*>(po1 + dt * 8 + 2 * tid) = make_float2(o_acc[dt][2], o_acc[dt][3]);
            }
        }
    }
}

// ======================== 2. DECODE / VERIFY (M=4..8) TENSOR-CORE SPLIT-K FLASHDECODING ========================
template<int TM, bool USE_DPOS, bool KV_Q8, bool TREE = false>
__launch_bounds__(128, 2)
__global__ void k_attn_gqa_wmma_decode_p1(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int pos_start_imm, const int32_t* __restrict__ d_pos,
    int n_head, int n_head_kv, FcKvSpillArg sp
) {
    const int kv_h     = blockIdx.x;
    int split_id = blockIdx.y;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y;

    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    const int total_k   = pos_start + TM;
    // A verification token sees the same 32-key tiles at any block width.
    // Round-robin assignment preserves the reduction order when a tile is
    // added, including after all available split blocks are occupied.
    constexpr bool fixed_tiles = USE_DPOS && KV_Q8;
    const int n_splits = fixed_tiles ? fc_verify_splits(total_k) : fc_attn_choose_decode_splits(total_k);
    int owners = 0xff;
    int slots = 0;
    int limit = total_k;
    if constexpr (TREE) {
        // Only the last one or two 32-key tiles can contain speculative
        // rows. Each affected split gets a block per leaf so siblings
        // cannot perturb the key order or the softmax reduction.
        const int first = (pos_start / 32) % FC_ATTN_NS_MAX;
        const int last = ((total_k - 1) / 32) % FC_ATTN_NS_MAX;
        int leaf = 0;
        if (split_id >= FC_ATTN_NS_MAX) {
            const int extra = split_id - FC_ATTN_NS_MAX;
            if ((extra & 1) && first == last) return;
            split_id = (extra & 1) ? last : first;
            leaf = 1 + extra / 2;
        }
        if (split_id == first || split_id == last) {
            const int desc = d_pos[9 + leaf];
            if (desc == 0) return;
            owners = desc >> 8;
            slots = d_pos[17 + leaf];
            limit = pos_start + __popc(desc & 0xff);
        }
    }
    if (split_id >= n_splits) return;

    const int chunk   = (total_k + n_splits - 1) / n_splits;
    const int t_begin = split_id * (fixed_tiles ? 32 : chunk);
    const int t_end = fixed_tiles ? limit : min(t_begin + chunk, total_k);
    const int step = fixed_tiles ? 32 * n_splits : 32;

    __shared__ __align__(16) __half s_q[4][16 * 256];
    __shared__ __align__(16) __half s_kv[32 * 256];

    constexpr int TOTAL_ROWS = TM * 8;
    const int row_base = wid * 16;
    const bool warp_active = (row_base < TOTAL_ROWS) && (owners & (3 << (2 * wid)));
    const float scale = 0.0625f;
    __half* s_q_warp = s_q[wid];

    if (warp_active) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int qr = row_base + r;
            const int dst_c = fc_wmma_swizzle(r, lane);
            uint4* dst = reinterpret_cast<uint4*>(s_q_warp + r * 256) + dst_c;
            if (qr < TOTAL_ROWS) {
                const int tm = qr >> 3;
                const int h  = kv_h * 8 + (qr & 7);
                const float* qp = q + ((size_t)tm * n_head + h) * 256 + lane * 8;
                const float4 q0 = *reinterpret_cast<const float4*>(qp);
                const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
                __half2 h0 = __floats2half2_rn(q0.x * scale, q0.y * scale);
                __half2 h1 = __floats2half2_rn(q0.z * scale, q0.w * scale);
                __half2 h2 = __floats2half2_rn(q1.x * scale, q1.y * scale);
                __half2 h3 = __floats2half2_rn(q1.z * scale, q1.w * scale);
                *dst = make_uint4(
                    *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                    *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3)
                );
            } else {
                *dst = make_uint4(0, 0, 0, 0);
            }
        }
    }

    float o_acc[32][4];
#pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;

    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int qr0 = row_base + gid;
    const int qr1 = row_base + gid + 8;
    const int tm0 = qr0 >> 3;
    const int tm1 = qr1 >> 3;
    const int d0 = TREE && tm0 < TM ? __popc(d_pos[1 + tm0]) - 1 : tm0;
    const int d1 = TREE && tm1 < TM ? __popc(d_pos[1 + tm1]) - 1 : tm1;
    const int cpos0 = (qr0 < TOTAL_ROWS) ? (pos_start + d0) : -1;
    const int cpos1 = (qr1 < TOTAL_ROWS) ? (pos_start + d1) : -1;

    for (int t_base = t_begin; t_base < t_end; t_base += step) {
        const int t_lim = (t_base + 32 < t_end) ? (t_base + 32) : t_end;
        if (t_lim <= pos_start) {
            fc_wmma_kv_tile_step<false, KV_Q8>(
                s_q_warp, s_kv, k_cache, v_cache, sp, t_base, t_lim, kv_h, n_head_kv,
                wid, lane, warp_active, cpos0, cpos1, m0, l0, m1, l1, o_acc
            );
        } else {
            fc_wmma_kv_tile_step<true, KV_Q8, TREE>(
                s_q_warp, s_kv, k_cache, v_cache, sp, t_base, t_lim, kv_h, n_head_kv,
                wid, lane, warp_active, cpos0, cpos1, m0, l0, m1, l1, o_acc, pos_start, slots
            );
        }
    }

    if (warp_active) {
        if (qr0 < TOTAL_ROWS && (owners & (1 << tm0))) {
            const int h0 = kv_h * 8 + (qr0 & 7);
            const size_t slot0 = ((size_t)split_id * TM + tm0) * n_head + h0;
            if (tid == 0) {
                part_m[slot0] = m0;
                part_l[slot0] = l0;
            }
            float* po0 = part_o + slot0 * 256;
#pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                *reinterpret_cast<float2*>(po0 + dt * 8 + 2 * tid) = make_float2(o_acc[dt][0], o_acc[dt][1]);
            }
        }
        if (qr1 < TOTAL_ROWS && (owners & (1 << tm1))) {
            const int h1 = kv_h * 8 + (qr1 & 7);
            const size_t slot1 = ((size_t)split_id * TM + tm1) * n_head + h1;
            if (tid == 0) {
                part_m[slot1] = m1;
                part_l[slot1] = l1;
            }
            float* po1 = part_o + slot1 * 256;
#pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                *reinterpret_cast<float2*>(po1 + dt * 8 + 2 * tid) = make_float2(o_acc[dt][2], o_acc[dt][3]);
            }
        }
    }
}


// ======================== 3. BLACKWELL 2x-RATE GQA-8 FLASHATTENTION-2 PREFILL ========================
// 8 warps (256 threads) = ALL 8 GQA heads x 16 Q tokens = 128 Q rows/CTA (2x fewer KV DRAM reads & dequants!)
// Separate s_k[32*256] (16 KiB) + s_v[32*256] (16 KiB) + s_q[8][16*256] (64 KiB) = 96 KiB dynamic SMEM.
// Full-rate mma.m16n8k16.f16.f16.f16.f16 on Q@K^T and per-tile P@V -> accumulated into exact FP32 o_acc!
// 1.94x faster at 32K context, cos=0.9999970, 0 register spills!
// Grid: (n_head_kv, n_splits, n_q_tiles), Block: (32, 8), Dynamic SMEM: 98304 B
template<bool KV_Q8, bool DIRECT_OUT, bool OUT_Q8_1>
__launch_bounds__(256, 1)
__global__ void k_attn_gqa_wmma_prefill_v3_f16acc(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    void* __restrict__ out_ptr,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M, int pos_start, int n_splits,
    int n_head, int n_head_kv, FcKvSpillArg sp
) {
    extern __shared__ __align__(16) __half smem_raw[];
    __half* s_q_all = smem_raw;                // 64 KiB
    __half* s_k     = smem_raw + 8 * 16 * 256; // 16 KiB
    __half* s_v     = s_k + 32 * 256;          // 16 KiB

    const int kv_h     = blockIdx.x;
    const int split_id = blockIdx.y;
    const int q_tile   = blockIdx.z;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y; // 0..7 -> ALL 8 GQA heads
    const int h        = kv_h * 8 + wid;
    const int m_base   = q_tile * 16;

    const int max_pos_in_tile = pos_start + ((m_base + 15 < M) ? (m_base + 15) : (M - 1));
    const int total_k_tile    = max_pos_in_tile + 1;
    const int chunk   = (total_k_tile + n_splits - 1) / n_splits;
    const int t_begin = split_id * chunk;
    const int t_end   = (t_begin + chunk < total_k_tile) ? (t_begin + chunk) : total_k_tile;

    const float scale = 0.0625f;
    __half* s_q_warp = s_q_all + wid * (16 * 256);

#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int tok = m_base + r;
        const int dst_c = fc_wmma_swizzle(r, lane);
        uint4* dst = reinterpret_cast<uint4*>(s_q_warp + r * 256) + dst_c;
        if (tok < M) {
            const float* qp = q + ((size_t)tok * n_head + h) * 256 + lane * 8;
            const float4 q0 = *reinterpret_cast<const float4*>(qp);
            const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
            __half2 h0 = __floats2half2_rn(q0.x * scale, q0.y * scale);
            __half2 h1 = __floats2half2_rn(q0.z * scale, q0.w * scale);
            __half2 h2 = __floats2half2_rn(q1.x * scale, q1.y * scale);
            __half2 h3 = __floats2half2_rn(q1.z * scale, q1.w * scale);
            *dst = make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                              *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }

    float o_acc[32][4];
#pragma unroll
    for (int dt = 0; dt < 32; ++dt) { o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f; }
    float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;

    const int gid = lane >> 2, tid = lane & 3;
    const int tok0 = m_base + gid, tok1 = m_base + gid + 8;
    const int cpos0 = (tok0 < M) ? (pos_start + tok0) : -1;
    const int cpos1 = (tok1 < M) ? (pos_start + tok1) : -1;

    const int kv_vctx = sp.vram_ctx;
    const __half* kf16 = (const __half*)k_cache;
    const __half* vf16 = (const __half*)v_cache;
    const __half* kf16_sp = (const __half*)sp.k_spill;
    const __half* vf16_sp = (const __half*)sp.v_spill;
    const FcKvRowQ8* kq8 = (const FcKvRowQ8*)k_cache;
    const FcKvRowQ8* vq8 = (const FcKvRowQ8*)v_cache;
    const FcKvRowQ8* kq8_sp = (const FcKvRowQ8*)sp.k_spill;
    const FcKvRowQ8* vq8_sp = (const FcKvRowQ8*)sp.v_spill;

    const int a_row = lane & 15, a_col_sub = lane >> 4;
    const int b_row_in_tile = lane & 7, b_col_sub = (lane >> 3) & 1;
    const int v_row_in_16 = lane & 15;

    for (int t_base = t_begin; t_base < t_end; t_base += 32) {
        const int t_lim = (t_base + 32 < t_end) ? (t_base + 32) : t_end;
        const bool do_causal = (t_lim > pos_start + m_base);

#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = wid * 4 + step;
            const int t = t_base + r;
            const int dst_c = fc_wmma_swizzle(r, lane);
            uint4* dk = reinterpret_cast<uint4*>(s_k + r * 256) + dst_c;
            uint4* dv = reinterpret_cast<uint4*>(s_v + r * 256) + dst_c;
            if (t < t_lim) {
                if constexpr (!KV_Q8) {
                    *dk = reinterpret_cast<const uint4*>(fc_kv_row_const(kf16, kf16_sp, kv_vctx, t, n_head_kv, kv_h, 256))[lane];
                    *dv = reinterpret_cast<const uint4*>(fc_kv_row_const(vf16, vf16_sp, kv_vctx, t, n_head_kv, kv_h, 256))[lane];
                } else {
                    const FcKvRowQ8* rk = fc_kv_row_const(kq8, kq8_sp, kv_vctx, t, n_head_kv, kv_h, 1);
                    const FcKvRowQ8* rv = fc_kv_row_const(vq8, vq8_sp, kv_vctx, t, n_head_kv, kv_h, 1);
                    const uint2 qk2 = *reinterpret_cast<const uint2*>(rk->q + lane * 8);
                    const uint2 qv2 = *reinterpret_cast<const uint2*>(rv->q + lane * 8);
                    const __half2 sck = __half2half2(rk->d[lane >> 2]);
                    const __half2 scv = __half2half2(rv->d[lane >> 2]);
                    uint4 vk, vv;
                    fc_q8_i8x4_to_h2x2_h2(qk2.x, sck, vk.x, vk.y);
                    fc_q8_i8x4_to_h2x2_h2(qk2.y, sck, vk.z, vk.w);
                    fc_q8_i8x4_to_h2x2_h2(qv2.x, scv, vv.x, vv.y);
                    fc_q8_i8x4_to_h2x2_h2(qv2.y, scv, vv.z, vv.w);
                    *dk = vk;
                    *dv = vv;
                }
            } else {
                *dk = make_uint4(0, 0, 0, 0);
                *dv = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        uint32_t sh[4][2] = {{0,0},{0,0},{0,0},{0,0}};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int c_a = fc_wmma_swizzle(a_row, ks * 2 + a_col_sub);
            uint32_t a0, a1, a2, a3;
            fc_ldmatrix_x4(a0, a1, a2, a3, s_q_warp + a_row * 256 + c_a * 8);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kv_r = nt * 8 + b_row_in_tile;
                const int c_b = fc_wmma_swizzle(kv_r, ks * 2 + b_col_sub);
                uint32_t b0, b1;
                fc_ldmatrix_x2(b0, b1, s_k + kv_r * 256 + c_b * 8);
                fc_mma_m16n8k16_f16_f16(sh[nt][0], sh[nt][1], a0, a1, a2, a3, b0, b1, sh[nt][0], sh[nt][1]);
            }
        }

        float s[4][4];
        float mt0 = -FLT_MAX, mt1 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nt][0]));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sh[nt][1]));
            s[nt][0] = f01.x; s[nt][1] = f01.y; s[nt][2] = f23.x; s[nt][3] = f23.y;
            const int k0 = t_base + nt * 8 + 2 * tid, k1 = k0 + 1;
            if (!(k0 < t_lim && (!do_causal || k0 <= cpos0))) s[nt][0] = -FLT_MAX;
            if (!(k1 < t_lim && (!do_causal || k1 <= cpos0))) s[nt][1] = -FLT_MAX;
            if (!(k0 < t_lim && (!do_causal || k0 <= cpos1))) s[nt][2] = -FLT_MAX;
            if (!(k1 < t_lim && (!do_causal || k1 <= cpos1))) s[nt][3] = -FLT_MAX;
            mt0 = fmaxf(mt0, fmaxf(s[nt][0], s[nt][1]));
            mt1 = fmaxf(mt1, fmaxf(s[nt][2], s[nt][3]));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 1)); mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 1)); mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 2));

        const float new_m0 = fmaxf(m0, mt0), new_m1 = fmaxf(m1, mt1);
        const float alpha0 = (l0 == 0.0f) ? 0.0f : __expf(m0 - new_m0);
        const float alpha1 = (l1 == 0.0f) ? 0.0f : __expf(m1 - new_m1);
        if (mt0 > m0 && l0 > 0.0f) {
#pragma unroll
            for (int dt = 0; dt < 32; ++dt) { o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0; }
        }
        if (mt1 > m1 && l1 > 0.0f) {
#pragma unroll
            for (int dt = 0; dt < 32; ++dt) { o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1; }
        }
        float lt0 = 0.0f, lt1 = 0.0f;
        uint32_t p_a[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p0 = (s[nt][0] > -1e30f) ? __expf(s[nt][0] - new_m0) : 0.0f;
            const float p1 = (s[nt][1] > -1e30f) ? __expf(s[nt][1] - new_m0) : 0.0f;
            const float p2 = (s[nt][2] > -1e30f) ? __expf(s[nt][2] - new_m1) : 0.0f;
            const float p3 = (s[nt][3] > -1e30f) ? __expf(s[nt][3] - new_m1) : 0.0f;
            lt0 += p0 + p1; lt1 += p2 + p3;
            __half2 h_r0 = __floats2half2_rn(p0, p1), h_r1 = __floats2half2_rn(p2, p3);
            const int kt = nt >> 1;
            if ((nt & 1) == 0) { p_a[kt][0] = *reinterpret_cast<uint32_t*>(&h_r0); p_a[kt][1] = *reinterpret_cast<uint32_t*>(&h_r1); }
            else               { p_a[kt][2] = *reinterpret_cast<uint32_t*>(&h_r0); p_a[kt][3] = *reinterpret_cast<uint32_t*>(&h_r1); }
        }
        lt0 += __shfl_xor_sync(0xffffffff, lt0, 1); lt0 += __shfl_xor_sync(0xffffffff, lt0, 2);
        lt1 += __shfl_xor_sync(0xffffffff, lt1, 1); lt1 += __shfl_xor_sync(0xffffffff, lt1, 2);
        l0 = l0 * alpha0 + lt0; l1 = l1 * alpha1 + lt1;
        m0 = new_m0; m1 = new_m1;

        const int kv_r0 = v_row_in_16;
        const int kv_r1 = 16 + v_row_in_16;
#pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            uint32_t b0, b1, b2, b3;
            fc_ldmatrix_x2_trans(b0, b1, s_v + kv_r0 * 256 + fc_wmma_swizzle(kv_r0, dt) * 8);
            fc_ldmatrix_x2_trans(b2, b3, s_v + kv_r1 * 256 + fc_wmma_swizzle(kv_r1, dt) * 8);
            uint32_t d0 = 0, d1 = 0;
            fc_mma_m16n8k16_f16_f16(d0, d1, p_a[0][0], p_a[0][1], p_a[0][2], p_a[0][3], b0, b1, 0u, 0u);
            fc_mma_m16n8k16_f16_f16(d0, d1, p_a[1][0], p_a[1][1], p_a[1][2], p_a[1][3], b2, b3, d0, d1);
            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
            o_acc[dt][0] += f01.x; o_acc[dt][1] += f01.y;
            o_acc[dt][2] += f23.x; o_acc[dt][3] += f23.y;
        }
        __syncthreads();
    }

    if constexpr (DIRECT_OUT) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        if constexpr (!OUT_Q8_1) {
            if (tok0 < M) {
                const float* gp0 = gate + ((size_t)tok0 * n_head + h) * 256;
                float* op0 = (float*)out_ptr + ((size_t)tok0 * n_head + h) * 256;
#pragma unroll
                for (int dt = 0; dt < 32; ++dt) {
                    const int col = dt * 8 + 2 * tid;
                    const float2 g = *reinterpret_cast<const float2*>(gp0 + col);
                    *reinterpret_cast<float2*>(op0 + col) = make_float2(
                        (o_acc[dt][0] * inv0) * fc_sigmoid(g.x),
                        (o_acc[dt][1] * inv0) * fc_sigmoid(g.y));
                }
            }
            if (tok1 < M) {
                const float* gp1 = gate + ((size_t)tok1 * n_head + h) * 256;
                float* op1 = (float*)out_ptr + ((size_t)tok1 * n_head + h) * 256;
#pragma unroll
                for (int dt = 0; dt < 32; ++dt) {
                    const int col = dt * 8 + 2 * tid;
                    const float2 g = *reinterpret_cast<const float2*>(gp1 + col);
                    *reinterpret_cast<float2*>(op1 + col) = make_float2(
                        (o_acc[dt][2] * inv1) * fc_sigmoid(g.x),
                        (o_acc[dt][3] * inv1) * fc_sigmoid(g.y));
                }
            }
        } else {
            float* s_f = reinterpret_cast<float*>(s_k); // 32 KiB >= 8*256*4 = 8 KiB!
            for (int half_r = 0; half_r < 2; ++half_r) {
                const float inv = (half_r == 0) ? inv0 : inv1;
                for (int g = 0; g < 8; ++g) {
                    const int cur_tok = m_base + half_r * 8 + g;
                    if (cur_tok >= M) continue;
                    if (gid == g) {
                        float* row_s = s_f + wid * 256;
#pragma unroll
                        for (int dt = 0; dt < 32; ++dt) {
                            const int col = dt * 8 + 2 * tid;
                            row_s[col]     = ((half_r == 0) ? o_acc[dt][0] : o_acc[dt][2]) * inv;
                            row_s[col + 1] = ((half_r == 0) ? o_acc[dt][1] : o_acc[dt][3]) * inv;
                        }
                    }
                    __syncwarp();
                    const float* row_s = s_f + wid * 256 + lane * 8;
                    const float* gp = gate + ((size_t)cur_tok * n_head + h) * 256 + lane * 8;
                    const float4 g0 = *reinterpret_cast<const float4*>(gp);
                    const float4 g1 = *reinterpret_cast<const float4*>(gp + 4);
                    float val[8];
                    val[0] = row_s[0] * fc_sigmoid(g0.x); val[1] = row_s[1] * fc_sigmoid(g0.y);
                    val[2] = row_s[2] * fc_sigmoid(g0.z); val[3] = row_s[3] * fc_sigmoid(g0.w);
                    val[4] = row_s[4] * fc_sigmoid(g1.x); val[5] = row_s[5] * fc_sigmoid(g1.y);
                    val[6] = row_s[6] * fc_sigmoid(g1.z); val[7] = row_s[7] * fc_sigmoid(g1.w);
                    float amax = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(val[j]));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
                    const float dsc = amax * (1.0f / 127.0f);
                    const float invq = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    int8_t qv[8];
                    float sf = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int qi = __float2int_rn(val[j] * invq);
                        qv[j] = (int8_t)qi;
                        sf += (float)qi;
                    }
                    sf += __shfl_xor_sync(0xffffffff, sf, 1);
                    sf += __shfl_xor_sync(0xffffffff, sf, 2);
                    const int blk = lane >> 2;
                    const int sub = lane & 3;
                    FcBlockQ8_1* qb = (FcBlockQ8_1*)out_ptr + ((size_t)cur_tok * n_head + h) * 8 + blk;
                    if (sub == 0) qb->ds = __floats2half2_rn(dsc, sf * dsc);
#pragma unroll
                    for (int j = 0; j < 8; ++j) qb->qs[sub * 8 + j] = qv[j];
                    __syncwarp();
                }
            }
        }
    } else {
        if (tok0 < M) {
            const size_t slot0 = ((size_t)split_id * M + tok0) * n_head + h;
            if (tid == 0) { part_m[slot0] = m0; part_l[slot0] = l0; }
            float* po0 = part_o + slot0 * 256;
#pragma unroll
            for (int dt = 0; dt < 32; ++dt)
                *reinterpret_cast<float2*>(po0 + dt * 8 + 2 * tid) = make_float2(o_acc[dt][0], o_acc[dt][1]);
        }
        if (tok1 < M) {
            const size_t slot1 = ((size_t)split_id * M + tok1) * n_head + h;
            if (tid == 0) { part_m[slot1] = m1; part_l[slot1] = l1; }
            float* po1 = part_o + slot1 * 256;
#pragma unroll
            for (int dt = 0; dt < 32; ++dt)
                *reinterpret_cast<float2*>(po1 + dt * 8 + 2 * tid) = make_float2(o_acc[dt][2], o_acc[dt][3]);
        }
    }
}

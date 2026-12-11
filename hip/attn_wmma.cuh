#pragma once
// Native RDNA 3.5 (gfx1151) Wave32 ZERO-SPILL WMMA-F16 FlashAttention-2
// for Decode/Verify (M=2..8, static HIP Graph safe) & Prefill (M>=16, 128 queries/KV read).

#include <float.h>
#include <stdint.h>

typedef _Float16 fc_f16x16 __attribute__((ext_vector_type(16)));
typedef _Float16 fc_f16x8  __attribute__((ext_vector_type(8)));
typedef float    fc_f32x8  __attribute__((ext_vector_type(8)));

#if defined(__gfx1200__) || defined(__gfx1201__)
#define FC_ATTN_WMMA_GFX12 1
#define FC_ATTN_WMMA_C_ROW(k, half) (((half) << 3) + (k))
#else
#define FC_ATTN_WMMA_GFX12 0
#define FC_ATTN_WMMA_C_ROW(k, half) (((k) << 1) + (half))
#endif

static _Float16* g_attn_q_f16[8] = { nullptr };

extern "C" void fc_init_attn_wmma_scratch_dev(int dev) {
    if (!g_attn_q_f16[dev]) {
        cudaSetDevice(dev);
        cudaMalloc(&g_attn_q_f16[dev], (size_t)1024 * 16 * 256 * sizeof(_Float16));
    }
}

__global__ void k_attn_pack_q_f16(
    const float* __restrict__ q_f32,    // [M, 16, 256]
    _Float16* __restrict__ q_f16_pack,  // [2, M, 8, 256]
    int M
) {
    const int row = blockIdx.x;
    const int tok = row >> 4;
    const int h   = row & 15;
    const int kvh = h >> 3;
    const int g   = h & 7;
    const int tid = threadIdx.x;
    const float* src = q_f32 + (size_t)row * 256 + tid * 4;
    _Float16* dst = q_f16_pack + (((size_t)kvh * M + tok) * 8 + g) * 256 + tid * 4;
    const float4 v = *(const float4*)src;
    dst[0] = (_Float16)(v.x * 0.0625f);
    dst[1] = (_Float16)(v.y * 0.0625f);
    dst[2] = (_Float16)(v.z * 0.0625f);
    dst[3] = (_Float16)(v.w * 0.0625f);
}

static __device__ __forceinline__ fc_f16x16 fc_load_f16x16(const _Float16* p) {
    union { uint4 u[2]; fc_f16x16 v; } cvt;
    cvt.u[0] = *(const uint4*)(p);
    cvt.u[1] = *(const uint4*)(p + 8);
    return cvt.v;
}

static __device__ __forceinline__ fc_f16x16 fc_load_f16x16_u4(const _Float16* p) {
    // 4-byte aligned 16 x _Float16 load (for 36-byte / 9-bank zero-conflict s_vt rows!)
    union { uint32_t u[8]; fc_f16x16 v; } cvt;
    const uint32_t* up = (const uint32_t*)p;
#pragma unroll
    for (int i = 0; i < 8; ++i) cvt.u[i] = up[i];
    return cvt.v;
}

static __device__ __forceinline__ fc_f16x8 fc_load_f16x8(const _Float16* p) {
    union { uint4 u; fc_f16x8 v; } cvt;
    cvt.u = *(const uint4*)(p);
    return cvt.v;
}

static __device__ __forceinline__ fc_f16x8 fc_load_f16x8_u4(const _Float16* p) {
    union { uint32_t u[4]; fc_f16x8 v; } cvt;
    const uint32_t* up = (const uint32_t*)p;
#pragma unroll
    for (int i = 0; i < 4; ++i) cvt.u[i] = up[i];
    return cvt.v;
}

static __device__ __forceinline__ void fc_unpack_q8_to_f16x8(
    uint32_t w0, uint32_t w1, float scale, _Float16 dst[8]
) {
    dst[0] = (_Float16)((float)((int8_t)(w0 & 0xFFu)) * scale);
    dst[1] = (_Float16)((float)((int8_t)((w0 >> 8) & 0xFFu)) * scale);
    dst[2] = (_Float16)((float)((int8_t)((w0 >> 16) & 0xFFu)) * scale);
    dst[3] = (_Float16)((float)((int8_t)((w0 >> 24) & 0xFFu)) * scale);
    dst[4] = (_Float16)((float)((int8_t)(w1 & 0xFFu)) * scale);
    dst[5] = (_Float16)((float)((int8_t)((w1 >> 8) & 0xFFu)) * scale);
    dst[6] = (_Float16)((float)((int8_t)((w1 >> 16) & 0xFFu)) * scale);
    dst[7] = (_Float16)((float)((int8_t)((w1 >> 24) & 0xFFu)) * scale);
}

template<bool CHECK_MASK>
static __device__ __forceinline__ void fc_wmma_attn_tile_step(
    const _Float16 s_k[16][256 + 8],
    const _Float16 s_vt[256][18], // stride = 18 halfs = 36 B = 9 banks -> gcd(9,32)=1 -> ZERO bank conflicts!
    const _Float16* __restrict__ q_row_ptr,
    int t_base, int n_valid, int pos_q_limit,
    int r, int half,
    float& m_max, float& l_sum, fc_f32x8 o_acc[16]
) {
    // 1. S^T[16x16] = K[16x256] @ Q[16x256]^T (pipelined unroll-2, 0 spills!)
    fc_f32x8 s_acc = {0,0,0,0,0,0,0,0};
    #pragma unroll 2
    for (int db = 0; db < 16; ++db) {
#if FC_ATTN_WMMA_GFX12
        const fc_f16x8 a_k = fc_load_f16x8(&s_k[r][db * 16 + half * 8]);
        const fc_f16x8 b_q = fc_load_f16x8(q_row_ptr + db * 16 + half * 8);
        s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_k, b_q, s_acc);
#else
        const fc_f16x16 a_k = fc_load_f16x16(&s_k[r][db * 16]);
        const fc_f16x16 b_q = fc_load_f16x16(q_row_ptr + db * 16);
        s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_k, b_q, s_acc);
#endif
    }

    // 2. Mask + Online Softmax ONCE per 16 KV tokens (skip 128-FMA rescale on ~99% of tiles when m_tile <= m_max!)
    float m_loc = -1e30f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int tk = FC_ATTN_WMMA_C_ROW(k, half);
        if (CHECK_MASK) {
            if (tk >= n_valid || (t_base + tk) > pos_q_limit) s_acc[k] = -1e30f;
        }
        m_loc = fmaxf(m_loc, s_acc[k]);
    }
    const float m_tile = fmaxf(m_loc, __shfl_xor(m_loc, 16));
    const bool has_valid = (!CHECK_MASK) || (m_tile > -1e29f);
    // NEVER early-return per-lane before cross-lane v_wmma! Keep EXEC=0xffffffff with b_p=0 for masked lanes.

    float new_max = m_max;
    float alpha = 1.0f;
    if (has_valid) {
        if (l_sum == 0.0f) {
            new_max = m_tile;
            alpha = 0.0f;
        } else if (m_tile > m_max) {
            new_max = m_tile;
            alpha = exp2f((m_max - new_max) * 1.44269504089f);
#pragma unroll
            for (int db = 0; db < 16; ++db) {
#pragma unroll
                for (int k = 0; k < 8; ++k) o_acc[db][k] *= alpha;
            }
        }
    }

    float l_loc = 0.0f;
    union { _Float16 h[8]; uint32_t u[4]; } p_mine, p_other;
    const float neg_m_log2e = -new_max * 1.44269504089f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int tk = FC_ATTN_WMMA_C_ROW(k, half);
        float pv = 0.0f;
        if (has_valid && (!CHECK_MASK || (tk < n_valid && (t_base + tk) <= pos_q_limit))) {
            pv = exp2f(fmaf(s_acc[k], 1.44269504089f, neg_m_log2e));
        }
        l_loc += pv;
        p_mine.h[k] = (_Float16)pv;
    }
    const float l_tile = l_loc + __shfl_xor(l_loc, 16);
    l_sum = l_sum * alpha + l_tile;
    m_max = new_max;

#if FC_ATTN_WMMA_GFX12
    (void)p_other;
    fc_f16x8 b_p;
#pragma unroll
    for (int k = 0; k < 8; ++k) b_p[k] = p_mine.h[k];

    // 3. O^T[256x16] += V^T[256x16] @ P^T[16x16] (RDNA 4 native 8-elem WMMA, zero cross-half shuffle!)
#define FC_WMMA_PV_4(B0) do { \
    const fc_f16x8 a0 = fc_load_f16x8_u4(&s_vt[((B0) + 0) * 16 + r][half * 8]); \
    const fc_f16x8 a1 = fc_load_f16x8_u4(&s_vt[((B0) + 1) * 16 + r][half * 8]); \
    o_acc[(B0) + 0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b_p, o_acc[(B0) + 0]); \
    const fc_f16x8 a2 = fc_load_f16x8_u4(&s_vt[((B0) + 2) * 16 + r][half * 8]); \
    o_acc[(B0) + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b_p, o_acc[(B0) + 1]); \
    const fc_f16x8 a3 = fc_load_f16x8_u4(&s_vt[((B0) + 3) * 16 + r][half * 8]); \
    o_acc[(B0) + 2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2, b_p, o_acc[(B0) + 2]); \
    o_acc[(B0) + 3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3, b_p, o_acc[(B0) + 3]); \
    asm volatile("" ::: "memory"); \
} while (0)
#else
#pragma unroll
    for (int u = 0; u < 4; ++u) p_other.u[u] = __shfl_xor(p_mine.u[u], 16);

    fc_f16x16 b_p;
    if (half == 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) { b_p[2 * k + 0] = p_mine.h[k];  b_p[2 * k + 1] = p_other.h[k]; }
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) { b_p[2 * k + 0] = p_other.h[k]; b_p[2 * k + 1] = p_mine.h[k];  }
    }

    // 3. O^T[256x16] += V^T[256x16] @ P^T[16x16] pipelined in groups of 4 (overlap LDS + WMMA, 0 spills!)
#define FC_WMMA_PV_4(B0) do { \
    const fc_f16x16 a0 = fc_load_f16x16_u4(&s_vt[((B0) + 0) * 16 + r][0]); \
    const fc_f16x16 a1 = fc_load_f16x16_u4(&s_vt[((B0) + 1) * 16 + r][0]); \
    o_acc[(B0) + 0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_p, o_acc[(B0) + 0]); \
    const fc_f16x16 a2 = fc_load_f16x16_u4(&s_vt[((B0) + 2) * 16 + r][0]); \
    o_acc[(B0) + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_p, o_acc[(B0) + 1]); \
    const fc_f16x16 a3 = fc_load_f16x16_u4(&s_vt[((B0) + 3) * 16 + r][0]); \
    o_acc[(B0) + 2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b_p, o_acc[(B0) + 2]); \
    o_acc[(B0) + 3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b_p, o_acc[(B0) + 3]); \
    asm volatile("" ::: "memory"); \
} while (0)
#endif
    FC_WMMA_PV_4(0);
    FC_WMMA_PV_4(4);
    FC_WMMA_PV_4(8);
    FC_WMMA_PV_4(12);
#undef FC_WMMA_PV_4
}

template<int NWARPS, bool USE_DPOS, bool KV_Q8, bool DIRECT_OUT, bool OUT_Q8_1>
__launch_bounds__(32 * NWARPS, 1)
__global__ void k_attn_wmma_flash_p1(
    const _Float16* __restrict__ q_f16_pack,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    void* __restrict__ out_ptr,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M, int pos_start_imm, const int32_t* __restrict__ d_pos,
    int n_splits_override, int n_head, int n_head_kv, FcKvSpillArg sp
) {
    constexpr int BLK_M = NWARPS * 2;
    constexpr int BK = 16;

    const int kv_h     = blockIdx.x;
    const int split_id = blockIdx.y;
    const int q_tile   = blockIdx.z;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y;
    const int r        = lane & 15;
    const int half     = lane >> 4;

    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    const int blk_tok_base = q_tile * BLK_M;
    const int blk_tok_end  = (blk_tok_base + BLK_M < M) ? (blk_tok_base + BLK_M) : M;
    const int tile_max_k   = pos_start + blk_tok_end;

    int n_splits = n_splits_override;
    if (n_splits <= 0) {
        n_splits = fc_attn_choose_decode_splits(pos_start + M);
    }
    if (split_id >= n_splits) return;

    const int chunk   = (tile_max_k + n_splits - 1) / n_splits;
    const int t_begin = split_id * chunk;
    const int t_end   = (t_begin + chunk < tile_max_k) ? (t_begin + chunk) : tile_max_k;

    const int q_tok = blk_tok_base + wid * 2 + (r >> 3);
    const int g     = r & 7;
    const int h     = kv_h * 8 + g;
    const bool q_valid = (q_tok < M);
    const int safe_tok = q_valid ? q_tok : (M - 1);
    const _Float16* q_row_ptr = q_f16_pack + (((size_t)kv_h * M + safe_tok) * 8 + g) * 256;
    const int pos_q_limit = pos_start + safe_tok;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    fc_f32x8 o_acc[16];
#pragma unroll
    for (int db = 0; db < 16; ++db) o_acc[db] = {0,0,0,0,0,0,0,0};

    __shared__ _Float16 s_k[BK][256 + 8]; // 8.25 KiB
    __shared__ _Float16 s_vt[256][18];    // 9.0 KiB (36 B/row = 9 banks -> ZERO bank conflicts!)

    const int kv_vctx = sp.vram_ctx;
    const void* k_spill_raw = sp.k_spill;
    const void* v_spill_raw = sp.v_spill;
    const __half* kc_f16 = (const __half*)k_cache;
    const __half* vc_f16 = (const __half*)v_cache;
    const __half* kc_f16_sp = (const __half*)k_spill_raw;
    const __half* vc_f16_sp = (const __half*)v_spill_raw;
    const FcKvRowQ8* kc_q8 = (const FcKvRowQ8*)k_cache;
    const FcKvRowQ8* vc_q8 = (const FcKvRowQ8*)v_cache;
    const FcKvRowQ8* kc_q8_sp = (const FcKvRowQ8*)k_spill_raw;
    const FcKvRowQ8* vc_q8_sp = (const FcKvRowQ8*)v_spill_raw;

    const int prefix_limit = pos_start + blk_tok_base;
    const int prefix_end   = (t_end < prefix_limit) ? t_end : prefix_limit;
    const int full_end     = t_begin + ((prefix_end > t_begin) ? (((prefix_end - t_begin) / BK) * BK) : 0);

    for (int t_base = t_begin; t_base < full_end; t_base += BK) {
        for (int row = wid; row < BK; row += NWARPS) {
            const int t_load = t_base + row;
            if (!KV_Q8) {
                const uint4* kp = (const uint4*)fc_kv_row_const(kc_f16, kc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                const uint4* vp = (const uint4*)fc_kv_row_const(vc_f16, vc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                *(uint4*)(&s_k[row][lane * 8]) = kp[lane];
                union { uint4 u; _Float16 h[8]; } vv;
                vv.u = vp[lane];
#pragma unroll
                for (int j = 0; j < 8; ++j) s_vt[lane * 8 + j][row] = vv.h[j];
            } else {
                const FcKvRowQ8* kr = fc_kv_row_const(kc_q8, kc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
                const FcKvRowQ8* vr = fc_kv_row_const(vc_q8, vc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
                const uint2 kq2 = *(const uint2*)(kr->q + lane * 8);
                const uint2 vq2 = *(const uint2*)(vr->q + lane * 8);
                const float kd = __half2float(kr->d[lane >> 2]);
                const float vd = __half2float(vr->d[lane >> 2]);
                union { uint4 u; _Float16 h[8]; } ku;
                _Float16 vh[8];
                fc_unpack_q8_to_f16x8(kq2.x, kq2.y, kd, ku.h);
                fc_unpack_q8_to_f16x8(vq2.x, vq2.y, vd, vh);
                *(uint4*)(&s_k[row][lane * 8]) = ku.u;
#pragma unroll
                for (int j = 0; j < 8; ++j) s_vt[lane * 8 + j][row] = vh[j];
            }
        }
        __syncthreads();

        fc_wmma_attn_tile_step<false>(s_k, s_vt, q_row_ptr, t_base, BK, pos_q_limit, r, half, m_max, l_sum, o_acc);
        __syncthreads();
    }

    for (int t_base = full_end; t_base < t_end; t_base += BK) {
        const int n_valid = (t_base + BK <= t_end) ? BK : (t_end - t_base);
        for (int row = wid; row < BK; row += NWARPS) {
            if (row < n_valid) {
                const int t_load = t_base + row;
                if (!KV_Q8) {
                    const uint4* kp = (const uint4*)fc_kv_row_const(kc_f16, kc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                    const uint4* vp = (const uint4*)fc_kv_row_const(vc_f16, vc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                    *(uint4*)(&s_k[row][lane * 8]) = kp[lane];
                    union { uint4 u; _Float16 h[8]; } vv;
                    vv.u = vp[lane];
#pragma unroll
                    for (int j = 0; j < 8; ++j) s_vt[lane * 8 + j][row] = vv.h[j];
                } else {
                    const FcKvRowQ8* kr = fc_kv_row_const(kc_q8, kc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
                    const FcKvRowQ8* vr = fc_kv_row_const(vc_q8, vc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
                    const uint2 kq2 = *(const uint2*)(kr->q + lane * 8);
                    const uint2 vq2 = *(const uint2*)(vr->q + lane * 8);
                    const float kd = __half2float(kr->d[lane >> 2]);
                    const float vd = __half2float(vr->d[lane >> 2]);
                    union { uint4 u; _Float16 h[8]; } ku;
                    _Float16 vh[8];
                    fc_unpack_q8_to_f16x8(kq2.x, kq2.y, kd, ku.h);
                    fc_unpack_q8_to_f16x8(vq2.x, vq2.y, vd, vh);
                    *(uint4*)(&s_k[row][lane * 8]) = ku.u;
#pragma unroll
                    for (int j = 0; j < 8; ++j) s_vt[lane * 8 + j][row] = vh[j];
                }
            } else {
                *(uint4*)(&s_k[row][lane * 8]) = make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int j = 0; j < 8; ++j) s_vt[lane * 8 + j][row] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        fc_wmma_attn_tile_step<true>(s_k, s_vt, q_row_ptr, t_base, n_valid, pos_q_limit, r, half, m_max, l_sum, o_acc);
        __syncthreads();
    }

    if (!q_valid) return;

    if (DIRECT_OUT) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const float* gp = gate + ((size_t)q_tok * n_head + h) * 256;
        if (!OUT_Q8_1) {
            float* op = (float*)out_ptr + ((size_t)q_tok * n_head + h) * 256;
#pragma unroll
            for (int db = 0; db < 16; ++db) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int d = db * 16 + FC_ATTN_WMMA_C_ROW(k, half);
                    op[d] = (o_acc[db][k] * inv_l) * fc_sigmoid(gp[d]);
                }
            }
        } else {
            FcBlockQ8_1* qd = (FcBlockQ8_1*)out_ptr + ((size_t)q_tok * n_head + h) * 8;
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                float vals[16];
                float amax = 0.0f;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int db = blk * 2 + sub;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int d = db * 16 + FC_ATTN_WMMA_C_ROW(k, half);
                        float v = (o_acc[db][k] * inv_l) * fc_sigmoid(gp[d]);
                        vals[sub * 8 + k] = v;
                        amax = fmaxf(amax, fabsf(v));
                    }
                }
                amax = fmaxf(amax, __shfl_xor(amax, 16));
                const float dsc = amax * (1.0f / 127.0f);
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                float sf = 0.0f;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int qi = __float2int_rn(vals[sub * 8 + k] * inv);
                        qd[blk].qs[sub * 16 + FC_ATTN_WMMA_C_ROW(k, half)] = (int8_t)qi;
                        sf += (float)qi;
                    }
                }
                sf += __shfl_xor(sf, 16);
                if (half == 0) qd[blk].ds = __halves2half2(__float2half(dsc), __float2half(dsc * sf));
            }
        }
    } else {
        const size_t slot = ((size_t)split_id * M + q_tok) * n_head + h;
        if (half == 0) {
            part_m[slot] = m_max;
            part_l[slot] = l_sum;
        }
        float* po = part_o + slot * 256;
#pragma unroll
        for (int db = 0; db < 16; ++db) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                po[db * 16 + FC_ATTN_WMMA_C_ROW(k, half)] = o_acc[db][k];
            }
        }
    }
}

template<bool USE_DPOS, bool KV_Q8, bool OUT_Q8_1>
static inline int fc_launch_attn_decode_wmma(
    const float* q, const float* gate,
    const void* k_cache, const void* v_cache,
    void* out_ptr, int M, int pos_start, const int32_t* d_pos,
    int n_head, int n_head_kv, cudaStream_t stream
) {
    int dev = 0; cudaGetDevice(&dev);
    if (!g_attn_part_m[dev]) fc_init_attn_splitk_scratch_dev(dev);
    if (!g_attn_q_f16[dev])  fc_init_attn_wmma_scratch_dev(dev);

    k_attn_pack_q_f16<<<M * 16, 64, 0, stream>>>(q, g_attn_q_f16[dev], M);

    const FcKvSpillArg sp = fc_kv_lookup_host(k_cache, v_cache);
    dim3 g1(n_head_kv, FC_ATTN_NS_MAX, 1);
    if (M <= 2) {
        k_attn_wmma_flash_p1<1, USE_DPOS, KV_Q8, false, false><<<g1, dim3(32, 1), 0, stream>>>(
            g_attn_q_f16[dev], nullptr, k_cache, v_cache, nullptr,
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            M, pos_start, d_pos, 0, n_head, n_head_kv, sp
        );
    } else if (M <= 4) {
        k_attn_wmma_flash_p1<2, USE_DPOS, KV_Q8, false, false><<<g1, dim3(32, 2), 0, stream>>>(
            g_attn_q_f16[dev], nullptr, k_cache, v_cache, nullptr,
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            M, pos_start, d_pos, 0, n_head, n_head_kv, sp
        );
    } else if (M <= 6) {
        k_attn_wmma_flash_p1<3, USE_DPOS, KV_Q8, false, false><<<g1, dim3(32, 3), 0, stream>>>(
            g_attn_q_f16[dev], nullptr, k_cache, v_cache, nullptr,
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            M, pos_start, d_pos, 0, n_head, n_head_kv, sp
        );
    } else if (M <= 8) {
        k_attn_wmma_flash_p1<4, USE_DPOS, KV_Q8, false, false><<<g1, dim3(32, 4), 0, stream>>>(
            g_attn_q_f16[dev], nullptr, k_cache, v_cache, nullptr,
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            M, pos_start, d_pos, 0, n_head, n_head_kv, sp
        );
    } else {
        k_attn_wmma_flash_p1<8, USE_DPOS, KV_Q8, false, false><<<g1, dim3(32, 8), 0, stream>>>(
            g_attn_q_f16[dev], nullptr, k_cache, v_cache, nullptr,
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            M, pos_start, d_pos, 0, n_head, n_head_kv, sp
        );
    }

    dim3 g2(n_head, M);
    k_attn_gqa_splitk_p2<USE_DPOS, OUT_Q8_1><<<g2, 32, 0, stream>>>(
        g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
        gate, out_ptr, M, pos_start, d_pos, 0, n_head
    );
    return (int)cudaGetLastError();
}

template<bool KV_Q8, bool OUT_Q8_1>
static inline int fc_launch_attn_prefill_wmma(
    const float* q, const float* gate,
    const void* k_cache, const void* v_cache,
    void* out_ptr, int M, int pos_start,
    int n_head, int n_head_kv, cudaStream_t stream
) {
    int dev = 0; cudaGetDevice(&dev);
    if (!g_attn_q_f16[dev]) fc_init_attn_wmma_scratch_dev(dev);

    k_attn_pack_q_f16<<<M * 16, 64, 0, stream>>>(q, g_attn_q_f16[dev], M);

    constexpr int NWARPS = 8;
    constexpr int BLK_M  = NWARPS * 2;
    const int n_q_tiles  = (M + BLK_M - 1) / BLK_M;
    const int total_k    = pos_start + M;

    int max_s_scratch = FC_ATTN_SCRATCH_SLOTS / M;
    if (max_s_scratch < 1) max_s_scratch = 1;
    if (max_s_scratch > FC_ATTN_NS_MAX) max_s_scratch = FC_ATTN_NS_MAX;

    int want_s = (40 + (n_head_kv * n_q_tiles) - 1) / (n_head_kv * n_q_tiles);
    if (want_s < 2 && total_k >= 4096 && max_s_scratch >= 2) want_s = 2;
    int max_s_len = (total_k + 255) >> 8;
    if (max_s_len < 1) max_s_len = 1;
    int n_splits = want_s;
    if (n_splits > max_s_scratch) n_splits = max_s_scratch;
    if (n_splits > max_s_len) n_splits = max_s_len;
    if (n_splits < 1) n_splits = 1;

    const FcKvSpillArg sp = fc_kv_lookup_host(k_cache, v_cache);
    dim3 g1(n_head_kv, n_splits, n_q_tiles);
    dim3 b1(32, NWARPS);
    if (n_splits == 1) {
        k_attn_wmma_flash_p1<NWARPS, false, KV_Q8, true, OUT_Q8_1><<<g1, b1, 0, stream>>>(
            g_attn_q_f16[dev], gate, k_cache, v_cache, out_ptr,
            nullptr, nullptr, nullptr,
            M, pos_start, nullptr, 1, n_head, n_head_kv, sp
        );
    } else {
        if (!g_attn_part_m[dev]) fc_init_attn_splitk_scratch_dev(dev);
        k_attn_wmma_flash_p1<NWARPS, false, KV_Q8, false, false><<<g1, b1, 0, stream>>>(
            g_attn_q_f16[dev], nullptr, k_cache, v_cache, nullptr,
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            M, pos_start, nullptr, n_splits, n_head, n_head_kv, sp
        );
        dim3 g2(n_head, M);
        k_attn_gqa_splitk_p2<false, OUT_Q8_1><<<g2, 32, 0, stream>>>(
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            gate, out_ptr, M, pos_start, nullptr, n_splits, n_head
        );
    }
    return (int)cudaGetLastError();
}

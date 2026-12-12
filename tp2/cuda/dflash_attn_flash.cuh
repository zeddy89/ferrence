#pragma once
// Shared CUDA + HIP Cooperative-LDS GQA+B Split-K FlashAttention for DFlash2 SWA (D=128, n_head=16, n_kv=2, B=8)
// Cuts DFlash2 SWA KV reads by 64x (drops draft_ms at >=2K ctx from 4.71ms back to ~3.3ms!).
// Static CUDA/HIP Graph safe (fixed grid(2, 16), dynamic n_splits inside kernel from d_meta[1]).

#include <float.h>
#include <stdint.h>

static constexpr int FC_DF_NS_MAX = 16; // 2 kv_heads * 16 = 32 CTAs (128 SWA tokens/split at 2048 window)

static float* g_df_part_m[8] = { nullptr };
static float* g_df_part_l[8] = { nullptr };
static float* g_df_part_o[8] = { nullptr };

extern "C" void fc_init_dflash_attn_scratch_dev(int dev) {
    if (!g_df_part_m[dev]) {
        cudaSetDevice(dev);
        const size_t slots = (size_t)FC_DF_NS_MAX * 8 * 16; // 2048 slots
        cudaMalloc(&g_df_part_m[dev], slots * sizeof(float));
        cudaMalloc(&g_df_part_l[dev], slots * sizeof(float));
        cudaMalloc(&g_df_part_o[dev], slots * 128 * sizeof(float)); // 1.0 MiB
    }
}

static __device__ __forceinline__ void fc_df_unpack_f16x2(uint32_t w, float* dst) {
    union { uint32_t u; __half2 h2; } cvt;
    cvt.u = w;
    float2 f2 = __half22float2(cvt.h2);
    dst[0] = f2.x;
    dst[1] = f2.y;
}

static __device__ __forceinline__ int fc_df_choose_splits(int tot_cnt) {
    int n_splits = (tot_cnt + 31) >> 5;
    if (n_splits < 1) n_splits = 1;
    if (n_splits > FC_DF_NS_MAX) n_splits = FC_DF_NS_MAX;
    return n_splits;
}

// Grid: (n_kv=2, FC_DF_NS_MAX=16), Block: (32, 8) -> 8 warps = 8 GQA query heads, B=8 draft tokens!
template<bool USE_DMETA>
__global__ void k_dflash_gqa_splitk_p1(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int ctx_len_imm, const int32_t* __restrict__ d_meta,
    int max_ctx, int swa_window, int n_head, int n_kv, int causal
) {
    constexpr int B = 8;
    constexpr int BK = 8;
    const int kv_h     = blockIdx.x;
    const int split_id = blockIdx.y;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y; // 0..7 GQA head offset
    const int h        = kv_h * 8 + wid;

    const int ctx_len = USE_DMETA ? d_meta[1] : ctx_len_imm;
    // Earliest KV position needed by token b=0
    const int win_beg = (ctx_len - swa_window + 1 > 0) ? (ctx_len - swa_window + 1) : 0;
    const int ctx_cnt = (ctx_len > win_beg) ? (ctx_len - win_beg) : 0;
    const int tot_cnt = ctx_cnt + B;
    const int n_splits = fc_df_choose_splits(tot_cnt);
    if (split_id >= n_splits) return;

    const int chunk = (tot_cnt + n_splits - 1) / n_splits;
    const int idx_begin = split_id * chunk;
    const int idx_end   = (idx_begin + chunk < tot_cnt) ? (idx_begin + chunk) : tot_cnt;

    const float scale = rsqrtf(128.0f);
    float q_reg[B][4];
    float acc[B][4];
    float m_max[B];
    float l_sum[B];

#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float* qp = q + ((size_t)b * n_head + h) * 128 + lane * 4;
        const float4 qv = *(const float4*)qp;
        q_reg[b][0] = qv.x * scale; q_reg[b][1] = qv.y * scale;
        q_reg[b][2] = qv.z * scale; q_reg[b][3] = qv.w * scale;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[b][j] = 0.0f;
        m_max[b] = -FLT_MAX;
        l_sum[b] = 0.0f;
    }

    __shared__ uint2 s_k[BK][32]; // 8 rows * 32 lanes * 8 bytes = 2 KiB
    __shared__ uint2 s_v[BK][32]; // 2 KiB

    // 1. SWA ring-buffer entries [idx_begin, min(idx_end, ctx_cnt))
    const int ring_end = (idx_end < ctx_cnt) ? idx_end : ctx_cnt;
    for (int base = idx_begin; base < ring_end; base += BK) {
        const int idx_load = base + wid;
        if (idx_load < ring_end) {
            const int pos = win_beg + idx_load;
            const int slot = pos % max_ctx;
            const uint2* kp = (const uint2*)(k_cache_f16 + ((size_t)slot * n_kv + kv_h) * 128);
            const uint2* vp = (const uint2*)(v_cache_f16 + ((size_t)slot * n_kv + kv_h) * 128);
            s_k[wid][lane] = kp[lane];
            s_v[wid][lane] = vp[lane];
        }
        __syncthreads();

        const int n_valid = (base + BK <= ring_end) ? BK : (ring_end - base);
        // Fast path: if base >= B-1, EVERY token b in 0..7 satisfies (win_beg + base) >= ctx_len + b - swa_window + 1!
        const bool all_valid = (base >= (B - 1));
        for (int r = 0; r < n_valid; ++r) {
            const uint2 k2 = s_k[r][lane];
            const uint2 v2 = s_v[r][lane];
            float kf[4], vf[4];
            fc_df_unpack_f16x2(k2.x, kf);     fc_df_unpack_f16x2(k2.y, kf + 2);
            fc_df_unpack_f16x2(v2.x, vf);     fc_df_unpack_f16x2(v2.y, vf + 2);
            const int pos = win_beg + base + r;

#pragma unroll
            for (int b = 0; b < B; ++b) {
                if (all_valid || pos >= ctx_len + b - swa_window + 1) {
                    const float dot = q_reg[b][0] * kf[0] + q_reg[b][1] * kf[1]
                                    + q_reg[b][2] * kf[2] + q_reg[b][3] * kf[3];
                    const float score = fc_warp_sum(dot);
                    if (score > m_max[b]) {
#ifdef __HIP_PLATFORM_AMD__
                        const float alpha = (l_sum[b] == 0.0f) ? 0.0f : expf(m_max[b] - score);
#else
                        const float alpha = (l_sum[b] == 0.0f) ? 0.0f : __expf(m_max[b] - score);
#endif
                        l_sum[b] = l_sum[b] * alpha + 1.0f;
                        m_max[b] = score;
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[b][j] = fmaf(acc[b][j], alpha, vf[j]);
                    } else {
#ifdef __HIP_PLATFORM_AMD__
                        const float p_wt = expf(score - m_max[b]);
#else
                        const float p_wt = __expf(score - m_max[b]);
#endif
                        l_sum[b] += p_wt;
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[b][j] = fmaf(p_wt, vf[j], acc[b][j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // 2. Intra-block F32 entries [max(idx_begin, ctx_cnt), idx_end) (at most B=8 rows!)
    const int blk_start = (idx_begin > ctx_cnt) ? idx_begin : ctx_cnt;
    if (blk_start < idx_end) {
        for (int idx = blk_start; idx < idx_end; ++idx) {
            const int bk = idx - ctx_cnt;
            const float4 k4 = *(const float4*)(k_blk + ((size_t)bk * n_kv + kv_h) * 128 + lane * 4);
            const float4 v4 = *(const float4*)(v_blk + ((size_t)bk * n_kv + kv_h) * 128 + lane * 4);
            const float kf[4] = { k4.x, k4.y, k4.z, k4.w };
            const float vf[4] = { v4.x, v4.y, v4.z, v4.w };
#pragma unroll
            for (int b = 0; b < B; ++b) {
                if (!causal || bk <= b) {
                    const float dot = q_reg[b][0] * kf[0] + q_reg[b][1] * kf[1]
                                    + q_reg[b][2] * kf[2] + q_reg[b][3] * kf[3];
                    const float score = fc_warp_sum(dot);
                    if (score > m_max[b]) {
#ifdef __HIP_PLATFORM_AMD__
                        const float alpha = (l_sum[b] == 0.0f) ? 0.0f : expf(m_max[b] - score);
#else
                        const float alpha = (l_sum[b] == 0.0f) ? 0.0f : __expf(m_max[b] - score);
#endif
                        l_sum[b] = l_sum[b] * alpha + 1.0f;
                        m_max[b] = score;
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[b][j] = fmaf(acc[b][j], alpha, vf[j]);
                    } else {
#ifdef __HIP_PLATFORM_AMD__
                        const float p_wt = expf(score - m_max[b]);
#else
                        const float p_wt = __expf(score - m_max[b]);
#endif
                        l_sum[b] += p_wt;
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[b][j] = fmaf(p_wt, vf[j], acc[b][j]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int b = 0; b < B; ++b) {
        const size_t slot = ((size_t)split_id * B + b) * n_head + h;
        if (lane == 0) {
            part_m[slot] = m_max[b];
            part_l[slot] = l_sum[b];
        }
        *(float4*)(part_o + slot * 128 + lane * 4) = make_float4(acc[b][0], acc[b][1], acc[b][2], acc[b][3]);
    }
}

// Phase 2: Merge splits + pack Q8_1 directly (8 consecutive lanes = ONE 32-elem Q8_1 block!)
// Grid: (n_head=16, B=8), Block: (32, 1)
template<bool USE_DMETA>
__global__ void k_dflash_gqa_splitk_p2_q8_1(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    FcBlockQ8_1* __restrict__ qx_out,
    int ctx_len_imm, const int32_t* __restrict__ d_meta,
    int swa_window, int n_head
) {
    constexpr int B = 8;
    const int h    = blockIdx.x;
    const int b    = blockIdx.y;
    const int lane = threadIdx.x;

    const int ctx_len = USE_DMETA ? d_meta[1] : ctx_len_imm;
    const int win_beg = (ctx_len - swa_window + 1 > 0) ? (ctx_len - swa_window + 1) : 0;
    const int ctx_cnt = (ctx_len > win_beg) ? (ctx_len - win_beg) : 0;
    const int n_splits = fc_df_choose_splits(ctx_cnt + B);

    float g_m = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s) {
        const size_t slot = ((size_t)s * B + b) * n_head + h;
        if (part_l[slot] > 0.0f) g_m = fmaxf(g_m, part_m[slot]);
    }
    float g_l = 0.0f;
    float tot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int s = 0; s < n_splits; ++s) {
        const size_t slot = ((size_t)s * B + b) * n_head + h;
        const float pl = part_l[slot];
        if (pl > 0.0f) {
            const float sc = expf(part_m[slot] - g_m);
            g_l += pl * sc;
            const float4 o4 = *(const float4*)(part_o + slot * 128 + lane * 4);
            tot[0] += o4.x * sc; tot[1] += o4.y * sc; tot[2] += o4.z * sc; tot[3] += o4.w * sc;
        }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    float val[4] = { tot[0] * inv_l, tot[1] * inv_l, tot[2] * inv_l, tot[3] * inv_l };

    // 8 consecutive lanes (lane >> 3 = blk in 0..3, lane & 7 = sub in 0..7) form ONE 32-elem Q8_1 block!
    float amax = fmaxf(fmaxf(fabsf(val[0]), fabsf(val[1])), fmaxf(fabsf(val[2]), fabsf(val[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    const float dsc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int8_t qv[4];
    float sf = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qi = __float2int_rn(val[j] * inv);
        qv[j] = (int8_t)qi;
        sf += (float)qi;
    }
    sf += __shfl_xor_sync(0xffffffff, sf, 1);
    sf += __shfl_xor_sync(0xffffffff, sf, 2);
    sf += __shfl_xor_sync(0xffffffff, sf, 4);

    const int blk = lane >> 3;
    const int sub = lane & 7;
    FcBlockQ8_1* qd = qx_out + ((size_t)b * n_head + h) * 4 + blk;
    qd->qs[sub * 4 + 0] = qv[0];
    qd->qs[sub * 4 + 1] = qv[1];
    qd->qs[sub * 4 + 2] = qv[2];
    qd->qs[sub * 4 + 3] = qv[3];
    if (sub == 0) qd->ds = __halves2half2(__float2half(dsc), __float2half(dsc * sf));
}

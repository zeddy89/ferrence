#include "ferrence_cuda.h"
#include "quant_common.cuh"
#include "dflash_attn_flash.cuh"
#include <float.h>

// 1. Target feature tap: mean over hc streams -> feat_out[t * (n_taps * embd) + tap_idx * embd + d]
__global__ void k_hc_stream_mean_tap(
    const float* __restrict__ res_hc, // [M, hc, embd]
    float* __restrict__ feat_out,     // [M, n_taps, embd]
    int embd, int hc, int n_taps, int tap_idx
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= embd) return;
    float sum = 0.0f;
    const size_t base = (size_t)tok * hc * embd;
    for (int c = 0; c < hc; ++c) {
        sum += res_hc[base + (size_t)c * embd + d];
    }
    feat_out[((size_t)tok * n_taps + tap_idx) * embd + d] = sum / (float)hc;
}

// 2. Plain token embedding lookup (for DFlash2 input block [8, embd])
__global__ void k_embed_lookup_plain(
    const uint8_t* __restrict__ tok_embd,
    int dtype, size_t row_bytes,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int embd
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int id = token_ids[tok];
    const uint8_t* row = tok_embd + (size_t)id * row_bytes;
    float* dst = out + (size_t)tok * embd;
    for (int d = tid; d < embd; d += blockDim.x) {
        float val = 0.0f;
        if (dtype == FC_TYPE_IQ4_NL) {
            const int b = d >> 5;
            const int off = d & 31;
            const uint8_t* blk = row + b * 18;
            const float scale = fc_load_f16_unaligned(blk);
            const uint8_t qb = blk[2 + (off & 15)];
            const int idx = (off >= 16) ? (qb >> 4) : (qb & 0x0F);
            val = scale * (float)FC_KVALUES_IQ4NL[idx];
        } else if (dtype == FC_TYPE_Q8_0) {
            const int b = d >> 5;
            const int off = d & 31;
            const uint8_t* blk = row + b * 34;
            val = fc_load_f16_unaligned(blk) * (float)((int8_t)blk[2 + off]);
        } else if (dtype == FC_TYPE_BF16) {
            val = fc_load_bf16_unaligned(row + d * 2);
        } else if (dtype == FC_TYPE_F16) {
            val = fc_load_f16_unaligned(row + d * 2);
        } else if (dtype == FC_TYPE_F32) {
            val = ((const float*)row)[d];
        } else if (dtype == FC_TYPE_Q4_K) {
            const int b = d >> 8;
            const int r = d & 255;
            const int c = r >> 6;
            const int is_hi = (r >> 5) & 1;
            const int l = r & 31;
            const uint8_t* blk = row + b * 144;
            const float sc_d = fc_load_f16_unaligned(blk);
            const float sc_m = fc_load_f16_unaligned(blk + 2);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            uint8_t sc, m;
            fc_get_scale_min_k4(2 * c + is_hi, scales, sc, m);
            const uint8_t qb = qs[c * 32 + l];
            const int qv = is_hi ? (qb >> 4) : (qb & 0x0F);
            val = sc_d * (float)sc * (float)qv - sc_m * (float)m;
        } else if (dtype == FC_TYPE_Q5_K) {
            const int b = d >> 8;
            const int r = d & 255;
            const int c = r >> 6;
            const int is_hi = (r >> 5) & 1;
            const int l = r & 31;
            const uint8_t* blk = row + b * 176;
            const float sc_d = fc_load_f16_unaligned(blk);
            const float sc_m = fc_load_f16_unaligned(blk + 2);
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            uint8_t sc, m;
            fc_get_scale_min_k4(2 * c + is_hi, scales, sc, m);
            const uint8_t qb = qs[c * 32 + l];
            const int q_lo = is_hi ? (qb >> 4) : (qb & 0x0F);
            const int q_hi = ((qh[l] >> (2 * c + is_hi)) & 1) ? 16 : 0;
            val = sc_d * (float)sc * (float)(q_lo + q_hi) - sc_m * (float)m;
        } else if (dtype == FC_TYPE_Q6_K) {
            const int b = d >> 8;
            const int r = d & 255;
            const int half_idx = r >> 7;
            const int rem = r & 127;
            const int q_grp = rem >> 5; // 0..3
            const int l = rem & 31;
            const int is = l >> 4;
            const uint8_t* blk = row + b * 210;
            const uint8_t* ql = blk + half_idx * 64;
            const uint8_t* qh = blk + 128 + half_idx * 32;
            const int8_t* sc = (const int8_t*)(blk + 192 + half_idx * 8);
            const float sc_d = fc_load_f16_unaligned(blk + 208);
            const uint8_t qhv = qh[l];
            int qv = 0;
            if (q_grp == 0)      qv = (int)((ql[l] & 0xF)      | (((qhv >> 0) & 3) << 4)) - 32;
            else if (q_grp == 1) qv = (int)((ql[l + 32] & 0xF) | (((qhv >> 2) & 3) << 4)) - 32;
            else if (q_grp == 2) qv = (int)((ql[l] >> 4)       | (((qhv >> 4) & 3) << 4)) - 32;
            else                 qv = (int)((ql[l + 32] >> 4)  | (((qhv >> 6) & 3) << 4)) - 32;
            val = sc_d * (float)(sc[is + 2 * q_grp] * qv);
        }
        dst[d] = val;
    }
}

// 3. Standard RMSNorm [M, D]
__global__ void k_rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int D, float eps
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)tok * D;
    float* yr = y + (size_t)tok * D;
    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    ss = fc_warp_sum(ss);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = tid; i < D; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

// 4. Residual add: dst[i] += src[i]
__global__ void k_add_inplace_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// 5. DFlash2 dynamic grouped causal conv within block [B, embd]:
// dyn: [B, 2 (sides), K=2 (taps), n_groups=128]
// base: [2 (sides), K=2 (taps), embd=2048]
// out[t, ch] = sum_{tap=0..1} (dyn[t, side, tap, ch/g] + base[side, tap, ch]) * (t >= tap ? x[t-tap, ch] : 0)
__global__ void k_dflash2_dyn_conv(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    float* __restrict__ out,
    int B, int embd, int kern, int group_size, int side
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int t  = blockIdx.y;
    if (ch >= embd || t >= B) return;

    const int n_groups = embd / group_size;
    const int grp = ch / group_size;
    const int dyn_stride = 2 * kern * n_groups;
    const float* dyn_t = dyn + (size_t)t * dyn_stride + side * kern * n_groups;
    const float* base_s = base + (size_t)side * kern * embd;

    float acc = 0.0f;
    for (int tap = 0; tap < kern; ++tap) {
        if (t >= tap) {
            const float w = dyn_t[tap * n_groups + grp] + base_s[tap * embd + ch];
            acc += w * x[(size_t)(t - tap) * embd + ch];
        }
    }
    out[(size_t)t * embd + ch] = acc;
}

// 6. DFlash2 Inject KV: K_in[M, n_kv, D=128] -> RMSNorm(k_norm) -> half-split RoPE(pos_start+t) -> FP16 KV cache (ring/linear)
__global__ void k_dflash_inject_kv(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm,
    __half* __restrict__ k_cache_f16,
    __half* __restrict__ v_cache_f16,
    int pos_start, int max_ctx, int n_kv, int head_dim, float rope_base, float eps
) {
    const int kh = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 (head_dim=128 -> 2 elems/thread, half_rot=64!)
    const int pos = pos_start + tok;
    const int slot = pos % max_ctx;
    const int half_rot = head_dim / 2; // 64

    const float* k_src = k_in + ((size_t)tok * n_kv + kh) * head_dim;
    const float* v_src = v_in + ((size_t)tok * n_kv + kh) * head_dim;
    __half* k_dst = k_cache_f16 + ((size_t)slot * n_kv + kh) * head_dim;
    __half* v_dst = v_cache_f16 + ((size_t)slot * n_kv + kh) * head_dim;

    __shared__ float s_k[128];
    __shared__ float s_w[2];
    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += 64) {
        float v = k_src[i];
        s_k[i] = v;
        ss += v * v;
        v_dst[i] = __float2half(v_src[i]);
    }
    ss = fc_warp_sum(ss);
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) / (float)head_dim + eps);
    for (int i = tid; i < head_dim; i += 64) {
        s_k[i] = s_k[i] * inv * k_norm[i];
    }
    __syncthreads();

    // Full half-split NEOX RoPE over all 128 dims (half_rot = 64)
    const float freq = powf(rope_base, -2.0f * (float)tid / (float)head_dim);
    const float theta = (float)pos * freq;
    float sn, cs;
    sincosf(theta, &sn, &cs);
    const float x0 = s_k[tid];
    const float x1 = s_k[tid + half_rot];
    k_dst[tid]            = __float2half(x0 * cs - x1 * sn);
    k_dst[tid + half_rot] = __float2half(x0 * sn + x1 * cs);
}

// 7. DFlash2 Denoise block Q/K RMSNorm + half-split RoPE (in-place on Q[B, 16, 128] & K[B, 2, 128])
__global__ void k_dflash_qk_norm_rope(
    float* __restrict__ q_io,
    float* __restrict__ k_io,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    int pos_start, int n_head, int n_kv, int head_dim, float rope_base, float eps
) {
    const int bidx = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 0..63
    const int pos = pos_start + tok;
    const int half_rot = head_dim / 2;

    const bool is_q = bidx < n_head;
    float* ptr = is_q
        ? (q_io + ((size_t)tok * n_head + bidx) * head_dim)
        : (k_io + ((size_t)tok * n_kv + (bidx - n_head)) * head_dim);
    const float* nw = is_q ? q_norm : k_norm;

    __shared__ float s_b[128];
    __shared__ float s_w[2];
    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += 64) {
        float v = ptr[i];
        s_b[i] = v;
        ss += v * v;
    }
    ss = fc_warp_sum(ss);
    if ((tid & 31) == 0) s_w[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) / (float)head_dim + eps);
    for (int i = tid; i < head_dim; i += 64) {
        s_b[i] = s_b[i] * inv * nw[i];
    }
    __syncthreads();

    const float freq = powf(rope_base, -2.0f * (float)tid / (float)head_dim);
    const float theta = (float)pos * freq;
    float sn, cs;
    sincosf(theta, &sn, &cs);
    const float x0 = s_b[tid];
    const float x1 = s_b[tid + half_rot];
    ptr[tid]            = x0 * cs - x1 * sn;
    ptr[tid + half_rot] = x0 * sn + x1 * cs;
}

// 8. DFlash2 Cache-Aware Causal GQA Attention (D=128, n_head=16, n_kv=2, sliding window=2048)
// Query at block index tok (0..B-1) attends to:
//   - context KV cache positions [ctx_beg .. ctx_len) (FP16)
//   - current block KV positions [0 .. tok] (FP32, causal!)
// Grid: (n_head=16, B=8), Block: (32, 4) -> 4 warps split KV timeline!
__global__ void k_dflash_gqa_attn_128(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    float* __restrict__ out,
    int ctx_len, int max_ctx, int swa_window, int n_head, int n_kv, int causal
) {
    constexpr int D = 128;
    constexpr int E = 4; // 128 / 32
    constexpr int NW = 4;

    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int kv_h = h / (n_head / n_kv);

    const int cur_pos = ctx_len + tok;
    const int ctx_beg = max(0, cur_pos - swa_window + 1);
    const int ctx_cnt = max(0, ctx_len - ctx_beg);
    const int blk_cnt = causal ? (tok + 1) : gridDim.y;
    const int tot_cnt = ctx_cnt + blk_cnt;

    const float* q_ptr = q + ((size_t)tok * n_head + h) * D;
    const float scale = rsqrtf((float)D);
    float q_reg[E];
    float acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        q_reg[e] = q_ptr[e * 32 + lane] * scale;
        acc[e] = 0.0f;
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int idx = wid; idx < tot_cnt; idx += NW) {
        float dot = 0.0f;
        float v_reg[E];
        if (idx < ctx_cnt) {
            const int slot = (ctx_beg + idx) % max_ctx;
            const __half* kp = k_cache_f16 + ((size_t)slot * n_kv + kv_h) * D;
            const __half* vp = v_cache_f16 + ((size_t)slot * n_kv + kv_h) * D;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                dot += q_reg[e] * __half2float(kp[e * 32 + lane]);
                v_reg[e] = __half2float(vp[e * 32 + lane]);
            }
        } else {
            const int b = idx - ctx_cnt;
            const float* kp = k_blk + ((size_t)b * n_kv + kv_h) * D;
            const float* vp = v_blk + ((size_t)b * n_kv + kv_h) * D;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                dot += q_reg[e] * kp[e * 32 + lane];
                v_reg[e] = vp[e * 32 + lane];
            }
        }
        const float score = fc_warp_sum(dot);
        const float new_max = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float p_wt  = expf(score - new_max);
        l_sum = l_sum * alpha + p_wt;
        m_max = new_max;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            acc[e] = acc[e] * alpha + p_wt * v_reg[e];
        }
    }

    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_acc[NW][D];
    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
#pragma unroll
    for (int e = 0; e < E; ++e) s_acc[wid][e * 32 + lane] = acc[e];
    __syncthreads();

    if (wid == 0) {
        float g_m = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < NW; ++w) if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
        float g_l = 0.0f;
        float sc[NW];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            sc[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f;
            g_l += s_l[w] * sc[w];
        }
        const float inv_l = 1.0f / g_l;
        float* o_ptr = out + ((size_t)tok * n_head + h) * D;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const int i = e * 32 + lane;
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) tot += s_acc[w][i] * sc[w];
            o_ptr[i] = tot * inv_l;
        }
    }
}

// 9. Exact Top-K (K=16) over logits[M, n_vocab] in 2 fast stages (~25 us total for M=7 x 248320!)
// Stage A: 32 blocks per row, each block scans n_vocab/32 elements and finds its local top-16
// Stage B: 1 block per row merges 32*16 = 512 candidates into exact top-16!
__global__ void k_topk16_stage1(
    const float* __restrict__ logits,
    int32_t* __restrict__ part_ids, // [M, 32, 16]
    float* __restrict__ part_vals,  // [M, 32, 16]
    int n_vocab
) {
    const int blk = blockIdx.x; // 0..31
    const int row = blockIdx.y; // 0..M-1
    const int tid = threadIdx.x; // 0..255
    const int chunk = (n_vocab + 31) / 32;
    const int start = blk * chunk;
    const int end   = min(n_vocab, start + chunk);
    const float* lr = logits + (size_t)row * n_vocab;

    // Each thread keeps its top-2 local elements -> 512 candidates in smem, then thread 0 extracts top-16!
    // Wait: keeping top-1 per thread across 256 threads could miss if 2 of global top-16 land in same thread!
    // Keeping top-2 per thread (or scanning iteratively with 16 warp-argmax passes!) is 100% EXACT!
    // Look how fast 16 exact block-argmax passes over 256 threads is when we track top-4 per thread:
    // Actually: keep top-16 in shared memory? Even simpler: each thread maintains top-4 (impossible for >4 of top-16 to hit same mod-256 lane? No, could happen!)
    // 100% EXACT & FAST: 16 passes finding global max across block with thread-local best refreshed ONLY for the winning thread!
    // Wait: 1 pass fills each thread's local top-16? No, 16 floats per thread = 64B registers -> TOO MANY.
    // 100% EXACT & ULTRA-FAST: 1 single pass finds top-1 per thread AND if we find the max over 256 threads, ONLY 1 thread won — that 1 thread just scans its stride again? No, 30 elements/thread!
    // Even cleaner: chunk = 7760 elements / 256 threads = ONLY 31 elements per thread!!
    // So maintaining a sorted array of top-4 per thread covers >99.999%, OR simply having 16 passes where only the winning thread re-scans its 31 elements is 100% EXACT and takes ~2 us!
    float best_v = -FLT_MAX;
    int32_t best_i = -1;
    for (int i = start + tid; i < end; i += 256) {
        float v = lr[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    __shared__ int32_t s_picked[16];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_win_i;
    const int lane = tid & 31, wid = tid >> 5;
    for (int k = 0; k < 16; ++k) {
        float v = best_v; int32_t idx = best_i;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(v, off, 32);
            int32_t oi = __shfl_xor(idx, off, 32);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { s_wv[wid] = v; s_wi[wid] = idx; }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? s_wv[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? s_wi[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor(wv, off, 8);
                int32_t oi = __shfl_xor(wi, off, 8);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                s_win_i = wi;
                s_picked[k] = wi;
                part_ids[((size_t)row * 32 + blk) * 16 + k] = wi;
                part_vals[((size_t)row * 32 + blk) * 16 + k] = wv;
            }
        }
        __syncthreads();
        const int32_t win_i = s_win_i;
        if (k < 15 && best_i == win_i) {
            best_v = -FLT_MAX;
            best_i = -1;
            for (int i = start + tid; i < end; i += 256) {
                bool used = false;
                for (int p = 0; p <= k; ++p) {
                    if (s_picked[p] == i) { used = true; break; }
                }
                if (!used) {
                    float lv = lr[i];
                    if (lv > best_v) { best_v = lv; best_i = i; }
                }
            }
        }
    }
}

#if defined(FC_STRIX_HALO)
// All participating token indices fit exactly in FP32. Resolve ties by
// lowest index, including when a token from a later stride wins a wave.
static __device__ __forceinline__ int strix_argmax(float& value, int id) {
    const float peak = fc_warp_max(value);
    const int candidate = value == peak ? id : (1 << 24);
    value = peak;
    return (int)-fc_warp_max(-(float)candidate);
}

// One pass over global memory. Keep *every* element of a lane's stride
// in registers, as all 16 winners may belong to the same lane.
template<int Items>
static __global__ void __launch_bounds__(256) k_strix_top16_parts(
    const float* __restrict__ logits, int32_t* __restrict__ ids,
    float* __restrict__ values, int vocab
) {
    const int part = blockIdx.x, row = blockIdx.y;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int size = (vocab + 31) / 32;
    const int first = part * size + threadIdx.x;
    const int end = min(vocab, (part + 1) * size);
    const int dst = (row * 32 + part) * 16;
    float x[Items], best = -FLT_MAX;
    int id = -1;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int token = first + j * 256;
        x[j] = token < end ? logits[(size_t)row * vocab + token] : -FLT_MAX;
        if (x[j] > best) {
            best = x[j];
            id = token;
        }
    }

    __shared__ float peaks[8];
    __shared__ int tokens[8], picked;
    for (int rank = 0; rank < 16; ++rank) {
        float value = best;
        const int top = strix_argmax(value, id);
        if (!lane) {
            peaks[wave] = value;
            tokens[wave] = top;
        }
        __syncthreads();
        if (!wave) {
            value = lane < 8 ? peaks[lane] : -FLT_MAX;
            const int winner = strix_argmax(value, lane < 8 ? tokens[lane] : -1);
            if (!lane) {
                picked = winner;
                ids[dst + rank] = winner;
                values[dst + rank] = value;
            }
        }
        __syncthreads();
        if (rank < 15 && id == picked) {
            best = -FLT_MAX;
            id = -1;
#pragma unroll
            for (int j = 0; j < Items; ++j) {
                const int token = first + j * 256;
                if (token == picked) x[j] = -FLT_MAX;
                if (x[j] > best) {
                    best = x[j];
                    id = token;
                }
            }
        }
    }
}
#endif

static void fc_top16_parts(
    const float* logits, int32_t* ids, float* values, int rows, int vocab, cudaStream_t s
) {
    const dim3 grid(32, rows);
#if defined(FC_STRIX_HALO)
    if (vocab <= 16 * 256 * 32) {
        k_strix_top16_parts<16><<<grid, 256, 0, s>>>(logits, ids, values, vocab);
        return;
    }
    if (vocab <= 32 * 256 * 32) {
        k_strix_top16_parts<32><<<grid, 256, 0, s>>>(logits, ids, values, vocab);
        return;
    }
#endif
    k_topk16_stage1<<<grid, 256, 0, s>>>(logits, ids, values, vocab);
}

__global__ void k_topk16_stage2(
    const int32_t* __restrict__ part_ids,  // [M, 512]
    const float* __restrict__ part_vals,   // [M, 512]
    int32_t* __restrict__ out_ids,         // [M, 16]
    float* __restrict__ out_vals           // [M, 16]
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 (each thread owns 2 elements in registers!)
    const int lane = tid & 31, wid = tid >> 5;
    const int base = row * 512;
    float v0 = part_vals[base + tid],       v1 = part_vals[base + tid + 256];
    int32_t i0 = part_ids[base + tid],      i1 = part_ids[base + tid + 256];

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_win_i;

    for (int k = 0; k < 16; ++k) {
        bool pick1 = (v1 > v0) || (v1 == v0 && i1 < i0);
        float v = pick1 ? v1 : v0;
        int32_t idx = pick1 ? i1 : i0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(v, off, 32);
            int32_t oi = __shfl_xor(idx, off, 32);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { s_wv[wid] = v; s_wi[wid] = idx; }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? s_wv[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? s_wi[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor(wv, off, 8);
                int32_t oi = __shfl_xor(wi, off, 8);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                out_ids[row * 16 + k] = wi;
                out_vals[row * 16 + k] = wv;
                s_win_i = wi;
            }
        }
        __syncthreads();
        const int32_t win = s_win_i;
        if (i0 == win) v0 = -FLT_MAX;
        if (i1 == win) v1 = -FLT_MAX;
    }
}

// 10. Exact DFlash2 Greedy Selector Walk on GPU (1 CTA, 16 warps = 512 threads? No, 16 warps = 1 warp per candidate k=0..15!)
// Each warp k (0..15) computes score[k] = unary[step, k] + dot(succ[cand[step, k]], pred[prev_tok] * gate[step])!
// Takes < 10 us for all 7 draft steps!
__global__ void k_dflash2_selector_walk(
    const uint8_t* __restrict__ sel_prev_q8, // [n_vocab, rank=256] Q8_0 (row_bytes = 8 * 34 = 272)
    const uint8_t* __restrict__ sel_next_q8, // [n_vocab, rank=256] Q8_0
    const float* __restrict__ gate,          // [n_draft=7, rank=256]
    const int32_t* __restrict__ cand_ids,    // [n_draft=7, top_k=16]
    const float* __restrict__ cand_unary,    // [n_draft=7, top_k=16]
    int32_t anchor_tok,
    int32_t* __restrict__ draft_out,         // [n_draft=7]
    int n_draft, int top_k, int rank
) {
    // 16 warps (blockDim = (32, 16) = 512 threads): warp k owns candidate k!
    const int lane = threadIdx.x;
    const int k = threadIdx.y;
    const size_t rb = (size_t)(rank / 32) * 34;

    __shared__ float s_cond[256];
    __shared__ float s_scores[16];
    __shared__ int32_t s_prev;

    if (k == 0 && lane == 0) s_prev = anchor_tok;
    __syncthreads();

    for (int step = 0; step < n_draft; ++step) {
        const int32_t prev_id = s_prev;
        // First 8 warps? Even simpler: warp 0..7 each dequant 1 Q8_0 block (32 floats) of sel_prev[prev_id] * gate[step]!
        if (k < (rank >> 5)) {
            const uint8_t* blk = sel_prev_q8 + (size_t)prev_id * rb + k * 34;
            const float d = fc_load_f16_unaligned(blk);
            const int8_t q = (int8_t)blk[2 + lane];
            const int idx = (k << 5) + lane;
            s_cond[idx] = (d * (float)q) * gate[(size_t)step * rank + idx];
        }
        __syncthreads();

        // Now all 16 warps dot their candidate's sel_next[cand_id] row against s_cond[256] in parallel!
        if (k < top_k) {
            const int32_t cid = cand_ids[step * top_k + k];
            const float pair = fc_warp_dot_row(sel_next_q8 + (size_t)cid * rb, FC_TYPE_Q8_0, s_cond, rank, lane);
            if (lane == 0) {
                s_scores[k] = cand_unary[step * top_k + k] + pair;
            }
        }
        __syncthreads();

        if (k == 0 && lane == 0) {
            int best_k = 0;
            float best_s = s_scores[0];
            for (int j = 1; j < top_k; ++j) {
                if (s_scores[j] > best_s) { best_s = s_scores[j]; best_k = j; }
            }
            const int32_t chosen = cand_ids[step * top_k + best_k];
            float denom = 0.0f;
            for (int j = 0; j < top_k; ++j) denom += expf(s_scores[j] - best_s);
            draft_out[step] = chosen;
            ((float*)draft_out)[n_draft + step] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            s_prev = chosen;
        }
        __syncthreads();
    }
}

// 11. Batched Argmax for M rows of n_vocab logits
__global__ void k_argmax_batch_f32(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int n_vocab) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* lr = logits + (size_t)row * n_vocab;
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        float v = lr[i];
        if (v > bv) { bv = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffff, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31) == 0) { s_val[tid >> 5] = bv; s_idx[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = s_val[0]; int32_t fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) { fv = s_val[w]; fi = s_idx[w]; }
        }
        out_ids[row] = fi;
    }
}

// 12. Rollback replay helpers: advance conv_state [dim, hist] by n_commit steps from saved_inputs [M, stride]
__global__ void k_conv_state_advance(
    float* __restrict__ conv_state,   // [dim, hist] (initialized from pre-block snapshot!)
    const float* __restrict__ saved,  // [M, stride]
    int n_commit, int dim, int hist, int stride
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= dim) return;
    float* st = conv_state + (size_t)ch * hist;
    if (n_commit >= hist) {
        for (int i = 0; i < hist; ++i) {
            st[i] = saved[(size_t)(n_commit - hist + i) * stride + ch];
        }
    } else {
        // shift left by n_commit, fill tail with saved[0..n_commit]
        for (int i = 0; i < hist - n_commit; ++i) {
            st[i] = st[i + n_commit];
        }
        for (int i = 0; i < n_commit; ++i) {
            st[hist - n_commit + i] = saved[(size_t)i * stride + ch];
        }
    }
}


// V7C: Device-resident meta[3] = {pos_start, ctx_len, anchor_tok} variants for 100% Static DFlash2 CUDA Graph!
__global__ void k_dflash_qk_norm_rope_dmeta(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const int32_t* __restrict__ d_meta,
    int n_head, int n_kv, int head_dim,
    float rope_base, float eps
) {
    const int bidx = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int pos  = d_meta[0] + tok;
    const int half = head_dim / 2;
    const bool is_q = (bidx < n_head);
    const int h = is_q ? bidx : (bidx - n_head);
    float* vec = is_q ? (q + ((size_t)tok * n_head + h) * head_dim)
                      : (k + ((size_t)tok * n_kv + h) * head_dim);
    const float* wn = is_q ? q_norm : k_norm;
    __shared__ float s_buf[128];
    __shared__ float s_ws[2];
    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = vec[i];
        s_buf[i] = v;
        ss += v * v;
    }
    ss = fc_warp_sum(ss);
    if ((tid & 31) == 0) s_ws[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_ws[0] + s_ws[1]) / (float)head_dim + eps);
    for (int i = tid; i < head_dim; i += blockDim.x) s_buf[i] = s_buf[i] * inv * wn[i];
    __syncthreads();
    if (tid < half) {
        const float freq = powf(rope_base, -2.0f * (float)tid / (float)head_dim);
        const float theta = (float)pos * freq;
        float sn, cs; sincosf(theta, &sn, &cs);
        const float x0 = s_buf[tid], x1 = s_buf[tid + half];
        vec[tid]        = x0 * cs - x1 * sn;
        vec[tid + half] = x0 * sn + x1 * cs;
    }
}

__global__ void k_dflash_gqa_attn_128_dmeta(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    float* __restrict__ out,
    const int32_t* __restrict__ d_meta,
    int max_ctx, int swa_window, int n_head, int n_kv, int causal
) {
    constexpr int D = 128;
    constexpr int E = 4;
    constexpr int NW = 4;
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int kv_h = h / (n_head / n_kv);
    const int ctx_len = d_meta[1];

    const int cur_pos = ctx_len + tok;
    const int ctx_beg = max(0, cur_pos - swa_window + 1);
    const int ctx_cnt = max(0, ctx_len - ctx_beg);
    const int blk_cnt = causal ? (tok + 1) : gridDim.y;
    const int tot_cnt = ctx_cnt + blk_cnt;

    const float* q_ptr = q + ((size_t)tok * n_head + h) * D;
    const float scale = rsqrtf((float)D);
    float q_reg[E], acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e) { q_reg[e] = q_ptr[e * 32 + lane] * scale; acc[e] = 0.0f; }

    float m_max = -FLT_MAX, l_sum = 0.0f;
    for (int idx = wid; idx < tot_cnt; idx += NW) {
        float dot = 0.0f, v_reg[E];
        if (idx < ctx_cnt) {
            const int slot = (ctx_beg + idx) % max_ctx;
            const __half* kp = k_cache_f16 + ((size_t)slot * n_kv + kv_h) * D;
            const __half* vp = v_cache_f16 + ((size_t)slot * n_kv + kv_h) * D;
#pragma unroll
            for (int e = 0; e < E; ++e) { dot += q_reg[e] * __half2float(kp[e * 32 + lane]); v_reg[e] = __half2float(vp[e * 32 + lane]); }
        } else {
            const int b = idx - ctx_cnt;
            const float* kp = k_blk + ((size_t)b * n_kv + kv_h) * D;
            const float* vp = v_blk + ((size_t)b * n_kv + kv_h) * D;
#pragma unroll
            for (int e = 0; e < E; ++e) { dot += q_reg[e] * kp[e * 32 + lane]; v_reg[e] = vp[e * 32 + lane]; }
        }
        const float score = fc_warp_sum(dot);
        const float new_max = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float p_wt = expf(score - new_max);
        l_sum = l_sum * alpha + p_wt;
        m_max = new_max;
#pragma unroll
        for (int e = 0; e < E; ++e) acc[e] = acc[e] * alpha + p_wt * v_reg[e];
    }
    __shared__ float s_m[NW], s_l[NW], s_acc[NW][D];
    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
#pragma unroll
    for (int e = 0; e < E; ++e) s_acc[wid][e * 32 + lane] = acc[e];
    __syncthreads();
    if (wid == 0) {
        float g_m = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < NW; ++w) if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
        float g_l = 0.0f, sc[NW];
#pragma unroll
        for (int w = 0; w < NW; ++w) { sc[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f; g_l += s_l[w] * sc[w]; }
        const float inv_l = 1.0f / g_l;
        float* o_ptr = out + ((size_t)tok * n_head + h) * D;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const int idx = e * 32 + lane;
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) tot += s_acc[w][idx] * sc[w];
            o_ptr[idx] = tot * inv_l;
        }
    }
}

__global__ void k_dflash2_selector_walk_dmeta(
    const uint8_t* __restrict__ sel_prev_q8,
    const uint8_t* __restrict__ sel_next_q8,
    const float* __restrict__ gate,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ d_meta,
    int32_t* __restrict__ draft_out,
    int n_draft, int top_k, int rank
) {
    const int k = threadIdx.y;
    const int lane = threadIdx.x;
    const size_t rb = (size_t)(rank / 32) * 34;
    __shared__ float s_prev_row[256];
    __shared__ float s_scores[16];
    __shared__ int32_t s_prev;
    if (k == 0 && lane == 0) s_prev = d_meta[2];
    __syncthreads();
    for (int step = 0; step < n_draft; ++step) {
        const uint8_t* prow = sel_prev_q8 + (size_t)s_prev * rb;
        const float* g_row = gate + (size_t)step * rank;
        if (k < 8) {
            const uint8_t* blk = prow + k * 34;
            const float sc = fc_load_f16_unaligned(blk);
            s_prev_row[k * 32 + lane] = sc * (float)((int8_t)blk[2 + lane]) * g_row[k * 32 + lane];
        }
        __syncthreads();
        if (k < top_k) {
            const int32_t cid = cand_ids[step * top_k + k];
            const uint8_t* nrow = sel_next_q8 + (size_t)cid * rb;
            float acc = 0.0f;
            for (int b = 0; b < 8; ++b) {
                const uint8_t* blk = nrow + b * 34;
                const float sc = fc_load_f16_unaligned(blk);
                acc += sc * (float)((int8_t)blk[2 + lane]) * s_prev_row[b * 32 + lane];
            }
            const float dot = fc_warp_sum(acc);
            if (lane == 0) s_scores[k] = cand_vals[step * top_k + k] + dot;
        }
        __syncthreads();
        if (k == 0 && lane == 0) {
            int best_k = 0; float best_s = s_scores[0];
            for (int j = 1; j < top_k; ++j) if (s_scores[j] > best_s) { best_s = s_scores[j]; best_k = j; }
            const int32_t chosen = cand_ids[step * top_k + best_k];
            float denom = 0.0f;
            for (int j = 0; j < top_k; ++j) denom += expf(s_scores[j] - best_s);
            draft_out[step] = chosen;
            ((float*)draft_out)[n_draft + step] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            s_prev = chosen;
        }
        __syncthreads();
    }
}


// HIP_V5B: Fused RMSNorm + Q8_1 quant (register-cached r[8] for D=2048!)
__global__ void k_rms_norm_q8_1_f32(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, FcBlockQ8_1* __restrict__ qx, int D, float eps
) {
    const int tok = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t)tok * D;
    float* yr = y + (size_t)tok * D;
    FcBlockQ8_1* qd = qx + (size_t)tok * (D >> 5);
    __shared__ float s_sum[8];
    __shared__ float s_inv;
    if (D == 2048) {
        float r[8], ss = 0.0f;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int d = ((wid + it * 8) << 5) + lane;
            float v = xr[d]; r[it] = v; ss += v * v;
        }
        ss = fc_warp_sum(ss);
        if (lane == 0) s_sum[wid] = ss;
        __syncthreads();
        if (tid == 0) s_inv = rsqrtf((s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7]) / 2048.0f + eps);
        __syncthreads();
        const float inv = s_inv;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int b = wid + it * 8;
            const int d = (b << 5) + lane;
            const float val = r[it] * inv * w[d];
            if (y != nullptr) yr[d] = val;
            float amax = fabsf(val);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
            const float sc = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = __float2int_rn(val * id);
            const float sf = fc_warp_sum((float)q);
            qd[b].qs[lane] = (int8_t)q;
            if (lane == 0) qd[b].ds = __halves2half2(__float2half(sc), __float2half(sc * sf));
        }
        return;
    }
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) { float v = xr[i]; ss += v * v; }
    ss = fc_warp_sum(ss);
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (tid == 0) s_inv = rsqrtf((s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7]) / (float)D + eps);
    __syncthreads();
    const float inv = s_inv;
    const int nb = D >> 5;
    for (int b = wid; b < nb; b += 8) {
        const int d = (b << 5) + lane;
        const float val = xr[d] * inv * w[d];
        if (y != nullptr) yr[d] = val;
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
        const float sc = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * id);
        const float sf = fc_warp_sum((float)q);
        qd[b].qs[lane] = (int8_t)q;
        if (lane == 0) qd[b].ds = __halves2half2(__float2half(sc), __float2half(sc * sf));
    }
}

__global__ void k_dflash2_dyn_conv_q8_1(
    const float* __restrict__ x, const float* __restrict__ dyn, const float* __restrict__ base,
    FcBlockQ8_1* __restrict__ qx_out, int B, int embd, int kern, int group_size, int side
) {
    const int b = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const int ch = (b << 5) + lane;
    if (ch >= embd || t >= B) return;
    const int n_groups = embd / group_size;
    const int grp = ch / group_size;
    const int dyn_stride = 2 * kern * n_groups;
    const float* dyn_t = dyn + (size_t)t * dyn_stride + side * kern * n_groups;
    const float* base_s = base + (size_t)side * kern * embd;
    float val = 0.0f;
    for (int tap = 0; tap < kern; ++tap) {
        if (t >= tap) val += (dyn_t[tap * n_groups + grp] + base_s[tap * embd + ch]) * x[(size_t)(t - tap) * embd + ch];
    }
    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float sc = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(val * id);
    const float sf = fc_warp_sum((float)q);
    FcBlockQ8_1* qd = qx_out + (size_t)t * (embd >> 5) + b;
    qd->qs[lane] = (int8_t)q;
    if (lane == 0) qd->ds = __halves2half2(__float2half(sc), __float2half(sc * sf));
}

__global__ void k_dflash2_dyn_conv_add(
    const float* __restrict__ x, const float* __restrict__ dyn, const float* __restrict__ base,
    float* __restrict__ inout, int B, int embd, int kern, int group_size, int side
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int t  = blockIdx.y;
    if (ch >= embd || t >= B) return;
    const int n_groups = embd / group_size;
    const int grp = ch / group_size;
    const int dyn_stride = 2 * kern * n_groups;
    const float* dyn_t = dyn + (size_t)t * dyn_stride + side * kern * n_groups;
    const float* base_s = base + (size_t)side * kern * embd;
    float acc = 0.0f;
    for (int tap = 0; tap < kern; ++tap) {
        if (t >= tap) acc += (dyn_t[tap * n_groups + grp] + base_s[tap * embd + ch]) * x[(size_t)(t - tap) * embd + ch];
    }
    inout[(size_t)t * embd + ch] += acc;
}

template <bool USE_DMETA>
__global__ void k_dflash_gqa_attn_128_q8_1(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache_f16, const __half* __restrict__ v_cache_f16,
    const float* __restrict__ k_blk, const float* __restrict__ v_blk,
    FcBlockQ8_1* __restrict__ qx_out,
    int ctx_len_imm, const int32_t* __restrict__ d_meta,
    int max_ctx, int swa_window, int n_head, int n_kv, int causal
) {
    constexpr int D = 128, E = 4, NW = 4;
    const int h = blockIdx.x, tok = blockIdx.y, lane = threadIdx.x, wid = threadIdx.y;
    const int kv_h = h / (n_head / n_kv);
    const int ctx_len = USE_DMETA ? d_meta[1] : ctx_len_imm;
    const int cur_pos = ctx_len + tok;
    const int ctx_beg = max(0, cur_pos - swa_window + 1);
    const int ctx_cnt = max(0, ctx_len - ctx_beg);
    const int blk_cnt = causal ? (tok + 1) : gridDim.y;
    const int tot_cnt = ctx_cnt + blk_cnt;

    const float* q_ptr = q + ((size_t)tok * n_head + h) * D;
    const float scale = rsqrtf((float)D);
    float q_reg[E], acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e) { q_reg[e] = q_ptr[e * 32 + lane] * scale; acc[e] = 0.0f; }

    float m_max = -FLT_MAX, l_sum = 0.0f;
    for (int idx = wid; idx < tot_cnt; idx += NW) {
        float dot = 0.0f, v_reg[E];
        if (idx < ctx_cnt) {
            const int slot = (ctx_beg + idx) % max_ctx;
            const __half* kp = k_cache_f16 + ((size_t)slot * n_kv + kv_h) * D;
            const __half* vp = v_cache_f16 + ((size_t)slot * n_kv + kv_h) * D;
#pragma unroll
            for (int e = 0; e < E; ++e) { dot += q_reg[e] * __half2float(kp[e * 32 + lane]); v_reg[e] = __half2float(vp[e * 32 + lane]); }
        } else {
            const int b = idx - ctx_cnt;
            const float* kp = k_blk + ((size_t)b * n_kv + kv_h) * D;
            const float* vp = v_blk + ((size_t)b * n_kv + kv_h) * D;
#pragma unroll
            for (int e = 0; e < E; ++e) { dot += q_reg[e] * kp[e * 32 + lane]; v_reg[e] = vp[e * 32 + lane]; }
        }
        const float score = fc_warp_sum(dot);
        const float new_max = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float p_wt = expf(score - new_max);
        l_sum = l_sum * alpha + p_wt; m_max = new_max;
#pragma unroll
        for (int e = 0; e < E; ++e) acc[e] = acc[e] * alpha + p_wt * v_reg[e];
    }
    __shared__ float s_m[NW], s_l[NW], s_acc[NW][D];
    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
#pragma unroll
    for (int e = 0; e < E; ++e) s_acc[wid][e * 32 + lane] = acc[e];
    __syncthreads();
    if (wid == 0) {
        float g_m = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < NW; ++w) if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
        float g_l = 0.0f, sc[NW];
#pragma unroll
        for (int w = 0; w < NW; ++w) { sc[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f; g_l += s_l[w] * sc[w]; }
        const float inv_l = 1.0f / g_l;
        FcBlockQ8_1* qd = qx_out + ((size_t)tok * n_head + h) * E;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const int idx = e * 32 + lane;
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) tot += s_acc[w][idx] * sc[w];
            const float val = tot * inv_l;
            float amax = fabsf(val);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
            const float dsc = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int qv = __float2int_rn(val * id);
            const float sf = fc_warp_sum((float)qv);
            qd[e].qs[lane] = (int8_t)qv;
            if (lane == 0) qd[e].ds = __halves2half2(__float2half(dsc), __float2half(dsc * sf));
        }
    }
}

extern "C" {

static size_t df_row_bytes(int t, int K) {
    switch (t) {
        case FC_TYPE_F32:    return (size_t)K * 4;
        case FC_TYPE_F16:
        case FC_TYPE_BF16:   return (size_t)K * 2;
        case FC_TYPE_Q8_0:   return (size_t)(K / 32) * 34;
        case FC_TYPE_IQ4_NL: return (size_t)(K / 32) * 18;
        case FC_TYPE_Q4_K:   return (size_t)(K / 256) * 144;
        case FC_TYPE_Q5_K:   return (size_t)(K / 256) * 176;
        case FC_TYPE_Q6_K:   return (size_t)(K / 256) * 210;
        default: return 0;
    }
}

int fc_hc_stream_mean_tap(
    const float* res_hc, float* feat_out,
    int M, int embd, int hc, int n_taps, int tap_idx, void* stream
) {
    dim3 grid((embd + 255) / 256, M);
    k_hc_stream_mean_tap<<<grid, 256, 0, (cudaStream_t)stream>>>(res_hc, feat_out, embd, hc, n_taps, tap_idx);
    return (int)cudaGetLastError();
}

int fc_embed_lookup_plain(
    const void* tok_embd, int dtype, const int32_t* token_ids, float* out,
    int M, int embd, void* stream
) {
    k_embed_lookup_plain<<<M, 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)tok_embd, dtype, df_row_bytes(dtype, embd), token_ids, out, embd
    );
    return (int)cudaGetLastError();
}

int fc_rms_norm_f32(const float* x, const float* w, float* y, int M, int D, float eps, void* stream) {
    k_rms_norm_f32<<<M, 256, 0, (cudaStream_t)stream>>>(x, w, y, D, eps);
    return (int)cudaGetLastError();
}

int fc_add_inplace_f32(float* dst, const float* src, int n, void* stream) {
    k_add_inplace_f32<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dst, src, n);
    return (int)cudaGetLastError();
}

int fc_dflash2_dyn_conv(
    const float* x, const float* dyn, const float* base, float* out,
    int B, int embd, int kern, int group_size, int side, void* stream
) {
    dim3 grid((embd + 255) / 256, B);
    k_dflash2_dyn_conv<<<grid, 256, 0, (cudaStream_t)stream>>>(x, dyn, base, out, B, embd, kern, group_size, side);
    return (int)cudaGetLastError();
}

int fc_dflash_inject_kv(
    const float* k_in, const float* v_in, const float* k_norm,
    void* k_cache_f16, void* v_cache_f16,
    int M, int pos_start, int max_ctx, int n_kv, int head_dim, float rope_base, float eps, void* stream
) {
    dim3 grid(n_kv, M);
    k_dflash_inject_kv<<<grid, 64, 0, (cudaStream_t)stream>>>(
        k_in, v_in, k_norm, (__half*)k_cache_f16, (__half*)v_cache_f16,
        pos_start, max_ctx, n_kv, head_dim, rope_base, eps
    );
    return (int)cudaGetLastError();
}

int fc_dflash_qk_norm_rope(
    float* q_io, float* k_io, const float* q_norm, const float* k_norm,
    int B, int pos_start, int n_head, int n_kv, int head_dim, float rope_base, float eps, void* stream
) {
    dim3 grid(n_head + n_kv, B);
    k_dflash_qk_norm_rope<<<grid, 64, 0, (cudaStream_t)stream>>>(
        q_io, k_io, q_norm, k_norm, pos_start, n_head, n_kv, head_dim, rope_base, eps
    );
    return (int)cudaGetLastError();
}

int fc_dflash_gqa_attn(
    const float* q, const void* k_cache_f16, const void* v_cache_f16,
    const float* k_blk, const float* v_blk, float* out,
    int B, int ctx_len, int max_ctx, int swa_window, int n_head, int n_kv, int causal, void* stream
) {
    dim3 grid(n_head, B);
    dim3 block(32, 4);
    k_dflash_gqa_attn_128<<<grid, block, 0, (cudaStream_t)stream>>>(
        q, (const __half*)k_cache_f16, (const __half*)v_cache_f16,
        k_blk, v_blk, out, ctx_len, max_ctx, swa_window, n_head, n_kv, causal
    );
    return (int)cudaGetLastError();
}

int fc_dflash2_select_draft(
    const float* logits_draft,  // [n_draft, n_vocab]
    const void* sel_prev_q8,
    const void* sel_next_q8,
    const float* gate,          // [n_draft, rank]
    int32_t anchor_tok,
    int32_t* part_ids,          // scratch [n_draft * 512]
    float* part_vals,           // scratch [n_draft * 512]
    int32_t* cand_ids,          // scratch [n_draft * 16]
    float* cand_vals,           // scratch [n_draft * 16]
    int32_t* draft_out,         // [n_draft]
    int n_draft, int n_vocab, int top_k, int rank, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    fc_top16_parts(logits_draft, part_ids, part_vals, n_draft, n_vocab, s);
    k_topk16_stage2<<<n_draft, 256, 0, s>>>(part_ids, part_vals, cand_ids, cand_vals);
    dim3 block_w(32, 16);
    k_dflash2_selector_walk<<<1, block_w, 0, s>>>(
        (const uint8_t*)sel_prev_q8, (const uint8_t*)sel_next_q8,
        gate, cand_ids, cand_vals, anchor_tok, draft_out,
        n_draft, top_k, rank
    );
    return (int)cudaGetLastError();
}

// fc_argmax_batch_f32 moved to cuda/qwen4_ops.cu (64-CTA 2-stage parallel)

int fc_conv_state_advance(
    float* conv_state, const float* saved, int n_commit, int dim, int hist, int stride, void* stream
) {
    k_conv_state_advance<<<(dim + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        conv_state, saved, n_commit, dim, hist, stride
    );
    return (int)cudaGetLastError();
}

int fc_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream);
}


int fc_dflash_qk_norm_rope_dmeta(
    float* q, float* k, const float* q_norm, const float* k_norm,
    int M, const int32_t* d_meta, int n_head, int n_kv, int head_dim,
    float rope_base, float eps, void* stream
) {
    dim3 grid(n_head + n_kv, M);
    k_dflash_qk_norm_rope_dmeta<<<grid, 64, 0, (cudaStream_t)stream>>>(
        q, k, q_norm, k_norm, d_meta, n_head, n_kv, head_dim, rope_base, eps
    );
    return (int)cudaGetLastError();
}

int fc_dflash_gqa_attn_dmeta(
    const float* q, const void* k_cache_f16, const void* v_cache_f16,
    const float* k_blk, const float* v_blk, float* out,
    int B, const int32_t* d_meta, int max_ctx, int swa_window,
    int n_head, int n_kv, int causal, void* stream
) {
    dim3 grid(n_head, B);
    dim3 block(32, 4);
    k_dflash_gqa_attn_128_dmeta<<<grid, block, 0, (cudaStream_t)stream>>>(
        q, (const __half*)k_cache_f16, (const __half*)v_cache_f16, k_blk, v_blk, out,
        d_meta, max_ctx, swa_window, n_head, n_kv, causal
    );
    return (int)cudaGetLastError();
}

int fc_dflash2_select_draft_dmeta(
    const float* logits_draft, const void* sel_prev_q8, const void* sel_next_q8,
    const float* gate, const int32_t* d_meta,
    int32_t* part_ids, float* part_vals, int32_t* cand_ids, float* cand_vals, int32_t* draft_out,
    int n_draft, int n_vocab, int top_k, int rank, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    fc_top16_parts(logits_draft, part_ids, part_vals, n_draft, n_vocab, s);
    k_topk16_stage2<<<n_draft, 256, 0, s>>>(part_ids, part_vals, cand_ids, cand_vals);
    dim3 block_w(32, 16);
    k_dflash2_selector_walk_dmeta<<<1, block_w, 0, s>>>(
        (const uint8_t*)sel_prev_q8, (const uint8_t*)sel_next_q8,
        gate, cand_ids, cand_vals, d_meta, draft_out,
        n_draft, top_k, rank
    );
    return (int)cudaGetLastError();
}


int fc_rms_norm_q8_1_f32(const float* x, const float* w, float* y, void* qx, int M, int D, float eps, void* stream) {
    k_rms_norm_q8_1_f32<<<M, 256, 0, (cudaStream_t)stream>>>(x, w, y, (FcBlockQ8_1*)qx, D, eps);
    return (int)cudaGetLastError();
}
int fc_dflash2_dyn_conv_q8_1(const float* x, const float* dyn, const float* base, void* qx_out, int B, int embd, int kern, int group_size, int side, void* stream) {
    dim3 grid(embd >> 5, B);
    k_dflash2_dyn_conv_q8_1<<<grid, 32, 0, (cudaStream_t)stream>>>(x, dyn, base, (FcBlockQ8_1*)qx_out, B, embd, kern, group_size, side);
    return (int)cudaGetLastError();
}
int fc_dflash2_dyn_conv_add(const float* x, const float* dyn, const float* base, float* inout, int B, int embd, int kern, int group_size, int side, void* stream) {
    dim3 grid((embd + 255) / 256, B);
    k_dflash2_dyn_conv_add<<<grid, 256, 0, (cudaStream_t)stream>>>(x, dyn, base, inout, B, embd, kern, group_size, side);
    return (int)cudaGetLastError();
}
int fc_dflash_gqa_attn_q8_1(const float* q, const void* kc, const void* vc, const float* kb, const float* vb, void* qx_out, int B, int ctx_len, int max_ctx, int swa, int nh, int nkv, int causal, void* stream) {
    if (nh <= 32 && nkv > 0 && (nh % nkv) == 0 && (nh / nkv) <= 8 && B == 8) {
        int dev = 0; cudaGetDevice(&dev);
        if (!g_df_part_m[dev]) fc_init_dflash_attn_scratch_dev(dev);
        cudaStream_t st = (cudaStream_t)stream;
        k_dflash_gqa_splitk_p1<false><<<dim3(nkv, FC_DF_NS_MAX), dim3(32, 8), 0, st>>>(
            q, (const __half*)kc, (const __half*)vc, kb, vb,
            g_df_part_m[dev], g_df_part_l[dev], g_df_part_o[dev],
            ctx_len, nullptr, max_ctx, swa, nh, nkv, causal
        );
        k_dflash_gqa_splitk_p2_q8_1<false><<<dim3(nh, B), 32, 0, st>>>(
            g_df_part_m[dev], g_df_part_l[dev], g_df_part_o[dev],
            (FcBlockQ8_1*)qx_out, ctx_len, nullptr, swa, nh
        );
        return (int)cudaGetLastError();
    }
    k_dflash_gqa_attn_128_q8_1<false><<<dim3(nh, B), dim3(32, 4), 0, (cudaStream_t)stream>>>(q, (const __half*)kc, (const __half*)vc, kb, vb, (FcBlockQ8_1*)qx_out, ctx_len, nullptr, max_ctx, swa, nh, nkv, causal);
    return (int)cudaGetLastError();
}
int fc_dflash_gqa_attn_dmeta_q8_1(const float* q, const void* kc, const void* vc, const float* kb, const float* vb, void* qx_out, int B, const int32_t* d_meta, int max_ctx, int swa, int nh, int nkv, int causal, void* stream) {
    if (nh <= 32 && nkv > 0 && (nh % nkv) == 0 && (nh / nkv) <= 8 && B == 8) {
        int dev = 0; cudaGetDevice(&dev);
        if (!g_df_part_m[dev]) fc_init_dflash_attn_scratch_dev(dev);
        cudaStream_t st = (cudaStream_t)stream;
        k_dflash_gqa_splitk_p1<true><<<dim3(nkv, FC_DF_NS_MAX), dim3(32, 8), 0, st>>>(
            q, (const __half*)kc, (const __half*)vc, kb, vb,
            g_df_part_m[dev], g_df_part_l[dev], g_df_part_o[dev],
            0, d_meta, max_ctx, swa, nh, nkv, causal
        );
        k_dflash_gqa_splitk_p2_q8_1<true><<<dim3(nh, B), 32, 0, st>>>(
            g_df_part_m[dev], g_df_part_l[dev], g_df_part_o[dev],
            (FcBlockQ8_1*)qx_out, 0, d_meta, swa, nh
        );
        return (int)cudaGetLastError();
    }
    k_dflash_gqa_attn_128_q8_1<true><<<dim3(nh, B), dim3(32, 4), 0, (cudaStream_t)stream>>>(q, (const __half*)kc, (const __half*)vc, kb, vb, (FcBlockQ8_1*)qx_out, 0, d_meta, max_ctx, swa, nh, nkv, causal);
    return (int)cudaGetLastError();
}

} // extern "C" 

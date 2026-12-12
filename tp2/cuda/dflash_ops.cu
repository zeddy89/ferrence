#include "ferrence_cuda.h"
#include "quant_common.cuh"
#include "dflash_attn_flash.cuh"
#include "dflash_tree.cuh"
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
        } else if (dtype == FC_TYPE_Q6_K) {
            const int b = d >> 8;
            const int r = d & 255;
            const int half_idx = r >> 7;
            const int rem = r & 127;
            const int q_grp = rem >> 5;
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
// OPT-E2: Ultra-fast warp-shuffle Top-16 Stage 1 (1 barrier/k instead of 8!) + float4 initial pass + optional vocab_remap!
__global__ void k_topk16_stage1(
    const float* __restrict__ logits,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_vals,
    const int32_t* __restrict__ vocab_remap,
    int n_vocab
) {
    const int blk = blockIdx.x;  // 0..31
    const int row = blockIdx.y;  // 0..M-1
    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int wid = tid >> 5;    // 0..7

    const int chunk = (((n_vocab + 31) / 32) + 3) & ~3;
    const int start = blk * chunk;
    const int end = min(n_vocab, start + chunk);
    const float* lr = logits + (size_t)row * n_vocab;

    float best_v = -FLT_MAX;
    int32_t best_i = -1;
    // A non-multiple of four puts some rows on unaligned addresses.
    // Walk those rows in scalar strides and leave empty CTAs empty.
    const int end4 = (n_vocab & 3) ? start : end;
    for (int i = start + tid * 4; i < end4; i += 256 * 4) {
        const float4 v = *(const float4*)(lr + i);
        if (v.x > best_v) { best_v = v.x; best_i = i; }
        if (v.y > best_v) { best_v = v.y; best_i = i + 1; }
        if (v.z > best_v) { best_v = v.z; best_i = i + 2; }
        if (v.w > best_v) { best_v = v.w; best_i = i + 3; }
    }
    for (int i = end4 + tid; i < end; i += 256) {
        const float v = lr[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_picked[16];
    __shared__ int32_t s_win_i;

    for (int k = 0; k < 16; ++k) {
        float wv = best_v;
        int32_t wi = best_i;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, wv, off);
            int32_t oi = __shfl_xor_sync(0xffffffff, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_wv[wid] = wv; s_wi[wid] = wi; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_wv[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_wi[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffff, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_win_i = bi;
                s_picked[k] = bi;
                const int32_t mapped = (vocab_remap != nullptr && bi >= 0) ? vocab_remap[bi] : bi;
                part_ids[((size_t)row * 32 + blk) * 16 + k] = mapped;
                part_vals[((size_t)row * 32 + blk) * 16 + k] = bv;
            }
        }
        __syncthreads();
        const int32_t win_i = s_win_i;
        if (best_i == win_i) {
            best_v = -FLT_MAX;
            best_i = -1;
            for (int i = start + tid * 4; i < end4; i += 256 * 4) {
                const float4 v = *(const float4*)(lr + i);
                const float vs[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = i + c;
                    if (vs[c] > best_v) {
                        bool used = false;
                        for (int p = 0; p <= k; ++p) if (s_picked[p] == idx) { used = true; break; }
                        if (!used) { best_v = vs[c]; best_i = idx; }
                    }
                }
            }
            for (int i = end4 + tid; i < end; i += 256) {
                const float v = lr[i];
                if (v > best_v) {
                    bool used = false;
                    for (int p = 0; p <= k; ++p) if (s_picked[p] == i) { used = true; break; }
                    if (!used) { best_v = v; best_i = i; }
                }
            }
        }
    }
}

// OPT-E2: Parallel 256-thread warp-shuffle Top-16 Stage 2 (40 us -> ~3 us!)
__global__ void k_topk16_stage2(
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int base = row * 512;

    float v0 = part_vals[base + tid];
    int32_t i0 = part_ids[base + tid];
    float v1 = part_vals[base + tid + 256];
    int32_t i1 = part_ids[base + tid + 256];

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_wpos[8];
    __shared__ int32_t s_win_pos;

    for (int k = 0; k < 16; ++k) {
        float bv = (v0 >= v1) ? v0 : v1;
        int32_t bi = (v0 >= v1) ? i0 : i1;
        int32_t bpos = (v0 >= v1) ? tid : (tid + 256);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffff, bi, off);
            int32_t opos = __shfl_xor_sync(0xffffffff, bpos, off);
            if (ov > bv || (ov == bv && opos < bpos)) { bv = ov; bi = oi; bpos = opos; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; s_wpos[wid] = bpos; }
        __syncthreads();
        if (wid == 0) {
            float rv = (lane < 8) ? s_wv[lane] : -FLT_MAX;
            int32_t ri = (lane < 8) ? s_wi[lane] : -1;
            int32_t rpos = (lane < 8) ? s_wpos[lane] : 9999;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffff, rv, off);
                int32_t oi = __shfl_xor_sync(0xffffffff, ri, off);
                int32_t opos = __shfl_xor_sync(0xffffffff, rpos, off);
                if (ov > rv || (ov == rv && opos < rpos)) { rv = ov; ri = oi; rpos = opos; }
            }
            if (lane == 0) {
                s_win_pos = rpos;
                out_ids[row * 16 + k] = ri;
                out_vals[row * 16 + k] = rv;
            }
        }
        __syncthreads();
        const int wp = s_win_pos;
        if (wp == tid) v0 = -FLT_MAX;
        else if (wp == tid + 256) v1 = -FLT_MAX;
    }
}

#include "../common/dflash_sampling.cuh"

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
            s_prev = fc_df_select_step(s_scores, cand_ids + step * top_k, draft_out, step, n_draft, top_k, 0.0f, 1.0f, 0ULL);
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
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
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
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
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
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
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
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            const float dsc = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int qv = __float2int_rn(val * id);
            const float sf = fc_warp_sum((float)qv);
            qd[e].qs[lane] = (int8_t)qv;
            if (lane == 0) qd[e].ds = __halves2half2(__float2half(dsc), __float2half(dsc * sf));
        }
    }
}



#include "../common/dflash_selector.cuh"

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
    dim3 g1(32, n_draft);
    k_topk16_stage1<<<g1, 256, 0, s>>>(logits_draft, part_ids, part_vals, nullptr, n_vocab);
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
    dim3 g1(32, n_draft);
    k_topk16_stage1<<<g1, 256, 0, s>>>(logits_draft, part_ids, part_vals, nullptr, n_vocab);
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
    if (nh == 16 && nkv == 2 && B == 8) {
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
    if (nh == 16 && nkv == 2 && B == 8) {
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

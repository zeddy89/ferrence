#include "ferrence_cuda.h"
#include "quant_common.cuh"
#include <float.h>
#include "attn_flash.cuh"
#include "qsa_ops.cuh"
#include "topk_sample.cuh"
#if defined(FC_STRIX_HALO)
#include "strix_top16.cuh"
#endif
#include "attn_wmma.cuh"

// ======================== EMBEDDING LOOKUP ========================
// Grid: (M), Block: (256)
__global__ void k_embed_lookup_hc(
    const uint8_t* __restrict__ tok_embd,
    int dtype, size_t row_bytes,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ res_hc,
    int embd, int hc
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int id = token_ids[tok];
    const uint8_t* row = tok_embd + (size_t)id * row_bytes;
    float* out_base = res_hc + (size_t)tok * hc * embd;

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
        for (int c = 0; c < hc; ++c) {
            out_base[c * embd + d] = val;
        }
    }
}

// ======================== HYPER-CONNECTIONS ========================
// Grid: (hc, M), Block: (256)
__global__ void k_hc_norm(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_out,
    int embd, int hc, float eps
) {
    const int c = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const float* x = res_hc + ((size_t)tok * hc + c) * embd;
    const float* w = w_norm + (size_t)c * embd;
    float* out = xn_out + ((size_t)tok * hc + c) * embd;

    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int d = tid; d < embd; d += blockDim.x) {
        float v = x[d];
        ss += v * v;
    }
    ss = fc_warp_sum(ss);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / (float)embd + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];
    for (int d = tid; d < embd; d += blockDim.x) {
        out[d] = x[d] * inv_rms * w[d];
    }
}

// Grid: (M), Block: (256 + 32)
__global__ void k_hc_scale_silu_split(
    const float* __restrict__ lo_inject,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int lr, int hc, int has_inject
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = has_inject ? (lr + hc) : lr;
    if (tid >= stride) return;
    const float inv_hc = 1.0f / (float)hc;
    const float v = lo_inject[(size_t)tok * stride + tid] * inv_hc;
    if (tid < lr) {
        lo_out[(size_t)tok * lr + tid] = fc_silu(v);
    } else if (inject_out != nullptr) {
        inject_out[(size_t)tok * hc + (tid - lr)] = v;
    }
}

// Grid: (ceil(embd/256), M), Block: (256)
__global__ void k_hc_pre_mix(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    int embd, int hc
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= embd) return;
    float sum = 0.0f;
    const size_t base = (size_t)tok * hc * embd;
    for (int c = 0; c < hc; ++c) {
        const size_t idx = base + (size_t)c * embd + d;
        sum += xn[idx] * fc_sigmoid(gate[idx]);
    }
    mixed[(size_t)tok * embd + d] = sum / (float)hc;
}

// Grid: (ceil(embd/256), hc, M), Block: (256)
__global__ void k_hc_combine(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    int embd, int hc
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    const int tok = blockIdx.z;
    if (d >= embd) return;
    const float w = 2.0f * fc_sigmoid(inject[(size_t)tok * hc + c]);
    res_hc[((size_t)tok * hc + c) * embd + d] += block_out[(size_t)tok * embd + d] * w;
}

// ======================== PLE (LAYER 1) ========================
// Grid: (hc, M), Block: (256)
__global__ void k_ple_gate_norm(
    const float* __restrict__ key_in,
    const float* __restrict__ val_in,
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_qry,
    const float* __restrict__ w_norm_conv,
    float* __restrict__ gated_out,
    float* __restrict__ normed_out,
    int embd, int hc, float eps
) {
    const int c = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;

    const float* k_ptr = key_in + ((size_t)tok * hc + c) * embd;
    const float* h_ptr = res_hc + ((size_t)tok * hc + c) * embd;
    const float* v_ptr = val_in + (size_t)tok * embd;
    const float* wk = w_norm_key  + (size_t)c * embd;
    const float* wq = w_norm_qry  + (size_t)c * embd;
    const float* wc = w_norm_conv + (size_t)c * embd;

    __shared__ float s1[8], s2[8];
    __shared__ float s_inv_k, s_inv_q, s_gate, s_inv_g;
    float ss_k = 0.0f, ss_q = 0.0f;
    for (int d = tid; d < embd; d += blockDim.x) {
        float kv = k_ptr[d];
        float hv = h_ptr[d];
        ss_k += kv * kv;
        ss_q += hv * hv;
    }
    ss_k = fc_warp_sum(ss_k);
    ss_q = fc_warp_sum(ss_q);
    if ((tid & 31) == 0) {
        s1[tid >> 5] = ss_k;
        s2[tid >> 5] = ss_q;
    }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) { tk += s1[i]; tq += s2[i]; }
        s_inv_k = rsqrtf(tk / (float)embd + eps);
        s_inv_q = rsqrtf(tq / (float)embd + eps);
    }
    __syncthreads();
    const float inv_k = s_inv_k;
    const float inv_q = s_inv_q;

    // Dot product of normed key and normed query
    float dot = 0.0f;
    for (int d = tid; d < embd; d += blockDim.x) {
        float kn = k_ptr[d] * inv_k * wk[d];
        float qn = h_ptr[d] * inv_q * wq[d];
        dot += kn * qn;
    }
    dot = fc_warp_sum(dot);
    if ((tid & 31) == 0) s1[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) td += s1[i];
        float s = td / sqrtf((float)embd);
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        s_gate = fc_sigmoid(sgn * mag);
    }
    __syncthreads();
    const float gate = s_gate;

    // gated = v * gate, and simultaneously accumulate RMS for ple_norm_conv
    float* g_dst = gated_out  + ((size_t)tok * hc + c) * embd;
    float* n_dst = normed_out + ((size_t)tok * hc + c) * embd;
    float ss_g = 0.0f;
    for (int d = tid; d < embd; d += blockDim.x) {
        float gv = v_ptr[d] * gate;
        g_dst[d] = gv;
        ss_g += gv * gv;
    }
    ss_g = fc_warp_sum(ss_g);
    if ((tid & 31) == 0) s2[tid >> 5] = ss_g;
    __syncthreads();
    if (tid == 0) {
        float tg = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tg += s2[i];
        s_inv_g = rsqrtf(tg / (float)embd + eps);
    }
    __syncthreads();
    const float inv_g = s_inv_g;
    for (int d = tid; d < embd; d += blockDim.x) {
        n_dst[d] = g_dst[d] * inv_g * wc[d];
    }
}

// Dilated depthwise causal conv (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out
// Grid: (ceil(hc_dim/256)), Block: (256)
__global__ void k_ple_dilated_conv_add(
    float* __restrict__ res_hc,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const uint8_t* __restrict__ w_conv,    // F16/BF16/F32 [hc_dim, 4]
    int w_dtype,
    float* __restrict__ state,             // [hc_dim, hist=9], state[ch*9 + 0] is oldest (t-9), state[ch*9 + 8] is t-1
    int M, int hc_dim, int kern, int dil
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;

    const int hist = (kern - 1) * dil; // 9
    float w[4];
    if (w_dtype == FC_TYPE_BF16) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = fc_load_bf16_unaligned(w_conv + ((size_t)ch * 4 + k) * 2);
        }
    } else if (w_dtype == FC_TYPE_F32) {
        const float* wf = (const float*)w_conv;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = wf[(size_t)ch * 4 + k];
        }
    } else {
        const __half* wh = (const __half*)w_conv;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = __half2float(wh[(size_t)ch * 4 + k]);
        }
    }
    float buf[10]; // [0..8] history + [9] current
    float* st = state + (size_t)ch * hist;
#pragma unroll
    for (int i = 0; i < 9; ++i) buf[i] = st[i];

    for (int t = 0; t < M; ++t) {
        const size_t idx = (size_t)t * hc_dim + ch;
        buf[9] = normed[idx];
        // out = sum_{k=0..3} w[k] * buf[k * dil]
        // k=0 -> buf[0] (t-9), k=1 -> buf[3] (t-6), k=2 -> buf[6] (t-3), k=3 -> buf[9] (t)
        float acc = w[0] * buf[0] + w[1] * buf[3] + w[2] * buf[6] + w[3] * buf[9];
        float conv_out = fc_silu(acc);
        res_hc[idx] += gated[idx] + conv_out;
        // shift history left by 1
#pragma unroll
        for (int i = 0; i < 9; ++i) buf[i] = buf[i + 1];
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) st[i] = buf[i];
}

// ======================== GDN LINEAR ATTENTION ========================
// Step 1: Causal conv1d (k=4) + SiLU
// Grid: (ceil(qkv_dim/256)), Block: (256)
__global__ void k_gdn_conv_silu_io(
    const float* __restrict__ qkv_z,
    const float* __restrict__ conv_w, // [qkv_dim, 4]
    const float* __restrict__ conv_state_in,  // [qkv_dim, 3]
    float* __restrict__ conv_state_out,       // [qkv_dim, 3] (may alias conv_state_in)
    float* __restrict__ qkv_out,      // [M, qkv_dim]
    int M, int qkv_dim, int total_qkvz_dim
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= qkv_dim) return;

    float w0 = conv_w[ch * 4 + 0];
    float w1 = conv_w[ch * 4 + 1];
    float w2 = conv_w[ch * 4 + 2];
    float w3 = conv_w[ch * 4 + 3];

    const float* st_in = conv_state_in + (size_t)ch * 3;
    float s0 = st_in[0], s1 = st_in[1], s2 = st_in[2];

    for (int t = 0; t < M; ++t) {
        float x = qkv_z[(size_t)t * total_qkvz_dim + ch];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[(size_t)t * qkv_dim + ch] = fc_silu(y);
        s0 = s1; s1 = s2; s2 = x;
    }
    float* st_out = conv_state_out + (size_t)ch * 3;
    st_out[0] = s0; st_out[1] = s1; st_out[2] = s2;
}

// Fused Step 1a+1b: Conv1D + SiLU + in-place Q/K L2-norm (head_dim=128 -> 2 heads per 256-thread CTA!)
template<bool Tiled = false>
__global__ void k_gdn_conv_silu_l2_128_io(
    const float* __restrict__ qkv_z,
    const float* __restrict__ conv_w,
    const float* conv_state_in,
    float* conv_state_out,
    float* __restrict__ qkv_out,
    int M, int qkv_dim, int total_qkvz_dim, int qk_dim, float eps
) {
    // Four taps only need three raw inputs from the preceding tile.
    // Long prompts can run these tiles in parallel across workgroups.
    const int begin = Tiled ? blockIdx.y * 4 : 0;
    const int end = Tiled ? min(begin + 4, M) : M;
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int h_local = threadIdx.x >> 7;
    const int w_in_h  = (threadIdx.x >> 5) & 3;
    const int lane    = threadIdx.x & 31;
    const bool is_qk  = (blockIdx.x * 256 < qk_dim);

    __shared__ float s_wsum[2][4];

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    if (ch < qkv_dim) {
        w0 = conv_w[ch * 4 + 0];
        w1 = conv_w[ch * 4 + 1];
        w2 = conv_w[ch * 4 + 2];
        w3 = conv_w[ch * 4 + 3];
        if (begin == 0) {
            const float* st_in = conv_state_in + (size_t)ch * 3;
            s0 = st_in[0]; s1 = st_in[1]; s2 = st_in[2];
        } else {
            const float* prev = qkv_z + (size_t)(begin - 3) * total_qkvz_dim + ch;
            s0 = prev[0];
            s1 = prev[total_qkvz_dim];
            s2 = prev[2 * total_qkvz_dim];
        }
    }

    for (int t = begin; t < end; ++t) {
        float v = 0.0f;
        if (ch < qkv_dim) {
            float x = qkv_z[(size_t)t * total_qkvz_dim + ch];
            float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
            v = fc_silu(y);
            s0 = s1; s1 = s2; s2 = x;
        }
        if (is_qk) {
            float w_ss = fc_warp_sum(v * v);
            if (lane == 0) s_wsum[h_local][w_in_h] = w_ss;
            __syncthreads();
            float head_ss = s_wsum[h_local][0] + s_wsum[h_local][1] + s_wsum[h_local][2] + s_wsum[h_local][3];
            v *= rsqrtf(head_ss + eps);
            __syncthreads();
        }
        if (ch < qkv_dim) {
            // Interleave each group of four rows in Q and K so lane i
            // loads i, i+8, i+16 and i+24 in one aligned transaction.
            int dst = ch;
            if constexpr (Tiled) {
                if (is_qk) dst = (ch & ~31) + (lane & 7) * 4 + (lane >> 3);
            }
            qkv_out[(size_t)t * qkv_dim + dst] = v;
        }
    }
    // State can alias. Only the thread which read the initial history
    // may advance it, even if the tail workgroup finishes first.
    if (begin == 0 && ch < qkv_dim) {
        float* st_out = conv_state_out + (size_t)ch * 3;
        if constexpr (Tiled) {
            const float* tail = qkv_z + (size_t)(M - 3) * total_qkvz_dim + ch;
            st_out[0] = tail[0];
            st_out[1] = tail[total_qkvz_dim];
            st_out[2] = tail[2 * total_qkvz_dim];
        } else {
            st_out[0] = s0; st_out[1] = s1; st_out[2] = s2;
        }
    }
}

// Step 1b: L2-norm Q (16 heads x 128) and K (16 heads x 128) in-place inside qkv_out
// Grid: (2 * n_k_heads, M), Block: (32)
__global__ void k_gdn_l2_norm_qk(
    float* __restrict__ qkv_out,
    int qkv_dim, int n_k_heads, int head_dim, float eps
) {
    const int h_all = blockIdx.x; // 0..31 (0..15=Q, 16..31=K)
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    float* vec = qkv_out + (size_t)tok * qkv_dim + (size_t)h_all * head_dim;

    float ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = vec[i];
        ss += v * v;
    }
    const float inv_norm = rsqrtf(fc_warp_sum(ss) + eps);
    for (int i = lane; i < head_dim; i += 32) {
        vec[i] *= inv_norm;
    }
}

// Step 2: Beta & Alpha activations
// Grid: (M), Block: (32)
__global__ void k_gdn_beta_alpha(
    const float* __restrict__ ba,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_a,
    float* __restrict__ beta_out,
    float* __restrict__ gate_out,
    int n_v_heads
) {
    const int tok = blockIdx.x;
    const int h = threadIdx.x;
    if (h >= n_v_heads) return;
    const float b_raw = ba[(size_t)tok * (2 * n_v_heads) + h];
    const float a_raw = ba[(size_t)tok * (2 * n_v_heads) + n_v_heads + h];
    beta_out[(size_t)tok * n_v_heads + h] = fc_sigmoid(b_raw);
    const float ab = a_raw + ssm_dt[h];
    // numerically stable softplus(ab)
    const float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
    gate_out[(size_t)tok * n_v_heads + h] = sp * ssm_a[h];
}

// Step 3: Exact Gated Delta Net recurrence matching llama.cpp gated_delta_net_cuda<128>
// Each warp owns 4 columns (cols_per_warp=4, lanes_per_col=8, rows_per_lane=16).
// 4 warps/CTA -> 16 cols/CTA -> 8 CTAs per head -> 32 * 8 = 256 CTAs total!
// Grid: (n_v_heads=32, 8), Block: (32, 4)
template<bool Packed = false>
__global__ void k_gdn_recurrence_128_io(
    const float* __restrict__ qkv_conv, // [M, 8192]
    const float* __restrict__ gate,     // [M, 32]
    const float* __restrict__ beta,     // [M, 32]
    const float* state_in, // [32, 128 (col), 128 (row)]
    float* state_out,      // [32, 128 (col), 128 (row)] (may alias state_in)
    float* __restrict__ out,            // [M, 32, 128]
    int M, int n_k_heads, int n_v_heads
) {
    constexpr int S_v = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8;
    constexpr int rows_per_lane = 16;

    const int h = blockIdx.x;
    const int h_qk = h % n_k_heads; // matches llama.cpp fastmodulo(h_idx, neqk1_magic)
    const int lane = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane % lanes_per_col;
    const int col = (blockIdx.y * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const float* st_in_col = state_in + ((size_t)h * S_v + col) * S_v;
    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = st_in_col[r * lanes_per_col + lane_in_col];
    }

    const float scale = rsqrtf((float)S_v);
    const int qkv_stride = (2 * n_k_heads + n_v_heads) * S_v;
    const int k_base = n_k_heads * S_v;
    const int v_base = 2 * n_k_heads * S_v;

    for (int t = 0; t < M; ++t) {
        const float* q_t = qkv_conv + (size_t)t * qkv_stride + h_qk * S_v;
        const float* k_t = qkv_conv + (size_t)t * qkv_stride + k_base + h_qk * S_v;
        const float* v_t = qkv_conv + (size_t)t * qkv_stride + v_base + h * S_v;

        const float g_val = expf(gate[(size_t)t * n_v_heads + h]);
        const float b_val = beta[(size_t)t * n_v_heads + h];

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
        if constexpr (Packed) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r += 4) {
                const int i = r * lanes_per_col + lane_in_col * 4;
                const float4 k = *(const float4*)(k_t + i);
                const float4 q = *(const float4*)(q_t + i);
                __builtin_memcpy(k_reg + r, &k, 16);
                __builtin_memcpy(q_reg + r, &q, 16);
            }
        }
        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            if constexpr (!Packed) {
                const int i = r * lanes_per_col + lane_in_col;
                k_reg[r] = k_t[i];
                q_reg[r] = q_t[i];
            }
            kv_shard += s_shard[r] * k_reg[r];
        }
        // reduce within 8-lane segment
#pragma unroll
        for (int off = lanes_per_col / 2; off > 0; off >>= 1) {
            kv_shard += __shfl_xor_sync(0xffffffff, kv_shard, off, lanes_per_col);
        }
        const float delta_col = (v_t[col] - g_val * kv_shard) * b_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            if constexpr (Packed) {
                s_shard[r] = fmaf(g_val, s_shard[r], k_reg[r] * delta_col);
            } else {
                s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            }
            attn_partial += s_shard[r] * q_reg[r];
        }
#pragma unroll
        for (int off = lanes_per_col / 2; off > 0; off >>= 1) {
            attn_partial += __shfl_xor_sync(0xffffffff, attn_partial, off, lanes_per_col);
        }
        if (lane_in_col == 0) {
            out[((size_t)t * n_v_heads + h) * S_v + col] = attn_partial * scale;
        }
    }

#if defined(FC_STRIX_HALO)
    // The single-user verifier replays precisely the committed prefix.
    if (!state_out) return;
#endif
    float* st_out_col = state_out + ((size_t)h * S_v + col) * S_v;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        st_out_col[r * lanes_per_col + lane_in_col] = s_shard[r];
    }
}

#if defined(FC_STRIX_HALO)
// Keep the transient packed Q,K layout private to these two launches.
// Decode, verify, replay and the ordinary kernel APIs use row-major data.
extern "C" int fc_strix_gdn_prefill(
    const float* qkv_z, const float* weights, float* history, float* scratch,
    const float* gate, const float* beta, float* state, float* out,
    int m, int nk, int nv, int stride, float eps, void* stream
) {
    const int dim = (2 * nk + nv) * 128;
    if (m < 4 || nk <= 0 || nv <= 0 || stride < dim) return (int)hipErrorInvalidValue;
    const auto s = (cudaStream_t)stream;
    const dim3 grid((dim + 255) / 256, (m + 3) / 4);
    k_gdn_conv_silu_l2_128_io<true><<<grid, 256, 0, s>>>(
        qkv_z, weights, history, history, scratch, m, dim, stride, nk * 256, eps);
    k_gdn_recurrence_128_io<true><<<dim3(nv, 8), dim3(32, 4), 0, s>>>(
        scratch, gate, beta, state, state, out, m, nk, nv);
    return (int)cudaGetLastError();
}

// Matches ReplayLayer in src/engine/strix.rs. All addresses remain stable
// for the life of the verifier, including across checkpoint restores.
struct FcReplayLayer {
    float* state;
    float* conv;
    const float* raw;
    const float* qkv;
    const float* gate;
    const float* beta;
};

// Replay only committed GDN updates. One launch per stage reads the
// saved QKV rows and emits state without recomputing discarded outputs.
// The eight-lane reduction order must match k_gdn_recurrence_128_io.
static __global__ void k_strix_replay(
    const FcReplayLayer* layers, int m, int nk, int nv, int stride
) {
    const auto& layer = layers[blockIdx.z];
    const int h = blockIdx.x;
    const int col = (blockIdx.y * 4 + threadIdx.y) * 4 + threadIdx.x / 8;
    const int lane = threadIdx.x & 7;
    const int dim = (2 * nk + nv) * 128;
    float* state = layer.state + (h * 128 + col) * 128 + lane;
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = state[8 * r];
    for (int t = 0; t < m; ++t) {
        const float* row = layer.qkv + t * dim;
        const float* key = row + (nk + h % nk) * 128 + lane;
        const float value = row[(2 * nk + h) * 128 + col];
        const float g = expf(layer.gate[t * nv + h]);
        float dot = 0.f;
#pragma unroll
        for (int r = 0; r < 16; ++r) dot += acc[r] * key[8 * r];
#pragma unroll
        for (int off = 4; off; off >>= 1) dot += __shfl_xor(dot, off, 8);
        const float delta = (value - g * dot) * layer.beta[t * nv + h];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            // Match the gfx1151 contraction order under -ffast-math.
            acc[r] = fmaf(g, acc[r], key[8 * r] * delta);
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) state[8 * r] = acc[r];

    // No recurrence uses the raw convolution history. Each participating
    // thread advances one channel in increasing order, including m < 3.
    const int ch = ((blockIdx.y * nv + h) * 4 + threadIdx.y) * 32 + threadIdx.x;
    if (ch < dim) {
        float* hist = layer.conv + 3 * ch;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int t = m + j - 3;
            hist[j] = t < 0 ? hist[t + 3] : layer.raw[t * stride + ch];
        }
    }
}

extern "C" int fc_strix_recover(
    const FcReplayLayer* layers, int count, int m, int nk, int nv, int stride, void* stream
) {
    k_strix_replay<<<dim3(nv, 8, count), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        layers, m, nk, nv, stride);
    return (int)cudaGetLastError();
}
#endif

// Step 4: GDN output RMSNorm * sigmoid(z)
// Grid: (n_v_heads=32, M), Block: (32)
__global__ void k_gdn_norm_sigmoid_gate(
    const float* __restrict__ gdn_out,
    const float* __restrict__ qkv_z,
    const float* __restrict__ ssm_norm,
    float* __restrict__ out,
    int n_v_heads, int head_dim, int z_offset, int qkvz_stride, float eps
) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;

    const float* x = gdn_out + ((size_t)tok * n_v_heads + h) * head_dim;
    const float* z = qkv_z   + (size_t)tok * qkvz_stride + z_offset + h * head_dim;
    float* dst     = out     + ((size_t)tok * n_v_heads + h) * head_dim;

    float ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = x[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(fc_warp_sum(ss) / (float)head_dim + eps);
    for (int i = lane; i < head_dim; i += 32) {
        dst[i] = (x[i] * inv_rms * ssm_norm[i]) * fc_sigmoid(z[i]);
    }
}

// ======================== FULL ATTENTION (GQA + IMRoPE) ========================
// Grid: (n_head + n_head_kv, M), Block: (64)
// Handles Q extraction + gate split + Q/K RMSNorm + half-split IMRoPE(64/256) + FP16 KV store
__global__ void k_attn_prep_qk_store_kv(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    __half* __restrict__ k_cache_f16,
    __half* __restrict__ v_cache_f16,
    int pos_start, int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, FcKvSpillArg sp
) {
    const int bidx = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 (2 warps)
    const int pos = pos_start + tok;
    const int half_rot = rope_dim / 2; // 32

    __shared__ float s_buf[256];
    __shared__ float s_wsum[2];

    if (bidx < n_head) {
        const int h = bidx;
        const float* q_src = q_full + (size_t)tok * n_head * 2 * head_dim + h * 2 * head_dim;
        const float* g_src = q_src + head_dim;
        float* g_dst = gate_out + ((size_t)tok * n_head + h) * head_dim;
        float* q_dst = q_out    + ((size_t)tok * n_head + h) * head_dim;

        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            float v = q_src[i];
            s_buf[i] = v;
            ss += v * v;
            g_dst[i] = g_src[i];
        }
        ss = fc_warp_sum(ss);
        if ((tid & 31) == 0) s_wsum[tid >> 5] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf((s_wsum[0] + s_wsum[1]) / (float)head_dim + eps);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            s_buf[i] = s_buf[i] * inv_rms * q_norm[i];
        }
        __syncthreads();

        // Partial half-split IMRoPE on dims 0..rope_dim (pair (i, i + half_rot))
        if (tid < half_rot) {
            const float freq = powf(rope_base, -2.0f * (float)tid / (float)rope_dim);
            const float theta = (float)pos * freq;
            float s, c;
            sincosf(theta, &s, &c);
            const float x0 = s_buf[tid];
            const float x1 = s_buf[tid + half_rot];
            q_dst[tid]            = x0 * c - x1 * s;
            q_dst[tid + half_rot] = x0 * s + x1 * c;
        }
        for (int i = rope_dim + tid; i < head_dim; i += blockDim.x) {
            q_dst[i] = s_buf[i];
        }
    } else {
        const int kh = bidx - n_head;
        const float* k_src = k_in + ((size_t)tok * n_head_kv + kh) * head_dim;
        const float* v_src = v_in + ((size_t)tok * n_head_kv + kh) * head_dim;
        __half* k_dst = fc_kv_row_mut(k_cache_f16, (__half*)sp.k_spill, sp.vram_ctx, pos, n_head_kv, kh, head_dim);
        __half* v_dst = fc_kv_row_mut(v_cache_f16, (__half*)sp.v_spill, sp.vram_ctx, pos, n_head_kv, kh, head_dim);

        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            float v = k_src[i];
            s_buf[i] = v;
            ss += v * v;
            v_dst[i] = __float2half(v_src[i]);
        }
        ss = fc_warp_sum(ss);
        if ((tid & 31) == 0) s_wsum[tid >> 5] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf((s_wsum[0] + s_wsum[1]) / (float)head_dim + eps);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            s_buf[i] = s_buf[i] * inv_rms * k_norm[i];
        }
        __syncthreads();

        if (tid < half_rot) {
            const float freq = powf(rope_base, -2.0f * (float)tid / (float)rope_dim);
            const float theta = (float)pos * freq;
            float s, c;
            sincosf(theta, &s, &c);
            const float x0 = s_buf[tid];
            const float x1 = s_buf[tid + half_rot];
            k_dst[tid]            = __float2half(x0 * c - x1 * s);
            k_dst[tid + half_rot] = __float2half(x0 * s + x1 * c);
        }
        for (int i = rope_dim + tid; i < head_dim; i += blockDim.x) {
            k_dst[i] = __float2half(s_buf[i]);
        }
    }
}

// Parallel 8-warp/head Causal GQA FlashDecode + Fused Sigmoid Output Gate!
// Each of the 8 warps processes 1/8 of the KV timeline, then merges online-softmax (m, l, acc) in smem!
// Grid: (n_head, M), Block: (32, 8)
__global__ void k_attn_gqa_causal_gated_256(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    float* __restrict__ out,
    int pos_start, int n_head, int n_head_kv, FcKvSpillArg sp
) {
    constexpr int D = 256;
    constexpr int E = 8; // 256 / 32
    constexpr int NW = 8;

    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int kv_h = h / (n_head / n_head_kv);
    const int seq_len = pos_start + tok + 1;

    const float* q_ptr = q    + ((size_t)tok * n_head + h) * D;
    const float* g_ptr = gate + ((size_t)tok * n_head + h) * D;
    float* o_ptr       = out  + ((size_t)tok * n_head + h) * D;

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

    const int kv_vctx = sp.vram_ctx;
    const __half* k_spill_f16 = (const __half*)sp.k_spill;
    const __half* v_spill_f16 = (const __half*)sp.v_spill;
    for (int p = wid; p < seq_len; p += NW) {
        const __half* k_ptr = fc_kv_row_const(k_cache_f16, k_spill_f16, kv_vctx, p, n_head_kv, kv_h, D);
        const __half* v_ptr = fc_kv_row_const(v_cache_f16, v_spill_f16, kv_vctx, p, n_head_kv, kv_h, D);

        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            dot += q_reg[e] * __half2float(k_ptr[e * 32 + lane]);
        }
        const float score = fc_warp_sum(dot);
        const float new_max = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float p_wt  = expf(score - new_max);
        l_sum = l_sum * alpha + p_wt;
        m_max = new_max;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            acc[e] = acc[e] * alpha + p_wt * __half2float(v_ptr[e * 32 + lane]);
        }
    }

    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_acc[NW][D];

    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
#pragma unroll
    for (int e = 0; e < E; ++e) {
        s_acc[wid][e * 32 + lane] = acc[e];
    }
    __syncthreads();

    // Warp 0 reduces across the NW warps
    if (wid == 0) {
        float g_m = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
        }
        float g_l = 0.0f;
        float w_scale[NW];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f;
            w_scale[w] = sc;
            g_l += s_l[w] * sc;
        }
        const float inv_l = 1.0f / g_l;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const int idx = e * 32 + lane;
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                tot += s_acc[w][idx] * w_scale[w];
            }
            o_ptr[idx] = (tot * inv_l) * fc_sigmoid(g_ptr[idx]);
        }
    }
}

// ======================== MoE ROUTER (TOP-8 SOFTMAX) ========================
// Grid: (M), Block: (256)
__global__ void k_moe_router_topk(
    const float* __restrict__ logits,
    int32_t* __restrict__ expert_ids,
    float* __restrict__ expert_weights,
    int n_expert, int top_k
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_probs[512];
    __shared__ float s_red[8];
    __shared__ float s_max_v, s_inv_tot;

    const float* row = logits + (size_t)tok * n_expert;
    float wmax = -FLT_MAX;
    for (int i = tid; i < n_expert; i += 256) wmax = fmaxf(wmax, row[i]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffff, wmax, off));
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = wmax;
    __syncthreads();
    if (tid == 0) {
        float m = -FLT_MAX;
        for (int i = 0; i < (blockDim.x >> 5); ++i) m = fmaxf(m, s_red[i]);
        s_max_v = m;
    }
    __syncthreads();
    const float max_v = s_max_v;

    float ex_sum = 0.0f;
    for (int i = tid; i < n_expert; i += 256) {
        float ev = expf(row[i] - max_v);
        s_probs[i] = ev;
        ex_sum += ev;
    }
    float wsum = fc_warp_sum(ex_sum);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += s_red[i];
        s_inv_tot = 1.0f / tot;
    }
    __syncthreads();
    for (int i = tid; i < n_expert; i += 256) s_probs[i] *= s_inv_tot;
    __syncthreads();

    if (tid == 0) {
        int32_t* ids_out = expert_ids + (size_t)tok * top_k;
        float*   wts_out = expert_weights + (size_t)tok * top_k;
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_p = -1.0f;
            int best_i = 0;
            for (int e = 0; e < n_expert; ++e) {
                float p = s_probs[e];
                if (p > best_p) {
                    best_p = p;
                    best_i = e;
                }
            }
            ids_out[k] = best_i;
            wts_out[k] = best_p;
            w_sum += best_p;
            s_probs[best_i] = -2.0f;
        }
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            wts_out[k] *= inv_w;
        }
    }
}

__global__ void k_moe_router_topk_512_10(
    const float* __restrict__ logits,
    int32_t* __restrict__ expert_ids,
    float* __restrict__ expert_weights
) {
    const int tok = blockIdx.x;
    const int lane = threadIdx.x;
    const float* row = logits + (size_t)tok * 512;
    float p[16];
    float mx = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        p[i] = row[i * 32 + lane];
        mx = fmaxf(mx, p[i]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    float sm = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        p[i] = expf(p[i] - mx);
        sm += p[i];
    }
    const float inv_s = 1.0f / fc_warp_sum(sm);
#pragma unroll
    for (int i = 0; i < 16; ++i) p[i] *= inv_s;

    int32_t ids[10];
    float wts[10];
    float w_sum = 0.0f;
    for (int k = 0; k < 10; ++k) {
        float lv = -1.0f;
        int li = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (p[i] > lv) { lv = p[i]; li = i * 32 + lane; }
        }
        float bv = lv;
        int bi = li;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, off);
            int   oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        ids[k] = bi;
        wts[k] = bv;
        w_sum += bv;
        if ((bi & 31) == lane) p[bi >> 5] = -2.0f;
    }
    if (lane < 10) {
        expert_ids[(size_t)tok * 10 + lane] = ids[lane];
        expert_weights[(size_t)tok * 10 + lane] = wts[lane] * (w_sum > 0.0f ? (1.0f / w_sum) : 1.0f);
    }
}


// V6B: 1-warp register-resident softmax + top-8 selection for n_expert=256, top_k=8 (0 smem, 0 syncthreads!)
__global__ void k_moe_router_topk_256_8(
    const float* __restrict__ logits,
    int32_t* __restrict__ expert_ids,
    float* __restrict__ expert_weights
) {
    const int tok = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const float* row = logits + (size_t)tok * 256;

    float v[8];
    float lmax = -FLT_MAX;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = row[lane + (j << 5)];
        v[j] = x;
        lmax = fmaxf(lmax, x);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffff, lmax, off));

    float p[8];
    float lsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float e = expf(v[j] - lmax);
        p[j] = e;
        lsum += e;
    }
    lsum = fc_warp_sum(lsum);
    const float inv_sum = 1.0f / lsum;
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] *= inv_sum;

    int32_t* ids_out = expert_ids + (size_t)tok * 8;
    float*   wts_out = expert_weights + (size_t)tok * 8;
    float w_sum = 0.0f;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bp = -2.0f;
        int bi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (p[j] > bp) {
                bp = p[j];
                bi = lane + (j << 5);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float op = __shfl_xor_sync(0xffffffff, bp, off);
            int   oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (op > bp || (op == bp && oi < bi)) { bp = op; bi = oi; }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((lane + (j << 5)) == bi) p[j] = -2.0f;
        }
        if (lane == 0) {
            ids_out[k] = bi;
            wts_out[k] = bp;
            w_sum += bp;
        }
    }
    if (lane == 0) {
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) wts_out[k] *= inv_w;
    }
}

// V6B: 64-CTA 2-stage parallel argmax for M<=64 rows of n_vocab logits (314us -> ~15us!)
static float*   g_argmax_vals[8] = { nullptr };
static int32_t* g_argmax_ids[8]  = { nullptr };

extern "C" void fc_init_argmax_scratch_dev(int dev) {
    if (!g_argmax_vals[dev]) {
        cudaSetDevice(dev);
        cudaMalloc(&g_argmax_vals[dev], 64 * 64 * sizeof(float));
        cudaMalloc(&g_argmax_ids[dev],  64 * 64 * sizeof(int32_t));
    }
}

__global__ void k_argmax_p1(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int n_vocab
) {
    const int chunk = blockIdx.x;
    const int row   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;

    const int per_chunk = (n_vocab + 63) >> 6;
    const int s0 = chunk * per_chunk;
    const int s1 = min(n_vocab, s0 + per_chunk);
    const float* lr = logits + (size_t)row * n_vocab;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = s0 + tid; i < s1; i += 256) {
        float v = lr[i];
        if (v > bv) { bv = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffff, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[wid] = bv; s_i[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fbv = s_v[0]; int32_t fbi = s_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > fbv || (s_v[w] == fbv && s_i[w] < fbi)) { fbv = s_v[w]; fbi = s_i[w]; }
        }
        part_vals[row * 64 + chunk] = fbv;
        part_ids[row * 64 + chunk]  = fbi;
    }
}

__global__ void k_argmax_p2(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    int32_t* __restrict__ out_ids
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float bv = part_vals[row * 64 + tid];
    int32_t bi = part_ids[row * 64 + tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffff, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[2];
    __shared__ int32_t s_i[2];
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        if (s_v[1] > s_v[0] || (s_v[1] == s_v[0] && s_i[1] < s_i[0])) {
            out_ids[row] = s_i[1];
        } else {
            out_ids[row] = s_i[0];
        }
    }
}

// ======================== FAST ARGMAX ========================
__global__ void k_argmax_f32(const float* __restrict__ logits, int32_t* __restrict__ out_idx, int n) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid = threadIdx.x;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    // Warp reduce
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        s_val[tid >> 5] = best_v;
        s_idx[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = s_val[0];
        int32_t fi = s_idx[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        *out_idx = fi;
    }
}


__global__ void k_attn_prep_qk_store_kv_dpos(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    __half* __restrict__ k_cache_f16,
    __half* __restrict__ v_cache_f16,
    const int32_t* __restrict__ d_pos,
    int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, FcKvSpillArg sp
) {
    const int bidx = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int pos  = d_pos[0] + tok;
    const int rope_pos = pos - d_pos[1];
    const int half_rot = rope_dim / 2;

    __shared__ float s_buf[256];
    __shared__ float s_wsum[2];

    if (bidx < n_head) {
        const int h = bidx;
        const float* q_src = q_full + (size_t)tok * n_head * 2 * head_dim + h * 2 * head_dim;
        const float* g_src = q_src + head_dim;
        float* g_dst = gate_out + ((size_t)tok * n_head + h) * head_dim;
        float* q_dst = q_out    + ((size_t)tok * n_head + h) * head_dim;

        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            float v = q_src[i];
            s_buf[i] = v;
            ss += v * v;
            g_dst[i] = g_src[i];
        }
        ss = fc_warp_sum(ss);
        if ((tid & 31) == 0) s_wsum[tid >> 5] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf((s_wsum[0] + s_wsum[1]) / (float)head_dim + eps);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            s_buf[i] = s_buf[i] * inv_rms * q_norm[i];
        }
        __syncthreads();

        if (tid < half_rot) {
            const float freq = powf(rope_base, -2.0f * (float)tid / (float)rope_dim);
            const float theta = (float)rope_pos * freq;
            float sn, cs;
            sincosf(theta, &sn, &cs);
            const float x0 = s_buf[tid];
            const float x1 = s_buf[tid + half_rot];
            q_dst[tid]            = x0 * cs - x1 * sn;
            q_dst[tid + half_rot] = x0 * sn + x1 * cs;
        }
        for (int i = rope_dim + tid; i < head_dim; i += blockDim.x) {
            q_dst[i] = s_buf[i];
        }
    } else {
        const int kh = bidx - n_head;
        const float* k_src = k_in + ((size_t)tok * n_head_kv + kh) * head_dim;
        const float* v_src = v_in + ((size_t)tok * n_head_kv + kh) * head_dim;
        __half* k_dst = fc_kv_row_mut(k_cache_f16, (__half*)sp.k_spill, sp.vram_ctx, pos, n_head_kv, kh, head_dim);
        __half* v_dst = fc_kv_row_mut(v_cache_f16, (__half*)sp.v_spill, sp.vram_ctx, pos, n_head_kv, kh, head_dim);

        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            float v = k_src[i];
            s_buf[i] = v;
            ss += v * v;
            v_dst[i] = __float2half(v_src[i]);
        }
        ss = fc_warp_sum(ss);
        if ((tid & 31) == 0) s_wsum[tid >> 5] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf((s_wsum[0] + s_wsum[1]) / (float)head_dim + eps);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            s_buf[i] = s_buf[i] * inv_rms * k_norm[i];
        }
        __syncthreads();

        if (tid < half_rot) {
            const float freq = powf(rope_base, -2.0f * (float)tid / (float)rope_dim);
            const float theta = (float)rope_pos * freq;
            float sn, cs;
            sincosf(theta, &sn, &cs);
            const float x0 = s_buf[tid];
            const float x1 = s_buf[tid + half_rot];
            k_dst[tid]            = __float2half(x0 * cs - x1 * sn);
            k_dst[tid + half_rot] = __float2half(x0 * sn + x1 * cs);
        }
        for (int i = rope_dim + tid; i < head_dim; i += blockDim.x) {
            k_dst[i] = __float2half(s_buf[i]);
        }
    }
}

__global__ void k_attn_gqa_causal_gated_256_dpos(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    float* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int n_head, int n_head_kv, FcKvSpillArg sp
) {
    constexpr int D = 256;
    constexpr int E = 8;
    constexpr int NW = 8;

    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int kv_h = h / (n_head / n_head_kv);
    const int seq_len = (*d_pos) + tok + 1;

    const float* q_ptr = q    + ((size_t)tok * n_head + h) * D;
    const float* g_ptr = gate + ((size_t)tok * n_head + h) * D;
    float* o_ptr       = out  + ((size_t)tok * n_head + h) * D;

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

    const int kv_vctx = sp.vram_ctx;
    const __half* k_spill_f16 = (const __half*)sp.k_spill;
    const __half* v_spill_f16 = (const __half*)sp.v_spill;
    for (int p = wid; p < seq_len; p += NW) {
        const __half* k_ptr = fc_kv_row_const(k_cache_f16, k_spill_f16, kv_vctx, p, n_head_kv, kv_h, D);
        const __half* v_ptr = fc_kv_row_const(v_cache_f16, v_spill_f16, kv_vctx, p, n_head_kv, kv_h, D);

        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            dot += q_reg[e] * __half2float(k_ptr[e * 32 + lane]);
        }
        const float score = fc_warp_sum(dot);
        const float new_max = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float p_wt  = expf(score - new_max);
        l_sum = l_sum * alpha + p_wt;
        m_max = new_max;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            acc[e] = acc[e] * alpha + p_wt * __half2float(v_ptr[e * 32 + lane]);
        }
    }

    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_acc[NW][D];

    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
#pragma unroll
    for (int e = 0; e < E; ++e) {
        s_acc[wid][e * 32 + lane] = acc[e];
    }
    __syncthreads();

    if (wid == 0) {
        float g_m = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
        }
        float g_l = 0.0f;
        float w_scale[NW];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f;
            w_scale[w] = sc;
            g_l += s_l[w] * sc;
        }
        const float inv_l = 1.0f / g_l;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const int idx = e * 32 + lane;
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                tot += s_acc[w][idx] * w_scale[w];
            }
            o_ptr[idx] = (tot * inv_l) * fc_sigmoid(g_ptr[idx]);
        }
    }
}


// HIP_V5A: Fused GDN output RMSNorm * sigmoid(z) + inline Q8_1 quantization!
__global__ void k_gdn_norm_sigmoid_gate_q8_1(
    const float* __restrict__ gdn_out,
    const float* __restrict__ qkv_z,
    const float* __restrict__ ssm_norm,
    FcBlockQ8_1* __restrict__ qx_out,
    int n_v_heads, int head_dim, int z_offset, int qkvz_stride, float eps
) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;

    const float* x = gdn_out + ((size_t)tok * n_v_heads + h) * head_dim;
    const float* z = qkv_z   + (size_t)tok * qkvz_stride + z_offset + h * head_dim;
    FcBlockQ8_1* q_dst = qx_out + ((size_t)tok * n_v_heads + h) * (head_dim >> 5);

    float ss = 0.0f;
    float r[4];
    if (head_dim == 128) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            float v = x[(b << 5) + lane];
            r[b] = v;
            ss += v * v;
        }
        const float inv_rms = rsqrtf(fc_warp_sum(ss) / 128.0f + eps);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int i = (b << 5) + lane;
            const float val = (r[b] * inv_rms * ssm_norm[i]) * fc_sigmoid(z[i]);
            float amax = fabsf(val);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
            const float sc = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = __float2int_rn(val * id);
            const float sum_f = fc_warp_sum((float)q);
            q_dst[b].qs[lane] = (int8_t)q;
            if (lane == 0) q_dst[b].ds = __halves2half2(__float2half(sc), __float2half(sc * sum_f));
        }
        return;
    }
    for (int i = lane; i < head_dim; i += 32) { float v = x[i]; ss += v * v; }
    const float inv_rms = rsqrtf(fc_warp_sum(ss) / (float)head_dim + eps);
    const int nb = head_dim >> 5;
    for (int b = 0; b < nb; ++b) {
        const int i = (b << 5) + lane;
        const float val = (x[i] * inv_rms * ssm_norm[i]) * fc_sigmoid(z[i]);
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
        const float sc = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * id);
        const float sum_f = fc_warp_sum((float)q);
        q_dst[b].qs[lane] = (int8_t)q;
        if (lane == 0) q_dst[b].ds = __halves2half2(__float2half(sc), __float2half(sc * sum_f));
    }
}

// HIP_V5A: Fused GQA causal gated attention + inline Q8_1 quantization!
template <bool USE_DPOS>
__global__ void k_attn_gqa_causal_gated_q8_1(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ k_cache_f16,
    const __half* __restrict__ v_cache_f16,
    FcBlockQ8_1* __restrict__ qx_out,
    int pos_start_imm, const int32_t* __restrict__ d_pos,
    int n_head, int n_head_kv, FcKvSpillArg sp
) {
    constexpr int D = 256;
    constexpr int E = 8;
    constexpr int NW = 4;

    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int kv_h = h / (n_head / n_head_kv);
    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    const int max_t = pos_start + tok;

    const float* q_ptr = q + ((size_t)tok * n_head + h) * D;
    const float* g_ptr = gate + ((size_t)tok * n_head + h) * D;
    FcBlockQ8_1* q_dst = qx_out + ((size_t)tok * n_head + h) * E;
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
    const int kv_vctx = sp.vram_ctx;
    const __half* k_spill_f16 = (const __half*)sp.k_spill;
    const __half* v_spill_f16 = (const __half*)sp.v_spill;
    for (int t = wid; t <= max_t; t += NW) {
        const __half* k_ptr = fc_kv_row_const(k_cache_f16, k_spill_f16, kv_vctx, t, n_head_kv, kv_h, D);
        const __half* v_ptr = fc_kv_row_const(v_cache_f16, v_spill_f16, kv_vctx, t, n_head_kv, kv_h, D);
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < E; ++e) dot += q_reg[e] * __half2float(k_ptr[e * 32 + lane]);
        const float score = fc_warp_sum(dot);
        const float new_max = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float p_wt  = expf(score - new_max);
        l_sum = l_sum * alpha + p_wt;
        m_max = new_max;
#pragma unroll
        for (int e = 0; e < E; ++e) acc[e] = acc[e] * alpha + p_wt * __half2float(v_ptr[e * 32 + lane]);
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
        float w_scale[NW];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f;
            w_scale[w] = sc;
            g_l += s_l[w] * sc;
        }
        const float inv_l = 1.0f / g_l;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const int idx = e * 32 + lane;
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) tot += s_acc[w][idx] * w_scale[w];
            const float val = (tot * inv_l) * fc_sigmoid(g_ptr[idx]);
            float amax = fabsf(val);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
            const float sc = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int qv = __float2int_rn(val * id);
            const float sum_f = fc_warp_sum((float)qv);
            q_dst[e].qs[lane] = (int8_t)qv;
            if (lane == 0) q_dst[e].ds = __halves2half2(__float2half(sc), __float2half(sc * sum_f));
        }
    }
}


// Replicate FP32 multimodal embeddings [M, embd] identically across hc residual streams [M, hc, embd].
__global__ void k_embed_from_f32_hc(
    const float* __restrict__ embd_f32,
    float* __restrict__ res_hc,
    int embd, int hc
) {
    const int tok = blockIdx.x;
    const float* src = embd_f32 + (size_t)tok * embd;
    float* dst = res_hc + (size_t)tok * hc * embd;
    for (int i = threadIdx.x; i < embd; i += blockDim.x) {
        const float v = src[i];
        for (int h = 0; h < hc; ++h) {
            dst[(size_t)h * embd + i] = v;
        }
    }
}

__global__ void k_attn_prep_qk_store_kv_mrope(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    __half* __restrict__ k_cache_f16,
    __half* __restrict__ v_cache_f16,
    int pos_start, int rope_pos_start,
    const int32_t* __restrict__ mrope_tyx,
    int sect_h, int sect_w,
    int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, FcKvSpillArg sp
) {
    const int bidx = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int pos  = pos_start + tok;
    const int half_rot = rope_dim / 2;

    __shared__ float s_buf[256];
    __shared__ float s_wsum[2];

    int rpos = rope_pos_start + tok;
    if (mrope_tyx && tid < half_rot) {
        const int32_t* p = mrope_tyx + (size_t)tok * 3;
        if ((tid % 3) == 1 && tid < 3 * sect_h)      rpos = p[1];
        else if ((tid % 3) == 2 && tid < 3 * sect_w) rpos = p[2];
        else                                         rpos = p[0];
    }

    if (bidx < n_head) {
        const int h = bidx;
        const float* q_src = q_full + (size_t)tok * n_head * 2 * head_dim + h * 2 * head_dim;
        const float* g_src = q_src + head_dim;
        float* g_dst = gate_out + ((size_t)tok * n_head + h) * head_dim;
        float* q_dst = q_out    + ((size_t)tok * n_head + h) * head_dim;

        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            float v = q_src[i];
            s_buf[i] = v;
            ss += v * v;
            g_dst[i] = g_src[i];
        }
        ss = fc_warp_sum(ss);
        if ((tid & 31) == 0) s_wsum[tid >> 5] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf((s_wsum[0] + s_wsum[1]) / (float)head_dim + eps);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            s_buf[i] = s_buf[i] * inv_rms * q_norm[i];
        }
        __syncthreads();

        if (tid < half_rot) {
            const float freq = powf(rope_base, -2.0f * (float)tid / (float)rope_dim);
            const float theta = (float)rpos * freq;
            float s, c;
            sincosf(theta, &s, &c);
            const float x0 = s_buf[tid];
            const float x1 = s_buf[tid + half_rot];
            q_dst[tid]            = x0 * c - x1 * s;
            q_dst[tid + half_rot] = x0 * s + x1 * c;
        }
        for (int i = rope_dim + tid; i < head_dim; i += blockDim.x) {
            q_dst[i] = s_buf[i];
        }
    } else {
        const int kh = bidx - n_head;
        const float* k_src = k_in + ((size_t)tok * n_head_kv + kh) * head_dim;
        const float* v_src = v_in + ((size_t)tok * n_head_kv + kh) * head_dim;
        __half* k_dst = fc_kv_row_mut(k_cache_f16, (__half*)sp.k_spill, sp.vram_ctx, pos, n_head_kv, kh, head_dim);
        __half* v_dst = fc_kv_row_mut(v_cache_f16, (__half*)sp.v_spill, sp.vram_ctx, pos, n_head_kv, kh, head_dim);

        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            float v = k_src[i];
            s_buf[i] = v;
            ss += v * v;
            v_dst[i] = __float2half(v_src[i]);
        }
        ss = fc_warp_sum(ss);
        if ((tid & 31) == 0) s_wsum[tid >> 5] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf((s_wsum[0] + s_wsum[1]) / (float)head_dim + eps);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            s_buf[i] = s_buf[i] * inv_rms * k_norm[i];
        }
        __syncthreads();

        if (tid < half_rot) {
            const float freq = powf(rope_base, -2.0f * (float)tid / (float)rope_dim);
            const float theta = (float)rpos * freq;
            float s, c;
            sincosf(theta, &s, &c);
            const float x0 = s_buf[tid];
            const float x1 = s_buf[tid + half_rot];
            k_dst[tid]            = __float2half(x0 * c - x1 * s);
            k_dst[tid + half_rot] = __float2half(x0 * s + x1 * c);
        }
        for (int i = rope_dim + tid; i < head_dim; i += blockDim.x) {
            k_dst[i] = __float2half(s_buf[i]);
        }
    }
}

extern "C" {

static size_t qops_row_bytes(int t, int K) {
    switch (t) {
        case FC_TYPE_F32:    return (size_t)K * 4;
        case FC_TYPE_F16:
        case FC_TYPE_BF16:   return (size_t)K * 2;
        case FC_TYPE_Q5_1:   return (size_t)(K / 32) * 24;
        case FC_TYPE_Q8_0:   return (size_t)(K / 32) * 34;
        case FC_TYPE_IQ4_NL: return (size_t)(K / 32) * 18;
        case FC_TYPE_Q4_K:   return (size_t)(K / 256) * 144;
        case FC_TYPE_Q5_K:   return (size_t)(K / 256) * 176;
        case FC_TYPE_Q6_K:   return (size_t)(K / 256) * 210;
        default: return 0;
    }
}

int fc_embed_lookup_hc(
    const void* tok_embd, int dtype,
    const int32_t* token_ids,
    float* res_hc,
    int M, int embd, int hc,
    void* stream
) {
    k_embed_lookup_hc<<<M, 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)tok_embd, dtype, qops_row_bytes(dtype, embd),
        token_ids, res_hc, embd, hc
    );
    return (int)cudaGetLastError();
}

int fc_hc_norm(
    const float* res_hc, const float* w_norm, float* xn_out,
    int M, int embd, int hc, float eps, void* stream
) {
    dim3 grid(hc, M);
    k_hc_norm<<<grid, 256, 0, (cudaStream_t)stream>>>(res_hc, w_norm, xn_out, embd, hc, eps);
    return (int)cudaGetLastError();
}

int fc_hc_scale_silu_split(
    const float* lo_inject, float* lo_out, float* inject_out,
    int M, int lr, int hc, int has_inject, void* stream
) {
    int n = has_inject ? (lr + hc) : lr;
    int threads = ((n + 31) / 32) * 32;
    k_hc_scale_silu_split<<<M, threads, 0, (cudaStream_t)stream>>>(lo_inject, lo_out, inject_out, lr, hc, has_inject);
    return (int)cudaGetLastError();
}

int fc_hc_pre_mix(const float* xn, const float* gate, float* mixed, int M, int embd, int hc, void* stream) {
    dim3 grid((embd + 255) / 256, M);
    k_hc_pre_mix<<<grid, 256, 0, (cudaStream_t)stream>>>(xn, gate, mixed, embd, hc);
    return (int)cudaGetLastError();
}

int fc_hc_combine(float* res_hc, const float* block_out, const float* inject, int M, int embd, int hc, void* stream) {
    dim3 grid((embd + 255) / 256, hc, M);
    k_hc_combine<<<grid, 256, 0, (cudaStream_t)stream>>>(res_hc, block_out, inject, embd, hc);
    return (int)cudaGetLastError();
}

int fc_ple_gate_norm(
    const float* key_in, const float* val_in, const float* res_hc,
    const float* w_norm_key, const float* w_norm_qry, const float* w_norm_conv,
    float* gated_out, float* normed_out,
    int M, int embd, int hc, float eps, void* stream
) {
    dim3 grid(hc, M);
    k_ple_gate_norm<<<grid, 256, 0, (cudaStream_t)stream>>>(
        key_in, val_in, res_hc, w_norm_key, w_norm_qry, w_norm_conv,
        gated_out, normed_out, embd, hc, eps
    );
    return (int)cudaGetLastError();
}

int fc_ple_dilated_conv_add(
    float* res_hc, const float* gated, const float* normed,
    const void* w_conv, int w_dtype, float* ple_conv_state,
    int M, int hc_dim, int kern, int dil, void* stream
) {
    k_ple_dilated_conv_add<<<(hc_dim + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        res_hc, gated, normed, (const uint8_t*)w_conv, w_dtype, ple_conv_state, M, hc_dim, kern, dil
    );
    return (int)cudaGetLastError();
}

int fc_gdn_conv_silu_l2(
    const float* qkv_z, const float* conv_w, float* conv_state, float* qkv_out,
    int M, int qkv_dim, int total_qkvz_dim, int n_k_heads, int head_dim, float eps, void* stream
) {
    const int qk_dim = 2 * n_k_heads * head_dim;
    if (head_dim == 128 && (qk_dim & 255) == 0 && qk_dim <= qkv_dim) {
        k_gdn_conv_silu_l2_128_io<<<(qkv_dim + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
            qkv_z, conv_w, conv_state, conv_state, qkv_out, M, qkv_dim, total_qkvz_dim, qk_dim, eps
        );
        return (int)cudaGetLastError();
    }
    k_gdn_conv_silu_io<<<(qkv_dim + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        qkv_z, conv_w, conv_state, conv_state, qkv_out, M, qkv_dim, total_qkvz_dim
    );
    dim3 g2(2 * n_k_heads, M);
    k_gdn_l2_norm_qk<<<g2, 32, 0, (cudaStream_t)stream>>>(qkv_out, qkv_dim, n_k_heads, head_dim, eps);
    return (int)cudaGetLastError();
}

int fc_gdn_conv_silu_l2_split(
    const float* qkv_z, const float* conv_w, const float* conv_state_in, float* conv_state_out, float* qkv_out,
    int M, int qkv_dim, int total_qkvz_dim, int n_k_heads, int head_dim, float eps, void* stream
) {
    const int qk_dim = 2 * n_k_heads * head_dim;
    if (head_dim == 128 && (qk_dim & 255) == 0 && qk_dim <= qkv_dim) {
        k_gdn_conv_silu_l2_128_io<<<(qkv_dim + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
            qkv_z, conv_w, conv_state_in, conv_state_out, qkv_out, M, qkv_dim, total_qkvz_dim, qk_dim, eps
        );
        return (int)cudaGetLastError();
    }
    k_gdn_conv_silu_io<<<(qkv_dim + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        qkv_z, conv_w, conv_state_in, conv_state_out, qkv_out, M, qkv_dim, total_qkvz_dim
    );
    dim3 g2(2 * n_k_heads, M);
    k_gdn_l2_norm_qk<<<g2, 32, 0, (cudaStream_t)stream>>>(qkv_out, qkv_dim, n_k_heads, head_dim, eps);
    return (int)cudaGetLastError();
}

int fc_gdn_beta_alpha(
    const float* ba, const float* ssm_dt, const float* ssm_a,
    float* beta_out, float* gate_out, int M, int n_v_heads, void* stream
) {
    int threads = ((n_v_heads + 31) / 32) * 32;
    k_gdn_beta_alpha<<<M, threads, 0, (cudaStream_t)stream>>>(ba, ssm_dt, ssm_a, beta_out, gate_out, n_v_heads);
    return (int)cudaGetLastError();
}

int fc_gdn_recurrence(
    const float* qkv_conv, const float* gate, const float* beta,
    float* state, float* out, int M, int n_k_heads, int n_v_heads, int head_dim, void* stream
) {
    (void)head_dim; // specialized for 128
    dim3 grid(n_v_heads, 8);
    dim3 block(32, 4);
    k_gdn_recurrence_128_io<<<grid, block, 0, (cudaStream_t)stream>>>(
        qkv_conv, gate, beta, state, state, out, M, n_k_heads, n_v_heads
    );
    return (int)cudaGetLastError();
}

int fc_gdn_recurrence_split(
    const float* qkv_conv, const float* gate, const float* beta,
    const float* state_in, float* state_out, float* out, int M, int n_k_heads, int n_v_heads, int head_dim, void* stream
) {
    (void)head_dim;
    dim3 grid(n_v_heads, 8);
    dim3 block(32, 4);
    k_gdn_recurrence_128_io<<<grid, block, 0, (cudaStream_t)stream>>>(
        qkv_conv, gate, beta, state_in, state_out, out, M, n_k_heads, n_v_heads
    );
    return (int)cudaGetLastError();
}

int fc_gdn_norm_sigmoid_gate(
    const float* gdn_out, const float* qkv_z, const float* ssm_norm, float* out,
    int M, int n_v_heads, int head_dim, int z_offset, int qkvz_stride, float eps, void* stream
) {
    dim3 grid(n_v_heads, M);
    k_gdn_norm_sigmoid_gate<<<grid, 32, 0, (cudaStream_t)stream>>>(
        gdn_out, qkv_z, ssm_norm, out, n_v_heads, head_dim, z_offset, qkvz_stride, eps
    );
    return (int)cudaGetLastError();
}

int fc_attn_prep_qk_store_kv(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    float* q_out, float* gate_out,
    void* k_cache_f16, void* v_cache_f16,
    int M, int pos_start, int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, void* stream
) {
    dim3 grid(n_head + n_head_kv, M);
    k_attn_prep_qk_store_kv<<<grid, 64, 0, (cudaStream_t)stream>>>(
        q_full, k_in, v_in, q_norm, k_norm, q_out, gate_out,
        (__half*)k_cache_f16, (__half*)v_cache_f16,
        pos_start, n_head, n_head_kv, head_dim, rope_dim, rope_base, eps,
        fc_kv_lookup_host(k_cache_f16, v_cache_f16)
    );
    return (int)cudaGetLastError();
}

int fc_attn_gqa_causal_gated(
    const float* q, const float* gate,
    const void* k_cache_f16, const void* v_cache_f16,
    float* out, int M, int pos_start, int n_head, int n_head_kv, int head_dim, void* stream
) {
    if (n_head == 16 && n_head_kv == 2 && head_dim == 256) {
        if (M == 1) {
            return fc_launch_attn_decode_flash<false, false, false>(
                q, gate, k_cache_f16, v_cache_f16, out, 1, pos_start, nullptr, n_head, n_head_kv, (cudaStream_t)stream
            );
        }
        if (M >= 2 && M <= 8) {
            return fc_launch_attn_decode_wmma<false, false, false>(
                q, gate, k_cache_f16, v_cache_f16, out, M, pos_start, nullptr, n_head, n_head_kv, (cudaStream_t)stream
            );
        }
        return fc_launch_attn_prefill_wmma<false, false>(
            q, gate, k_cache_f16, v_cache_f16, out, M, pos_start, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    dim3 grid(n_head, M);
    dim3 block_gqa(32, 8);
    k_attn_gqa_causal_gated_256<<<grid, block_gqa, 0, (cudaStream_t)stream>>>(
        q, gate, (const __half*)k_cache_f16, (const __half*)v_cache_f16,
        out, pos_start, n_head, n_head_kv,
        fc_kv_lookup_host(k_cache_f16, v_cache_f16)
    );
    return (int)cudaGetLastError();
}

int fc_moe_router_topk(
    const float* logits, int32_t* expert_ids, float* expert_weights,
    int M, int n_expert, int top_k, void* stream
) {
    if (n_expert == 256 && top_k == 8) {
        k_moe_router_topk_256_8<<<M, 32, 0, (cudaStream_t)stream>>>(logits, expert_ids, expert_weights);
    } else if (n_expert == 512 && top_k == 10) {
        k_moe_router_topk_512_10<<<M, 32, 0, (cudaStream_t)stream>>>(logits, expert_ids, expert_weights);
    } else {
        k_moe_router_topk<<<M, 256, 0, (cudaStream_t)stream>>>(logits, expert_ids, expert_weights, n_expert, top_k);
    }
    return (int)cudaGetLastError();
}

int fc_argmax_batch_f32(const float* logits, int32_t* out_ids, int M, int n_vocab, void* stream) {
    int dev = 0; cudaGetDevice(&dev);
    if (!g_argmax_vals[dev]) fc_init_argmax_scratch_dev(dev);
    cudaStream_t s = (cudaStream_t)stream;
    dim3 g1(64, M);
    k_argmax_p1<<<g1, 256, 0, s>>>(logits, g_argmax_vals[dev], g_argmax_ids[dev], n_vocab);
    k_argmax_p2<<<M, 64, 0, s>>>(g_argmax_vals[dev], g_argmax_ids[dev], out_ids);
    return (int)cudaGetLastError();
}

int fc_argmax_f32(const float* logits, int32_t* out_idx, int n_vocab, void* stream) {
    return fc_argmax_batch_f32(logits, out_idx, 1, n_vocab, stream);
}

int fc_topk_candidates_batch_f32(const float* logits, float* out_vals, int32_t* out_ids, int M, int n_vocab, void* stream) {
    dim3 grid(FC_TOPK_BLOCKS, M);
#if defined(FC_STRIX_HALO)
    static_assert(FC_TOPK_BLOCKS == 32 && FC_TOPK_PER_BLK == 16);
    if (n_vocab <= 32 * 256 * 32) {
        k_strix_top16_parts<32, true><<<grid, 256, 0, (cudaStream_t)stream>>>(
            logits, out_ids, out_vals, n_vocab);
        return (int)cudaGetLastError();
    }
#endif
    k_topk16_strided_f32<<<grid, 256, 0, (cudaStream_t)stream>>>(logits, out_vals, out_ids, n_vocab);
    return (int)cudaGetLastError();
}


int fc_attn_prep_qk_store_kv_dpos(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    float* q_out, float* gate_out,
    void* k_cache_f16, void* v_cache_f16,
    const int32_t* d_pos, int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, void* stream
) {
    k_attn_prep_qk_store_kv_dpos<<<n_head + n_head_kv, 64, 0, (cudaStream_t)stream>>>(
        q_full, k_in, v_in, q_norm, k_norm, q_out, gate_out,
        (__half*)k_cache_f16, (__half*)v_cache_f16,
        d_pos, n_head, n_head_kv, head_dim, rope_dim, rope_base, eps,
        fc_kv_lookup_host(k_cache_f16, v_cache_f16)
    );
    return (int)cudaGetLastError();
}

int fc_attn_gqa_causal_gated_dpos(
    const float* q, const float* gate,
    const void* k_cache_f16, const void* v_cache_f16,
    float* out, const int32_t* d_pos, int n_head, int n_head_kv, int head_dim, void* stream
) {
    if (n_head == 16 && n_head_kv == 2 && head_dim == 256) {
        return fc_launch_attn_decode_flash<true, false, false>(
            q, gate, k_cache_f16, v_cache_f16, out, 1, 0, d_pos, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    dim3 block_gqa(32, 8);
    k_attn_gqa_causal_gated_256_dpos<<<n_head, block_gqa, 0, (cudaStream_t)stream>>>(
        q, gate, (const __half*)k_cache_f16, (const __half*)v_cache_f16,
        out, d_pos, n_head, n_head_kv,
        fc_kv_lookup_host(k_cache_f16, v_cache_f16)
    );
    return (int)cudaGetLastError();
}


int fc_attn_prep_qk_store_kv_dpos_m(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    float* q_out, float* gate_out,
    void* k_cache_f16, void* v_cache_f16,
    const int32_t* d_pos, int M, int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, void* stream
) {
    dim3 grid(n_head + n_head_kv, M);
    k_attn_prep_qk_store_kv_dpos<<<grid, 64, 0, (cudaStream_t)stream>>>(
        q_full, k_in, v_in, q_norm, k_norm, q_out, gate_out,
        (__half*)k_cache_f16, (__half*)v_cache_f16,
        d_pos, n_head, n_head_kv, head_dim, rope_dim, rope_base, eps,
        fc_kv_lookup_host(k_cache_f16, v_cache_f16)
    );
    return (int)cudaGetLastError();
}

int fc_attn_gqa_causal_gated_dpos_m(
    const float* q, const float* gate,
    const void* k_cache_f16, const void* v_cache_f16,
    float* out, const int32_t* d_pos, int M, int n_head, int n_head_kv, int head_dim, void* stream
) {
    if (n_head == 16 && n_head_kv == 2 && head_dim == 256 && M >= 1 && M <= 8) {
        if (M == 1) {
            return fc_launch_attn_decode_flash<true, false, false>(
                q, gate, k_cache_f16, v_cache_f16, out, 1, 0, d_pos, n_head, n_head_kv, (cudaStream_t)stream
            );
        }
        return fc_launch_attn_decode_wmma<true, false, false>(
            q, gate, k_cache_f16, v_cache_f16, out, M, 0, d_pos, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    dim3 grid(n_head, M);
    dim3 block_gqa(32, 8);
    k_attn_gqa_causal_gated_256_dpos<<<grid, block_gqa, 0, (cudaStream_t)stream>>>(
        q, gate, (const __half*)k_cache_f16, (const __half*)v_cache_f16,
        out, d_pos, n_head, n_head_kv,
        fc_kv_lookup_host(k_cache_f16, v_cache_f16)
    );
    return (int)cudaGetLastError();
}


int fc_gdn_norm_sigmoid_gate_q8_1(
    const float* gdn_out, const float* qkv_z, const float* ssm_norm,
    void* qx_out, int M, int n_v_heads, int head_dim, int z_offset, int qkvz_stride, float eps, void* stream
) {
    dim3 grid(n_v_heads, M);
    k_gdn_norm_sigmoid_gate_q8_1<<<grid, 32, 0, (cudaStream_t)stream>>>(
        gdn_out, qkv_z, ssm_norm, (FcBlockQ8_1*)qx_out, n_v_heads, head_dim, z_offset, qkvz_stride, eps
    );
    return (int)cudaGetLastError();
}

int fc_attn_gqa_causal_gated_q8_1(
    const float* q, const float* gate, const void* k_cache_f16, const void* v_cache_f16,
    void* qx_out, int M, int pos_start, int n_head, int n_head_kv, int head_dim, void* stream
) {
    if (n_head == 16 && n_head_kv == 2 && head_dim == 256) {
        if (M == 1) {
            return fc_launch_attn_decode_flash<false, false, true>(
                q, gate, k_cache_f16, v_cache_f16, qx_out, 1, pos_start, nullptr, n_head, n_head_kv, (cudaStream_t)stream
            );
        }
        if (M >= 2 && M <= 8) {
            return fc_launch_attn_decode_wmma<false, false, true>(
                q, gate, k_cache_f16, v_cache_f16, qx_out, M, pos_start, nullptr, n_head, n_head_kv, (cudaStream_t)stream
            );
        }
        return fc_launch_attn_prefill_wmma<false, true>(
            q, gate, k_cache_f16, v_cache_f16, qx_out, M, pos_start, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    dim3 grid(n_head, M);
    dim3 block(32, 4);
    k_attn_gqa_causal_gated_q8_1<false><<<grid, block, 0, (cudaStream_t)stream>>>(
        q, gate, (const __half*)k_cache_f16, (const __half*)v_cache_f16, (FcBlockQ8_1*)qx_out,
        pos_start, nullptr, n_head, n_head_kv,
        fc_kv_lookup_host(k_cache_f16, v_cache_f16)
    );
    return (int)cudaGetLastError();
}

int fc_attn_gqa_causal_gated_dpos_m_q8_1(
    const float* q, const float* gate, const void* k_cache_f16, const void* v_cache_f16,
    void* qx_out, const int32_t* d_pos, int M, int n_head, int n_head_kv, int head_dim, void* stream
) {
    if (n_head == 16 && n_head_kv == 2 && head_dim == 256 && M >= 1 && M <= 8) {
        if (M == 1) {
            return fc_launch_attn_decode_flash<true, false, true>(
                q, gate, k_cache_f16, v_cache_f16, qx_out, 1, 0, d_pos, n_head, n_head_kv, (cudaStream_t)stream
            );
        }
        return fc_launch_attn_decode_wmma<true, false, true>(
            q, gate, k_cache_f16, v_cache_f16, qx_out, M, 0, d_pos, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    dim3 grid(n_head, M);
    dim3 block(32, 4);
    k_attn_gqa_causal_gated_q8_1<true><<<grid, block, 0, (cudaStream_t)stream>>>(
        q, gate, (const __half*)k_cache_f16, (const __half*)v_cache_f16, (FcBlockQ8_1*)qx_out,
        0, d_pos, n_head, n_head_kv,
        fc_kv_lookup_host(k_cache_f16, v_cache_f16)
    );
    return (int)cudaGetLastError();
}

// ---- Q8_0 KV Cache FFI wrappers ----
int fc_attn_prep_qk_store_kv_q8(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    float* q_out, float* gate_out,
    void* k_cache_q8, void* v_cache_q8,
    int M, int pos_start, int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, void* stream
) {
    dim3 grid(n_head + n_head_kv, M);
    k_attn_prep_qk_store_kv_q8<false><<<grid, 64, 0, (cudaStream_t)stream>>>(
        q_full, k_in, v_in, q_norm, k_norm, q_out, gate_out,
        (FcKvRowQ8*)k_cache_q8, (FcKvRowQ8*)v_cache_q8,
        pos_start, nullptr, n_head, n_head_kv, head_dim, rope_dim, rope_base, eps,
        fc_kv_lookup_host(k_cache_q8, v_cache_q8)
    );
    return (int)cudaGetLastError();
}

int fc_attn_prep_qk_store_kv_dpos_m_q8(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    float* q_out, float* gate_out,
    void* k_cache_q8, void* v_cache_q8,
    const int32_t* d_pos, int M, int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, void* stream
) {
    dim3 grid(n_head + n_head_kv, M);
    k_attn_prep_qk_store_kv_q8<true><<<grid, 64, 0, (cudaStream_t)stream>>>(
        q_full, k_in, v_in, q_norm, k_norm, q_out, gate_out,
        (FcKvRowQ8*)k_cache_q8, (FcKvRowQ8*)v_cache_q8,
        0, d_pos, n_head, n_head_kv, head_dim, rope_dim, rope_base, eps,
        fc_kv_lookup_host(k_cache_q8, v_cache_q8)
    );
    return (int)cudaGetLastError();
}

int fc_attn_gqa_causal_gated_kvq8(
    const float* q, const float* gate,
    const void* k_cache_q8, const void* v_cache_q8,
    float* out, int M, int pos_start, int n_head, int n_head_kv, int head_dim, void* stream
) {
    (void)head_dim;
    if (M == 1 || (M <= 8 && !(n_head == 16 && n_head_kv == 2))) {
        return fc_launch_attn_decode_flash<false, true, false>(
            q, gate, k_cache_q8, v_cache_q8, out, M, pos_start, nullptr, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    if (M >= 2 && M <= 8) {
        return fc_launch_attn_decode_wmma<false, true, false>(
            q, gate, k_cache_q8, v_cache_q8, out, M, pos_start, nullptr, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    if (n_head == 16 && n_head_kv == 2) {
        return fc_launch_attn_prefill_wmma<true, false>(
            q, gate, k_cache_q8, v_cache_q8, out, M, pos_start, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    return fc_launch_attn_prefill_flash<true, false>(
        q, gate, k_cache_q8, v_cache_q8, out, M, pos_start, n_head, n_head_kv, (cudaStream_t)stream
    );
}

int fc_attn_gqa_causal_gated_dpos_m_kvq8(
    const float* q, const float* gate,
    const void* k_cache_q8, const void* v_cache_q8,
    float* out, const int32_t* d_pos, int M, int n_head, int n_head_kv, int head_dim, void* stream
) {
    (void)head_dim;
    if (M == 1 || !(n_head == 16 && n_head_kv == 2)) {
        return fc_launch_attn_decode_flash<true, true, false>(
            q, gate, k_cache_q8, v_cache_q8, out, M, 0, d_pos, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    return fc_launch_attn_decode_wmma<true, true, false>(
        q, gate, k_cache_q8, v_cache_q8, out, M, 0, d_pos, n_head, n_head_kv, (cudaStream_t)stream
    );
}

int fc_attn_gqa_causal_gated_q8_1_kvq8(
    const float* q, const float* gate, const void* k_cache_q8, const void* v_cache_q8,
    void* qx_out, int M, int pos_start, int n_head, int n_head_kv, int head_dim, void* stream
) {
    (void)head_dim;
    if (M == 1 || (M <= 8 && !(n_head == 16 && n_head_kv == 2))) {
        return fc_launch_attn_decode_flash<false, true, true>(
            q, gate, k_cache_q8, v_cache_q8, qx_out, M, pos_start, nullptr, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    if (M >= 2 && M <= 8) {
        return fc_launch_attn_decode_wmma<false, true, true>(
            q, gate, k_cache_q8, v_cache_q8, qx_out, M, pos_start, nullptr, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    if (n_head == 16 && n_head_kv == 2) {
        return fc_launch_attn_prefill_wmma<true, true>(
            q, gate, k_cache_q8, v_cache_q8, qx_out, M, pos_start, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    return fc_launch_attn_prefill_flash<true, true>(
        q, gate, k_cache_q8, v_cache_q8, qx_out, M, pos_start, n_head, n_head_kv, (cudaStream_t)stream
    );
}

int fc_attn_gqa_causal_gated_dpos_m_q8_1_kvq8(
    const float* q, const float* gate, const void* k_cache_q8, const void* v_cache_q8,
    void* qx_out, const int32_t* d_pos, int M, int n_head, int n_head_kv, int head_dim, void* stream
) {
    (void)head_dim;
    if (M == 1 || !(n_head == 16 && n_head_kv == 2)) {
        return fc_launch_attn_decode_flash<true, true, true>(
            q, gate, k_cache_q8, v_cache_q8, qx_out, M, 0, d_pos, n_head, n_head_kv, (cudaStream_t)stream
        );
    }
    return fc_launch_attn_decode_wmma<true, true, true>(
        q, gate, k_cache_q8, v_cache_q8, qx_out, M, 0, d_pos, n_head, n_head_kv, (cudaStream_t)stream
    );
}



int fc_embed_from_f32_hc(
    const float* embd_f32, float* res_hc,
    int M, int embd, int hc, void* stream
) {
    k_embed_from_f32_hc<<<M, 256, 0, (cudaStream_t)stream>>>(embd_f32, res_hc, embd, hc);
    return (int)cudaGetLastError();
}

int fc_attn_prep_qk_store_kv_mrope(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    float* q_out, float* gate_out,
    void* k_cache_f16, void* v_cache_f16,
    int M, int pos_start, int rope_pos_start,
    const int32_t* mrope_tyx, int sect_h, int sect_w,
    int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, void* stream
) {
    dim3 grid(n_head + n_head_kv, M);
    k_attn_prep_qk_store_kv_mrope<<<grid, 64, 0, (cudaStream_t)stream>>>(
        q_full, k_in, v_in, q_norm, k_norm, q_out, gate_out,
        (__half*)k_cache_f16, (__half*)v_cache_f16,
        pos_start, rope_pos_start, mrope_tyx, sect_h, sect_w,
        n_head, n_head_kv, head_dim, rope_dim, rope_base, eps,
        fc_kv_lookup_host(k_cache_f16, v_cache_f16)
    );
    return (int)cudaGetLastError();
}

int fc_attn_prep_qk_store_kv_mrope_q8(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    float* q_out, float* gate_out,
    void* k_cache_q8, void* v_cache_q8,
    int M, int pos_start, int rope_pos_start,
    const int32_t* mrope_tyx, int sect_h, int sect_w,
    int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, void* stream
) {
    dim3 grid(n_head + n_head_kv, M);
    k_attn_prep_qk_store_kv_mrope_q8<<<grid, 64, 0, (cudaStream_t)stream>>>(
        q_full, k_in, v_in, q_norm, k_norm, q_out, gate_out,
        (FcKvRowQ8*)k_cache_q8, (FcKvRowQ8*)v_cache_q8,
        pos_start, rope_pos_start, mrope_tyx, sect_h, sect_w,
        n_head, n_head_kv, head_dim, rope_dim, rope_base, eps,
        fc_kv_lookup_host(k_cache_q8, v_cache_q8)
    );
    return (int)cudaGetLastError();
}

} // extern "C" 

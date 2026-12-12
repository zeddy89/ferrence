#pragma once
// ======================== MULTI-SLOT CONTINUOUS BATCHING KERNELS (M = 1..8) ========================
// Slot-indexed PLE dilated conv, GDN conv+SiLU+L2norm, 3D-parallel GDN recurrence,
// and per-slot-position / per-slot-KV-slice Split-K FlashDecoding (both KV Q8_0 and F16).
// Uses uniform pointer tables (slot 0 aliases L2-persisting main state; slots 1..S-1 use pool).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <float.h>

// 1. Slot-indexed Layer-1 PLE dilated conv (M=1..8 independent slots, 1 step per slot!)
// Grid: ((hc_dim + 255) / 256, M), Block: (256)
static __global__ void k_ple_dilated_conv_add_slots(
    float* __restrict__ res_hc,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const __half* __restrict__ w_conv_f16,
    float* const* __restrict__ state_ptrs, // [max_slots] -> each [hc_dim, 9]
    const int32_t* __restrict__ slot_ids,  // [M]
    int hc_dim
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int m  = blockIdx.y;
    if (ch >= hc_dim) return;
    const int slot = slot_ids[m];
    float* st = state_ptrs[slot] + (size_t)ch * 9;

    const float w0 = __half2float(w_conv_f16[ch * 4 + 0]);
    const float w1 = __half2float(w_conv_f16[ch * 4 + 1]);
    const float w2 = __half2float(w_conv_f16[ch * 4 + 2]);
    const float w3 = __half2float(w_conv_f16[ch * 4 + 3]);

    float b[10];
#pragma unroll
    for (int i = 0; i < 9; ++i) b[i] = st[i];
    const size_t idx = (size_t)m * hc_dim + ch;
    b[9] = normed[idx];

    const float acc = w0 * b[0] + w1 * b[3] + w2 * b[6] + w3 * b[9];
    res_hc[idx] += gated[idx] + fc_silu(acc);

#pragma unroll
    for (int i = 0; i < 9; ++i) st[i] = b[i + 1];
}

// 2. Slot-indexed GDN causal conv1d (width=4) + SiLU + L2 norm Q/K (fused!)
// Grid: ((qkv_dim + 255) / 256, M), Block: (256)
static __global__ void k_gdn_conv_silu_slots(
    const float* __restrict__ qkv_z,
    const float* __restrict__ conv_w,
    float* const* __restrict__ conv_state_ptrs, // [max_slots] -> each [qkv_dim, 3]
    const int32_t* __restrict__ slot_ids,       // [M]
    float* __restrict__ qkv_out,
    int qkv_dim, int total_qkvz_dim
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int m  = blockIdx.y;
    if (ch >= qkv_dim) return;
    const int slot = slot_ids[m];
    float* st = conv_state_ptrs[slot] + (size_t)ch * 3;

    const float w0 = conv_w[ch * 4 + 0];
    const float w1 = conv_w[ch * 4 + 1];
    const float w2 = conv_w[ch * 4 + 2];
    const float w3 = conv_w[ch * 4 + 3];
    const float s0 = st[0], s1 = st[1], s2 = st[2];
    const float x  = qkv_z[(size_t)m * total_qkvz_dim + ch];
    const float y  = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    qkv_out[(size_t)m * qkv_dim + ch] = fc_silu(y);
    st[0] = s1; st[1] = s2; st[2] = x;
}

// 3. Slot-indexed 3D-parallel GDN recurrence (1 token per slot, ALL M slots run in parallel!)
// Grid: (n_v_heads, 8, M), Block: (32, 4) -> 4 warps * 4 cols/warp = 16 cols/CTA * 8 = 128 cols!
static __global__ void k_gdn_recurrence_128_slots(
    const float* __restrict__ qkv_conv,     // [M, qkv_stride]
    const float* __restrict__ gate,         // [M, n_v_heads]
    const float* __restrict__ beta,         // [M, n_v_heads]
    float* const* __restrict__ state_ptrs,  // [max_slots] -> each [n_v_heads, 128, 128]
    const int32_t* __restrict__ slot_ids,   // [M]
    float* __restrict__ out,                // [M, n_v_heads, 128]
    int n_k_heads, int n_v_heads
) {
    constexpr int S_v = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8;
    constexpr int rows_per_lane = 16;

    const int h = blockIdx.x;
    const int m = blockIdx.z;
    const int slot = slot_ids[m];
    const int h_qk = h % n_k_heads;
    const int lane = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane % lanes_per_col;
    const int col = (blockIdx.y * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    float* st_col = state_ptrs[slot] + ((size_t)h * S_v + col) * S_v;
    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = st_col[r * lanes_per_col + lane_in_col];
    }

    const float scale = rsqrtf((float)S_v);
    const int qkv_stride = (2 * n_k_heads + n_v_heads) * S_v;
    const float* q_t = qkv_conv + (size_t)m * qkv_stride + h_qk * S_v;
    const float* k_t = qkv_conv + (size_t)m * qkv_stride + (n_k_heads + h_qk) * S_v;
    const float* v_t = qkv_conv + (size_t)m * qkv_stride + (2 * n_k_heads + h) * S_v;

    const float g_val = expf(gate[(size_t)m * n_v_heads + h]);
    const float b_val = beta[(size_t)m * n_v_heads + h];

    float k_reg[rows_per_lane];
    float q_reg[rows_per_lane];
    float kv_shard = 0.0f;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        const int i = r * lanes_per_col + lane_in_col;
        k_reg[r] = k_t[i];
        q_reg[r] = q_t[i];
        kv_shard += s_shard[r] * k_reg[r];
    }
#pragma unroll
    for (int off = lanes_per_col / 2; off > 0; off >>= 1) {
        kv_shard += __shfl_xor_sync(0xffffffff, kv_shard, off, lanes_per_col);
    }
    const float delta_col = (v_t[col] - g_val * kv_shard) * b_val;

    float attn_partial = 0.0f;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
        attn_partial += s_shard[r] * q_reg[r];
        st_col[r * lanes_per_col + lane_in_col] = s_shard[r];
    }
#pragma unroll
    for (int off = lanes_per_col / 2; off > 0; off >>= 1) {
        attn_partial += __shfl_xor_sync(0xffffffff, attn_partial, off, lanes_per_col);
    }
    if (lane_in_col == 0) {
        out[((size_t)m * n_v_heads + h) * S_v + col] = attn_partial * scale;
    }
}

// 4. Slot-indexed Q/K norm + RoPE (per-slot pos!) + KV store (at slot_kv_base[m] + slot_pos[m]!)
// Grid: (n_head + n_head_kv, M), Block: (64)
template<bool KV_Q8>
static __global__ void k_attn_prep_qk_store_kv_slots(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    const int32_t* __restrict__ slot_pos,     // [M]
    const int32_t* __restrict__ slot_kv_base, // [M]
    int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps
) {
    const int bidx = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int pos  = slot_pos[tok];
    const int kv_slot_idx = slot_kv_base[tok] + pos;
    const int half_rot = rope_dim >> 1;

    __shared__ float s_buf[256];
    __shared__ float s_v[256];
    __shared__ float s_wsum[2];

    if (bidx < n_head) {
        const int h = bidx;
        const float* q_src = q_full + ((size_t)tok * n_head + h) * (2 * head_dim);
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
            const float theta = (float)pos * freq;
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

        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            float kv = k_src[i];
            s_buf[i] = kv;
            ss += kv * kv;
            s_v[i] = v_src[i];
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
            float sn, cs;
            sincosf(theta, &sn, &cs);
            const float x0 = s_buf[tid];
            const float x1 = s_buf[tid + half_rot];
            s_buf[tid]            = x0 * cs - x1 * sn;
            s_buf[tid + half_rot] = x0 * sn + x1 * cs;
        }
        __syncthreads();

        if constexpr (!KV_Q8) {
            __half* k_dst = (__half*)k_cache + ((size_t)kv_slot_idx * n_head_kv + kh) * head_dim;
            __half* v_dst = (__half*)v_cache + ((size_t)kv_slot_idx * n_head_kv + kh) * head_dim;
            for (int i = tid; i < head_dim; i += blockDim.x) {
                k_dst[i] = __float2half(s_buf[i]);
                v_dst[i] = __float2half(s_v[i]);
            }
        } else {
            FcKvRowQ8* k_dst = (FcKvRowQ8*)k_cache + ((size_t)kv_slot_idx * n_head_kv + kh);
            FcKvRowQ8* v_dst = (FcKvRowQ8*)v_cache + ((size_t)kv_slot_idx * n_head_kv + kh);
            const int wid = tid >> 5;   // 0 for K, 1 for V
            const int lane = tid & 31;
            const float* src = (wid == 0) ? s_buf : s_v;
            FcKvRowQ8* dst = (wid == 0) ? k_dst : v_dst;
            // 32 lanes handle 8 blocks of 32 floats (4 lanes/block -> 8 floats/lane)
            const int blk = lane >> 2;  // 0..7
            const int sub = lane & 3;   // 0..3
            const int base = blk * 32 + sub * 8;
            float vals[8];
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                vals[j] = src[base + j];
                amax = fmaxf(amax, fabsf(vals[j]));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
            const float dsc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (sub == 0) dst->d[blk] = __float2half(dsc);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst->q[base + j] = (int8_t)__float2int_rn(vals[j] * inv);
            }
        }
    }
}

// 5. Slot-indexed Split-K FlashDecoding (GQA 8 heads/KV head, head_dim=256, independent pos + kv_base per slot!)
// Grid: (n_head_kv, n_splits_cap, M), Block: (32, 8)
static __device__ __forceinline__ int fc_slots_choose_splits(int total_k, int max_splits) {
    int ns = (total_k + 63) >> 6;
    if (ns < 1) ns = 1;
    if (ns > max_splits) ns = max_splits;
    return ns;
}

template<bool KV_Q8>
static __global__ void k_attn_gqa_slots_p1(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const int32_t* __restrict__ slot_pos,     // [M]
    const int32_t* __restrict__ slot_kv_base, // [M]
    int M, int n_splits_cap, int n_head, int n_head_kv
) {
    constexpr int BK = 8;
    const int kv_h     = blockIdx.x;
    const int split_id = blockIdx.y;
    const int tok      = blockIdx.z;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y; // 0..7 -> 8 GQA heads!
    const int h        = kv_h * 8 + wid;

    const int pos     = slot_pos[tok];
    const int kv_base = slot_kv_base[tok];
    const int total_k = pos + 1;
    const int n_splits = fc_slots_choose_splits(total_k, n_splits_cap);
    if (split_id >= n_splits) return;

    const int chunk   = (total_k + n_splits - 1) / n_splits;
    const int t_begin = split_id * chunk;
    const int t_end   = (t_begin + chunk < total_k) ? (t_begin + chunk) : total_k;

    const float scale = 0.0625f;
    const float* qp = q + ((size_t)tok * n_head + h) * 256 + lane * 8;
    const float4 q0 = *reinterpret_cast<const float4*>(qp);
    const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);

    int q_i8_0 = 0, q_i8_1 = 0;
    float q_sc = 0.0f;
    __half2 q_h2[4];
    if constexpr (KV_Q8) {
        float qv[8] = { q0.x*scale, q0.y*scale, q0.z*scale, q0.w*scale, q1.x*scale, q1.y*scale, q1.z*scale, q1.w*scale };
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(qv[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        q_sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint8_t b0 = (uint8_t)(int8_t)__float2int_rn(qv[0] * inv);
        uint8_t b1 = (uint8_t)(int8_t)__float2int_rn(qv[1] * inv);
        uint8_t b2 = (uint8_t)(int8_t)__float2int_rn(qv[2] * inv);
        uint8_t b3 = (uint8_t)(int8_t)__float2int_rn(qv[3] * inv);
        uint8_t b4 = (uint8_t)(int8_t)__float2int_rn(qv[4] * inv);
        uint8_t b5 = (uint8_t)(int8_t)__float2int_rn(qv[5] * inv);
        uint8_t b6 = (uint8_t)(int8_t)__float2int_rn(qv[6] * inv);
        uint8_t b7 = (uint8_t)(int8_t)__float2int_rn(qv[7] * inv);
        q_i8_0 = (int)((uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24));
        q_i8_1 = (int)((uint32_t)b4 | ((uint32_t)b5 << 8) | ((uint32_t)b6 << 16) | ((uint32_t)b7 << 24));
    } else {
        q_h2[0] = __floats2half2_rn(q0.x * scale, q0.y * scale);
        q_h2[1] = __floats2half2_rn(q0.z * scale, q0.w * scale);
        q_h2[2] = __floats2half2_rn(q1.x * scale, q1.y * scale);
        q_h2[3] = __floats2half2_rn(q1.z * scale, q1.w * scale);
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_max = -FLT_MAX, l_sum = 0.0f;

    __shared__ uint4 s_k_f16[BK][32];
    __shared__ uint4 s_v_f16[BK][32];
    __shared__ float s_kd[BK][8];
    __shared__ float s_vd[BK][8];

    const __half* kc_f16 = (const __half*)k_cache;
    const __half* vc_f16 = (const __half*)v_cache;
    const FcKvRowQ8* kc_q8 = (const FcKvRowQ8*)k_cache;
    const FcKvRowQ8* vc_q8 = (const FcKvRowQ8*)v_cache;

    for (int t_base = t_begin; t_base < t_end; t_base += BK) {
        const int t_load = t_base + wid;
        if (t_load < t_end) {
            const size_t row_off = (size_t)(kv_base + t_load) * n_head_kv + kv_h;
            if constexpr (!KV_Q8) {
                s_k_f16[wid][lane] = reinterpret_cast<const uint4*>(kc_f16 + row_off * 256)[lane];
                s_v_f16[wid][lane] = reinterpret_cast<const uint4*>(vc_f16 + row_off * 256)[lane];
            } else {
                const FcKvRowQ8* kr = kc_q8 + row_off;
                const FcKvRowQ8* vr = vc_q8 + row_off;
                const uint2 kq2 = *reinterpret_cast<const uint2*>(kr->q + lane * 8);
                const uint2 vq2 = *reinterpret_cast<const uint2*>(vr->q + lane * 8);
                s_k_f16[wid][lane] = make_uint4(kq2.x, kq2.y, vq2.x, vq2.y);
                if (lane < 8) {
                    s_kd[wid][lane] = __half2float(kr->d[lane]);
                    s_vd[wid][lane] = __half2float(vr->d[lane]);
                }
            }
        }
        __syncthreads();

        const int n_valid = (t_base + BK <= t_end) ? BK : (t_end - t_base);
        for (int r = 0; r < n_valid; ++r) {
            if constexpr (KV_Q8) {
                const uint4 kv4 = s_k_f16[r][lane];
                const float kd = s_kd[r][lane >> 2];
                const float vd = s_vd[r][lane >> 2];
                float vf_raw[8];
                fc_unpack_i8x4_raw(kv4.z, vf_raw);
                fc_unpack_i8x4_raw(kv4.w, vf_raw + 4);
                int di = fc_dp4a_attn(q_i8_0, (int)kv4.x, 0);
                di     = fc_dp4a_attn(q_i8_1, (int)kv4.y, di);
                const float score = fc_warp_sum((float)di * (q_sc * kd));
                if (score > m_max) {
                    const float alpha = (l_sum == 0.0f) ? 0.0f : fc_fast_expf(m_max - score);
                    l_sum = l_sum * alpha + 1.0f;
                    m_max = score;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = fmaf(acc[j], alpha, vd * vf_raw[j]);
                } else {
                    const float p_wt = fc_fast_expf(score - m_max);
                    l_sum += p_wt;
                    const float pv = p_wt * vd;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = fmaf(pv, vf_raw[j], acc[j]);
                }
            } else {
                const uint4 k4 = s_k_f16[r][lane];
                const uint4 v4 = s_v_f16[r][lane];
                float kf[8], vf[8];
                fc_unpack_f16x2(k4.x, kf);     fc_unpack_f16x2(k4.y, kf + 2);
                fc_unpack_f16x2(k4.z, kf + 4); fc_unpack_f16x2(k4.w, kf + 6);
                fc_unpack_f16x2(v4.x, vf);     fc_unpack_f16x2(v4.y, vf + 2);
                fc_unpack_f16x2(v4.z, vf + 4); fc_unpack_f16x2(v4.w, vf + 6);
                const float2 q01 = __half22float2(q_h2[0]), q23 = __half22float2(q_h2[1]);
                const float2 q45 = __half22float2(q_h2[2]), q67 = __half22float2(q_h2[3]);
                const float dot = q01.x*kf[0] + q01.y*kf[1] + q23.x*kf[2] + q23.y*kf[3]
                                + q45.x*kf[4] + q45.y*kf[5] + q67.x*kf[6] + q67.y*kf[7];
                const float score = fc_warp_sum(dot);
                if (score > m_max) {
                    const float alpha = (l_sum == 0.0f) ? 0.0f : fc_fast_expf(m_max - score);
                    l_sum = l_sum * alpha + 1.0f;
                    m_max = score;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = fmaf(acc[j], alpha, vf[j]);
                } else {
                    const float p_wt = fc_fast_expf(score - m_max);
                    l_sum += p_wt;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = fmaf(p_wt, vf[j], acc[j]);
                }
            }
        }
        __syncthreads();
    }

    const size_t slot = ((size_t)split_id * M + tok) * n_head + h;
    if (lane == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    float* po = part_o + slot * 256 + lane * 8;
    *reinterpret_cast<float4*>(po)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(po + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

template<bool OUT_Q8_1>
static __global__ void k_attn_gqa_slots_p2(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ gate,
    void* __restrict__ out_ptr,
    const int32_t* __restrict__ slot_pos,
    int M, int n_splits_cap, int n_head
) {
    const int h    = blockIdx.x;
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x;

    const int total_k  = slot_pos[tok] + 1;
    const int n_splits = fc_slots_choose_splits(total_k, n_splits_cap);

    float g_m = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s) {
        const size_t sl = ((size_t)s * M + tok) * n_head + h;
        if (part_l[sl] > 0.0f) g_m = fmaxf(g_m, part_m[sl]);
    }
    float g_l = 0.0f;
    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int s = 0; s < n_splits; ++s) {
        const size_t sl = ((size_t)s * M + tok) * n_head + h;
        const float ls = part_l[sl];
        if (ls > 0.0f) {
            const float w = __expf(part_m[sl] - g_m);
            g_l += ls * w;
            const float* po = part_o + sl * 256 + lane * 8;
            const float4 p0 = *reinterpret_cast<const float4*>(po);
            const float4 p1 = *reinterpret_cast<const float4*>(po + 4);
            o[0] += p0.x * w; o[1] += p0.y * w; o[2] += p0.z * w; o[3] += p0.w * w;
            o[4] += p1.x * w; o[5] += p1.y * w; o[6] += p1.z * w; o[7] += p1.w * w;
        }
    }
    const float inv = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const float* gp = gate + ((size_t)tok * n_head + h) * 256 + lane * 8;
    const float4 g0 = *reinterpret_cast<const float4*>(gp);
    const float4 g1 = *reinterpret_cast<const float4*>(gp + 4);
    float val[8];
    val[0] = (o[0] * inv) * fc_sigmoid(g0.x); val[1] = (o[1] * inv) * fc_sigmoid(g0.y);
    val[2] = (o[2] * inv) * fc_sigmoid(g0.z); val[3] = (o[3] * inv) * fc_sigmoid(g0.w);
    val[4] = (o[4] * inv) * fc_sigmoid(g1.x); val[5] = (o[5] * inv) * fc_sigmoid(g1.y);
    val[6] = (o[6] * inv) * fc_sigmoid(g1.z); val[7] = (o[7] * inv) * fc_sigmoid(g1.w);

    if constexpr (!OUT_Q8_1) {
        float* op = (float*)out_ptr + ((size_t)tok * n_head + h) * 256 + lane * 8;
        *reinterpret_cast<float4*>(op)     = make_float4(val[0], val[1], val[2], val[3]);
        *reinterpret_cast<float4*>(op + 4) = make_float4(val[4], val[5], val[6], val[7]);
    } else {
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
        for (int j = 0; j < 8; ++j) { int qi = __float2int_rn(val[j] * invq); qv[j] = (int8_t)qi; sf += (float)qi; }
        sf += __shfl_xor_sync(0xffffffff, sf, 1);
        sf += __shfl_xor_sync(0xffffffff, sf, 2);
        const int blk = lane >> 2;
        const int sub = lane & 3;
        FcBlockQ8_1* qb = (FcBlockQ8_1*)out_ptr + ((size_t)tok * n_head + h) * 8 + blk;
        if (sub == 0) qb->ds = __floats2half2_rn(dsc, sf * dsc);
#pragma unroll
        for (int j = 0; j < 8; ++j) qb->qs[sub * 8 + j] = qv[j];
    }
}

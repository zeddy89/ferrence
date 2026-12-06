#pragma once
// Shared CUDA + HIP Cooperative-LDS GQA+M Split-K FlashDecoding & Prefill FlashAttention
// Supports both FP16 (512 B/row) and Q8_0 (272 B/row, 32-elem blocks) KV caches.
// Static CUDA/HIP Graph safe (fixed grid for M=1..8 dpos, dynamic n_splits inside kernel).

#include <float.h>
#include <stdint.h>

static constexpr int FC_ATTN_NS_MAX = 40;        // 2 kv_heads * 40 = 80 CTAs (2 full waves on 40-CU Strix Halo)
static constexpr int FC_ATTN_SCRATCH_SLOTS = 512; // >= 40*8 (decode) and >= 2*256 (prefill) -> 8 MiB scratch

#ifdef __HIP_PLATFORM_AMD__
static constexpr int FC_PREFILL_TM_W = 8; // 16 query tokens/block = 128 queries per KV load (RDNA3.5 1536 VGPRs/SIMD)
#else
static constexpr int FC_PREFILL_TM_W = 4; // 8 query tokens/block = 64 queries per KV load (CUDA 64K regs/SM)
#endif

struct alignas(16) FcKvRowQ8 {
    int8_t q[256]; // 256 bytes, 16-byte aligned (lane owns q[lane*8..lane*8+7])
    __half d[8];   // 16 bytes: 1 FP16 scale per 32-elem block (block = lane >> 2)
}; // sizeof == 272 bytes (16-byte aligned)

static_assert(sizeof(FcKvRowQ8) == 272, "FcKvRowQ8 must be 272 bytes");

static float* g_attn_part_m[8] = { nullptr };
static float* g_attn_part_l[8] = { nullptr };
static float* g_attn_part_o[8] = { nullptr };

extern "C" void fc_init_attn_splitk_scratch_dev(int dev) {
    if (!g_attn_part_m[dev]) {
        cudaSetDevice(dev);
        const size_t n_heads_max = 16;
        const size_t slots = (size_t)FC_ATTN_SCRATCH_SLOTS * n_heads_max;
        cudaMalloc(&g_attn_part_m[dev], slots * sizeof(float));
        cudaMalloc(&g_attn_part_l[dev], slots * sizeof(float));
        cudaMalloc(&g_attn_part_o[dev], slots * 256 * sizeof(float));
    }
}

static __device__ __forceinline__ void fc_unpack_f16x2(uint32_t w, float* dst) {
    union { uint32_t u; __half2 h2; } cvt;
    cvt.u = w;
    float2 f2 = __half22float2(cvt.h2);
    dst[0] = f2.x;
    dst[1] = f2.y;
}

static __device__ __forceinline__ void fc_unpack_i8x4(uint32_t w, float scale, float* dst) {
    dst[0] = (float)((int8_t)(w & 0xFFu)) * scale;
    dst[1] = (float)((int8_t)((w >> 8) & 0xFFu)) * scale;
    dst[2] = (float)((int8_t)((w >> 16) & 0xFFu)) * scale;
    dst[3] = (float)((int8_t)((w >> 24) & 0xFFu)) * scale;
}

static __device__ __forceinline__ int fc_attn_choose_decode_splits(int total_k) {
    int n_splits = (total_k + 127) >> 7;
    if (n_splits < 1) n_splits = 1;
    if (n_splits > FC_ATTN_NS_MAX) n_splits = FC_ATTN_NS_MAX;
    return n_splits;
}

// ======================== Q8_0 KV STORE (RMSNorm + Partial IMRoPE + Q8_0 Pack) ========================
template<bool USE_DPOS>
__global__ void k_attn_prep_qk_store_kv_q8(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    FcKvRowQ8* __restrict__ k_cache_q8,
    FcKvRowQ8* __restrict__ v_cache_q8,
    int pos_start_imm, const int32_t* __restrict__ d_pos,
    int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps
) {
    const int bidx = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    const int pos  = pos_start + tok;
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
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const float* k_src = k_in + ((size_t)tok * n_head_kv + kh) * head_dim;
        const float* v_src = v_in + ((size_t)tok * n_head_kv + kh) * head_dim;
        FcKvRowQ8* k_dst = k_cache_q8 + ((size_t)pos * n_head_kv + kh);
        FcKvRowQ8* v_dst = v_cache_q8 + ((size_t)pos * n_head_kv + kh);

        float ss = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            float kv = k_src[i];
            s_buf[i] = kv;
            ss += kv * kv;
            s_v[i] = v_src[i];
        }
        ss = fc_warp_sum(ss);
        if (lane == 0) s_wsum[wid] = ss;
        __syncthreads();

        // Pack V into 8 x Q8_0 blocks (wid 0: blocks 0..3, wid 1: blocks 4..7)
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int blk = wid * 4 + kb;
            const float val = s_v[blk * 32 + lane];
            float amax = fabsf(val);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            const float sc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            v_dst->q[blk * 32 + lane] = (int8_t)__float2int_rn(val * inv);
            if (lane == 0) v_dst->d[blk] = __float2half(sc);
        }

        // RMSNorm + in-place partial RoPE on K in s_buf[256]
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

        // Pack K into 8 x Q8_0 blocks
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int blk = wid * 4 + kb;
            const float val = s_buf[blk * 32 + lane];
            float amax = fabsf(val);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            const float sc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            k_dst->q[blk * 32 + lane] = (int8_t)__float2int_rn(val * inv);
            if (lane == 0) k_dst->d[blk] = __float2half(sc);
        }
    }
}

// ======================== DECODE / VERIFY (M=1..8) COOPERATIVE-LDS SPLIT-K FLASHDECODING ========================
// Grid: (n_head_kv=2, FC_ATTN_NS_MAX=40), Block: (32, 8) -> 8 warps = 8 GQA query heads per KV head!
// Each block streams K/V ONCE for ALL 8 GQA heads x ALL TM query tokens (up to 64x less KV traffic!).
template<int TM, bool USE_DPOS, bool KV_Q8>
__global__ void k_attn_gqa_splitk_p1(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int pos_start_imm, const int32_t* __restrict__ d_pos,
    int n_head, int n_head_kv
) {
    constexpr int BK = 8;
    const int kv_h     = blockIdx.x;
    const int split_id = blockIdx.y;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y; // 0..7 = GQA head offset within kv_h
    const int h        = kv_h * 8 + wid;

    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    const int total_k   = pos_start + TM;
    const int n_splits  = fc_attn_choose_decode_splits(total_k);
    if (split_id >= n_splits) return;

    const int chunk   = (total_k + n_splits - 1) / n_splits;
    const int t_begin = split_id * chunk;
    const int t_end   = (t_begin + chunk < total_k) ? (t_begin + chunk) : total_k;

    const float scale = 0.0625f; // 1.0 / sqrt(256)
    float q_reg[TM][8];
    float acc[TM][8];
    float m_max[TM];
    float l_sum[TM];

#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const float* qp = q + ((size_t)tm * n_head + h) * 256 + lane * 8;
        const float4 q0 = *(const float4*)(qp);
        const float4 q1 = *(const float4*)(qp + 4);
        q_reg[tm][0] = q0.x * scale; q_reg[tm][1] = q0.y * scale;
        q_reg[tm][2] = q0.z * scale; q_reg[tm][3] = q0.w * scale;
        q_reg[tm][4] = q1.x * scale; q_reg[tm][5] = q1.y * scale;
        q_reg[tm][6] = q1.z * scale; q_reg[tm][7] = q1.w * scale;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[tm][j] = 0.0f;
        m_max[tm] = -FLT_MAX;
        l_sum[tm] = 0.0f;
    }

    __shared__ uint4 s_k_f16[BK][32];
    __shared__ uint4 s_v_f16[BK][32];
    __shared__ float s_kd[BK][8];
    __shared__ float s_vd[BK][8];

    const __half* kc_f16 = (const __half*)k_cache;
    const __half* vc_f16 = (const __half*)v_cache;
    const FcKvRowQ8* kc_q8 = (const FcKvRowQ8*)k_cache;
    const FcKvRowQ8* vc_q8 = (const FcKvRowQ8*)v_cache;

    // 1. Fast branchless prefix loop: all t < min(t_end, pos_start) are valid for ALL tm in 0..TM-1!
    const int prefix_end = (t_end < pos_start) ? t_end : pos_start;
    for (int t_base = t_begin; t_base < prefix_end; t_base += BK) {
        const int t_load = t_base + wid;
        if (t_load < prefix_end) {
            if (!KV_Q8) {
                const uint4* kp = (const uint4*)(kc_f16 + ((size_t)t_load * n_head_kv + kv_h) * 256);
                const uint4* vp = (const uint4*)(vc_f16 + ((size_t)t_load * n_head_kv + kv_h) * 256);
                s_k_f16[wid][lane] = kp[lane];
                s_v_f16[wid][lane] = vp[lane];
            } else {
                const FcKvRowQ8* kr = kc_q8 + ((size_t)t_load * n_head_kv + kv_h);
                const FcKvRowQ8* vr = vc_q8 + ((size_t)t_load * n_head_kv + kv_h);
                const uint2 kq2 = *(const uint2*)(kr->q + lane * 8);
                const uint2 vq2 = *(const uint2*)(vr->q + lane * 8);
                s_k_f16[wid][lane] = make_uint4(kq2.x, kq2.y, vq2.x, vq2.y);
                if (lane < 8) {
                    s_kd[wid][lane] = __half2float(kr->d[lane]);
                    s_vd[wid][lane] = __half2float(vr->d[lane]);
                }
            }
        }
        __syncthreads();

        const int n_valid = (t_base + BK <= prefix_end) ? BK : (prefix_end - t_base);
        for (int r = 0; r < n_valid; ++r) {
            float kf[8], vf[8];
            if (!KV_Q8) {
                const uint4 k4 = s_k_f16[r][lane];
                const uint4 v4 = s_v_f16[r][lane];
                fc_unpack_f16x2(k4.x, kf);     fc_unpack_f16x2(k4.y, kf + 2);
                fc_unpack_f16x2(k4.z, kf + 4); fc_unpack_f16x2(k4.w, kf + 6);
                fc_unpack_f16x2(v4.x, vf);     fc_unpack_f16x2(v4.y, vf + 2);
                fc_unpack_f16x2(v4.z, vf + 4); fc_unpack_f16x2(v4.w, vf + 6);
            } else {
                const uint4 kv4 = s_k_f16[r][lane];
                const float kd = s_kd[r][lane >> 2];
                const float vd = s_vd[r][lane >> 2];
                fc_unpack_i8x4(kv4.x, kd, kf);     fc_unpack_i8x4(kv4.y, kd, kf + 4);
                fc_unpack_i8x4(kv4.z, vd, vf);     fc_unpack_i8x4(kv4.w, vd, vf + 4);
            }

#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                float dot = q_reg[tm][0] * kf[0] + q_reg[tm][1] * kf[1]
                          + q_reg[tm][2] * kf[2] + q_reg[tm][3] * kf[3]
                          + q_reg[tm][4] * kf[4] + q_reg[tm][5] * kf[5]
                          + q_reg[tm][6] * kf[6] + q_reg[tm][7] * kf[7];
                const float score   = fc_warp_sum(dot);
                const float new_max = fmaxf(m_max[tm], score);
                const float alpha   = (l_sum[tm] == 0.0f) ? 0.0f : expf(m_max[tm] - new_max);
                const float p_wt    = expf(score - new_max);
                l_sum[tm] = l_sum[tm] * alpha + p_wt;
                m_max[tm] = new_max;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[tm][j] = acc[tm][j] * alpha + p_wt * vf[j];
                }
            }
        }
        __syncthreads();
    }

    // 2. Causal tail: t in [max(t_begin, pos_start), t_end) (at most TM <= 8 tokens -> 1 LDS tile!)
    const int tail_start = (t_begin > pos_start) ? t_begin : pos_start;
    if (tail_start < t_end) {
        const int n_tail = t_end - tail_start;
        if (wid < n_tail) {
            const int t_load = tail_start + wid;
            if (!KV_Q8) {
                const uint4* kp = (const uint4*)(kc_f16 + ((size_t)t_load * n_head_kv + kv_h) * 256);
                const uint4* vp = (const uint4*)(vc_f16 + ((size_t)t_load * n_head_kv + kv_h) * 256);
                s_k_f16[wid][lane] = kp[lane];
                s_v_f16[wid][lane] = vp[lane];
            } else {
                const FcKvRowQ8* kr = kc_q8 + ((size_t)t_load * n_head_kv + kv_h);
                const FcKvRowQ8* vr = vc_q8 + ((size_t)t_load * n_head_kv + kv_h);
                const uint2 kq2 = *(const uint2*)(kr->q + lane * 8);
                const uint2 vq2 = *(const uint2*)(vr->q + lane * 8);
                s_k_f16[wid][lane] = make_uint4(kq2.x, kq2.y, vq2.x, vq2.y);
                if (lane < 8) {
                    s_kd[wid][lane] = __half2float(kr->d[lane]);
                    s_vd[wid][lane] = __half2float(vr->d[lane]);
                }
            }
        }
        __syncthreads();

        for (int r = 0; r < n_tail; ++r) {
            const int t_cur = tail_start + r;
            float kf[8], vf[8];
            if (!KV_Q8) {
                const uint4 k4 = s_k_f16[r][lane];
                const uint4 v4 = s_v_f16[r][lane];
                fc_unpack_f16x2(k4.x, kf);     fc_unpack_f16x2(k4.y, kf + 2);
                fc_unpack_f16x2(k4.z, kf + 4); fc_unpack_f16x2(k4.w, kf + 6);
                fc_unpack_f16x2(v4.x, vf);     fc_unpack_f16x2(v4.y, vf + 2);
                fc_unpack_f16x2(v4.z, vf + 4); fc_unpack_f16x2(v4.w, vf + 6);
            } else {
                const uint4 kv4 = s_k_f16[r][lane];
                const float kd = s_kd[r][lane >> 2];
                const float vd = s_vd[r][lane >> 2];
                fc_unpack_i8x4(kv4.x, kd, kf);     fc_unpack_i8x4(kv4.y, kd, kf + 4);
                fc_unpack_i8x4(kv4.z, vd, vf);     fc_unpack_i8x4(kv4.w, vd, vf + 4);
            }

#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                if (t_cur <= pos_start + tm) {
                    float dot = q_reg[tm][0] * kf[0] + q_reg[tm][1] * kf[1]
                              + q_reg[tm][2] * kf[2] + q_reg[tm][3] * kf[3]
                              + q_reg[tm][4] * kf[4] + q_reg[tm][5] * kf[5]
                              + q_reg[tm][6] * kf[6] + q_reg[tm][7] * kf[7];
                    const float score   = fc_warp_sum(dot);
                    const float new_max = fmaxf(m_max[tm], score);
                    const float alpha   = (l_sum[tm] == 0.0f) ? 0.0f : expf(m_max[tm] - new_max);
                    const float p_wt    = expf(score - new_max);
                    l_sum[tm] = l_sum[tm] * alpha + p_wt;
                    m_max[tm] = new_max;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[tm][j] = acc[tm][j] * alpha + p_wt * vf[j];
                    }
                }
            }
        }
    }

    // Write per-split partials
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const size_t slot = ((size_t)split_id * TM + tm) * n_head + h;
        if (lane == 0) {
            part_m[slot] = m_max[tm];
            part_l[slot] = l_sum[tm];
        }
        float* po = part_o + slot * 256 + lane * 8;
        *(float4*)(po)     = make_float4(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3]);
        *(float4*)(po + 4) = make_float4(acc[tm][4], acc[tm][5], acc[tm][6], acc[tm][7]);
    }
}

// ======================== SPLIT-K PHASE 2 REDUCTION + SIGMOID GATE (+ OPTIONAL Q8_1 PACK) ========================
// Grid: (n_head, M), Block: (32, 1)
template<bool USE_DPOS, bool OUT_Q8_1>
__global__ void k_attn_gqa_splitk_p2(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ gate,
    void* __restrict__ out_ptr,
    int M, int pos_start_imm, const int32_t* __restrict__ d_pos,
    int n_splits_override, int n_head
) {
    const int h    = blockIdx.x;
    const int tok  = blockIdx.y;
    const int lane = threadIdx.x;

    int n_splits = n_splits_override;
    if (n_splits <= 0) {
        const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
        n_splits = fc_attn_choose_decode_splits(pos_start + M);
    }

    float g_m = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s) {
        const size_t slot = ((size_t)s * M + tok) * n_head + h;
        if (part_l[slot] > 0.0f) {
            g_m = fmaxf(g_m, part_m[slot]);
        }
    }

    float g_l = 0.0f;
    float tot[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int s = 0; s < n_splits; ++s) {
        const size_t slot = ((size_t)s * M + tok) * n_head + h;
        const float pl = part_l[slot];
        if (pl > 0.0f) {
            const float sc = expf(part_m[slot] - g_m);
            g_l += pl * sc;
            const float* po = part_o + slot * 256 + lane * 8;
            const float4 o0 = *(const float4*)(po);
            const float4 o1 = *(const float4*)(po + 4);
            tot[0] += o0.x * sc; tot[1] += o0.y * sc; tot[2] += o0.z * sc; tot[3] += o0.w * sc;
            tot[4] += o1.x * sc; tot[5] += o1.y * sc; tot[6] += o1.z * sc; tot[7] += o1.w * sc;
        }
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const float* gp = gate + ((size_t)tok * n_head + h) * 256 + lane * 8;
    const float4 g0 = *(const float4*)(gp);
    const float4 g1 = *(const float4*)(gp + 4);
    float val[8];
    val[0] = (tot[0] * inv_l) * fc_sigmoid(g0.x);
    val[1] = (tot[1] * inv_l) * fc_sigmoid(g0.y);
    val[2] = (tot[2] * inv_l) * fc_sigmoid(g0.z);
    val[3] = (tot[3] * inv_l) * fc_sigmoid(g0.w);
    val[4] = (tot[4] * inv_l) * fc_sigmoid(g1.x);
    val[5] = (tot[5] * inv_l) * fc_sigmoid(g1.y);
    val[6] = (tot[6] * inv_l) * fc_sigmoid(g1.z);
    val[7] = (tot[7] * inv_l) * fc_sigmoid(g1.w);

    if (!OUT_Q8_1) {
        float* op = (float*)out_ptr + ((size_t)tok * n_head + h) * 256 + lane * 8;
        *(float4*)(op)     = make_float4(val[0], val[1], val[2], val[3]);
        *(float4*)(op + 4) = make_float4(val[4], val[5], val[6], val[7]);
    } else {
        // 4 consecutive lanes (lane >> 2 = blk in 0..7, lane & 3 = sub in 0..3) form ONE 32-elem Q8_1 block!
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(val[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        const float dsc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int8_t qv[8];
        float sf = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int qi = __float2int_rn(val[j] * inv);
            qv[j] = (int8_t)qi;
            sf += (float)qi;
        }
        sf += __shfl_xor_sync(0xffffffff, sf, 1);
        sf += __shfl_xor_sync(0xffffffff, sf, 2);
        const int blk = lane >> 2;
        const int sub = lane & 3;
        FcBlockQ8_1* qd = (FcBlockQ8_1*)out_ptr + ((size_t)tok * n_head + h) * 8 + blk;
#pragma unroll
        for (int j = 0; j < 8; ++j) qd->qs[sub * 8 + j] = qv[j];
        if (sub == 0) qd->ds = __halves2half2(__float2half(dsc), __float2half(dsc * sf));
    }
}

// ======================== PREFILL (M >= 16) 16-WARP COOPERATIVE-LDS FLASHATTENTION ========================
// Grid: (n_head_kv=2, n_splits, n_q_tiles), Block: (32, 16) -> 2 token-halves x 8 GQA heads!
// Each block processes (2 * FC_PREFILL_TM_W) query tokens x 8 GQA heads (128 queries on HIP, 64 on CUDA) per single KV stream!
template<bool KV_Q8, bool DIRECT_OUT, bool OUT_Q8_1>
__global__ void k_attn_gqa_prefill_p1(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    void* __restrict__ out_ptr,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M, int pos_start, int n_splits, int n_head, int n_head_kv
) {
    constexpr int TM_W = FC_PREFILL_TM_W;
    constexpr int BLK_M = 2 * TM_W;
    constexpr int BK = 16;

    const int kv_h     = blockIdx.x;
    const int split_id = blockIdx.y;
    const int q_tile   = blockIdx.z;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y; // 0..15
    const int half_id  = wid >> 3;    // 0 or 1
    const int g        = wid & 7;     // 0..7 GQA head offset
    const int h        = kv_h * 8 + g;

    const int blk_tok_base = q_tile * BLK_M;
    const int blk_tok_end  = (blk_tok_base + BLK_M < M) ? (blk_tok_base + BLK_M) : M;
    const int tok_sub_base = blk_tok_base + half_id * TM_W;
    const int tile_max_k   = pos_start + blk_tok_end;

    const int chunk   = (tile_max_k + n_splits - 1) / n_splits;
    const int t_begin = split_id * chunk;
    const int t_end   = (t_begin + chunk < tile_max_k) ? (t_begin + chunk) : tile_max_k;

    const float scale = 0.0625f;
    float q_reg[TM_W][8];
    float acc[TM_W][8];
    float m_max[TM_W];
    float l_sum[TM_W];

#pragma unroll
    for (int tm = 0; tm < TM_W; ++tm) {
        const int tok = tok_sub_base + tm;
        if (tok < M) {
            const float* qp = q + ((size_t)tok * n_head + h) * 256 + lane * 8;
            const float4 q0 = *(const float4*)(qp);
            const float4 q1 = *(const float4*)(qp + 4);
            q_reg[tm][0] = q0.x * scale; q_reg[tm][1] = q0.y * scale;
            q_reg[tm][2] = q0.z * scale; q_reg[tm][3] = q0.w * scale;
            q_reg[tm][4] = q1.x * scale; q_reg[tm][5] = q1.y * scale;
            q_reg[tm][6] = q1.z * scale; q_reg[tm][7] = q1.w * scale;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[tm][j] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[tm][j] = 0.0f;
        m_max[tm] = -FLT_MAX;
        l_sum[tm] = 0.0f;
    }

    __shared__ uint4 s_k_f16[BK][32];
    __shared__ uint4 s_v_f16[BK][32];
    __shared__ float s_kd[BK][8];
    __shared__ float s_vd[BK][8];

    const __half* kc_f16 = (const __half*)k_cache;
    const __half* vc_f16 = (const __half*)v_cache;
    const FcKvRowQ8* kc_q8 = (const FcKvRowQ8*)k_cache;
    const FcKvRowQ8* vc_q8 = (const FcKvRowQ8*)v_cache;

    // 1. Fast branchless prefix loop: all t < min(t_end, pos_start + blk_tok_base) are valid for EVERY token in block!
    const int prefix_limit = pos_start + blk_tok_base;
    const int prefix_end = (t_end < prefix_limit) ? t_end : prefix_limit;
    for (int t_base = t_begin; t_base < prefix_end; t_base += BK) {
        const int t_load = t_base + wid;
        if (t_load < prefix_end) {
            if (!KV_Q8) {
                const uint4* kp = (const uint4*)(kc_f16 + ((size_t)t_load * n_head_kv + kv_h) * 256);
                const uint4* vp = (const uint4*)(vc_f16 + ((size_t)t_load * n_head_kv + kv_h) * 256);
                s_k_f16[wid][lane] = kp[lane];
                s_v_f16[wid][lane] = vp[lane];
            } else {
                const FcKvRowQ8* kr = kc_q8 + ((size_t)t_load * n_head_kv + kv_h);
                const FcKvRowQ8* vr = vc_q8 + ((size_t)t_load * n_head_kv + kv_h);
                const uint2 kq2 = *(const uint2*)(kr->q + lane * 8);
                const uint2 vq2 = *(const uint2*)(vr->q + lane * 8);
                s_k_f16[wid][lane] = make_uint4(kq2.x, kq2.y, vq2.x, vq2.y);
                if (lane < 8) {
                    s_kd[wid][lane] = __half2float(kr->d[lane]);
                    s_vd[wid][lane] = __half2float(vr->d[lane]);
                }
            }
        }
        __syncthreads();

        const int n_valid = (t_base + BK <= prefix_end) ? BK : (prefix_end - t_base);
        for (int r = 0; r < n_valid; ++r) {
            float kf[8], vf[8];
            if (!KV_Q8) {
                const uint4 k4 = s_k_f16[r][lane];
                const uint4 v4 = s_v_f16[r][lane];
                fc_unpack_f16x2(k4.x, kf);     fc_unpack_f16x2(k4.y, kf + 2);
                fc_unpack_f16x2(k4.z, kf + 4); fc_unpack_f16x2(k4.w, kf + 6);
                fc_unpack_f16x2(v4.x, vf);     fc_unpack_f16x2(v4.y, vf + 2);
                fc_unpack_f16x2(v4.z, vf + 4); fc_unpack_f16x2(v4.w, vf + 6);
            } else {
                const uint4 kv4 = s_k_f16[r][lane];
                const float kd = s_kd[r][lane >> 2];
                const float vd = s_vd[r][lane >> 2];
                fc_unpack_i8x4(kv4.x, kd, kf);     fc_unpack_i8x4(kv4.y, kd, kf + 4);
                fc_unpack_i8x4(kv4.z, vd, vf);     fc_unpack_i8x4(kv4.w, vd, vf + 4);
            }

#pragma unroll
            for (int tm = 0; tm < TM_W; ++tm) {
                float dot = q_reg[tm][0] * kf[0] + q_reg[tm][1] * kf[1]
                          + q_reg[tm][2] * kf[2] + q_reg[tm][3] * kf[3]
                          + q_reg[tm][4] * kf[4] + q_reg[tm][5] * kf[5]
                          + q_reg[tm][6] * kf[6] + q_reg[tm][7] * kf[7];
                const float score   = fc_warp_sum(dot);
                const float new_max = fmaxf(m_max[tm], score);
                const float alpha   = (l_sum[tm] == 0.0f) ? 0.0f : expf(m_max[tm] - new_max);
                const float p_wt    = expf(score - new_max);
                l_sum[tm] = l_sum[tm] * alpha + p_wt;
                m_max[tm] = new_max;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[tm][j] = acc[tm][j] * alpha + p_wt * vf[j];
                }
            }
        }
        __syncthreads();
    }

    // 2. Causal tail: t in [max(t_begin, prefix_limit), t_end) (at most BLK_M <= 16 tokens -> 1 LDS tile!)
    const int tail_start = (t_begin > prefix_limit) ? t_begin : prefix_limit;
    if (tail_start < t_end) {
        const int n_tail = t_end - tail_start;
        if (wid < n_tail) {
            const int t_load = tail_start + wid;
            if (!KV_Q8) {
                const uint4* kp = (const uint4*)(kc_f16 + ((size_t)t_load * n_head_kv + kv_h) * 256);
                const uint4* vp = (const uint4*)(vc_f16 + ((size_t)t_load * n_head_kv + kv_h) * 256);
                s_k_f16[wid][lane] = kp[lane];
                s_v_f16[wid][lane] = vp[lane];
            } else {
                const FcKvRowQ8* kr = kc_q8 + ((size_t)t_load * n_head_kv + kv_h);
                const FcKvRowQ8* vr = vc_q8 + ((size_t)t_load * n_head_kv + kv_h);
                const uint2 kq2 = *(const uint2*)(kr->q + lane * 8);
                const uint2 vq2 = *(const uint2*)(vr->q + lane * 8);
                s_k_f16[wid][lane] = make_uint4(kq2.x, kq2.y, vq2.x, vq2.y);
                if (lane < 8) {
                    s_kd[wid][lane] = __half2float(kr->d[lane]);
                    s_vd[wid][lane] = __half2float(vr->d[lane]);
                }
            }
        }
        __syncthreads();

        for (int r = 0; r < n_tail; ++r) {
            const int t_cur = tail_start + r;
            float kf[8], vf[8];
            if (!KV_Q8) {
                const uint4 k4 = s_k_f16[r][lane];
                const uint4 v4 = s_v_f16[r][lane];
                fc_unpack_f16x2(k4.x, kf);     fc_unpack_f16x2(k4.y, kf + 2);
                fc_unpack_f16x2(k4.z, kf + 4); fc_unpack_f16x2(k4.w, kf + 6);
                fc_unpack_f16x2(v4.x, vf);     fc_unpack_f16x2(v4.y, vf + 2);
                fc_unpack_f16x2(v4.z, vf + 4); fc_unpack_f16x2(v4.w, vf + 6);
            } else {
                const uint4 kv4 = s_k_f16[r][lane];
                const float kd = s_kd[r][lane >> 2];
                const float vd = s_vd[r][lane >> 2];
                fc_unpack_i8x4(kv4.x, kd, kf);     fc_unpack_i8x4(kv4.y, kd, kf + 4);
                fc_unpack_i8x4(kv4.z, vd, vf);     fc_unpack_i8x4(kv4.w, vd, vf + 4);
            }

#pragma unroll
            for (int tm = 0; tm < TM_W; ++tm) {
                const int tok = tok_sub_base + tm;
                if (tok < M && t_cur <= pos_start + tok) {
                    float dot = q_reg[tm][0] * kf[0] + q_reg[tm][1] * kf[1]
                              + q_reg[tm][2] * kf[2] + q_reg[tm][3] * kf[3]
                              + q_reg[tm][4] * kf[4] + q_reg[tm][5] * kf[5]
                              + q_reg[tm][6] * kf[6] + q_reg[tm][7] * kf[7];
                    const float score   = fc_warp_sum(dot);
                    const float new_max = fmaxf(m_max[tm], score);
                    const float alpha   = (l_sum[tm] == 0.0f) ? 0.0f : expf(m_max[tm] - new_max);
                    const float p_wt    = expf(score - new_max);
                    l_sum[tm] = l_sum[tm] * alpha + p_wt;
                    m_max[tm] = new_max;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[tm][j] = acc[tm][j] * alpha + p_wt * vf[j];
                    }
                }
            }
        }
    }

    // Write output directly (n_splits == 1) or partials (n_splits > 1)
#pragma unroll
    for (int tm = 0; tm < TM_W; ++tm) {
        const int tok = tok_sub_base + tm;
        if (tok >= M) continue;
        if (DIRECT_OUT) {
            const float inv_l = (l_sum[tm] > 0.0f) ? (1.0f / l_sum[tm]) : 0.0f;
            const float* gp = gate + ((size_t)tok * n_head + h) * 256 + lane * 8;
            const float4 g0 = *(const float4*)(gp);
            const float4 g1 = *(const float4*)(gp + 4);
            float val[8];
            val[0] = (acc[tm][0] * inv_l) * fc_sigmoid(g0.x);
            val[1] = (acc[tm][1] * inv_l) * fc_sigmoid(g0.y);
            val[2] = (acc[tm][2] * inv_l) * fc_sigmoid(g0.z);
            val[3] = (acc[tm][3] * inv_l) * fc_sigmoid(g0.w);
            val[4] = (acc[tm][4] * inv_l) * fc_sigmoid(g1.x);
            val[5] = (acc[tm][5] * inv_l) * fc_sigmoid(g1.y);
            val[6] = (acc[tm][6] * inv_l) * fc_sigmoid(g1.z);
            val[7] = (acc[tm][7] * inv_l) * fc_sigmoid(g1.w);
            if (!OUT_Q8_1) {
                float* op = (float*)out_ptr + ((size_t)tok * n_head + h) * 256 + lane * 8;
                *(float4*)(op)     = make_float4(val[0], val[1], val[2], val[3]);
                *(float4*)(op + 4) = make_float4(val[4], val[5], val[6], val[7]);
            } else {
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(val[j]));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
                const float dsc = amax * (1.0f / 127.0f);
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int8_t qv[8];
                float sf = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int qi = __float2int_rn(val[j] * inv);
                    qv[j] = (int8_t)qi;
                    sf += (float)qi;
                }
                sf += __shfl_xor_sync(0xffffffff, sf, 1);
                sf += __shfl_xor_sync(0xffffffff, sf, 2);
                const int blk = lane >> 2;
                const int sub = lane & 3;
                FcBlockQ8_1* qd = (FcBlockQ8_1*)out_ptr + ((size_t)tok * n_head + h) * 8 + blk;
#pragma unroll
                for (int j = 0; j < 8; ++j) qd->qs[sub * 8 + j] = qv[j];
                if (sub == 0) qd->ds = __halves2half2(__float2half(dsc), __float2half(dsc * sf));
            }
        } else {
            const size_t slot = ((size_t)split_id * M + tok) * n_head + h;
            if (lane == 0) {
                part_m[slot] = m_max[tm];
                part_l[slot] = l_sum[tm];
            }
            float* po = part_o + slot * 256 + lane * 8;
            *(float4*)(po)     = make_float4(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3]);
            *(float4*)(po + 4) = make_float4(acc[tm][4], acc[tm][5], acc[tm][6], acc[tm][7]);
        }
    }
}

// ======================== HOST DISPATCH HELPERS ========================
template<bool USE_DPOS, bool KV_Q8, bool OUT_Q8_1>
static inline int fc_launch_attn_decode_flash(
    const float* q, const float* gate,
    const void* k_cache, const void* v_cache,
    void* out_ptr, int M, int pos_start, const int32_t* d_pos,
    int n_head, int n_head_kv, cudaStream_t stream
) {
    int dev = 0; cudaGetDevice(&dev);
    if (!g_attn_part_m[dev]) fc_init_attn_splitk_scratch_dev(dev);
    dim3 g1(n_head_kv, FC_ATTN_NS_MAX);
    dim3 b1(32, 8);
    switch (M) {
        case 1: k_attn_gqa_splitk_p1<1, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv); break;
        case 2: k_attn_gqa_splitk_p1<2, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv); break;
        case 3: k_attn_gqa_splitk_p1<3, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv); break;
        case 4: k_attn_gqa_splitk_p1<4, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv); break;
        case 5: k_attn_gqa_splitk_p1<5, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv); break;
        case 6: k_attn_gqa_splitk_p1<6, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv); break;
        case 7: k_attn_gqa_splitk_p1<7, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv); break;
        case 8: k_attn_gqa_splitk_p1<8, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv); break;
        default: return -1;
    }
    dim3 g2(n_head, M);
    k_attn_gqa_splitk_p2<USE_DPOS, OUT_Q8_1><<<g2, 32, 0, stream>>>(
        g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
        gate, out_ptr, M, pos_start, d_pos, 0, n_head
    );
    return (int)cudaGetLastError();
}

template<bool KV_Q8, bool OUT_Q8_1>
static inline int fc_launch_attn_prefill_flash(
    const float* q, const float* gate,
    const void* k_cache, const void* v_cache,
    void* out_ptr, int M, int pos_start,
    int n_head, int n_head_kv, cudaStream_t stream
) {
    constexpr int BLK_M = 2 * FC_PREFILL_TM_W;
    const int n_q_tiles = (M + BLK_M - 1) / BLK_M;
    const int total_k   = pos_start + M;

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

    dim3 g1(n_head_kv, n_splits, n_q_tiles);
    dim3 b1(32, 16);
    if (n_splits == 1) {
        k_attn_gqa_prefill_p1<KV_Q8, true, OUT_Q8_1><<<g1, b1, 0, stream>>>(
            q, gate, k_cache, v_cache, out_ptr, nullptr, nullptr, nullptr,
            M, pos_start, 1, n_head, n_head_kv
        );
    } else {
        int dev = 0; cudaGetDevice(&dev);
        if (!g_attn_part_m[dev]) fc_init_attn_splitk_scratch_dev(dev);
        k_attn_gqa_prefill_p1<KV_Q8, false, OUT_Q8_1><<<g1, b1, 0, stream>>>(
            q, gate, k_cache, v_cache, nullptr,
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            M, pos_start, n_splits, n_head, n_head_kv
        );
        dim3 g2(n_head, M);
        k_attn_gqa_splitk_p2<false, OUT_Q8_1><<<g2, 32, 0, stream>>>(
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            gate, out_ptr, M, pos_start, nullptr, n_splits, n_head
        );
    }
    return (int)cudaGetLastError();
}

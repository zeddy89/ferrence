#pragma once
// Shared CUDA + HIP Cooperative-LDS GQA+M Split-K FlashDecoding & Prefill FlashAttention
// Supports both FP16 (512 B/row) and Q8_0 (272 B/row, 32-elem blocks) KV caches.
// Static CUDA/HIP Graph safe (fixed grid for M=1..8 dpos, dynamic n_splits inside kernel).

#include <float.h>
#include <stdint.h>

#ifdef __HIP_PLATFORM_AMD__
static constexpr int FC_ATTN_NS_MAX = 40;        // 2 kv_heads * 40 = 80 CTAs (2 full waves on 40-CU Strix Halo)
static constexpr int FC_ATTN_SCRATCH_SLOTS = 512; // >= 40*8 (decode) and >= 2*256 (prefill) -> 8 MiB scratch
#else
static constexpr int FC_ATTN_NS_MAX = 70;        // 2 kv_heads * 70 = 140 CTAs (exact 2 blks/SM on 70-SM 5070 Ti & <2 on 84-SM 5080, 0 tail wave!)
static constexpr int FC_ATTN_SCRATCH_SLOTS = 560; // >= 70*8 (decode) and >= 2*256 (prefill) -> 8.75 MiB scratch
#endif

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

// ======================== TIERED VRAM + ZERO-COPY HOST-RAM KV SPILL ========================
struct FcKvSpillSlot {
    const void* vram_ptr;
    void*       spill_ptr;
};
struct FcKvSpillArg {
    void* k_spill;
    void* v_spill;
    int   vram_ctx;
    int   _pad;
};
static constexpr int FC_KV_SPILL_MAX = 128;
struct FcKvSpillHostTable {
    int count;
    int vram_ctx;
    FcKvSpillSlot slots[FC_KV_SPILL_MAX];
};
static FcKvSpillHostTable g_kv_spill_host[8] = {};
static int g_kv_spill_any = 0;

static inline FcKvSpillArg fc_kv_lookup_host(const void* k_vram, const void* v_vram) {
    FcKvSpillArg out = { nullptr, nullptr, 0, 0 };
    if (!g_kv_spill_any) return out;
    for (int d = 0; d < 8; ++d) {
        const FcKvSpillHostTable& tbl = g_kv_spill_host[d];
        if (tbl.count <= 0) continue;
        for (int i = 0; i < tbl.count; ++i) {
            if (tbl.slots[i].vram_ptr == k_vram) out.k_spill = tbl.slots[i].spill_ptr;
            if (tbl.slots[i].vram_ptr == v_vram) out.v_spill = tbl.slots[i].spill_ptr;
        }
        if (out.k_spill != nullptr || out.v_spill != nullptr) {
            out.vram_ctx = tbl.vram_ctx;
            return out;
        }
    }
    return out;
}

template<typename T>
static __device__ __forceinline__ const T* fc_kv_row_const(
    const T* vram, const T* spill, int vctx, int pos, int n_head_kv, int kh, size_t elems_per_head
) {
    if (spill != nullptr && pos >= vctx) {
        return spill + ((size_t)(pos - vctx) * n_head_kv + kh) * elems_per_head;
    }
    return vram + ((size_t)pos * n_head_kv + kh) * elems_per_head;
}

template<typename T>
static __device__ __forceinline__ T* fc_kv_row_mut(
    T* vram, T* spill, int vctx, int pos, int n_head_kv, int kh, size_t elems_per_head
) {
    if (spill != nullptr && pos >= vctx) {
        return spill + ((size_t)(pos - vctx) * n_head_kv + kh) * elems_per_head;
    }
    return vram + ((size_t)pos * n_head_kv + kh) * elems_per_head;
}

extern "C" int fc_kv_spill_register(
    int dev,
    const void* const* vram_ptrs,
    void* const* spill_ptrs,
    int count,
    int vram_ctx
) {
    if (dev < 0 || dev >= 8 || count < 0 || count > FC_KV_SPILL_MAX) return -1;
    FcKvSpillHostTable& tbl = g_kv_spill_host[dev];
    tbl.count = count;
    tbl.vram_ctx = (count > 0) ? vram_ctx : 0;
    for (int i = 0; i < count; ++i) {
        tbl.slots[i].vram_ptr  = vram_ptrs[i];
        tbl.slots[i].spill_ptr = spill_ptrs[i];
    }
    int any = 0;
    for (int d = 0; d < 8; ++d) {
        if (g_kv_spill_host[d].count > 0) { any = 1; break; }
    }
    g_kv_spill_any = any;
    return 0;
}

static float* g_attn_part_m[8] = { nullptr };
static float* g_attn_part_l[8] = { nullptr };
static float* g_attn_part_o[8] = { nullptr };

#ifndef __HIP_PLATFORM_AMD__
static void fc_init_attn_wmma_carveout_dev(int dev);
#endif

extern "C" void fc_init_attn_splitk_scratch_dev(int dev) {
    if (!g_attn_part_m[dev]) {
        cudaSetDevice(dev);
        const size_t n_heads_max = 16;
        const size_t slots = (size_t)FC_ATTN_SCRATCH_SLOTS * n_heads_max;
        cudaMalloc(&g_attn_part_m[dev], slots * sizeof(float));
        cudaMalloc(&g_attn_part_l[dev], slots * sizeof(float));
        cudaMalloc(&g_attn_part_o[dev], slots * 256 * sizeof(float));
#ifndef __HIP_PLATFORM_AMD__
        fc_init_attn_wmma_carveout_dev(dev);
#endif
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

static __device__ __forceinline__ void fc_unpack_i8x4_raw(uint32_t w, float* dst) {
    dst[0] = (float)((int8_t)(w & 0xFFu));
    dst[1] = (float)((int8_t)((w >> 8) & 0xFFu));
    dst[2] = (float)((int8_t)((w >> 16) & 0xFFu));
    dst[3] = (float)((int8_t)((w >> 24) & 0xFFu));
}

static __device__ __forceinline__ int fc_dp4a_attn(int a, int b, int c) {
#ifdef __HIP_PLATFORM_AMD__
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return __dp4a(a, b, c);
#endif
}

static __device__ __forceinline__ float fc_fast_expf(float x) {
#ifdef __HIP_PLATFORM_AMD__
    return expf(x);
#else
    return __expf(x);
#endif
}

static __device__ __forceinline__ int fc_attn_choose_decode_splits(int total_k) {
    int n_splits = (total_k + 127) >> 7;
    if (n_splits < 1) n_splits = 1;
    if (n_splits > FC_ATTN_NS_MAX) n_splits = FC_ATTN_NS_MAX;
    return n_splits;
}

static __device__ __forceinline__ int fc_verify_splits(int total_k) {
    return min((total_k + 31) >> 5, FC_ATTN_NS_MAX);
}

// ======================== Q8_0 KV STORE (RMSNorm + Partial IMRoPE + Q8_0 Pack) ========================
template<bool USE_DPOS, bool TREE = false>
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
    int rope_dim, float rope_base, float eps,
    FcKvSpillArg sp
) {
    const int bidx = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    // Siblings occupy separate KV rows but share the same RoPE position.
    const int slot = pos_start + tok;
    const int pos = TREE ? pos_start + __popc(d_pos[1 + tok]) - 1 : slot;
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
        FcKvRowQ8* k_dst = fc_kv_row_mut(k_cache_q8, (FcKvRowQ8*)sp.k_spill, sp.vram_ctx, slot, n_head_kv, kh, 1);
        FcKvRowQ8* v_dst = fc_kv_row_mut(v_cache_q8, (FcKvRowQ8*)sp.v_spill, sp.vram_ctx, slot, n_head_kv, kh, 1);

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
#ifndef __HIP_PLATFORM_AMD__
__launch_bounds__(256, 2)
#endif
__global__ void k_attn_gqa_splitk_p1(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int pos_start_imm, const int32_t* __restrict__ d_pos,
    int n_head, int n_head_kv, FcKvSpillArg sp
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
    // Compact Q storage halves register pressure (235 -> <=128 regs -> 2x occupancy!):
    // - KV_Q8=true:  per-32-elem Q8_0 packed into 2x int32 + 1 scale (24 regs for TM=8 vs 64!) + native dp4a!
    // - KV_Q8=false: packed __half2 x4 (32 regs for TM=8 vs 64!)
    int32_t q_i8[KV_Q8 ? TM : 1][2];
    float   q_sc[KV_Q8 ? TM : 1];
    __half2 q_h2[KV_Q8 ? 1 : TM][4];

    float acc[TM][8];
    float m_max[TM];
    float l_sum[TM];

#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const float* qp = q + ((size_t)tm * n_head + h) * 256 + lane * 8;
        const float4 q0 = *(const float4*)(qp);
        const float4 q1 = *(const float4*)(qp + 4);
        if constexpr (KV_Q8) {
            float qv[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
            float amax = fmaxf(fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
                               fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            q_sc[tm] = (amax * (1.0f / 127.0f)) * scale;
            const uint32_t b0 = (uint8_t)(int8_t)__float2int_rn(qv[0] * inv);
            const uint32_t b1 = (uint8_t)(int8_t)__float2int_rn(qv[1] * inv);
            const uint32_t b2 = (uint8_t)(int8_t)__float2int_rn(qv[2] * inv);
            const uint32_t b3 = (uint8_t)(int8_t)__float2int_rn(qv[3] * inv);
            const uint32_t b4 = (uint8_t)(int8_t)__float2int_rn(qv[4] * inv);
            const uint32_t b5 = (uint8_t)(int8_t)__float2int_rn(qv[5] * inv);
            const uint32_t b6 = (uint8_t)(int8_t)__float2int_rn(qv[6] * inv);
            const uint32_t b7 = (uint8_t)(int8_t)__float2int_rn(qv[7] * inv);
            q_i8[tm][0] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            q_i8[tm][1] = (int32_t)(b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
        } else {
            q_h2[tm][0] = __floats2half2_rn(q0.x * scale, q0.y * scale);
            q_h2[tm][1] = __floats2half2_rn(q0.z * scale, q0.w * scale);
            q_h2[tm][2] = __floats2half2_rn(q1.x * scale, q1.y * scale);
            q_h2[tm][3] = __floats2half2_rn(q1.z * scale, q1.w * scale);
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

    const int kv_vctx = sp.vram_ctx;
    const __half* kc_f16 = (const __half*)k_cache;
    const __half* vc_f16 = (const __half*)v_cache;
    const __half* kc_f16_sp = (const __half*)sp.k_spill;
    const __half* vc_f16_sp = (const __half*)sp.v_spill;
    const FcKvRowQ8* kc_q8 = (const FcKvRowQ8*)k_cache;
    const FcKvRowQ8* vc_q8 = (const FcKvRowQ8*)v_cache;
    const FcKvRowQ8* kc_q8_sp = (const FcKvRowQ8*)sp.k_spill;
    const FcKvRowQ8* vc_q8_sp = (const FcKvRowQ8*)sp.v_spill;

    // 1. Fast branchless prefix loop: all t < min(t_end, pos_start) are valid for ALL tm in 0..TM-1!
    const int prefix_end = (t_end < pos_start) ? t_end : pos_start;
    for (int t_base = t_begin; t_base < prefix_end; t_base += BK) {
        const int t_load = t_base + wid;
        if (t_load < prefix_end) {
            if constexpr (!KV_Q8) {
                const uint4* kp = (const uint4*)fc_kv_row_const(kc_f16, kc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                const uint4* vp = (const uint4*)fc_kv_row_const(vc_f16, vc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                s_k_f16[wid][lane] = kp[lane];
                s_v_f16[wid][lane] = vp[lane];
            } else {
                const FcKvRowQ8* kr = fc_kv_row_const(kc_q8, kc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
                const FcKvRowQ8* vr = fc_kv_row_const(vc_q8, vc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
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
            if constexpr (KV_Q8) {
                const uint4 kv4 = s_k_f16[r][lane];
                const float kd = s_kd[r][lane >> 2];
                const float vd = s_vd[r][lane >> 2];
                float vf_raw[8];
                fc_unpack_i8x4_raw(kv4.z, vf_raw);
                fc_unpack_i8x4_raw(kv4.w, vf_raw + 4);

#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    int di = fc_dp4a_attn(q_i8[tm][0], (int)kv4.x, 0);
                    di     = fc_dp4a_attn(q_i8[tm][1], (int)kv4.y, di);
                    const float dot   = (float)di * (q_sc[tm] * kd);
                    const float score = fc_warp_sum(dot);
                    // Warp-uniform branch: 99.9% of KV tokens skip expf(m_max-score) & acc rescale!
                    if (score > m_max[tm]) {
                        const float alpha = (l_sum[tm] == 0.0f) ? 0.0f : fc_fast_expf(m_max[tm] - score);
                        l_sum[tm] = l_sum[tm] * alpha + 1.0f;
                        m_max[tm] = score;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[tm][j] = fmaf(acc[tm][j], alpha, vd * vf_raw[j]);
                        }
                    } else {
                        const float p_wt = fc_fast_expf(score - m_max[tm]);
                        l_sum[tm] += p_wt;
                        const float pv = p_wt * vd;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[tm][j] = fmaf(pv, vf_raw[j], acc[tm][j]);
                        }
                    }
                }
            } else {
                const uint4 k4 = s_k_f16[r][lane];
                const uint4 v4 = s_v_f16[r][lane];
                float kf[8], vf[8];
                fc_unpack_f16x2(k4.x, kf);     fc_unpack_f16x2(k4.y, kf + 2);
                fc_unpack_f16x2(k4.z, kf + 4); fc_unpack_f16x2(k4.w, kf + 6);
                fc_unpack_f16x2(v4.x, vf);     fc_unpack_f16x2(v4.y, vf + 2);
                fc_unpack_f16x2(v4.z, vf + 4); fc_unpack_f16x2(v4.w, vf + 6);

#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    const float2 q01 = __half22float2(q_h2[tm][0]);
                    const float2 q23 = __half22float2(q_h2[tm][1]);
                    const float2 q45 = __half22float2(q_h2[tm][2]);
                    const float2 q67 = __half22float2(q_h2[tm][3]);
                    float dot = q01.x * kf[0] + q01.y * kf[1]
                              + q23.x * kf[2] + q23.y * kf[3]
                              + q45.x * kf[4] + q45.y * kf[5]
                              + q67.x * kf[6] + q67.y * kf[7];
                    const float score = fc_warp_sum(dot);
                    if (score > m_max[tm]) {
                        const float alpha = (l_sum[tm] == 0.0f) ? 0.0f : fc_fast_expf(m_max[tm] - score);
                        l_sum[tm] = l_sum[tm] * alpha + 1.0f;
                        m_max[tm] = score;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[tm][j] = fmaf(acc[tm][j], alpha, vf[j]);
                        }
                    } else {
                        const float p_wt = fc_fast_expf(score - m_max[tm]);
                        l_sum[tm] += p_wt;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[tm][j] = fmaf(p_wt, vf[j], acc[tm][j]);
                        }
                    }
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
            if constexpr (!KV_Q8) {
                const uint4* kp = (const uint4*)fc_kv_row_const(kc_f16, kc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                const uint4* vp = (const uint4*)fc_kv_row_const(vc_f16, vc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                s_k_f16[wid][lane] = kp[lane];
                s_v_f16[wid][lane] = vp[lane];
            } else {
                const FcKvRowQ8* kr = fc_kv_row_const(kc_q8, kc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
                const FcKvRowQ8* vr = fc_kv_row_const(vc_q8, vc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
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
            if constexpr (KV_Q8) {
                const uint4 kv4 = s_k_f16[r][lane];
                const float kd = s_kd[r][lane >> 2];
                const float vd = s_vd[r][lane >> 2];
                float vf_raw[8];
                fc_unpack_i8x4_raw(kv4.z, vf_raw);
                fc_unpack_i8x4_raw(kv4.w, vf_raw + 4);
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (t_cur <= pos_start + tm) {
                        int di = fc_dp4a_attn(q_i8[tm][0], (int)kv4.x, 0);
                        di     = fc_dp4a_attn(q_i8[tm][1], (int)kv4.y, di);
                        const float dot   = (float)di * (q_sc[tm] * kd);
                        const float score = fc_warp_sum(dot);
                        if (score > m_max[tm]) {
                            const float alpha = (l_sum[tm] == 0.0f) ? 0.0f : fc_fast_expf(m_max[tm] - score);
                            l_sum[tm] = l_sum[tm] * alpha + 1.0f;
                            m_max[tm] = score;
#pragma unroll
                            for (int j = 0; j < 8; ++j) acc[tm][j] = fmaf(acc[tm][j], alpha, vd * vf_raw[j]);
                        } else {
                            const float p_wt = fc_fast_expf(score - m_max[tm]);
                            l_sum[tm] += p_wt;
                            const float pv = p_wt * vd;
#pragma unroll
                            for (int j = 0; j < 8; ++j) acc[tm][j] = fmaf(pv, vf_raw[j], acc[tm][j]);
                        }
                    }
                }
            } else {
                const uint4 k4 = s_k_f16[r][lane];
                const uint4 v4 = s_v_f16[r][lane];
                float kf[8], vf[8];
                fc_unpack_f16x2(k4.x, kf);     fc_unpack_f16x2(k4.y, kf + 2);
                fc_unpack_f16x2(k4.z, kf + 4); fc_unpack_f16x2(k4.w, kf + 6);
                fc_unpack_f16x2(v4.x, vf);     fc_unpack_f16x2(v4.y, vf + 2);
                fc_unpack_f16x2(v4.z, vf + 4); fc_unpack_f16x2(v4.w, vf + 6);
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (t_cur <= pos_start + tm) {
                        const float2 q01 = __half22float2(q_h2[tm][0]);
                        const float2 q23 = __half22float2(q_h2[tm][1]);
                        const float2 q45 = __half22float2(q_h2[tm][2]);
                        const float2 q67 = __half22float2(q_h2[tm][3]);
                        float dot = q01.x * kf[0] + q01.y * kf[1]
                                  + q23.x * kf[2] + q23.y * kf[3]
                                  + q45.x * kf[4] + q45.y * kf[5]
                                  + q67.x * kf[6] + q67.y * kf[7];
                        const float score = fc_warp_sum(dot);
                        if (score > m_max[tm]) {
                            const float alpha = (l_sum[tm] == 0.0f) ? 0.0f : fc_fast_expf(m_max[tm] - score);
                            l_sum[tm] = l_sum[tm] * alpha + 1.0f;
                            m_max[tm] = score;
#pragma unroll
                            for (int j = 0; j < 8; ++j) acc[tm][j] = fmaf(acc[tm][j], alpha, vf[j]);
                        } else {
                            const float p_wt = fc_fast_expf(score - m_max[tm]);
                            l_sum[tm] += p_wt;
#pragma unroll
                            for (int j = 0; j < 8; ++j) acc[tm][j] = fmaf(p_wt, vf[j], acc[tm][j]);
                        }
                    }
                }
            }
        }
    }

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
        n_splits = n_splits_override < 0 ? fc_verify_splits(pos_start + M)
                                         : fc_attn_choose_decode_splits(pos_start + M);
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
    int M, int pos_start, int n_splits, int n_head, int n_head_kv, FcKvSpillArg sp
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

    const int kv_vctx = sp.vram_ctx;
    const __half* kc_f16 = (const __half*)k_cache;
    const __half* vc_f16 = (const __half*)v_cache;
    const __half* kc_f16_sp = (const __half*)sp.k_spill;
    const __half* vc_f16_sp = (const __half*)sp.v_spill;
    const FcKvRowQ8* kc_q8 = (const FcKvRowQ8*)k_cache;
    const FcKvRowQ8* vc_q8 = (const FcKvRowQ8*)v_cache;
    const FcKvRowQ8* kc_q8_sp = (const FcKvRowQ8*)sp.k_spill;
    const FcKvRowQ8* vc_q8_sp = (const FcKvRowQ8*)sp.v_spill;

    // 1. Fast branchless prefix loop: all t < min(t_end, pos_start + blk_tok_base) are valid for EVERY token in block!
    const int prefix_limit = pos_start + blk_tok_base;
    const int prefix_end = (t_end < prefix_limit) ? t_end : prefix_limit;
    for (int t_base = t_begin; t_base < prefix_end; t_base += BK) {
        const int t_load = t_base + wid;
        if (t_load < prefix_end) {
            if (!KV_Q8) {
                const uint4* kp = (const uint4*)fc_kv_row_const(kc_f16, kc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                const uint4* vp = (const uint4*)fc_kv_row_const(vc_f16, vc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                s_k_f16[wid][lane] = kp[lane];
                s_v_f16[wid][lane] = vp[lane];
            } else {
                const FcKvRowQ8* kr = fc_kv_row_const(kc_q8, kc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
                const FcKvRowQ8* vr = fc_kv_row_const(vc_q8, vc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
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
                const uint4* kp = (const uint4*)fc_kv_row_const(kc_f16, kc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                const uint4* vp = (const uint4*)fc_kv_row_const(vc_f16, vc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                s_k_f16[wid][lane] = kp[lane];
                s_v_f16[wid][lane] = vp[lane];
            } else {
                const FcKvRowQ8* kr = fc_kv_row_const(kc_q8, kc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
                const FcKvRowQ8* vr = fc_kv_row_const(vc_q8, vc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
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

#ifndef __HIP_PLATFORM_AMD__
#include "attn_wmma.cuh"

static void fc_init_attn_wmma_carveout_dev(int dev) {
    cudaSetDevice(dev);
    auto set100 = [](const void* fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    set100((const void*)k_attn_gqa_wmma_prefill_p1<false, true,  false>);
    set100((const void*)k_attn_gqa_wmma_prefill_p1<false, false, false>);
    set100((const void*)k_attn_gqa_wmma_prefill_p1<true,  true,  false>);
    set100((const void*)k_attn_gqa_wmma_prefill_p1<true,  false, false>);
    set100((const void*)k_attn_gqa_wmma_prefill_p1<false, true,  true>);
    set100((const void*)k_attn_gqa_wmma_prefill_p1<false, false, true>);
    set100((const void*)k_attn_gqa_wmma_prefill_p1<true,  true,  true>);
    set100((const void*)k_attn_gqa_wmma_prefill_p1<true,  false, true>);
    auto set96k = [](const void* fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    set96k((const void*)k_attn_gqa_wmma_prefill_v3_f16acc<false, true,  false>);
    set96k((const void*)k_attn_gqa_wmma_prefill_v3_f16acc<false, false, false>);
    set96k((const void*)k_attn_gqa_wmma_prefill_v3_f16acc<true,  true,  false>);
    set96k((const void*)k_attn_gqa_wmma_prefill_v3_f16acc<true,  false, false>);
    set96k((const void*)k_attn_gqa_wmma_prefill_v3_f16acc<false, true,  true>);
    set96k((const void*)k_attn_gqa_wmma_prefill_v3_f16acc<false, false, true>);
    set96k((const void*)k_attn_gqa_wmma_prefill_v3_f16acc<true,  true,  true>);
    set96k((const void*)k_attn_gqa_wmma_prefill_v3_f16acc<true,  false, true>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<4, false, false>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<5, false, false>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<6, false, false>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<7, false, false>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<8, false, false>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<4, true,  false>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<5, true,  false>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<6, true,  false>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<7, true,  false>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<8, true,  false>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<4, false, true>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<5, false, true>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<6, false, true>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<7, false, true>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<8, false, true>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<4, true,  true>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<5, true,  true>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<6, true,  true>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<7, true,  true>);
    set100((const void*)k_attn_gqa_wmma_decode_p1<8, true,  true>);
}
#endif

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
    const FcKvSpillArg sp = fc_kv_lookup_host(k_cache, v_cache);
    dim3 g1(n_head_kv, FC_ATTN_NS_MAX);
#ifndef __HIP_PLATFORM_AMD__
    // Use the same Q precision for short and long verification blocks.
    constexpr bool fixed_tiles = USE_DPOS && KV_Q8;
    if (M >= (fixed_tiles ? 2 : 4) && M <= 8) {
        dim3 b_wmma(32, 4);
        switch (M) {
            case 2:
                k_attn_gqa_wmma_decode_p1<2, USE_DPOS, KV_Q8><<<g1, b_wmma, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp);
                break;
            case 3:
                k_attn_gqa_wmma_decode_p1<3, USE_DPOS, KV_Q8><<<g1, b_wmma, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp);
                break;
            case 4:
                k_attn_gqa_wmma_decode_p1<4, USE_DPOS, KV_Q8><<<g1, b_wmma, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp);
                break;
            case 5:
                k_attn_gqa_wmma_decode_p1<5, USE_DPOS, KV_Q8><<<g1, b_wmma, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp);
                break;
            case 6:
                k_attn_gqa_wmma_decode_p1<6, USE_DPOS, KV_Q8><<<g1, b_wmma, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp);
                break;
            case 7:
                k_attn_gqa_wmma_decode_p1<7, USE_DPOS, KV_Q8><<<g1, b_wmma, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp);
                break;
            case 8:
                k_attn_gqa_wmma_decode_p1<8, USE_DPOS, KV_Q8><<<g1, b_wmma, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp);
                break;
        }
        dim3 g2(n_head, M);
        k_attn_gqa_splitk_p2<USE_DPOS, OUT_Q8_1><<<g2, 32, 0, stream>>>(
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            gate, out_ptr, M, pos_start, d_pos, fixed_tiles ? -1 : 0, n_head
        );
        return (int)cudaGetLastError();
    }
#endif
    dim3 b1(32, 8);
    switch (M) {
        case 1: k_attn_gqa_splitk_p1<1, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp); break;
        case 2: k_attn_gqa_splitk_p1<2, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp); break;
        case 3: k_attn_gqa_splitk_p1<3, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp); break;
        case 4: k_attn_gqa_splitk_p1<4, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp); break;
        case 5: k_attn_gqa_splitk_p1<5, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp); break;
        case 6: k_attn_gqa_splitk_p1<6, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp); break;
        case 7: k_attn_gqa_splitk_p1<7, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp); break;
        case 8: k_attn_gqa_splitk_p1<8, USE_DPOS, KV_Q8><<<g1, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], pos_start, d_pos, n_head, n_head_kv, sp); break;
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
    const FcKvSpillArg sp = fc_kv_lookup_host(k_cache, v_cache);
#ifndef __HIP_PLATFORM_AMD__
    // Blackwell 2x-rate GQA-8 FlashAttention-2 Prefill (8 warps = all 8 GQA heads/CTA, 96 KiB SMEM, 1.94x faster!)
    static int g_fa2_v3_en = -1;
    if (g_fa2_v3_en < 0) {
        const char* e = getenv("FERRENCE_DISABLE_FA2_V3");
        g_fa2_v3_en = (e && e[0] == '1') ? 0 : 1;
    }
    const int n_q_tiles = (M + 15) / 16;
    const int total_k   = pos_start + M;
    if (g_fa2_v3_en && n_head == n_head_kv * 8 && M >= 32) {
        int dev = 0; cudaGetDevice(&dev);
        if (!g_attn_part_m[dev]) fc_init_attn_splitk_scratch_dev(dev);
        const int base_ctas_v3 = n_head_kv * n_q_tiles;
        int max_s_scratch = FC_ATTN_SCRATCH_SLOTS / M;
        if (max_s_scratch < 1) max_s_scratch = 1;
        if (max_s_scratch > FC_ATTN_NS_MAX) max_s_scratch = FC_ATTN_NS_MAX;
        // 1 CTA/SM at 96 KiB SMEM -> aim for >= 84 CTAs on 5080 (or 1 wave at M=2048 = 128 CTAs with n_splits=1!)
        int want_s = (84 + base_ctas_v3 - 1) / base_ctas_v3;
        if (base_ctas_v3 >= 64 && total_k < 4096) want_s = 1;
        int max_s_len = (total_k + 511) >> 9;
        if (max_s_len < 1) max_s_len = 1;
        int n_splits = want_s;
        if (n_splits > max_s_scratch) n_splits = max_s_scratch;
        if (n_splits > max_s_len) n_splits = max_s_len;
        if (n_splits < 1) n_splits = 1;

        constexpr int SMEM_V3 = (8 * 16 + 32 + 32) * 256 * 2; // 98304 B
        dim3 g1(n_head_kv, n_splits, n_q_tiles);
        dim3 b1(32, 8);
        if (n_splits == 1) {
            k_attn_gqa_wmma_prefill_v3_f16acc<KV_Q8, true, OUT_Q8_1><<<g1, b1, SMEM_V3, stream>>>(
                q, gate, k_cache, v_cache, out_ptr, nullptr, nullptr, nullptr,
                M, pos_start, 1, n_head, n_head_kv, sp
            );
        } else {
            k_attn_gqa_wmma_prefill_v3_f16acc<KV_Q8, false, OUT_Q8_1><<<g1, b1, SMEM_V3, stream>>>(
                q, gate, k_cache, v_cache, nullptr,
                g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
                M, pos_start, n_splits, n_head, n_head_kv, sp
            );
            dim3 g2(n_head, M);
            k_attn_gqa_splitk_p2<false, OUT_Q8_1><<<g2, 32, 0, stream>>>(
                g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
                gate, out_ptr, M, pos_start, nullptr, n_splits, n_head
            );
        }
        return (int)cudaGetLastError();
    }
    // Fallback v1 (4 warps/CTA, FP32-acc):
    const int base_ctas = n_head_kv * 2 * n_q_tiles;

    int max_s_scratch = FC_ATTN_SCRATCH_SLOTS / M;
    if (max_s_scratch < 1) max_s_scratch = 1;
    if (max_s_scratch > FC_ATTN_NS_MAX) max_s_scratch = FC_ATTN_NS_MAX;

    int want_s = (140 + base_ctas - 1) / base_ctas;
    if (want_s < 2 && total_k >= 2048 && max_s_scratch >= 2) want_s = 2;
    int max_s_len = (total_k + 255) >> 8;
    if (max_s_len < 1) max_s_len = 1;
    int n_splits = want_s;
    if (n_splits > max_s_scratch) n_splits = max_s_scratch;
    if (n_splits > max_s_len) n_splits = max_s_len;
    if (n_splits < 1) n_splits = 1;

    dim3 g1(n_head_kv * 2, n_splits, n_q_tiles);
    dim3 b1(32, 4);
    if (n_splits == 1) {
        k_attn_gqa_wmma_prefill_p1<KV_Q8, true, OUT_Q8_1><<<g1, b1, 0, stream>>>(
            q, gate, k_cache, v_cache, out_ptr, nullptr, nullptr, nullptr,
            M, pos_start, 1, n_head, n_head_kv, sp
        );
    } else {
        int dev = 0; cudaGetDevice(&dev);
        if (!g_attn_part_m[dev]) fc_init_attn_splitk_scratch_dev(dev);
        k_attn_gqa_wmma_prefill_p1<KV_Q8, false, OUT_Q8_1><<<g1, b1, 0, stream>>>(
            q, gate, k_cache, v_cache, nullptr,
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            M, pos_start, n_splits, n_head, n_head_kv, sp
        );
        dim3 g2(n_head, M);
        k_attn_gqa_splitk_p2<false, OUT_Q8_1><<<g2, 32, 0, stream>>>(
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            gate, out_ptr, M, pos_start, nullptr, n_splits, n_head
        );
    }
    return (int)cudaGetLastError();
#else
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
            M, pos_start, 1, n_head, n_head_kv, sp
        );
    } else {
        int dev = 0; cudaGetDevice(&dev);
        if (!g_attn_part_m[dev]) fc_init_attn_splitk_scratch_dev(dev);
        k_attn_gqa_prefill_p1<KV_Q8, false, OUT_Q8_1><<<g1, b1, 0, stream>>>(
            q, gate, k_cache, v_cache, nullptr,
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            M, pos_start, n_splits, n_head, n_head_kv, sp
        );
        dim3 g2(n_head, M);
        k_attn_gqa_splitk_p2<false, OUT_Q8_1><<<g2, 32, 0, stream>>>(
            g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
            gate, out_ptr, M, pos_start, nullptr, n_splits, n_head
        );
    }
    return (int)cudaGetLastError();
#endif
}

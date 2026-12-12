#pragma once
// Shared CUDA + HIP Cooperative-LDS GQA+M Split-K FlashDecoding & Prefill FlashAttention
// Supports both FP16 (512 B/row) and Q8_0 (272 B/row, 32-elem blocks) KV caches.
// Static CUDA/HIP Graph safe (fixed grid for M=1..8 dpos, dynamic n_splits inside kernel).

#include <float.h>
#include <stdint.h>

static constexpr int FC_ATTN_NS_MAX = 40;        // 2 kv_heads * 40 = 80 CTAs (2 full waves on 40-CU Strix Halo)
#ifdef __HIP_PLATFORM_AMD__
static constexpr int FC_ATTN_SCRATCH_SLOTS = 1024; // >= 40*16 (M=16 verify) and >= 4*256 (prefill) -> 16 MiB scratch
#else
static constexpr int FC_ATTN_SCRATCH_SLOTS = 2048; // up to 8 splits @ M=256 for Tensor Core FlashAttention -> 32 MiB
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
// Positions 0..vram_ctx-1 reside in GPU VRAM; positions >= vram_ctx spill transparently into
// zero-copy host RAM (`spill_ptr`). Host resolves `(k_spill, v_spill, vram_ctx)` in O(1) when
// disabled (or ~20 pointer compares when 1M spill is active) and passes `FcKvSpillArg` directly
// by value in kernel arguments — zero __constant__/hipMemcpyToSymbol, 100% Static Graph & libhrx safe.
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

extern "C" void fc_init_attn_splitk_scratch_dev(int dev) {
    if (!g_attn_part_m[dev]) {
        cudaSetDevice(dev);
        const size_t n_heads_max = 32;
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
    int rope_dim, float rope_base, float eps,
    FcKvSpillArg sp
) {
    const int bidx = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    const int rope_delta = USE_DPOS ? d_pos[1] : 0;
    const int pos  = pos_start + tok;
    const int rope_pos = pos - rope_delta;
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
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const float* k_src = k_in + ((size_t)tok * n_head_kv + kh) * head_dim;
        const float* v_src = v_in + ((size_t)tok * n_head_kv + kh) * head_dim;
        FcKvRowQ8* k_dst = fc_kv_row_mut(k_cache_q8, (FcKvRowQ8*)sp.k_spill, sp.vram_ctx, pos, n_head_kv, kh, 1);
        FcKvRowQ8* v_dst = fc_kv_row_mut(v_cache_q8, (FcKvRowQ8*)sp.v_spill, sp.vram_ctx, pos, n_head_kv, kh, 1);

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
            const float theta = (float)rope_pos * freq;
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

// ======================== Q8_0 KV STORE WITH 3D IMRoPE / OFFSET ROPE ========================
__global__ void k_attn_prep_qk_store_kv_mrope_q8(
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    FcKvRowQ8* __restrict__ k_cache_q8,
    FcKvRowQ8* __restrict__ v_cache_q8,
    int pos_start, int rope_pos_start,
    const int32_t* __restrict__ mrope_tyx,
    int sect_h, int sect_w,
    int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps,
    FcKvSpillArg sp
) {
    const int bidx = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int pos  = pos_start + tok;
    const int half_rot = rope_dim >> 1;

    __shared__ float s_buf[256];
    __shared__ float s_v[256];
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
            const float theta = (float)rpos * freq;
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
        FcKvRowQ8* k_dst = fc_kv_row_mut(k_cache_q8, (FcKvRowQ8*)sp.k_spill, sp.vram_ctx, pos, n_head_kv, kh, 1);
        FcKvRowQ8* v_dst = fc_kv_row_mut(v_cache_q8, (FcKvRowQ8*)sp.v_spill, sp.vram_ctx, pos, n_head_kv, kh, 1);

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

        const float inv_rms = rsqrtf((s_wsum[0] + s_wsum[1]) / (float)head_dim + eps);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            s_buf[i] = s_buf[i] * inv_rms * k_norm[i];
        }
        __syncthreads();

        if (tid < half_rot) {
            const float freq = powf(rope_base, -2.0f * (float)tid / (float)rope_dim);
            const float theta = (float)rpos * freq;
            float sn, cs;
            sincosf(theta, &sn, &cs);
            const float x0 = s_buf[tid];
            const float x1 = s_buf[tid + half_rot];
            s_buf[tid]            = x0 * cs - x1 * sn;
            s_buf[tid + half_rot] = x0 * sn + x1 * cs;
        }
        __syncthreads();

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
template<int TM, bool USE_DPOS, bool KV_Q8, int TOTAL_M = TM>
__global__ void k_attn_gqa_splitk_p1(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int pos_start_imm, const int32_t* __restrict__ d_pos,
    int n_head, int n_head_kv, FcKvSpillArg sp, int qsa_dense_cutoff_blocks = 0
) {
    constexpr int BK = 8;
    static_assert(TM <= BK && TOTAL_M % TM == 0, "causal tail must fit a single KV tile");
    const int gqa      = n_head / n_head_kv;
    const int g_blocks = (gqa + 7) >> 3;
    const int kv_h     = blockIdx.x / g_blocks;
    const int g_blk    = blockIdx.x % g_blocks;
    const int split_id = blockIdx.y;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y; // 0..7
    const int q_local  = g_blk * 8 + wid;
    const bool valid_h = (q_local < gqa);
    const int h        = kv_h * gqa + (valid_h ? q_local : 0);

    // Split a wide verifier across z. Phase 2 and the sparse cutoff use the
    // full batch, even when this slice has no visible keys in the last split.
    const int first_q = TOTAL_M == TM ? 0 : blockIdx.z * TM;
    const int pos0 = USE_DPOS ? d_pos[0] : pos_start_imm;
    const int pos_start = pos0 + first_q;
    const int total_k = pos0 + TOTAL_M;
    if (qsa_dense_cutoff_blocks > 0 && ((total_k >> 2) > qsa_dense_cutoff_blocks)) return;
    const int n_splits  = fc_attn_choose_decode_splits(total_k);
    if (split_id >= n_splits) return;

    const int chunk   = (total_k + n_splits - 1) / n_splits;
    const int t_begin = split_id * chunk;
    const int limit = pos_start + TM;
    const int t_end = (t_begin + chunk < limit) ? (t_begin + chunk) : limit;

    const float scale = 0.0625f; // 1.0 / sqrt(256)
#if defined(__HIPCC__)
    // Pack scaled Q as half2 on HIP to halve register pressure (saves 32 VGPRs at TM=8,
    // eliminating the 48-VGPR scratch spill on RDNA 4 gfx1201!)
    __half2 q_reg_h2[TM][4];
#else
    float q_reg[TM][8];
#endif
    float acc[TM][8];
    float m_max[TM];
    float l_sum[TM];

#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const float* qp = q + ((size_t)(first_q + tm) * n_head + h) * 256 + lane * 8;
        const float4 q0 = *(const float4*)(qp);
        const float4 q1 = *(const float4*)(qp + 4);
#if defined(__HIPCC__)
        q_reg_h2[tm][0] = __floats2half2_rn(q0.x * scale, q0.y * scale);
        q_reg_h2[tm][1] = __floats2half2_rn(q0.z * scale, q0.w * scale);
        q_reg_h2[tm][2] = __floats2half2_rn(q1.x * scale, q1.y * scale);
        q_reg_h2[tm][3] = __floats2half2_rn(q1.z * scale, q1.w * scale);
#else
        q_reg[tm][0] = q0.x * scale; q_reg[tm][1] = q0.y * scale;
        q_reg[tm][2] = q0.z * scale; q_reg[tm][3] = q0.w * scale;
        q_reg[tm][4] = q1.x * scale; q_reg[tm][5] = q1.y * scale;
        q_reg[tm][6] = q1.z * scale; q_reg[tm][7] = q1.w * scale;
#endif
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

    // 1. Fast branchless prefix loop: all t < min(t_end, pos_start) are valid for ALL tm in 0..TM-1!
    const int prefix_end = (t_end < pos_start) ? t_end : pos_start;
    for (int t_base = t_begin; t_base < prefix_end; t_base += BK) {
        const int t_load = t_base + wid;
        if (wid < BK && t_load < prefix_end) {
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
#if defined(__HIPCC__)
            float scores[TM];
            {
                float kf[8];
                if (!KV_Q8) {
                    const uint4 k4 = s_k_f16[r][lane];
                    fc_unpack_f16x2(k4.x, kf);     fc_unpack_f16x2(k4.y, kf + 2);
                    fc_unpack_f16x2(k4.z, kf + 4); fc_unpack_f16x2(k4.w, kf + 6);
                } else {
                    const uint4 kv4 = s_k_f16[r][lane];
                    const float kd = s_kd[r][lane >> 2];
                    fc_unpack_i8x4(kv4.x, kd, kf); fc_unpack_i8x4(kv4.y, kd, kf + 4);
                }
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    const float2 q01 = __half22float2(q_reg_h2[tm][0]);
                    const float2 q23 = __half22float2(q_reg_h2[tm][1]);
                    const float2 q45 = __half22float2(q_reg_h2[tm][2]);
                    const float2 q67 = __half22float2(q_reg_h2[tm][3]);
                    float dot = q01.x * kf[0] + q01.y * kf[1] + q23.x * kf[2] + q23.y * kf[3]
                              + q45.x * kf[4] + q45.y * kf[5] + q67.x * kf[6] + q67.y * kf[7];
                    scores[tm] = fc_warp_sum(dot);
                }
            }
            {
                float vf[8];
                if (!KV_Q8) {
                    const uint4 v4 = s_v_f16[r][lane];
                    fc_unpack_f16x2(v4.x, vf);     fc_unpack_f16x2(v4.y, vf + 2);
                    fc_unpack_f16x2(v4.z, vf + 4); fc_unpack_f16x2(v4.w, vf + 6);
                } else {
                    const uint4 kv4 = s_k_f16[r][lane];
                    const float vd = s_vd[r][lane >> 2];
                    fc_unpack_i8x4(kv4.z, vd, vf); fc_unpack_i8x4(kv4.w, vd, vf + 4);
                }
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    const float score   = scores[tm];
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
#else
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
#endif
        }
        __syncthreads();
    }

    // 2. Causal tail: t in [max(t_begin, pos_start), t_end) (at most TM <= 8 tokens -> 1 LDS tile!)
    const int tail_start = (t_begin > pos_start) ? t_begin : pos_start;
    if (tail_start < t_end) {
        const int n_tail = t_end - tail_start;
        if (wid < BK && wid < n_tail) {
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
#if defined(__HIPCC__)
            float scores[TM];
            {
                float kf[8];
                if (!KV_Q8) {
                    const uint4 k4 = s_k_f16[r][lane];
                    fc_unpack_f16x2(k4.x, kf);     fc_unpack_f16x2(k4.y, kf + 2);
                    fc_unpack_f16x2(k4.z, kf + 4); fc_unpack_f16x2(k4.w, kf + 6);
                } else {
                    const uint4 kv4 = s_k_f16[r][lane];
                    const float kd = s_kd[r][lane >> 2];
                    fc_unpack_i8x4(kv4.x, kd, kf); fc_unpack_i8x4(kv4.y, kd, kf + 4);
                }
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (t_cur <= pos_start + tm) {
                        const float2 q01 = __half22float2(q_reg_h2[tm][0]);
                        const float2 q23 = __half22float2(q_reg_h2[tm][1]);
                        const float2 q45 = __half22float2(q_reg_h2[tm][2]);
                        const float2 q67 = __half22float2(q_reg_h2[tm][3]);
                        float dot = q01.x * kf[0] + q01.y * kf[1] + q23.x * kf[2] + q23.y * kf[3]
                                  + q45.x * kf[4] + q45.y * kf[5] + q67.x * kf[6] + q67.y * kf[7];
                        scores[tm] = fc_warp_sum(dot);
                    }
                }
            }
            {
                float vf[8];
                if (!KV_Q8) {
                    const uint4 v4 = s_v_f16[r][lane];
                    fc_unpack_f16x2(v4.x, vf);     fc_unpack_f16x2(v4.y, vf + 2);
                    fc_unpack_f16x2(v4.z, vf + 4); fc_unpack_f16x2(v4.w, vf + 6);
                } else {
                    const uint4 kv4 = s_k_f16[r][lane];
                    const float vd = s_vd[r][lane >> 2];
                    fc_unpack_i8x4(kv4.z, vd, vf); fc_unpack_i8x4(kv4.w, vd, vf + 4);
                }
#pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (t_cur <= pos_start + tm) {
                        const float score   = scores[tm];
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
#else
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
#endif
        }
    }

    // Write per-split partials
    if (!valid_h) return;
#pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const size_t slot = ((size_t)split_id * TOTAL_M + first_q + tm) * n_head + h;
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
    if (n_splits <= -1000) {
        const int top_k_blocks = -(n_splits + 1000);
        const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
        const int max_complete = (pos_start + M) >> 2;
        n_splits = (max_complete > top_k_blocks) ? 32 : fc_attn_choose_decode_splits(pos_start + M);
    } else if (n_splits <= 0) {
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
    int M, int pos_start, int n_splits, int n_head, int n_head_kv, FcKvSpillArg sp
) {
    constexpr int TM_W = FC_PREFILL_TM_W;
    constexpr int BLK_M = 2 * TM_W;
    constexpr int BK = 16;

    const int gqa      = n_head / n_head_kv;
    const int g_blocks = (gqa + 7) >> 3;
    const int kv_h     = blockIdx.x / g_blocks;
    const int g_blk    = blockIdx.x % g_blocks;
    const int split_id = blockIdx.y;
    const int q_tile   = blockIdx.z;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y; // 0..15
    const int half_id  = wid >> 3;    // 0 or 1
    const int g_off    = g_blk * 8 + (wid & 7);
    const bool valid_h = (g_off < gqa);
    const int h        = kv_h * gqa + (valid_h ? g_off : 0);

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

    // 1. Fast branchless prefix loop: all t < min(t_end, pos_start + blk_tok_base) are valid for EVERY token in block!
    const int prefix_limit = pos_start + blk_tok_base;
    const int prefix_end = (t_end < prefix_limit) ? t_end : prefix_limit;
    for (int t_base = t_begin; t_base < prefix_end; t_base += BK) {
        const int t_load = t_base + wid;
        if (wid < BK && t_load < prefix_end) {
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
        if (wid < BK && wid < n_tail) {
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
    if (!valid_h) return;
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
// ======================== EXP 7B: ADA/BLACKWELL TENSOR CORE FLASHATTENTION PREFILL ========================
// Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (0 register spills, 128 regs, 2 blocks/SM)
// Exact FP32 online softmax + FP32 accumulation, supports both KV_Q8 (FcKvRowQ8) and FP16 KV!
// Grid: (n_head_kv * 2, n_splits, (M + 15) / 16), Block: (32, 8) -> 4 GQA heads x 2 D-halves (0..127, 128..255)
static __device__ __forceinline__ uint32_t fc_pack_h2(float a, float b) {
    __half2 h = __halves2half2(__float2half(a), __float2half(b));
    return *(const uint32_t*)&h;
}

static __device__ __forceinline__ void fc_unpack_i8x4_h2(uint32_t packed, float d, uint32_t& out0, uint32_t& out1) {
    const int8_t b0 = (int8_t)(packed & 0xFFu);
    const int8_t b1 = (int8_t)((packed >> 8) & 0xFFu);
    const int8_t b2 = (int8_t)((packed >> 16) & 0xFFu);
    const int8_t b3 = (int8_t)((packed >> 24) & 0xFFu);
    out0 = fc_pack_h2((float)b0 * d, (float)b1 * d);
    out1 = fc_pack_h2((float)b2 * d, (float)b3 * d);
}

static __device__ __forceinline__ void fc_mma_f16_f32_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
#endif
}

template <bool KV_Q8, bool DIRECT_OUT>
__global__ __launch_bounds__(256, 2) void k_attn_gqa_prefill_tc_p1(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    float* __restrict__ out_ptr,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M, int pos_start, int n_splits, int n_head, int n_head_kv, FcKvSpillArg sp
) {
    const int gqa      = n_head / n_head_kv;
    const int g_groups = gqa >> 2;
    const int kv_h     = blockIdx.x / g_groups;
    const int g_grp    = blockIdx.x % g_groups;
    const int split_id = blockIdx.y;
    const int q_tile   = blockIdx.z;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y;
    const int g        = wid >> 1;
    const int d_half   = wid & 1;
    const int h        = kv_h * gqa + g_grp * 4 + g;
    const int grp      = lane >> 2;
    const int t4       = lane & 3;
    const int d_off    = d_half * 128;

    const int blk_tok_base = q_tile * 16;
    const int blk_tok_end  = min(blk_tok_base + 16, M);
    const int tile_max_k   = pos_start + blk_tok_end;
    const int chunk   = (tile_max_k + n_splits - 1) / n_splits;
    const int t_begin = split_id * chunk;
    const int t_end   = min(t_begin + chunk, tile_max_k);

    const float scale = 0.0625f;
    const int tok0 = blk_tok_base + grp;
    const int tok1 = blk_tok_base + grp + 8;

    uint32_t q_reg[8][4];
    const float* qp0 = (tok0 < M) ? (q + ((size_t)tok0 * n_head + h) * 256 + d_off) : nullptr;
    const float* qp1 = (tok1 < M) ? (q + ((size_t)tok1 * n_head + h) * 256 + d_off) : nullptr;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        const int c0 = kc * 16 + t4 * 2;
        const int c2 = c0 + 8;
        if (qp0) {
            q_reg[kc][0] = fc_pack_h2(qp0[c0] * scale, qp0[c0 + 1] * scale);
            q_reg[kc][2] = fc_pack_h2(qp0[c2] * scale, qp0[c2 + 1] * scale);
        } else { q_reg[kc][0] = 0u; q_reg[kc][2] = 0u; }
        if (qp1) {
            q_reg[kc][1] = fc_pack_h2(qp1[c0] * scale, qp1[c0 + 1] * scale);
            q_reg[kc][3] = fc_pack_h2(qp1[c2] * scale, qp1[c2 + 1] * scale);
        } else { q_reg[kc][1] = 0u; q_reg[kc][3] = 0u; }
    }

    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    float m_max0 = -FLT_MAX, l_sum0 = 0.0f;
    float m_max1 = -FLT_MAX, l_sum1 = 0.0f;

    __shared__ uint32_t s_k[16][130];
    __shared__ __half   s_v[256][18];
    __shared__ float    s_sc0[4][16][16];
    __shared__ float    s_sc1[4][16][16];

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

    const int q_pos0 = pos_start + tok0;
    const int q_pos1 = pos_start + tok1;

    for (int t_base = t_begin; t_base < t_end; t_base += 16) {
#pragma unroll
        for (int ld = 0; ld < 2; ++ld) {
            const int r = wid + ld * 8;
            const int t_load = t_base + r;
            if (t_load < t_end) {
                if constexpr (!KV_Q8) {
                    const uint4* kp = (const uint4*)fc_kv_row_const(kc_f16, kc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256);
                    const __half* vp = fc_kv_row_const(vc_f16, vc_f16_sp, kv_vctx, t_load, n_head_kv, kv_h, 256) + lane * 8;
                    const uint4 k4 = kp[lane];
                    s_k[r][lane * 4 + 0] = k4.x; s_k[r][lane * 4 + 1] = k4.y;
                    s_k[r][lane * 4 + 2] = k4.z; s_k[r][lane * 4 + 3] = k4.w;
#pragma unroll
                    for (int j = 0; j < 8; ++j) s_v[lane * 8 + j][r] = vp[j];
                } else {
                    const FcKvRowQ8* kr = fc_kv_row_const(kc_q8, kc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
                    const FcKvRowQ8* vr = fc_kv_row_const(vc_q8, vc_q8_sp, kv_vctx, t_load, n_head_kv, kv_h, 1);
                    const float kd = __half2float(kr->d[lane >> 2]);
                    const float vd = __half2float(vr->d[lane >> 2]);
                    const uint2 kq2 = *(const uint2*)(kr->q + lane * 8);
                    uint32_t kh0, kh1, kh2, kh3;
                    fc_unpack_i8x4_h2(kq2.x, kd, kh0, kh1);
                    fc_unpack_i8x4_h2(kq2.y, kd, kh2, kh3);
                    s_k[r][lane * 4 + 0] = kh0; s_k[r][lane * 4 + 1] = kh1;
                    s_k[r][lane * 4 + 2] = kh2; s_k[r][lane * 4 + 3] = kh3;

                    const uint2 vq2 = *(const uint2*)(vr->q + lane * 8);
                    const uint32_t v0 = vq2.x, v1 = vq2.y;
                    s_v[lane * 8 + 0][r] = __float2half((float)(int8_t)(v0 & 0xFFu) * vd);
                    s_v[lane * 8 + 1][r] = __float2half((float)(int8_t)((v0 >> 8) & 0xFFu) * vd);
                    s_v[lane * 8 + 2][r] = __float2half((float)(int8_t)((v0 >> 16) & 0xFFu) * vd);
                    s_v[lane * 8 + 3][r] = __float2half((float)(int8_t)((v0 >> 24) & 0xFFu) * vd);
                    s_v[lane * 8 + 4][r] = __float2half((float)(int8_t)(v1 & 0xFFu) * vd);
                    s_v[lane * 8 + 5][r] = __float2half((float)(int8_t)((v1 >> 8) & 0xFFu) * vd);
                    s_v[lane * 8 + 6][r] = __float2half((float)(int8_t)((v1 >> 16) & 0xFFu) * vd);
                    s_v[lane * 8 + 7][r] = __float2half((float)(int8_t)((v1 >> 24) & 0xFFu) * vd);
                }
            } else {
                s_k[r][lane * 4 + 0] = 0u; s_k[r][lane * 4 + 1] = 0u;
                s_k[r][lane * 4 + 2] = 0u; s_k[r][lane * 4 + 3] = 0u;
#pragma unroll
                for (int j = 0; j < 8; ++j) s_v[lane * 8 + j][r] = __float2half(0.0f);
            }
        }
        __syncthreads();

        float sc_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sc_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int d_u32 = d_off >> 1;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int ku = d_u32 + kc * 8 + t4;
            fc_mma_f16_f32_m16n8k16(sc_lo[0], sc_lo[1], sc_lo[2], sc_lo[3],
                                    q_reg[kc][0], q_reg[kc][1], q_reg[kc][2], q_reg[kc][3],
                                    s_k[grp][ku], s_k[grp][ku + 4]);
            fc_mma_f16_f32_m16n8k16(sc_hi[0], sc_hi[1], sc_hi[2], sc_hi[3],
                                    q_reg[kc][0], q_reg[kc][1], q_reg[kc][2], q_reg[kc][3],
                                    s_k[grp + 8][ku], s_k[grp + 8][ku + 4]);
        }

        float (*my_sc)[16] = (d_half == 0) ? s_sc0[g] : s_sc1[g];
        my_sc[grp][t4 * 2 + 0]         = sc_lo[0];
        my_sc[grp][t4 * 2 + 1]         = sc_lo[1];
        my_sc[grp + 8][t4 * 2 + 0]     = sc_lo[2];
        my_sc[grp + 8][t4 * 2 + 1]     = sc_lo[3];
        my_sc[grp][8 + t4 * 2 + 0]     = sc_hi[0];
        my_sc[grp][8 + t4 * 2 + 1]     = sc_hi[1];
        my_sc[grp + 8][8 + t4 * 2 + 0] = sc_hi[2];
        my_sc[grp + 8][8 + t4 * 2 + 1] = sc_hi[3];
        __syncthreads();

        const int k0 = t4 * 2, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
        auto load_sc = [&](int r, int k, int qpos) -> float {
            const int tk = t_base + k;
            if (tk >= t_end || tk > qpos) return -FLT_MAX;
            return s_sc0[g][r][k] + s_sc1[g][r][k];
        };

        float r0_0 = load_sc(grp, k0, q_pos0), r0_1 = load_sc(grp, k1, q_pos0);
        float r0_2 = load_sc(grp, k2, q_pos0), r0_3 = load_sc(grp, k3, q_pos0);
        float rm0 = fmaxf(fmaxf(r0_0, r0_1), fmaxf(r0_2, r0_3));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        float new_m0 = fmaxf(m_max0, rm0);
        float alpha0 = (l_sum0 == 0.0f) ? 0.0f : expf(m_max0 - new_m0);
        float p0_0 = (r0_0 > -1e30f) ? expf(r0_0 - new_m0) : 0.0f;
        float p0_1 = (r0_1 > -1e30f) ? expf(r0_1 - new_m0) : 0.0f;
        float p0_2 = (r0_2 > -1e30f) ? expf(r0_2 - new_m0) : 0.0f;
        float p0_3 = (r0_3 > -1e30f) ? expf(r0_3 - new_m0) : 0.0f;
        float ls0 = p0_0 + p0_1 + p0_2 + p0_3;
        ls0 += __shfl_xor_sync(0xffffffff, ls0, 1);
        ls0 += __shfl_xor_sync(0xffffffff, ls0, 2);
        if (rm0 > -1e30f) { l_sum0 = l_sum0 * alpha0 + ls0; m_max0 = new_m0; } else { alpha0 = 1.0f; }

        float r1_0 = load_sc(grp + 8, k0, q_pos1), r1_1 = load_sc(grp + 8, k1, q_pos1);
        float r1_2 = load_sc(grp + 8, k2, q_pos1), r1_3 = load_sc(grp + 8, k3, q_pos1);
        float rm1 = fmaxf(fmaxf(r1_0, r1_1), fmaxf(r1_2, r1_3));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
        float new_m1 = fmaxf(m_max1, rm1);
        float alpha1 = (l_sum1 == 0.0f) ? 0.0f : expf(m_max1 - new_m1);
        float p1_0 = (r1_0 > -1e30f) ? expf(r1_0 - new_m1) : 0.0f;
        float p1_1 = (r1_1 > -1e30f) ? expf(r1_1 - new_m1) : 0.0f;
        float p1_2 = (r1_2 > -1e30f) ? expf(r1_2 - new_m1) : 0.0f;
        float p1_3 = (r1_3 > -1e30f) ? expf(r1_3 - new_m1) : 0.0f;
        float ls1 = p1_0 + p1_1 + p1_2 + p1_3;
        ls1 += __shfl_xor_sync(0xffffffff, ls1, 1);
        ls1 += __shfl_xor_sync(0xffffffff, ls1, 2);
        if (rm1 > -1e30f) { l_sum1 = l_sum1 * alpha1 + ls1; m_max1 = new_m1; } else { alpha1 = 1.0f; }

        const uint32_t pa0 = fc_pack_h2(p0_0, p0_1);
        const uint32_t pa1 = fc_pack_h2(p1_0, p1_1);
        const uint32_t pa2 = fc_pack_h2(p0_2, p0_3);
        const uint32_t pa3 = fc_pack_h2(p1_2, p1_3);

#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
            const int d_col = d_off + nt * 8 + grp;
            const uint32_t bv0 = *(const uint32_t*)&s_v[d_col][t4 * 2];
            const uint32_t bv1 = *(const uint32_t*)&s_v[d_col][t4 * 2 + 8];
            fc_mma_f16_f32_m16n8k16(o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                                    pa0, pa1, pa2, pa3, bv0, bv1);
        }
        __syncthreads();
    }

    if constexpr (DIRECT_OUT) {
        const float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
        const float inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
        if (tok0 < M) {
            const size_t base = ((size_t)tok0 * n_head + h) * 256 + d_off;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d0 = nt * 8 + t4 * 2;
                out_ptr[base + d0 + 0] = (o_acc[nt][0] * inv0) * fc_sigmoid(gate[base + d0 + 0]);
                out_ptr[base + d0 + 1] = (o_acc[nt][1] * inv0) * fc_sigmoid(gate[base + d0 + 1]);
            }
        }
        if (tok1 < M) {
            const size_t base = ((size_t)tok1 * n_head + h) * 256 + d_off;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d0 = nt * 8 + t4 * 2;
                out_ptr[base + d0 + 0] = (o_acc[nt][2] * inv1) * fc_sigmoid(gate[base + d0 + 0]);
                out_ptr[base + d0 + 1] = (o_acc[nt][3] * inv1) * fc_sigmoid(gate[base + d0 + 1]);
            }
        }
    } else {
        if (tok0 < M) {
            const size_t slot = ((size_t)split_id * M + tok0) * n_head + h;
            if (d_half == 0 && t4 == 0) { part_m[slot] = m_max0; part_l[slot] = l_sum0; }
            float* po = part_o + slot * 256 + d_off;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d0 = nt * 8 + t4 * 2;
                po[d0 + 0] = o_acc[nt][0]; po[d0 + 1] = o_acc[nt][1];
            }
        }
        if (tok1 < M) {
            const size_t slot = ((size_t)split_id * M + tok1) * n_head + h;
            if (d_half == 0 && t4 == 0) { part_m[slot] = m_max1; part_l[slot] = l_sum1; }
            float* po = part_o + slot * 256 + d_off;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d0 = nt * 8 + t4 * 2;
                po[d0 + 0] = o_acc[nt][2]; po[d0 + 1] = o_acc[nt][3];
            }
        }
    }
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
    const int gqa = n_head / n_head_kv;
    const int g_blocks = (gqa + 7) >> 3;
    const FcKvSpillArg sp = fc_kv_lookup_host(k_cache, v_cache);
    dim3 g1(n_head_kv * g_blocks, FC_ATTN_NS_MAX);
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
    if (!OUT_Q8_1 && M >= 16 && (n_head % (n_head_kv * 4)) == 0) {
        const int g_groups = (n_head / n_head_kv) >> 2;
        const int n_q_tiles = (M + 15) / 16;
        const int total_k   = pos_start + M;
        int max_s_scratch = FC_ATTN_SCRATCH_SLOTS / M;
        if (max_s_scratch < 1) max_s_scratch = 1;
        if (max_s_scratch > FC_ATTN_NS_MAX) max_s_scratch = FC_ATTN_NS_MAX;
        int n_splits = (total_k < 1024) ? 1 : (total_k < 4096 ? 2 : (total_k < 12288 ? 4 : 8));
        if (n_splits > max_s_scratch) n_splits = max_s_scratch;
        if (n_splits < 1) n_splits = 1;
        dim3 g1(n_head_kv * g_groups, n_splits, n_q_tiles);
        dim3 b1(32, 8);
        if (n_splits == 1) {
            k_attn_gqa_prefill_tc_p1<KV_Q8, true><<<g1, b1, 0, stream>>>(
                q, gate, k_cache, v_cache, (float*)out_ptr, nullptr, nullptr, nullptr,
                M, pos_start, 1, n_head, n_head_kv, sp
            );
        } else {
            int dev = 0; cudaGetDevice(&dev);
            if (!g_attn_part_m[dev]) fc_init_attn_splitk_scratch_dev(dev);
            k_attn_gqa_prefill_tc_p1<KV_Q8, false><<<g1, b1, 0, stream>>>(
                q, gate, k_cache, v_cache, nullptr,
                g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
                M, pos_start, n_splits, n_head, n_head_kv, sp
            );
            dim3 g2(n_head, M);
            k_attn_gqa_splitk_p2<false, false><<<g2, 32, 0, stream>>>(
                g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
                gate, out_ptr, M, pos_start, nullptr, n_splits, n_head
            );
        }
        return (int)cudaGetLastError();
    }
#endif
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

    const int g_blocks = ((n_head / n_head_kv) + 7) >> 3;
    dim3 g1(n_head_kv * g_blocks, n_splits, n_q_tiles);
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
}

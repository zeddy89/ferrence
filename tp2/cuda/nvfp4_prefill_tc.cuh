#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ======================== NATIVE BLACKWELL (SM120a) NVFP4 TENSOR CORE PREFILL ========================
// Supports three selectable modes via FERRENCE_NVFP4_PF_MODE:
//   - "hybrid" (default on sm_120a): Native sm_120a FP4xFP4 (mxf4nvf4.block_scale.m16n8k64) on RMSNormed
//       gate_up + W4A16 (cvt.e2m1x2 -> m16n8k16.f16) on outlier-heavy SwiGLU down!
//   - "w4a16": W4A16 Tensor Core on both gate_up and down (zero 4-bit activation quantization!).
//   - "w4a4":  Native sm_120a FP4xFP4 Tensor Core on both gate_up and down (peak throughput!).
// All modes use M_TILE = 32 (2 x m16 MMA tiles/CTA) and BF16 tmp_out reduce (zero overflow!).

struct PfMoeTile {
    int16_t exp_id;
    int16_t tok_cnt;   // 1..32
    int32_t tok_start;
};

struct Nvfp4PfWs {
    int cap_m;
    int cap_inter;
    int cap_k;
    int cap_tiles;
    int32_t*   d_n_tiles;       // [1]
    PfMoeTile* tiles;           // [cap_tiles]
    int32_t*   sorted_tok;      // [cap_m * 8]
    int32_t*   sorted_slot;     // [cap_m * 8]
    uint8_t*   act_nvfp4;       // [cap_m * (cap_k / 64) * 36]
    uint16_t*  act_f16_perm;    // [cap_m * cap_k] __half
    float*     act_scales;      // [cap_m]
    float*     h_sorted_f32;    // [cap_m * 8 * cap_inter]
    uint8_t*   h_nvfp4;         // [cap_m * 8 * (cap_inter / 64) * 36]
    uint16_t*  h_f16_perm;      // [cap_m * 8 * cap_inter] __half
    float*     h_scales;        // [cap_m * 8]
    int        last_m;
    int        last_inter;
    int        last_mode;       // 0=w4a16, 1=hybrid, 2=w4a4
    size_t     cap_tmp_elems;
    uint16_t*  tmp_out_bf16;    // [cap_m * 8 * N] bf16
};

static Nvfp4PfWs g_nvfp4_pf_ws[8] = {};
static int g_nvfp4_sm120_flag[8] = { -1,-1,-1,-1,-1,-1,-1,-1 };

static inline bool fc_is_sm120(int dev) {
    if (dev < 0 || dev >= 8) return false;
    int v = g_nvfp4_sm120_flag[dev];
    if (v < 0) {
        int maj = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        v = (maj >= 12) ? 1 : 0;
        g_nvfp4_sm120_flag[dev] = v;
    }
    return v != 0;
}

static inline int fc_nvfp4_pf_mode(int dev) {
    static int cached = -1;
    if (cached < 0) {
        const char* e = getenv("FERRENCE_NVFP4_PF_MODE");
        if (e && strcmp(e, "w4a16") == 0) cached = 0;
        else if (e && strcmp(e, "w4a4") == 0) cached = 2;
        else cached = 1; // hybrid default on sm_120a
    }
    if (cached > 0 && !fc_is_sm120(dev)) return 0; // fallback to w4a16 on sm_89
    return cached;
}

static inline Nvfp4PfWs& ensure_nvfp4_pf_ws(int dev, int M, int inter, int K) {
    Nvfp4PfWs& ws = g_nvfp4_pf_ws[dev];
    const int need_tiles = (M * 8) / 32 + 256;
    if (ws.cap_m < M || ws.cap_inter < inter || ws.cap_k < K || ws.cap_tiles < need_tiles) {
        if (ws.d_n_tiles)    cudaFree(ws.d_n_tiles);
        if (ws.tiles)        cudaFree(ws.tiles);
        if (ws.sorted_tok)   cudaFree(ws.sorted_tok);
        if (ws.sorted_slot)  cudaFree(ws.sorted_slot);
        if (ws.act_nvfp4)    cudaFree(ws.act_nvfp4);
        if (ws.act_f16_perm) cudaFree(ws.act_f16_perm);
        if (ws.act_scales)   cudaFree(ws.act_scales);
        if (ws.h_sorted_f32) cudaFree(ws.h_sorted_f32);
        if (ws.h_nvfp4)      cudaFree(ws.h_nvfp4);
        if (ws.h_f16_perm)   cudaFree(ws.h_f16_perm);
        if (ws.h_scales)     cudaFree(ws.h_scales);

        const int cm = M > ws.cap_m ? M : ws.cap_m;
        const int ci = inter > ws.cap_inter ? inter : ws.cap_inter;
        const int ck = K > ws.cap_k ? K : ws.cap_k;
        const int ct = (cm * 8) / 32 + 256;
        ws.cap_m = cm; ws.cap_inter = ci; ws.cap_k = ck; ws.cap_tiles = ct;

        cudaMalloc(&ws.d_n_tiles,    sizeof(int32_t));
        cudaMalloc(&ws.tiles,        (size_t)ct * sizeof(PfMoeTile));
        cudaMalloc(&ws.sorted_tok,   (size_t)cm * 8 * sizeof(int32_t));
        cudaMalloc(&ws.sorted_slot,  (size_t)cm * 8 * sizeof(int32_t));
        cudaMalloc(&ws.act_nvfp4,    (size_t)cm * (ck / 64) * 36);
        cudaMalloc(&ws.act_f16_perm, (size_t)cm * ck * sizeof(uint16_t));
        cudaMalloc(&ws.act_scales,   (size_t)cm * sizeof(float));
        cudaMalloc(&ws.h_sorted_f32, (size_t)cm * 8 * ci * sizeof(float));
        cudaMalloc(&ws.h_nvfp4,      (size_t)cm * 8 * (ci / 64) * 36);
        cudaMalloc(&ws.h_f16_perm,   (size_t)cm * 8 * ci * sizeof(uint16_t));
        cudaMalloc(&ws.h_scales,     (size_t)cm * 8 * sizeof(float));
    }
    return ws;
}

static inline uint16_t* ensure_nvfp4_pf_tmp_bf16(int dev, int M, int top_k, int N) {
    Nvfp4PfWs& ws = g_nvfp4_pf_ws[dev];
    const size_t need = (size_t)M * top_k * N;
    if (ws.cap_tmp_elems < need) {
        if (ws.tmp_out_bf16) cudaFree(ws.tmp_out_bf16);
        cudaMalloc(&ws.tmp_out_bf16, need * sizeof(uint16_t));
        ws.cap_tmp_elems = need;
    }
    return ws.tmp_out_bf16;
}

// ======================== PTX HELPERS ========================

static __device__ __forceinline__ uint8_t fc_f32_to_ue4m3(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.0f), "f"(x));
    return (uint8_t)(packed & 0x7Fu);
#else
    (void)x; return 0u;
#endif
}

static __device__ __forceinline__ uint32_t fc_pack_e2m1x8(float4 lo, float4 hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %5, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %6, %2;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %7, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %4;\n"
        "  mov.b32 %0, {b0, b1, b2, b3}; }\n"
        : "=r"(out)
        : "f"(lo.x), "f"(lo.y), "f"(lo.z), "f"(lo.w),
          "f"(hi.x), "f"(hi.y), "f"(hi.z), "f"(hi.w));
    return out;
#else
    (void)lo; (void)hi; return 0u;
#endif
}

static __device__ __forceinline__ void fc_mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

static __device__ __forceinline__ void fc_mma_f16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ======================== 1. SINGLE-CTA EXPERT ROUTING + 32-TOK TILE BUILDER ========================
static __global__ void k_moe_pf_build_tiles_256_m32(
    const int32_t* __restrict__ expert_ids,
    PfMoeTile* __restrict__ tiles,
    int32_t* __restrict__ d_n_tiles,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_slot,
    int M
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_wsum_c[8];
    __shared__ int32_t s_wsum_t[8];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int P = M << 3;

    s_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < P; i += 256) {
        const int e = expert_ids[i];
        if ((unsigned)e < 256u) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int orig_c = s_cnt[tid];
    const int orig_t = (orig_c + 31) >> 5;
    int vc = orig_c, vt = orig_t;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int nc = __shfl_up_sync(0xffffffffu, vc, d);
        const int nt = __shfl_up_sync(0xffffffffu, vt, d);
        if (lane >= d) { vc += nc; vt += nt; }
    }
    if (lane == 31) { s_wsum_c[wid] = vc; s_wsum_t[wid] = vt; }
    __syncthreads();
    if (tid < 8) {
        int wc = s_wsum_c[tid], wt = s_wsum_t[tid];
        const int owc = wc, owt = wt;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int nc = __shfl_up_sync(0xffu, wc, d);
            const int nt = __shfl_up_sync(0xffu, wt, d);
            if (tid >= d) { wc += nc; wt += nt; }
        }
        s_wsum_c[tid] = wc - owc;
        s_wsum_t[tid] = wt - owt;
    }
    __syncthreads();

    const int off_c = (vc - orig_c) + s_wsum_c[wid];
    const int off_t = (vt - orig_t) + s_wsum_t[wid];
    s_cur[tid] = off_c;
    if (tid == 255) *d_n_tiles = off_t + orig_t;

    for (int t = 0; t < orig_t; ++t) {
        PfMoeTile tile;
        tile.exp_id = (int16_t)tid;
        const int rem = orig_c - (t << 5);
        tile.tok_cnt = (int16_t)(rem < 32 ? rem : 32);
        tile.tok_start = off_c + (t << 5);
        tiles[off_t + t] = tile;
    }
    __syncthreads();
    for (int i = tid; i < P; i += 256) {
        const int e = expert_ids[i];
        if ((unsigned)e < 256u) {
            const int dst = atomicAdd(&s_cur[e], 1);
            sorted_tok[dst]  = i >> 3;
            sorted_slot[dst] = i & 7;
        }
    }
}

// ======================== 2. ACTIVATION PACKERS (NVFP4 & PERMUTED FP16) ========================

static __device__ __forceinline__ float fc_pf_f4_amax(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

static __device__ __forceinline__ float4 fc_pf_f4_mul(float4 v, float s) {
    return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

static __device__ __forceinline__ void fc_quant_subblock_16(
    float4 lo0, float4 lo1, float4 hi0, float4 hi1,
    float sub_amax, float s_row, float inv_s_row,
    uint8_t* blk_ptr, int sb, int lane_base
) {
    const float raw_sc = sub_amax * (1.0f / 6.0f) * inv_s_row;
    const uint8_t sc_byte = fc_f32_to_ue4m3(raw_sc);
    const float deq_sc = fc_e4m3_to_f32(sc_byte);
    const float inv_sub = (deq_sc > 0.0f) ? (1.0f / (deq_sc * s_row)) : 0.0f;

    const uint32_t q0 = fc_pack_e2m1x8(fc_pf_f4_mul(lo0, inv_sub), fc_pf_f4_mul(hi0, inv_sub));
    const uint32_t q1 = fc_pack_e2m1x8(fc_pf_f4_mul(lo1, inv_sub), fc_pf_f4_mul(hi1, inv_sub));

    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lane_base + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lane_base + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lane_base + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lane_base + 3);

    uint32_t* u32_blk = reinterpret_cast<uint32_t*>(blk_ptr);
    if (sb == 0) u32_blk[0] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    u32_blk[1 + sb * 2 + 0] = q0;
    u32_blk[1 + sb * 2 + 1] = q1;
}

static __global__ void k_quant_act_nvfp4_k2048(const float* __restrict__ x, uint8_t* __restrict__ q_out, float* __restrict__ row_scales) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float4* xp = reinterpret_cast<const float4*>(x + (size_t)row * 2048 + tid * 16);
    const float4 lo0 = xp[0], lo1 = xp[1], hi0 = xp[2], hi1 = xp[3];
    const float sub_amax = fmaxf(fmaxf(fc_pf_f4_amax(lo0), fc_pf_f4_amax(lo1)), fmaxf(fc_pf_f4_amax(hi0), fc_pf_f4_amax(hi1)));
    float wmax = sub_amax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    __shared__ float s_wmax[4];
    if (lane == 0) s_wmax[wid] = wmax;
    __syncthreads();
    const float rmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    const float s_row = (rmax > 1e-12f) ? (rmax * (1.0f / (6.0f * 256.0f))) : 1.0f;
    if (tid == 0) row_scales[row] = s_row;
    fc_quant_subblock_16(lo0, lo1, hi0, hi1, sub_amax, s_row, 1.0f / s_row, q_out + ((size_t)row * 32 + (tid >> 2)) * 36, tid & 3, lane & ~3);
}

static __global__ void k_quant_act_nvfp4_k256(const float* __restrict__ x, uint8_t* __restrict__ q_out, float* __restrict__ row_scales, int N_rows) {
    const int tid = threadIdx.x, row = blockIdx.x * 16 + (tid >> 4), sub_id = tid & 15, lane = tid & 31;
    const bool active = (row < N_rows);
    float4 lo0 = make_float4(0,0,0,0), lo1 = make_float4(0,0,0,0), hi0 = make_float4(0,0,0,0), hi1 = make_float4(0,0,0,0);
    if (active) { const float4* xp = reinterpret_cast<const float4*>(x + (size_t)row * 256 + sub_id * 16); lo0 = xp[0]; lo1 = xp[1]; hi0 = xp[2]; hi1 = xp[3]; }
    const float sub_amax = fmaxf(fmaxf(fc_pf_f4_amax(lo0), fc_pf_f4_amax(lo1)), fmaxf(fc_pf_f4_amax(hi0), fc_pf_f4_amax(hi1)));
    float rmax = sub_amax;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off, 16));
    const float s_row = (rmax > 1e-12f) ? (rmax * (1.0f / (6.0f * 256.0f))) : 1.0f;
    const uint8_t sc_byte = active ? fc_f32_to_ue4m3(sub_amax * (1.0f / 6.0f) / s_row) : 0u;
    const float deq_sc = fc_e4m3_to_f32(sc_byte);
    const float inv_sub = (deq_sc > 0.0f) ? (1.0f / (deq_sc * s_row)) : 0.0f;
    const uint32_t q0 = fc_pack_e2m1x8(fc_pf_f4_mul(lo0, inv_sub), fc_pf_f4_mul(hi0, inv_sub));
    const uint32_t q1 = fc_pack_e2m1x8(fc_pf_f4_mul(lo1, inv_sub), fc_pf_f4_mul(hi1, inv_sub));
    const int lbase = lane & ~3;
    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lbase + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lbase + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lbase + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lbase + 3);
    if (active) {
        if (sub_id == 0) row_scales[row] = s_row;
        uint32_t* u32_blk = reinterpret_cast<uint32_t*>(q_out + ((size_t)row * 4 + (sub_id >> 2)) * 36);
        if ((sub_id & 3) == 0) u32_blk[0] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        u32_blk[1 + (sub_id & 3) * 2 + 0] = q0;
        u32_blk[1 + (sub_id & 3) * 2 + 1] = q1;
    }
}

static __global__ void k_quant_act_nvfp4_k512(const float* __restrict__ x, uint8_t* __restrict__ q_out, float* __restrict__ row_scales, int N_rows) {
    const int tid = threadIdx.x, row = blockIdx.x * 8 + (tid >> 5), lane = tid & 31;
    const bool active = (row < N_rows);
    float4 lo0 = make_float4(0,0,0,0), lo1 = make_float4(0,0,0,0), hi0 = make_float4(0,0,0,0), hi1 = make_float4(0,0,0,0);
    if (active) { const float4* xp = reinterpret_cast<const float4*>(x + (size_t)row * 512 + lane * 16); lo0 = xp[0]; lo1 = xp[1]; hi0 = xp[2]; hi1 = xp[3]; }
    const float sub_amax = fmaxf(fmaxf(fc_pf_f4_amax(lo0), fc_pf_f4_amax(lo1)), fmaxf(fc_pf_f4_amax(hi0), fc_pf_f4_amax(hi1)));
    float rmax = sub_amax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    const float s_row = (rmax > 1e-12f) ? (rmax * (1.0f / (6.0f * 256.0f))) : 1.0f;
    const uint8_t sc_byte = active ? fc_f32_to_ue4m3(sub_amax * (1.0f / 6.0f) / s_row) : 0u;
    const float deq_sc = fc_e4m3_to_f32(sc_byte);
    const float inv_sub = (deq_sc > 0.0f) ? (1.0f / (deq_sc * s_row)) : 0.0f;
    const uint32_t q0 = fc_pack_e2m1x8(fc_pf_f4_mul(lo0, inv_sub), fc_pf_f4_mul(hi0, inv_sub));
    const uint32_t q1 = fc_pack_e2m1x8(fc_pf_f4_mul(lo1, inv_sub), fc_pf_f4_mul(hi1, inv_sub));
    const int lbase = lane & ~3;
    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lbase + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lbase + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lbase + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t)sc_byte, lbase + 3);
    if (active) {
        if (lane == 0) row_scales[row] = s_row;
        uint32_t* u32_blk = reinterpret_cast<uint32_t*>(q_out + ((size_t)row * 8 + (lane >> 2)) * 36);
        if ((lane & 3) == 0) u32_blk[0] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        u32_blk[1 + (lane & 3) * 2 + 0] = q0;
        u32_blk[1 + (lane & 3) * 2 + 1] = q1;
    }
}

static __device__ __forceinline__ void fc_store_perm16_f16(
    float4 lo0, float4 lo1, float4 hi0, float4 hi1, float inv_s, uint16_t* dst16
) {
    __half2 h0 = __floats2half2_rn(lo0.x * inv_s, hi0.x * inv_s);
    __half2 h1 = __floats2half2_rn(lo0.y * inv_s, hi0.y * inv_s);
    __half2 h2 = __floats2half2_rn(lo0.z * inv_s, hi0.z * inv_s);
    __half2 h3 = __floats2half2_rn(lo0.w * inv_s, hi0.w * inv_s);
    __half2 h4 = __floats2half2_rn(lo1.x * inv_s, hi1.x * inv_s);
    __half2 h5 = __floats2half2_rn(lo1.y * inv_s, hi1.y * inv_s);
    __half2 h6 = __floats2half2_rn(lo1.z * inv_s, hi1.z * inv_s);
    __half2 h7 = __floats2half2_rn(lo1.w * inv_s, hi1.w * inv_s);
    uint4* d4 = reinterpret_cast<uint4*>(dst16);
    d4[0] = make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                       *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
    d4[1] = make_uint4(*reinterpret_cast<uint32_t*>(&h4), *reinterpret_cast<uint32_t*>(&h5),
                       *reinterpret_cast<uint32_t*>(&h6), *reinterpret_cast<uint32_t*>(&h7));
}

static __global__ void k_pack_act_f16_perm_k2048(const float* __restrict__ x, uint16_t* __restrict__ dst, float* __restrict__ row_scales) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float4* xp = reinterpret_cast<const float4*>(x + (size_t)row * 2048 + tid * 16);
    const float4 lo0 = xp[0], lo1 = xp[1], hi0 = xp[2], hi1 = xp[3];
    float wmax = fmaxf(fmaxf(fc_pf_f4_amax(lo0), fc_pf_f4_amax(lo1)), fmaxf(fc_pf_f4_amax(hi0), fc_pf_f4_amax(hi1)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    __shared__ float s_w[4];
    if (lane == 0) s_w[wid] = wmax;
    __syncthreads();
    const float rmax = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
    const float s_row = (rmax > 4096.0f) ? (rmax * (1.0f / 4096.0f)) : 1.0f;
    if (tid == 0) row_scales[row] = s_row;
    fc_store_perm16_f16(lo0, lo1, hi0, hi1, 1.0f / s_row, dst + (size_t)row * 2048 + tid * 16);
}

static __global__ void k_pack_act_f16_perm_k256(const float* __restrict__ x, uint16_t* __restrict__ dst, float* __restrict__ row_scales, int N_rows) {
    const int tid = threadIdx.x, row = blockIdx.x * 16 + (tid >> 4), sub = tid & 15;
    const bool active = (row < N_rows);
    float4 lo0 = make_float4(0,0,0,0), lo1 = make_float4(0,0,0,0), hi0 = make_float4(0,0,0,0), hi1 = make_float4(0,0,0,0);
    if (active) { const float4* xp = reinterpret_cast<const float4*>(x + (size_t)row * 256 + sub * 16); lo0 = xp[0]; lo1 = xp[1]; hi0 = xp[2]; hi1 = xp[3]; }
    float rmax = fmaxf(fmaxf(fc_pf_f4_amax(lo0), fc_pf_f4_amax(lo1)), fmaxf(fc_pf_f4_amax(hi0), fc_pf_f4_amax(hi1)));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off, 16));
    const float s_row = (rmax > 4096.0f) ? (rmax * (1.0f / 4096.0f)) : 1.0f;
    if (active) { if (sub == 0) row_scales[row] = s_row; fc_store_perm16_f16(lo0, lo1, hi0, hi1, 1.0f / s_row, dst + (size_t)row * 256 + sub * 16); }
}

static __global__ void k_pack_act_f16_perm_k512(const float* __restrict__ x, uint16_t* __restrict__ dst, float* __restrict__ row_scales, int N_rows) {
    const int tid = threadIdx.x, row = blockIdx.x * 8 + (tid >> 5), lane = tid & 31;
    const bool active = (row < N_rows);
    float4 lo0 = make_float4(0,0,0,0), lo1 = make_float4(0,0,0,0), hi0 = make_float4(0,0,0,0), hi1 = make_float4(0,0,0,0);
    if (active) { const float4* xp = reinterpret_cast<const float4*>(x + (size_t)row * 512 + lane * 16); lo0 = xp[0]; lo1 = xp[1]; hi0 = xp[2]; hi1 = xp[3]; }
    float rmax = fmaxf(fmaxf(fc_pf_f4_amax(lo0), fc_pf_f4_amax(lo1)), fmaxf(fc_pf_f4_amax(hi0), fc_pf_f4_amax(hi1)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    const float s_row = (rmax > 4096.0f) ? (rmax * (1.0f / 4096.0f)) : 1.0f;
    if (active) { if (lane == 0) row_scales[row] = s_row; fc_store_perm16_f16(lo0, lo1, hi0, hi1, 1.0f / s_row, dst + (size_t)row * 512 + lane * 16); }
}

// ======================== 3A. SM120a W4A4 GATE+UP+SWIGLU (M_TILE=32) ========================
static __global__ void __launch_bounds__(256) k_moe_pf_gate_up_w4a4_m32(
    const uint8_t* __restrict__ W_gate, size_t gate_exp_stride, size_t gate_rb,
    const uint8_t* __restrict__ W_up,   size_t up_exp_stride,   size_t up_rb,
    const uint8_t* __restrict__ act_nvfp4, const float* __restrict__ act_scales,
    const PfMoeTile* __restrict__ tiles, const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok, float* __restrict__ h_sorted_f32,
    int inter, int K
) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *d_n_tiles) return;
    __shared__ uint32_t s_A[32][36];
    __shared__ int32_t  s_tok[32];
    __shared__ float    s_row_scale[32];

    const PfMoeTile tile = tiles[tile_idx];
    const int tok_cnt = (int)tile.tok_cnt, tok_start = tile.tok_start, exp_id = (int)tile.exp_id;
    const int lane = threadIdx.x, wid = threadIdx.y, tid = wid * 32 + lane;
    const int g = lane >> 2, t = lane & 3;
    if (tid < 32) {
        if (tid < tok_cnt) { int tk = sorted_tok[tok_start + tid]; s_tok[tid] = tk; s_row_scale[tid] = act_scales[tk]; }
        else { s_tok[tid] = 0; s_row_scale[tid] = 0.0f; }
    }
    __syncthreads();

    const uint8_t* g_exp = W_gate + (size_t)exp_id * gate_exp_stride;
    const uint8_t* u_exp = W_up   + (size_t)exp_id * up_exp_stride;
    const float s_gate = *(const float*)g_exp, s_up = *(const float*)u_exp;
    const int n_row = blockIdx.x * 64 + wid * 8 + g;
    const uint8_t* g_row = g_exp + 16 + (size_t)n_row * gate_rb;
    const uint8_t* u_row = u_exp + 16 + (size_t)n_row * up_rb;
    const int nb_k = K >> 6;
    const bool has_hi = (tok_cnt > 16);

    float dg0_a = 0, dg1_a = 0, dg2_a = 0, dg3_a = 0, du0_a = 0, du1_a = 0, du2_a = 0, du3_a = 0;
    float dg0_b = 0, dg1_b = 0, dg2_b = 0, dg3_b = 0, du0_b = 0, du1_b = 0, du2_b = 0, du3_b = 0;

    const int m0_ld = tid >> 4, m1_ld = m0_ld + 16, c_ld = tid & 15;
    const bool v0_ld = (m0_ld < tok_cnt), v1_ld = (m1_ld < tok_cnt);
    const uint32_t* a_base0 = reinterpret_cast<const uint32_t*>(act_nvfp4 + (size_t)s_tok[m0_ld] * (size_t)nb_k * 36);
    const uint32_t* a_base1 = reinterpret_cast<const uint32_t*>(act_nvfp4 + (size_t)s_tok[m1_ld] * (size_t)nb_k * 36);

    for (int b0 = 0; b0 < nb_k; b0 += 4) {
        if (v0_ld) { const uint32_t* src = a_base0 + b0 * 9; s_A[m0_ld][c_ld] = src[c_ld]; s_A[m0_ld][c_ld+16] = src[c_ld+16]; if (c_ld < 4) s_A[m0_ld][c_ld+32] = src[c_ld+32]; }
        else { s_A[m0_ld][c_ld] = 0u; s_A[m0_ld][c_ld+16] = 0u; if (c_ld < 4) s_A[m0_ld][c_ld+32] = 0u; }
        if (has_hi) {
            if (v1_ld) { const uint32_t* src = a_base1 + b0 * 9; s_A[m1_ld][c_ld] = src[c_ld]; s_A[m1_ld][c_ld+16] = src[c_ld+16]; if (c_ld < 4) s_A[m1_ld][c_ld+32] = src[c_ld+32]; }
            else { s_A[m1_ld][c_ld] = 0u; s_A[m1_ld][c_ld+16] = 0u; if (c_ld < 4) s_A[m1_ld][c_ld+32] = 0u; }
        }
        __syncthreads();
#pragma unroll
        for (int bl = 0; bl < 4; ++bl) {
            const int off = bl * 9;
            const size_t boff = (size_t)(b0 + bl) * 36;
            const uint32_t* bg = reinterpret_cast<const uint32_t*>(g_row + boff);
            const uint32_t bg0 = bg[1 + t], bg1 = bg[5 + t], sfbg = (t == 0) ? bg[0] : 0u;
            const uint32_t* bu = reinterpret_cast<const uint32_t*>(u_row + boff);
            const uint32_t bu0 = bu[1 + t], bu1 = bu[5 + t], sfbu = (t == 0) ? bu[0] : 0u;
            {
                const uint32_t a0 = s_A[g][off+1+t], a1 = s_A[g+8][off+1+t], a2 = s_A[g][off+5+t], a3 = s_A[g+8][off+5+t];
                const uint32_t sfa = (t == 0) ? s_A[g][off] : ((t == 1) ? s_A[g+8][off] : 0u);
                fc_mma_nvfp4_m16n8k64(dg0_a, dg1_a, dg2_a, dg3_a, a0, a1, a2, a3, bg0, bg1, sfa, sfbg);
                fc_mma_nvfp4_m16n8k64(du0_a, du1_a, du2_a, du3_a, a0, a1, a2, a3, bu0, bu1, sfa, sfbu);
            }
            if (has_hi) {
                const uint32_t a0 = s_A[g+16][off+1+t], a1 = s_A[g+24][off+1+t], a2 = s_A[g+16][off+5+t], a3 = s_A[g+24][off+5+t];
                const uint32_t sfa = (t == 0) ? s_A[g+16][off] : ((t == 1) ? s_A[g+24][off] : 0u);
                fc_mma_nvfp4_m16n8k64(dg0_b, dg1_b, dg2_b, dg3_b, a0, a1, a2, a3, bg0, bg1, sfa, sfbg);
                fc_mma_nvfp4_m16n8k64(du0_b, du1_b, du2_b, du3_b, a0, a1, a2, a3, bu0, bu1, sfa, sfbu);
            }
        }
        if (b0 + 4 < nb_k) __syncthreads();
    }
    const int col0 = blockIdx.x * 64 + wid * 8 + 2 * t;
    auto write_pair = [&](int m, float dg0, float dg1, float du0, float du1) {
        if (m < tok_cnt) {
            const float sr = s_row_scale[m];
            const float sg = s_gate * sr, su = s_up * sr;
            *reinterpret_cast<float2*>(h_sorted_f32 + (size_t)(tok_start + m) * inter + col0) = make_float2(
                fc_silu(dg0 * sg) * (du0 * su), fc_silu(dg1 * sg) * (du1 * su));
        }
    };
    write_pair(g, dg0_a, dg1_a, du0_a, du1_a);
    write_pair(g + 8, dg2_a, dg3_a, du2_a, du3_a);
    if (has_hi) { write_pair(g + 16, dg0_b, dg1_b, du0_b, du1_b); write_pair(g + 24, dg2_b, dg3_b, du2_b, du3_b); }
}

// ======================== 3B. W4A16 GATE+UP+SWIGLU (M_TILE=32) ========================
static __global__ void __launch_bounds__(256) k_moe_pf_gate_up_w4a16_m32(
    const uint8_t* __restrict__ W_gate, size_t gate_exp_stride, size_t gate_rb,
    const uint8_t* __restrict__ W_up,   size_t up_exp_stride,   size_t up_rb,
    const uint16_t* __restrict__ act_f16, const float* __restrict__ act_scales,
    const PfMoeTile* __restrict__ tiles, const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok, float* __restrict__ h_sorted_f32,
    int inter, int K
) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *d_n_tiles) return;
    __shared__ uint16_t s_A[32][136];
    __shared__ int32_t  s_tok[32];
    __shared__ float    s_row_scale[32];

    const PfMoeTile tile = tiles[tile_idx];
    const int tok_cnt = (int)tile.tok_cnt, tok_start = tile.tok_start, exp_id = (int)tile.exp_id;
    const int lane = threadIdx.x, wid = threadIdx.y, tid = wid * 32 + lane;
    const int g = lane >> 2, t = lane & 3;
    if (tid < 32) {
        if (tid < tok_cnt) { int tk = sorted_tok[tok_start + tid]; s_tok[tid] = tk; s_row_scale[tid] = act_scales[tk]; }
        else { s_tok[tid] = 0; s_row_scale[tid] = 0.0f; }
    }
    __syncthreads();

    const uint8_t* g_exp = W_gate + (size_t)exp_id * gate_exp_stride;
    const uint8_t* u_exp = W_up   + (size_t)exp_id * up_exp_stride;
    const float s_gate = *(const float*)g_exp, s_up = *(const float*)u_exp;
    const int n_row = blockIdx.x * 64 + wid * 8 + g;
    const uint8_t* g_row = g_exp + 16 + (size_t)n_row * gate_rb;
    const uint8_t* u_row = u_exp + 16 + (size_t)n_row * up_rb;
    const int nb_k = K >> 6;
    const bool has_hi = (tok_cnt > 16);

    float dg0_a = 0, dg1_a = 0, dg2_a = 0, dg3_a = 0, du0_a = 0, du1_a = 0, du2_a = 0, du3_a = 0;
    float dg0_b = 0, dg1_b = 0, dg2_b = 0, dg3_b = 0, du0_b = 0, du1_b = 0, du2_b = 0, du3_b = 0;

    const int m0_ld = tid >> 4, m1_ld = m0_ld + 16, c8_ld = tid & 15;
    const bool v0_ld = (m0_ld < tok_cnt), v1_ld = (m1_ld < tok_cnt);
    const uint4* a_base0 = reinterpret_cast<const uint4*>(act_f16 + (size_t)s_tok[m0_ld] * K);
    const uint4* a_base1 = reinterpret_cast<const uint4*>(act_f16 + (size_t)s_tok[m1_ld] * K);

    for (int b0 = 0; b0 < nb_k; b0 += 2) {
        const int k8_off = b0 * 8;
        *reinterpret_cast<uint4*>(&s_A[m0_ld][c8_ld * 8]) = v0_ld ? a_base0[k8_off + c8_ld] : make_uint4(0,0,0,0);
        if (has_hi) *reinterpret_cast<uint4*>(&s_A[m1_ld][c8_ld * 8]) = v1_ld ? a_base1[k8_off + c8_ld] : make_uint4(0,0,0,0);
        __syncthreads();
#pragma unroll
        for (int bl = 0; bl < 2; ++bl) {
            const uint8_t* bg = g_row + (size_t)(b0 + bl) * 36;
            const uint8_t* bu = u_row + (size_t)(b0 + bl) * 36;
            const uint32_t sg_pack = *reinterpret_cast<const uint32_t*>(bg);
            const uint32_t su_pack = *reinterpret_cast<const uint32_t*>(bu);
            const __half2 sg01 = fc_e4m3x2_to_h2((uint16_t)(sg_pack & 0xFFFFu));
            const __half2 sg23 = fc_e4m3x2_to_h2((uint16_t)(sg_pack >> 16));
            const __half2 su01 = fc_e4m3x2_to_h2((uint16_t)(su_pack & 0xFFFFu));
            const __half2 su23 = fc_e4m3x2_to_h2((uint16_t)(su_pack >> 16));
            const __half2 sg_arr[4] = { __half2half2(__low2half(sg01)), __half2half2(__high2half(sg01)),
                                        __half2half2(__low2half(sg23)), __half2half2(__high2half(sg23)) };
            const __half2 su_arr[4] = { __half2half2(__low2half(su01)), __half2half2(__high2half(su01)),
                                        __half2half2(__low2half(su23)), __half2half2(__high2half(su23)) };
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const int k_off = bl * 64 + sb * 16;
                const __half2 wg0 = __hmul2(fc_e2m1x2_to_h2(bg[4 + sb * 8 + t]),     sg_arr[sb]);
                const __half2 wg1 = __hmul2(fc_e2m1x2_to_h2(bg[4 + sb * 8 + 4 + t]), sg_arr[sb]);
                const uint32_t bg0 = *reinterpret_cast<const uint32_t*>(&wg0);
                const uint32_t bg1 = *reinterpret_cast<const uint32_t*>(&wg1);
                const __half2 wu0 = __hmul2(fc_e2m1x2_to_h2(bu[4 + sb * 8 + t]),     su_arr[sb]);
                const __half2 wu1 = __hmul2(fc_e2m1x2_to_h2(bu[4 + sb * 8 + 4 + t]), su_arr[sb]);
                const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&wu0);
                const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&wu1);
                {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[g][k_off + 2 * t]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][k_off + 2 * t]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[g][k_off + 2 * t + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][k_off + 2 * t + 8]);
                    fc_mma_f16_m16n8k16(dg0_a, dg1_a, dg2_a, dg3_a, a0, a1, a2, a3, bg0, bg1);
                    fc_mma_f16_m16n8k16(du0_a, du1_a, du2_a, du3_a, a0, a1, a2, a3, bu0, bu1);
                }
                if (has_hi) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[g + 16][k_off + 2 * t]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[g + 24][k_off + 2 * t]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[g + 16][k_off + 2 * t + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[g + 24][k_off + 2 * t + 8]);
                    fc_mma_f16_m16n8k16(dg0_b, dg1_b, dg2_b, dg3_b, a0, a1, a2, a3, bg0, bg1);
                    fc_mma_f16_m16n8k16(du0_b, du1_b, du2_b, du3_b, a0, a1, a2, a3, bu0, bu1);
                }
            }
        }
        if (b0 + 2 < nb_k) __syncthreads();
    }
    const int col0 = blockIdx.x * 64 + wid * 8 + 2 * t;
    auto write_pair = [&](int m, float dg0, float dg1, float du0, float du1) {
        if (m < tok_cnt) {
            const float sr = s_row_scale[m];
            const float sg = s_gate * sr, su = s_up * sr;
            *reinterpret_cast<float2*>(h_sorted_f32 + (size_t)(tok_start + m) * inter + col0) = make_float2(
                fc_silu(dg0 * sg) * (du0 * su), fc_silu(dg1 * sg) * (du1 * su));
        }
    };
    write_pair(g, dg0_a, dg1_a, du0_a, du1_a);
    write_pair(g + 8, dg2_a, dg3_a, du2_a, du3_a);
    if (has_hi) { write_pair(g + 16, dg0_b, dg1_b, du0_b, du1_b); write_pair(g + 24, dg2_b, dg3_b, du2_b, du3_b); }
}

// ======================== 4A. SM120a W4A4 DOWN (M_TILE=32 + BF16 tmp_out) ========================
static __global__ void __launch_bounds__(256) k_moe_pf_down_w4a4_m32_bf16(
    const uint8_t* __restrict__ W_down, size_t down_exp_stride, size_t down_rb,
    const uint8_t* __restrict__ h_nvfp4, const float* __restrict__ h_scales,
    const PfMoeTile* __restrict__ tiles, const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ expert_weights, uint16_t* __restrict__ tmp_out_bf16,
    int top_k, int N, int inter
) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *d_n_tiles) return;
    __shared__ uint32_t s_A[32][36];
    __shared__ int32_t  s_tok[32], s_slot[32];
    __shared__ float    s_comb_scale[32];

    const PfMoeTile tile = tiles[tile_idx];
    const int tok_cnt = (int)tile.tok_cnt, tok_start = tile.tok_start, exp_id = (int)tile.exp_id;
    const uint8_t* d_exp = W_down + (size_t)exp_id * down_exp_stride;
    const float s_down = *(const float*)d_exp;
    const uint8_t* d_data = d_exp + 16;
    const int lane = threadIdx.x, wid = threadIdx.y, tid = wid * 32 + lane, g = lane >> 2, t = lane & 3;

    if (tid < 32) {
        if (tid < tok_cnt) {
            int tk = sorted_tok[tok_start + tid], sl = sorted_slot[tok_start + tid];
            s_tok[tid] = tk; s_slot[tid] = sl;
            s_comb_scale[tid] = s_down * h_scales[tok_start + tid] * expert_weights[(size_t)tk * top_k + sl];
        } else { s_tok[tid] = 0; s_slot[tid] = 0; s_comb_scale[tid] = 0.0f; }
    }
    const int n_base = blockIdx.x * 128, nb_i = inter >> 6;
    const bool has_hi = (tok_cnt > 16);
    const uint8_t* d_row0 = d_data + (size_t)(n_base + (wid * 2 + 0) * 8 + g) * down_rb;
    const uint8_t* d_row1 = d_data + (size_t)(n_base + (wid * 2 + 1) * 8 + g) * down_rb;

    float d0_0a=0, d1_0a=0, d2_0a=0, d3_0a=0, d0_1a=0, d1_1a=0, d2_1a=0, d3_1a=0;
    float d0_0b=0, d1_0b=0, d2_0b=0, d3_0b=0, d0_1b=0, d1_1b=0, d2_1b=0, d3_1b=0;

    const int m0_ld = tid >> 4, m1_ld = m0_ld + 16, c_ld = tid & 15;
    const bool v0_ld = (m0_ld < tok_cnt), v1_ld = (m1_ld < tok_cnt);
    const uint32_t* h_base0 = reinterpret_cast<const uint32_t*>(h_nvfp4 + (size_t)(tok_start + m0_ld) * (size_t)nb_i * 36);
    const uint32_t* h_base1 = reinterpret_cast<const uint32_t*>(h_nvfp4 + (size_t)(tok_start + m1_ld) * (size_t)nb_i * 36);

    for (int b0 = 0; b0 < nb_i; b0 += 4) {
        if (v0_ld) { const uint32_t* src = h_base0 + b0 * 9; s_A[m0_ld][c_ld] = src[c_ld]; s_A[m0_ld][c_ld+16] = src[c_ld+16]; if (c_ld < 4) s_A[m0_ld][c_ld+32] = src[c_ld+32]; }
        else { s_A[m0_ld][c_ld] = 0u; s_A[m0_ld][c_ld+16] = 0u; if (c_ld < 4) s_A[m0_ld][c_ld+32] = 0u; }
        if (has_hi) {
            if (v1_ld) { const uint32_t* src = h_base1 + b0 * 9; s_A[m1_ld][c_ld] = src[c_ld]; s_A[m1_ld][c_ld+16] = src[c_ld+16]; if (c_ld < 4) s_A[m1_ld][c_ld+32] = src[c_ld+32]; }
            else { s_A[m1_ld][c_ld] = 0u; s_A[m1_ld][c_ld+16] = 0u; if (c_ld < 4) s_A[m1_ld][c_ld+32] = 0u; }
        }
        __syncthreads();
#pragma unroll
        for (int bl = 0; bl < 4; ++bl) {
            const int off = bl * 9;
            const size_t boff = (size_t)(b0 + bl) * 36;
            const uint32_t* bd0 = reinterpret_cast<const uint32_t*>(d_row0 + boff);
            const uint32_t b0_0 = bd0[1+t], b1_0 = bd0[5+t], sfb_0 = (t == 0) ? bd0[0] : 0u;
            const uint32_t* bd1 = reinterpret_cast<const uint32_t*>(d_row1 + boff);
            const uint32_t b0_1 = bd1[1+t], b1_1 = bd1[5+t], sfb_1 = (t == 0) ? bd1[0] : 0u;
            {
                const uint32_t a0 = s_A[g][off+1+t], a1 = s_A[g+8][off+1+t], a2 = s_A[g][off+5+t], a3 = s_A[g+8][off+5+t];
                const uint32_t sfa = (t == 0) ? s_A[g][off] : ((t == 1) ? s_A[g+8][off] : 0u);
                fc_mma_nvfp4_m16n8k64(d0_0a, d1_0a, d2_0a, d3_0a, a0, a1, a2, a3, b0_0, b1_0, sfa, sfb_0);
                fc_mma_nvfp4_m16n8k64(d0_1a, d1_1a, d2_1a, d3_1a, a0, a1, a2, a3, b0_1, b1_1, sfa, sfb_1);
            }
            if (has_hi) {
                const uint32_t a0 = s_A[g+16][off+1+t], a1 = s_A[g+24][off+1+t], a2 = s_A[g+16][off+5+t], a3 = s_A[g+24][off+5+t];
                const uint32_t sfa = (t == 0) ? s_A[g+16][off] : ((t == 1) ? s_A[g+24][off] : 0u);
                fc_mma_nvfp4_m16n8k64(d0_0b, d1_0b, d2_0b, d3_0b, a0, a1, a2, a3, b0_0, b1_0, sfa, sfb_0);
                fc_mma_nvfp4_m16n8k64(d0_1b, d1_1b, d2_1b, d3_1b, a0, a1, a2, a3, b0_1, b1_1, sfa, sfb_1);
            }
        }
        if (b0 + 4 < nb_i) __syncthreads();
    }
    const int col0_0 = n_base + (wid * 2 + 0) * 8 + 2 * t, col0_1 = n_base + (wid * 2 + 1) * 8 + 2 * t;
    auto write_bf16 = [&](int m, float v0_0, float v1_0, float v0_1, float v1_1) {
        if (m < tok_cnt) {
            const float sc = s_comb_scale[m];
            uint16_t* row_out = tmp_out_bf16 + ((size_t)s_tok[m] * top_k + s_slot[m]) * N;
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(v0_0 * sc, v1_0 * sc);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(v0_1 * sc, v1_1 * sc);
            *reinterpret_cast<uint32_t*>(row_out + col0_0) = *reinterpret_cast<const uint32_t*>(&p0);
            *reinterpret_cast<uint32_t*>(row_out + col0_1) = *reinterpret_cast<const uint32_t*>(&p1);
        }
    };
    write_bf16(g, d0_0a, d1_0a, d0_1a, d1_1a);
    write_bf16(g + 8, d2_0a, d3_0a, d2_1a, d3_1a);
    if (has_hi) { write_bf16(g + 16, d0_0b, d1_0b, d0_1b, d1_1b); write_bf16(g + 24, d2_0b, d3_0b, d2_1b, d3_1b); }
}

// ======================== 4B. W4A16 DOWN (M_TILE=32 + BF16 tmp_out) ========================
static __global__ void __launch_bounds__(256) k_moe_pf_down_w4a16_m32_bf16(
    const uint8_t* __restrict__ W_down, size_t down_exp_stride, size_t down_rb,
    const uint16_t* __restrict__ h_f16_perm, const float* __restrict__ h_scales,
    const PfMoeTile* __restrict__ tiles, const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ expert_weights, uint16_t* __restrict__ tmp_out_bf16,
    int top_k, int N, int inter
) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= *d_n_tiles) return;
    __shared__ uint16_t s_A[32][264];
    __shared__ int32_t  s_tok[32], s_slot[32];
    __shared__ float    s_comb_scale[32];

    const PfMoeTile tile = tiles[tile_idx];
    const int tok_cnt = (int)tile.tok_cnt, tok_start = tile.tok_start, exp_id = (int)tile.exp_id;
    const uint8_t* d_exp = W_down + (size_t)exp_id * down_exp_stride;
    const float s_down = *(const float*)d_exp;
    const uint8_t* d_data = d_exp + 16;
    const int lane = threadIdx.x, wid = threadIdx.y, tid = wid * 32 + lane, g = lane >> 2, t = lane & 3;

    if (tid < 32) {
        if (tid < tok_cnt) {
            int tk = sorted_tok[tok_start + tid], sl = sorted_slot[tok_start + tid];
            s_tok[tid] = tk; s_slot[tid] = sl;
            s_comb_scale[tid] = s_down * h_scales[tok_start + tid] * expert_weights[(size_t)tk * top_k + sl];
        } else { s_tok[tid] = 0; s_slot[tid] = 0; s_comb_scale[tid] = 0.0f; }
    }
    const int n_base = blockIdx.x * 128, nb_i = inter >> 6;
    const bool has_hi = (tok_cnt > 16);
    const uint8_t* d_row0 = d_data + (size_t)(n_base + (wid * 2 + 0) * 8 + g) * down_rb;
    const uint8_t* d_row1 = d_data + (size_t)(n_base + (wid * 2 + 1) * 8 + g) * down_rb;

    float d0_0a=0, d1_0a=0, d2_0a=0, d3_0a=0, d0_1a=0, d1_1a=0, d2_1a=0, d3_1a=0;
    float d0_0b=0, d1_0b=0, d2_0b=0, d3_0b=0, d0_1b=0, d1_1b=0, d2_1b=0, d3_1b=0;

    const int m0_ld = tid >> 4, m1_ld = m0_ld + 16, c8_ld = tid & 15;
    const bool v0_ld = (m0_ld < tok_cnt), v1_ld = (m1_ld < tok_cnt);
    const uint4* h_base0 = reinterpret_cast<const uint4*>(h_f16_perm + (size_t)(tok_start + m0_ld) * inter);
    const uint4* h_base1 = reinterpret_cast<const uint4*>(h_f16_perm + (size_t)(tok_start + m1_ld) * inter);

    for (int b0 = 0; b0 < nb_i; b0 += 4) {
        const int k8_off = b0 * 8;
        *reinterpret_cast<uint4*>(&s_A[m0_ld][c8_ld * 8])       = v0_ld ? h_base0[k8_off + c8_ld]      : make_uint4(0,0,0,0);
        *reinterpret_cast<uint4*>(&s_A[m0_ld][(c8_ld+16) * 8])  = v0_ld ? h_base0[k8_off + c8_ld + 16] : make_uint4(0,0,0,0);
        if (has_hi) {
            *reinterpret_cast<uint4*>(&s_A[m1_ld][c8_ld * 8])      = v1_ld ? h_base1[k8_off + c8_ld]      : make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(&s_A[m1_ld][(c8_ld+16) * 8]) = v1_ld ? h_base1[k8_off + c8_ld + 16] : make_uint4(0,0,0,0);
        }
        __syncthreads();
#pragma unroll
        for (int bl = 0; bl < 4; ++bl) {
            const uint8_t* bd0 = d_row0 + (size_t)(b0 + bl) * 36;
            const uint8_t* bd1 = d_row1 + (size_t)(b0 + bl) * 36;
            const uint32_t s0_pack = *reinterpret_cast<const uint32_t*>(bd0);
            const uint32_t s1_pack = *reinterpret_cast<const uint32_t*>(bd1);
            const __half2 s0_01 = fc_e4m3x2_to_h2((uint16_t)(s0_pack & 0xFFFFu));
            const __half2 s0_23 = fc_e4m3x2_to_h2((uint16_t)(s0_pack >> 16));
            const __half2 s1_01 = fc_e4m3x2_to_h2((uint16_t)(s1_pack & 0xFFFFu));
            const __half2 s1_23 = fc_e4m3x2_to_h2((uint16_t)(s1_pack >> 16));
            const __half2 sc0[4] = { __half2half2(__low2half(s0_01)), __half2half2(__high2half(s0_01)),
                                     __half2half2(__low2half(s0_23)), __half2half2(__high2half(s0_23)) };
            const __half2 sc1[4] = { __half2half2(__low2half(s1_01)), __half2half2(__high2half(s1_01)),
                                     __half2half2(__low2half(s1_23)), __half2half2(__high2half(s1_23)) };
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const int k_off = bl * 64 + sb * 16;
                const __half2 w0_0 = __hmul2(fc_e2m1x2_to_h2(bd0[4 + sb * 8 + t]),     sc0[sb]);
                const __half2 w0_1 = __hmul2(fc_e2m1x2_to_h2(bd0[4 + sb * 8 + 4 + t]), sc0[sb]);
                const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&w0_0);
                const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&w0_1);
                const __half2 w1_0 = __hmul2(fc_e2m1x2_to_h2(bd1[4 + sb * 8 + t]),     sc1[sb]);
                const __half2 w1_1 = __hmul2(fc_e2m1x2_to_h2(bd1[4 + sb * 8 + 4 + t]), sc1[sb]);
                const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&w1_0);
                const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&w1_1);
                {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[g][k_off + 2 * t]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][k_off + 2 * t]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[g][k_off + 2 * t + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][k_off + 2 * t + 8]);
                    fc_mma_f16_m16n8k16(d0_0a, d1_0a, d2_0a, d3_0a, a0, a1, a2, a3, b0_0, b1_0);
                    fc_mma_f16_m16n8k16(d0_1a, d1_1a, d2_1a, d3_1a, a0, a1, a2, a3, b0_1, b1_1);
                }
                if (has_hi) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[g + 16][k_off + 2 * t]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[g + 24][k_off + 2 * t]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[g + 16][k_off + 2 * t + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[g + 24][k_off + 2 * t + 8]);
                    fc_mma_f16_m16n8k16(d0_0b, d1_0b, d2_0b, d3_0b, a0, a1, a2, a3, b0_0, b1_0);
                    fc_mma_f16_m16n8k16(d0_1b, d1_1b, d2_1b, d3_1b, a0, a1, a2, a3, b0_1, b1_1);
                }
            }
        }
        if (b0 + 4 < nb_i) __syncthreads();
    }
    const int col0_0 = n_base + (wid * 2 + 0) * 8 + 2 * t, col0_1 = n_base + (wid * 2 + 1) * 8 + 2 * t;
    auto write_bf16 = [&](int m, float v0_0, float v1_0, float v0_1, float v1_1) {
        if (m < tok_cnt) {
            const float sc = s_comb_scale[m];
            uint16_t* row_out = tmp_out_bf16 + ((size_t)s_tok[m] * top_k + s_slot[m]) * N;
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(v0_0 * sc, v1_0 * sc);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(v0_1 * sc, v1_1 * sc);
            *reinterpret_cast<uint32_t*>(row_out + col0_0) = *reinterpret_cast<const uint32_t*>(&p0);
            *reinterpret_cast<uint32_t*>(row_out + col0_1) = *reinterpret_cast<const uint32_t*>(&p1);
        }
    };
    write_bf16(g, d0_0a, d1_0a, d0_1a, d1_1a);
    write_bf16(g + 8, d2_0a, d3_0a, d2_1a, d3_1a);
    if (has_hi) { write_bf16(g + 16, d0_0b, d1_0b, d0_1b, d1_1b); write_bf16(g + 24, d2_0b, d3_0b, d2_1b, d3_1b); }
}

// Vectorized BF16 reduce + shexp_gate_scalar combine
static __global__ void k_moe_down_reduce_combine_fused_bf16(
    const uint16_t* __restrict__ tmp_out_bf16, const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_w, const float* __restrict__ cur_x,
    float* __restrict__ y_out, int top_k, int N, int K
) {
    const int tok = blockIdx.y, tid = threadIdx.x;
    const float* x_tok = cur_x + (size_t)tok * K;
    float acc = 0.0f;
    const int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(shexp_gate_w);
    const float4* x4 = reinterpret_cast<const float4*>(x_tok);
    for (int i = tid; i < k4; i += 256) {
        const float4 a = w4[i], b = x4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = fc_warp_sum(acc);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0]+s_w[1]+s_w[2]+s_w[3]+s_w[4]+s_w[5]+s_w[6]+s_w[7];
        s_w[0] = fc_sigmoid(tot);
    }
    __syncthreads();
    const float s_gate = s_w[0];
    const int j4 = blockIdx.x * 256 + tid, j = j4 * 4;
    if (j >= N) return;
    float4 sum = make_float4(0,0,0,0);
    const size_t base = (size_t)tok * top_k * N + j;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint2 p = *reinterpret_cast<const uint2*>(tmp_out_bf16 + base + (size_t)k * N);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
        sum.x += f0.x; sum.y += f0.y; sum.z += f1.x; sum.w += f1.y;
    }
    const float4 sh = reinterpret_cast<const float4*>(shexp_out + (size_t)tok * N)[j4];
    sum.x += sh.x * s_gate; sum.y += sh.y * s_gate; sum.z += sh.z * s_gate; sum.w += sh.w * s_gate;
    reinterpret_cast<float4*>(y_out + (size_t)tok * N)[j4] = sum;
}

// ======================== 5. LAUNCH WRAPPERS ========================

static inline bool fc_nvfp4_pf_tc_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = getenv("FERRENCE_DISABLE_NVFP4_TC_PF");
        cached = (e && e[0] == '1') ? 0 : 1;
    }
    return cached != 0;
}

static inline bool fc_can_nvfp4_pf_tc_gu(int dev, int M, int top_k, int inter, int K) {
    (void)dev;
    return fc_nvfp4_pf_tc_enabled() && M >= 16 && top_k == 8 && K == 2048 && (inter == 256 || inter == 512);
}

static inline bool fc_can_nvfp4_pf_tc_dn(int dev, int M, int top_k, int N, int inter) {
    const Nvfp4PfWs& ws = g_nvfp4_pf_ws[dev];
    return fc_nvfp4_pf_tc_enabled() && M >= 16 && top_k == 8 && (N % 128) == 0 && (inter == 256 || inter == 512)
        && ws.last_m == M && ws.last_inter == inter;
}

static inline int fc_launch_nvfp4_pf_gate_up_tc(
    int dev,
    const uint8_t* W_gate, size_t g_exp_stride, size_t grb,
    const uint8_t* W_up,   size_t u_exp_stride, size_t urb,
    const float* x_fb, const int32_t* expert_ids,
    int M, int top_k, int inter, int K, cudaStream_t s
) {
    Nvfp4PfWs& ws = ensure_nvfp4_pf_ws(dev, M, inter, K);
    const int mode = fc_nvfp4_pf_mode(dev); // 0=w4a16, 1=hybrid, 2=w4a4
    const int P = M * top_k;
    int max_tiles = (P >> 5) + 256;
    if (max_tiles > P) max_tiles = P;

    k_moe_pf_build_tiles_256_m32<<<1, 256, 0, s>>>(expert_ids, ws.tiles, ws.d_n_tiles, ws.sorted_tok, ws.sorted_slot, M);

    ws.last_m = M; ws.last_inter = inter; ws.last_mode = mode;
    dim3 g_gu(inter / 64, max_tiles), b_gu(32, 8);

    if (mode >= 1) {
        // Native sm_120a FP4xFP4 on RMSNormed gate_up!
        k_quant_act_nvfp4_k2048<<<M, 128, 0, s>>>(x_fb, ws.act_nvfp4, ws.act_scales);
        k_moe_pf_gate_up_w4a4_m32<<<g_gu, b_gu, 0, s>>>(
            W_gate, g_exp_stride, grb, W_up, u_exp_stride, urb,
            ws.act_nvfp4, ws.act_scales, ws.tiles, ws.d_n_tiles, ws.sorted_tok, ws.h_sorted_f32, inter, K
        );
    } else {
        k_pack_act_f16_perm_k2048<<<M, 128, 0, s>>>(x_fb, ws.act_f16_perm, ws.act_scales);
        k_moe_pf_gate_up_w4a16_m32<<<g_gu, b_gu, 0, s>>>(
            W_gate, g_exp_stride, grb, W_up, u_exp_stride, urb,
            ws.act_f16_perm, ws.act_scales, ws.tiles, ws.d_n_tiles, ws.sorted_tok, ws.h_sorted_f32, inter, K
        );
    }

    if (mode == 2) {
        if (inter == 256) k_quant_act_nvfp4_k256<<<(P + 15) / 16, 256, 0, s>>>(ws.h_sorted_f32, ws.h_nvfp4, ws.h_scales, P);
        else              k_quant_act_nvfp4_k512<<<(P + 7) / 8, 256, 0, s>>>(ws.h_sorted_f32, ws.h_nvfp4, ws.h_scales, P);
    } else {
        if (inter == 256) k_pack_act_f16_perm_k256<<<(P + 15) / 16, 256, 0, s>>>(ws.h_sorted_f32, ws.h_f16_perm, ws.h_scales, P);
        else              k_pack_act_f16_perm_k512<<<(P + 7) / 8, 256, 0, s>>>(ws.h_sorted_f32, ws.h_f16_perm, ws.h_scales, P);
    }
    return (int)cudaGetLastError();
}

static inline int fc_launch_nvfp4_pf_down_tc(
    int dev,
    const uint8_t* W_down, size_t d_exp_stride, size_t drb,
    const float* expert_weights, const float* shexp_out, const float* shexp_gate_w,
    const float* cur_x, float* y_out,
    int M, int top_k, int N, int inter, int K, cudaStream_t s
) {
    Nvfp4PfWs& ws = g_nvfp4_pf_ws[dev];
    uint16_t* tmp_bf16 = ensure_nvfp4_pf_tmp_bf16(dev, M, top_k, N);
    const int P = M * top_k;
    int max_tiles = (P >> 5) + 256;
    if (max_tiles > P) max_tiles = P;

    dim3 g_dn(N / 128, max_tiles), b_dn(32, 8);
    if (ws.last_mode == 2) {
        k_moe_pf_down_w4a4_m32_bf16<<<g_dn, b_dn, 0, s>>>(
            W_down, d_exp_stride, drb, ws.h_nvfp4, ws.h_scales,
            ws.tiles, ws.d_n_tiles, ws.sorted_tok, ws.sorted_slot, expert_weights, tmp_bf16, top_k, N, inter
        );
    } else {
        k_moe_pf_down_w4a16_m32_bf16<<<g_dn, b_dn, 0, s>>>(
            W_down, d_exp_stride, drb, ws.h_f16_perm, ws.h_scales,
            ws.tiles, ws.d_n_tiles, ws.sorted_tok, ws.sorted_slot, expert_weights, tmp_bf16, top_k, N, inter
        );
    }

    dim3 g_r((N / 4 + 255) / 256, M);
    k_moe_down_reduce_combine_fused_bf16<<<g_r, 256, 0, s>>>(tmp_bf16, shexp_out, shexp_gate_w, cur_x, y_out, top_k, N, K);
    return (int)cudaGetLastError();
}

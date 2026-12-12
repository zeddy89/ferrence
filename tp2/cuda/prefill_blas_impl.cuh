#pragma once

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include "../hip/hip_compat.h"
#include "../hip/quant_common.cuh"
#include <hipblas/hipblas.h>
typedef hipblasHandle_t    fc_blas_handle_t;
#define FC_BLAS_OP_N       HIPBLAS_OP_N
#define FC_BLAS_OP_T       HIPBLAS_OP_T
#define FC_BLAS_R_16F      HIP_R_16F
#define FC_BLAS_R_32F      HIP_R_32F
#define FC_BLAS_COMP_32F   HIPBLAS_COMPUTE_32F
#define FC_BLAS_ALGO_DEF   HIPBLAS_GEMM_DEFAULT
#define fc_blas_create     hipblasCreate
#define fc_blas_set_stream hipblasSetStream
#define fc_blas_gemm_ex    hipblasGemmEx
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "quant_common.cuh"
#include "basalt_kernels.cuh"
#include "prefill_dense_tc.cuh"
typedef cublasHandle_t     fc_blas_handle_t;
#define FC_BLAS_OP_N       CUBLAS_OP_N
#define FC_BLAS_OP_T       CUBLAS_OP_T
#define FC_BLAS_R_16F      CUDA_R_16F
#define FC_BLAS_R_32F      CUDA_R_32F
#define FC_BLAS_COMP_32F   CUBLAS_COMPUTE_32F
#define FC_BLAS_ALGO_DEF   CUBLAS_GEMM_DEFAULT_TENSOR_OP
#define fc_blas_create     cublasCreate
#define fc_blas_set_stream cublasSetStream
#define fc_blas_gemm_ex    cublasGemmEx
#endif

#include <stdint.h>
#include <stdio.h>


// ======================== PER-DEVICE BLAS + PREFILL MoE WORKSPACE ========================
struct FcPrefillWs {
    fc_blas_handle_t blas = nullptr;
    __half*      w_f16 = nullptr;       size_t w_f16_cap = 0;
    __half*      x_f16 = nullptr;       size_t x_f16_cap = 0;
    float*       tmp_f32 = nullptr;     size_t tmp_f32_cap = 0;
    FcBlockQ8_1* qx_dense = nullptr;    size_t qx_dense_cap = 0;
    // MoE prefill CSR & sorted buffers (supports up to max_m tokens)
    int32_t*     exp_cnt = nullptr;     // [256]
    int32_t*     exp_off = nullptr;     // [257]
    int32_t*     sorted_tok = nullptr;  // [max_m * 8]
    float*       sorted_wt = nullptr;   // [max_m * 8]
    FcBlockQ8_1* qx_pf = nullptr;       // [max_m * 64]
    float*       h_sorted = nullptr;    // [max_m * 8 * 512]
    FcBlockQ8_1* qh_sorted = nullptr;   // [max_m * 8 * 16]
    int16_t*     xsum16_sorted = nullptr; // [max_m * 8 * 32]
    int          moe_max_m = 0;
};

static FcPrefillWs g_pf_ws[8];

static inline FcPrefillWs& ensure_pf_ws(int dev, size_t need_w, size_t need_x, size_t need_tmp) {
    FcPrefillWs& ws = g_pf_ws[dev];
    if (!ws.blas) {
        cudaSetDevice(dev);
        fc_blas_create(&ws.blas);
    }
    if (need_w > ws.w_f16_cap) {
        cudaSetDevice(dev);
        if (ws.w_f16) cudaFree(ws.w_f16);
        size_t cap = need_w < (12288ULL * 2048ULL) ? (12288ULL * 2048ULL) : need_w;
        cudaMalloc(&ws.w_f16, cap * sizeof(__half));
        ws.w_f16_cap = cap;
    }
    if (need_x > ws.x_f16_cap) {
        cudaSetDevice(dev);
        if (ws.x_f16) cudaFree(ws.x_f16);
        size_t cap = need_x < (256ULL * 10240ULL) ? (256ULL * 10240ULL) : need_x;
        cudaMalloc(&ws.x_f16, cap * sizeof(__half));
        ws.x_f16_cap = cap;
    }
    if (need_tmp > ws.tmp_f32_cap) {
        cudaSetDevice(dev);
        if (ws.tmp_f32) cudaFree(ws.tmp_f32);
        size_t cap = need_tmp < (256ULL * 8192ULL) ? (256ULL * 8192ULL) : need_tmp;
        cudaMalloc(&ws.tmp_f32, cap * sizeof(float));
        ws.tmp_f32_cap = cap;
    }
    return ws;
}

static inline FcBlockQ8_1* ensure_pf_qx(int dev, size_t need_blks) {
    FcPrefillWs& ws = g_pf_ws[dev];
    if (need_blks > ws.qx_dense_cap) {
        cudaSetDevice(dev);
        if (ws.qx_dense) cudaFree(ws.qx_dense);
        size_t cap = need_blks < (512ULL * 256ULL) ? (512ULL * 256ULL) : need_blks;
        cudaMalloc(&ws.qx_dense, cap * sizeof(FcBlockQ8_1));
        ws.qx_dense_cap = cap;
    }
    return ws.qx_dense;
}

static inline FcPrefillWs& ensure_pf_moe(int dev, int M) {
    FcPrefillWs& ws = g_pf_ws[dev];
    if (M > ws.moe_max_m) {
        cudaSetDevice(dev);
        int cap = M < 256 ? 256 : M;
        if (ws.exp_cnt) {
            cudaFree(ws.exp_cnt); cudaFree(ws.exp_off);
            cudaFree(ws.sorted_tok); cudaFree(ws.sorted_wt);
            cudaFree(ws.qx_pf); cudaFree(ws.h_sorted);
            cudaFree(ws.qh_sorted); cudaFree(ws.xsum16_sorted);
        }
        cudaMalloc(&ws.exp_cnt,       256 * sizeof(int32_t));
        cudaMalloc(&ws.exp_off,       257 * sizeof(int32_t));
        cudaMalloc(&ws.sorted_tok,    (size_t)cap * 8 * sizeof(int32_t));
        cudaMalloc(&ws.sorted_wt,     (size_t)cap * 8 * sizeof(float));
        cudaMalloc(&ws.qx_pf,         (size_t)cap * 64 * sizeof(FcBlockQ8_1));
        cudaMalloc(&ws.h_sorted,      (size_t)cap * 8 * 512 * sizeof(float));
        cudaMalloc(&ws.qh_sorted,     (size_t)cap * 8 * 16 * sizeof(FcBlockQ8_1));
        cudaMalloc(&ws.xsum16_sorted, (size_t)cap * 8 * 32 * sizeof(int16_t));
        cudaMemset(ws.qh_sorted, 0, (size_t)cap * 8 * 16 * sizeof(FcBlockQ8_1));
        cudaMemset(ws.xsum16_sorted, 0, (size_t)cap * 8 * 32 * sizeof(int16_t));
        ws.moe_max_m = cap;
    }
    return ws;
}

// ======================== VECTORIZED DEQUANT-TO-FP16 KERNELS ========================

__global__ void k_pf_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const float4 v = *(const float4*)(src + i);
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        ((__half2*)(dst + i))[0] = h0;
        ((__half2*)(dst + i))[1] = h1;
    } else {
        for (size_t j = i; j < n && j < i + 4; ++j) dst[j] = __float2half(src[j]);
    }
}

__global__ void k_pf_bf16_to_f16(const uint16_t* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const uint2 v = *(const uint2*)(src + i);
        float f0 = __uint_as_float((v.x & 0xFFFFu) << 16);
        float f1 = __uint_as_float(v.x & 0xFFFF0000u);
        float f2 = __uint_as_float((v.y & 0xFFFFu) << 16);
        float f3 = __uint_as_float(v.y & 0xFFFF0000u);
        ((__half2*)(dst + i))[0] = __floats2half2_rn(f0, f1);
        ((__half2*)(dst + i))[1] = __floats2half2_rn(f2, f3);
    } else {
        for (size_t j = i; j < n && j < i + 4; ++j) {
            dst[j] = __float2half(__uint_as_float((uint32_t)src[j] << 16));
        }
    }
}

// Q8_0 -> FP16: 1 warp per 32-elem block (4 warps/CTA = 128 threads, 100% coalesced FP16 stores!)
__global__ void k_pf_dequant_q8_0_soa_f16(
    const uint8_t* __restrict__ src, __half* __restrict__ dst, int N, int K
) {
    const size_t rb = (size_t)K + ((((size_t)(K / 32) * 2) + 15) & ~(size_t)15);
    const int nb_k = K >> 5;
    const size_t blk_global = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    const size_t tot_blks = (size_t)N * nb_k;
    if (blk_global >= tot_blks) return;
    const int row = (int)(blk_global / nb_k);
    const int b = (int)(blk_global % nb_k);
    const int lane = threadIdx.x;
    const uint8_t* rptr = src + (size_t)row * rb;
    const float d = __half2float(reinterpret_cast<const __half*>(rptr + K)[b]);
    const int8_t q = (int8_t)rptr[b * 32 + lane];
    dst[blk_global * 32 + lane] = __float2half(d * (float)q);
}

__global__ void k_pf_dequant_q8_0_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst, size_t n_blocks) {
    const size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_blocks) return;
    const int lane = threadIdx.x;
    const uint8_t* blk = src + b * 34;
    const float d = __half2float(*(const __half*)blk);
    const int8_t q = (int8_t)blk[2 + lane];
    dst[b * 32 + lane] = __float2half(d * (float)q);
}

// Q4_K -> FP16: 1 warp per 256-elem super-block (each lane writes 8 elems across 4 chunks)
__global__ void k_pf_dequant_q4_k_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst, size_t n_sblocks) {
    const size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_sblocks) return;
    const int lane = threadIdx.x; // 0..31
    const uint8_t* blk = src + b * 144;
    const float2 dm = __half22float2(*(const __half2*)blk);
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    __half* out = dst + b * 256;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint8_t s1, m1, s2, m2;
        fc_get_scale_min_k4(2 * c + 0, sc, s1, m1);
        fc_get_scale_min_k4(2 * c + 1, sc, s2, m2);
        const float d1 = dm.x * (float)s1, b1 = dm.y * (float)m1;
        const float d2 = dm.x * (float)s2, b2 = dm.y * (float)m2;
        const uint8_t qv = qs[c * 32 + lane];
        out[c * 64 + lane]      = __float2half(d1 * (float)(qv & 0x0Fu) - b1);
        out[c * 64 + 32 + lane] = __float2half(d2 * (float)(qv >> 4)    - b2);
    }
}

// Q5_K -> FP16: 1 warp per 256-elem super-block
__global__ void k_pf_dequant_q5_k_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst, size_t n_sblocks) {
    const size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_sblocks) return;
    const int lane = threadIdx.x;
    const uint8_t* blk = src + b * 176;
    const float2 dm = __half22float2(*(const __half2*)blk);
    const uint8_t* sc = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;
    const uint8_t hb = qh[lane];
    __half* out = dst + b * 256;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint8_t s1, m1, s2, m2;
        fc_get_scale_min_k4(2 * c + 0, sc, s1, m1);
        fc_get_scale_min_k4(2 * c + 1, sc, s2, m2);
        const float d1 = dm.x * (float)s1, b1 = dm.y * (float)m1;
        const float d2 = dm.x * (float)s2, b2 = dm.y * (float)m2;
        const uint8_t qv = qs[c * 32 + lane];
        const int q0 = (qv & 0x0Fu) | (((hb >> (2 * c)) & 1u) << 4);
        const int q1 = (qv >> 4)    | (((hb >> (2 * c + 1)) & 1u) << 4);
        out[c * 64 + lane]      = __float2half(d1 * (float)q0 - b1);
        out[c * 64 + 32 + lane] = __float2half(d2 * (float)q1 - b2);
    }
}

// Q6_K -> FP16: 1 warp per 256-elem super-block
__global__ void k_pf_dequant_q6_k_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst, size_t n_sblocks) {
    const size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_sblocks) return;
    const int lane = threadIdx.x; // 0..31
    const uint8_t* blk = src + b * 210;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t*  sc = (const int8_t*)(blk + 192);
    const float d = fc_load_f16_unaligned(blk + 208);
    __half* out = dst + b * 256;
    const int is = lane >> 4; // 0 or 1
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t* qlh = ql + half * 64;
        const uint8_t* qhh = qh + half * 32;
        const int8_t*  sch = sc + half * 8;
        const uint8_t q0 = qlh[lane];
        const uint8_t q1 = qlh[lane + 32];
        const uint8_t qv = qhh[lane];
        const int a0 = (int)((q0 & 0x0Fu) | (((qv >> 0) & 3u) << 4)) - 32;
        const int a1 = (int)((q1 & 0x0Fu) | (((qv >> 2) & 3u) << 4)) - 32;
        const int a2 = (int)((q0 >> 4)    | (((qv >> 4) & 3u) << 4)) - 32;
        const int a3 = (int)((q1 >> 4)    | (((qv >> 6) & 3u) << 4)) - 32;
        __half* oh = out + half * 128;
        oh[lane +  0] = __float2half(d * (float)sch[is + 0] * (float)a0);
        oh[lane + 32] = __float2half(d * (float)sch[is + 2] * (float)a1);
        oh[lane + 64] = __float2half(d * (float)sch[is + 4] * (float)a2);
        oh[lane + 96] = __float2half(d * (float)sch[is + 6] * (float)a3);
    }
}

// Elementwise helpers for BLAS hc_up and BLAS shexp_gu
__global__ void k_pf_hc_apply_gate_mean(
    const float* __restrict__ gates, // [M, hc, embd]
    const float* __restrict__ xn,    // [M, hc, embd]
    float* __restrict__ mixed,       // [M, embd]
    int M, int embd, int hc
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= embd || t >= M) return;
    float sum = 0.0f;
    const size_t base = (size_t)t * hc * embd + d;
    for (int c = 0; c < hc; ++c) {
        sum += xn[base + (size_t)c * embd] * fc_sigmoid(gates[base + (size_t)c * embd]);
    }
    mixed[(size_t)t * embd + d] = sum * (1.0f / (float)hc);
}

__global__ void k_pf_swiglu_elem(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float* __restrict__ out,
    size_t n
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fc_silu(g[i]) * u[i];
}

// ======================== PREFILL MoE CSR + GROUPED dp4a KERNELS ========================

// Single-block 256-thread GPU CSR builder for M*top_k <= 4096 across 256 experts (~3 us!)
__global__ void k_pf_moe_build_csr(
    const int32_t* __restrict__ expert_ids,
    const float*   __restrict__ expert_wts,
    int32_t* __restrict__ exp_cnt,
    int32_t* __restrict__ exp_off,
    int32_t* __restrict__ sorted_tok,
    float*   __restrict__ sorted_wt,
    int M, int top_k
) {
    const int tid = threadIdx.x; // 0..255
    __shared__ int s_cnt[256];
    __shared__ int s_cur[256];
    s_cnt[tid] = 0;
    __syncthreads();

    const int total = M * top_k;
    for (int i = tid; i < total; i += 256) {
        const int e = expert_ids[i];
        if (e >= 0 && e < 256) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < 256; ++e) {
            exp_off[e] = acc;
            s_cur[e] = acc;
            exp_cnt[e] = s_cnt[e];
            acc += s_cnt[e];
        }
        exp_off[256] = acc;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        const int e = expert_ids[i];
        if (e >= 0 && e < 256) {
            const int p = atomicAdd(&s_cur[e], 1);
            sorted_tok[p] = i / top_k;
            sorted_wt[p]  = expert_wts[i];
        }
    }
}

__global__ void k_pf_quantize_q8_1(const float* __restrict__ x, FcBlockQ8_1* __restrict__ out, int nb) {
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok = blockIdx.y;
    if (b >= nb) return;
    const int lane = threadIdx.x;
    const float v = x[((size_t)tok * nb + b) * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    const float sum_f = fc_warp_sum((float)q);
    FcBlockQ8_1* dst = out + (size_t)tok * nb + b;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __halves2half2(__float2half(d), __float2half(d * sum_f));
}

__global__ void k_pf_quantize_q8_1_xsum16(const float* __restrict__ x, FcBlockQ8_1* __restrict__ out, int16_t* __restrict__ xsum16, int nb) {
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    const int row = blockIdx.y;
    if (b >= nb) return;
    const int lane = threadIdx.x;
    const float v = x[((size_t)row * nb + b) * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    int hsum = q;
    hsum += __shfl_xor_sync(0xffffffff, hsum, 8);
    hsum += __shfl_xor_sync(0xffffffff, hsum, 4);
    hsum += __shfl_xor_sync(0xffffffff, hsum, 2);
    hsum += __shfl_xor_sync(0xffffffff, hsum, 1);
    const int full_sum = hsum + __shfl_xor_sync(0xffffffff, hsum, 16);
    const size_t flat_b = (size_t)row * nb + b;
    FcBlockQ8_1* dst = out + flat_b;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->ds = __halves2half2(__float2half(d), __float2half(d * (float)full_sum));
        xsum16[flat_b * 2 + 0] = (int16_t)hsum;
    } else if (lane == 16) {
        xsum16[flat_b * 2 + 1] = (int16_t)hsum;
    }
}

// Zero-spill compile-time unrolled inner step for Grouped MoE Gate+Up+SwiGLU (Q4_K / Q5_K)
template <int GTYPE, int TM>
static __device__ __forceinline__ void moe_gu_tile_step(
    const uint8_t* __restrict__ wg_row,
    const uint8_t* __restrict__ wu_row,
    const FcBlockQ8_1* __restrict__ qx,
    const int* s_tok,
    int n_t, int p_base,
    float* __restrict__ h_sorted,
    int j, int inter, int nb, int nb_q8, int lane
) {
    const int sub = lane & 7;
    const int c = sub >> 1;
    const int h32 = sub & 1;
    const int b_in_w = lane >> 3;

    float ag[TM], au[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

    for (int b = b_in_w; b < nb; b += 4) {
        const size_t bs = (GTYPE == FC_TYPE_Q4_K) ? 144 : 176;
        const uint8_t* bg = wg_row + b * bs;
        const uint8_t* bu = wu_row + b * bs;
        const float2 dmg = __half22float2(*(const __half2*)bg);
        const float2 dmu = __half22float2(*(const __half2*)bu);
        uint8_t sg1, mg1, sg2, mg2, su1, mu1, su2, mu2;
        fc_get_scale_min_k4(2 * c + 0, bg + 4, sg1, mg1);
        fc_get_scale_min_k4(2 * c + 1, bg + 4, sg2, mg2);
        fc_get_scale_min_k4(2 * c + 0, bu + 4, su1, mu1);
        fc_get_scale_min_k4(2 * c + 1, bu + 4, su2, mu2);

        int gq0[4], gq1[4], uq0[4], uq1[4];
        if constexpr (GTYPE == FC_TYPE_Q4_K) {
            const uint32_t* qg = (const uint32_t*)(bg + 16 + c * 32 + h32 * 16);
            const uint32_t* qu = (const uint32_t*)(bu + 16 + c * 32 + h32 * 16);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t vg = qg[u], vu = qu[u];
                gq0[u] = (int)(vg & 0x0F0F0F0Fu); gq1[u] = (int)((vg >> 4) & 0x0F0F0F0Fu);
                uq0[u] = (int)(vu & 0x0F0F0F0Fu); uq1[u] = (int)((vu >> 4) & 0x0F0F0F0Fu);
            }
        } else {
            const uint32_t* qhg = (const uint32_t*)(bg + 16 + h32 * 16);
            const uint32_t* qsg = (const uint32_t*)(bg + 48 + c * 32 + h32 * 16);
            const uint32_t* qhu = (const uint32_t*)(bu + 16 + h32 * 16);
            const uint32_t* qsu = (const uint32_t*)(bu + 48 + c * 32 + h32 * 16);
            const int sh0 = 2 * c, sh1 = 2 * c + 1;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t vg = qsg[u], vhg = qhg[u], vu = qsu[u], vhu = qhu[u];
                gq0[u] = (int)((vg & 0x0F0F0F0Fu) | (((vhg >> sh0) & 0x01010101u) << 4));
                gq1[u] = (int)(((vg >> 4) & 0x0F0F0F0Fu) | (((vhg >> sh1) & 0x01010101u) << 4));
                uq0[u] = (int)((vu & 0x0F0F0F0Fu) | (((vhu >> sh0) & 0x01010101u) << 4));
                uq1[u] = (int)(((vu >> 4) & 0x0F0F0F0Fu) | (((vhu >> sh1) & 0x01010101u) << 4));
            }
        }

#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int tok = s_tok[i];
            const FcBlockQ8_1* x0 = qx + (size_t)tok * nb_q8 + b * 8 + 2 * c + 0;
            const FcBlockQ8_1* x1 = x0 + 1;
            const int* xp0 = ((const int*)x0->qs) + h32 * 4;
            const int* xp1 = ((const int*)x1->qs) + h32 * 4;
            int sg0 = 0, sg_1 = 0, su0 = 0, su_1 = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int xv0 = xp0[u], xv1 = xp1[u];
                sg0  = __dp4a(gq0[u], xv0, sg0);  sg_1 = __dp4a(gq1[u], xv1, sg_1);
                su0  = __dp4a(uq0[u], xv0, su0);  su_1 = __dp4a(uq1[u], xv1, su_1);
            }
            const float2 ds0 = __half22float2(x0->ds);
            const float2 ds1 = __half22float2(x1->ds);
            ag[i] += dmg.x * ((float)sg1 * ds0.x * (float)sg0 + (float)sg2 * ds1.x * (float)sg_1);
            au[i] += dmu.x * ((float)su1 * ds0.x * (float)su0 + (float)su2 * ds1.x * (float)su_1);
            if (h32 == 0) {
                ag[i] -= dmg.y * ((float)mg1 * ds0.y + (float)mg2 * ds1.y);
                au[i] -= dmu.y * ((float)mu1 * ds0.y + (float)mu2 * ds1.y);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const float gv = fc_warp_sum(ag[i]);
        const float uv = fc_warp_sum(au[i]);
        if (lane == 0 && i < n_t) {
            h_sorted[(size_t)(p_base + i) * inter + j] = fc_silu(gv) * uv;
        }
    }
}

// Grid: (ceil(inter/4), 256), Block: (32, 4)
template <int GTYPE>
__global__ void k_pf_moe_gu_grouped(
    const uint8_t* __restrict__ W_gate, size_t grb,
    const uint8_t* __restrict__ W_up,   size_t urb,
    const FcBlockQ8_1* __restrict__ qx,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ h_sorted,
    int inter, int K
) {
    const int e = blockIdx.y;
    const int cnt = exp_cnt[e];
    if (cnt == 0) return;
    const int j = blockIdx.x * 4 + threadIdx.y;
    if (j >= inter) return;

    const int lane = threadIdx.x;
    const int tid = threadIdx.y * 32 + lane;
    const int off = exp_off[e];
    const int nb = K >> 8;
    const int nb_q8 = K >> 5;
    const uint8_t* wg_row = W_gate + ((size_t)e * inter + j) * grb;
    const uint8_t* wu_row = W_up   + ((size_t)e * inter + j) * urb;

    __shared__ int s_tok[8];
    for (int p0 = 0; p0 < cnt; p0 += 8) {
        const int n_t = min(8, cnt - p0);
        if (tid < 8) {
            s_tok[tid] = sorted_tok[off + p0 + min(tid, n_t - 1)];
        }
        __syncthreads();
        if (n_t <= 4) {
            moe_gu_tile_step<GTYPE, 4>(wg_row, wu_row, qx, s_tok, n_t, off + p0, h_sorted, j, inter, nb, nb_q8, lane);
        } else {
            moe_gu_tile_step<GTYPE, 8>(wg_row, wu_row, qx, s_tok, n_t, off + p0, h_sorted, j, inter, nb, nb_q8, lane);
        }
        __syncthreads();
    }
}

// Zero-spill compile-time unrolled Grouped MoE Down (Q5_K / Q6_K, inter=512, TILE_T=16!)
template <int DTYPE, int TM>
static __device__ __forceinline__ void moe_dn_tile_step(
    const uint8_t* __restrict__ wd_row,
    const FcBlockQ8_1* __restrict__ qh_base,
    const int16_t* __restrict__ xsum16_base,
    const int* s_tok,
    const float* s_wt,
    int n_t,
    float* __restrict__ block_out,
    int row, int N, int lane
) {
    float acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

    if constexpr (DTYPE == FC_TYPE_Q5_K) {
        const int b = lane >> 4, sub = lane & 15, c = sub >> 2, u_pair = sub & 3;
        const int sh0 = 2 * c, sh1 = 2 * c + 1;
        const uint8_t* blk = wd_row + b * 176;
        const float2 dm = __half22float2(*(const __half2*)blk);
        uint8_t s1, m1, s2, m2;
        fc_get_scale_min_k4(2 * c + 0, blk + 4, s1, m1);
        fc_get_scale_min_k4(2 * c + 1, blk + 4, s2, m2);
        const uint32_t* qhp = (const uint32_t*)(blk + 16);
        const uint32_t* qsp = (const uint32_t*)(blk + 48 + c * 32);
        const uint32_t v0 = qsp[u_pair * 2 + 0], vh0 = qhp[u_pair * 2 + 0];
        const uint32_t v1 = qsp[u_pair * 2 + 1], vh1 = qhp[u_pair * 2 + 1];
        const int w00 = (int)((v0 & 0x0F0F0F0Fu) | (((vh0 >> sh0) & 0x01010101u) << 4));
        const int w01 = (int)(((v0 >> 4) & 0x0F0F0F0Fu) | (((vh0 >> sh1) & 0x01010101u) << 4));
        const int w10 = (int)((v1 & 0x0F0F0F0Fu) | (((vh1 >> sh0) & 0x01010101u) << 4));
        const int w11 = (int)(((v1 >> 4) & 0x0F0F0F0Fu) | (((vh1 >> sh1) & 0x01010101u) << 4));
        const int idx0 = u_pair * 2 + 0, idx1 = u_pair * 2 + 1;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const FcBlockQ8_1* qh = qh_base + (size_t)i * 16 + b * 8 + 2 * c;
            const int* xp0 = (const int*)qh[0].qs;
            const int* xp1 = (const int*)qh[1].qs;
            int sum0 = __dp4a(w00, xp0[idx0], 0); sum0 = __dp4a(w10, xp0[idx1], sum0);
            int sum1 = __dp4a(w01, xp1[idx0], 0); sum1 = __dp4a(w11, xp1[idx1], sum1);
            const float2 ds0 = __half22float2(qh[0].ds);
            const float2 ds1 = __half22float2(qh[1].ds);
            float v = dm.x * ((float)s1 * ds0.x * (float)sum0 + (float)s2 * ds1.x * (float)sum1);
            if (u_pair == 0) v -= dm.y * ((float)m1 * ds0.y + (float)m2 * ds1.y);
            acc[i] = v;
        }
    } else { // FC_TYPE_Q6_K
        const int b = lane >> 4, sub = lane & 15;
        const int half_idx = sub >> 3, q_grp = (sub >> 1) & 3, is = sub & 1;
        const int ql_off = half_idx * 64 + ((q_grp & 1) ? 32 : 0) + is * 16;
        const int qh_off = 128 + half_idx * 32 + is * 16;
        const int ql_shift = (q_grp >= 2) ? 4 : 0, qh_shift = 2 * q_grp;
        const int sc_idx = half_idx * 8 + is + 2 * q_grp;
        const int qx_off = b * 8 + half_idx * 4 + q_grp;
        const uint8_t* blk = wd_row + b * 210;
        const float dw = fc_load_f16_unaligned(blk + 208) * (float)((const int8_t*)(blk + 192))[sc_idx];
        int q0, q1, q2, q3;
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+0),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+0);  q0=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+4),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+4);  q1=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+8),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+8);  q2=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+12), vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+12); q3=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const size_t q_flat = (size_t)i * 16 + qx_off;
            const FcBlockQ8_1* xblk = qh_base + q_flat;
            const int* xp = ((const int*)xblk->qs) + is * 4;
            int sumi = __dp4a(q0, xp[0], 0); sumi = __dp4a(q1, xp[1], sumi);
            sumi     = __dp4a(q2, xp[2], sumi); sumi = __dp4a(q3, xp[3], sumi);
            const int xs32 = 32 * (int)xsum16_base[q_flat * 2 + is];
            acc[i] = (dw * __low2float(xblk->ds)) * (float)(sumi - xs32);
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const float v = fc_warp_sum(acc[i]);
        if (lane == 0 && i < n_t) {
            atomicAdd(&block_out[(size_t)s_tok[i] * N + row], s_wt[i] * v);
        }
    }
}

// Grid: (ceil(N/4), 256), Block: (32, 4)
template <int DTYPE>
__global__ void k_pf_moe_dn_grouped(
    const uint8_t* __restrict__ W_down, size_t drb,
    const FcBlockQ8_1* __restrict__ qh_sorted,
    const int16_t* __restrict__ xsum16_sorted,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const float*   __restrict__ sorted_wt,
    float* __restrict__ block_out,
    int N
) {
    const int e = blockIdx.y;
    const int cnt = exp_cnt[e];
    if (cnt == 0) return;
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= N) return;

    const int lane = threadIdx.x;
    const int tid = threadIdx.y * 32 + lane;
    const int off = exp_off[e];
    const uint8_t* wd_row = W_down + ((size_t)e * N + row) * drb;

    __shared__ int   s_tok[16];
    __shared__ float s_wt[16];
    for (int p0 = 0; p0 < cnt; p0 += 16) {
        const int n_t = min(16, cnt - p0);
        if (tid < 16) {
            const int idx = off + p0 + min(tid, n_t - 1);
            s_tok[tid] = sorted_tok[idx];
            s_wt[tid]  = sorted_wt[idx];
        }
        __syncthreads();
        const FcBlockQ8_1* qh_b = qh_sorted + (size_t)(off + p0) * 16;
        const int16_t*     xs_b = xsum16_sorted + (size_t)(off + p0) * 32;
        // Pad out-of-bounds qh_b accesses safely: for i >= n_t in the last tile, ensure qh_b + i*16 stays valid
        // Note: qh_sorted has at least M*8 >= 128 rows allocated; for safety when off+p0+TM > M*8, clamp!
        if (n_t <= 4) {
            moe_dn_tile_step<DTYPE, 4>(wd_row, qh_b, xs_b, s_tok, s_wt, n_t, block_out, row, N, lane);
        } else if (n_t <= 8) {
            moe_dn_tile_step<DTYPE, 8>(wd_row, qh_b, xs_b, s_tok, s_wt, n_t, block_out, row, N, lane);
        } else {
            moe_dn_tile_step<DTYPE, 16>(wd_row, qh_b, xs_b, s_tok, s_wt, n_t, block_out, row, N, lane);
        }
        __syncthreads();
    }
}

// Fused shared-expert gate scalar + block_out add + HC combine + optional next-layer RMSNorm!
template <bool DO_NORM>
__global__ void k_pf_shexp_hc_combine_norm(
    const float* __restrict__ moe_out,     // [M, embd]
    const float* __restrict__ shexp_out,   // [M, embd]
    const float* __restrict__ shexp_gate_w,// [embd]
    const float* __restrict__ cur_x,       // [M, embd]
    float* __restrict__ res_hc,            // [M, hc, embd]
    const float* __restrict__ inject,      // [M, hc]
    const float* __restrict__ next_w_norm, // [hc, embd]
    float* __restrict__ next_xn,           // [M, hc, embd]
    int embd, int hc, float eps
) {
    const int c = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_sum[8];
    __shared__ float s_sh_sc;
    __shared__ float s_inv_rms;

    const float* cx = cur_x + (size_t)tok * embd;
    float sg = 0.0f;
    for (int d = tid; d < embd; d += 256) sg += shexp_gate_w[d] * cx[d];
    sg = fc_warp_sum(sg);
    if (lane == 0) s_sum[wid] = sg;
    __syncthreads();
    if (tid == 0) {
        float tot = s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7];
        s_sh_sc = fc_sigmoid(tot);
    }
    __syncthreads();
    const float sh_sc = s_sh_sc;

    float* x = res_hc + ((size_t)tok * hc + c) * embd;
    const float* mo = moe_out + (size_t)tok * embd;
    const float* sh = shexp_out + (size_t)tok * embd;
    const float w_inj = 2.0f * fc_sigmoid(inject[(size_t)tok * hc + c]);

    float ss = 0.0f;
    for (int d = tid; d < embd; d += 256) {
        float v = x[d] + (mo[d] + sh[d] * sh_sc) * w_inj;
        x[d] = v;
        if constexpr (DO_NORM) ss += v * v;
    }
    if constexpr (!DO_NORM) return;

    ss = fc_warp_sum(ss);
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7];
        s_inv_rms = rsqrtf(tot / (float)embd + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;
    const float* w = next_w_norm + (size_t)c * embd;
    float* out = next_xn + ((size_t)tok * hc + c) * embd;
    for (int d = tid; d < embd; d += 256) out[d] = x[d] * inv_rms * w[d];
}

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include "../hip/prefill_wmma.cuh"
#endif

// ======================== EXTERN "C" PREFILL BLAS + MoE API ========================

extern "C" {

int fc_blas_gemm(
    const void* W, int ggml_type,
    const float* x, float* y,
    int M, int N, int K,
    void* stream
) {
    int dev = 0; cudaGetDevice(&dev);
    cudaStream_t s = (cudaStream_t)stream;
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    if (ggml_type == FC_TYPE_Q8_0 && (K & 31) == 0) {
        const int nb_k = K >> 5;
        FcBlockQ8_1* qx = ensure_pf_qx(dev, (size_t)M * nb_k);
        k_pf_quantize_q8_1<<<dim3((nb_k + 3) / 4, M), dim3(32, 4), 0, s>>>(x, qx, nb_k);
        if (N <= 512) {
            k_hip_wmma_dense_q8_0_smalln<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(32, 4), 0, s>>>(
                (const uint8_t*)W, qx, y, M, N, K
            );
        } else {
            k_hip_wmma_dense_q8_0<<<dim3((N + 63) / 64, (M + 63) / 64), dim3(32, 4), 0, s>>>(
                (const uint8_t*)W, qx, y, M, N, K
            );
        }
        return (int)cudaGetLastError();
    }
    if ((ggml_type == FC_TYPE_Q4_K || ggml_type == FC_TYPE_Q5_K) && (K & 255) == 0) {
        const int nb_k = K >> 5;
        FcBlockQ8_1* qx = ensure_pf_qx(dev, (size_t)M * nb_k);
        k_pf_quantize_q8_1<<<dim3((nb_k + 3) / 4, M), dim3(32, 4), 0, s>>>(x, qx, nb_k);
        dim3 g((N + 63) / 64, (M + 31) / 32);
        if (ggml_type == FC_TYPE_Q4_K) {
            k_hip_wmma_dense_q45k<FC_TYPE_Q4_K><<<g, dim3(32, 4), 0, s>>>((const uint8_t*)W, qx, y, M, N, K);
        } else {
            k_hip_wmma_dense_q45k<FC_TYPE_Q5_K><<<g, dim3(32, 4), 0, s>>>((const uint8_t*)W, qx, y, M, N, K);
        }
        return (int)cudaGetLastError();
    }
#endif
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    if (ggml_type == FC_TYPE_ROW_I8 && M >= 16 && (K & 15) == 0 && (N & 3) == 0 && fc_fast_dense_enabled()) {
        FcPrefillWs& ws_b = ensure_pf_ws(dev, 0, 0, 0);
        return fc_dense_tc_row_i8_gemm(dev, ws_b.blas, W, x, y, M, N, K, s);
    }
#endif
    const size_t w_elems = (size_t)N * (size_t)K;
    const size_t x_elems = (size_t)M * (size_t)K;
    FcPrefillWs& ws = ensure_pf_ws(dev, (ggml_type == FC_TYPE_F16) ? 0 : w_elems, x_elems, 0);

    const __half* w_ptr = ws.w_f16;
    if (ggml_type == FC_TYPE_F16) {
        w_ptr = (const __half*)W;
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    } else if (ggml_type == FC_TYPE_Q8_0_SOA) {
        size_t nb = w_elems >> 5;
        k_pf_dequant_q8_0_soa_f16<<<(unsigned)((nb + 3) / 4), dim3(32, 4), 0, s>>>((const uint8_t*)W, ws.w_f16, N, K);
#endif
    } else if (ggml_type == FC_TYPE_Q8_0) {
        size_t nb = w_elems >> 5;
        k_pf_dequant_q8_0_f16<<<(unsigned)((nb + 3) / 4), dim3(32, 4), 0, s>>>((const uint8_t*)W, ws.w_f16, nb);
    } else if (ggml_type == FC_TYPE_Q4_K) {
        size_t nb = w_elems >> 8;
        k_pf_dequant_q4_k_f16<<<(unsigned)((nb + 3) / 4), dim3(32, 4), 0, s>>>((const uint8_t*)W, ws.w_f16, nb);
    } else if (ggml_type == FC_TYPE_Q5_K) {
        size_t nb = w_elems >> 8;
        k_pf_dequant_q5_k_f16<<<(unsigned)((nb + 3) / 4), dim3(32, 4), 0, s>>>((const uint8_t*)W, ws.w_f16, nb);
    } else if (ggml_type == FC_TYPE_Q6_K) {
        size_t nb = w_elems >> 8;
        k_pf_dequant_q6_k_f16<<<(unsigned)((nb + 3) / 4), dim3(32, 4), 0, s>>>((const uint8_t*)W, ws.w_f16, nb);
    } else if (ggml_type == FC_TYPE_BF16) {
        k_pf_bf16_to_f16<<<(unsigned)((w_elems + 1023) / 1024), 256, 0, s>>>((const uint16_t*)W, ws.w_f16, w_elems);
    } else if (ggml_type == FC_TYPE_F32) {
        k_pf_f32_to_f16<<<(unsigned)((w_elems + 1023) / 1024), 256, 0, s>>>((const float*)W, ws.w_f16, w_elems);
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    } else if (ggml_type == FC_TYPE_ROW_I8) {
        dim3 g_d(((K / 4) + 255) / 256, N);
        k_pf_dequant_row_i8_f16<<<g_d, 256, 0, s>>>((const uint8_t*)W, ws.w_f16, N, K);
    } else if (ggml_type == FC_TYPE_ROW_FP8) {
        dim3 g_d(((K / 4) + 255) / 256, N);
        k_pf_dequant_row_fp8_f16<<<g_d, 256, 0, s>>>((const uint8_t*)W, ws.w_f16, N, K);
#endif
    } else {
        return -1;
    }

    k_pf_f32_to_f16<<<(unsigned)((x_elems + 1023) / 1024), 256, 0, s>>>(x, ws.x_f16, x_elems);

    fc_blas_set_stream(ws.blas, s);
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major Y[M, N] = X[M, K] @ W[N, K]^T  <==>  Col-major Y^T[N, M] = W^T[K, N]^T @ X^T[K, M]
    auto st = fc_blas_gemm_ex(
        ws.blas, FC_BLAS_OP_T, FC_BLAS_OP_N,
        N, M, K,
        &alpha,
        w_ptr,   FC_BLAS_R_16F, K,
        ws.x_f16, FC_BLAS_R_16F, K,
        &beta,
        y,       FC_BLAS_R_32F, N,
        FC_BLAS_COMP_32F, FC_BLAS_ALGO_DEF
    );
    return (int)st;
}

int fc_blas_hc_up_pre_mix(
    const void* W_up, int up_type,
    const float* lo, const float* xn, float* mixed,
    int M, int embd, int hc, int lr, void* stream
) {
    int dev = 0; cudaGetDevice(&dev);
    FcPrefillWs& ws = ensure_pf_ws(dev, 0, 0, (size_t)M * hc * embd);
    int rc = fc_blas_gemm(W_up, up_type, lo, ws.tmp_f32, M, hc * embd, lr, stream);
    if (rc != 0) return rc;
    dim3 g((embd + 255) / 256, M);
    k_pf_hc_apply_gate_mean<<<g, 256, 0, (cudaStream_t)stream>>>(ws.tmp_f32, xn, mixed, M, embd, hc);
    return (int)cudaGetLastError();
}

int fc_blas_dense_gate_up_swiglu(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const float* x, float* h_out,
    int M, int inter, int K, void* stream
) {
    int dev = 0; cudaGetDevice(&dev);
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    if (gate_type == FC_TYPE_ROW_I8 && up_type == FC_TYPE_ROW_I8 && M >= 16 && (K & 15) == 0 && (inter & 3) == 0 && fc_fast_dense_enabled()) {
        FcPrefillWs& ws_b = ensure_pf_ws(dev, 0, 0, 0);
        return fc_dense_tc_row_i8_swiglu(dev, ws_b.blas, W_gate, W_up, x, h_out, M, inter, K, (cudaStream_t)stream);
    }
#endif
    const size_t n = (size_t)M * inter;
    FcPrefillWs& ws = ensure_pf_ws(dev, 0, 0, n * 2);
    float* g_buf = ws.tmp_f32;
    float* u_buf = ws.tmp_f32 + n;
    int rc = fc_blas_gemm(W_gate, gate_type, x, g_buf, M, inter, K, stream);
    if (rc != 0) return rc;
    rc = fc_blas_gemm(W_up, up_type, x, u_buf, M, inter, K, stream);
    if (rc != 0) return rc;
    k_pf_swiglu_elem<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(g_buf, u_buf, h_out, n);
    return (int)cudaGetLastError();
}

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
int fc_blas_hc_mix_fp8(
    const void* W_down_fp8,
    const void* W_inject_bf16,
    const void* W_up_fp8,
    const void* qx_xn_fp8,
    float* inject_out,
    float* cur_out,
    int M, int embd, int hc, int lr,
    void* stream
) {
    if (embd != 2048 || hc != 4 || lr != 256) return -1;
    int dev = 0; cudaGetDevice(&dev);
    cudaStream_t s = (cudaStream_t)stream;
    const int M_pad = (M + 15) & ~15;
    const int hc_dim = hc * embd; // 8192

    FcPrefillWs& ws_pf = ensure_pf_ws(dev, 0, 0, (size_t)M_pad * lr);
    FcDenseTcWs& ws_tc = ensure_dense_tc_ws(dev, (size_t)M_pad * lr, (size_t)M_pad, (size_t)M_pad * hc_dim, 0);

    const uint8_t* xn_fp8 = (const uint8_t*)qx_xn_fp8;
    const float* xn_scales = (const float*)(xn_fp8 + (size_t)M_pad * hc_dim);

    // 1. hc_down: [M_pad, 256] = [M_pad, 8192] @ W_down[256, 8192]^T (FP8 -> F32, 20 us!)
    int rc = fc_lt_fp8_gemm(ws_tc, W_down_fp8, hc_dim + 16, xn_fp8, ws_pf.tmp_f32, M_pad, lr, hc_dim, false, s);
    if (rc != 0) return rc;

    const float* wd_sc = get_or_extract_scales(ws_tc, W_down_fp8, lr, hc_dim, true, s);
    const float* wu_sc = get_or_extract_scales(ws_tc, W_up_fp8, hc_dim, lr, true, s);
    if (!wd_sc || !wu_sc) return -11;

    // 2. Rescale hc_down + /hc + SiLU -> lo_fp8 + lo_scales (1.5 us!)
    k_pf_hc_down_rescale_silu_to_fp8<<<M, 256, 0, s>>>(
        ws_pf.tmp_f32, wd_sc, xn_scales, ws_tc.x_q8, ws_tc.x_scales, hc
    );

    // 3. hc_inject: [M, 4] = [M, 8192] @ W_inject_bf16[4, 8192]^T (~6 us!)
    if (W_inject_bf16 != nullptr && inject_out != nullptr) {
        dim3 g_inj(hc, M);
        k_pf_bf16_n4_from_fp8<<<g_inj, 256, 0, s>>>(
            (const uint16_t*)W_inject_bf16, xn_fp8, xn_scales, inject_out, hc, hc_dim
        );
    }

    // 4. hc_up: [M_pad, 8192] = [M_pad, 256] @ W_up[8192, 256]^T (FP8 -> BF16, 29 us!)
    rc = fc_lt_fp8_gemm(ws_tc, W_up_fp8, lr + 16, ws_tc.x_q8, ws_tc.tmp_bf16, M_pad, hc_dim, lr, true, s);
    if (rc != 0) return rc;

    // 5. Fused vectorized gate rescale + sigmoid + xn_fp8 multiply + mean (~10 us!)
    dim3 g_mix((embd / 4 + 255) / 256, M);
    k_pf_hc_apply_gate_mean_fp8_bf16<<<g_mix, 256, 0, s>>>(
        ws_tc.tmp_bf16, wu_sc, ws_tc.x_scales,
        xn_fp8, xn_scales, cur_out, embd, hc
    );
    return (int)cudaGetLastError();
}
#endif

int fc_moe_prefill_fused(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const void* W_down, int down_type,
    const float* cur_x,
    const int32_t* expert_ids,
    const float* expert_wts,
    const float* shexp_out,
    const float* shexp_gate_w,
    float* block_out_tmp,
    float* res_hc,
    const float* inject,
    const float* next_w_norm,
    float* next_xn,
    int M, int top_k, int N, int inter, int K, int hc, float eps,
    void* stream
) {
    int dev = 0; cudaGetDevice(&dev);
    cudaStream_t s = (cudaStream_t)stream;
    // Allocate +16 extra safety rows in qh_sorted/xsum16_sorted so padded TM=16 reads at the end of CSR never OOB!
    FcPrefillWs& ws = ensure_pf_moe(dev, M + 2);

    const int nb_k = K >> 5;
    k_pf_quantize_q8_1<<<dim3((nb_k + 3) / 4, M), dim3(32, 4), 0, s>>>(cur_x, ws.qx_pf, nb_k);
    k_pf_moe_build_csr<<<1, 256, 0, s>>>(expert_ids, expert_wts, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, M, top_k);

    const size_t grb = (gate_type == FC_TYPE_Q4_K) ? (size_t)(K / 256) * 144 : (size_t)(K / 256) * 176;
    const size_t urb = (up_type   == FC_TYPE_Q4_K) ? (size_t)(K / 256) * 144 : (size_t)(K / 256) * 176;
    const int total_pairs = M * top_k;
    const int nb_i = inter >> 5; // 16
    const size_t drb = (down_type == FC_TYPE_Q5_K) ? (size_t)(inter / 256) * 176 : (size_t)(inter / 256) * 210;
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    dim3 g_gu(inter / 64, 256);
    if (gate_type == FC_TYPE_Q4_K) {
        k_hip_moe_wmma_proj<FC_TYPE_Q4_K, false><<<g_gu, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_gate, grb, ws.qx_pf, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
        );
    } else if (gate_type == FC_TYPE_Q5_K) {
        k_hip_moe_wmma_proj<FC_TYPE_Q5_K, false><<<g_gu, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_gate, grb, ws.qx_pf, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
        );
    } else { return -2; }
    if (up_type == FC_TYPE_Q4_K) {
        k_hip_moe_wmma_proj<FC_TYPE_Q4_K, true><<<g_gu, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_up, urb, ws.qx_pf, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
        );
    } else if (up_type == FC_TYPE_Q5_K) {
        k_hip_moe_wmma_proj<FC_TYPE_Q5_K, true><<<g_gu, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_up, urb, ws.qx_pf, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
        );
    } else { return -2; }
    k_pf_quantize_q8_1<<<dim3((nb_i + 3) / 4, total_pairs), dim3(32, 4), 0, s>>>(
        ws.h_sorted, ws.qh_sorted, nb_i
    );
    cudaMemsetAsync(block_out_tmp, 0, (size_t)M * N * sizeof(float), s);
    dim3 g_dn(N / 64, 256);
    if (down_type == FC_TYPE_Q5_K) {
        k_hip_moe_wmma_dn<FC_TYPE_Q5_K><<<g_dn, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_down, drb, ws.qh_sorted,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N
        );
    } else if (down_type == FC_TYPE_Q6_K) {
        k_hip_moe_wmma_dn<FC_TYPE_Q6_K><<<g_dn, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_down, drb, ws.qh_sorted,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N
        );
    } else {
        return -3;
    }
#else
    dim3 g_gu((inter + 3) / 4, 256);
    if (gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K) {
        k_pf_moe_gu_grouped<FC_TYPE_Q4_K><<<g_gu, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, ws.qx_pf,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
        );
    } else if (gate_type == FC_TYPE_Q5_K && up_type == FC_TYPE_Q5_K) {
        k_pf_moe_gu_grouped<FC_TYPE_Q5_K><<<g_gu, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, ws.qx_pf,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
        );
    } else {
        return -2;
    }

    k_pf_quantize_q8_1_xsum16<<<dim3((nb_i + 3) / 4, total_pairs), dim3(32, 4), 0, s>>>(
        ws.h_sorted, ws.qh_sorted, ws.xsum16_sorted, nb_i
    );

    cudaMemsetAsync(block_out_tmp, 0, (size_t)M * N * sizeof(float), s);
    dim3 g_dn((N + 3) / 4, 256);
    if (down_type == FC_TYPE_Q5_K) {
        k_pf_moe_dn_grouped<FC_TYPE_Q5_K><<<g_dn, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_down, drb, ws.qh_sorted, ws.xsum16_sorted,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N
        );
    } else if (down_type == FC_TYPE_Q6_K) {
        k_pf_moe_dn_grouped<FC_TYPE_Q6_K><<<g_dn, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_down, drb, ws.qh_sorted, ws.xsum16_sorted,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N
        );
    } else {
        return -3;
    }
#endif

    dim3 g_hc(hc, M);
    if (next_w_norm != nullptr) {
        k_pf_shexp_hc_combine_norm<true><<<g_hc, 256, 0, s>>>(
            block_out_tmp, shexp_out, shexp_gate_w, cur_x, res_hc, inject,
            next_w_norm, next_xn, N, hc, eps
        );
    } else {
        k_pf_shexp_hc_combine_norm<false><<<g_hc, 256, 0, s>>>(
            block_out_tmp, shexp_out, shexp_gate_w, cur_x, res_hc, inject,
            nullptr, nullptr, N, hc, eps
        );
    }
    return (int)cudaGetLastError();
}

} // extern "C"

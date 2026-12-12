#pragma once

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include "../hip/hip_compat.h"
#include "../hip/quant_common.cuh"
// The root HIP kernels use native WMMA and need no BLAS handle.
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "quant_common.cuh"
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
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    fc_blas_handle_t blas = nullptr;
#endif
    __half*      w_f16 = nullptr;       size_t w_f16_cap = 0;
    __half*      x_f16 = nullptr;       size_t x_f16_cap = 0;
    float*       tmp_f32 = nullptr;     size_t tmp_f32_cap = 0;
    FcBlockQ8_1* qx_dense = nullptr;    size_t qx_dense_cap = 0;
    // MoE prefill CSR & sorted buffers (supports up to max_m tokens)
    int32_t*     exp_cnt = nullptr;     // [512]
    int32_t*     exp_off = nullptr;     // [513]
    int32_t*     sorted_tok = nullptr;  // [max_m * max_tk]
    float*       sorted_wt = nullptr;   // [max_m * max_tk]
    FcBlockQ8_1* qx_pf = nullptr;       // [max_m * (max_k/32)]
    float*       h_sorted = nullptr;    // hidden rows, then weighted CUDA MMA outputs
    int32_t*     route_pos = nullptr;   // router slot -> CSR row, aliases CUDA scratch
    FcBlockQ8_1* qh_sorted = nullptr;   // [max_m * max_tk * (max_inter/32)]
    int16_t*     xsum16_sorted = nullptr; // [max_m * max_tk * (max_inter/16)]
    int          moe_max_m = 0;
    int          moe_max_tk = 0;
    int          moe_max_inter = 0;
    int          moe_max_k = 0;

    bool moe_allocated() const {
        return exp_cnt && exp_off && sorted_tok && sorted_wt && qx_pf &&
               h_sorted && qh_sorted && xsum16_sorted;
    }
};

static FcPrefillWs g_pf_ws[8];

#if defined(FC_STRIX_HALO)
// The optional M=16 verifier uses the prefill kernels. Its captured
// pointers survive between requests, but these buffers may grow. Track
// replacements even if hipMalloc happens to recycle a virtual address.
// The single engine thread owns both the scratch and this counter.
static uint64_t g_pf_generation[8];

extern "C" uint64_t fc_strix_pf_generation(int dev) {
    return g_pf_generation[dev];
}
#endif

static inline FcPrefillWs& ensure_pf_ws(int dev, size_t need_w, size_t need_x, size_t need_tmp) {
    FcPrefillWs& ws = g_pf_ws[dev];
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    if (!ws.blas) {
        cudaSetDevice(dev);
        fc_blas_create(&ws.blas);
    }
#endif
#if defined(FC_STRIX_HALO)
    if (need_w > ws.w_f16_cap || need_x > ws.x_f16_cap || need_tmp > ws.tmp_f32_cap) {
        ++g_pf_generation[dev];
    }
#endif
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
#if defined(FC_STRIX_HALO)
        ++g_pf_generation[dev];
#endif
        cudaSetDevice(dev);
        if (ws.qx_dense) cudaFree(ws.qx_dense);
        size_t cap = need_blks < (512ULL * 256ULL) ? (512ULL * 256ULL) : need_blks;
        cudaMalloc(&ws.qx_dense, cap * sizeof(FcBlockQ8_1));
        ws.qx_dense_cap = cap;
    }
    return ws.qx_dense;
}

static inline FcPrefillWs& ensure_pf_moe(int dev, int M, int top_k, int inter, int K, cudaStream_t stream, int N = 0) {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    // Input and output widths are equal in the engine. Also cover wider outputs.
    K = K < N ? N : K;
#endif
    FcPrefillWs& ws = g_pf_ws[dev];
    if (M > ws.moe_max_m || top_k > ws.moe_max_tk || inter > ws.moe_max_inter || K > ws.moe_max_k) {
#if defined(FC_STRIX_HALO)
        ++g_pf_generation[dev];
#endif
        cudaSetDevice(dev);
        int cap = M < 256 ? 256 : M;
        if (cap < ws.moe_max_m) cap = ws.moe_max_m;
        int tk = top_k < ws.moe_max_tk ? ws.moe_max_tk : top_k;
        int it = inter < ws.moe_max_inter ? ws.moe_max_inter : inter;
        int kk = K < ws.moe_max_k ? ws.moe_max_k : K;
        if (ws.exp_cnt) {
            cudaFree(ws.exp_cnt); cudaFree(ws.exp_off);
            cudaFree(ws.sorted_tok); cudaFree(ws.sorted_wt);
            cudaFree(ws.qx_pf); cudaFree(ws.h_sorted);
            cudaFree(ws.qh_sorted); cudaFree(ws.xsum16_sorted);
        }
        cudaMalloc(&ws.exp_cnt,       512 * sizeof(int32_t));
        cudaMalloc(&ws.exp_off,       513 * sizeof(int32_t));
        cudaMalloc(&ws.sorted_tok,    (size_t)cap * tk * sizeof(int32_t));
        cudaMalloc(&ws.sorted_wt,     (size_t)cap * tk * sizeof(float));
        cudaMalloc(&ws.qx_pf,         (size_t)cap * (kk >> 5) * sizeof(FcBlockQ8_1));
        int row_width = it;
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
        // Once quantized, the hidden rows are dead. Reuse their allocation for
        // one FP32 output per route without growing the graph-captured HC buffer.
        if (kk > row_width) row_width = kk;
#endif
        cudaMalloc(&ws.h_sorted,      (size_t)cap * tk * row_width * sizeof(float));
        cudaMalloc(&ws.qh_sorted,     (size_t)cap * tk * (it >> 5) * sizeof(FcBlockQ8_1));
        cudaMalloc(&ws.xsum16_sorted, (size_t)cap * tk * (it >> 4) * sizeof(int16_t));
        if (!ws.moe_allocated()) return ws;
        // These clears must precede the first CSR and quantization writes on
        // the nonblocking compute stream, including after a workspace resize.
        // Masked routes leave a tail of hidden rows that quantization still reads.
        cudaMemsetAsync(ws.h_sorted, 0, (size_t)cap * tk * it * sizeof(float), stream);
        cudaMemsetAsync(ws.qh_sorted, 0, (size_t)cap * tk * (it >> 5) * sizeof(FcBlockQ8_1), stream);
        cudaMemsetAsync(ws.xsum16_sorted, 0, (size_t)cap * tk * (it >> 4) * sizeof(int16_t), stream);
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
        // Only the dp4a fallback uses xsum16. MMA has at least four int16s per route.
        ws.route_pos = reinterpret_cast<int32_t*>(ws.xsum16_sorted);
#endif
        ws.moe_max_m = cap;
        ws.moe_max_tk = tk;
        ws.moe_max_inter = it;
        ws.moe_max_k = kk;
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

// Q5_1 -> FP16: 1 warp per 32-elem block
__global__ void k_pf_dequant_q5_1_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst, size_t n_blocks) {
    const size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_blocks) return;
    const int lane = threadIdx.x;
    const uint8_t* blk = src + b * 24;
    const float2 dm = __half22float2(*(const __half2*)blk);
    const uint32_t qh = *(const uint32_t*)(blk + 4);
    const int j = lane & 15;
    const uint8_t qv = blk[8 + j];
    const int q4 = (lane < 16) ? (qv & 0x0Fu) : (qv >> 4);
    const int hb = (int)((qh >> lane) & 1u) << 4;
    dst[b * 32 + lane] = __float2half(dm.x * (float)(q4 | hb) + dm.y);
}

// Q8_0 -> FP16: 1 warp per 32-elem block (4 warps/CTA = 128 threads, 100% coalesced FP16 stores!)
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
template<int RowTile = 1>
__global__ void k_pf_dequant_q6_k_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst, size_t n_sblocks, int k = 0) {
    const size_t b = (size_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_sblocks) return;
    const int lane = threadIdx.x; // 0..31
    const uint8_t* blk = src + b * 210;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t*  sc = (const int8_t*)(blk + 192);
    const float d = fc_load_f16_unaligned(blk + 208);
    // The native gfx1151 prefill path interleaves rows in K=32 stripes.
    // RowTile=1 preserves the ordinary contiguous conversion.
    constexpr int stride = RowTile * 32;
    size_t offset = b * 256;
    if constexpr (RowTile > 1) {
        const size_t row = b / (k / 256);
        const size_t col = b % (k / 256) * 256;
        offset = row / RowTile * RowTile * k + col * RowTile + row % RowTile * 32;
    }
    __half* out = dst + offset;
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
        __half* oh = out + half * 4 * stride;
        oh[lane + 0 * stride] = __float2half(d * (float)sch[is + 0] * (float)a0);
        oh[lane + 1 * stride] = __float2half(d * (float)sch[is + 2] * (float)a1);
        oh[lane + 2 * stride] = __float2half(d * (float)sch[is + 4] * (float)a2);
        oh[lane + 3 * stride] = __float2half(d * (float)sch[is + 6] * (float)a3);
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
    int M, int top_k, int32_t* route_pos = nullptr
) {
    const int tid = threadIdx.x; // 0..255
    __shared__ int s_cnt[512];
    __shared__ int s_cur[512];
    s_cnt[tid] = 0;
    s_cnt[tid + 256] = 0;
    __syncthreads();

    const int total = M * top_k;
    for (int i = tid; i < total; i += 256) {
        const int e = expert_ids[i];
        if (e >= 0 && e < 512) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < 512; ++e) {
            exp_off[e] = acc;
            s_cur[e] = acc;
            exp_cnt[e] = s_cnt[e];
            acc += s_cnt[e];
        }
        exp_off[512] = acc;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        const int e = expert_ids[i];
        if (e >= 0 && e < 512) {
            const int p = atomicAdd(&s_cur[e], 1);
            sorted_tok[p] = i / top_k;
            sorted_wt[p]  = expert_wts[i];
            if (route_pos) route_pos[i] = p;
        } else if (route_pos) {
            route_pos[i] = -1;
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


#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
// ======================== EXP 7A: ADA/BLACKWELL INT8 TENSOR CORE MoE PREFILL ========================
// Uses mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (full-rate 390+ TOPS on RTX 4080, sm_80+)
// Zero warp shuffles, zero register spills, TILE_T=16, exact FP32 scale/min accumulation (max_rel ~2e-7).
static __device__ __forceinline__ uint32_t fc_load_u32_a2(const uint8_t* p) {
    const uint16_t* p16 = (const uint16_t*)p;
    return (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
}

static __device__ __forceinline__ void fc_mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0)
    );
#else
    d0 = d1 = d2 = d3 = 0;
#endif
}

// Grid: (inter/64, 256), Block: (32, 4) -> 64 output rows/block, TILE_T=16
template <int GTYPE>
__global__ void k_pf_moe_gu_mma(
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

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = wid * 32 + lane;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    const int r_base = blockIdx.x * 64 + wid * 16;
    const int r0 = r_base + grp;
    const int r1 = r_base + grp + 8;

    const int off   = exp_off[e];
    const int nb_sb = K >> 8;
    const int nb_q8 = K >> 5;

    const uint8_t* wg0 = W_gate + ((size_t)e * inter + r0) * grb;
    const uint8_t* wg1 = W_gate + ((size_t)e * inter + r1) * grb;
    const uint8_t* wu0 = W_up   + ((size_t)e * inter + r0) * urb;
    const uint8_t* wu1 = W_up   + ((size_t)e * inter + r1) * urb;

    __shared__ int s_tok[16];
    __shared__ uint32_t s_q[16][8][8];
    __shared__ float2 s_ds[16][8];

    for (int p0 = 0; p0 < cnt; p0 += 16) {
        const int n_t = min(16, cnt - p0);
        if (tid < 16) s_tok[tid] = sorted_tok[off + p0 + min(tid, n_t - 1)];
        __syncthreads();

        float ag[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float au[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const int n_tiles = (n_t > 8) ? 2 : 1;

        for (int sb = 0; sb < nb_sb; ++sb) {
            {
                const int st_tok = tid >> 3;
                const int st_sub = tid & 7;
                const FcBlockQ8_1* src = qx + (size_t)s_tok[st_tok] * nb_q8 + sb * 8 + st_sub;
                const uint32_t* qp = (const uint32_t*)src->qs;
#pragma unroll
                for (int k = 0; k < 8; ++k) s_q[st_tok][st_sub][k] = qp[k];
                s_ds[st_tok][st_sub] = __half22float2(src->ds);
            }
            __syncthreads();

            if constexpr (GTYPE == FC_TYPE_Q8_0) {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const size_t q_off = (size_t)(sb * 8 + q) * 34;
                    const uint8_t* bg0 = wg0 + q_off; const uint8_t* bg1 = wg1 + q_off;
                    const uint8_t* bu0 = wu0 + q_off; const uint8_t* bu1 = wu1 + q_off;
                    const float dg0 = fc_load_f16_unaligned(bg0);
                    const float dg1 = fc_load_f16_unaligned(bg1);
                    const float du0 = fc_load_f16_unaligned(bu0);
                    const float du1 = fc_load_f16_unaligned(bu1);
                    const uint32_t ga0 = fc_load_u32_a2(bg0 + 2 + t4 * 4);
                    const uint32_t ga1 = fc_load_u32_a2(bg1 + 2 + t4 * 4);
                    const uint32_t ga2 = fc_load_u32_a2(bg0 + 2 + (t4 + 4) * 4);
                    const uint32_t ga3 = fc_load_u32_a2(bg1 + 2 + (t4 + 4) * 4);
                    const uint32_t ua0 = fc_load_u32_a2(bu0 + 2 + t4 * 4);
                    const uint32_t ua1 = fc_load_u32_a2(bu1 + 2 + t4 * 4);
                    const uint32_t ua2 = fc_load_u32_a2(bu0 + 2 + (t4 + 4) * 4);
                    const uint32_t ua3 = fc_load_u32_a2(bu1 + 2 + (t4 + 4) * 4);
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        if (nt >= n_tiles) break;
                        const int bt = nt * 8 + grp;
                        const int te = nt * 8 + t4 * 2;
                        const int to = te + 1;
                        const uint32_t bx0 = s_q[bt][q][t4];
                        const uint32_t bx1 = s_q[bt][q][t4 + 4];
                        const float2 dse = s_ds[te][q], dso = s_ds[to][q];
                        int32_t d0, d1, d2, d3;
                        fc_mma_s8_m16n8k32(d0, d1, d2, d3, ga0, ga1, ga2, ga3, bx0, bx1);
                        ag[nt][0] += dg0 * dse.x * (float)d0;
                        ag[nt][1] += dg0 * dso.x * (float)d1;
                        ag[nt][2] += dg1 * dse.x * (float)d2;
                        ag[nt][3] += dg1 * dso.x * (float)d3;

                        fc_mma_s8_m16n8k32(d0, d1, d2, d3, ua0, ua1, ua2, ua3, bx0, bx1);
                        au[nt][0] += du0 * dse.x * (float)d0;
                        au[nt][1] += du0 * dso.x * (float)d1;
                        au[nt][2] += du1 * dse.x * (float)d2;
                        au[nt][3] += du1 * dso.x * (float)d3;
                    }
                }
            } else {
            const size_t sb_off = (size_t)sb * ((GTYPE == FC_TYPE_Q4_K) ? 144 : 176);
            const uint8_t* bg0 = wg0 + sb_off; const uint8_t* bg1 = wg1 + sb_off;
            const uint8_t* bu0 = wu0 + sb_off; const uint8_t* bu1 = wu1 + sb_off;
            const float2 dmg0 = __half22float2(*(const __half2*)bg0);
            const float2 dmg1 = __half22float2(*(const __half2*)bg1);
            const float2 dmu0 = __half22float2(*(const __half2*)bu0);
            const float2 dmu1 = __half22float2(*(const __half2*)bu1);

            const uint8_t* qsg0 = bg0 + ((GTYPE == FC_TYPE_Q4_K) ? 16 : 48);
            const uint8_t* qsg1 = bg1 + ((GTYPE == FC_TYPE_Q4_K) ? 16 : 48);
            const uint8_t* qsu0 = bu0 + ((GTYPE == FC_TYPE_Q4_K) ? 16 : 48);
            const uint8_t* qsu1 = bu1 + ((GTYPE == FC_TYPE_Q4_K) ? 16 : 48);

            uint32_t h_g0_lo = 0, h_g0_hi = 0, h_g1_lo = 0, h_g1_hi = 0;
            uint32_t h_u0_lo = 0, h_u0_hi = 0, h_u1_lo = 0, h_u1_hi = 0;
            if constexpr (GTYPE == FC_TYPE_Q5_K) {
                const uint32_t* qhg0 = (const uint32_t*)(bg0 + 16);
                const uint32_t* qhg1 = (const uint32_t*)(bg1 + 16);
                const uint32_t* qhu0 = (const uint32_t*)(bu0 + 16);
                const uint32_t* qhu1 = (const uint32_t*)(bu1 + 16);
                h_g0_lo = qhg0[t4]; h_g0_hi = qhg0[t4 + 4];
                h_g1_lo = qhg1[t4]; h_g1_hi = qhg1[t4 + 4];
                h_u0_lo = qhu0[t4]; h_u0_hi = qhu0[t4 + 4];
                h_u1_lo = qhu1[t4]; h_u1_hi = qhu1[t4 + 4];
            }

#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t sg0a, mg0a, sg0b, mg0b, sg1a, mg1a, sg1b, mg1b;
                uint8_t su0a, mu0a, su0b, mu0b, su1a, mu1a, su1b, mu1b;
                fc_get_scale_min_k4(2*c,   bg0 + 4, sg0a, mg0a); fc_get_scale_min_k4(2*c+1, bg0 + 4, sg0b, mg0b);
                fc_get_scale_min_k4(2*c,   bg1 + 4, sg1a, mg1a); fc_get_scale_min_k4(2*c+1, bg1 + 4, sg1b, mg1b);
                fc_get_scale_min_k4(2*c,   bu0 + 4, su0a, mu0a); fc_get_scale_min_k4(2*c+1, bu0 + 4, su0b, mu0b);
                fc_get_scale_min_k4(2*c,   bu1 + 4, su1a, mu1a); fc_get_scale_min_k4(2*c+1, bu1 + 4, su1b, mu1b);

                const uint32_t* pg0 = (const uint32_t*)(qsg0 + c * 32);
                const uint32_t* pg1 = (const uint32_t*)(qsg1 + c * 32);
                const uint32_t* pu0 = (const uint32_t*)(qsu0 + c * 32);
                const uint32_t* pu1 = (const uint32_t*)(qsu1 + c * 32);

                const uint32_t vg0_l = pg0[t4], vg0_h = pg0[t4 + 4];
                const uint32_t vg1_l = pg1[t4], vg1_h = pg1[t4 + 4];
                const uint32_t vu0_l = pu0[t4], vu0_h = pu0[t4 + 4];
                const uint32_t vu1_l = pu1[t4], vu1_h = pu1[t4 + 4];

                uint32_t ga0, ga1, ga2, ga3, gb0, gb1, gb2, gb3;
                uint32_t ua0, ua1, ua2, ua3, ub0, ub1, ub2, ub3;
                if constexpr (GTYPE == FC_TYPE_Q4_K) {
                    ga0 = vg0_l & 0x0F0F0F0Fu; ga1 = vg1_l & 0x0F0F0F0Fu;
                    ga2 = vg0_h & 0x0F0F0F0Fu; ga3 = vg1_h & 0x0F0F0F0Fu;
                    gb0 = (vg0_l >> 4) & 0x0F0F0F0Fu; gb1 = (vg1_l >> 4) & 0x0F0F0F0Fu;
                    gb2 = (vg0_h >> 4) & 0x0F0F0F0Fu; gb3 = (vg1_h >> 4) & 0x0F0F0F0Fu;

                    ua0 = vu0_l & 0x0F0F0F0Fu; ua1 = vu1_l & 0x0F0F0F0Fu;
                    ua2 = vu0_h & 0x0F0F0F0Fu; ua3 = vu1_h & 0x0F0F0F0Fu;
                    ub0 = (vu0_l >> 4) & 0x0F0F0F0Fu; ub1 = (vu1_l >> 4) & 0x0F0F0F0Fu;
                    ub2 = (vu0_h >> 4) & 0x0F0F0F0Fu; ub3 = (vu1_h >> 4) & 0x0F0F0F0Fu;
                } else {
                    const int s0 = 2 * c, s1 = 2 * c + 1;
                    ga0 = (vg0_l & 0x0F0F0F0Fu) | (((h_g0_lo >> s0) & 0x01010101u) << 4);
                    ga1 = (vg1_l & 0x0F0F0F0Fu) | (((h_g1_lo >> s0) & 0x01010101u) << 4);
                    ga2 = (vg0_h & 0x0F0F0F0Fu) | (((h_g0_hi >> s0) & 0x01010101u) << 4);
                    ga3 = (vg1_h & 0x0F0F0F0Fu) | (((h_g1_hi >> s0) & 0x01010101u) << 4);
                    gb0 = ((vg0_l >> 4) & 0x0F0F0F0Fu) | (((h_g0_lo >> s1) & 0x01010101u) << 4);
                    gb1 = ((vg1_l >> 4) & 0x0F0F0F0Fu) | (((h_g1_lo >> s1) & 0x01010101u) << 4);
                    gb2 = ((vg0_h >> 4) & 0x0F0F0F0Fu) | (((h_g0_hi >> s1) & 0x01010101u) << 4);
                    gb3 = ((vg1_h >> 4) & 0x0F0F0F0Fu) | (((h_g1_hi >> s1) & 0x01010101u) << 4);

                    ua0 = (vu0_l & 0x0F0F0F0Fu) | (((h_u0_lo >> s0) & 0x01010101u) << 4);
                    ua1 = (vu1_l & 0x0F0F0F0Fu) | (((h_u1_lo >> s0) & 0x01010101u) << 4);
                    ua2 = (vu0_h & 0x0F0F0F0Fu) | (((h_u0_hi >> s0) & 0x01010101u) << 4);
                    ua3 = (vu1_h & 0x0F0F0F0Fu) | (((h_u1_hi >> s0) & 0x01010101u) << 4);
                    ub0 = ((vu0_l >> 4) & 0x0F0F0F0Fu) | (((h_u0_lo >> s1) & 0x01010101u) << 4);
                    ub1 = ((vu1_l >> 4) & 0x0F0F0F0Fu) | (((h_u1_lo >> s1) & 0x01010101u) << 4);
                    ub2 = ((vu0_h >> 4) & 0x0F0F0F0Fu) | (((h_u0_hi >> s1) & 0x01010101u) << 4);
                    ub3 = ((vu1_h >> 4) & 0x0F0F0F0Fu) | (((h_u1_hi >> s1) & 0x01010101u) << 4);
                }

                const float fsg0a = dmg0.x * (float)sg0a, fmg0a = dmg0.y * (float)mg0a;
                const float fsg1a = dmg1.x * (float)sg1a, fmg1a = dmg1.y * (float)mg1a;
                const float fsg0b = dmg0.x * (float)sg0b, fmg0b = dmg0.y * (float)mg0b;
                const float fsg1b = dmg1.x * (float)sg1b, fmg1b = dmg1.y * (float)mg1b;

                const float fsu0a = dmu0.x * (float)su0a, fmu0a = dmu0.y * (float)mu0a;
                const float fsu1a = dmu1.x * (float)su1a, fmu1a = dmu1.y * (float)mu1a;
                const float fsu0b = dmu0.x * (float)su0b, fmu0b = dmu0.y * (float)mu0b;
                const float fsu1b = dmu1.x * (float)su1b, fmu1b = dmu1.y * (float)mu1b;

#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    if (nt >= n_tiles) break;
                    const int bt = nt * 8 + grp;
                    const int te = nt * 8 + t4 * 2;
                    const int to = te + 1;

                    const uint32_t bx0 = s_q[bt][2*c][t4];
                    const uint32_t bx1 = s_q[bt][2*c][t4 + 4];
                    const float2 dse = s_ds[te][2*c], dso = s_ds[to][2*c];
                    int32_t d0, d1, d2, d3;
                    fc_mma_s8_m16n8k32(d0, d1, d2, d3, ga0, ga1, ga2, ga3, bx0, bx1);
                    ag[nt][0] += fsg0a * dse.x * (float)d0 - fmg0a * dse.y;
                    ag[nt][1] += fsg0a * dso.x * (float)d1 - fmg0a * dso.y;
                    ag[nt][2] += fsg1a * dse.x * (float)d2 - fmg1a * dse.y;
                    ag[nt][3] += fsg1a * dso.x * (float)d3 - fmg1a * dso.y;

                    fc_mma_s8_m16n8k32(d0, d1, d2, d3, ua0, ua1, ua2, ua3, bx0, bx1);
                    au[nt][0] += fsu0a * dse.x * (float)d0 - fmu0a * dse.y;
                    au[nt][1] += fsu0a * dso.x * (float)d1 - fmu0a * dso.y;
                    au[nt][2] += fsu1a * dse.x * (float)d2 - fmu1a * dse.y;
                    au[nt][3] += fsu1a * dso.x * (float)d3 - fmu1a * dso.y;

                    const uint32_t by0 = s_q[bt][2*c+1][t4];
                    const uint32_t by1 = s_q[bt][2*c+1][t4 + 4];
                    const float2 dse2 = s_ds[te][2*c+1], dso2 = s_ds[to][2*c+1];
                    fc_mma_s8_m16n8k32(d0, d1, d2, d3, gb0, gb1, gb2, gb3, by0, by1);
                    ag[nt][0] += fsg0b * dse2.x * (float)d0 - fmg0b * dse2.y;
                    ag[nt][1] += fsg0b * dso2.x * (float)d1 - fmg0b * dso2.y;
                    ag[nt][2] += fsg1b * dse2.x * (float)d2 - fmg1b * dse2.y;
                    ag[nt][3] += fsg1b * dso2.x * (float)d3 - fmg1b * dso2.y;

                    fc_mma_s8_m16n8k32(d0, d1, d2, d3, ub0, ub1, ub2, ub3, by0, by1);
                    au[nt][0] += fsu0b * dse2.x * (float)d0 - fmu0b * dse2.y;
                    au[nt][1] += fsu0b * dso2.x * (float)d1 - fmu0b * dso2.y;
                    au[nt][2] += fsu1b * dse2.x * (float)d2 - fmu1b * dse2.y;
                    au[nt][3] += fsu1b * dso2.x * (float)d3 - fmu1b * dso2.y;
                }
            }
            }
            __syncthreads();
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            if (nt >= n_tiles) break;
            const int te = nt * 8 + t4 * 2;
            const int to = te + 1;
            if (te < n_t) {
                h_sorted[(size_t)(off + p0 + te) * inter + r0] = fc_silu(ag[nt][0]) * au[nt][0];
                h_sorted[(size_t)(off + p0 + te) * inter + r1] = fc_silu(ag[nt][2]) * au[nt][2];
            }
            if (to < n_t) {
                h_sorted[(size_t)(off + p0 + to) * inter + r0] = fc_silu(ag[nt][1]) * au[nt][1];
                h_sorted[(size_t)(off + p0 + to) * inter + r1] = fc_silu(ag[nt][3]) * au[nt][3];
            }
        }
        __syncthreads();
    }
}

// Grid: (N/64, 256), Block: (32, 4) -> 64 output rows/block, inter=512, TILE_T=16
template <int DTYPE>
__global__ void k_pf_moe_dn_mma(
    const uint8_t* __restrict__ W_down, size_t drb,
    const FcBlockQ8_1* __restrict__ qh_sorted,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const float* __restrict__ sorted_wt,
    float* __restrict__ parts,
    int N, int inter = 512
) {
    const int e = blockIdx.y;
    const int cnt = exp_cnt[e];
    if (cnt == 0) return;

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = wid * 32 + lane;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    const int r_base = blockIdx.x * 64 + wid * 16;
    const int r0 = r_base + grp;
    const int r1 = r_base + grp + 8;
    const int off = exp_off[e];

    const uint8_t* wd0 = W_down + ((size_t)e * N + r0) * drb;
    const uint8_t* wd1 = W_down + ((size_t)e * N + r1) * drb;

    __shared__ float s_wt[16];
    __shared__ uint32_t s_q[16][8][8];
    __shared__ float2 s_ds[16][8];

    for (int p0 = 0; p0 < cnt; p0 += 16) {
        const int n_t = min(16, cnt - p0);
        if (tid < 16) {
            int idx = off + p0 + min(tid, n_t - 1);
            s_wt[tid]  = sorted_wt[idx];
        }
        __syncthreads();

        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const int n_tiles = (n_t > 8) ? 2 : 1;

        const int nb_q8 = inter >> 5;
        const int n_sb = (nb_q8 + 7) >> 3;
        for (int sb = 0; sb < n_sb; ++sb) {
            const int q_lim = min(8, nb_q8 - sb * 8);
            {
                const int st_tok = tid >> 3;
                const int st_sub = tid & 7;
                if (st_sub < q_lim) {
                    const int p_idx = off + p0 + min(st_tok, n_t - 1);
                    const FcBlockQ8_1* src = qh_sorted + (size_t)p_idx * nb_q8 + sb * 8 + st_sub;
                    const uint32_t* qp = (const uint32_t*)src->qs;
#pragma unroll
                    for (int k = 0; k < 8; ++k) s_q[st_tok][st_sub][k] = qp[k];
                    s_ds[st_tok][st_sub] = __half22float2(src->ds);
                }
            }
            __syncthreads();

            if constexpr (DTYPE == FC_TYPE_Q5_1) {
                for (int q = 0; q < q_lim; ++q) {
                    const size_t q_off = (size_t)(sb * 8 + q) * 24;
                    const uint8_t* b0 = wd0 + q_off;
                    const uint8_t* b1 = wd1 + q_off;
                    const float2 dm0 = __half22float2(*(const __half2*)b0);
                    const float2 dm1 = __half22float2(*(const __half2*)b1);
                    const uint32_t qh0 = *(const uint32_t*)(b0 + 4);
                    const uint32_t qh1 = *(const uint32_t*)(b1 + 4);
                    const uint32_t v0  = ((const uint32_t*)(b0 + 8))[t4];
                    const uint32_t v1  = ((const uint32_t*)(b1 + 8))[t4];
                    const uint32_t h0l = (((qh0 >> (4 * t4)) & 0xFu) * 0x02040810u) & 0x10101010u;
                    const uint32_t h1l = (((qh1 >> (4 * t4)) & 0xFu) * 0x02040810u) & 0x10101010u;
                    const uint32_t h0h = (((qh0 >> (16 + 4 * t4)) & 0xFu) * 0x02040810u) & 0x10101010u;
                    const uint32_t h1h = (((qh1 >> (16 + 4 * t4)) & 0xFu) * 0x02040810u) & 0x10101010u;
                    const uint32_t a0 = (v0 & 0x0F0F0F0Fu) | h0l;
                    const uint32_t a1 = (v1 & 0x0F0F0F0Fu) | h1l;
                    const uint32_t a2 = ((v0 >> 4) & 0x0F0F0F0Fu) | h0h;
                    const uint32_t a3 = ((v1 >> 4) & 0x0F0F0F0Fu) | h1h;
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        if (nt >= n_tiles) break;
                        const int bt = nt * 8 + grp;
                        const int te = nt * 8 + t4 * 2;
                        const int to = te + 1;
                        const float2 dse = s_ds[te][q], dso = s_ds[to][q];
                        int32_t d0, d1, d2, d3;
                        fc_mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, s_q[bt][q][t4], s_q[bt][q][t4 + 4]);
                        acc[nt][0] += dm0.x * dse.x * (float)d0 + dm0.y * dse.y;
                        acc[nt][1] += dm0.x * dso.x * (float)d1 + dm0.y * dso.y;
                        acc[nt][2] += dm1.x * dse.x * (float)d2 + dm1.y * dse.y;
                        acc[nt][3] += dm1.x * dso.x * (float)d3 + dm1.y * dso.y;
                    }
                }
            } else if constexpr (DTYPE == FC_TYPE_Q8_0) {
                for (int q = 0; q < q_lim; ++q) {
                    const size_t q_off = (size_t)(sb * 8 + q) * 34;
                    const uint8_t* b0 = wd0 + q_off;
                    const uint8_t* b1 = wd1 + q_off;
                    const float d_f0 = fc_load_f16_unaligned(b0);
                    const float d_f1 = fc_load_f16_unaligned(b1);
                    const uint32_t a0 = fc_load_u32_a2(b0 + 2 + t4 * 4);
                    const uint32_t a1 = fc_load_u32_a2(b1 + 2 + t4 * 4);
                    const uint32_t a2 = fc_load_u32_a2(b0 + 2 + (t4 + 4) * 4);
                    const uint32_t a3 = fc_load_u32_a2(b1 + 2 + (t4 + 4) * 4);
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        if (nt >= n_tiles) break;
                        const int bt = nt * 8 + grp;
                        const int te = nt * 8 + t4 * 2;
                        const int to = te + 1;
                        const float2 dse = s_ds[te][q], dso = s_ds[to][q];
                        int32_t d0, d1, d2, d3;
                        fc_mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, s_q[bt][q][t4], s_q[bt][q][t4 + 4]);
                        acc[nt][0] += d_f0 * dse.x * (float)d0;
                        acc[nt][1] += d_f0 * dso.x * (float)d1;
                        acc[nt][2] += d_f1 * dse.x * (float)d2;
                        acc[nt][3] += d_f1 * dso.x * (float)d3;
                    }
                }
            } else if constexpr (DTYPE == FC_TYPE_Q5_K) {
                const uint8_t* b0 = wd0 + sb * 176;
                const uint8_t* b1 = wd1 + sb * 176;
                const float2 dm0 = __half22float2(*(const __half2*)b0);
                const float2 dm1 = __half22float2(*(const __half2*)b1);
                const uint32_t* qh0 = (const uint32_t*)(b0 + 16);
                const uint32_t* qh1 = (const uint32_t*)(b1 + 16);
                const uint32_t h0_lo = qh0[t4], h0_hi = qh0[t4 + 4];
                const uint32_t h1_lo = qh1[t4], h1_hi = qh1[t4 + 4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint8_t s0a, m0a, s0b, m0b, s1a, m1a, s1b, m1b;
                    fc_get_scale_min_k4(2*c,   b0 + 4, s0a, m0a); fc_get_scale_min_k4(2*c+1, b0 + 4, s0b, m0b);
                    fc_get_scale_min_k4(2*c,   b1 + 4, s1a, m1a); fc_get_scale_min_k4(2*c+1, b1 + 4, s1b, m1b);
                    const uint32_t* p0q = (const uint32_t*)(b0 + 48 + c * 32);
                    const uint32_t* p1q = (const uint32_t*)(b1 + 48 + c * 32);
                    const uint32_t v0_l = p0q[t4], v0_h = p0q[t4 + 4];
                    const uint32_t v1_l = p1q[t4], v1_h = p1q[t4 + 4];
                    const int sh0 = 2*c, sh1 = 2*c + 1;
                    const uint32_t a0  = (v0_l & 0x0F0F0F0Fu) | (((h0_lo >> sh0) & 0x01010101u) << 4);
                    const uint32_t a1  = (v1_l & 0x0F0F0F0Fu) | (((h1_lo >> sh0) & 0x01010101u) << 4);
                    const uint32_t a2  = (v0_h & 0x0F0F0F0Fu) | (((h0_hi >> sh0) & 0x01010101u) << 4);
                    const uint32_t a3  = (v1_h & 0x0F0F0F0Fu) | (((h1_hi >> sh0) & 0x01010101u) << 4);
                    const uint32_t b0a = ((v0_l >> 4) & 0x0F0F0F0Fu) | (((h0_lo >> sh1) & 0x01010101u) << 4);
                    const uint32_t b1a = ((v1_l >> 4) & 0x0F0F0F0Fu) | (((h1_lo >> sh1) & 0x01010101u) << 4);
                    const uint32_t b2a = ((v0_h >> 4) & 0x0F0F0F0Fu) | (((h0_hi >> sh1) & 0x01010101u) << 4);
                    const uint32_t b3a = ((v1_h >> 4) & 0x0F0F0F0Fu) | (((h1_hi >> sh1) & 0x01010101u) << 4);

                    const float fs0a = dm0.x * (float)s0a, fm0a = dm0.y * (float)m0a;
                    const float fs1a = dm1.x * (float)s1a, fm1a = dm1.y * (float)m1a;
                    const float fs0b = dm0.x * (float)s0b, fm0b = dm0.y * (float)m0b;
                    const float fs1b = dm1.x * (float)s1b, fm1b = dm1.y * (float)m1b;

#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        if (nt >= n_tiles) break;
                        const int bt = nt * 8 + grp;
                        const int te = nt * 8 + t4 * 2;
                        const int to = te + 1;
                        int32_t d0, d1, d2, d3;
                        const float2 dse = s_ds[te][2*c], dso = s_ds[to][2*c];
                        fc_mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, s_q[bt][2*c][t4], s_q[bt][2*c][t4+4]);
                        acc[nt][0] += fs0a * dse.x * (float)d0 - fm0a * dse.y;
                        acc[nt][1] += fs0a * dso.x * (float)d1 - fm0a * dso.y;
                        acc[nt][2] += fs1a * dse.x * (float)d2 - fm1a * dse.y;
                        acc[nt][3] += fs1a * dso.x * (float)d3 - fm1a * dso.y;

                        const float2 dse2 = s_ds[te][2*c+1], dso2 = s_ds[to][2*c+1];
                        fc_mma_s8_m16n8k32(d0, d1, d2, d3, b0a, b1a, b2a, b3a, s_q[bt][2*c+1][t4], s_q[bt][2*c+1][t4+4]);
                        acc[nt][0] += fs0b * dse2.x * (float)d0 - fm0b * dse2.y;
                        acc[nt][1] += fs0b * dso2.x * (float)d1 - fm0b * dso2.y;
                        acc[nt][2] += fs1b * dse2.x * (float)d2 - fm1b * dse2.y;
                        acc[nt][3] += fs1b * dso2.x * (float)d3 - fm1b * dso2.y;
                    }
                }
            } else { // FC_TYPE_Q6_K (210B/sb -> 2-byte aligned!)
                const uint8_t* b0 = wd0 + sb * 210;
                const uint8_t* b1 = wd1 + sb * 210;
                const float d_f0 = __half2float(*(const __half*)(b0 + 208));
                const float d_f1 = __half2float(*(const __half*)(b1 + 208));
                const int8_t* sc0 = (const int8_t*)(b0 + 192);
                const int8_t* sc1 = (const int8_t*)(b1 + 192);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t* ql0_lo = b0 + h * 64;
                    const uint8_t* ql1_lo = b1 + h * 64;
                    const uint8_t* qh0_p  = b0 + 128 + h * 32;
                    const uint8_t* qh1_p  = b1 + 128 + h * 32;
                    const uint32_t h0_a = fc_load_u32_a2(qh0_p + t4 * 4), h0_b = fc_load_u32_a2(qh0_p + (t4 + 4) * 4);
                    const uint32_t h1_a = fc_load_u32_a2(qh1_p + t4 * 4), h1_b = fc_load_u32_a2(qh1_p + (t4 + 4) * 4);
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int sub_q8 = h * 4 + g;
                        const int ql_b = (g & 1) ? 32 : 0;
                        const int ql_sh = (g >= 2) ? 4 : 0;
                        const int qh_sh = 2 * g;
                        const uint32_t l0_a = fc_load_u32_a2(ql0_lo + ql_b + t4 * 4), l0_b = fc_load_u32_a2(ql0_lo + ql_b + (t4 + 4) * 4);
                        const uint32_t l1_a = fc_load_u32_a2(ql1_lo + ql_b + t4 * 4), l1_b = fc_load_u32_a2(ql1_lo + ql_b + (t4 + 4) * 4);
                        auto unpack_q6 = [&](uint32_t l, uint32_t hh) -> uint32_t {
                            uint32_t q6 = ((l >> ql_sh) & 0x0F0F0F0Fu) | (((hh >> qh_sh) & 0x03030303u) << 4);
                            uint32_t neg = (~q6) & 0x20202020u;
                            return (q6 & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2);
                        };
                        const uint32_t a0 = unpack_q6(l0_a, h0_a);
                        const uint32_t a1 = unpack_q6(l1_a, h1_a);
                        const uint32_t a2 = unpack_q6(l0_b, h0_b);
                        const uint32_t a3 = unpack_q6(l1_b, h1_b);

                        const float fs0_a = d_f0 * (float)sc0[sub_q8 * 2 + 0];
                        const float fs1_a = d_f1 * (float)sc1[sub_q8 * 2 + 0];
                        const float fs0_b = d_f0 * (float)sc0[sub_q8 * 2 + 1];
                        const float fs1_b = d_f1 * (float)sc1[sub_q8 * 2 + 1];

#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            if (nt >= n_tiles) break;
                            const int bt = nt * 8 + grp;
                            const int te = nt * 8 + t4 * 2;
                            const int to = te + 1;
                            const float2 dse = s_ds[te][sub_q8], dso = s_ds[to][sub_q8];
                            int32_t d0, d1, d2, d3;
                            fc_mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, 0u, 0u, s_q[bt][sub_q8][t4], 0u);
                            acc[nt][0] += fs0_a * dse.x * (float)d0;
                            acc[nt][1] += fs0_a * dso.x * (float)d1;
                            acc[nt][2] += fs1_a * dse.x * (float)d2;
                            acc[nt][3] += fs1_a * dso.x * (float)d3;

                            fc_mma_s8_m16n8k32(d0, d1, d2, d3, 0u, 0u, a2, a3, 0u, s_q[bt][sub_q8][t4 + 4]);
                            acc[nt][0] += fs0_b * dse.x * (float)d0;
                            acc[nt][1] += fs0_b * dso.x * (float)d1;
                            acc[nt][2] += fs1_b * dse.x * (float)d2;
                            acc[nt][3] += fs1_b * dso.x * (float)d3;
                        }
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            if (nt >= n_tiles) break;
            const int te = nt * 8 + t4 * 2;
            const int to = te + 1;
            if (te < n_t) {
                parts[(size_t)(off + p0 + te) * N + r0] = s_wt[te] * acc[nt][0];
                parts[(size_t)(off + p0 + te) * N + r1] = s_wt[te] * acc[nt][2];
            }
            if (to < n_t) {
                parts[(size_t)(off + p0 + to) * N + r0] = s_wt[to] * acc[nt][1];
                parts[(size_t)(off + p0 + to) * N + r1] = s_wt[to] * acc[nt][3];
            }
        }
        __syncthreads();
    }
}

// Each output has one writer. CSR order can vary, but router order is fixed.
static __global__ void k_pf_sum_routes(
    const float* __restrict__ parts, const int32_t* __restrict__ route_pos,
    float* __restrict__ out, int N, int top_k
) {
    const int tok = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    float sum = 0.0f;
    for (int rank = 0; rank < top_k; ++rank) {
        const int p = route_pos[tok * top_k + rank];
        if (p >= 0) sum += parts[(size_t)p * N + col];
    }
    out[(size_t)tok * N + col] = sum;
}

static inline int fc_pf_mma_down(
    const void* W_down, size_t drb, int down_type, const FcPrefillWs& ws,
    float* out, int M, int top_k, int N, int inter, cudaStream_t s
) {
    dim3 g_dn = dim3(N / 64, 512);
    if (down_type == FC_TYPE_Q5_K) {
        k_pf_moe_dn_mma<FC_TYPE_Q5_K><<<g_dn, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_down, drb, ws.qh_sorted,
            ws.exp_cnt, ws.exp_off, ws.sorted_wt, ws.h_sorted, N, inter
        );
    } else if (down_type == FC_TYPE_Q6_K) {
        k_pf_moe_dn_mma<FC_TYPE_Q6_K><<<g_dn, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_down, drb, ws.qh_sorted,
            ws.exp_cnt, ws.exp_off, ws.sorted_wt, ws.h_sorted, N, inter
        );
    } else if (down_type == FC_TYPE_Q5_1) {
        k_pf_moe_dn_mma<FC_TYPE_Q5_1><<<g_dn, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_down, drb, ws.qh_sorted,
            ws.exp_cnt, ws.exp_off, ws.sorted_wt, ws.h_sorted, N, inter
        );
    } else if (down_type == FC_TYPE_Q8_0) {
        k_pf_moe_dn_mma<FC_TYPE_Q8_0><<<g_dn, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_down, drb, ws.qh_sorted,
            ws.exp_cnt, ws.exp_off, ws.sorted_wt, ws.h_sorted, N, inter
        );
    } else {
        return -3;
    }
    k_pf_sum_routes<<<dim3((N + 255) / 256, M), 256, 0, s>>>(
        ws.h_sorted, ws.route_pos, out, N, top_k);
    return (int)cudaGetLastError();
}
#endif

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
#if defined(FC_STRIX_HALO)
#include "../hip/prefill_strix.cuh"
#endif

template <int AXIS = 0>
static inline dim3 pf_gfx12_safe_grid_axis(dim3 g, dim3 b) {
    unsigned long long blk = (unsigned long long)b.x * b.y * b.z;
    unsigned long long tot = (unsigned long long)g.x * g.y * g.z * blk;
    if (tot >= 64000ULL && blk > 0ULL) {
        unsigned long long rem = tot & 65535ULL;
        if (rem == 0ULL || rem >= (65536ULL - 4ULL * blk)) {
            if constexpr (AXIS == 0) g.x += 1;
            else                     g.y += 1;
        }
    }
    return g;
}
static inline dim3 pf_gfx12_safe_grid(dim3 g, dim3 b)   { return pf_gfx12_safe_grid_axis<0>(g, b); }
static inline dim3 pf_gfx12_safe_grid_y(dim3 g, dim3 b) { return pf_gfx12_safe_grid_axis<1>(g, b); }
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
#if defined(FC_STRIX_HALO)
    if (ggml_type == FC_TYPE_Q6_K && M >= 16 && N == 12288 && K == 2048) {
        return fc_strix_q6_gemm(dev, W, x, y, M, N, K, s);
    }
#endif
    if (ggml_type == FC_TYPE_BF16 && (K & 15) == 0) {
        if (N <= 512 || M <= 16) {
            dim3 g_sn = pf_gfx12_safe_grid(dim3((N + 15) / 16, (M + 15) / 16), dim3(32, 4));
            k_hip_wmma_dense_bf16_smalln<<<g_sn, dim3(32, 4), 0, s>>>(
                (const uint16_t*)W, x, y, M, N, K
            );
        } else {
            k_hip_wmma_dense_bf16<<<dim3((M + 63) / 64, (N + 63) / 64), dim3(32, 4), 0, s>>>(
                (const uint16_t*)W, x, y, M, N, K
            );
        }
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_Q8_0 && (K & 31) == 0) {
        const int nb_k = K >> 5;
        FcBlockQ8_1* qx = ensure_pf_qx(dev, (size_t)M * nb_k);
#if defined(FC_STRIX_HALO)
        if (M >= 32 && N >= 64 && (K & 127) == 0 && ((uintptr_t)x & 15) == 0) {
            return fc_strix_q8_gemm(W, x, y, qx, M, N, nb_k, s);
        }
#endif
        k_pf_quantize_q8_1<<<dim3((nb_k + 3) / 4, M), dim3(32, 4), 0, s>>>(x, qx, nb_k);
        if (N <= 512 || M <= 16) {
            dim3 g_sn = pf_gfx12_safe_grid(dim3((N + 15) / 16, (M + 15) / 16), dim3(32, 4));
            k_hip_wmma_dense_q8_0_smalln<<<g_sn, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W, qx, y, M, N, K
            );
        } else {
            k_hip_wmma_dense_q8_0<<<dim3((M + 63) / 64, (N + 63) / 64), dim3(32, 4), 0, s>>>(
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
    const size_t w_elems = (size_t)N * (size_t)K;
    const size_t x_elems = (size_t)M * (size_t)K;
    FcPrefillWs& ws = ensure_pf_ws(dev, (ggml_type == FC_TYPE_F16) ? 0 : w_elems, x_elems, 0);

    const __half* w_ptr = ws.w_f16;
    if (ggml_type == FC_TYPE_F16) {
        w_ptr = (const __half*)W;
    } else if (ggml_type == FC_TYPE_Q5_1) {
        size_t nb = w_elems >> 5;
        k_pf_dequant_q5_1_f16<<<(unsigned)((nb + 3) / 4), dim3(32, 4), 0, s>>>((const uint8_t*)W, ws.w_f16, nb);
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
    } else {
        return -1;
    }

    k_pf_f32_to_f16<<<(unsigned)((x_elems + 1023) / 1024), 256, 0, s>>>(x, ws.x_f16, x_elems);

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    // Zero-Tensile native GFX11/GFX12 FP16 WMMA GEMM (runs on pure ROCm 10.2 with no hipblaslt/rocblas .dat dependency!)
    if (M >= 32 && N >= 64 && K >= 16) {
        k_hip_wmma_dense_f16_64x64<<<dim3((M + 63) / 64, (N + 63) / 64), dim3(32, 4), 0, s>>>(
            w_ptr, ws.x_f16, y, M, N, K
        );
    } else if (K >= 16) {
        k_hip_wmma_dense_f16<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(32, 4), 0, s>>>(
            w_ptr, ws.x_f16, y, M, N, K
        );
    } else {
        k_hip_gemm_f16_generic<<<dim3((N + 3) / 4, M), dim3(32, 4), 0, s>>>(
            w_ptr, ws.x_f16, y, M, N, K
        );
    }
    return (int)cudaGetLastError();
#else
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
#endif
}

int fc_blas_hc_up_pre_mix(
    const void* W_up, int up_type,
    const float* lo, const float* xn, float* mixed,
    int M, int embd, int hc, int lr, void* stream
) {
    int dev = 0; cudaGetDevice(&dev);
#if defined(FC_STRIX_HALO)
    if (M >= 32 && embd == 2048 && hc == 4 && lr == 256 && up_type == FC_TYPE_Q8_0 &&
        ((uintptr_t)lo & 15) == 0) {
        auto* pack = reinterpret_cast<uint32_t*>(ensure_pf_qx(dev, (size_t)M * 8));
        if (!pack) return (int)hipErrorOutOfMemory;
        const dim3 block(32, 4);
        const auto s = (cudaStream_t)stream;
        k_strix_pack_q8<<<dim3(2, (M + 3) / 4), block, 0, s>>>((const float4*)lo, pack, M, 8);
        k_strix_gemm_q8<false, true><<<dim3(64, (M + 31) / 32), block, 0, s>>>(
            (const uint8_t*)W_up, pack, mixed, M, hc * embd, 8, xn);
        return (int)cudaGetLastError();
    }
#endif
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
    FcPrefillWs& ws = ensure_pf_moe(dev, M + 2, top_k, inter, K, s, N);
    if (!ws.moe_allocated()) return (int)cudaErrorMemoryAllocation;

    const int nb_k = K >> 5;
    if (!(gate_type == FC_TYPE_BF16 && up_type == FC_TYPE_BF16)) {
        k_pf_quantize_q8_1<<<dim3((nb_k + 3) / 4, M), dim3(32, 4), 0, s>>>(cur_x, ws.qx_pf, nb_k);
    }
#if defined(FC_STRIX_HALO)
    const bool ordered = top_k == 8 && inter == 512 && N == 2048 &&
        (down_type == FC_TYPE_Q6_K || down_type == FC_TYPE_Q8_0 || down_type == FC_TYPE_Q5_K);
    // HIP never consumes xsum16_sorted. The allocation is aligned and
    // has 32 int16 elements per route, so reuse one int32 per route.
    auto* route_pos = ordered ? reinterpret_cast<int32_t*>(ws.xsum16_sorted) : nullptr;
    if (ordered) {
        // The HC projection's scratch is idle until this layer finishes.
        ensure_pf_ws(dev, 0, 0, (size_t)M * top_k * N);
        if (!ws.tmp_f32 || !route_pos) return (int)hipErrorOutOfMemory;
    }
    k_pf_moe_build_csr<<<1, 256, 0, s>>>(expert_ids, expert_wts, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, M, top_k, route_pos);
#else
    k_pf_moe_build_csr<<<1, 256, 0, s>>>(expert_ids, expert_wts, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, M, top_k, ws.route_pos);
#endif

    auto pf_rb = [](int dt, int dim) -> size_t {
        if (dt == FC_TYPE_BF16) return (size_t)dim * 2;
        if (dt == FC_TYPE_Q5_1) return (size_t)(dim / 32) * 24;
        if (dt == FC_TYPE_Q8_0) return (size_t)(dim / 32) * 34;
        if (dt == FC_TYPE_Q4_K) return (size_t)(dim / 256) * 144;
        if (dt == FC_TYPE_Q5_K) return (size_t)(dim / 256) * 176;
        return (size_t)(dim / 256) * 210;
    };
    const size_t grb = pf_rb(gate_type, K);
    const size_t urb = pf_rb(up_type, K);
    const int total_pairs = M * top_k;
    const int nb_i = inter >> 5;
    const size_t drb = pf_rb(down_type, inter);
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#if defined(FC_STRIX_HALO)
    if (M >= 32 && K == 2048 && inter == 512 && gate_type == up_type &&
        (gate_type == FC_TYPE_Q4_K || gate_type == FC_TYPE_Q5_K || gate_type == FC_TYPE_Q8_0)) {
        if (gate_type == FC_TYPE_Q4_K) fc_strix_expert_pair<FC_TYPE_Q4_K>(W_gate, W_up, ws, s);
        if (gate_type == FC_TYPE_Q5_K) fc_strix_expert_pair<FC_TYPE_Q5_K>(W_gate, W_up, ws, s);
        if (gate_type == FC_TYPE_Q8_0) fc_strix_expert_pair<FC_TYPE_Q8_0>(W_gate, W_up, ws, s);
    } else
#endif
    if (gate_type == FC_TYPE_BF16 && up_type == FC_TYPE_BF16 && K == 2048 && (inter & 1) == 0) {
        k_hip_pf_moe_gu_bf16_splitk2<<<pf_gfx12_safe_grid(dim3(512, inter / 2), dim3(32, 4)), dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const float4*)cur_x,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter
        );
    } else {
        dim3 g_gu = pf_gfx12_safe_grid_y(dim3(inter / 64, 512), dim3(32, 4));
        if (gate_type == FC_TYPE_Q4_K) {
            k_hip_moe_wmma_proj<FC_TYPE_Q4_K, false><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_gate, grb, ws.qx_pf, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else if (gate_type == FC_TYPE_Q5_K) {
            k_hip_moe_wmma_proj<FC_TYPE_Q5_K, false><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_gate, grb, ws.qx_pf, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else if (gate_type == FC_TYPE_Q8_0) {
            k_hip_moe_wmma_proj<FC_TYPE_Q8_0, false><<<g_gu, dim3(32, 4), 0, s>>>(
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
        } else if (up_type == FC_TYPE_Q8_0) {
            k_hip_moe_wmma_proj<FC_TYPE_Q8_0, true><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_up, urb, ws.qx_pf, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else { return -2; }
    }
    const bool hip_dn_0lds = (inter == 512 && (N & 15) == 0 && down_type == FC_TYPE_BF16);
    if (!hip_dn_0lds) {
        k_pf_quantize_q8_1<<<dim3((nb_i + 3) / 4, total_pairs), dim3(32, 4), 0, s>>>(
            ws.h_sorted, ws.qh_sorted, nb_i
        );
    }
#if defined(FC_STRIX_HALO)
    if (!ordered)
#endif
    {
        cudaMemsetAsync(block_out_tmp, 0, (size_t)M * N * sizeof(float), s);
    }
    if (hip_dn_0lds && down_type == FC_TYPE_Q8_0) {
        k_hip_pf_moe_dn_512_q8_0_0lds<<<pf_gfx12_safe_grid_y(dim3(N / 16, 512), dim3(32, 4)), dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_down, drb, ws.h_sorted,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N
        );
    } else if (hip_dn_0lds && down_type == FC_TYPE_BF16) {
        k_hip_pf_moe_dn_512_bf16_0lds<<<pf_gfx12_safe_grid_y(dim3(N / 16, 512), dim3(32, 4)), dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_down, drb, ws.h_sorted,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N
        );
#if defined(FC_STRIX_HALO)
    } else if (ordered) {
        if (down_type == FC_TYPE_Q6_K) {
            fc_strix_down<FC_TYPE_Q6_K>(W_down, ws, s);
        } else if (down_type == FC_TYPE_Q5_K) {
            fc_strix_down<FC_TYPE_Q5_K>(W_down, ws, s);
        } else {
            fc_strix_down<FC_TYPE_Q8_0>(W_down, ws, s);
        }
        k_strix_sum_routes<<<dim3(N / 256, M), 256, 0, s>>>(ws.tmp_f32, route_pos, block_out_tmp, N);
#endif
    } else {
        dim3 g_dn = pf_gfx12_safe_grid_y(dim3(N / 64, 512), dim3(32, 4));
        if (down_type == FC_TYPE_Q5_K) {
            k_hip_moe_wmma_dn<FC_TYPE_Q5_K><<<g_dn, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_down, drb, ws.qh_sorted,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N, inter
            );
        } else if (down_type == FC_TYPE_Q6_K) {
            k_hip_moe_wmma_dn<FC_TYPE_Q6_K><<<g_dn, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_down, drb, ws.qh_sorted,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N, inter
            );
        } else if (down_type == FC_TYPE_Q5_1) {
            k_hip_moe_wmma_dn<FC_TYPE_Q5_1><<<g_dn, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_down, drb, ws.qh_sorted,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N, inter
            );
        } else if (down_type == FC_TYPE_Q8_0) {
            k_hip_moe_wmma_dn<FC_TYPE_Q8_0><<<g_dn, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_down, drb, ws.qh_sorted,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N, inter
            );
        } else {
            return -3;
        }
    }
#else
    if ((inter & 63) == 0 && (N & 63) == 0 && (K & 255) == 0 && ((inter & 255) == 0 || down_type == FC_TYPE_Q5_1 || down_type == FC_TYPE_Q8_0)) {
        dim3 g_gu = dim3(inter / 64, 512);
        if (gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K) {
            k_pf_moe_gu_mma<FC_TYPE_Q4_K><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, ws.qx_pf,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else if (gate_type == FC_TYPE_Q5_K && up_type == FC_TYPE_Q5_K) {
            k_pf_moe_gu_mma<FC_TYPE_Q5_K><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, ws.qx_pf,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else if (gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0) {
            k_pf_moe_gu_mma<FC_TYPE_Q8_0><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, ws.qx_pf,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else {
            return -2;
        }
        k_pf_quantize_q8_1<<<dim3((nb_i + 3) / 4, total_pairs), dim3(32, 4), 0, s>>>(
            ws.h_sorted, ws.qh_sorted, nb_i
        );
        const int rc = fc_pf_mma_down(W_down, drb, down_type, ws, block_out_tmp, M, top_k, N, inter, s);
        if (rc != 0) return rc;
    } else {
    dim3 g_gu((inter + 3) / 4, 512);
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
    dim3 g_dn((N + 3) / 4, 512);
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


__global__ void k_pf_add_cold_vec(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

int fc_moe_prefill_hot_only(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const void* W_down, int down_type,
    const float* cur_x, const void* qx_in,
    const int32_t* hot_ids, const float* expert_wts,
    float* block_out_tmp,
    int M, int top_k, int N, int inter, int K,
    void* stream
) {
    int dev = 0; cudaGetDevice(&dev);
    cudaStream_t s = (cudaStream_t)stream;
    FcPrefillWs& ws = ensure_pf_moe(dev, M + 2, top_k, inter, K, s, N);
    if (!ws.moe_allocated()) return (int)cudaErrorMemoryAllocation;

    const FcBlockQ8_1* qx_use = (const FcBlockQ8_1*)qx_in;
    if (qx_use == nullptr) {
        const int nb_k = K >> 5;
        k_pf_quantize_q8_1<<<dim3((nb_k + 3) / 4, M), dim3(32, 4), 0, s>>>(cur_x, ws.qx_pf, nb_k);
        qx_use = ws.qx_pf;
    }
    k_pf_moe_build_csr<<<1, 256, 0, s>>>(hot_ids, expert_wts, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, M, top_k, ws.route_pos);

    auto pf_rb = [](int dt, int dim) -> size_t {
        if (dt == FC_TYPE_BF16) return (size_t)dim * 2;
        if (dt == FC_TYPE_Q5_1) return (size_t)(dim / 32) * 24;
        if (dt == FC_TYPE_Q8_0) return (size_t)(dim / 32) * 34;
        if (dt == FC_TYPE_Q4_K) return (size_t)(dim / 256) * 144;
        if (dt == FC_TYPE_Q5_K) return (size_t)(dim / 256) * 176;
        return (size_t)(dim / 256) * 210;
    };
    const size_t grb = pf_rb(gate_type, K);
    const size_t urb = pf_rb(up_type, K);
    const int total_pairs = M * top_k;
    const int nb_i = inter >> 5;
    const size_t drb = pf_rb(down_type, inter);

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    if (gate_type == FC_TYPE_BF16 && up_type == FC_TYPE_BF16 && K == 2048 && (inter & 1) == 0) {
        k_hip_pf_moe_gu_bf16_splitk2<<<pf_gfx12_safe_grid(dim3(512, inter / 2), dim3(32, 4)), dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const float4*)cur_x,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter
        );
    } else if ((inter & 63) == 0 && (K & 31) == 0) {
        dim3 g_gu = pf_gfx12_safe_grid_y(dim3(inter / 64, 512), dim3(32, 4));
        if (gate_type == FC_TYPE_Q4_K) {
            k_hip_moe_wmma_proj<FC_TYPE_Q4_K, false><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_gate, grb, qx_use, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else if (gate_type == FC_TYPE_Q5_K) {
            k_hip_moe_wmma_proj<FC_TYPE_Q5_K, false><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_gate, grb, qx_use, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else if (gate_type == FC_TYPE_Q8_0) {
            k_hip_moe_wmma_proj<FC_TYPE_Q8_0, false><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_gate, grb, qx_use, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else { return -2; }
        if (up_type == FC_TYPE_Q4_K) {
            k_hip_moe_wmma_proj<FC_TYPE_Q4_K, true><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_up, urb, qx_use, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else if (up_type == FC_TYPE_Q5_K) {
            k_hip_moe_wmma_proj<FC_TYPE_Q5_K, true><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_up, urb, qx_use, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else if (up_type == FC_TYPE_Q8_0) {
            k_hip_moe_wmma_proj<FC_TYPE_Q8_0, true><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_up, urb, qx_use, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else { return -2; }
    } else {
        return -2;
    }
    {
        const bool hip_dn_0lds = (inter == 512 && (N & 15) == 0 && down_type == FC_TYPE_BF16);
        if (!hip_dn_0lds) {
            k_pf_quantize_q8_1<<<dim3((nb_i + 3) / 4, total_pairs), dim3(32, 4), 0, s>>>(
                ws.h_sorted, ws.qh_sorted, nb_i
            );
        }
        cudaMemsetAsync(block_out_tmp, 0, (size_t)M * N * sizeof(float), s);
        if (hip_dn_0lds) {
            k_hip_pf_moe_dn_512_bf16_0lds<<<pf_gfx12_safe_grid_y(dim3(N / 16, 512), dim3(32, 4)), dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_down, drb, ws.h_sorted,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N
            );
        } else {
            dim3 g_dn = pf_gfx12_safe_grid_y(dim3(N / 64, 512), dim3(32, 4));
            if (down_type == FC_TYPE_Q5_K) {
                k_hip_moe_wmma_dn<FC_TYPE_Q5_K><<<g_dn, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_down, drb, ws.qh_sorted,
                    ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N, inter
                );
            } else if (down_type == FC_TYPE_Q6_K) {
                k_hip_moe_wmma_dn<FC_TYPE_Q6_K><<<g_dn, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_down, drb, ws.qh_sorted,
                    ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N, inter
                );
            } else if (down_type == FC_TYPE_Q5_1) {
                k_hip_moe_wmma_dn<FC_TYPE_Q5_1><<<g_dn, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_down, drb, ws.qh_sorted,
                    ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N, inter
                );
            } else if (down_type == FC_TYPE_Q8_0) {
                k_hip_moe_wmma_dn<FC_TYPE_Q8_0><<<g_dn, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_down, drb, ws.qh_sorted,
                    ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, block_out_tmp, N, inter
                );
            } else {
                return -3;
            }
        }
        return (int)cudaGetLastError();
    }
#else
    if ((inter & 63) == 0 && (N & 63) == 0 && (K & 255) == 0 && ((inter & 255) == 0 || down_type == FC_TYPE_Q5_1 || down_type == FC_TYPE_Q8_0)) {
        dim3 g_gu = dim3(inter / 64, 512);
        if (gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K) {
            k_pf_moe_gu_mma<FC_TYPE_Q4_K><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx_use,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else if (gate_type == FC_TYPE_Q5_K && up_type == FC_TYPE_Q5_K) {
            k_pf_moe_gu_mma<FC_TYPE_Q5_K><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx_use,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else if (gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0) {
            k_pf_moe_gu_mma<FC_TYPE_Q8_0><<<g_gu, dim3(32, 4), 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx_use,
                ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
            );
        } else {
            return -2;
        }
        k_pf_quantize_q8_1<<<dim3((nb_i + 3) / 4, total_pairs), dim3(32, 4), 0, s>>>(
            ws.h_sorted, ws.qh_sorted, nb_i
        );
        return fc_pf_mma_down(W_down, drb, down_type, ws, block_out_tmp, M, top_k, N, inter, s);
    }
#endif
    dim3 g_gu((inter + 3) / 4, 512);
    if (gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K) {
        k_pf_moe_gu_grouped<FC_TYPE_Q4_K><<<g_gu, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx_use,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
        );
    } else if (gate_type == FC_TYPE_Q5_K && up_type == FC_TYPE_Q5_K) {
        k_pf_moe_gu_grouped<FC_TYPE_Q5_K><<<g_gu, dim3(32, 4), 0, s>>>(
            (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx_use,
            ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted, inter, K
        );
    } else {
        return -2;
    }

    k_pf_quantize_q8_1_xsum16<<<dim3((nb_i + 3) / 4, total_pairs), dim3(32, 4), 0, s>>>(
        ws.h_sorted, ws.qh_sorted, ws.xsum16_sorted, nb_i
    );

    cudaMemsetAsync(block_out_tmp, 0, (size_t)M * N * sizeof(float), s);
    dim3 g_dn((N + 3) / 4, 512);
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
    return (int)cudaGetLastError();
}

int fc_pf_add_cold_shexp_hc_combine_norm(
    float* block_out_tmp, const float* cold_out,
    const float* shexp_out, const float* shexp_gate_w, const float* cur_x,
    float* res_hc, const float* inject,
    const float* next_w_norm, float* next_xn,
    int M, int N, int hc, float eps,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    if (cold_out != nullptr) {
        int n = M * N;
        k_pf_add_cold_vec<<<(n + 255) / 256, 256, 0, s>>>(block_out_tmp, cold_out, n);
    }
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

extern "C" int fc_release_prefill_scratch(int dev) {
    if (dev < 0 || dev >= 8) return 0;
    FcPrefillWs& ws = g_pf_ws[dev];
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) return (int)e;
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    (void)hipDeviceSynchronize();
#else
    (void)cudaDeviceSynchronize();
#endif
#if defined(FC_STRIX_HALO)
    ++g_pf_generation[dev];
#endif
    if (ws.w_f16) { cudaFree(ws.w_f16); ws.w_f16 = nullptr; ws.w_f16_cap = 0; }
    if (ws.x_f16) { cudaFree(ws.x_f16); ws.x_f16 = nullptr; ws.x_f16_cap = 0; }
    if (ws.tmp_f32) { cudaFree(ws.tmp_f32); ws.tmp_f32 = nullptr; ws.tmp_f32_cap = 0; }
    if (ws.qx_dense) { cudaFree(ws.qx_dense); ws.qx_dense = nullptr; ws.qx_dense_cap = 0; }
    if (ws.exp_cnt) { cudaFree(ws.exp_cnt); ws.exp_cnt = nullptr; }
    if (ws.exp_off) { cudaFree(ws.exp_off); ws.exp_off = nullptr; }
    if (ws.sorted_tok) { cudaFree(ws.sorted_tok); ws.sorted_tok = nullptr; }
    if (ws.sorted_wt) { cudaFree(ws.sorted_wt); ws.sorted_wt = nullptr; }
    if (ws.qx_pf) { cudaFree(ws.qx_pf); ws.qx_pf = nullptr; }
    if (ws.h_sorted) { cudaFree(ws.h_sorted); ws.h_sorted = nullptr; }
    if (ws.qh_sorted) { cudaFree(ws.qh_sorted); ws.qh_sorted = nullptr; }
    if (ws.xsum16_sorted) { cudaFree(ws.xsum16_sorted); ws.xsum16_sorted = nullptr; }
    ws.route_pos = nullptr;
    ws.moe_max_m = 0;
    ws.moe_max_tk = 0;
    ws.moe_max_inter = 0;
    ws.moe_max_k = 0;
    return 0;
}

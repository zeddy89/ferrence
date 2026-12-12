#pragma once
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <stdint.h>
#include <stdlib.h>

// ======================== NATIVE BLACKWELL INT8 & FP8 DENSE PREFILL TC ========================
// Directly consumes Ferrence's raw FC_TYPE_ROW_I8 (lda=K+16, f32 scale at +K) and
// FC_TYPE_ROW_FP8 (lda=K+16, bf16 scale at +K) with ZERO weight dequantization and ZERO FP32->FP16 casts!
// O(1) contiguous scale cache eliminates strided 272B/2064B scale reads across all M tokens!

struct LtPlanEntry {
    int N, M, K, lda, dt_c; // dt_c: 0=F32, 1=BF16
    cublasLtMatmulAlgo_t algo;
    bool valid;
};

static constexpr int SCALE_HASH_CAP = 2048; // power of 2, holds 1000+ dense weight tensors with <25% load
struct ScaleHashEntry {
    const void*  w_ptr;
    const float* scales;
};

struct FcDenseTcWs {
    cublasLtHandle_t lt = nullptr;
    void*     lt_ws = nullptr;
    size_t    lt_ws_bytes = 0;
    uint8_t*  x_q8 = nullptr;     size_t x_q8_cap = 0;
    float*    x_scales = nullptr; size_t x_scales_cap = 0;
    uint16_t* tmp_bf16 = nullptr; size_t tmp_bf16_cap = 0;
    int32_t*  tmp_i32 = nullptr;  size_t tmp_i32_cap = 0;
    // Contiguous float scale bump arena (4M floats = 16 MB max, plenty for all dense layers!)
    float*    scale_arena = nullptr;
    size_t    scale_arena_cap = 0;
    size_t    scale_arena_used = 0;
    ScaleHashEntry scale_tab[SCALE_HASH_CAP];
    LtPlanEntry plans[64];
    int n_plans = 0;
};

static FcDenseTcWs g_dense_tc_ws[8];

static inline bool fc_fast_dense_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = getenv("FERRENCE_DISABLE_FAST_DENSE");
        cached = (e && e[0] == '1') ? 0 : 1;
    }
    return cached != 0;
}

static inline FcDenseTcWs& ensure_dense_tc_ws(int dev, size_t need_xq8, size_t need_m, size_t need_bf16, size_t need_i32) {
    FcDenseTcWs& ws = g_dense_tc_ws[dev];
    if (!ws.lt) {
        cudaSetDevice(dev);
        cublasLtCreate(&ws.lt);
        ws.lt_ws_bytes = 32ULL * 1024ULL * 1024ULL;
        cudaMalloc(&ws.lt_ws, ws.lt_ws_bytes);
        ws.scale_arena_cap = 4ULL * 1024ULL * 1024ULL; // 16 MB -> holds >1000 tensors
        cudaMalloc(&ws.scale_arena, ws.scale_arena_cap * sizeof(float));
        ws.scale_arena_used = 0;
        for (int i = 0; i < SCALE_HASH_CAP; ++i) { ws.scale_tab[i].w_ptr = nullptr; ws.scale_tab[i].scales = nullptr; }
        ws.n_plans = 0;
    }
    if (need_xq8 > ws.x_q8_cap) {
        cudaSetDevice(dev);
        if (ws.x_q8) cudaFree(ws.x_q8);
        size_t cap = need_xq8 < (1024ULL * 8192ULL) ? (1024ULL * 8192ULL) : need_xq8;
        cudaMalloc(&ws.x_q8, cap);
        ws.x_q8_cap = cap;
    }
    if (need_m > ws.x_scales_cap) {
        cudaSetDevice(dev);
        if (ws.x_scales) cudaFree(ws.x_scales);
        size_t cap = need_m < 4096ULL ? 4096ULL : need_m;
        cudaMalloc(&ws.x_scales, cap * sizeof(float));
        ws.x_scales_cap = cap;
    }
    if (need_bf16 > ws.tmp_bf16_cap) {
        cudaSetDevice(dev);
        if (ws.tmp_bf16) cudaFree(ws.tmp_bf16);
        size_t cap = need_bf16 < (1024ULL * 8192ULL) ? (1024ULL * 8192ULL) : need_bf16;
        cudaMalloc(&ws.tmp_bf16, cap * sizeof(uint16_t));
        ws.tmp_bf16_cap = cap;
    }
    if (need_i32 > ws.tmp_i32_cap) {
        cudaSetDevice(dev);
        if (ws.tmp_i32) cudaFree(ws.tmp_i32);
        size_t cap = need_i32 < (1024ULL * 6144ULL) ? (1024ULL * 6144ULL) : need_i32;
        cudaMalloc(&ws.tmp_i32, cap * sizeof(int32_t));
        ws.tmp_i32_cap = cap;
    }
    return ws;
}

// One-time scale extractors (runs ONCE per weight tensor for the lifetime of the process!)
static __global__ void k_extract_row_i8_scales(const uint8_t* __restrict__ W, float* __restrict__ dst, int N, int K) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < N) {
        dst[r] = *(const float*)(W + (size_t)r * ((size_t)K + 16) + K);
    }
}

static __global__ void k_extract_row_fp8_scales(const uint8_t* __restrict__ W, float* __restrict__ dst, int N, int K) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < N) {
        dst[r] = fc_bf16_bits_to_f32(*(const uint16_t*)(W + (size_t)r * ((size_t)K + 16) + K));
    }
}

static inline const float* get_or_extract_scales(
    FcDenseTcWs& ws, const void* w_ptr, int N, int K, bool is_fp8, cudaStream_t s
) {
    uint64_t h = (uint64_t)(uintptr_t)w_ptr;
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
    int idx = (int)(h & (SCALE_HASH_CAP - 1));
    for (int probe = 0; probe < SCALE_HASH_CAP; ++probe) {
        ScaleHashEntry& e = ws.scale_tab[idx];
        if (e.w_ptr == w_ptr) return e.scales;
        if (e.w_ptr == nullptr) {
            const size_t n_aligned = ((size_t)N + 3) & ~(size_t)3;
            if (ws.scale_arena_used + n_aligned <= ws.scale_arena_cap) {
                float* dst = ws.scale_arena + ws.scale_arena_used;
                ws.scale_arena_used += n_aligned;
                if (is_fp8) {
                    k_extract_row_fp8_scales<<<(N + 255) / 256, 256, 0, s>>>((const uint8_t*)w_ptr, dst, N, K);
                } else {
                    k_extract_row_i8_scales<<<(N + 255) / 256, 256, 0, s>>>((const uint8_t*)w_ptr, dst, N, K);
                }
                e.w_ptr = w_ptr;
                e.scales = dst;
                return dst;
            }
            return nullptr;
        }
        idx = (idx + 1) & (SCALE_HASH_CAP - 1);
    }
    return nullptr;
}

// ======================== 1. INT8 PER-ROW QUANTIZER + COALESCED RESCALE ========================

static __device__ __forceinline__ float fc_dt_f4_amax(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

static __device__ __forceinline__ uint32_t fc_dt_pack_i8x4(float4 v, float inv_s) {
    int q0 = __float2int_rn(v.x * inv_s); q0 = max(-127, min(127, q0));
    int q1 = __float2int_rn(v.y * inv_s); q1 = max(-127, min(127, q1));
    int q2 = __float2int_rn(v.z * inv_s); q2 = max(-127, min(127, q2));
    int q3 = __float2int_rn(v.w * inv_s); q3 = max(-127, min(127, q3));
    return ((uint32_t)(uint8_t)(int8_t)q0)
         | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
         | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
         | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
}

static __global__ void k_pf_quant_row_i8_k2048(
    const float* __restrict__ x,
    int8_t* __restrict__ q_out,
    float* __restrict__ scales_out
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float4* xp = reinterpret_cast<const float4*>(x + (size_t)row * 2048);
    const float4 v0 = xp[tid];
    const float4 v1 = xp[tid + 256];
    float amax = fmaxf(fc_dt_f4_amax(v0), fc_dt_f4_amax(v1));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = amax;
    __syncthreads();
    if (tid == 0) {
        float m0 = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
        float m1 = fmaxf(fmaxf(s_w[4], s_w[5]), fmaxf(s_w[6], s_w[7]));
        float rm = fmaxf(m0, m1);
        float sc = (rm > 1e-12f) ? (rm * (1.0f / 127.0f)) : 1.0f;
        s_w[0] = sc;
        scales_out[row] = sc;
    }
    __syncthreads();
    const float inv_s = 1.0f / s_w[0];
    uint32_t* qp = reinterpret_cast<uint32_t*>(q_out + (size_t)row * 2048);
    qp[tid]       = fc_dt_pack_i8x4(v0, inv_s);
    qp[tid + 256] = fc_dt_pack_i8x4(v1, inv_s);
}

static __global__ void k_pf_quant_row_i8_gen(
    const float* __restrict__ x,
    int8_t* __restrict__ q_out,
    float* __restrict__ scales_out,
    int K
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int k4 = K >> 2;
    const float4* xp = reinterpret_cast<const float4*>(x + (size_t)row * K);
    float amax = 0.0f;
    for (int i = tid; i < k4; i += 256) {
        amax = fmaxf(amax, fc_dt_f4_amax(xp[i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = amax;
    __syncthreads();
    if (tid == 0) {
        float m0 = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
        float m1 = fmaxf(fmaxf(s_w[4], s_w[5]), fmaxf(s_w[6], s_w[7]));
        float rm = fmaxf(m0, m1);
        float sc = (rm > 1e-12f) ? (rm * (1.0f / 127.0f)) : 1.0f;
        s_w[0] = sc;
        scales_out[row] = sc;
    }
    __syncthreads();
    const float inv_s = 1.0f / s_w[0];
    uint32_t* qp = reinterpret_cast<uint32_t*>(q_out + (size_t)row * K);
    for (int i = tid; i < k4; i += 256) {
        qp[i] = fc_dt_pack_i8x4(xp[i], inv_s);
    }
}

// 100% COALESCED float4 scale rescale (in-place when src_i32 == (const int32_t*)dst_f32!)
static __global__ void k_pf_i32_rescale(
    const int32_t* __restrict__ src_i32,
    float* __restrict__ dst_f32,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    int N
) {
    const int row = blockIdx.y;
    const int c4 = blockIdx.x * 256 + threadIdx.x;
    if (c4 * 4 >= N) return;
    const float xs = x_scales[row];
    const float4 ws = reinterpret_cast<const float4*>(w_scales)[c4];
    const int4 iv = reinterpret_cast<const int4*>(src_i32 + (size_t)row * N)[c4];
    reinterpret_cast<float4*>(dst_f32 + (size_t)row * N)[c4] = make_float4(
        (float)iv.x * ws.x * xs,
        (float)iv.y * ws.y * xs,
        (float)iv.z * ws.z * xs,
        (float)iv.w * ws.w * xs
    );
}

static __global__ void k_pf_i32_swiglu_rescale(
    const int32_t* __restrict__ g_i32,
    const int32_t* __restrict__ u_i32,
    float* __restrict__ out_f32,
    const float* __restrict__ g_scales,
    const float* __restrict__ u_scales,
    const float* __restrict__ x_scales,
    int N
) {
    const int row = blockIdx.y;
    const int c4 = blockIdx.x * 256 + threadIdx.x;
    if (c4 * 4 >= N) return;
    const float xs = x_scales[row];
    const float4 gs = reinterpret_cast<const float4*>(g_scales)[c4];
    const float4 us = reinterpret_cast<const float4*>(u_scales)[c4];
    const int4 gv = reinterpret_cast<const int4*>(g_i32 + (size_t)row * N)[c4];
    const int4 uv = reinterpret_cast<const int4*>(u_i32 + (size_t)row * N)[c4];
    reinterpret_cast<float4*>(out_f32 + (size_t)row * N)[c4] = make_float4(
        fc_silu((float)gv.x * gs.x * xs) * ((float)uv.x * us.x * xs),
        fc_silu((float)gv.y * gs.y * xs) * ((float)uv.y * us.y * xs),
        fc_silu((float)gv.z * gs.z * xs) * ((float)uv.z * us.z * xs),
        fc_silu((float)gv.w * gs.w * xs) * ((float)uv.w * us.w * xs)
    );
}

static inline int fc_dense_tc_row_i8_gemm(
    int dev, cublasHandle_t blas,
    const void* W, const float* x, float* y,
    int M, int N, int K, cudaStream_t s
) {
    const int M_pad = (M + 3) & ~3;
    const bool need_pad = (M_pad != M);
    FcDenseTcWs& ws = ensure_dense_tc_ws(dev, (size_t)M_pad * K, (size_t)M_pad, 0, need_pad ? (size_t)M_pad * N : 0);
    const float* w_sc = get_or_extract_scales(ws, W, N, K, false, s);
    if (!w_sc) return -11;

    if (K == 2048) {
        k_pf_quant_row_i8_k2048<<<M, 256, 0, s>>>(x, (int8_t*)ws.x_q8, ws.x_scales);
    } else {
        k_pf_quant_row_i8_gen<<<M, 256, 0, s>>>(x, (int8_t*)ws.x_q8, ws.x_scales, K);
    }

    cublasSetStream(blas, s);
    const int32_t ia = 1, ib = 0;
    void* out_ptr = need_pad ? (void*)ws.tmp_i32 : (void*)y;
    cublasStatus_t st = cublasGemmEx(
        blas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M_pad, K,
        &ia,
        W, CUDA_R_8I, K + 16,
        ws.x_q8, CUDA_R_8I, K,
        &ib,
        out_ptr, CUDA_R_32I, N,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) return (int)st;

    dim3 g_r((N / 4 + 255) / 256, M);
    k_pf_i32_rescale<<<g_r, 256, 0, s>>>((const int32_t*)out_ptr, y, w_sc, ws.x_scales, N);
    return (int)cudaGetLastError();
}

static inline int fc_dense_tc_row_i8_swiglu(
    int dev, cublasHandle_t blas,
    const void* W_gate, const void* W_up,
    const float* x, float* h_out,
    int M, int inter, int K, cudaStream_t s
) {
    const int M_pad = (M + 3) & ~3;
    const size_t n_pad = (size_t)M_pad * inter;
    FcDenseTcWs& ws = ensure_dense_tc_ws(dev, (size_t)M_pad * K, (size_t)M_pad, 0, 2 * n_pad);
    const float* g_sc = get_or_extract_scales(ws, W_gate, inter, K, false, s);
    const float* u_sc = get_or_extract_scales(ws, W_up,   inter, K, false, s);
    if (!g_sc || !u_sc) return -11;

    if (K == 2048) {
        k_pf_quant_row_i8_k2048<<<M, 256, 0, s>>>(x, (int8_t*)ws.x_q8, ws.x_scales);
    } else {
        k_pf_quant_row_i8_gen<<<M, 256, 0, s>>>(x, (int8_t*)ws.x_q8, ws.x_scales, K);
    }

    cublasSetStream(blas, s);
    const int32_t ia = 1, ib = 0;
    int32_t* g_buf = ws.tmp_i32;
    int32_t* u_buf = ws.tmp_i32 + n_pad;

    cublasStatus_t st = cublasGemmEx(
        blas, CUBLAS_OP_T, CUBLAS_OP_N,
        inter, M_pad, K, &ia,
        W_gate, CUDA_R_8I, K + 16,
        ws.x_q8, CUDA_R_8I, K,
        &ib, g_buf, CUDA_R_32I, inter,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) return (int)st;

    st = cublasGemmEx(
        blas, CUBLAS_OP_T, CUBLAS_OP_N,
        inter, M_pad, K, &ia,
        W_up, CUDA_R_8I, K + 16,
        ws.x_q8, CUDA_R_8I, K,
        &ib, u_buf, CUDA_R_32I, inter,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (st != CUBLAS_STATUS_SUCCESS) return (int)st;

    dim3 g_r((inter / 4 + 255) / 256, M);
    k_pf_i32_swiglu_rescale<<<g_r, 256, 0, s>>>(
        g_buf, u_buf, h_out, g_sc, u_sc, ws.x_scales, inter
    );
    return (int)cudaGetLastError();
}

// ======================== 2. FP8 CUBLASLT CACHED PLAN + FUSED ZERO-CAST HC MIX ========================

static inline int fc_lt_fp8_gemm(
    FcDenseTcWs& ws,
    const void* W_fp8, int lda,
    const void* x_fp8,
    void* out,
    int M_pad, int N, int K, bool out_bf16,
    cudaStream_t s
) {
    const int dt_c = out_bf16 ? 1 : 0;
    const cudaDataType_t cuda_dt_c = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;

    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatrixLayout_t lA, lB, lC;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, N, lda);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, M_pad, K);
    cublasLtMatrixLayoutCreate(&lC, cuda_dt_c, N, M_pad, N);

    const cublasLtMatmulAlgo_t* algo_ptr = nullptr;
    for (int i = 0; i < ws.n_plans; ++i) {
        const LtPlanEntry& e = ws.plans[i];
        if (e.valid && e.N == N && e.M == M_pad && e.K == K && e.lda == lda && e.dt_c == dt_c) {
            algo_ptr = &e.algo;
            break;
        }
    }
    cublasLtMatmulHeuristicResult_t heur;
    if (!algo_ptr) {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws.lt_ws_bytes, sizeof(ws.lt_ws_bytes));
        int ret = 0;
        cublasStatus_t st_h = cublasLtMatmulAlgoGetHeuristic(ws.lt, desc, lA, lB, lC, lC, pref, 1, &heur, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st_h != CUBLAS_STATUS_SUCCESS || ret == 0) {
            cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
            cublasLtMatmulDescDestroy(desc);
            return -10;
        }
        if (ws.n_plans < 64) {
            LtPlanEntry& e = ws.plans[ws.n_plans++];
            e.N = N; e.M = M_pad; e.K = K; e.lda = lda; e.dt_c = dt_c;
            e.algo = heur.algo;
            e.valid = true;
            algo_ptr = &e.algo;
        } else {
            algo_ptr = &heur.algo;
        }
    }

    const float fa = 1.0f, fb = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        ws.lt, desc, &fa,
        W_fp8, lA,
        x_fp8, lB,
        &fb,
        out, lC, out, lC,
        algo_ptr, ws.lt_ws, ws.lt_ws_bytes, s
    );
    cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
    return (int)st;
}

static __global__ void k_pf_hc_down_rescale_silu_to_fp8(
    const float* __restrict__ raw_down,
    const float* __restrict__ w_down_scales,
    const float* __restrict__ xn_scales,
    uint8_t* __restrict__ lo_fp8,
    float* __restrict__ lo_scales,
    int hc
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const float v_in = raw_down[(size_t)tok * 256 + tid] * w_down_scales[tid] * xn_scales[tok] * (1.0f / (float)hc);
    const float val = fc_silu(v_in);

    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = amax;
    __syncthreads();
    if (tid == 0) {
        float m0 = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
        float m1 = fmaxf(fmaxf(s_w[4], s_w[5]), fmaxf(s_w[6], s_w[7]));
        float rm = fmaxf(m0, m1);
        float sc = (rm > 1e-12f) ? (rm * (1.0f / 448.0f)) : 1.0f;
        s_w[0] = sc;
        lo_scales[tok] = sc;
    }
    __syncthreads();
    const float inv_s = 1.0f / s_w[0];
    const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(val * inv_s, __NV_SATFINITE, __NV_E4M3);
    lo_fp8[(size_t)tok * 256 + tid] = (uint8_t)q;
}

static __global__ void k_pf_bf16_n4_from_fp8(
    const uint16_t* __restrict__ W_bf16,
    const uint8_t*  __restrict__ xn_fp8,
    const float*    __restrict__ xn_scales,
    float* __restrict__ inject_out,
    int hc, int K_hc
) {
    const int c = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const uint32_t* xp = reinterpret_cast<const uint32_t*>(xn_fp8 + (size_t)tok * K_hc);
    const uint2*    wp = reinterpret_cast<const uint2*>(W_bf16 + (size_t)c * K_hc);
    const int k4 = K_hc >> 2;

    float acc = 0.0f;
    for (int i = tid; i < k4; i += 256) {
        const uint32_t xpack = xp[i];
        const float2 x0 = fc_e4m3x2_to_f32x2((uint16_t)(xpack & 0xFFFFu));
        const float2 x1 = fc_e4m3x2_to_f32x2((uint16_t)(xpack >> 16));
        const uint2 wpack = wp[i];
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wpack.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wpack.y));
        acc += x0.x * w0.x + x0.y * w0.y + x1.x * w1.x + x1.y * w1.y;
    }
    acc = fc_warp_sum(acc);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        inject_out[(size_t)tok * hc + c] = tot * xn_scales[tok];
    }
}

// 100% COALESCED float4 w_up_scales + BF16 gates + FP8 xn!
static __global__ void k_pf_hc_apply_gate_mean_fp8_bf16(
    const uint16_t* __restrict__ gates_bf16,
    const float*    __restrict__ w_up_scales, // contiguous [hc * embd] float!
    const float*    __restrict__ lo_scales,
    const uint8_t*  __restrict__ xn_fp8,
    const float*    __restrict__ xn_scales,
    float* __restrict__ cur_out,
    int embd, int hc
) {
    const int tok = blockIdx.y;
    const int d4 = blockIdx.x * 256 + threadIdx.x;
    const int d = d4 * 4;
    if (d >= embd) return;

    const float xs = xn_scales[tok];
    const float ls = lo_scales[tok];
    const int embd4 = embd >> 2;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const size_t off_e = ((size_t)tok * hc + c) * embd + d;
        const uint32_t xpack = *reinterpret_cast<const uint32_t*>(xn_fp8 + off_e);
        const float2 x0 = fc_e4m3x2_to_f32x2((uint16_t)(xpack & 0xFFFFu));
        const float2 x1 = fc_e4m3x2_to_f32x2((uint16_t)(xpack >> 16));

        const uint2 gpack = *reinterpret_cast<const uint2*>(gates_bf16 + off_e);
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gpack.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gpack.y));

        const float4 ws = reinterpret_cast<const float4*>(w_up_scales)[c * embd4 + d4];
        s0 += x0.x * fc_sigmoid(g0.x * ws.x * ls);
        s1 += x0.y * fc_sigmoid(g0.y * ws.y * ls);
        s2 += x1.x * fc_sigmoid(g1.x * ws.z * ls);
        s3 += x1.y * fc_sigmoid(g1.y * ws.w * ls);
    }
    const float sc_out = xs * (1.0f / (float)hc);
    reinterpret_cast<float4*>(cur_out + (size_t)tok * embd)[d4] = make_float4(
        s0 * sc_out, s1 * sc_out, s2 * sc_out, s3 * sc_out
    );
}
#endif

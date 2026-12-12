#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include "quant_common.cuh"

// ======================== BLACKWELL SM120a HARDWARE FP8 & FP4 CONVERTERS ========================

static __device__ __forceinline__ __half2 fc_e4m3x2_to_h2(uint16_t b2) {
#if __CUDA_ARCH__ >= 890
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(b2));
    return *reinterpret_cast<__half2*>(&out);
#else
    return __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b2, __NV_E4M3));
#endif
}

static __device__ __forceinline__ float2 fc_e4m3x2_to_f32x2(uint16_t b2) {
    return __half22float2(fc_e4m3x2_to_h2(b2));
}

static __device__ __forceinline__ float fc_e4m3_to_f32(uint8_t b) {
    return __low2float(fc_e4m3x2_to_h2((uint16_t)b));
}

static __device__ __forceinline__ __half2 fc_e2m1x2_to_h2(uint8_t b) {
#if __CUDA_ARCH__ >= 1200
    uint32_t out;
    uint16_t tmp = (uint16_t)b;
    asm("{ .reg .b8 lo, hi; mov.b16 {lo, hi}, %1; cvt.rn.f16x2.e2m1x2 %0, lo; }"
        : "=r"(out) : "h"(tmp));
    return *reinterpret_cast<__half2*>(&out);
#else
    // E2M1 magnitudes are exactly representable in the high byte of a half.
    // Select both bytes in registers on Ada, then restore both signs (including -0).
    const uint32_t sel = ((b & 7u) << 4) | ((b & 0x70u) << 8);
    const uint32_t signs = ((b & 8u) << 12) | ((b & 0x80u) << 24);
    const uint32_t bits = __byte_perm(0x3e3c3800u, 0x46444240u, sel) | signs;
    return __halves2half2(__ushort_as_half(bits & 0xffffu), __ushort_as_half(bits >> 16));
#endif
}

static __device__ __forceinline__ float2 fc_e2m1x2_to_f32x2(uint8_t b) {
    return __half22float2(fc_e2m1x2_to_h2(b));
}

static __device__ __forceinline__ float fc_bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

// ======================== FC_TYPE_ROW_I8 (dense_i8, head_i8) ========================
// Row layout: [int8_t qs[K], float row_scale, 12B pad], stride = K + 16 (16-byte aligned).

static __device__ __forceinline__ float fc_dp4a_row_i8_range(
    const uint8_t* __restrict__ row,
    const FcBlockQ8_1* __restrict__ qx,
    int K, int lane, int warp_id, int n_warps
) {
    const int nb = K >> 5;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;
    const int b_stride = n_warps * 8;
    float acc = 0.0f;

    for (int b = warp_id * 8 + b_in_w; b < nb; b += b_stride) {
        const int2 qw = *(const int2*)(row + b * 32 + sub * 8);
        const int* xp = (const int*)qx[b].qs;
        int sumi = __dp4a(qw.x, xp[sub * 2 + 0], 0);
        sumi     = __dp4a(qw.y, xp[sub * 2 + 1], sumi);
        acc += __low2float(qx[b].ds) * (float)sumi;
    }
    const float row_scale = *(const float*)(row + K);
    return fc_warp_sum(acc) * row_scale;
}

static __global__ void k_gemv_dp4a_row_i8(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int N, int K
) {
    const int row_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok_idx = blockIdx.y;
    if (row_idx >= N) return;
    const int lane = threadIdx.x;
    const float val = fc_dp4a_row_i8_range(
        W + (size_t)row_idx * row_stride,
        qx + (size_t)tok_idx * (K >> 5),
        K, lane, 0, 1
    );
    if (lane == 0) y[(size_t)tok_idx * N + row_idx] = val;
}

template <int N_WARPS>
static __global__ void k_gemv_dp4a_row_i8_splitk(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int N, int K
) {
    const int row_idx = blockIdx.x;
    const int tok_idx = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const uint8_t* row = W + (size_t)row_idx * row_stride;
    const FcBlockQ8_1* qx_tok = qx + (size_t)tok_idx * (K >> 5);

    const int nb = K >> 5;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;
    const int b_stride = N_WARPS * 8;
    float acc = 0.0f;
    for (int b = wid * 8 + b_in_w; b < nb; b += b_stride) {
        const int2 qw = *(const int2*)(row + b * 32 + sub * 8);
        const int* xp = (const int*)qx_tok[b].qs;
        int sumi = __dp4a(qw.x, xp[sub * 2 + 0], 0);
        sumi     = __dp4a(qw.y, xp[sub * 2 + 1], sumi);
        acc += __low2float(qx_tok[b].ds) * (float)sumi;
    }
    float wsum = fc_warp_sum(acc);
    __shared__ float s_w[N_WARPS];
    if (lane == 0) s_w[wid] = wsum;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < N_WARPS; ++i) tot += s_w[i];
        y[(size_t)tok_idx * N + row_idx] = tot * (*(const float*)(row + K));
    }
}

// High-bandwidth SMEM-tiled RowI8 GEMM for M=2..8 (8 warps = 8 rows/CTA sharing SMEM qx tile!)
// Mirrors Ferrence's fast k_gemm_dp4a_q8_0_tile8_smem -> ~850 GB/s on RTX 5080!
// Grid: (ceil(N/8), ceil(M/8)), Block: (32, 8), requires K % 256 == 0!
static __global__ void k_gemm_dp4a_row_i8_tile8_smem(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int M, int N, int K
) {
    __shared__ int   s_qs[8][8][8];  // [8 tokens][8 blocks][8 int32 = 32 int8] = 2048 B
    __shared__ float s_dx[8][8];     // [8 tokens][8 blocks] = 256 B

    const int wid = threadIdx.y;     // 0..7 -> row & token loader
    const int lane = threadIdx.x;    // 0..31
    const int row_idx = blockIdx.x * 8 + wid;
    const int t0 = blockIdx.y * 8;
    const int m_rem = M - t0;
    const int nb = K >> 5;           // K / 32 (multiple of 8)
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;    // 0..7
    const uint8_t* row = (row_idx < N) ? (W + (size_t)row_idx * row_stride) : nullptr;

    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    for (int b0 = 0; b0 < nb; b0 += 8) {
        // 8 warps cooperatively load 8 tokens x 8 blocks (2304 B) into SMEM!
        // Warp wid loads token (t0 + wid) if wid < m_rem
        if (wid < m_rem) {
            const FcBlockQ8_1* xb = qx + (size_t)(t0 + wid) * nb + b0 + b_in_w;
            const int* xp = (const int*)xb->qs;
            s_qs[wid][b_in_w][sub * 2 + 0] = xp[sub * 2 + 0];
            s_qs[wid][b_in_w][sub * 2 + 1] = xp[sub * 2 + 1];
            if (sub == 0) s_dx[wid][b_in_w] = __low2float(xb->ds);
        }
        __syncthreads();

        if (row != nullptr) {
            const int2 qw = *(const int2*)(row + (b0 + b_in_w) * 32 + sub * 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < m_rem) {
                    int sumi = __dp4a(qw.x, s_qs[i][b_in_w][sub * 2 + 0], 0);
                    sumi     = __dp4a(qw.y, s_qs[i][b_in_w][sub * 2 + 1], sumi);
                    acc[i] += s_dx[i][b_in_w] * (float)sumi;
                }
            }
        }
        __syncthreads();
    }

    if (row != nullptr) {
        const float row_scale = *(const float*)(row + K);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < m_rem) {
                const float val = fc_warp_sum(acc[i]) * row_scale;
                if (lane == 0) y[(size_t)(t0 + i) * N + row_idx] = val;
            }
        }
    }
}

template <int TM>
static __global__ void k_gemm_dp4a_row_i8_tile(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int t0 = blockIdx.y * TM;
    if (row_idx >= N) return;
    const int lane = threadIdx.x;
    const uint8_t* row = W + (size_t)row_idx * row_stride;
    const int nb = K >> 5;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;
    const int m_rem = M - t0;

    float acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

    for (int b = b_in_w; b < nb; b += 8) {
        const int2 qw = *(const int2*)(row + b * 32 + sub * 8);
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < m_rem) {
                const FcBlockQ8_1* xb = qx + (size_t)(t0 + i) * nb + b;
                const int* xp = (const int*)xb->qs;
                int sumi = __dp4a(qw.x, xp[sub * 2 + 0], 0);
                sumi     = __dp4a(qw.y, xp[sub * 2 + 1], sumi);
                acc[i] += __low2float(xb->ds) * (float)sumi;
            }
        }
    }
    const float row_scale = *(const float*)(row + K);
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (i < m_rem) {
            const float val = fc_warp_sum(acc[i]) * row_scale;
            if (lane == 0) y[(size_t)(t0 + i) * N + row_idx] = val;
        }
    }
}

template <int TM, int N_WARPS>
static __global__ void k_gemm_dp4a_row_i8_tile_splitk(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x;
    const int t0 = blockIdx.y * TM;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const uint8_t* row = W + (size_t)row_idx * row_stride;
    const int nb = K >> 5;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;
    const int b_stride = N_WARPS * 8;
    const int m_rem = M - t0;

    float acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

    for (int b = wid * 8 + b_in_w; b < nb; b += b_stride) {
        const int2 qw = *(const int2*)(row + b * 32 + sub * 8);
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < m_rem) {
                const FcBlockQ8_1* xb = qx + (size_t)(t0 + i) * nb + b;
                const int* xp = (const int*)xb->qs;
                int sumi = __dp4a(qw.x, xp[sub * 2 + 0], 0);
                sumi     = __dp4a(qw.y, xp[sub * 2 + 1], sumi);
                acc[i] += __low2float(xb->ds) * (float)sumi;
            }
        }
    }
    __shared__ float s_w[N_WARPS][TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const float wsum = fc_warp_sum(acc[i]);
        if (lane == 0) s_w[wid][i] = wsum;
    }
    __syncthreads();
    if (wid == 0 && lane < TM && lane < m_rem) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) tot += s_w[w][lane];
        y[(size_t)(t0 + lane) * N + row_idx] = tot * (*(const float*)(row + K));
    }
}

template <int TM, int N_WARPS>
static __global__ void k_dense_gate_up_swiglu_row_i8_tile_splitk(
    const uint8_t* __restrict__ W_gate, size_t grb,
    const uint8_t* __restrict__ W_up,   size_t urb,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ h_out,
    int M, int inter, int K
) {
    const int j = blockIdx.x;
    const int t0 = blockIdx.y * TM;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const uint8_t* rg = W_gate + (size_t)j * grb;
    const uint8_t* ru = W_up   + (size_t)j * urb;
    const int nb = K >> 5;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;
    const int b_stride = N_WARPS * 8;
    const int m_rem = M - t0;

    float ag[TM], au[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

    for (int b = wid * 8 + b_in_w; b < nb; b += b_stride) {
        const int2 qg = *(const int2*)(rg + b * 32 + sub * 8);
        const int2 qu = *(const int2*)(ru + b * 32 + sub * 8);
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < m_rem) {
                const FcBlockQ8_1* xb = qx + (size_t)(t0 + i) * nb + b;
                const int* xp = (const int*)xb->qs;
                const float dx = __low2float(xb->ds);
                int sg = __dp4a(qg.x, xp[sub * 2 + 0], 0);
                sg     = __dp4a(qg.y, xp[sub * 2 + 1], sg);
                int su = __dp4a(qu.x, xp[sub * 2 + 0], 0);
                su     = __dp4a(qu.y, xp[sub * 2 + 1], su);
                ag[i] += dx * (float)sg;
                au[i] += dx * (float)su;
            }
        }
    }
    __shared__ float s_g[N_WARPS][TM];
    __shared__ float s_u[N_WARPS][TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const float wg = fc_warp_sum(ag[i]);
        const float wu = fc_warp_sum(au[i]);
        if (lane == 0) { s_g[wid][i] = wg; s_u[wid][i] = wu; }
    }
    __syncthreads();
    if (wid == 0 && lane < TM && lane < m_rem) {
        float tg = 0.0f, tu = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) { tg += s_g[w][lane]; tu += s_u[w][lane]; }
        tg *= *(const float*)(rg + K);
        tu *= *(const float*)(ru + K);
        h_out[(size_t)(t0 + lane) * inter + j] = fc_silu(tg) * tu;
    }
}

// 100% deterministic, zero-memset, zero-atomicAdd vectorized BF16 GEMM for small-N projections
// (hc_inject N=4 K=8192 -> 16 warps/CTA; ssm_ba N=32..64 K=2048 -> 8 warps/CTA; router N=256 K=2048 -> 4 warps/CTA)
// Grid: (N, 1), Block: (32, N_WARPS)
template <int TM, int N_WARPS>
static __global__ void k_gemm_bf16_wide_det(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const uint16_t* row = W + (size_t)row_idx * K;

    float acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

    const int step = N_WARPS * 32 * 8;
    for (int k = (wid * 32 + lane) * 8; k < K; k += step) {
        const uint4 w8 = *(const uint4*)(row + k);
        const float f0 = __uint_as_float((w8.x & 0xFFFFu) << 16);
        const float f1 = __uint_as_float(w8.x & 0xFFFF0000u);
        const float f2 = __uint_as_float((w8.y & 0xFFFFu) << 16);
        const float f3 = __uint_as_float(w8.y & 0xFFFF0000u);
        const float f4 = __uint_as_float((w8.z & 0xFFFFu) << 16);
        const float f5 = __uint_as_float(w8.z & 0xFFFF0000u);
        const float f6 = __uint_as_float((w8.w & 0xFFFFu) << 16);
        const float f7 = __uint_as_float(w8.w & 0xFFFF0000u);
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < M) {
                const float* xt = x + (size_t)i * K + k;
                const float4 x0 = *(const float4*)(xt);
                const float4 x1 = *(const float4*)(xt + 4);
                acc[i] += f0 * x0.x + f1 * x0.y + f2 * x0.z + f3 * x0.w
                        + f4 * x1.x + f5 * x1.y + f6 * x1.z + f7 * x1.w;
            }
        }
    }
    __shared__ float s_w[N_WARPS][TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const float ws = fc_warp_sum(acc[i]);
        if (lane == 0) s_w[wid][i] = ws;
    }
    __syncthreads();
    if (wid == 0 && lane < TM && lane < M) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) tot += s_w[w][lane];
        y[(size_t)lane * N + row_idx] = tot;
    }
}

// Fast multi-CTA vectorized BF16 GEMM for tiny-N projections (hc_inject N=4 K=8192, ssm_ba N=64 K=2048, router N=256 K=2048)
// Splits K across SK_CTAS CTAs via atomicAdd so even N=4 saturates all 70-84 SMs!
// Grid: (N, SK_CTAS), Block: (32, 4)
template <int TM>
static __global__ void k_gemm_bf16_wide_splitk_cta(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x;
    const int cta_k = blockIdx.y;
    const int sk_ctas = gridDim.y;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const uint16_t* row = W + (size_t)row_idx * K;

    const int chunk = (K + sk_ctas - 1) / sk_ctas;
    const int k_beg = (cta_k * chunk) & ~7;
    const int k_end = min(K, ((cta_k + 1) * chunk) & ~7);

    float acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

    const int step = 4 * 32 * 8;
    for (int k = k_beg + (wid * 32 + lane) * 8; k < k_end; k += step) {
        const uint4 w8 = *(const uint4*)(row + k);
        const float f0 = __uint_as_float((w8.x & 0xFFFFu) << 16);
        const float f1 = __uint_as_float(w8.x & 0xFFFF0000u);
        const float f2 = __uint_as_float((w8.y & 0xFFFFu) << 16);
        const float f3 = __uint_as_float(w8.y & 0xFFFF0000u);
        const float f4 = __uint_as_float((w8.z & 0xFFFFu) << 16);
        const float f5 = __uint_as_float(w8.z & 0xFFFF0000u);
        const float f6 = __uint_as_float((w8.w & 0xFFFFu) << 16);
        const float f7 = __uint_as_float(w8.w & 0xFFFF0000u);
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < M) {
                const float* xt = x + (size_t)i * K + k;
                const float4 x0 = *(const float4*)(xt);
                const float4 x1 = *(const float4*)(xt + 4);
                acc[i] += f0 * x0.x + f1 * x0.y + f2 * x0.z + f3 * x0.w
                        + f4 * x1.x + f5 * x1.y + f6 * x1.z + f7 * x1.w;
            }
        }
    }
    __shared__ float s_w[4][TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const float ws = fc_warp_sum(acc[i]);
        if (lane == 0) s_w[wid][i] = ws;
    }
    __syncthreads();
    if (wid == 0 && lane < TM && lane < M) {
        const float tot = s_w[0][lane] + s_w[1][lane] + s_w[2][lane] + s_w[3][lane];
        if (sk_ctas == 1) {
            y[(size_t)lane * N + row_idx] = tot;
        } else {
            atomicAdd(&y[(size_t)lane * N + row_idx], tot);
        }
    }
}

// ======================== FC_TYPE_ROW_FP8 (hc_fp8: hc_down, hc_up) ========================

template <int TM, int N_WARPS>
static __global__ void k_gemm_row_fp8_tile_splitk(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x;
    const int t0 = blockIdx.y * TM;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const uint8_t* row = W + (size_t)row_idx * row_stride;
    const int m_rem = M - t0;

    float acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

    const int step = N_WARPS * 32 * 8;
    for (int k = (wid * 32 + lane) * 8; k < K; k += step) {
        const uint2 w8 = *(const uint2*)(row + k);
        // Convert FP8 -> float2 ONCE outside token loop!
        const float2 f0 = fc_e4m3x2_to_f32x2((uint16_t)(w8.x & 0xFFFFu));
        const float2 f1 = fc_e4m3x2_to_f32x2((uint16_t)(w8.x >> 16));
        const float2 f2 = fc_e4m3x2_to_f32x2((uint16_t)(w8.y & 0xFFFFu));
        const float2 f3 = fc_e4m3x2_to_f32x2((uint16_t)(w8.y >> 16));
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < m_rem) {
                const float* xt = x + (size_t)(t0 + i) * K + k;
                const float4 x0 = *(const float4*)(xt);
                const float4 x1 = *(const float4*)(xt + 4);
                acc[i] += f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
                        + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
            }
        }
    }
    __shared__ float s_w[N_WARPS][TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const float ws = fc_warp_sum(acc[i]);
        if (lane == 0) s_w[wid][i] = ws;
    }
    __syncthreads();
    if (wid == 0 && lane < TM && lane < m_rem) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) tot += s_w[w][lane];
        const float scale = fc_bf16_bits_to_f32(*(const uint16_t*)(row + K));
        y[(size_t)(t0 + lane) * N + row_idx] = tot * scale;
    }
}

template <int TM>
static __global__ void k_hc_up_pre_mix_row_fp8_tile(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int M, int embd, int hc
) {
    __shared__ float s_lo[TM][256];
    const int t0 = blockIdx.y * TM;
    const int m_rem = M - t0;
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;

    for (int i = 0; i < TM && i < m_rem; ++i) {
        const float* src = lo + (size_t)(t0 + i) * 256;
        s_lo[i][tid]       = src[tid];
        s_lo[i][tid + 128] = src[tid + 128];
    }
    __syncthreads();

    const int d_idx = blockIdx.x * blockDim.y + wid;
    if (d_idx >= embd) return;

    float sum[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) sum[i] = 0.0f;

    const int k_off = lane * 8;
    for (int c = 0; c < hc; ++c) {
        const size_t row_idx = (size_t)c * embd + d_idx;
        const uint8_t* row = W_up + row_idx * row_stride;
        const uint2 w8 = *(const uint2*)(row + k_off);
        // Convert FP8 -> float2 ONCE outside token loop!
        const float2 f0 = fc_e4m3x2_to_f32x2((uint16_t)(w8.x & 0xFFFFu));
        const float2 f1 = fc_e4m3x2_to_f32x2((uint16_t)(w8.x >> 16));
        const float2 f2 = fc_e4m3x2_to_f32x2((uint16_t)(w8.y & 0xFFFFu));
        const float2 f3 = fc_e4m3x2_to_f32x2((uint16_t)(w8.y >> 16));
        const float scale = fc_bf16_bits_to_f32(*(const uint16_t*)(row + 256));

#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < m_rem) {
                const float* lx = &s_lo[i][k_off];
                const float4 x0 = *(const float4*)(lx);
                const float4 x1 = *(const float4*)(lx + 4);
                const float dot = fc_warp_sum(
                    f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w
                  + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w
                ) * scale;
                if (lane == 0) {
                    const size_t xn_idx = (size_t)(t0 + i) * hc * embd + row_idx;
                    sum[i] += xn[xn_idx] * fc_sigmoid(dot);
                }
            }
        }
    }
    if (lane == 0) {
        const float inv_hc = 1.0f / (float)hc;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < m_rem) {
                mixed[(size_t)(t0 + i) * embd + d_idx] = sum[i] * inv_hc;
            }
        }
    }
}

// ======================== FC_TYPE_NVFP4 (ZERO-OVERFLOW FP32 ACC + SM120a E2M1) ========================

static __device__ __forceinline__ void fc_nvfp4_decode_h2(uint32_t q0, uint32_t q1, __half2 w[8]) {
#if __CUDA_ARCH__ < 1200
    // Four magnitudes per permutation. Replicate each nibble's sign at
    // the top of its byte, then interleave zero bytes to form two half2s.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = ((i < 2 ? q0 : q1) >> (16 * (i & 1))) & 0xffffu;
        const uint32_t mag = __byte_perm(0x3e3c3800u, 0x46444240u, q & 0x7777u);
        const uint32_t signs = __byte_perm(q * 0x00100001u, 0u, 0x1302u) & 0x80808080u;
        const uint32_t hi = mag | signs;
        const uint32_t a = __byte_perm(hi, 0u, 0x1404u);
        const uint32_t b = __byte_perm(hi, 0u, 0x3424u);
        w[2*i] = __halves2half2(__ushort_as_half(a), __ushort_as_half(a >> 16));
        w[2*i+1] = __halves2half2(__ushort_as_half(b), __ushort_as_half(b >> 16));
    }
#else
    w[0] = fc_e2m1x2_to_h2((uint8_t)(q0 & 0xFFu));
    w[1] = fc_e2m1x2_to_h2((uint8_t)((q0 >> 8) & 0xFFu));
    w[2] = fc_e2m1x2_to_h2((uint8_t)((q0 >> 16) & 0xFFu));
    w[3] = fc_e2m1x2_to_h2((uint8_t)(q0 >> 24));
    w[4] = fc_e2m1x2_to_h2((uint8_t)(q1 & 0xFFu));
    w[5] = fc_e2m1x2_to_h2((uint8_t)((q1 >> 8) & 0xFFu));
    w[6] = fc_e2m1x2_to_h2((uint8_t)((q1 >> 16) & 0xFFu));
    w[7] = fc_e2m1x2_to_h2((uint8_t)(q1 >> 24));
#endif
}

// Exact FP32 dot product (ZERO FP16 overflow even on huge SwiGLU activations!)
static __device__ __forceinline__ float fc_nvfp4_f32_dot16(
    const __half2 w[8], const float* __restrict__ xs
) {
    const float4 xlo0 = *(const float4*)(xs + 0);
    const float4 xlo1 = *(const float4*)(xs + 4);
    const float4 xhi0 = *(const float4*)(xs + 8);
    const float4 xhi1 = *(const float4*)(xs + 12);

    const float2 w0 = __half22float2(w[0]);
    const float2 w1 = __half22float2(w[1]);
    const float2 w2 = __half22float2(w[2]);
    const float2 w3 = __half22float2(w[3]);
    const float2 w4 = __half22float2(w[4]);
    const float2 w5 = __half22float2(w[5]);
    const float2 w6 = __half22float2(w[6]);
    const float2 w7 = __half22float2(w[7]);

    return w0.x * xlo0.x + w0.y * xhi0.x
         + w1.x * xlo0.y + w1.y * xhi0.y
         + w2.x * xlo0.z + w2.y * xhi0.z
         + w3.x * xlo0.w + w3.y * xhi0.w
         + w4.x * xlo1.x + w4.y * xhi1.x
         + w5.x * xlo1.y + w5.y * xhi1.y
         + w6.x * xlo1.z + w6.y * xhi1.z
         + w7.x * xlo1.w + w7.y * xhi1.w;
}

static __global__ void k_moe_gate_up_nvfp4_gen(
    const uint8_t* __restrict__ W_gate, size_t gate_exp_stride, size_t gate_rb,
    const uint8_t* __restrict__ W_up,   size_t up_exp_stride,   size_t up_rb,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    float* __restrict__ h_out,
    int top_k, int inter, int K
) {
    const int j = blockIdx.x * blockDim.y + threadIdx.y;
    const int k_slot = blockIdx.y;
    const int tok = blockIdx.z;
    if (j >= inter) return;
    const int lane = threadIdx.x;
    const int exp_id = expert_ids[(size_t)tok * top_k + k_slot];

    const uint8_t* g_exp = W_gate + (size_t)exp_id * gate_exp_stride;
    const uint8_t* u_exp = W_up   + (size_t)exp_id * up_exp_stride;
    const float s_gate = *(const float*)g_exp;
    const float s_up   = *(const float*)u_exp;
    const uint8_t* row_g = g_exp + 16 + (size_t)j * gate_rb;
    const uint8_t* row_u = u_exp + 16 + (size_t)j * up_rb;
    const float* x_tok = x + (size_t)tok * K;

    const int nb = K >> 6;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;
    float ag = 0.0f, au = 0.0f;

    for (int b = b_in_w; b < nb; b += 8) {
        const float* xs = x_tok + (b << 6) + (sub << 4);
        __half2 w[8];

        const uint8_t* bg = row_g + b * 36;
        const float dg = fc_e4m3_to_f32(bg[sub]);
        const uint32_t* qgp = (const uint32_t*)(bg + 4 + 8 * sub);
        fc_nvfp4_decode_h2(qgp[0], qgp[1], w);
        ag += dg * fc_nvfp4_f32_dot16(w, xs);

        const uint8_t* bu = row_u + b * 36;
        const float du = fc_e4m3_to_f32(bu[sub]);
        const uint32_t* qup = (const uint32_t*)(bu + 4 + 8 * sub);
        fc_nvfp4_decode_h2(qup[0], qup[1], w);
        au += du * fc_nvfp4_f32_dot16(w, xs);
    }
    const float g = fc_warp_sum(ag) * s_gate;
    const float u = fc_warp_sum(au) * s_up;
    if (lane == 0) {
        h_out[((size_t)tok * top_k + k_slot) * inter + j] = fc_silu(g) * u;
    }
}

static __global__ void k_moe_gate_up_nvfp4_grouped(
    const uint8_t* __restrict__ W_gate, size_t gate_exp_stride, size_t gate_rb,
    const uint8_t* __restrict__ W_up,   size_t up_exp_stride,   size_t up_rb,
    const float* __restrict__ x,
    const MoeGroupMeta* __restrict__ meta,
    float* __restrict__ h_out,
    int top_k, int inter, int K
) {
    const int u_idx = blockIdx.y;
    if (u_idx >= meta->n_unique) return;
    const int j = blockIdx.x * blockDim.y + threadIdx.y;

    __shared__ int s_exp_id;
    __shared__ int s_cnt;
    __shared__ uint8_t s_toks[8];
    __shared__ uint8_t s_slots[8];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid == 0) {
        s_exp_id = meta->exp_id[u_idx];
        s_cnt = (int)meta->count[u_idx];
    }
    if (tid < 8) {
        s_toks[tid]  = meta->toks[u_idx][tid];
        s_slots[tid] = meta->slots[u_idx][tid];
    }
    __syncthreads();
    if (j >= inter) return;

    const int lane = threadIdx.x;
    const int exp_id = s_exp_id;
    const int cnt = s_cnt;

    const uint8_t* g_exp = W_gate + (size_t)exp_id * gate_exp_stride;
    const uint8_t* u_exp = W_up   + (size_t)exp_id * up_exp_stride;
    const float s_gate = *(const float*)g_exp;
    const float s_up   = *(const float*)u_exp;
    const uint8_t* row_g = g_exp + 16 + (size_t)j * gate_rb;
    const uint8_t* row_u = u_exp + 16 + (size_t)j * up_rb;

    const int nb = K >> 6;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;

    if (cnt == 1) {
        const int tok = (int)s_toks[0];
        const int slot = (int)s_slots[0];
        const float* x_tok = x + (size_t)tok * K;
        float ag = 0.0f, au = 0.0f;
        for (int b = b_in_w; b < nb; b += 8) {
            const float* xs = x_tok + (b << 6) + (sub << 4);
            __half2 w[8];
            const uint8_t* bg = row_g + b * 36;
            const float dg = fc_e4m3_to_f32(bg[sub]);
            const uint32_t* qgp = (const uint32_t*)(bg + 4 + 8 * sub);
            fc_nvfp4_decode_h2(qgp[0], qgp[1], w);
            ag += dg * fc_nvfp4_f32_dot16(w, xs);

            const uint8_t* bu = row_u + b * 36;
            const float du = fc_e4m3_to_f32(bu[sub]);
            const uint32_t* qup = (const uint32_t*)(bu + 4 + 8 * sub);
            fc_nvfp4_decode_h2(qup[0], qup[1], w);
            au += du * fc_nvfp4_f32_dot16(w, xs);
        }
        const float g = fc_warp_sum(ag) * s_gate;
        const float uv = fc_warp_sum(au) * s_up;
        if (lane == 0) h_out[((size_t)tok * top_k + slot) * inter + j] = fc_silu(g) * uv;
        return;
    }

    float acc_g[8], acc_u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    for (int b = b_in_w; b < nb; b += 8) {
        const int x_off = (b << 6) + (sub << 4);
        __half2 w[8];
        {
            const uint8_t* bg = row_g + b * 36;
            const float dg = fc_e4m3_to_f32(bg[sub]);
            const uint32_t* qgp = (const uint32_t*)(bg + 4 + 8 * sub);
            fc_nvfp4_decode_h2(qgp[0], qgp[1], w);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < cnt) acc_g[i] += dg * fc_nvfp4_f32_dot16(w, x + (size_t)s_toks[i] * K + x_off);
            }
        }
        {
            const uint8_t* bu = row_u + b * 36;
            const float du = fc_e4m3_to_f32(bu[sub]);
            const uint32_t* qup = (const uint32_t*)(bu + 4 + 8 * sub);
            fc_nvfp4_decode_h2(qup[0], qup[1], w);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < cnt) acc_u[i] += du * fc_nvfp4_f32_dot16(w, x + (size_t)s_toks[i] * K + x_off);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < cnt) {
            const float g = fc_warp_sum(acc_g[i]) * s_gate;
            const float uv = fc_warp_sum(acc_u[i]) * s_up;
            if (lane == 0) {
                h_out[((size_t)s_toks[i] * top_k + s_slots[i]) * inter + j] = fc_silu(g) * uv;
            }
        }
    }
}

static __global__ void k_moe_down_combine_nvfp4_gen(
    const uint8_t* __restrict__ W_down, size_t down_exp_stride, size_t down_rb,
    const float* __restrict__ h_in,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalar,
    float* __restrict__ y_out,
    int top_k, int N, int inter
) {
    const int j = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const int k_slot = threadIdx.y;
    __shared__ float s_part[8];

    float val = 0.0f;
    if (k_slot < top_k) {
        const int exp_id = expert_ids[(size_t)tok * top_k + k_slot];
        const float wt = expert_weights[(size_t)tok * top_k + k_slot];
        const uint8_t* d_exp = W_down + (size_t)exp_id * down_exp_stride;
        const float s_down = *(const float*)d_exp;
        const uint8_t* row = d_exp + 16 + (size_t)j * down_rb;
        const float* h_vec = h_in + ((size_t)tok * top_k + k_slot) * inter;

        const int nb = inter >> 6;
        const int sub = lane & 3;
        const int b_in_w = lane >> 2;
        float acc = 0.0f;
        for (int b = b_in_w; b < nb; b += 8) {
            const uint8_t* bd = row + b * 36;
            const float dd = fc_e4m3_to_f32(bd[sub]);
            const uint32_t* qdp = (const uint32_t*)(bd + 4 + 8 * sub);
            __half2 w[8];
            fc_nvfp4_decode_h2(qdp[0], qdp[1], w);
            acc += dd * fc_nvfp4_f32_dot16(w, h_vec + (b << 6) + (sub << 4));
        }
        val = fc_warp_sum(acc) * s_down * wt;
    }
    if (lane == 0) s_part[k_slot] = val;
    __syncthreads();
    if (k_slot == 0 && lane == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < top_k) tot += s_part[k];
        }
        y_out[(size_t)tok * N + j] = tot + shexp_out[(size_t)tok * N + j] * shexp_gate_scalar[tok];
    }
}

static __global__ void k_moe_down_nvfp4_grouped(
    const uint8_t* __restrict__ W_down, size_t down_exp_stride, size_t down_rb,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
    const MoeGroupMeta* __restrict__ meta,
    float* __restrict__ tmp_out,
    int top_k, int N, int inter
) {
    const int u_idx = blockIdx.y;
    if (u_idx >= meta->n_unique) return;
    const int j = blockIdx.x * blockDim.y + threadIdx.y;

    __shared__ int s_exp_id;
    __shared__ int s_cnt;
    __shared__ uint8_t s_toks[8];
    __shared__ uint8_t s_slots[8];
    __shared__ float s_wts[8];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid == 0) {
        s_exp_id = meta->exp_id[u_idx];
        s_cnt = (int)meta->count[u_idx];
    }
    if (tid < 8) {
        const uint8_t t = meta->toks[u_idx][tid];
        const uint8_t sl = meta->slots[u_idx][tid];
        s_toks[tid]  = t;
        s_slots[tid] = sl;
        s_wts[tid]   = (tid < meta->count[u_idx]) ? expert_weights[(size_t)t * top_k + sl] : 0.0f;
    }
    __syncthreads();
    if (j >= N) return;

    const int lane = threadIdx.x;
    const int cnt = s_cnt;
    const uint8_t* d_exp = W_down + (size_t)s_exp_id * down_exp_stride;
    const float s_down = *(const float*)d_exp;
    const uint8_t* row = d_exp + 16 + (size_t)j * down_rb;

    const int nb = inter >> 6;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;

    if (cnt == 1) {
        const int flat_ts = (int)s_toks[0] * top_k + (int)s_slots[0];
        const float* h_vec = h_in + (size_t)flat_ts * inter;
        float acc = 0.0f;
        for (int b = b_in_w; b < nb; b += 8) {
            const uint8_t* bd = row + b * 36;
            const float dd = fc_e4m3_to_f32(bd[sub]);
            const uint32_t* qdp = (const uint32_t*)(bd + 4 + 8 * sub);
            __half2 w[8];
            fc_nvfp4_decode_h2(qdp[0], qdp[1], w);
            acc += dd * fc_nvfp4_f32_dot16(w, h_vec + (b << 6) + (sub << 4));
        }
        const float val = fc_warp_sum(acc) * s_down * s_wts[0];
        if (lane == 0) tmp_out[(size_t)flat_ts * N + j] = val;
        return;
    }

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    for (int b = b_in_w; b < nb; b += 8) {
        const uint8_t* bd = row + b * 36;
        const float dd = fc_e4m3_to_f32(bd[sub]);
        const uint32_t* qdp = (const uint32_t*)(bd + 4 + 8 * sub);
        __half2 w[8];
        fc_nvfp4_decode_h2(qdp[0], qdp[1], w);
        const int h_off = (b << 6) + (sub << 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < cnt) {
                const int flat_ts = (int)s_toks[i] * top_k + (int)s_slots[i];
                acc[i] += dd * fc_nvfp4_f32_dot16(w, h_in + (size_t)flat_ts * inter + h_off);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < cnt) {
            const float val = fc_warp_sum(acc[i]) * s_down * s_wts[i];
            if (lane == 0) {
                const int flat_ts = (int)s_toks[i] * top_k + (int)s_slots[i];
                tmp_out[(size_t)flat_ts * N + j] = val;
            }
        }
    }
}

// ======================== PREFILL DEQUANT-TO-FP16 KERNELS ========================

static __global__ void k_pf_dequant_row_i8_f16(
    const uint8_t* __restrict__ src, __half* __restrict__ dst, int N, int K
) {
    const int row = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (row >= N || col >= K) return;
    const size_t stride = (size_t)K + 16;
    const uint8_t* rp = src + (size_t)row * stride;
    const float sc = *(const float*)(rp + K);
    const uint32_t pack = *(const uint32_t*)(rp + col);
    __half* out = dst + (size_t)row * K + col;
    const float f0 = (float)(int8_t)(pack & 0xFFu) * sc;
    const float f1 = (float)(int8_t)((pack >> 8) & 0xFFu) * sc;
    const float f2 = (float)(int8_t)((pack >> 16) & 0xFFu) * sc;
    const float f3 = (float)(int8_t)((pack >> 24) & 0xFFu) * sc;
    ((__half2*)out)[0] = __floats2half2_rn(f0, f1);
    ((__half2*)out)[1] = __floats2half2_rn(f2, f3);
}

static __global__ void k_pf_dequant_row_fp8_f16(
    const uint8_t* __restrict__ src, __half* __restrict__ dst, int N, int K
) {
    const int row = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (row >= N || col >= K) return;
    const size_t stride = (size_t)K + 16;
    const uint8_t* rp = src + (size_t)row * stride;
    const float sc = fc_bf16_bits_to_f32(*(const uint16_t*)(rp + K));
    const uint32_t pack = *(const uint32_t*)(rp + col);
    const float2 a = fc_e4m3x2_to_f32x2((uint16_t)(pack & 0xFFFFu));
    const float2 b = fc_e4m3x2_to_f32x2((uint16_t)(pack >> 16));
    __half* out = dst + (size_t)row * K + col;
    ((__half2*)out)[0] = __floats2half2_rn(a.x * sc, a.y * sc);
    ((__half2*)out)[1] = __floats2half2_rn(b.x * sc, b.y * sc);
}

// ======================== OPT-B1/B2: SMEM-TILED HALF2-COMPUTE / FP32-ACC ROW_FP8 ========================

static __device__ __forceinline__ float fc_halfwarp_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

// OPT-B1: SMEM-tiled RowFp8 GEMM for hc_down (N=256, K=8192, M<=8)
// 4 warps = 4 rows/CTA -> 64 CTAs saturate all 70-84 SMs while cutting xn L2 traffic by 4x!
// Uses uint4 16-byte coalesced weight loads + SM120a cvt.rn.f16x2.e4m3x2 + __hfma2 -> FP32 acc!
// Grid: (ceil(N/4), 1), Block: (32, 4)
template <int TM>
static __global__ void k_gemm_row_fp8_tile8_smem(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int N, int K
) {
    __shared__ __align__(16) __half2 s_x[TM][256]; // TM x 512 fp16 = 8 KiB
    const int wid = threadIdx.y;     // 0..3
    const int lane = threadIdx.x;    // 0..31
    const int tid = wid * 32 + lane; // 0..127
    const int row_idx = blockIdx.x * 4 + wid;
    const uint8_t* row = (row_idx < N) ? (W + (size_t)row_idx * row_stride) : nullptr;

    float acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 512) {
        // 128 threads load 512 floats (float4 per thread -> 2 half2s) per active token into SMEM
        for (int i = 0; i < M; ++i) {
            const float4 xv = *(const float4*)(x + (size_t)i * K + k0 + tid * 4);
            s_x[i][tid * 2 + 0] = __floats2half2_rn(xv.x, xv.y);
            s_x[i][tid * 2 + 1] = __floats2half2_rn(xv.z, xv.w);
        }
        __syncthreads();

        if (row != nullptr) {
            const uint4 w16 = *(const uint4*)(row + k0 + lane * 16);
            const __half2 h0 = fc_e4m3x2_to_h2((uint16_t)(w16.x & 0xFFFFu));
            const __half2 h1 = fc_e4m3x2_to_h2((uint16_t)(w16.x >> 16));
            const __half2 h2 = fc_e4m3x2_to_h2((uint16_t)(w16.y & 0xFFFFu));
            const __half2 h3 = fc_e4m3x2_to_h2((uint16_t)(w16.y >> 16));
            const __half2 h4 = fc_e4m3x2_to_h2((uint16_t)(w16.z & 0xFFFFu));
            const __half2 h5 = fc_e4m3x2_to_h2((uint16_t)(w16.z >> 16));
            const __half2 h6 = fc_e4m3x2_to_h2((uint16_t)(w16.w & 0xFFFFu));
            const __half2 h7 = fc_e4m3x2_to_h2((uint16_t)(w16.w >> 16));

            const int x_base = lane * 8;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (i < M) {
                    const uint4 xb0 = *(const uint4*)(&s_x[i][x_base]);
                    const uint4 xb1 = *(const uint4*)(&s_x[i][x_base + 4]);
                    __half2 p = __hmul2(h0, *reinterpret_cast<const __half2*>(&xb0.x));
                    p = __hfma2(h1, *reinterpret_cast<const __half2*>(&xb0.y), p);
                    p = __hfma2(h2, *reinterpret_cast<const __half2*>(&xb0.z), p);
                    p = __hfma2(h3, *reinterpret_cast<const __half2*>(&xb0.w), p);
                    p = __hfma2(h4, *reinterpret_cast<const __half2*>(&xb1.x), p);
                    p = __hfma2(h5, *reinterpret_cast<const __half2*>(&xb1.y), p);
                    p = __hfma2(h6, *reinterpret_cast<const __half2*>(&xb1.z), p);
                    p = __hfma2(h7, *reinterpret_cast<const __half2*>(&xb1.w), p);
                    const float2 pf = __half22float2(p);
                    acc[i] += pf.x + pf.y;
                }
            }
        }
        __syncthreads();
    }

    if (row != nullptr) {
        const float scale = fc_bf16_bits_to_f32(*(const uint16_t*)(row + K));
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < M) {
                const float val = fc_warp_sum(acc[i]) * scale;
                if (lane == 0) y[(size_t)i * N + row_idx] = val;
            }
        }
    }
}

// OPT-D4: 256-CTA x 4-warp (8 rows/CTA) uint4 RowFp8 hc_up + coalesced xn + parallel fast sigmoid
// Grid: (ceil(embd/8), 1) = (256, 1), Block: (32, 4) -> smooth wave balance on 70/84 SMs!
template <int TM>
static __global__ void k_hc_up_pre_mix_row_fp8_fast(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int M, int embd, int hc
) {
    __shared__ __align__(16) __half2 s_lo[TM][128]; // TM x 256 fp16 = max 4 KiB
    __shared__ float s_dot[TM][8];                  // 8 rows x TM tokens = max 256 B
    __shared__ float s_sum[TM][8];                  // 8 rows x TM tokens = max 256 B
    const int wid = threadIdx.y;      // 0..3
    const int lane = threadIdx.x;     // 0..31
    const int tid = wid * 32 + lane;  // 0..127

    // All 128 threads cooperatively load s_lo[0..M-1][0..127]
    for (int i = 0; i < M; ++i) {
        const float2 lv = *(const float2*)(lo + (size_t)i * 256 + tid * 2);
        s_lo[i][tid] = __floats2half2_rn(lv.x, lv.y);
    }
    if (tid < TM * 8) {
        s_sum[tid >> 3][tid & 7] = 0.0f;
    }
    __syncthreads();

    const int half_w = lane >> 4;     // 0 or 1 -> 2 rows/warp = 8 rows/CTA
    const int sub_lane = lane & 15;   // 0..15 -> 16B/lane (16*16 = 256)
    const int r_loc = wid * 2 + half_w; // 0..7
    const int d_base = blockIdx.x * 8;
    const int d_idx = d_base + r_loc;
    const int k_off = sub_lane * 16;
    const int x_base = sub_lane * 8;

    const int c_tok = tid >> 3;       // 0..15 (active when < M)
    const int c_r = tid & 7;          // 0..7 (contiguous d_idx -> 100% coalesced xn load!)
    const int c_d = d_base + c_r;

    for (int c = 0; c < hc; ++c) {
        if (d_idx < embd) {
            const size_t row_idx = (size_t)c * embd + d_idx;
            const uint8_t* row = W_up + row_idx * row_stride;
            const uint4 w16 = *(const uint4*)(row + k_off);
            const __half2 h0 = fc_e4m3x2_to_h2((uint16_t)(w16.x & 0xFFFFu));
            const __half2 h1 = fc_e4m3x2_to_h2((uint16_t)(w16.x >> 16));
            const __half2 h2 = fc_e4m3x2_to_h2((uint16_t)(w16.y & 0xFFFFu));
            const __half2 h3 = fc_e4m3x2_to_h2((uint16_t)(w16.y >> 16));
            const __half2 h4 = fc_e4m3x2_to_h2((uint16_t)(w16.z & 0xFFFFu));
            const __half2 h5 = fc_e4m3x2_to_h2((uint16_t)(w16.z >> 16));
            const __half2 h6 = fc_e4m3x2_to_h2((uint16_t)(w16.w & 0xFFFFu));
            const __half2 h7 = fc_e4m3x2_to_h2((uint16_t)(w16.w >> 16));
            const float scale = fc_bf16_bits_to_f32(*(const uint16_t*)(row + 256));

#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (TM == 1 || i < M) {
                    const uint4 xb0 = *(const uint4*)(&s_lo[i][x_base]);
                    const uint4 xb1 = *(const uint4*)(&s_lo[i][x_base + 4]);
                    __half2 p = __hmul2(h0, *reinterpret_cast<const __half2*>(&xb0.x));
                    p = __hfma2(h1, *reinterpret_cast<const __half2*>(&xb0.y), p);
                    p = __hfma2(h2, *reinterpret_cast<const __half2*>(&xb0.z), p);
                    p = __hfma2(h3, *reinterpret_cast<const __half2*>(&xb0.w), p);
                    p = __hfma2(h4, *reinterpret_cast<const __half2*>(&xb1.x), p);
                    p = __hfma2(h5, *reinterpret_cast<const __half2*>(&xb1.y), p);
                    p = __hfma2(h6, *reinterpret_cast<const __half2*>(&xb1.z), p);
                    p = __hfma2(h7, *reinterpret_cast<const __half2*>(&xb1.w), p);
                    const float2 pf = __half22float2(p);
                    const float dot = fc_halfwarp_sum(pf.x + pf.y) * scale;
                    if (sub_lane == 0) s_dot[i][r_loc] = dot;
                }
            }
        }
        __syncthreads();
        if (c_tok < M && c_d < embd) {
            const float dot = s_dot[c_tok][c_r];
            const float sig = fc_sigmoid(dot);
            const size_t xn_idx = ((size_t)c_tok * hc + c) * embd + c_d;
            s_sum[c_tok][c_r] += xn[xn_idx] * sig;
        }
        __syncthreads();
    }

    if (c_tok < M && c_d < embd) {
        mixed[(size_t)c_tok * embd + c_d] = s_sum[c_tok][c_r] * (1.0f / (float)hc);
    }
}

// ======================== OPT-A1/A2: SPECIALIZED TP=2 NVFP4 MoE KERNELS ========================

static __device__ __forceinline__ float fc_nvfp4_f32_dot16_f2(
    const float2 w[8], const float* __restrict__ xs
) {
    const float4 xlo0 = *(const float4*)(xs + 0);
    const float4 xlo1 = *(const float4*)(xs + 4);
    const float4 xhi0 = *(const float4*)(xs + 8);
    const float4 xhi1 = *(const float4*)(xs + 12);
    return w[0].x * xlo0.x + w[0].y * xhi0.x
         + w[1].x * xlo0.y + w[1].y * xhi0.y
         + w[2].x * xlo0.z + w[2].y * xhi0.z
         + w[3].x * xlo0.w + w[3].y * xhi0.w
         + w[4].x * xlo1.x + w[4].y * xhi1.x
         + w[5].x * xlo1.y + w[5].y * xhi1.y
         + w[6].x * xlo1.z + w[6].y * xhi1.z
         + w[7].x * xlo1.w + w[7].y * xhi1.w;
}

static __device__ __forceinline__ void fc_nvfp4_decode_f2(uint32_t q0, uint32_t q1, float2 w[8]) {
    __half2 h[8];
    fc_nvfp4_decode_h2(q0, q1, h);
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = __half22float2(h[i]);
}

// OPT-D1b: 128-row/CTA FP16x2 SIMD TP=2 (inter==256) Grouped NVFP4 MoE Down! (1.83x faster, cos=1.000000, 0 spills)
// - Uses native __hfma2 directly on cvt.rn.f16x2.e2m1x2 with per-token >2048 outlier guard on BOTH cnt==1 and cnt>=2!
// - Halves SMEM (4 KiB __half2) and cuts CTA grid in half (16x64) for 2x less s_h reload traffic!
// Grid: (ceil(N/128), 64), Block: (32, 8)
// Each half lane sums eight products with |weight| <= 6. At 1024
// the absolute sum is at most 49152, safely below the FP16 limit.
static constexpr float FC_MOE_DOWN_H_LIMIT = 1024.f;
static __global__ void __launch_bounds__(256) k_moe_down_nvfp4_grouped_k256(
    const uint8_t* __restrict__ W_down, size_t down_exp_stride, size_t down_rb,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
    const MoeGroupMeta* __restrict__ meta,
    float* __restrict__ tmp_out,
    int top_k, int N
) {
    const int u_idx = blockIdx.y;
    if (u_idx >= meta->n_unique) return;

    __shared__ int s_exp_id;
    __shared__ int s_cnt;
    __shared__ uint8_t s_toks[8];
    __shared__ uint8_t s_slots[8];
    __shared__ float s_wts[8];
    __shared__ float s_hsc[8][16];
    __shared__ __align__(16) __half2 s_h[8][128]; // 4 KiB pair-packed (lo, hi)

    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;

    if (tid == 0) {
        s_exp_id = meta->exp_id[u_idx];
        s_cnt = (int)meta->count[u_idx];
    }
    if (tid < 8) {
        const uint8_t t = meta->toks[u_idx][tid];
        const uint8_t sl = meta->slots[u_idx][tid];
        s_toks[tid]  = t;
        s_slots[tid] = sl;
        s_wts[tid]   = (tid < meta->count[u_idx]) ? expert_weights[(size_t)t * top_k + sl] : 0.0f;
    }
    __syncthreads();

    const int cnt = s_cnt;
    const int half_w = lane >> 4;      // 0 or 1
    const int sub_lane = lane & 15;    // 0..15 -> b = sub_lane>>2, sub = sub_lane&3
    const int b = sub_lane >> 2;
    const int sub = sub_lane & 3;
    const int j_base = blockIdx.x * 128 + wid * 2 + half_w;

    const uint8_t* d_exp = W_down + (size_t)s_exp_id * down_exp_stride;
    const float s_down = *(const float*)d_exp;

    if (cnt == 1) {
        const size_t tslot = (size_t)s_toks[0] * top_k + s_slots[0];
        const float* hp = h_in + tslot * 256 + (b << 6) + (sub << 4);
        const float4 xlo0 = *(const float4*)(hp + 0);
        const float4 xlo1 = *(const float4*)(hp + 4);
        const float4 xhi0 = *(const float4*)(hp + 8);
        const float4 xhi1 = *(const float4*)(hp + 12);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(xlo0.x), fabsf(xlo0.y)), fmaxf(fabsf(xlo0.z), fabsf(xlo0.w))),
                           fmaxf(fmaxf(fabsf(xlo1.x), fabsf(xlo1.y)), fmaxf(fabsf(xlo1.z), fabsf(xlo1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fmaxf(fabsf(xhi0.x), fabsf(xhi0.y)), fmaxf(fabsf(xhi0.z), fabsf(xhi0.w))),
                                 fmaxf(fmaxf(fabsf(xhi1.x), fabsf(xhi1.y)), fmaxf(fabsf(xhi1.z), fabsf(xhi1.w)))));
        const float hsc = (amax > FC_MOE_DOWN_H_LIMIT) ? (amax * (1.0f / FC_MOE_DOWN_H_LIMIT)) : 1.0f;
        const float ihsc = (amax > FC_MOE_DOWN_H_LIMIT) ? (FC_MOE_DOWN_H_LIMIT / amax) : 1.0f;
        const __half2 xh0 = __floats2half2_rn(xlo0.x * ihsc, xhi0.x * ihsc);
        const __half2 xh1 = __floats2half2_rn(xlo0.y * ihsc, xhi0.y * ihsc);
        const __half2 xh2 = __floats2half2_rn(xlo0.z * ihsc, xhi0.z * ihsc);
        const __half2 xh3 = __floats2half2_rn(xlo0.w * ihsc, xhi0.w * ihsc);
        const __half2 xh4 = __floats2half2_rn(xlo1.x * ihsc, xhi1.x * ihsc);
        const __half2 xh5 = __floats2half2_rn(xlo1.y * ihsc, xhi1.y * ihsc);
        const __half2 xh6 = __floats2half2_rn(xlo1.z * ihsc, xhi1.z * ihsc);
        const __half2 xh7 = __floats2half2_rn(xlo1.w * ihsc, xhi1.w * ihsc);
        const float s_tot = s_down * s_wts[0];
        float* out_row = tmp_out + tslot * N;

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int j = j_base + r * 16;
            if (j < N) {
                const uint8_t* bd = d_exp + 16 + (size_t)j * down_rb + b * 36;
                const float dd = fc_e4m3_to_f32(bd[sub]) * hsc;
                const uint32_t* qdp = (const uint32_t*)(bd + 4 + 8 * sub);
                __half2 wh[8];
                fc_nvfp4_decode_h2(qdp[0], qdp[1], wh);
                __half2 acc = __hmul2(wh[0], xh0);
                acc = __hfma2(wh[1], xh1, acc);
                acc = __hfma2(wh[2], xh2, acc);
                acc = __hfma2(wh[3], xh3, acc);
                acc = __hfma2(wh[4], xh4, acc);
                acc = __hfma2(wh[5], xh5, acc);
                acc = __hfma2(wh[6], xh6, acc);
                acc = __hfma2(wh[7], xh7, acc);
                const float2 af = __half22float2(acc);
                const float val = fc_halfwarp_sum((af.x + af.y) * dd) * s_tot;
                if (sub_lane == 0) out_row[j] = val;
            }
        }
        return;
    }

    // cnt >= 2: each warp wid < cnt packs one token (32 lanes x 8 floats = 256 floats) with outlier guard!
    if (wid < cnt) {
        const float* hp = h_in + ((size_t)s_toks[wid] * top_k + s_slots[wid]) * 256;
        // Each lane handles 4 pairs: (sb = lane>>1, j8 = (lane&1)*4 + p) -> 32 lanes * 4 pairs = 128 pairs!
        const int sb = lane >> 1;          // 0..15
        const int j_base4 = (lane & 1) * 4;
        const int lo_off = (sb << 4) + j_base4;
        const float4 vlo = *reinterpret_cast<const float4*>(hp + lo_off);
        const float4 vhi = *reinterpret_cast<const float4*>(hp + lo_off + 8);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(vlo.x), fabsf(vlo.y)), fmaxf(fabsf(vlo.z), fabsf(vlo.w))),
                           fmaxf(fmaxf(fabsf(vhi.x), fabsf(vhi.y)), fmaxf(fabsf(vhi.z), fabsf(vhi.w))));
        // Match the singleton kernel's contiguous 16-element scaling.
        // Sharing an expert with a later row must not change this token.
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float hsc = (amax > FC_MOE_DOWN_H_LIMIT) ? (amax * (1.0f / FC_MOE_DOWN_H_LIMIT)) : 1.0f;
        const float ihsc = (amax > FC_MOE_DOWN_H_LIMIT) ? (FC_MOE_DOWN_H_LIMIT / amax) : 1.0f;
        if (j_base4 == 0) s_hsc[wid][sb] = hsc;
        const int dst = sb * 8 + j_base4;
        s_h[wid][dst + 0] = __floats2half2_rn(vlo.x * ihsc, vhi.x * ihsc);
        s_h[wid][dst + 1] = __floats2half2_rn(vlo.y * ihsc, vhi.y * ihsc);
        s_h[wid][dst + 2] = __floats2half2_rn(vlo.z * ihsc, vhi.z * ihsc);
        s_h[wid][dst + 3] = __floats2half2_rn(vlo.w * ihsc, vhi.w * ihsc);
    }
    __syncthreads();

    const int h_pair_off = sub_lane * 8;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int j = j_base + r * 16;
        if (j >= N) continue;
        const uint8_t* bd = d_exp + 16 + (size_t)j * down_rb + b * 36;
        const float dd = fc_e4m3_to_f32(bd[sub]);
        const uint32_t* qdp = (const uint32_t*)(bd + 4 + 8 * sub);
        __half2 wh[8];
        fc_nvfp4_decode_h2(qdp[0], qdp[1], wh);

        for (int i = 0; i < cnt; ++i) {
            const uint4 xv0 = *reinterpret_cast<const uint4*>(&s_h[i][h_pair_off]);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(&s_h[i][h_pair_off + 4]);
            const __half2* xh0 = reinterpret_cast<const __half2*>(&xv0);
            const __half2* xh1 = reinterpret_cast<const __half2*>(&xv1);
            __half2 acc = __hmul2(wh[0], xh0[0]);
            acc = __hfma2(wh[1], xh0[1], acc);
            acc = __hfma2(wh[2], xh0[2], acc);
            acc = __hfma2(wh[3], xh0[3], acc);
            acc = __hfma2(wh[4], xh1[0], acc);
            acc = __hfma2(wh[5], xh1[1], acc);
            acc = __hfma2(wh[6], xh1[2], acc);
            acc = __hfma2(wh[7], xh1[3], acc);
            const float2 af = __half22float2(acc);
            const float scale = dd * s_hsc[i][sub_lane];
            const float val = fc_halfwarp_sum((af.x + af.y) * scale) * (s_down * s_wts[i]);
            if (sub_lane == 0) {
                tmp_out[((size_t)s_toks[i] * top_k + s_slots[i]) * N + j] = val;
            }
        }
    }
}

// OPT-A1b: Specialized TP=2 (inter == 256) M=1 NVFP4 MoE Down+Combine (2 output rows per CTA -> 100% lane utilization!)
// Grid: (ceil(N/2), M), Block: (32, 8)
static __global__ void k_moe_down_combine_nvfp4_k256_gen(
    const uint8_t* __restrict__ W_down, size_t down_exp_stride, size_t down_rb,
    const float* __restrict__ h_in,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalar,
    float* __restrict__ y_out,
    int top_k, int N
) {
    const int lane = threadIdx.x;
    const int k_slot = threadIdx.y;
    const int half_w = lane >> 4;   // 0 or 1
    const int sub_lane = lane & 15; // 0..15
    const int j = blockIdx.x * 2 + half_w;
    const int tok = blockIdx.y;
    __shared__ float s_part[2][8];

    float val = 0.0f;
    if (k_slot < top_k && j < N) {
        const int exp_id = expert_ids[(size_t)tok * top_k + k_slot];
        const float wt = expert_weights[(size_t)tok * top_k + k_slot];
        const uint8_t* d_exp = W_down + (size_t)exp_id * down_exp_stride;
        const float s_down = *(const float*)d_exp;
        const uint8_t* row = d_exp + 16 + (size_t)j * down_rb;
        const float* h_vec = h_in + ((size_t)tok * top_k + k_slot) * 256;

        const int b = sub_lane >> 2;
        const int sub = sub_lane & 3;
        const uint8_t* bd = row + b * 36;
        const float dd = fc_e4m3_to_f32(bd[sub]);
        const uint32_t* qdp = (const uint32_t*)(bd + 4 + 8 * sub);
        float2 w[8];
        fc_nvfp4_decode_f2(qdp[0], qdp[1], w);
        val = fc_halfwarp_sum(dd * fc_nvfp4_f32_dot16_f2(w, h_vec + (b << 6) + (sub << 4))) * s_down * wt;
    }
    if (sub_lane == 0) s_part[half_w][k_slot] = val;
    __syncthreads();
    if (k_slot == 0 && sub_lane == 0 && j < N) {
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < top_k) tot += s_part[half_w][k];
        }
        y_out[(size_t)tok * N + j] = tot + shexp_out[(size_t)tok * N + j] * shexp_gate_scalar[tok];
    }
}

// OPT-C2b-exact: Half2 Pair-Packed SMEM (8 KiB -> 2x occupancy!) + Exact FP32 FMA Grouped NVFP4 MoE Gate+Up!
// Grid: (ceil(inter/8), 64), Block: (32, 8)
// OPT-D3: Pair-Packed __half2 SMEM (8 KiB) + hardware __hfma2 16-elem sub-block dot -> exact FP32 cross-block acc!
// Input x is RMS-normalized sigmoid-gated (bounded ~[-5, 5]), weights in [-6, 6] -> 16-elem __hfma2 CANNOT overflow FP16!
// Cuts 48 F2F + 32 FFMA down to 8 packed __hfma2 per block, 0 bytes stack frame, ~44 regs -> high occupancy!
// Grid: (ceil(inter/8), 64), Block: (32, 8)
template<bool PACKED>
static __global__ void k_moe_gate_up_nvfp4_grouped_smem(
    const uint8_t* __restrict__ W_gate, size_t gate_exp_stride, size_t gate_rb,
    const uint8_t* __restrict__ W_up,   size_t up_exp_stride,   size_t up_rb,
    const float* __restrict__ x, const __half2* __restrict__ packed,
    const MoeGroupMeta* __restrict__ meta,
    float* __restrict__ h_out,
    int top_k, int inter, int K
) {
    const int u_idx = blockIdx.y;
    if (u_idx >= meta->n_unique) return;

    __shared__ int s_exp_id;
    __shared__ int s_cnt;
    __shared__ uint8_t s_toks[8];
    __shared__ uint8_t s_slots[8];
    __shared__ __align__(16) __half2 s_x[8][256]; // 8 KiB: 8 tokens x 512 elems pair-packed (lo, hi)!

    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;

    if (tid == 0) {
        s_exp_id = meta->exp_id[u_idx];
        s_cnt = (int)meta->count[u_idx];
    }
    if (tid < 8) {
        s_toks[tid]  = meta->toks[u_idx][tid];
        s_slots[tid] = meta->slots[u_idx][tid];
    }
    __syncthreads();

    const int exp_id = s_exp_id;
    const int cnt = s_cnt;
    const int j = blockIdx.x * 8 + wid;

    const uint8_t* g_exp = W_gate + (size_t)exp_id * gate_exp_stride;
    const uint8_t* u_exp = W_up   + (size_t)exp_id * up_exp_stride;
    const float s_gate = *(const float*)g_exp;
    const float s_up   = *(const float*)u_exp;
    const uint8_t* row_g = (j < inter) ? (g_exp + 16 + (size_t)j * gate_rb) : nullptr;
    const uint8_t* row_u = (j < inter) ? (u_exp + 16 + (size_t)j * up_rb)   : nullptr;

    const int nb = K >> 6;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;
    const int load_sb = tid >> 3;
    const int load_j8 = tid & 7;
    const int load_lo = (load_sb << 4) + load_j8;
    const int x_pair_off = lane * 8;

    float acc_g[8] = {0,0,0,0,0,0,0,0};
    float acc_u[8] = {0,0,0,0,0,0,0,0};

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int k_base = b0 << 6;
        if constexpr (!PACKED) {
            for (int i = 0; i < cnt; ++i) {
                const float* xp = x + (size_t)s_toks[i] * K + k_base;
                s_x[i][tid] = __floats2half2_rn(xp[load_lo], xp[load_lo + 8]);
            }
            __syncthreads();
        }

        if (row_g != nullptr) {
            const int b = b0 + b_in_w;
            __half2 wg[8], wu[8];
            const uint8_t* bg = row_g + b * 36;
            const float dg = fc_e4m3_to_f32(bg[sub]);
            const uint32_t* qgp = (const uint32_t*)(bg + 4 + 8 * sub);
            fc_nvfp4_decode_h2(qgp[0], qgp[1], wg);

            const uint8_t* bu = row_u + b * 36;
            const float du = fc_e4m3_to_f32(bu[sub]);
            const uint32_t* qup = (const uint32_t*)(bu + 4 + 8 * sub);
            fc_nvfp4_decode_h2(qup[0], qup[1], wu);

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < cnt) {
                    const __half2* pairs = PACKED
                        ? packed + ((size_t)s_toks[i] * K + k_base) / 2 + x_pair_off
                        : &s_x[i][x_pair_off];
                    const uint4* xp = reinterpret_cast<const uint4*>(pairs);
                    const uint4 x0 = xp[0];
                    const uint4 x1 = xp[1];
                    const __half2 h0 = *reinterpret_cast<const __half2*>(&x0.x);
                    const __half2 h1 = *reinterpret_cast<const __half2*>(&x0.y);
                    const __half2 h2 = *reinterpret_cast<const __half2*>(&x0.z);
                    const __half2 h3 = *reinterpret_cast<const __half2*>(&x0.w);
                    const __half2 h4 = *reinterpret_cast<const __half2*>(&x1.x);
                    const __half2 h5 = *reinterpret_cast<const __half2*>(&x1.y);
                    const __half2 h6 = *reinterpret_cast<const __half2*>(&x1.z);
                    const __half2 h7 = *reinterpret_cast<const __half2*>(&x1.w);

                    __half2 pg = __hmul2(wg[0], h0);
                    pg = __hfma2(wg[1], h1, pg);
                    pg = __hfma2(wg[2], h2, pg);
                    pg = __hfma2(wg[3], h3, pg);
                    pg = __hfma2(wg[4], h4, pg);
                    pg = __hfma2(wg[5], h5, pg);
                    pg = __hfma2(wg[6], h6, pg);
                    pg = __hfma2(wg[7], h7, pg);
                    const float2 fg = __half22float2(pg);
                    acc_g[i] += dg * (fg.x + fg.y);

                    __half2 pu = __hmul2(wu[0], h0);
                    pu = __hfma2(wu[1], h1, pu);
                    pu = __hfma2(wu[2], h2, pu);
                    pu = __hfma2(wu[3], h3, pu);
                    pu = __hfma2(wu[4], h4, pu);
                    pu = __hfma2(wu[5], h5, pu);
                    pu = __hfma2(wu[6], h6, pu);
                    pu = __hfma2(wu[7], h7, pu);
                    const float2 fu = __half22float2(pu);
                    acc_u[i] += du * (fu.x + fu.y);
                }
            }
        }
        if constexpr (!PACKED) __syncthreads();
    }

    if (row_g != nullptr) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < cnt) {
                const float g = fc_warp_sum(acc_g[i]) * s_gate;
                const float uv = fc_warp_sum(acc_u[i]) * s_up;
                if (lane == 0) {
                    h_out[((size_t)s_toks[i] * top_k + s_slots[i]) * inter + j] = fc_silu(g) * uv;
                }
            }
        }
    }
}

// ======================== OPT-C2: 256-CTA ZERO-SYNC FP8 x FP16(L2) HC_DOWN ========================
// Grid: (N, 1), Block: (32, 4) -> 256 CTAs (3.6 CTAs/SM!), ZERO __syncthreads() in K loop!
// Reads uint4 (16B) FP8 weights + uint4 (16B) L2-resident FP16 x -> __hfma2 -> FP32 acc!
static __device__ __forceinline__ __nv_bfloat162 fc_e4m3x2_to_bf16x2(uint16_t b2) {
    const float2 f = fc_e4m3x2_to_f32x2(b2);
    return __floats2bfloat162_rn(f.x, f.y);
}

template <int TM, int N_WARPS, bool HC_SILU>
static __global__ void k_gemm_row_fp8_h2_256cta(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const __nv_bfloat16* __restrict__ x_bf16,
    float* __restrict__ y,
    int M, int N, int K, float inv_hc
) {
    const int row_idx = blockIdx.x;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const uint8_t* row = W + (size_t)row_idx * row_stride;

    float acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

    const int step = N_WARPS * 32 * 16;
    for (int k = (wid * 32 + lane) * 16; k < K; k += step) {
        const uint4 w16 = *(const uint4*)(row + k);
        const __nv_bfloat162 h0 = fc_e4m3x2_to_bf16x2((uint16_t)(w16.x & 0xFFFFu));
        const __nv_bfloat162 h1 = fc_e4m3x2_to_bf16x2((uint16_t)(w16.x >> 16));
        const __nv_bfloat162 h2 = fc_e4m3x2_to_bf16x2((uint16_t)(w16.y & 0xFFFFu));
        const __nv_bfloat162 h3 = fc_e4m3x2_to_bf16x2((uint16_t)(w16.y >> 16));
        const __nv_bfloat162 h4 = fc_e4m3x2_to_bf16x2((uint16_t)(w16.z & 0xFFFFu));
        const __nv_bfloat162 h5 = fc_e4m3x2_to_bf16x2((uint16_t)(w16.z >> 16));
        const __nv_bfloat162 h6 = fc_e4m3x2_to_bf16x2((uint16_t)(w16.w & 0xFFFFu));
        const __nv_bfloat162 h7 = fc_e4m3x2_to_bf16x2((uint16_t)(w16.w >> 16));
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (TM == 1 || i < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_bf16 + (size_t)i * K + k);
                const uint4 xb0 = xp[0];
                const uint4 xb1 = xp[1];
                __nv_bfloat162 p = __hmul2(h0, *reinterpret_cast<const __nv_bfloat162*>(&xb0.x));
                p = __hfma2(h1, *reinterpret_cast<const __nv_bfloat162*>(&xb0.y), p);
                p = __hfma2(h2, *reinterpret_cast<const __nv_bfloat162*>(&xb0.z), p);
                p = __hfma2(h3, *reinterpret_cast<const __nv_bfloat162*>(&xb0.w), p);
                p = __hfma2(h4, *reinterpret_cast<const __nv_bfloat162*>(&xb1.x), p);
                p = __hfma2(h5, *reinterpret_cast<const __nv_bfloat162*>(&xb1.y), p);
                p = __hfma2(h6, *reinterpret_cast<const __nv_bfloat162*>(&xb1.z), p);
                p = __hfma2(h7, *reinterpret_cast<const __nv_bfloat162*>(&xb1.w), p);
                const float2 pf = __bfloat1622float2(p);
                acc[i] += pf.x + pf.y;
            }
        }
    }
    __shared__ float s_w[N_WARPS][TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (TM == 1 || i < M) {
            const float ws = fc_warp_sum(acc[i]);
            if (lane == 0) s_w[wid][i] = ws;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < TM && (TM == 1 || lane < M)) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) tot += s_w[w][lane];
        const float scale = fc_bf16_bits_to_f32(*(const uint16_t*)(row + K));
        const float projected = tot * scale;
        y[(size_t)lane * N + row_idx] = HC_SILU ? fc_silu(projected * inv_hc) : projected;
    }
}

// OPT-C3: Zero-atomicAdd 2D BF16 GEMM (1 CTA per (row, tok)) for tiny-N hc_inject (N=4, M=1..8 -> 4..32 CTAs!)
// Grid: (N, M), Block: (32, 8)
static __global__ void k_gemm_bf16_wide_det_2d(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K
) {
    const int row_idx = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const uint16_t* row = W + (size_t)row_idx * K;
    const float* xt = x + (size_t)tok * K;

    float acc = 0.0f;
    const int step = 8 * 32 * 8;
    for (int k = (wid * 32 + lane) * 8; k < K; k += step) {
        const uint4 w8 = *(const uint4*)(row + k);
        const float4 x0 = *(const float4*)(xt + k);
        const float4 x1 = *(const float4*)(xt + k + 4);
        acc += __uint_as_float((w8.x & 0xFFFFu) << 16) * x0.x
             + __uint_as_float(w8.x & 0xFFFF0000u)     * x0.y
             + __uint_as_float((w8.y & 0xFFFFu) << 16) * x0.z
             + __uint_as_float(w8.y & 0xFFFF0000u)     * x0.w
             + __uint_as_float((w8.z & 0xFFFFu) << 16) * x1.x
             + __uint_as_float(w8.z & 0xFFFF0000u)     * x1.y
             + __uint_as_float((w8.w & 0xFFFFu) << 16) * x1.z
             + __uint_as_float(w8.w & 0xFFFF0000u)     * x1.w;
    }
    __shared__ float s_w[8];
    const float ws = fc_warp_sum(acc);
    if (lane == 0) s_w[wid] = ws;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        y[(size_t)tok * N + row_idx] = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
    }
}

// OPT-C4: 128-bit int4 SMEM-tiled RowI8 GEMM (2 lanes per 32-elem Q8_1 block = 16 blocks/warp!)
// Cuts K-loop iterations & __syncthreads() in HALF and uses 128-bit LDG.E.128 weight loads!
// Requires (K & 511) == 0 (true for 2048, 4096, 8192 = 98% of all RowI8 GEMMs incl. lm_head!)
// Grid: (ceil(N/8), ceil(M/8)), Block: (32, 8)
static __global__ void k_gemm_dp4a_row_i8_tile8_smem16(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int M, int N, int K
) {
    __shared__ __align__(16) int s_qs[8][16][8]; // 4096 B
    __shared__ float s_dx[8][16];                // 512 B

    const int wid = threadIdx.y;     // 0..7
    const int lane = threadIdx.x;    // 0..31
    const int row_idx = blockIdx.x * 8 + wid;
    const int t0 = blockIdx.y * 8;
    const int m_rem = M - t0;
    const int nb = K >> 5;           // multiple of 16
    const int sub = lane & 1;        // 0 or 1 (16 bytes = 4 ints per half-block!)
    const int b_in_w = lane >> 1;    // 0..15
    const uint8_t* row = (row_idx < N) ? (W + (size_t)row_idx * row_stride) : nullptr;

    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    for (int b0 = 0; b0 < nb; b0 += 16) {
        if (wid < m_rem) {
            const FcBlockQ8_1* xb = qx + (size_t)(t0 + wid) * nb + b0 + b_in_w;
            const int* xp = (const int*)xb->qs + sub * 4;
            s_qs[wid][b_in_w][sub * 4 + 0] = xp[0];
            s_qs[wid][b_in_w][sub * 4 + 1] = xp[1];
            s_qs[wid][b_in_w][sub * 4 + 2] = xp[2];
            s_qs[wid][b_in_w][sub * 4 + 3] = xp[3];
            if (sub == 0) s_dx[wid][b_in_w] = __low2float(xb->ds);
        }
        __syncthreads();

        if (row != nullptr) {
            const int4 qw = *(const int4*)(row + (b0 + b_in_w) * 32 + sub * 16);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < m_rem) {
                    const int* sq = &s_qs[i][b_in_w][sub * 4];
                    int sumi = __dp4a(qw.x, sq[0], 0);
                    sumi     = __dp4a(qw.y, sq[1], sumi);
                    sumi     = __dp4a(qw.z, sq[2], sumi);
                    sumi     = __dp4a(qw.w, sq[3], sumi);
                    acc[i] += s_dx[i][b_in_w] * (float)sumi;
                }
            }
        }
        __syncthreads();
    }

    if (row != nullptr) {
        const float row_scale = *(const float*)(row + K);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < m_rem) {
                const float val = fc_warp_sum(acc[i]) * row_scale;
                if (lane == 0) y[(size_t)(t0 + i) * N + row_idx] = val;
            }
        }
    }
}

// ======================== OPT-D3b: 128-CTA x 4-WARP 2-ROW/CTA ZERO-SPILL RowFp8 x BF16(L2) HC_DOWN ========================
// Cuts L2 reads of x_bf16 by 2x, 0 bytes stack frame, direct e4m3->f32 + bf16->f32 bit-shift (zero f32->bf16 round-trip)!
// Grid: (N/2, 1) = (128, 1), Block: (32, 4)
static __global__ void k_gemm_row_fp8_2row(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int r0 = blockIdx.x * 2;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y; // 0..3
    const uint8_t* w0p = W + (size_t)(r0 + 0) * row_stride;
    const uint8_t* w1p = W + (size_t)(r0 + 1) * row_stride;

    float a0[8] = {0,0,0,0,0,0,0,0};
    float a1[8] = {0,0,0,0,0,0,0,0};

    const int step = 4 * 32 * 16; // 2048 -> 4 K-iters for K=8192
    for (int k = (wid * 32 + lane) * 16; k < K; k += step) {
        const uint4 wv0 = *(const uint4*)(w0p + k);
        const uint4 wv1 = *(const uint4*)(w1p + k);
        // Decode wv0 -> 8 float2 (16 regs), wv1 stays in 4 uint32 regs!
        const float2 f0 = fc_e4m3x2_to_f32x2((uint16_t)(wv0.x & 0xFFFFu));
        const float2 f1 = fc_e4m3x2_to_f32x2((uint16_t)(wv0.x >> 16));
        const float2 f2 = fc_e4m3x2_to_f32x2((uint16_t)(wv0.y & 0xFFFFu));
        const float2 f3 = fc_e4m3x2_to_f32x2((uint16_t)(wv0.y >> 16));
        const float2 f4 = fc_e4m3x2_to_f32x2((uint16_t)(wv0.z & 0xFFFFu));
        const float2 f5 = fc_e4m3x2_to_f32x2((uint16_t)(wv0.z >> 16));
        const float2 f6 = fc_e4m3x2_to_f32x2((uint16_t)(wv0.w & 0xFFFFu));
        const float2 f7 = fc_e4m3x2_to_f32x2((uint16_t)(wv0.w >> 16));
        const float2 g0 = fc_e4m3x2_to_f32x2((uint16_t)(wv1.x & 0xFFFFu));
        const float2 g1 = fc_e4m3x2_to_f32x2((uint16_t)(wv1.x >> 16));
        const float2 g2 = fc_e4m3x2_to_f32x2((uint16_t)(wv1.y & 0xFFFFu));
        const float2 g3 = fc_e4m3x2_to_f32x2((uint16_t)(wv1.y >> 16));
        const float2 g4 = fc_e4m3x2_to_f32x2((uint16_t)(wv1.z & 0xFFFFu));
        const float2 g5 = fc_e4m3x2_to_f32x2((uint16_t)(wv1.z >> 16));
        const float2 g6 = fc_e4m3x2_to_f32x2((uint16_t)(wv1.w & 0xFFFFu));
        const float2 g7 = fc_e4m3x2_to_f32x2((uint16_t)(wv1.w >> 16));

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_bf16 + (size_t)i * K + k);
                const uint4 xb0 = xp[0];
                const uint4 xb1 = xp[1];
                const float x0  = __uint_as_float((xb0.x & 0xFFFFu) << 16);
                const float x1  = __uint_as_float(xb0.x & 0xFFFF0000u);
                const float x2  = __uint_as_float((xb0.y & 0xFFFFu) << 16);
                const float x3  = __uint_as_float(xb0.y & 0xFFFF0000u);
                const float x4  = __uint_as_float((xb0.z & 0xFFFFu) << 16);
                const float x5  = __uint_as_float(xb0.z & 0xFFFF0000u);
                const float x6  = __uint_as_float((xb0.w & 0xFFFFu) << 16);
                const float x7  = __uint_as_float(xb0.w & 0xFFFF0000u);
                const float x8  = __uint_as_float((xb1.x & 0xFFFFu) << 16);
                const float x9  = __uint_as_float(xb1.x & 0xFFFF0000u);
                const float x10 = __uint_as_float((xb1.y & 0xFFFFu) << 16);
                const float x11 = __uint_as_float(xb1.y & 0xFFFF0000u);
                const float x12 = __uint_as_float((xb1.z & 0xFFFFu) << 16);
                const float x13 = __uint_as_float(xb1.z & 0xFFFF0000u);
                const float x14 = __uint_as_float((xb1.w & 0xFFFFu) << 16);
                const float x15 = __uint_as_float(xb1.w & 0xFFFF0000u);
                a0[i] += f0.x * x0 + f0.y * x1 + f1.x * x2 + f1.y * x3
                       + f2.x * x4 + f2.y * x5 + f3.x * x6 + f3.y * x7
                       + f4.x * x8 + f4.y * x9 + f5.x * x10 + f5.y * x11
                       + f6.x * x12 + f6.y * x13 + f7.x * x14 + f7.y * x15;
                a1[i] += g0.x * x0 + g0.y * x1 + g1.x * x2 + g1.y * x3
                       + g2.x * x4 + g2.y * x5 + g3.x * x6 + g3.y * x7
                       + g4.x * x8 + g4.y * x9 + g5.x * x10 + g5.y * x11
                       + g6.x * x12 + g6.y * x13 + g7.x * x14 + g7.y * x15;
            }
        }
    }

    __shared__ float s_w[2][4][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < M) {
            const float w0s = fc_warp_sum(a0[i]);
            const float w1s = fc_warp_sum(a1[i]);
            if (lane == 0) { s_w[0][wid][i] = w0s; s_w[1][wid][i] = w1s; }
        }
    }
    __syncthreads();
    if (wid < 2 && lane < M) {
        const float tot = s_w[wid][0][lane] + s_w[wid][1][lane] + s_w[wid][2][lane] + s_w[wid][3][lane];
        const float scale = fc_bf16_bits_to_f32(*(const uint16_t*)(W + (size_t)(r0 + wid) * row_stride + K));
        y[(size_t)lane * N + (r0 + wid)] = tot * scale;
    }
}

// ======================== OPT-D5: 128-bit int4 SMEM-tiled RowI8 Dense Gate+Up+SwiGLU ========================
// Replaces slow 2-warp int2 no-SMEM splitk (8.6 us -> ~2.2 us!) for shexp_gate_up (inter=256, K=2048)
// Grid: (ceil(inter/4), ceil(M/8)) = (64, 1), Block: (32, 4) -> 1 wave on BOTH 70-SM and 84-SM GPUs!
static __global__ void k_dense_gate_up_swiglu_row_i8_smem16(
    const uint8_t* __restrict__ W_gate, size_t grb,
    const uint8_t* __restrict__ W_up,   size_t urb,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ h_out,
    int M, int inter, int K
) {
    __shared__ __align__(16) int s_qs[8][16][8]; // 4096 B
    __shared__ float s_dx[8][16];                // 512 B

    const int wid = threadIdx.y;     // 0..3
    const int lane = threadIdx.x;    // 0..31
    const int j = blockIdx.x * 4 + wid;
    const int t0 = blockIdx.y * 8;
    const int m_rem = min(8, M - t0);
    const int nb = K >> 5;           // multiple of 16
    const int sub = lane & 1;        // 0 or 1 (16B = 4 ints)
    const int b_in_w = lane >> 1;    // 0..15

    const uint8_t* rg = (j < inter) ? (W_gate + (size_t)j * grb) : nullptr;
    const uint8_t* ru = (j < inter) ? (W_up   + (size_t)j * urb) : nullptr;

    float ag[8] = {0,0,0,0,0,0,0,0};
    float au[8] = {0,0,0,0,0,0,0,0};

    for (int b0 = 0; b0 < nb; b0 += 16) {
        // 4 warps load up to 8 tokens (2 passes: wid and wid+4)
        for (int ti = wid; ti < m_rem; ti += 4) {
            const FcBlockQ8_1* xb = qx + (size_t)(t0 + ti) * nb + b0 + b_in_w;
            const int* xp = (const int*)xb->qs + sub * 4;
            s_qs[ti][b_in_w][sub * 4 + 0] = xp[0];
            s_qs[ti][b_in_w][sub * 4 + 1] = xp[1];
            s_qs[ti][b_in_w][sub * 4 + 2] = xp[2];
            s_qs[ti][b_in_w][sub * 4 + 3] = xp[3];
            if (sub == 0) s_dx[ti][b_in_w] = __low2float(xb->ds);
        }
        __syncthreads();

        if (rg != nullptr) {
            const int4 qg = *(const int4*)(rg + (b0 + b_in_w) * 32 + sub * 16);
            const int4 qu = *(const int4*)(ru + (b0 + b_in_w) * 32 + sub * 16);
            for (int i = 0; i < m_rem; ++i) {
                const int* sq = &s_qs[i][b_in_w][sub * 4];
                int sg = __dp4a(qg.x, sq[0], 0);
                sg     = __dp4a(qg.y, sq[1], sg);
                sg     = __dp4a(qg.z, sq[2], sg);
                sg     = __dp4a(qg.w, sq[3], sg);
                int su = __dp4a(qu.x, sq[0], 0);
                su     = __dp4a(qu.y, sq[1], su);
                su     = __dp4a(qu.z, sq[2], su);
                su     = __dp4a(qu.w, sq[3], su);
                const float dx = s_dx[i][b_in_w];
                ag[i] += dx * (float)sg;
                au[i] += dx * (float)su;
            }
        }
        __syncthreads();
    }

    if (rg != nullptr) {
        const float sg_scale = *(const float*)(rg + K);
        const float su_scale = *(const float*)(ru + K);
        for (int i = 0; i < m_rem; ++i) {
            const float g = fc_warp_sum(ag[i]) * sg_scale;
            const float u = fc_warp_sum(au[i]) * su_scale;
            if (lane == 0) h_out[(size_t)(t0 + i) * inter + j] = fc_silu(g) * u;
        }
    }
}

// ======================== OPT-D6: Fused shexp_gate_scalar + MoE Down Reduce+Combine ========================
// Eliminates 40 standalone k_shexp_gate_scalar launches!
// Grid: (ceil(N/256), M) = (8, M), Block: (256)
static __global__ void k_moe_down_reduce_combine_fused(
    const float* __restrict__ tmp_out,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_w,
    const float* __restrict__ cur_x,
    float* __restrict__ y_out,
    int top_k, int N, int K
) {
    const int tok = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const float* x_tok = cur_x + (size_t)tok * K;

    // 256 threads cooperatively dot shexp_gate_w[K] and cur_x[tok, K] via float4 (K=2048 -> 2 float4/thread!)
    float acc = 0.0f;
    const int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(shexp_gate_w);
    const float4* x4 = reinterpret_cast<const float4*>(x_tok);
    for (int i = tid; i < k4; i += 256) {
        const float4 a = w4[i];
        const float4 b = x4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = fc_warp_sum(acc);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        s_w[0] = fc_sigmoid(tot);
    }
    __syncthreads();
    const float s_gate = s_w[0];

    const int j = blockIdx.x * 256 + tid;
    if (j >= N) return;
    float sum = 0.0f;
    const size_t base = (size_t)tok * top_k * N + j;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < top_k) sum += tmp_out[base + (size_t)k * N];
    }
    y_out[(size_t)tok * N + j] = sum + shexp_out[(size_t)tok * N + j] * s_gate;
}

// ======================== OPT-D7: Vectorized uint4 SMEM-tiled BF16 GEMM (PLE ple_key/ple_val!) ========================
// Grid: (ceil(N/8), ceil(M/8)), Block: (32, 8), requires (K & 255) == 0
static __global__ void k_gemm_bf16_tile8_smem(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int N, int K
) {
    __shared__ __align__(16) float s_x[8][256]; // 8 KiB
    const int wid = threadIdx.y;   // 0..7
    const int lane = threadIdx.x;  // 0..31
    const int row_idx = blockIdx.x * 8 + wid;
    const int t0 = blockIdx.y * 8;
    const int m_rem = min(8, M - t0);
    const uint16_t* row = (row_idx < N) ? (W + (size_t)row_idx * K) : nullptr;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int k0 = 0; k0 < K; k0 += 256) {
        if (wid < m_rem) {
            const float* xp = x + (size_t)(t0 + wid) * K + k0 + lane * 8;
            *(float4*)(&s_x[wid][lane * 8 + 0]) = *(const float4*)(xp + 0);
            *(float4*)(&s_x[wid][lane * 8 + 4]) = *(const float4*)(xp + 4);
        }
        __syncthreads();

        if (row != nullptr) {
            const uint4 w8 = *(const uint4*)(row + k0 + lane * 8);
            const float f0 = __uint_as_float((w8.x & 0xFFFFu) << 16);
            const float f1 = __uint_as_float(w8.x & 0xFFFF0000u);
            const float f2 = __uint_as_float((w8.y & 0xFFFFu) << 16);
            const float f3 = __uint_as_float(w8.y & 0xFFFF0000u);
            const float f4 = __uint_as_float((w8.z & 0xFFFFu) << 16);
            const float f5 = __uint_as_float(w8.z & 0xFFFF0000u);
            const float f6 = __uint_as_float((w8.w & 0xFFFFu) << 16);
            const float f7 = __uint_as_float(w8.w & 0xFFFF0000u);
            for (int i = 0; i < m_rem; ++i) {
                const float4 x0 = *(const float4*)(&s_x[i][lane * 8 + 0]);
                const float4 x1 = *(const float4*)(&s_x[i][lane * 8 + 4]);
                acc[i] += f0 * x0.x + f1 * x0.y + f2 * x0.z + f3 * x0.w
                        + f4 * x1.x + f5 * x1.y + f6 * x1.z + f7 * x1.w;
            }
        }
        __syncthreads();
    }

    if (row != nullptr) {
        for (int i = 0; i < m_rem; ++i) {
            const float v = fc_warp_sum(acc[i]);
            if (lane == 0) y[(size_t)(t0 + i) * N + row_idx] = v;
        }
    }
}

// ======================== OPT-E1: 16B-ALIGNED SPLIT-SCALE Q8_0_SOA (__dp4a int4) ========================
// Layout per row [K] (K multiple of 32):
//   [int8_t qs[K], __half d_f16[K/32], pad to 16B]
//   row_stride = K + (((K/32)*2 + 15) & ~15)
// 100.000% bit-identical to GGUF Q8_0, enabling 128-bit LDG.E.128 coalesced weight loads!

static __global__ void k_gemm_dp4a_q8_0_soa_tile8_smem16(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int M, int N, int K
) {
    __shared__ __align__(16) int s_qs[8][16][8]; // 4096 B
    __shared__ float s_dx[8][16];                // 512 B

    const int wid = threadIdx.y;     // 0..7
    const int lane = threadIdx.x;    // 0..31
    const int row_idx = blockIdx.x * 8 + wid;
    const int t0 = blockIdx.y * 8;
    const int m_rem = min(8, M - t0);
    const int nb = K >> 5;           // multiple of 16
    const int sub = lane & 1;        // 0 or 1 (16B = 4 ints)
    const int b_in_w = lane >> 1;    // 0..15

    const uint8_t* row = (row_idx < N) ? (W + (size_t)row_idx * row_stride) : nullptr;
    const __half* d_arr = (row != nullptr) ? reinterpret_cast<const __half*>(row + K) : nullptr;

    float acc[8] = {0,0,0,0,0,0,0,0};

    for (int b0 = 0; b0 < nb; b0 += 16) {
        if (wid < m_rem) {
            const FcBlockQ8_1* xb = qx + (size_t)(t0 + wid) * nb + b0 + b_in_w;
            const int* xp = (const int*)xb->qs + sub * 4;
            s_qs[wid][b_in_w][sub * 4 + 0] = xp[0];
            s_qs[wid][b_in_w][sub * 4 + 1] = xp[1];
            s_qs[wid][b_in_w][sub * 4 + 2] = xp[2];
            s_qs[wid][b_in_w][sub * 4 + 3] = xp[3];
            if (sub == 0) s_dx[wid][b_in_w] = __low2float(xb->ds);
        }
        __syncthreads();

        if (row != nullptr) {
            const int blk = b0 + b_in_w;
            const int4 qw = *(const int4*)(row + blk * 32 + sub * 16);
            const float dw = __half2float(d_arr[blk]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < m_rem) {
                    const int* sq = &s_qs[i][b_in_w][sub * 4];
                    int sumi = __dp4a(qw.x, sq[0], 0);
                    sumi     = __dp4a(qw.y, sq[1], sumi);
                    sumi     = __dp4a(qw.z, sq[2], sumi);
                    sumi     = __dp4a(qw.w, sq[3], sumi);
                    acc[i] += (dw * s_dx[i][b_in_w]) * (float)sumi;
                }
            }
        }
        __syncthreads();
    }

    if (row != nullptr) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < m_rem) {
                const float val = fc_warp_sum(acc[i]);
                if (lane == 0) y[(size_t)(t0 + i) * N + row_idx] = val;
            }
        }
    }
}

template <int TM, int N_WARPS>
static __global__ void k_gemm_dp4a_q8_0_soa_tile_splitk(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x;
    const int t0 = blockIdx.y * TM;
    const int m_rem = min(TM, M - t0);
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const uint8_t* row = W + (size_t)row_idx * row_stride;
    const __half* d_arr = reinterpret_cast<const __half*>(row + K);
    const int nb = K >> 5;
    const int sub = lane & 1;       // 0 or 1 (16B)
    const int b_in_w = lane >> 1;   // 0..15
    const int b_stride = N_WARPS * 16;

    float acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

    for (int b = wid * 16 + b_in_w; b < nb; b += b_stride) {
        const int4 qw = *(const int4*)(row + b * 32 + sub * 16);
        const float dw = __half2float(d_arr[b]);
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < m_rem) {
                const FcBlockQ8_1* xb = qx + (size_t)(t0 + i) * nb + b;
                const int* xp = (const int*)xb->qs + sub * 4;
                int sumi = __dp4a(qw.x, xp[0], 0);
                sumi     = __dp4a(qw.y, xp[1], sumi);
                sumi     = __dp4a(qw.z, xp[2], sumi);
                sumi     = __dp4a(qw.w, xp[3], sumi);
                acc[i] += (dw * __low2float(xb->ds)) * (float)sumi;
            }
        }
    }
    __shared__ float s_w[N_WARPS][TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (i < m_rem) {
            const float ws = fc_warp_sum(acc[i]);
            if (lane == 0) s_w[wid][i] = ws;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < m_rem) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) tot += s_w[w][lane];
        y[(size_t)(t0 + lane) * N + row_idx] = tot;
    }
}

static __global__ void k_gemv_dp4a_q8_0_soa(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int N, int K
) {
    const int row_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok_idx = blockIdx.y;
    if (row_idx >= N) return;
    const int lane = threadIdx.x;
    const uint8_t* row = W + (size_t)row_idx * row_stride;
    const __half* d_arr = reinterpret_cast<const __half*>(row + K);
    const FcBlockQ8_1* xt = qx + (size_t)tok_idx * (K >> 5);
    const int nb = K >> 5;
    const int sub = lane & 1;
    const int b_in_w = lane >> 1;
    float acc = 0.0f;
    for (int b = b_in_w; b < nb; b += 16) {
        const int4 qw = *(const int4*)(row + b * 32 + sub * 16);
        const int* xp = (const int*)xt[b].qs + sub * 4;
        int sumi = __dp4a(qw.x, xp[0], 0);
        sumi     = __dp4a(qw.y, xp[1], sumi);
        sumi     = __dp4a(qw.z, xp[2], sumi);
        sumi     = __dp4a(qw.w, xp[3], sumi);
        acc += (__half2float(d_arr[b]) * __low2float(xt[b].ds)) * (float)sumi;
    }
    const float val = fc_warp_sum(acc);
    if (lane == 0) y[(size_t)tok_idx * N + row_idx] = val;
}

static __global__ void k_dense_gate_up_swiglu_q8_0_soa_smem16(
    const uint8_t* __restrict__ W_gate, size_t grb,
    const uint8_t* __restrict__ W_up,   size_t urb,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ h_out,
    int M, int inter, int K
) {
    __shared__ __align__(16) int s_qs[8][16][8]; // 4096 B
    __shared__ float s_dx[8][16];                // 512 B

    const int wid = threadIdx.y;     // 0..7
    const int lane = threadIdx.x;    // 0..31
    const int j = blockIdx.x * 8 + wid;
    const int t0 = blockIdx.y * 8;
    const int m_rem = min(8, M - t0);
    const int nb = K >> 5;
    const int sub = lane & 1;
    const int b_in_w = lane >> 1;

    const uint8_t* rg = (j < inter) ? (W_gate + (size_t)j * grb) : nullptr;
    const uint8_t* ru = (j < inter) ? (W_up   + (size_t)j * urb) : nullptr;
    const __half* dg_arr = (rg != nullptr) ? reinterpret_cast<const __half*>(rg + K) : nullptr;
    const __half* du_arr = (ru != nullptr) ? reinterpret_cast<const __half*>(ru + K) : nullptr;

    float ag[8] = {0,0,0,0,0,0,0,0};
    float au[8] = {0,0,0,0,0,0,0,0};

    for (int b0 = 0; b0 < nb; b0 += 16) {
        if (wid < m_rem) {
            const FcBlockQ8_1* xb = qx + (size_t)(t0 + wid) * nb + b0 + b_in_w;
            const int* xp = (const int*)xb->qs + sub * 4;
            s_qs[wid][b_in_w][sub * 4 + 0] = xp[0];
            s_qs[wid][b_in_w][sub * 4 + 1] = xp[1];
            s_qs[wid][b_in_w][sub * 4 + 2] = xp[2];
            s_qs[wid][b_in_w][sub * 4 + 3] = xp[3];
            if (sub == 0) s_dx[wid][b_in_w] = __low2float(xb->ds);
        }
        __syncthreads();

        if (rg != nullptr) {
            const int blk = b0 + b_in_w;
            const int4 qg = *(const int4*)(rg + blk * 32 + sub * 16);
            const int4 qu = *(const int4*)(ru + blk * 32 + sub * 16);
            const float dwg = __half2float(dg_arr[blk]);
            const float dwu = __half2float(du_arr[blk]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < m_rem) {
                    const int* sq = &s_qs[i][b_in_w][sub * 4];
                    int sg = __dp4a(qg.x, sq[0], 0);
                    sg     = __dp4a(qg.y, sq[1], sg);
                    sg     = __dp4a(qg.z, sq[2], sg);
                    sg     = __dp4a(qg.w, sq[3], sg);
                    int su = __dp4a(qu.x, sq[0], 0);
                    su     = __dp4a(qu.y, sq[1], su);
                    su     = __dp4a(qu.z, sq[2], su);
                    su     = __dp4a(qu.w, sq[3], su);
                    const float dx = s_dx[i][b_in_w];
                    ag[i] += (dwg * dx) * (float)sg;
                    au[i] += (dwu * dx) * (float)su;
                }
            }
        }
        __syncthreads();
    }

    if (rg != nullptr) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < m_rem) {
                const float g = fc_warp_sum(ag[i]);
                const float u = fc_warp_sum(au[i]);
                if (lane == 0) h_out[(size_t)(t0 + i) * inter + j] = fc_silu(g) * u;
            }
        }
    }
}


// ======================== OPT-D5: BLACKWELL FP8 TENSOR CORE hc_down (M=2..8, N=256, K=8192) ========================
// Inline BF16 -> FP8 E4M3 (with per-chunk >400 outlier guard!) -> mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32
// Deterministic 2-stage split-K (SK=16, 128 KiB L2-resident partial buffer, zero atomicAdd, zero cudaMemset)!
// Grid: (N/16, K/512) = (16, 16) = 256 CTAs, Block: (32, 4) = 128 threads.
#include <cuda_fp8.h>

static __global__ void __launch_bounds__(128, 4) k_gemm_row_fp8_tc_m8_bf16_sk16(
    const uint8_t* __restrict__ W, size_t row_stride,
    const __nv_bfloat16* __restrict__ x_bf16,
    float* __restrict__ part_out, // [SK=16, 8, N]
    int M, int N, int K
) {
#if __CUDA_ARCH__ >= 890
    __shared__ __align__(16) uint32_t s_x[8][132]; // Four extra words stagger adjacent tokens across the 32 banks.
    __shared__ float s_xsc[8];                     // per-token outlier scale in this 512-chunk
    __shared__ float s_red[4][16][8];              // 2 KiB warp reduce

    const int wid = threadIdx.y;   // 0..3
    const int lane = threadIdx.x;  // 0..31
    const int tid = wid * 32 + lane;
    const int row_base = blockIdx.x * 16;
    const int sk = blockIdx.y;
    const int k_base = sk * 512;

    // The launcher requires N % 16 == 0 and K % 512 == 0. Fetch all
    // four MMA fragments before packing the activations so that the
    // weight reads can overlap the warp maximum and the barrier.
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = row_base + g;
    const int r1 = row_base + g + 8;
    const auto* w0 = reinterpret_cast<const uint32_t*>(W + (size_t)r0 * row_stride + k_base + wid * 128);
    const auto* w1 = reinterpret_cast<const uint32_t*>(W + (size_t)r1 * row_stride + k_base + wid * 128);
    uint4 a[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int off = ks * 8 + t;
        a[ks] = make_uint4(w0[off], w1[off], w0[off + 4], w1[off + 4]);
    }

    // Reduce magnitudes in BF16 pairs. The maximum is an existing BF16
    // value. Keep the inverse scale and both E4M3 conversions in FP32.
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int xm = wid * 2 + pass; // 0..7
        if (xm < M) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_bf16 + (size_t)xm * K + k_base + lane * 16);
            const uint4 v0 = xp[0]; // 8 BF16
            const uint4 v1 = xp[1]; // 8 BF16
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            __nv_bfloat162 hi = __float2bfloat162_rn(0.0f);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                hi = __hmax2(hi, __habs2(b0[j]));
                hi = __hmax2(hi, __habs2(b1[j]));
            }
            const float2 max2 = __bfloat1622float2(hi);
            float amax = fmaxf(max2.x, max2.y);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float sc = (amax > 400.0f) ? (amax * (1.0f / 400.0f)) : 1.0f;
            const float inv = (amax > 400.0f) ? (400.0f / amax) : 1.0f;
            if (lane == 0) s_xsc[xm] = sc;
            uint32_t q[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __nv_bfloat162* pair = j < 2 ? b0 : b1;
                float2 p0 = __bfloat1622float2(pair[(j & 1) * 2]);
                float2 p1 = __bfloat1622float2(pair[(j & 1) * 2 + 1]);
                const uint32_t lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(p0.x * inv, p0.y * inv), __NV_SATFINITE, __NV_E4M3);
                const uint32_t high = __nv_cvt_float2_to_fp8x2(
                    make_float2(p1.x * inv, p1.y * inv), __NV_SATFINITE, __NV_E4M3);
                q[j] = lo | (high << 16);
            }
            *reinterpret_cast<uint4*>(&s_x[xm][lane * 4]) = make_uint4(q[0], q[1], q[2], q[3]);
        } else {
            if (lane == 0) s_xsc[xm] = 0.0f;
            *reinterpret_cast<uint4*>(&s_x[xm][lane * 4]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const uint32_t a0 = a[ks].x, a1 = a[ks].y, a2 = a[ks].z, a3 = a[ks].w;
        const int xoff = wid * 32 + ks * 8;
        const uint32_t b0 = s_x[g][xoff + t];
        const uint32_t b1 = s_x[g][xoff + 4 + t];
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
    s_red[wid][g][2 * t]     = c0;
    s_red[wid][g][2 * t + 1] = c1;
    s_red[wid][g + 8][2 * t]     = c2;
    s_red[wid][g + 8][2 * t + 1] = c3;
    __syncthreads();

    const int rr = tid >> 3; // 0..15
    const int mm = tid & 7;  // 0..7
    if (mm < M && (row_base + rr) < N) {
        const float sum = (s_red[0][rr][mm] + s_red[1][rr][mm] + s_red[2][rr][mm] + s_red[3][rr][mm]) * s_xsc[mm];
        part_out[((size_t)sk * 8 + mm) * N + (row_base + rr)] = sum;
    }
#endif
}

template <bool HC_SILU>
static __global__ void k_gemm_row_fp8_tc_m8_reduce(
    const float* __restrict__ part_out,
    const uint8_t* __restrict__ W, size_t row_stride,
    float* __restrict__ y, int M, int N, int K, int sk_count, float inv_hc
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (r >= N || m >= M) return;
    const float ws = fc_bf16_bits_to_f32(*reinterpret_cast<const uint16_t*>(W + (size_t)r * row_stride + K));
    float acc = 0.0f;
    if (sk_count == 16) {
        // K=8192. Make every partial address known up front and retain
        // the original accumulation order.
#pragma unroll
        for (int s = 0; s < 16; ++s)
            acc += part_out[(s * 8 + m) * N + r];
    } else {
        for (int s = 0; s < sk_count; ++s)
            acc += part_out[(s * 8 + m) * N + r];
    }
    const float projected = acc * ws;
    y[(size_t)m * N + r] = HC_SILU ? fc_silu(projected * inv_hc) : projected;
}

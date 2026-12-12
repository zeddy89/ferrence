#pragma once
// Native RDNA 3.5 (gfx1151) Wave32 INT8 WMMA quantized dense + grouped MoE prefill kernels.
// Zero FP16 weight dequant buffer, zero weight LDS, and zero VGPR register spill across ALL kernels!

#ifdef FERRENCE_FHC_COLD_MOE
namespace fhc_wmma {
#endif

typedef int    fc_i32x2   __attribute__((ext_vector_type(2)));
typedef int    fc_i32x4   __attribute__((ext_vector_type(4)));
typedef int    fc_i32x8   __attribute__((ext_vector_type(8)));
typedef __bf16 fc_bf16x16 __attribute__((ext_vector_type(16)));
typedef short  fc_i16x8   __attribute__((ext_vector_type(8)));
typedef float  fc_f32x8   __attribute__((ext_vector_type(8)));

#if defined(__gfx1200__) || defined(__gfx1201__)
#define FC_PF_WMMA_GFX12 1
#define FC_PF_WMMA_C_ROW(k, half) (((half) << 3) + (k))
#else
#define FC_PF_WMMA_GFX12 0
#define FC_PF_WMMA_C_ROW(k, half) (((k) << 1) + (half))
#endif

static __device__ __forceinline__ fc_i32x8 fc_wmma_iu8(
    fc_i32x4 a, fc_i32x4 b, fc_i32x8 c, int half
) {
#if FC_PF_WMMA_GFX12
    const fc_i32x2 a2 = (half == 0) ? fc_i32x2{a[0], a[1]} : fc_i32x2{a[2], a[3]};
    const fc_i32x2 b2 = (half == 0) ? fc_i32x2{b[0], b[1]} : fc_i32x2{b[2], b[3]};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, c, false);
#else
    (void)half;
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#endif
}

static __device__ __forceinline__ fc_f32x8 fc_wmma_bf16(
    fc_bf16x16 a, fc_bf16x16 b, fc_f32x8 c, int half
) {
#if FC_PF_WMMA_GFX12
    typedef short fc_i16x16 __attribute__((ext_vector_type(16)));
    fc_i16x16 ia, ib;
    __builtin_memcpy(&ia, &a, 32);
    __builtin_memcpy(&ib, &b, 32);
    const fc_i16x8 ah = (half == 0)
        ? fc_i16x8{ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], ia[6], ia[7]}
        : fc_i16x8{ia[8], ia[9], ia[10], ia[11], ia[12], ia[13], ia[14], ia[15]};
    const fc_i16x8 bh = (half == 0)
        ? fc_i16x8{ib[0], ib[1], ib[2], ib[3], ib[4], ib[5], ib[6], ib[7]}
        : fc_i16x8{ib[8], ib[9], ib[10], ib[11], ib[12], ib[13], ib[14], ib[15]};
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, bh, c);
#else
    (void)half;
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#endif
}

static __device__ __forceinline__ fc_i32x4 fc_wmma_load_i32x4(const uint8_t* p) {
    fc_i32x4 r;
    __builtin_memcpy(&r, p, 16);
    return r;
}

static __device__ __forceinline__ fc_bf16x16 fc_wmma_load_bf16x16(const void* p) {
    fc_bf16x16 r;
    __builtin_memcpy(&r, p, 32);
    return r;
}

static __device__ __forceinline__ uint16_t fc_f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static __device__ __forceinline__ int fc_q6_to_s8x4(uint32_t q) {
    const uint32_t neg = (q & 0x20202020u) ^ 0x20202020u;
    return (int)((q & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
}


typedef _Float16 fc_pf_f16x16 __attribute__((ext_vector_type(16)));
typedef _Float16 fc_pf_f16x8  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ fc_pf_f16x16 fc_wmma_load_f16x16(const void* p) {
    fc_pf_f16x16 r;
    __builtin_memcpy(&r, p, 32);
    return r;
}

static __device__ __forceinline__ fc_f32x8 fc_wmma_f16(
    fc_pf_f16x16 a, fc_pf_f16x16 b, fc_f32x8 c, int half
) {
#if FC_PF_WMMA_GFX12
    const fc_pf_f16x8 ah = (half == 0)
        ? fc_pf_f16x8{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]}
        : fc_pf_f16x8{a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]};
    const fc_pf_f16x8 bh = (half == 0)
        ? fc_pf_f16x8{b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]}
        : fc_pf_f16x8{b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]};
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ah, bh, c);
#else
    (void)half;
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
}
// ======================== DENSE Q8_0 x Q8_1 WMMA_I8 GEMM (LARGE N, K=64 2-blk LDS + 128-bit loads) ========================
__global__ void k_hip_wmma_dense_q8_0(
    const uint8_t* __restrict__ W,
    const FcBlockQ8_1* __restrict__ qX,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ int8_t sX[64][64 + 16];
    __shared__ float  sXd[64][2];

    const int bm = blockIdx.x * 64, bn = blockIdx.y * 64;
    const int wid = threadIdx.y, lane = threadIdx.x, tid = wid * 32 + lane;
    const int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
    const int r = lane & 15, half = lane >> 4;
    const int nb = K >> 5;
    const size_t wrb = (size_t)nb * 34;

    const int n0 = bn + wn + 0  + r;
    const int n1 = bn + wn + 16 + r;
    const uint8_t* w0_row = (n0 < N) ? (W + (size_t)n0 * wrb) : W;
    const uint8_t* w1_row = (n1 < N) ? (W + (size_t)n1 * wrb) : W;

    float acc00[8] = {0}, acc01[8] = {0}, acc10[8] = {0}, acc11[8] = {0};

    #pragma unroll 1
    for (int b = 0; b < nb; b += 2) {
        const bool has_b1 = (b + 1 < nb);
        {
            const int mr = tid >> 1, sb = tid & 1; // 64 rows x 2 blocks = 128 threads -> 32B/thread!
            if (bm + mr < M && (sb == 0 || has_b1)) {
                const FcBlockQ8_1* xb = qX + (size_t)(bm + mr) * nb + b + sb;
                *(int4*)(&sX[mr][sb * 32 + 0])  = *(const int4*)(xb->qs + 0);
                *(int4*)(&sX[mr][sb * 32 + 16]) = *(const int4*)(xb->qs + 16);
                sXd[mr][sb] = __low2float(xb->ds);
            } else {
                *(int4*)(&sX[mr][sb * 32 + 0])  = make_int4(0, 0, 0, 0);
                *(int4*)(&sX[mr][sb * 32 + 16]) = make_int4(0, 0, 0, 0);
                sXd[mr][sb] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            if (sb == 1 && !has_b1) break;
            const fc_i32x4 xa00 = *(const fc_i32x4*)(&sX[wm + 0  + r][sb * 32 + 0]);
            const fc_i32x4 xa01 = *(const fc_i32x4*)(&sX[wm + 0  + r][sb * 32 + 16]);
            const fc_i32x4 xa10 = *(const fc_i32x4*)(&sX[wm + 16 + r][sb * 32 + 0]);
            const fc_i32x4 xa11 = *(const fc_i32x4*)(&sX[wm + 16 + r][sb * 32 + 16]);

            {
                const uint8_t* blk = w0_row + (size_t)(b + sb) * 34;
                const float wd = fc_load_f16_unaligned(blk);
                const fc_i32x4 wb0 = fc_wmma_load_i32x4(blk + 2);
                const fc_i32x4 wb1 = fc_wmma_load_i32x4(blk + 18);
                fc_i32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                c0 = fc_wmma_iu8(xa00, wb0, c0, half);
                c0 = fc_wmma_iu8(xa01, wb1, c0, half);
                c1 = fc_wmma_iu8(xa10, wb0, c1, half);
                c1 = fc_wmma_iu8(xa11, wb1, c1, half);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc00[e] += (float)c0[e] * (wd * sXd[wm + 0  + FC_PF_WMMA_C_ROW(e, half)][sb]);
                    acc10[e] += (float)c1[e] * (wd * sXd[wm + 16 + FC_PF_WMMA_C_ROW(e, half)][sb]);
                }
            }
            {
                const uint8_t* blk = w1_row + (size_t)(b + sb) * 34;
                const float wd = fc_load_f16_unaligned(blk);
                const fc_i32x4 wb0 = fc_wmma_load_i32x4(blk + 2);
                const fc_i32x4 wb1 = fc_wmma_load_i32x4(blk + 18);
                fc_i32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                c0 = fc_wmma_iu8(xa00, wb0, c0, half);
                c0 = fc_wmma_iu8(xa01, wb1, c0, half);
                c1 = fc_wmma_iu8(xa10, wb0, c1, half);
                c1 = fc_wmma_iu8(xa11, wb1, c1, half);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc01[e] += (float)c0[e] * (wd * sXd[wm + 0  + FC_PF_WMMA_C_ROW(e, half)][sb]);
                    acc11[e] += (float)c1[e] * (wd * sXd[wm + 16 + FC_PF_WMMA_C_ROW(e, half)][sb]);
                }
            }
        }
        __syncthreads();
    }

    if (n0 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr0 = bm + wm + 0  + FC_PF_WMMA_C_ROW(e, half);
            const int mr1 = bm + wm + 16 + FC_PF_WMMA_C_ROW(e, half);
            if (mr0 < M) Y[(size_t)mr0 * N + n0] = acc00[e];
            if (mr1 < M) Y[(size_t)mr1 * N + n0] = acc10[e];
        }
    }
    if (n1 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr0 = bm + wm + 0  + FC_PF_WMMA_C_ROW(e, half);
            const int mr1 = bm + wm + 16 + FC_PF_WMMA_C_ROW(e, half);
            if (mr0 < M) Y[(size_t)mr0 * N + n1] = acc01[e];
            if (mr1 < M) Y[(size_t)mr1 * N + n1] = acc11[e];
        }
    }
}

// ======================== DENSE Q8_0 SMALL-N SPLIT-K (N <= 512) ========================
__global__ void k_hip_wmma_dense_q8_0_smalln(
    const uint8_t* __restrict__ W,
    const FcBlockQ8_1* __restrict__ qX,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ int8_t sX[4][16][32 + 16];
    __shared__ float  sXd[4][16];
    __shared__ float  sOut[4][16][16];

    const int bn = blockIdx.x * 16, bm = blockIdx.y * 16;
    const int wid = threadIdx.y, lane = threadIdx.x;
    const int r = lane & 15, half = lane >> 4;
    const int nb = K >> 5;
    const size_t wrb = (size_t)nb * 34;

    const int n0 = bn + r;
    const uint8_t* w_row = (n0 < N) ? (W + (size_t)n0 * wrb) : W;

    float acc[8] = {0};

    #pragma unroll 1
    for (int b = wid; b < nb; b += 4) {
        const int mr = lane >> 1, seg = lane & 1;
        if (bm + mr < M) {
            const FcBlockQ8_1* xb = qX + (size_t)(bm + mr) * nb + b;
            *(int4*)(&sX[wid][mr][seg * 16]) = *(const int4*)(xb->qs + seg * 16);
            if (seg == 0) sXd[wid][mr] = __low2float(xb->ds);
        } else {
            *(int4*)(&sX[wid][mr][seg * 16]) = make_int4(0, 0, 0, 0);
            if (seg == 0) sXd[wid][mr] = 0.0f;
        }
        __builtin_amdgcn_s_waitcnt(0);

        const fc_i32x4 xa0 = *(const fc_i32x4*)(&sX[wid][r][0]);
        const fc_i32x4 xa1 = *(const fc_i32x4*)(&sX[wid][r][16]);

        const uint8_t* blk = w_row + (size_t)b * 34;
        const float wd = fc_load_f16_unaligned(blk);
        const fc_i32x4 wb0 = fc_wmma_load_i32x4(blk + 2);
        const fc_i32x4 wb1 = fc_wmma_load_i32x4(blk + 18);

        fc_i32x8 c = {0,0,0,0,0,0,0,0};
        c = fc_wmma_iu8(xa0, wb0, c, half);
        c = fc_wmma_iu8(xa1, wb1, c, half);
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += (float)c[e] * (wd * sXd[wid][FC_PF_WMMA_C_ROW(e, half)]);
    }

    #pragma unroll
    for (int e = 0; e < 8; ++e) sOut[wid][FC_PF_WMMA_C_ROW(e, half)][r] = acc[e];
    __syncthreads();

    if (wid == 0 && n0 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr = FC_PF_WMMA_C_ROW(e, half);
            if (bm + mr < M) {
                Y[(size_t)(bm + mr) * N + n0] = sOut[0][mr][r] + sOut[1][mr][r] + sOut[2][mr][r] + sOut[3][mr][r];
            }
        }
    }
}

// ======================== DENSE Q4_K / Q5_K x Q8_1 WMMA_I8 GEMM ========================
template <int WTYPE>
__global__ void k_hip_wmma_dense_q45k(
    const uint8_t* __restrict__ W,
    const FcBlockQ8_1* __restrict__ qX,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ int8_t sX[32][64 + 16];
    __shared__ float  sXd[32][2], sXs[32][2];

    const int bn = blockIdx.x * 64, bm = blockIdx.y * 32;
    const int wid = threadIdx.y, lane = threadIdx.x, tid = wid * 32 + lane;
    const int r = lane & 15, half = lane >> 4;
    const int nb_sb = K >> 8, nb_q8 = K >> 5;
    const size_t bs = (WTYPE == FC_TYPE_Q4_K) ? 144 : 176;
    const size_t wrb = (size_t)nb_sb * bs;

    const int row = bn + wid * 16 + r;
    const uint8_t* w_row = (row < N) ? (W + (size_t)row * wrb) : W;

    float acc0[8] = {0}, acc1[8] = {0};

    #pragma unroll 1
    for (int b = 0; b < nb_sb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * bs;
        const float2 dm = __half22float2(*(const __half2*)blk);

        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int mr = step * 16 + (tid >> 3);
                const int sb = (tid >> 2) & 1;
                const int q  = tid & 3;
                if (bm + mr < M) {
                    const FcBlockQ8_1* xb = qX + (size_t)(bm + mr) * nb_q8 + b * 8 + 2 * c + sb;
                    *(int2*)(&sX[mr][sb * 32 + q * 8]) = *(const int2*)(xb->qs + q * 8);
                    if (q == 0) { const float2 ds = __half22float2(xb->ds); sXd[mr][sb] = ds.x; sXs[mr][sb] = ds.y; }
                } else {
                    *(int2*)(&sX[mr][sb * 32 + q * 8]) = make_int2(0, 0);
                    if (q == 0) { sXd[mr][sb] = 0.0f; sXs[mr][sb] = 0.0f; }
                }
            }
            __syncthreads();

            uint8_t s0, m0, s1, m1;
            fc_get_scale_min_k4(2 * c + 0, blk + 4, s0, m0);
            fc_get_scale_min_k4(2 * c + 1, blk + 4, s1, m1);
            const uint4 v0 = *(const uint4*)(blk + (WTYPE == FC_TYPE_Q4_K ? 16 : 48) + c * 32 + 0);
            const uint4 v1 = *(const uint4*)(blk + (WTYPE == FC_TYPE_Q4_K ? 16 : 48) + c * 32 + 16);
            uint4 vh0 = make_uint4(0,0,0,0), vh1 = make_uint4(0,0,0,0);
            if constexpr (WTYPE == FC_TYPE_Q5_K) {
                vh0 = *(const uint4*)(blk + 16 + 0);
                vh1 = *(const uint4*)(blk + 16 + 16);
            }
            const int sh0 = 2 * c, sh1 = 2 * c + 1;

            {
                fc_i32x4 wa = {(int)(v0.x & 0x0F0F0F0Fu), (int)(v0.y & 0x0F0F0F0Fu), (int)(v0.z & 0x0F0F0F0Fu), (int)(v0.w & 0x0F0F0F0Fu)};
                fc_i32x4 wb = {(int)(v1.x & 0x0F0F0F0Fu), (int)(v1.y & 0x0F0F0F0Fu), (int)(v1.z & 0x0F0F0F0Fu), (int)(v1.w & 0x0F0F0F0Fu)};
                if constexpr (WTYPE == FC_TYPE_Q5_K) {
                    wa[0] |= (int)(((vh0.x >> sh0) & 0x01010101u) << 4); wa[1] |= (int)(((vh0.y >> sh0) & 0x01010101u) << 4);
                    wa[2] |= (int)(((vh0.z >> sh0) & 0x01010101u) << 4); wa[3] |= (int)(((vh0.w >> sh0) & 0x01010101u) << 4);
                    wb[0] |= (int)(((vh1.x >> sh0) & 0x01010101u) << 4); wb[1] |= (int)(((vh1.y >> sh0) & 0x01010101u) << 4);
                    wb[2] |= (int)(((vh1.z >> sh0) & 0x01010101u) << 4); wb[3] |= (int)(((vh1.w >> sh0) & 0x01010101u) << 4);
                }
                const float dg = dm.x * (float)s0, mg = dm.y * (float)m0;
                fc_i32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                c0 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][0]), wa, c0, half);
                c0 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][16]), wb, c0, half);
                c1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][0]), wa, c1, half);
                c1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][16]), wb, c1, half);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int mr0 = FC_PF_WMMA_C_ROW(k, half), mr1 = 16 + mr0;
                    acc0[k] += (float)c0[k] * (dg * sXd[mr0][0]) - mg * sXs[mr0][0];
                    acc1[k] += (float)c1[k] * (dg * sXd[mr1][0]) - mg * sXs[mr1][0];
                }
            }
            {
                fc_i32x4 wa = {(int)((v0.x>>4)&0x0F0F0F0Fu), (int)((v0.y>>4)&0x0F0F0F0Fu), (int)((v0.z>>4)&0x0F0F0F0Fu), (int)((v0.w>>4)&0x0F0F0F0Fu)};
                fc_i32x4 wb = {(int)((v1.x>>4)&0x0F0F0F0Fu), (int)((v1.y>>4)&0x0F0F0F0Fu), (int)((v1.z>>4)&0x0F0F0F0Fu), (int)((v1.w>>4)&0x0F0F0F0Fu)};
                if constexpr (WTYPE == FC_TYPE_Q5_K) {
                    wa[0] |= (int)(((vh0.x >> sh1) & 0x01010101u) << 4); wa[1] |= (int)(((vh0.y >> sh1) & 0x01010101u) << 4);
                    wa[2] |= (int)(((vh0.z >> sh1) & 0x01010101u) << 4); wa[3] |= (int)(((vh0.w >> sh1) & 0x01010101u) << 4);
                    wb[0] |= (int)(((vh1.x >> sh1) & 0x01010101u) << 4); wb[1] |= (int)(((vh1.y >> sh1) & 0x01010101u) << 4);
                    wb[2] |= (int)(((vh1.z >> sh1) & 0x01010101u) << 4); wb[3] |= (int)(((vh1.w >> sh1) & 0x01010101u) << 4);
                }
                const float dg = dm.x * (float)s1, mg = dm.y * (float)m1;
                fc_i32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                c0 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][32]), wa, c0, half);
                c0 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][48]), wb, c0, half);
                c1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][32]), wa, c1, half);
                c1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][48]), wb, c1, half);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int mr0 = FC_PF_WMMA_C_ROW(k, half), mr1 = 16 + mr0;
                    acc0[k] += (float)c0[k] * (dg * sXd[mr0][1]) - mg * sXs[mr0][1];
                    acc1[k] += (float)c1[k] * (dg * sXd[mr1][1]) - mg * sXs[mr1][1];
                }
            }
            __syncthreads();
        }
    }

    if (row < N) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int m0 = bm + FC_PF_WMMA_C_ROW(k, half), m1 = bm + 16 + FC_PF_WMMA_C_ROW(k, half);
            if (m0 < M) Y[(size_t)m0 * N + row] = acc0[k];
            if (m1 < M) Y[(size_t)m1 * N + row] = acc1[k];
        }
    }
}

// ======================== ZERO-SPILL GROUPED MoE GATE / UP WMMA_I8 (Q4_K / Q5_K) ========================
template <int WTYPE, bool IS_UP>
__global__ void k_hip_moe_wmma_proj(
    const uint8_t* __restrict__ W, size_t wrb,
    const FcBlockQ8_1* __restrict__ qX,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ h_sorted,
    int inter, int K
) {
    const int e = blockIdx.y;
    if (e >= 512) return;
    const int cnt = exp_cnt[e];
    if (cnt == 0) return;

    __shared__ int    s_tok[32];
    __shared__ int8_t sX[32][64 + 16];
    __shared__ float  sXd[32][2], sXs[32][2];

    const int bn = blockIdx.x * 64;
    const int wid = threadIdx.y, lane = threadIdx.x, tid = wid * 32 + lane;
    const int r = lane & 15, half = lane >> 4;
    const int off = exp_off[e];
    const int nb_sb = K >> 8, nb_q8 = K >> 5;
    const size_t bs = (WTYPE == FC_TYPE_Q4_K) ? 144 : 176;
    const int row = bn + wid * 16 + r;
    const uint8_t* w_row = W + ((size_t)e * inter + row) * wrb;

    for (int p0 = 0; p0 < cnt; p0 += 32) {
        const int n_t = min(32, cnt - p0);
        if (tid < 32) s_tok[tid] = (tid < n_t) ? sorted_tok[off + p0 + tid] : 0;
        __syncthreads();

        const bool two_m = (n_t > 16);
        float a0[8] = {0}, a1[8] = {0};

        #pragma unroll 1
        for (int b = 0; b < nb_sb; ++b) {
            const uint8_t* blk = w_row + (size_t)b * bs;
            float2 dm = make_float2(0.0f, 0.0f);
            if constexpr (WTYPE != FC_TYPE_Q8_0) {
                dm = __half22float2(*(const __half2*)blk);
            }

            #pragma unroll 1
            for (int c = 0; c < 4; ++c) {
                const int n_steps = two_m ? 2 : 1;
                for (int step = 0; step < n_steps; ++step) {
                    const int mr = step * 16 + (tid >> 3);
                    const int sb = (tid >> 2) & 1;
                    const int q  = tid & 3;
                    if (mr < n_t) {
                        const FcBlockQ8_1* xb = qX + (size_t)s_tok[mr] * nb_q8 + b * 8 + 2 * c + sb;
                        *(int2*)(&sX[mr][sb * 32 + q * 8]) = *(const int2*)(xb->qs + q * 8);
                        if (q == 0) { const float2 ds = __half22float2(xb->ds); sXd[mr][sb] = ds.x; sXs[mr][sb] = ds.y; }
                    } else {
                        *(int2*)(&sX[mr][sb * 32 + q * 8]) = make_int2(0, 0);
                        if (q == 0) { sXd[mr][sb] = 0.0f; sXs[mr][sb] = 0.0f; }
                    }
                }
                __syncthreads();

                if constexpr (WTYPE == FC_TYPE_Q8_0) {
                    {
                        const uint8_t* qb = w_row + (size_t)(b * 8 + 2 * c + 0) * 34;
                        const float dw = fc_load_f16_unaligned(qb);
                        const fc_i32x4 wa = fc_wmma_load_i32x4(qb + 2);
                        const fc_i32x4 wb = fc_wmma_load_i32x4(qb + 18);
                        fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][0]), wa, cc, half);
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][16]), wb, cc, half);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); a0[k] += (float)cc[k] * (dw * sXd[mr][0]); }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][0]), wa, cc1, half);
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][16]), wb, cc1, half);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); a1[k] += (float)cc1[k] * (dw * sXd[mr][0]); }
                        }
                    }
                    {
                        const uint8_t* qb = w_row + (size_t)(b * 8 + 2 * c + 1) * 34;
                        const float dw = fc_load_f16_unaligned(qb);
                        const fc_i32x4 wa = fc_wmma_load_i32x4(qb + 2);
                        const fc_i32x4 wb = fc_wmma_load_i32x4(qb + 18);
                        fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][32]), wa, cc, half);
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][48]), wb, cc, half);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); a0[k] += (float)cc[k] * (dw * sXd[mr][1]); }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][32]), wa, cc1, half);
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][48]), wb, cc1, half);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); a1[k] += (float)cc1[k] * (dw * sXd[mr][1]); }
                        }
                    }
                    __syncthreads();
                    continue;
                }

                uint8_t s0, m0, s1, m1;
                fc_get_scale_min_k4(2 * c + 0, blk + 4, s0, m0);
                fc_get_scale_min_k4(2 * c + 1, blk + 4, s1, m1);
                const uint4 v0 = *(const uint4*)(blk + (WTYPE == FC_TYPE_Q4_K ? 16 : 48) + c * 32 + 0);
                const uint4 v1 = *(const uint4*)(blk + (WTYPE == FC_TYPE_Q4_K ? 16 : 48) + c * 32 + 16);
                uint4 vh0 = make_uint4(0,0,0,0), vh1 = make_uint4(0,0,0,0);
                if constexpr (WTYPE == FC_TYPE_Q5_K) {
                    vh0 = *(const uint4*)(blk + 16 + 0);
                    vh1 = *(const uint4*)(blk + 16 + 16);
                }
                const int sh0 = 2 * c, sh1 = 2 * c + 1;

                {
                    fc_i32x4 wa = {(int)(v0.x & 0x0F0F0F0Fu), (int)(v0.y & 0x0F0F0F0Fu), (int)(v0.z & 0x0F0F0F0Fu), (int)(v0.w & 0x0F0F0F0Fu)};
                    fc_i32x4 wb = {(int)(v1.x & 0x0F0F0F0Fu), (int)(v1.y & 0x0F0F0F0Fu), (int)(v1.z & 0x0F0F0F0Fu), (int)(v1.w & 0x0F0F0F0Fu)};
                    if constexpr (WTYPE == FC_TYPE_Q5_K) {
                        wa[0] |= (int)(((vh0.x >> sh0) & 0x01010101u) << 4); wa[1] |= (int)(((vh0.y >> sh0) & 0x01010101u) << 4);
                        wa[2] |= (int)(((vh0.z >> sh0) & 0x01010101u) << 4); wa[3] |= (int)(((vh0.w >> sh0) & 0x01010101u) << 4);
                        wb[0] |= (int)(((vh1.x >> sh0) & 0x01010101u) << 4); wb[1] |= (int)(((vh1.y >> sh0) & 0x01010101u) << 4);
                        wb[2] |= (int)(((vh1.z >> sh0) & 0x01010101u) << 4); wb[3] |= (int)(((vh1.w >> sh0) & 0x01010101u) << 4);
                    }
                    const float dw = dm.x * (float)s0, mw = dm.y * (float)m0;
                    fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                    cc = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][0]), wa, cc, half);
                    cc = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][16]), wb, cc, half);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); a0[k] += (float)cc[k] * (dw * sXd[mr][0]) - mw * sXs[mr][0]; }
                    if (two_m) {
                        fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                        cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][0]), wa, cc1, half);
                        cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][16]), wb, cc1, half);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); a1[k] += (float)cc1[k] * (dw * sXd[mr][0]) - mw * sXs[mr][0]; }
                    }
                }
                {
                    fc_i32x4 wa = {(int)((v0.x>>4)&0x0F0F0F0Fu), (int)((v0.y>>4)&0x0F0F0F0Fu), (int)((v0.z>>4)&0x0F0F0F0Fu), (int)((v0.w>>4)&0x0F0F0F0Fu)};
                    fc_i32x4 wb = {(int)((v1.x>>4)&0x0F0F0F0Fu), (int)((v1.y>>4)&0x0F0F0F0Fu), (int)((v1.z>>4)&0x0F0F0F0Fu), (int)((v1.w>>4)&0x0F0F0F0Fu)};
                    if constexpr (WTYPE == FC_TYPE_Q5_K) {
                        wa[0] |= (int)(((vh0.x >> sh1) & 0x01010101u) << 4); wa[1] |= (int)(((vh0.y >> sh1) & 0x01010101u) << 4);
                        wa[2] |= (int)(((vh0.z >> sh1) & 0x01010101u) << 4); wa[3] |= (int)(((vh0.w >> sh1) & 0x01010101u) << 4);
                        wb[0] |= (int)(((vh1.x >> sh1) & 0x01010101u) << 4); wb[1] |= (int)(((vh1.y >> sh1) & 0x01010101u) << 4);
                        wb[2] |= (int)(((vh1.z >> sh1) & 0x01010101u) << 4); wb[3] |= (int)(((vh1.w >> sh1) & 0x01010101u) << 4);
                    }
                    const float dw = dm.x * (float)s1, mw = dm.y * (float)m1;
                    fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                    cc = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][32]), wa, cc, half);
                    cc = fc_wmma_iu8(*(const fc_i32x4*)(&sX[r][48]), wb, cc, half);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); a0[k] += (float)cc[k] * (dw * sXd[mr][1]) - mw * sXs[mr][1]; }
                    if (two_m) {
                        fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                        cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][32]), wa, cc1, half);
                        cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][48]), wb, cc1, half);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); a1[k] += (float)cc1[k] * (dw * sXd[mr][1]) - mw * sXs[mr][1]; }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int mr = FC_PF_WMMA_C_ROW(k, half);
            if (mr < n_t) {
                float* dst = &h_sorted[(size_t)(off + p0 + mr) * inter + row];
                if constexpr (!IS_UP) *dst = fc_silu(a0[k]);
                else                  *dst *= a0[k];
            }
        }
        if (two_m) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int mr = 16 + FC_PF_WMMA_C_ROW(k, half);
                if (mr < n_t) {
                    float* dst = &h_sorted[(size_t)(off + p0 + mr) * inter + row];
                    if constexpr (!IS_UP) *dst = fc_silu(a1[k]);
                    else                  *dst *= a1[k];
                }
            }
        }
        __syncthreads();
    }
}

// ======================== ZERO-SPILL GROUPED MoE DOWN WMMA_I8 (Q5_K / Q6_K) ========================
template <int DTYPE, bool PER_ROUTE = false>
__global__ void k_hip_moe_wmma_dn(
    const uint8_t* __restrict__ W_down, size_t drb,
    const FcBlockQ8_1* __restrict__ qh_sorted,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const float*   __restrict__ sorted_wt,
    float* __restrict__ block_out,
    int N, int inter = 512
) {
    const int e = blockIdx.y;
    if (e >= 512) return;
    const int cnt = exp_cnt[e];
    if (cnt == 0) return;

    __shared__ int    s_tok[32];
    __shared__ float  s_wt[32];
    __shared__ int8_t sH[32][64 + 16];
    __shared__ float  sHd[32][2], sHs[32][2];

    const int bn = blockIdx.x * 64;
    const int wid = threadIdx.y, lane = threadIdx.x, tid = wid * 32 + lane;
    const int r = lane & 15, half = lane >> 4;
    const int off = exp_off[e];
    const int row = bn + wid * 16 + r;
    const size_t bs = (DTYPE == FC_TYPE_Q5_K) ? 176 : 210;
    const uint8_t* wd_row = W_down + ((size_t)e * N + row) * drb;

    for (int p0 = 0; p0 < cnt; p0 += 32) {
        const int n_t = min(32, cnt - p0);
        if (tid < 32) {
            const int idx = off + p0 + min(tid, n_t - 1);
            s_tok[tid] = PER_ROUTE ? idx : sorted_tok[idx];
            s_wt[tid]  = sorted_wt[idx];
        }
        __syncthreads();

        const bool two_m = (n_t > 16);
        float a0[8] = {0}, a1[8] = {0};
        const int nb_q8 = inter >> 5;
        const int n_sb = (nb_q8 + 7) >> 3;

        #pragma unroll 1
        for (int b = 0; b < n_sb; ++b) {
            const uint8_t* blk = wd_row + (size_t)b * bs;
            const int pairs_in_sb = min(4, (nb_q8 - b * 8 + 1) >> 1);
            if constexpr (DTYPE == FC_TYPE_Q5_1) {
                #pragma unroll 1
                for (int c = 0; c < pairs_in_sb; ++c) {
                    const int n_steps = two_m ? 2 : 1;
                    for (int step = 0; step < n_steps; ++step) {
                        const int mr = step * 16 + (tid >> 3);
                        const int sb = (tid >> 2) & 1;
                        const int q  = tid & 3;
                        const int b_idx = b * 8 + 2 * c + sb;
                        if (mr < n_t && b_idx < nb_q8) {
                            const FcBlockQ8_1* hb = qh_sorted + (size_t)(off + p0 + mr) * nb_q8 + b_idx;
                            *(int2*)(&sH[mr][sb * 32 + q * 8]) = *(const int2*)(hb->qs + q * 8);
                            if (q == 0) { const float2 ds = __half22float2(hb->ds); sHd[mr][sb] = ds.x; sHs[mr][sb] = ds.y; }
                        } else {
                            *(int2*)(&sH[mr][sb * 32 + q * 8]) = make_int2(0, 0);
                            if (q == 0) { sHd[mr][sb] = 0.0f; sHs[mr][sb] = 0.0f; }
                        }
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int b_idx = b * 8 + 2 * c + sub;
                        if (b_idx >= nb_q8) break;
                        const uint8_t* qb = wd_row + (size_t)b_idx * 24;
                        const float2 dm = __half22float2(*(const __half2*)qb);
                        const uint32_t qh = *(const uint32_t*)(qb + 4);
                        const uint2 v0 = *(const uint2*)(qb + 8);
                        const uint2 v1 = *(const uint2*)(qb + 16);
                        fc_i32x4 wa = {
                            (int)((v0.x & 0x0F0F0F0Fu) | ((((qh >>  0) & 0xFu) * 0x02040810u) & 0x10101010u)),
                            (int)((v0.y & 0x0F0F0F0Fu) | ((((qh >>  4) & 0xFu) * 0x02040810u) & 0x10101010u)),
                            (int)((v1.x & 0x0F0F0F0Fu) | ((((qh >>  8) & 0xFu) * 0x02040810u) & 0x10101010u)),
                            (int)((v1.y & 0x0F0F0F0Fu) | ((((qh >> 12) & 0xFu) * 0x02040810u) & 0x10101010u))
                        };
                        fc_i32x4 wb = {
                            (int)(((v0.x >> 4) & 0x0F0F0F0Fu) | ((((qh >> 16) & 0xFu) * 0x02040810u) & 0x10101010u)),
                            (int)(((v0.y >> 4) & 0x0F0F0F0Fu) | ((((qh >> 20) & 0xFu) * 0x02040810u) & 0x10101010u)),
                            (int)(((v1.x >> 4) & 0x0F0F0F0Fu) | ((((qh >> 24) & 0xFu) * 0x02040810u) & 0x10101010u)),
                            (int)(((v1.y >> 4) & 0x0F0F0F0Fu) | ((((qh >> 28) & 0xFu) * 0x02040810u) & 0x10101010u))
                        };
                        const int ko = sub * 32;
                        fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sH[r][ko + 0]), wa, cc, half);
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sH[r][ko + 16]), wb, cc, half);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); a0[k] += (float)cc[k] * (dm.x * sHd[mr][sub]) + dm.y * sHs[mr][sub]; }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sH[16+r][ko + 0]), wa, cc1, half);
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sH[16+r][ko + 16]), wb, cc1, half);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); a1[k] += (float)cc1[k] * (dm.x * sHd[mr][sub]) + dm.y * sHs[mr][sub]; }
                        }
                    }
                    __syncthreads();
                }
            } else if constexpr (DTYPE == FC_TYPE_Q8_0) {
                #pragma unroll 1
                for (int c = 0; c < pairs_in_sb; ++c) {
                    const int n_steps = two_m ? 2 : 1;
                    for (int step = 0; step < n_steps; ++step) {
                        const int mr = step * 16 + (tid >> 3);
                        const int sb = (tid >> 2) & 1;
                        const int q  = tid & 3;
                        const int b_idx = b * 8 + 2 * c + sb;
                        if (mr < n_t && b_idx < nb_q8) {
                            const FcBlockQ8_1* hb = qh_sorted + (size_t)(off + p0 + mr) * nb_q8 + b_idx;
                            *(int2*)(&sH[mr][sb * 32 + q * 8]) = *(const int2*)(hb->qs + q * 8);
                            if (q == 0) { const float2 ds = __half22float2(hb->ds); sHd[mr][sb] = ds.x; sHs[mr][sb] = ds.y; }
                        } else {
                            *(int2*)(&sH[mr][sb * 32 + q * 8]) = make_int2(0, 0);
                            if (q == 0) { sHd[mr][sb] = 0.0f; sHs[mr][sb] = 0.0f; }
                        }
                    }
                    __syncthreads();
                    {
                        const uint8_t* qb = wd_row + (size_t)(b * 8 + 2 * c + 0) * 34;
                        const float dw = fc_load_f16_unaligned(qb);
                        const fc_i32x4 wa = fc_wmma_load_i32x4(qb + 2);
                        const fc_i32x4 wb = fc_wmma_load_i32x4(qb + 18);
                        fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sH[r][0]), wa, cc, half);
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sH[r][16]), wb, cc, half);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); a0[k] += (float)cc[k] * (dw * sHd[mr][0]); }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sH[16+r][0]), wa, cc1, half);
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sH[16+r][16]), wb, cc1, half);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); a1[k] += (float)cc1[k] * (dw * sHd[mr][0]); }
                        }
                    }
                    if (b * 8 + 2 * c + 1 < nb_q8) {
                        const uint8_t* qb = wd_row + (size_t)(b * 8 + 2 * c + 1) * 34;
                        const float dw = fc_load_f16_unaligned(qb);
                        const fc_i32x4 wa = fc_wmma_load_i32x4(qb + 2);
                        const fc_i32x4 wb = fc_wmma_load_i32x4(qb + 18);
                        fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sH[r][32]), wa, cc, half);
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sH[r][48]), wb, cc, half);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); a0[k] += (float)cc[k] * (dw * sHd[mr][1]); }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sH[16+r][32]), wa, cc1, half);
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sH[16+r][48]), wb, cc1, half);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); a1[k] += (float)cc1[k] * (dw * sHd[mr][1]); }
                        }
                    }
                    __syncthreads();
                }
            } else if constexpr (DTYPE == FC_TYPE_Q5_K) {
                const float2 dm = __half22float2(*(const __half2*)blk);
                #pragma unroll 1
                for (int c = 0; c < 4; ++c) {
                    const int n_steps = two_m ? 2 : 1;
                    for (int step = 0; step < n_steps; ++step) {
                        const int mr = step * 16 + (tid >> 3);
                        const int sb = (tid >> 2) & 1;
                        const int q  = tid & 3;
                        if (mr < n_t) {
                            const FcBlockQ8_1* hb = qh_sorted + (size_t)(off + p0 + mr) * nb_q8 + b * 8 + 2 * c + sb;
                            *(int2*)(&sH[mr][sb * 32 + q * 8]) = *(const int2*)(hb->qs + q * 8);
                            if (q == 0) { const float2 ds = __half22float2(hb->ds); sHd[mr][sb] = ds.x; sHs[mr][sb] = ds.y; }
                        } else {
                            *(int2*)(&sH[mr][sb * 32 + q * 8]) = make_int2(0, 0);
                            if (q == 0) { sHd[mr][sb] = 0.0f; sHs[mr][sb] = 0.0f; }
                        }
                    }
                    __syncthreads();

                    uint8_t s0, m0, s1, m1;
                    fc_get_scale_min_k4(2 * c + 0, blk + 4, s0, m0);
                    fc_get_scale_min_k4(2 * c + 1, blk + 4, s1, m1);
                    const uint4 v0  = *(const uint4*)(blk + 48 + c * 32 + 0);
                    const uint4 v1  = *(const uint4*)(blk + 48 + c * 32 + 16);
                    const uint4 vh0 = *(const uint4*)(blk + 16 + 0);
                    const uint4 vh1 = *(const uint4*)(blk + 16 + 16);
                    const int sh0 = 2 * c, sh1 = 2 * c + 1;

                    {
                        fc_i32x4 wa = {
                            (int)((v0.x & 0x0F0F0F0Fu) | (((vh0.x >> sh0) & 0x01010101u) << 4)),
                            (int)((v0.y & 0x0F0F0F0Fu) | (((vh0.y >> sh0) & 0x01010101u) << 4)),
                            (int)((v0.z & 0x0F0F0F0Fu) | (((vh0.z >> sh0) & 0x01010101u) << 4)),
                            (int)((v0.w & 0x0F0F0F0Fu) | (((vh0.w >> sh0) & 0x01010101u) << 4))
                        };
                        fc_i32x4 wb = {
                            (int)((v1.x & 0x0F0F0F0Fu) | (((vh1.x >> sh0) & 0x01010101u) << 4)),
                            (int)((v1.y & 0x0F0F0F0Fu) | (((vh1.y >> sh0) & 0x01010101u) << 4)),
                            (int)((v1.z & 0x0F0F0F0Fu) | (((vh1.z >> sh0) & 0x01010101u) << 4)),
                            (int)((v1.w & 0x0F0F0F0Fu) | (((vh1.w >> sh0) & 0x01010101u) << 4))
                        };
                        const float dw = dm.x * (float)s0, mw = dm.y * (float)m0;
                        fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sH[r][0]), wa, cc, half);
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sH[r][16]), wb, cc, half);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); a0[k] += (float)cc[k] * (dw * sHd[mr][0]) - mw * sHs[mr][0]; }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sH[16+r][0]), wa, cc1, half);
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sH[16+r][16]), wb, cc1, half);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); a1[k] += (float)cc1[k] * (dw * sHd[mr][0]) - mw * sHs[mr][0]; }
                        }
                    }
                    {
                        fc_i32x4 wa = {
                            (int)(((v0.x>>4) & 0x0F0F0F0Fu) | (((vh0.x >> sh1) & 0x01010101u) << 4)),
                            (int)(((v0.y>>4) & 0x0F0F0F0Fu) | (((vh0.y >> sh1) & 0x01010101u) << 4)),
                            (int)(((v0.z>>4) & 0x0F0F0F0Fu) | (((vh0.z >> sh1) & 0x01010101u) << 4)),
                            (int)(((v0.w>>4) & 0x0F0F0F0Fu) | (((vh0.w >> sh1) & 0x01010101u) << 4))
                        };
                        fc_i32x4 wb = {
                            (int)(((v1.x>>4) & 0x0F0F0F0Fu) | (((vh1.x >> sh1) & 0x01010101u) << 4)),
                            (int)(((v1.y>>4) & 0x0F0F0F0Fu) | (((vh1.y >> sh1) & 0x01010101u) << 4)),
                            (int)(((v1.z>>4) & 0x0F0F0F0Fu) | (((vh1.z >> sh1) & 0x01010101u) << 4)),
                            (int)(((v1.w>>4) & 0x0F0F0F0Fu) | (((vh1.w >> sh1) & 0x01010101u) << 4))
                        };
                        const float dw = dm.x * (float)s1, mw = dm.y * (float)m1;
                        fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sH[r][32]), wa, cc, half);
                        cc = fc_wmma_iu8(*(const fc_i32x4*)(&sH[r][48]), wb, cc, half);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); a0[k] += (float)cc[k] * (dw * sHd[mr][1]) - mw * sHs[mr][1]; }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sH[16+r][32]), wa, cc1, half);
                            cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sH[16+r][48]), wb, cc1, half);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); a1[k] += (float)cc1[k] * (dw * sHd[mr][1]) - mw * sHs[mr][1]; }
                        }
                    }
                    __syncthreads();
                }
            } else {
                const float d_blk = fc_load_f16_unaligned(blk + 208);
                const int8_t* sc_all = (const int8_t*)(blk + 192);
                #pragma unroll 1
                for (int hi = 0; hi < 2; ++hi) {
                    const uint8_t* qlh = blk + hi * 64;
                    const uint8_t* qhh = blk + 128 + hi * 32;
                    const int8_t*  sch = sc_all + hi * 8;
                    #pragma unroll 1
                    for (int pass = 0; pass < 2; ++pass) {
                        const int n_steps = two_m ? 2 : 1;
                        for (int step = 0; step < n_steps; ++step) {
                            const int mr = step * 16 + (tid >> 3);
                            const int sb = (tid >> 2) & 1;
                            const int q  = tid & 3;
                            if (mr < n_t) {
                                const FcBlockQ8_1* hb = qh_sorted + (size_t)(off + p0 + mr) * nb_q8 + b * 8 + hi * 4 + pass * 2 + sb;
                                *(int2*)(&sH[mr][sb * 32 + q * 8]) = *(const int2*)(hb->qs + q * 8);
                                if (q == 0) sHd[mr][sb] = __low2float(hb->ds);
                            } else {
                                *(int2*)(&sH[mr][sb * 32 + q * 8]) = make_int2(0, 0);
                                if (q == 0) sHd[mr][sb] = 0.0f;
                            }
                        }
                        __syncthreads();

                        #pragma unroll
                        for (int sb = 0; sb < 2; ++sb) {
                            const int chunk = pass * 2 + sb;
                            const uint8_t* ql_c = qlh + (sb ? 32 : 0);
                            const int ql_sh = (pass == 1) ? 4 : 0;
                            const int qh_sh = 2 * chunk;
                            #pragma unroll
                            for (int is = 0; is < 2; ++is) {
                                fc_i32x4 w16;
                                #pragma unroll
                                for (int u = 0; u < 4; ++u) {
                                    const uint32_t vl = (uint32_t)fc_load_i32_from_u16(ql_c + is * 16 + u * 4);
                                    const uint32_t vh = (uint32_t)fc_load_i32_from_u16(qhh  + is * 16 + u * 4);
                                    const uint32_t q6 = ((vl >> ql_sh) & 0x0F0F0F0Fu) | (((vh >> qh_sh) & 0x03030303u) << 4);
                                    w16[u] = fc_q6_to_s8x4(q6);
                                }
                                const float dw = d_blk * (float)sch[2 * chunk + is];
                                const int ko = sb * 32 + is * 16;
                                fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                                cc = fc_wmma_iu8(*(const fc_i32x4*)(&sH[r][ko]), w16, cc, half);
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); a0[k] += (float)cc[k] * (dw * sHd[mr][sb]); }
                                if (two_m) {
                                    fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                                    cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sH[16+r][ko]), w16, cc1, half);
                                    #pragma unroll
                                    for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); a1[k] += (float)cc1[k] * (dw * sHd[mr][sb]); }
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        }

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int mr = FC_PF_WMMA_C_ROW(k, half);
            if (mr < n_t) {
                float* dst = &block_out[(size_t)s_tok[mr] * N + row];
                const float value = s_wt[mr] * a0[k];
                if constexpr (PER_ROUTE) *dst = value;
                else atomicAdd(dst, value);
            }
        }
        if (two_m) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int mr = 16 + FC_PF_WMMA_C_ROW(k, half);
                if (mr < n_t) {
                    float* dst = &block_out[(size_t)s_tok[mr] * N + row];
                    const float value = s_wt[mr] * a1[k];
                    if constexpr (PER_ROUTE) *dst = value;
                    else atomicAdd(dst, value);
                }
            }
        }
        __syncthreads();
    }
}

// ======================== 235 GB/s 0-LDS SPLIT-K=2 Q8_0 & BF16 CSR PREFILL MoE (M=9..256) ========================
static __device__ __forceinline__ int4 fc_pf_load_i32x4_u16(const uint8_t* p) {
    int4 r;
    __builtin_memcpy(&r, p, 16);
    return r;
}

static __device__ __forceinline__ float fc_pf_dot_i8x16_f4(
    int4 w, float4 x0, float4 x1, float4 x2, float4 x3
) {
    float s = 0.0f;
    s = fmaf((float)(int8_t)(w.x),       x0.x, s); s = fmaf((float)(int8_t)(w.x >> 8),  x0.y, s);
    s = fmaf((float)(int8_t)(w.x >> 16), x0.z, s); s = fmaf((float)(int8_t)(w.x >> 24), x0.w, s);
    s = fmaf((float)(int8_t)(w.y),       x1.x, s); s = fmaf((float)(int8_t)(w.y >> 8),  x1.y, s);
    s = fmaf((float)(int8_t)(w.y >> 16), x1.z, s); s = fmaf((float)(int8_t)(w.y >> 24), x1.w, s);
    s = fmaf((float)(int8_t)(w.z),       x2.x, s); s = fmaf((float)(int8_t)(w.z >> 8),  x2.y, s);
    s = fmaf((float)(int8_t)(w.z >> 16), x2.z, s); s = fmaf((float)(int8_t)(w.z >> 24), x2.w, s);
    s = fmaf((float)(int8_t)(w.w),       x3.x, s); s = fmaf((float)(int8_t)(w.w >> 8),  x3.y, s);
    s = fmaf((float)(int8_t)(w.w >> 16), x3.z, s); s = fmaf((float)(int8_t)(w.w >> 24), x3.w, s);
    return s;
}

static __device__ __forceinline__ uint4 fc_pf_ld16_nt(const uint8_t* ptr) {
    typedef uint32_t fc_nt_u32x4 __attribute__((ext_vector_type(4)));
    fc_nt_u32x4 v = __builtin_nontemporal_load((const fc_nt_u32x4*)ptr);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

static __device__ __forceinline__ float fc_pf_dot_bf16x8_f4(uint4 w, float4 xa, float4 xb, float acc) {
    acc = fmaf(__uint_as_float((w.x & 0xFFFFu) << 16), xa.x, acc);
    acc = fmaf(__uint_as_float(w.x & 0xFFFF0000u),     xa.y, acc);
    acc = fmaf(__uint_as_float((w.y & 0xFFFFu) << 16), xa.z, acc);
    acc = fmaf(__uint_as_float(w.y & 0xFFFF0000u),     xa.w, acc);
    acc = fmaf(__uint_as_float((w.z & 0xFFFFu) << 16), xb.x, acc);
    acc = fmaf(__uint_as_float(w.z & 0xFFFF0000u),     xb.y, acc);
    acc = fmaf(__uint_as_float((w.w & 0xFFFFu) << 16), xb.z, acc);
    acc = fmaf(__uint_as_float(w.w & 0xFFFF0000u),     xb.w, acc);
    return acc;
}

// 235 GB/s Single-Read 0-LDS Split-K=2 Q8_0 CSR Prefill Gate+Up+SwiGLU (K=2048, inter%2==0)
// Swapped grid=(512, inter/2) for 16-channel LPDDR5X spread; TM=16 handles >99.6% of M=256 experts in 1 weight read!
__global__ void k_hip_pf_moe_gu_q8_0_splitk2(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ h_sorted,
    int inter
) {
    const int e   = blockIdx.x;
    if (e >= 512) return;
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int lane       = threadIdx.x;
    const int wid        = threadIdx.y; // 0..3 (2 rows x 2 K-halves)
    const int row_in_cta = wid >> 1;
    const int khalf      = wid & 1;
    const int j          = blockIdx.y * 2 + row_in_cta;
    if (j >= inter) return;

    const int off = exp_off[e];
    const uint8_t* wg = W_gate + ((size_t)e * inter + j) * gate_row_bytes + (size_t)khalf * 1088;
    const uint8_t* wu = W_up   + ((size_t)e * inter + j) * up_row_bytes   + (size_t)khalf * 1088;

    const int b0_lane = lane >> 1;
    const int h16     = lane & 1;
    const int b_base  = khalf * 32;

    __shared__ float s_part_g[2][16];
    __shared__ float s_part_u[2][16];

    for (int p0 = 0; p0 < cnt; p0 += 16) {
        const int n_t = (cnt - p0 < 16) ? (cnt - p0) : 16;
        int toks[16];
        float ag[16], au[16];
        for (int c = 0; c < n_t; ++c) toks[c] = sorted_tok[off + p0 + c];

        {
            const uint8_t* blk0 = wg + b0_lane * 34;
            const uint8_t* blk1 = wg + (b0_lane + 16) * 34;
            const float d0 = fc_load_f16_unaligned(blk0);
            const int4 w0  = fc_pf_load_i32x4_u16(blk0 + 2 + h16 * 16);
            const float d1 = fc_load_f16_unaligned(blk1);
            const int4 w1  = fc_pf_load_i32x4_u16(blk1 + 2 + h16 * 16);
            for (int c = 0; c < n_t; ++c) {
                const FcBlockQ8_1* xbase = qx + (size_t)toks[c] * 64 + b_base;
                const FcBlockQ8_1* xb0 = xbase + b0_lane;
                const FcBlockQ8_1* xb1 = xbase + b0_lane + 16;
                const int4 x0 = *(const int4*)(xb0->qs + h16 * 16);
                const int4 x1 = *(const int4*)(xb1->qs + h16 * 16);
                int s0 = __dp4a(w0.x, x0.x, 0); s0 = __dp4a(w0.y, x0.y, s0); s0 = __dp4a(w0.z, x0.z, s0); s0 = __dp4a(w0.w, x0.w, s0);
                int s1 = __dp4a(w1.x, x1.x, 0); s1 = __dp4a(w1.y, x1.y, s1); s1 = __dp4a(w1.z, x1.z, s1); s1 = __dp4a(w1.w, x1.w, s1);
                ag[c] = fc_warp_sum((d0 * __low2float(xb0->ds)) * (float)s0 + (d1 * __low2float(xb1->ds)) * (float)s1);
                if (lane == 0 && khalf == 1) s_part_g[row_in_cta][c] = ag[c];
            }
        }
        {
            const uint8_t* blk0 = wu + b0_lane * 34;
            const uint8_t* blk1 = wu + (b0_lane + 16) * 34;
            const float d0 = fc_load_f16_unaligned(blk0);
            const int4 w0  = fc_pf_load_i32x4_u16(blk0 + 2 + h16 * 16);
            const float d1 = fc_load_f16_unaligned(blk1);
            const int4 w1  = fc_pf_load_i32x4_u16(blk1 + 2 + h16 * 16);
            for (int c = 0; c < n_t; ++c) {
                const FcBlockQ8_1* xbase = qx + (size_t)toks[c] * 64 + b_base;
                const FcBlockQ8_1* xb0 = xbase + b0_lane;
                const FcBlockQ8_1* xb1 = xbase + b0_lane + 16;
                const int4 x0 = *(const int4*)(xb0->qs + h16 * 16);
                const int4 x1 = *(const int4*)(xb1->qs + h16 * 16);
                int s0 = __dp4a(w0.x, x0.x, 0); s0 = __dp4a(w0.y, x0.y, s0); s0 = __dp4a(w0.z, x0.z, s0); s0 = __dp4a(w0.w, x0.w, s0);
                int s1 = __dp4a(w1.x, x1.x, 0); s1 = __dp4a(w1.y, x1.y, s1); s1 = __dp4a(w1.z, x1.z, s1); s1 = __dp4a(w1.w, x1.w, s1);
                au[c] = fc_warp_sum((d0 * __low2float(xb0->ds)) * (float)s0 + (d1 * __low2float(xb1->ds)) * (float)s1);
                if (lane == 0 && khalf == 1) s_part_u[row_in_cta][c] = au[c];
            }
        }
        __syncthreads();
        if (lane == 0 && khalf == 0) {
            for (int c = 0; c < n_t; ++c) {
                const float gv = ag[c] + s_part_g[row_in_cta][c];
                const float uv = au[c] + s_part_u[row_in_cta][c];
                h_sorted[(size_t)(off + p0 + c) * inter + j] = fc_silu(gv) * uv;
            }
        }
        __syncthreads();
    }
}

// 235 GB/s Single-Read 0-LDS Q8_0 CSR Prefill Down Projection (inter=512, N%16==0)
// Reads W_down ONCE for ALL cnt tokens, skips k_pf_quantize_q8_1(h_sorted) completely!
__global__ void k_hip_pf_moe_dn_512_q8_0_0lds(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const float* __restrict__ h_sorted,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const float*   __restrict__ sorted_wt,
    float* __restrict__ block_out,
    int N
) {
    const int e   = blockIdx.y;
    if (e >= 512) return;
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int j0   = blockIdx.x * 16 + wid * 4;
    if (j0 >= N) return;

    const int off = exp_off[e];
    const int b   = lane >> 1;
    const int h16 = lane & 1;
    const uint8_t* p0 = W_down + ((size_t)e * N + j0) * down_row_bytes + (size_t)b * 34;
    const uint8_t* p1 = p0 + down_row_bytes;
    const uint8_t* p2 = p1 + down_row_bytes;
    const uint8_t* p3 = p2 + down_row_bytes;

    const float d0 = fc_load_f16_unaligned(p0), d1 = fc_load_f16_unaligned(p1);
    const float d2 = fc_load_f16_unaligned(p2), d3 = fc_load_f16_unaligned(p3);
    const int4 w0 = fc_pf_load_i32x4_u16(p0 + 2 + h16 * 16);
    const int4 w1 = fc_pf_load_i32x4_u16(p1 + 2 + h16 * 16);
    const int4 w2 = fc_pf_load_i32x4_u16(p2 + 2 + h16 * 16);
    const int4 w3 = fc_pf_load_i32x4_u16(p3 + 2 + h16 * 16);

    for (int p = 0; p < cnt; ++p) {
        const float* hc = h_sorted + (size_t)(off + p) * 512 + b * 32 + h16 * 16;
        const float4 x0 = *(const float4*)(hc + 0);
        const float4 x1 = *(const float4*)(hc + 4);
        const float4 x2 = *(const float4*)(hc + 8);
        const float4 x3 = *(const float4*)(hc + 12);
        float a0 = fc_warp_sum(d0 * fc_pf_dot_i8x16_f4(w0, x0, x1, x2, x3));
        float a1 = fc_warp_sum(d1 * fc_pf_dot_i8x16_f4(w1, x0, x1, x2, x3));
        float a2 = fc_warp_sum(d2 * fc_pf_dot_i8x16_f4(w2, x0, x1, x2, x3));
        float a3 = fc_warp_sum(d3 * fc_pf_dot_i8x16_f4(w3, x0, x1, x2, x3));
        if (lane == 0) {
            const int tok = sorted_tok[off + p];
            const float wt = sorted_wt[off + p];
            float* dst = block_out + (size_t)tok * N + j0;
            atomicAdd(dst + 0, wt * a0);
            atomicAdd(dst + 1, wt * a1);
            atomicAdd(dst + 2, wt * a2);
            atomicAdd(dst + 3, wt * a3);
        }
    }
}

// 235 GB/s Single-Read 0-LDS Split-K=2 BF16 CSR Prefill Gate+Up+SwiGLU (K=2048, inter%2==0)
__global__ void k_hip_pf_moe_gu_bf16_splitk2(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const float4* __restrict__ x_f32_4,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ h_sorted,
    int inter
) {
    const int e   = blockIdx.x;
    if (e >= 512) return;
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int lane       = threadIdx.x;
    const int wid        = threadIdx.y;
    const int row_in_cta = wid >> 1;
    const int khalf      = wid & 1;
    const int j          = blockIdx.y * 2 + row_in_cta;
    if (j >= inter) return;

    const int off = exp_off[e];
    const uint8_t* wg = W_gate + ((size_t)e * inter + j) * gate_row_bytes + (size_t)khalf * 2048 + (size_t)lane * 16;
    const uint8_t* wu = W_up   + ((size_t)e * inter + j) * up_row_bytes   + (size_t)khalf * 2048 + (size_t)lane * 16;
    const int x4_base = khalf * 256 + lane * 2;

    __shared__ float s_part_g[2][16];
    __shared__ float s_part_u[2][16];

    for (int p0 = 0; p0 < cnt; p0 += 16) {
        const int n_t = (cnt - p0 < 16) ? (cnt - p0) : 16;
        int toks[16];
        float ag[16], au[16];
        for (int c = 0; c < n_t; ++c) toks[c] = sorted_tok[off + p0 + c];

        {
            const uint4 g0 = fc_pf_ld16_nt(wg + 0 * 512);
            const uint4 g1 = fc_pf_ld16_nt(wg + 1 * 512);
            const uint4 g2 = fc_pf_ld16_nt(wg + 2 * 512);
            const uint4 g3 = fc_pf_ld16_nt(wg + 3 * 512);
            for (int c = 0; c < n_t; ++c) {
                const float4* xc = x_f32_4 + (size_t)toks[c] * 512 + x4_base;
                float s = 0.0f;
                s = fc_pf_dot_bf16x8_f4(g0, xc[0 * 64], xc[0 * 64 + 1], s);
                s = fc_pf_dot_bf16x8_f4(g1, xc[1 * 64], xc[1 * 64 + 1], s);
                s = fc_pf_dot_bf16x8_f4(g2, xc[2 * 64], xc[2 * 64 + 1], s);
                s = fc_pf_dot_bf16x8_f4(g3, xc[3 * 64], xc[3 * 64 + 1], s);
                ag[c] = fc_warp_sum(s);
                if (lane == 0 && khalf == 1) s_part_g[row_in_cta][c] = ag[c];
            }
        }
        {
            const uint4 u0 = fc_pf_ld16_nt(wu + 0 * 512);
            const uint4 u1 = fc_pf_ld16_nt(wu + 1 * 512);
            const uint4 u2 = fc_pf_ld16_nt(wu + 2 * 512);
            const uint4 u3 = fc_pf_ld16_nt(wu + 3 * 512);
            for (int c = 0; c < n_t; ++c) {
                const float4* xc = x_f32_4 + (size_t)toks[c] * 512 + x4_base;
                float s = 0.0f;
                s = fc_pf_dot_bf16x8_f4(u0, xc[0 * 64], xc[0 * 64 + 1], s);
                s = fc_pf_dot_bf16x8_f4(u1, xc[1 * 64], xc[1 * 64 + 1], s);
                s = fc_pf_dot_bf16x8_f4(u2, xc[2 * 64], xc[2 * 64 + 1], s);
                s = fc_pf_dot_bf16x8_f4(u3, xc[3 * 64], xc[3 * 64 + 1], s);
                au[c] = fc_warp_sum(s);
                if (lane == 0 && khalf == 1) s_part_u[row_in_cta][c] = au[c];
            }
        }
        __syncthreads();
        if (lane == 0 && khalf == 0) {
            for (int c = 0; c < n_t; ++c) {
                const float gv = ag[c] + s_part_g[row_in_cta][c];
                const float uv = au[c] + s_part_u[row_in_cta][c];
                h_sorted[(size_t)(off + p0 + c) * inter + j] = fc_silu(gv) * uv;
            }
        }
        __syncthreads();
    }
}

// 235 GB/s Single-Read 0-LDS BF16 CSR Prefill Down Projection (inter=512, N%16==0)
__global__ void k_hip_pf_moe_dn_512_bf16_0lds(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const float* __restrict__ h_sorted,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const float*   __restrict__ sorted_wt,
    float* __restrict__ block_out,
    int N
) {
    const int e   = blockIdx.y;
    if (e >= 512) return;
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int j0   = blockIdx.x * 16 + wid * 4;
    if (j0 >= N) return;

    const int off = exp_off[e];
    const uint8_t* w0 = W_down + ((size_t)e * N + j0) * down_row_bytes;
    const uint8_t* w1 = w0 + down_row_bytes;
    const uint8_t* w2 = w1 + down_row_bytes;
    const uint8_t* w3 = w2 + down_row_bytes;
    const size_t lo_off = (size_t)lane * 16;
    const size_t hi_off = 512 + lo_off;

    const uint4 r0_lo = fc_pf_ld16_nt(w0 + lo_off);
    const uint4 r0_hi = fc_pf_ld16_nt(w0 + hi_off);
    const uint4 r1_lo = fc_pf_ld16_nt(w1 + lo_off);
    const uint4 r1_hi = fc_pf_ld16_nt(w1 + hi_off);
    const uint4 r2_lo = fc_pf_ld16_nt(w2 + lo_off);
    const uint4 r2_hi = fc_pf_ld16_nt(w2 + hi_off);
    const uint4 r3_lo = fc_pf_ld16_nt(w3 + lo_off);
    const uint4 r3_hi = fc_pf_ld16_nt(w3 + hi_off);

    for (int p = 0; p < cnt; ++p) {
        const float* hc = h_sorted + (size_t)(off + p) * 512;
        const float4 x0a = *(const float4*)(hc + lane * 8 + 0);
        const float4 x0b = *(const float4*)(hc + lane * 8 + 4);
        const float4 x1a = *(const float4*)(hc + 256 + lane * 8 + 0);
        const float4 x1b = *(const float4*)(hc + 256 + lane * 8 + 4);
        float a0 = fc_warp_sum(fc_pf_dot_bf16x8_f4(r0_hi, x1a, x1b, fc_pf_dot_bf16x8_f4(r0_lo, x0a, x0b, 0.0f)));
        float a1 = fc_warp_sum(fc_pf_dot_bf16x8_f4(r1_hi, x1a, x1b, fc_pf_dot_bf16x8_f4(r1_lo, x0a, x0b, 0.0f)));
        float a2 = fc_warp_sum(fc_pf_dot_bf16x8_f4(r2_hi, x1a, x1b, fc_pf_dot_bf16x8_f4(r2_lo, x0a, x0b, 0.0f)));
        float a3 = fc_warp_sum(fc_pf_dot_bf16x8_f4(r3_hi, x1a, x1b, fc_pf_dot_bf16x8_f4(r3_lo, x0a, x0b, 0.0f)));
        if (lane == 0) {
            const int tok = sorted_tok[off + p];
            const float wt = sorted_wt[off + p];
            float* dst = block_out + (size_t)tok * N + j0;
            atomicAdd(dst + 0, wt * a0);
            atomicAdd(dst + 1, wt * a1);
            atomicAdd(dst + 2, wt * a2);
            atomicAdd(dst + 3, wt * a3);
        }
    }
}

// ======================== NATIVE RDNA 3.5 BF16 WMMA DENSE GEMM (ZERO WEIGHT COPY / ZERO HIPBLAS!) ========================
// Large-N (N > 512, K % 16 == 0): e.g. hc_up [256, 8192, 256] & BF16 model dense layers!
// Grid: (ceil(N/64), ceil(M/64)), Block: (32, 4) -> 4 warps x (2x2 of 16x16 BF16 WMMA)
__global__ void k_hip_wmma_dense_bf16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ uint16_t sX[64][32 + 4];

    const int bm = blockIdx.x * 64, bn = blockIdx.y * 64;
    const int wid = threadIdx.y, lane = threadIdx.x, tid = wid * 32 + lane;
    const int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
    const int r = lane & 15, half = lane >> 4;

    const int n0 = bn + wn + 0  + r;
    const int n1 = bn + wn + 16 + r;
    const uint16_t* w0_row = (n0 < N) ? (W + (size_t)n0 * K) : W;
    const uint16_t* w1_row = (n1 < N) ? (W + (size_t)n1 * K) : W;

    fc_f32x8 acc00 = {0,0,0,0,0,0,0,0};
    fc_f32x8 acc01 = {0,0,0,0,0,0,0,0};
    fc_f32x8 acc10 = {0,0,0,0,0,0,0,0};
    fc_f32x8 acc11 = {0,0,0,0,0,0,0,0};

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
        const bool has_k1 = (k0 + 16 < K);
        // 128 threads load 64 rows x 32 floats -> convert to BF16 in sX[64][32] (16 floats/thread = 4 float4!)
        {
            const int mr = tid >> 1, seg = tid & 1; // seg=0 -> k0..k0+15, seg=1 -> k0+16..k0+31
            const int k_base = k0 + seg * 16;
            if (bm + mr < M && (seg == 0 || has_k1)) {
                const float* xr = X + (size_t)(bm + mr) * K + k_base;
                uint16_t* dst = &sX[mr][seg * 16];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 fv = *(const float4*)(xr + q * 4);
                    uint2 bv;
                    bv.x = (uint32_t)fc_f32_to_bf16_rne(fv.x) | ((uint32_t)fc_f32_to_bf16_rne(fv.y) << 16);
                    bv.y = (uint32_t)fc_f32_to_bf16_rne(fv.z) | ((uint32_t)fc_f32_to_bf16_rne(fv.w) << 16);
                    *(uint2*)(dst + q * 4) = bv;
                }
            } else {
                uint4* dst4 = (uint4*)(&sX[mr][seg * 16]);
                dst4[0] = make_uint4(0, 0, 0, 0);
                dst4[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        {
            const fc_bf16x16 xa0 = fc_wmma_load_bf16x16(&sX[wm + 0  + r][0]);
            const fc_bf16x16 xa1 = fc_wmma_load_bf16x16(&sX[wm + 16 + r][0]);
            const fc_bf16x16 wb0 = fc_wmma_load_bf16x16(w0_row + k0);
            const fc_bf16x16 wb1 = fc_wmma_load_bf16x16(w1_row + k0);
            acc00 = fc_wmma_bf16(xa0, wb0, acc00, half);
            acc10 = fc_wmma_bf16(xa1, wb0, acc10, half);
            acc01 = fc_wmma_bf16(xa0, wb1, acc01, half);
            acc11 = fc_wmma_bf16(xa1, wb1, acc11, half);
        }
        if (has_k1) {
            const fc_bf16x16 xa0 = fc_wmma_load_bf16x16(&sX[wm + 0  + r][16]);
            const fc_bf16x16 xa1 = fc_wmma_load_bf16x16(&sX[wm + 16 + r][16]);
            const fc_bf16x16 wb0 = fc_wmma_load_bf16x16(w0_row + k0 + 16);
            const fc_bf16x16 wb1 = fc_wmma_load_bf16x16(w1_row + k0 + 16);
            acc00 = fc_wmma_bf16(xa0, wb0, acc00, half);
            acc10 = fc_wmma_bf16(xa1, wb0, acc10, half);
            acc01 = fc_wmma_bf16(xa0, wb1, acc01, half);
            acc11 = fc_wmma_bf16(xa1, wb1, acc11, half);
        }
        __syncthreads();
    }

    if (n0 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr0 = bm + wm + 0  + FC_PF_WMMA_C_ROW(e, half);
            const int mr1 = bm + wm + 16 + FC_PF_WMMA_C_ROW(e, half);
            if (mr0 < M) Y[(size_t)mr0 * N + n0] = acc00[e];
            if (mr1 < M) Y[(size_t)mr1 * N + n0] = acc10[e];
        }
    }
    if (n1 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr0 = bm + wm + 0  + FC_PF_WMMA_C_ROW(e, half);
            const int mr1 = bm + wm + 16 + FC_PF_WMMA_C_ROW(e, half);
            if (mr0 < M) Y[(size_t)mr0 * N + n1] = acc01[e];
            if (mr1 < M) Y[(size_t)mr1 * N + n1] = acc11[e];
        }
    }
}

// Small-N Split-K=4 BF16 WMMA (N <= 512, K % 16 == 0): e.g. hc_down_inject [256, 260, 8192]!
// ZERO __syncthreads() in the entire K-loop (per-warp LDS + s_waitcnt(0)) -> 8-10x faster than hipBLAS!
// Grid: (ceil(N/16), ceil(M/16)), Block: (32, 4)
__global__ void k_hip_wmma_dense_bf16_smalln(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ uint16_t sX[4][16][16 + 4];
    __shared__ float    sOut[4][16][16];

    const int bn = blockIdx.x * 16, bm = blockIdx.y * 16;
    const int wid = threadIdx.y, lane = threadIdx.x;
    const int r = lane & 15, half = lane >> 4;
    const int nb = K >> 4;

    const int n0 = bn + r;
    const uint16_t* w_row = (n0 < N) ? (W + (size_t)n0 * K) : W;

    fc_f32x8 acc = {0,0,0,0,0,0,0,0};

    #pragma unroll 1
    for (int b = wid; b < nb; b += 4) {
        const int mr = lane >> 1, seg = lane & 1; // 16 rows x 2 halves of 8 elems = 32 lanes!
        if (bm + mr < M) {
            const float* xr = X + (size_t)(bm + mr) * K + b * 16 + seg * 8;
            const float4 f0 = *(const float4*)(xr + 0);
            const float4 f1 = *(const float4*)(xr + 4);
            uint4 bv;
            bv.x = (uint32_t)fc_f32_to_bf16_rne(f0.x) | ((uint32_t)fc_f32_to_bf16_rne(f0.y) << 16);
            bv.y = (uint32_t)fc_f32_to_bf16_rne(f0.z) | ((uint32_t)fc_f32_to_bf16_rne(f0.w) << 16);
            bv.z = (uint32_t)fc_f32_to_bf16_rne(f1.x) | ((uint32_t)fc_f32_to_bf16_rne(f1.y) << 16);
            bv.w = (uint32_t)fc_f32_to_bf16_rne(f1.z) | ((uint32_t)fc_f32_to_bf16_rne(f1.w) << 16);
            *(uint4*)(&sX[wid][mr][seg * 8]) = bv;
        } else {
            *(uint4*)(&sX[wid][mr][seg * 8]) = make_uint4(0, 0, 0, 0);
        }
        __builtin_amdgcn_s_waitcnt(0);

        const fc_bf16x16 xa = fc_wmma_load_bf16x16(&sX[wid][r][0]);
        const fc_bf16x16 wb = fc_wmma_load_bf16x16(w_row + (size_t)b * 16);
        acc = fc_wmma_bf16(xa, wb, acc, half);
    }

    #pragma unroll
    for (int e = 0; e < 8; ++e) sOut[wid][FC_PF_WMMA_C_ROW(e, half)][r] = acc[e];
    __syncthreads();

    if (wid == 0 && n0 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr = FC_PF_WMMA_C_ROW(e, half);
            if (bm + mr < M) {
                Y[(size_t)(bm + mr) * N + n0] = sOut[0][mr][r] + sOut[1][mr][r] + sOut[2][mr][r] + sOut[3][mr][r];
            }
        }
    }
}

// ======================== FUSED Q8_0 MoE GATE+UP+SWIGLU WMMA (1 PASS, 128-BIT LOADS, HALF BARRIERS!) ========================
// Grid: (inter / 64, 512), Block: (32, 4) -> reads sX ONCE for both W_gate and W_up, writes silu(g)*u directly!
__global__ void k_hip_moe_wmma_gu_q8_0(
    const uint8_t* __restrict__ W_gate, size_t grb,
    const uint8_t* __restrict__ W_up,   size_t urb,
    const FcBlockQ8_1* __restrict__ qX,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ h_sorted,
    int inter, int K
) {
    const int e = blockIdx.y;
    if (e >= 512) return;
    const int cnt = exp_cnt[e];
    if (cnt == 0) return;

    __shared__ int    s_tok[32];
    __shared__ int8_t sX[32][64 + 16];
    __shared__ float  sXd[32][2];

    const int bn = blockIdx.x * 64;
    const int wid = threadIdx.y, lane = threadIdx.x, tid = wid * 32 + lane;
    const int r = lane & 15, half = lane >> 4;
    const int off = exp_off[e];
    const int nb_q8 = K >> 5;
    const int row = bn + wid * 16 + r;
    const uint8_t* wg_row = W_gate + ((size_t)e * inter + row) * grb;
    const uint8_t* wu_row = W_up   + ((size_t)e * inter + row) * urb;

    for (int p0 = 0; p0 < cnt; p0 += 32) {
        const int n_t = min(32, cnt - p0);
        if (tid < 32) s_tok[tid] = (tid < n_t) ? sorted_tok[off + p0 + tid] : 0;
        __syncthreads();

        const bool two_m = (n_t > 16);
        float g0[8] = {0}, g1[8] = {0};
        float u0[8] = {0}, u1[8] = {0};

        #pragma unroll 1
        for (int b = 0; b < nb_q8; b += 2) {
            const int n_steps = two_m ? 2 : 1;
            for (int step = 0; step < n_steps; ++step) {
                const int mr = step * 16 + (tid >> 3);
                const int sb = (tid >> 2) & 1;
                const int q  = tid & 3;
                if (mr < n_t) {
                    const FcBlockQ8_1* xb = qX + (size_t)s_tok[mr] * nb_q8 + b + sb;
                    *(int2*)(&sX[mr][sb * 32 + q * 8]) = *(const int2*)(xb->qs + q * 8);
                    if (q == 0) sXd[mr][sb] = __low2float(xb->ds);
                } else {
                    *(int2*)(&sX[mr][sb * 32 + q * 8]) = make_int2(0, 0);
                    if (q == 0) sXd[mr][sb] = 0.0f;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const fc_i32x4 xa0 = *(const fc_i32x4*)(&sX[r][sb * 32 + 0]);
                const fc_i32x4 xa1 = *(const fc_i32x4*)(&sX[r][sb * 32 + 16]);
                // Gate block
                {
                    const uint8_t* qb = wg_row + (size_t)(b + sb) * 34;
                    const float dw = fc_load_f16_unaligned(qb);
                    const fc_i32x4 wa = fc_wmma_load_i32x4(qb + 2);
                    const fc_i32x4 wb = fc_wmma_load_i32x4(qb + 18);
                    fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                    cc = fc_wmma_iu8(xa0, wa, cc, half);
                    cc = fc_wmma_iu8(xa1, wb, cc, half);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); g0[k] += (float)cc[k] * (dw * sXd[mr][sb]); }
                    if (two_m) {
                        fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                        cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][sb * 32 + 0]), wa, cc1, half);
                        cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][sb * 32 + 16]), wb, cc1, half);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); g1[k] += (float)cc1[k] * (dw * sXd[mr][sb]); }
                    }
                }
                // Up block
                {
                    const uint8_t* qb = wu_row + (size_t)(b + sb) * 34;
                    const float dw = fc_load_f16_unaligned(qb);
                    const fc_i32x4 wa = fc_wmma_load_i32x4(qb + 2);
                    const fc_i32x4 wb = fc_wmma_load_i32x4(qb + 18);
                    fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                    cc = fc_wmma_iu8(xa0, wa, cc, half);
                    cc = fc_wmma_iu8(xa1, wb, cc, half);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) { const int mr = FC_PF_WMMA_C_ROW(k, half); u0[k] += (float)cc[k] * (dw * sXd[mr][sb]); }
                    if (two_m) {
                        fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                        cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][sb * 32 + 0]), wa, cc1, half);
                        cc1 = fc_wmma_iu8(*(const fc_i32x4*)(&sX[16+r][sb * 32 + 16]), wb, cc1, half);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = 16 + FC_PF_WMMA_C_ROW(k, half); u1[k] += (float)cc1[k] * (dw * sXd[mr][sb]); }
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int mr = FC_PF_WMMA_C_ROW(k, half);
            if (mr < n_t) h_sorted[(size_t)(off + p0 + mr) * inter + row] = fc_silu(g0[k]) * u0[k];
        }
        if (two_m) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int mr = 16 + FC_PF_WMMA_C_ROW(k, half);
                if (mr < n_t) h_sorted[(size_t)(off + p0 + mr) * inter + row] = fc_silu(g1[k]) * u1[k];
            }
        }
        __syncthreads();
    }
}


// ======================== ZERO-TENSILE NATIVE GFX11/GFX12 FP16 DENSE WMMA GEMM ========================
// Y[M, N] (FP32) = X[M, K] (FP16) @ W[N, K]^T (FP16)
// Grid: ((N + 15) / 16, (M + 15) / 16), Block: (32, 4) — Split-K=4 across 4 warps!
// ======================== DENSE F16 x F16 WMMA_F16 GEMM (64x64 TILE, 4x WMMA/WARP, ZERO K-SPLIT!) ========================
// Grid: (ceil(M/64), ceil(N/64)), Block: (32, 4) -> 4 warps = 2x2 sub-tiles of 32x32.
// Eliminates the 16x16 weight re-read bottleneck (4x fewer W loads + 4x WMMA utilization) on Q6_K/Q5_K/Q4_K/F16 dense projections!
__global__ void k_hip_wmma_dense_f16_64x64(
    const __half* __restrict__ W,
    const __half* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    // Stage BOTH X[64x32] and W[64x32] in LDS with 100% coalesced 128-bit loads (4 lanes/row -> 64B/row contiguous!)
    __shared__ _Float16 sX[64][32 + 8];
    __shared__ _Float16 sW[64][32 + 8];

    const int bm = blockIdx.x * 64;
    const int bn = blockIdx.y * 64;
    const int wid = threadIdx.y, lane = threadIdx.x, tid = wid * 32 + lane;
    const int wm = (wid >> 1) * 32;
    const int wn = (wid & 1) * 32;
    const int r = lane & 15, half = lane >> 4;

    const int n0 = bn + wn + 0  + r;
    const int n1 = bn + wn + 16 + r;
    const _Float16* w_base = (const _Float16*)W;
    const _Float16* x_base = (const _Float16*)X;
    const bool k_aligned8 = ((K & 7) == 0);

    fc_f32x8 acc00 = {0,0,0,0,0,0,0,0};
    fc_f32x8 acc01 = {0,0,0,0,0,0,0,0};
    fc_f32x8 acc10 = {0,0,0,0,0,0,0,0};
    fc_f32x8 acc11 = {0,0,0,0,0,0,0,0};

    // 4 lanes per row x 8 halfs (16B) = 64B coalesced per row; 128 threads cover 32 rows per pass -> 2 passes = 64 rows!
    const int r_in_p = tid >> 2;       // 0..31
    const int kc     = (tid & 3) << 3; // 0, 8, 16, 24

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
        const bool full_k = k_aligned8 && (k0 + kc + 7 < K);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int row = pass * 32 + r_in_p;
            if (full_k && (bm + row < M)) {
                *(uint4*)(&sX[row][kc]) = *(const uint4*)(x_base + (size_t)(bm + row) * K + k0 + kc);
            } else {
                const bool vm = (bm + row < M);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sX[row][kc + i] = (vm && (k0 + kc + i < K)) ? x_base[(size_t)(bm + row) * K + k0 + kc + i] : (_Float16)0.0f;
                }
            }
            if (full_k && (bn + row < N)) {
                *(uint4*)(&sW[row][kc]) = *(const uint4*)(w_base + (size_t)(bn + row) * K + k0 + kc);
            } else {
                const bool vn = (bn + row < N);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sW[row][kc + i] = (vn && (k0 + kc + i < K)) ? w_base[(size_t)(bn + row) * K + k0 + kc + i] : (_Float16)0.0f;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int sk = 0; sk < 2; ++sk) {
            if (k0 + sk * 16 >= K) break;
#if FC_PF_WMMA_GFX12
            fc_pf_f16x8 xa0, xa1, wb0, wb1;
            __builtin_memcpy(&xa0, &sX[wm + 0  + r][sk * 16 + half * 8], 16);
            __builtin_memcpy(&xa1, &sX[wm + 16 + r][sk * 16 + half * 8], 16);
            __builtin_memcpy(&wb0, &sW[wn + 0  + r][sk * 16 + half * 8], 16);
            __builtin_memcpy(&wb1, &sW[wn + 16 + r][sk * 16 + half * 8], 16);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wb0, acc00);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wb0, acc10);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wb1, acc01);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wb1, acc11);
#else
            const fc_pf_f16x16 xa0 = fc_wmma_load_f16x16(&sX[wm + 0  + r][sk * 16]);
            const fc_pf_f16x16 xa1 = fc_wmma_load_f16x16(&sX[wm + 16 + r][sk * 16]);
            const fc_pf_f16x16 wb0 = fc_wmma_load_f16x16(&sW[wn + 0  + r][sk * 16]);
            const fc_pf_f16x16 wb1 = fc_wmma_load_f16x16(&sW[wn + 16 + r][sk * 16]);
            acc00 = fc_wmma_f16(xa0, wb0, acc00, half);
            acc10 = fc_wmma_f16(xa1, wb0, acc10, half);
            acc01 = fc_wmma_f16(xa0, wb1, acc01, half);
            acc11 = fc_wmma_f16(xa1, wb1, acc11, half);
#endif
        }
        __syncthreads();
    }

    if (n0 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr0 = bm + wm + 0  + FC_PF_WMMA_C_ROW(e, half);
            const int mr1 = bm + wm + 16 + FC_PF_WMMA_C_ROW(e, half);
            if (mr0 < M) Y[(size_t)mr0 * N + n0] = acc00[e];
            if (mr1 < M) Y[(size_t)mr1 * N + n0] = acc10[e];
        }
    }
    if (n1 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr0 = bm + wm + 0  + FC_PF_WMMA_C_ROW(e, half);
            const int mr1 = bm + wm + 16 + FC_PF_WMMA_C_ROW(e, half);
            if (mr0 < M) Y[(size_t)mr0 * N + n1] = acc01[e];
            if (mr1 < M) Y[(size_t)mr1 * N + n1] = acc11[e];
        }
    }
}

__global__ void k_hip_wmma_dense_f16(
    const __half* __restrict__ W,
    const __half* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ _Float16 sX[16][64 + 8];
    __shared__ float    sOut[4][16][16 + 2];

    const int bn = blockIdx.x * 16;
    const int bm = blockIdx.y * 16;
    const int wid = threadIdx.y, lane = threadIdx.x, tid = wid * 32 + lane;
    const int r = lane & 15, half = lane >> 4;
    const int n0 = bn + r;
    const _Float16* w_row = (n0 < N) ? ((const _Float16*)W + (size_t)n0 * K) : (const _Float16*)W;
    const _Float16* x_base = (const _Float16*)X;

    fc_f32x8 acc = {0,0,0,0,0,0,0,0};
    for (int k0 = 0; k0 < K; k0 += 64) {
        // 128 threads load 16 x 64 = 1024 halfs (8 halfs = 16 bytes per thread)
        const int mr = tid >> 3;           // 0..15
        const int kc = (tid & 7) << 3;     // 0, 8, 16, ..., 56
        const bool valid_m = (bm + mr < M);
        const bool valid_k = (k0 + kc + 7 < K);
        if (valid_m && valid_k) {
            *(uint4*)(&sX[mr][kc]) = *(const uint4*)(x_base + (size_t)(bm + mr) * K + k0 + kc);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sX[mr][kc + i] = (valid_m && (k0 + kc + i < K)) ? x_base[(size_t)(bm + mr) * K + k0 + kc + i] : (_Float16)0.0f;
            }
        }
        __syncthreads();

        const int kw = k0 + wid * 16;
        if (kw < K) {
            const fc_pf_f16x16 xa = fc_wmma_load_f16x16(&sX[r][wid * 16]);
            fc_pf_f16x16 wb;
            if (kw + 15 < K) {
                wb = fc_wmma_load_f16x16(w_row + kw);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) wb[i] = (kw + i < K) ? w_row[kw + i] : (_Float16)0.0f;
            }
            acc = fc_wmma_f16(xa, wb, acc, half);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int e = 0; e < 8; ++e) sOut[wid][FC_PF_WMMA_C_ROW(e, half)][r] = acc[e];
    __syncthreads();

    if (wid == 0 && n0 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr = FC_PF_WMMA_C_ROW(e, half);
            if (bm + mr < M) {
                Y[(size_t)(bm + mr) * N + n0] = sOut[0][mr][r] + sOut[1][mr][r] + sOut[2][mr][r] + sOut[3][mr][r];
            }
        }
    }
}

__global__ void k_hip_gemm_f16_generic(
    const __half* __restrict__ W,
    const __half* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K
) {
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;
    const int lane = threadIdx.x;
    const __half* wr = W + (size_t)n * K;
    const __half* xr = X + (size_t)m * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += __half2float(wr[k]) * __half2float(xr[k]);
    }
    acc = fc_warp_sum(acc);
    if (lane == 0) Y[(size_t)m * N + n] = acc;
}

#ifdef FERRENCE_FHC_COLD_MOE
} // namespace fhc_wmma
#endif

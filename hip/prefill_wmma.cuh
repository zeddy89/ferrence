#pragma once
// Native RDNA 3.5 (gfx1151) Wave32 INT8 WMMA quantized dense + grouped MoE prefill kernels.
// Zero FP16 weight dequant buffer, zero weight LDS, and zero VGPR register spill across ALL kernels!

typedef int fc_i32x4 __attribute__((ext_vector_type(4)));
typedef int fc_i32x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ int fc_q6_to_s8x4(uint32_t q) {
    const uint32_t neg = (q & 0x20202020u) ^ 0x20202020u;
    return (int)((q & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
}

// ======================== DENSE Q8_0 x Q8_1 WMMA_I8 GEMM (LARGE N) ========================
__global__ void k_hip_wmma_dense_q8_0(
    const uint8_t* __restrict__ W,
    const FcBlockQ8_1* __restrict__ qX,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ int8_t sX[64][32 + 16];
    __shared__ float  sXd[64];

    const int bn = blockIdx.x * 64, bm = blockIdx.y * 64;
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
    for (int b = 0; b < nb; ++b) {
        {
            const int mr = tid >> 1, seg = tid & 1;
            if (bm + mr < M) {
                const FcBlockQ8_1* xb = qX + (size_t)(bm + mr) * nb + b;
                *(int4*)(&sX[mr][seg * 16]) = *(const int4*)(xb->qs + seg * 16);
                if (seg == 0) sXd[mr] = __low2float(xb->ds);
            } else {
                *(int4*)(&sX[mr][seg * 16]) = make_int4(0, 0, 0, 0);
                if (seg == 0) sXd[mr] = 0.0f;
            }
        }
        __syncthreads();

        const fc_i32x4 xa00 = *(const fc_i32x4*)(&sX[wm + 0  + r][0]);
        const fc_i32x4 xa01 = *(const fc_i32x4*)(&sX[wm + 0  + r][16]);
        const fc_i32x4 xa10 = *(const fc_i32x4*)(&sX[wm + 16 + r][0]);
        const fc_i32x4 xa11 = *(const fc_i32x4*)(&sX[wm + 16 + r][16]);

        {
            const uint8_t* blk = w0_row + (size_t)b * 34;
            const float wd = fc_load_f16_unaligned(blk);
            const uint16_t* sp = (const uint16_t*)(blk + 2);
            fc_i32x4 wb0 = {(int)((uint32_t)sp[0]|((uint32_t)sp[1]<<16)),  (int)((uint32_t)sp[2]|((uint32_t)sp[3]<<16)),
                            (int)((uint32_t)sp[4]|((uint32_t)sp[5]<<16)),  (int)((uint32_t)sp[6]|((uint32_t)sp[7]<<16))};
            fc_i32x4 wb1 = {(int)((uint32_t)sp[8]|((uint32_t)sp[9]<<16)),  (int)((uint32_t)sp[10]|((uint32_t)sp[11]<<16)),
                            (int)((uint32_t)sp[12]|((uint32_t)sp[13]<<16)),(int)((uint32_t)sp[14]|((uint32_t)sp[15]<<16))};
            fc_i32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xa00, true, wb0, c0, false);
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xa01, true, wb1, c0, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xa10, true, wb0, c1, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xa11, true, wb1, c1, false);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc00[e] += (float)c0[e] * (wd * sXd[wm + 0  + e * 2 + half]);
                acc10[e] += (float)c1[e] * (wd * sXd[wm + 16 + e * 2 + half]);
            }
        }
        {
            const uint8_t* blk = w1_row + (size_t)b * 34;
            const float wd = fc_load_f16_unaligned(blk);
            const uint16_t* sp = (const uint16_t*)(blk + 2);
            fc_i32x4 wb0 = {(int)((uint32_t)sp[0]|((uint32_t)sp[1]<<16)),  (int)((uint32_t)sp[2]|((uint32_t)sp[3]<<16)),
                            (int)((uint32_t)sp[4]|((uint32_t)sp[5]<<16)),  (int)((uint32_t)sp[6]|((uint32_t)sp[7]<<16))};
            fc_i32x4 wb1 = {(int)((uint32_t)sp[8]|((uint32_t)sp[9]<<16)),  (int)((uint32_t)sp[10]|((uint32_t)sp[11]<<16)),
                            (int)((uint32_t)sp[12]|((uint32_t)sp[13]<<16)),(int)((uint32_t)sp[14]|((uint32_t)sp[15]<<16))};
            fc_i32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xa00, true, wb0, c0, false);
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xa01, true, wb1, c0, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xa10, true, wb0, c1, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xa11, true, wb1, c1, false);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc01[e] += (float)c0[e] * (wd * sXd[wm + 0  + e * 2 + half]);
                acc11[e] += (float)c1[e] * (wd * sXd[wm + 16 + e * 2 + half]);
            }
        }
        __syncthreads();
    }

    if (n0 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m0 = bm + wm + 0 + e * 2 + half, m1 = bm + wm + 16 + e * 2 + half;
            if (m0 < M) Y[(size_t)m0 * N + n0] = acc00[e];
            if (m1 < M) Y[(size_t)m1 * N + n0] = acc10[e];
        }
    }
    if (n1 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m0 = bm + wm + 0 + e * 2 + half, m1 = bm + wm + 16 + e * 2 + half;
            if (m0 < M) Y[(size_t)m0 * N + n1] = acc01[e];
            if (m1 < M) Y[(size_t)m1 * N + n1] = acc11[e];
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
        const uint16_t* sp = (const uint16_t*)(blk + 2);
        fc_i32x4 wb0 = {(int)((uint32_t)sp[0]|((uint32_t)sp[1]<<16)),  (int)((uint32_t)sp[2]|((uint32_t)sp[3]<<16)),
                        (int)((uint32_t)sp[4]|((uint32_t)sp[5]<<16)),  (int)((uint32_t)sp[6]|((uint32_t)sp[7]<<16))};
        fc_i32x4 wb1 = {(int)((uint32_t)sp[8]|((uint32_t)sp[9]<<16)),  (int)((uint32_t)sp[10]|((uint32_t)sp[11]<<16)),
                        (int)((uint32_t)sp[12]|((uint32_t)sp[13]<<16)),(int)((uint32_t)sp[14]|((uint32_t)sp[15]<<16))};

        fc_i32x8 c = {0,0,0,0,0,0,0,0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xa0, true, wb0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, xa1, true, wb1, c, false);
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += (float)c[e] * (wd * sXd[wid][e * 2 + half]);
    }

    #pragma unroll
    for (int e = 0; e < 8; ++e) sOut[wid][e * 2 + half][r] = acc[e];
    __syncthreads();

    if (wid == 0 && n0 < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int mr = e * 2 + half;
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
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][0]),     true, wa, c0, false);
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][16]),    true, wb, c0, false);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][0]),  true, wa, c1, false);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][16]), true, wb, c1, false);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int mr0 = k * 2 + half, mr1 = 16 + mr0;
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
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][32]),    true, wa, c0, false);
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][48]),    true, wb, c0, false);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][32]), true, wa, c1, false);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][48]), true, wb, c1, false);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int mr0 = k * 2 + half, mr1 = 16 + mr0;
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
            const int m0 = bm + k * 2 + half, m1 = bm + 16 + k * 2 + half;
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
                        const uint16_t* sp = (const uint16_t*)(qb + 2);
                        fc_i32x4 wa = {(int)((uint32_t)sp[0]|((uint32_t)sp[1]<<16)),  (int)((uint32_t)sp[2]|((uint32_t)sp[3]<<16)),
                                       (int)((uint32_t)sp[4]|((uint32_t)sp[5]<<16)),  (int)((uint32_t)sp[6]|((uint32_t)sp[7]<<16))};
                        fc_i32x4 wb = {(int)((uint32_t)sp[8]|((uint32_t)sp[9]<<16)),  (int)((uint32_t)sp[10]|((uint32_t)sp[11]<<16)),
                                       (int)((uint32_t)sp[12]|((uint32_t)sp[13]<<16)),(int)((uint32_t)sp[14]|((uint32_t)sp[15]<<16))};
                        fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][0]),  true, wa, cc, false);
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][16]), true, wb, cc, false);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = k * 2 + half; a0[k] += (float)cc[k] * (dw * sXd[mr][0]); }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][0]),  true, wa, cc1, false);
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][16]), true, wb, cc1, false);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + k * 2 + half; a1[k] += (float)cc1[k] * (dw * sXd[mr][0]); }
                        }
                    }
                    {
                        const uint8_t* qb = w_row + (size_t)(b * 8 + 2 * c + 1) * 34;
                        const float dw = fc_load_f16_unaligned(qb);
                        const uint16_t* sp = (const uint16_t*)(qb + 2);
                        fc_i32x4 wa = {(int)((uint32_t)sp[0]|((uint32_t)sp[1]<<16)),  (int)((uint32_t)sp[2]|((uint32_t)sp[3]<<16)),
                                       (int)((uint32_t)sp[4]|((uint32_t)sp[5]<<16)),  (int)((uint32_t)sp[6]|((uint32_t)sp[7]<<16))};
                        fc_i32x4 wb = {(int)((uint32_t)sp[8]|((uint32_t)sp[9]<<16)),  (int)((uint32_t)sp[10]|((uint32_t)sp[11]<<16)),
                                       (int)((uint32_t)sp[12]|((uint32_t)sp[13]<<16)),(int)((uint32_t)sp[14]|((uint32_t)sp[15]<<16))};
                        fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][32]), true, wa, cc, false);
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][48]), true, wb, cc, false);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = k * 2 + half; a0[k] += (float)cc[k] * (dw * sXd[mr][1]); }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][32]), true, wa, cc1, false);
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][48]), true, wb, cc1, false);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + k * 2 + half; a1[k] += (float)cc1[k] * (dw * sXd[mr][1]); }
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
                    cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][0]),  true, wa, cc, false);
                    cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][16]), true, wb, cc, false);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) { const int mr = k * 2 + half; a0[k] += (float)cc[k] * (dw * sXd[mr][0]) - mw * sXs[mr][0]; }
                    if (two_m) {
                        fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                        cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][0]),  true, wa, cc1, false);
                        cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][16]), true, wb, cc1, false);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = 16 + k * 2 + half; a1[k] += (float)cc1[k] * (dw * sXd[mr][0]) - mw * sXs[mr][0]; }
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
                    cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][32]), true, wa, cc, false);
                    cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[r][48]), true, wb, cc, false);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) { const int mr = k * 2 + half; a0[k] += (float)cc[k] * (dw * sXd[mr][1]) - mw * sXs[mr][1]; }
                    if (two_m) {
                        fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                        cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][32]), true, wa, cc1, false);
                        cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sX[16+r][48]), true, wb, cc1, false);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = 16 + k * 2 + half; a1[k] += (float)cc1[k] * (dw * sXd[mr][1]) - mw * sXs[mr][1]; }
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int mr = k * 2 + half;
            if (mr < n_t) {
                float* dst = &h_sorted[(size_t)(off + p0 + mr) * inter + row];
                if constexpr (!IS_UP) *dst = fc_silu(a0[k]);
                else                  *dst *= a0[k];
            }
        }
        if (two_m) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int mr = 16 + k * 2 + half;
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
template <int DTYPE>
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
            s_tok[tid] = sorted_tok[idx];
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
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[r][ko + 0]),  true, wa, cc, false);
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[r][ko + 16]), true, wb, cc, false);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = k * 2 + half; a0[k] += (float)cc[k] * (dm.x * sHd[mr][sub]) + dm.y * sHs[mr][sub]; }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[16+r][ko + 0]),  true, wa, cc1, false);
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[16+r][ko + 16]), true, wb, cc1, false);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + k * 2 + half; a1[k] += (float)cc1[k] * (dm.x * sHd[mr][sub]) + dm.y * sHs[mr][sub]; }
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
                        const uint16_t* sp = (const uint16_t*)(qb + 2);
                        fc_i32x4 wa = {(int)((uint32_t)sp[0]|((uint32_t)sp[1]<<16)),  (int)((uint32_t)sp[2]|((uint32_t)sp[3]<<16)),
                                       (int)((uint32_t)sp[4]|((uint32_t)sp[5]<<16)),  (int)((uint32_t)sp[6]|((uint32_t)sp[7]<<16))};
                        fc_i32x4 wb = {(int)((uint32_t)sp[8]|((uint32_t)sp[9]<<16)),  (int)((uint32_t)sp[10]|((uint32_t)sp[11]<<16)),
                                       (int)((uint32_t)sp[12]|((uint32_t)sp[13]<<16)),(int)((uint32_t)sp[14]|((uint32_t)sp[15]<<16))};
                        fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[r][0]),  true, wa, cc, false);
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[r][16]), true, wb, cc, false);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = k * 2 + half; a0[k] += (float)cc[k] * (dw * sHd[mr][0]); }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[16+r][0]),  true, wa, cc1, false);
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[16+r][16]), true, wb, cc1, false);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + k * 2 + half; a1[k] += (float)cc1[k] * (dw * sHd[mr][0]); }
                        }
                    }
                    if (b * 8 + 2 * c + 1 < nb_q8) {
                        const uint8_t* qb = wd_row + (size_t)(b * 8 + 2 * c + 1) * 34;
                        const float dw = fc_load_f16_unaligned(qb);
                        const uint16_t* sp = (const uint16_t*)(qb + 2);
                        fc_i32x4 wa = {(int)((uint32_t)sp[0]|((uint32_t)sp[1]<<16)),  (int)((uint32_t)sp[2]|((uint32_t)sp[3]<<16)),
                                       (int)((uint32_t)sp[4]|((uint32_t)sp[5]<<16)),  (int)((uint32_t)sp[6]|((uint32_t)sp[7]<<16))};
                        fc_i32x4 wb = {(int)((uint32_t)sp[8]|((uint32_t)sp[9]<<16)),  (int)((uint32_t)sp[10]|((uint32_t)sp[11]<<16)),
                                       (int)((uint32_t)sp[12]|((uint32_t)sp[13]<<16)),(int)((uint32_t)sp[14]|((uint32_t)sp[15]<<16))};
                        fc_i32x8 cc = {0,0,0,0,0,0,0,0};
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[r][32]), true, wa, cc, false);
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[r][48]), true, wb, cc, false);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = k * 2 + half; a0[k] += (float)cc[k] * (dw * sHd[mr][1]); }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[16+r][32]), true, wa, cc1, false);
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[16+r][48]), true, wb, cc1, false);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + k * 2 + half; a1[k] += (float)cc1[k] * (dw * sHd[mr][1]); }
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
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[r][0]),  true, wa, cc, false);
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[r][16]), true, wb, cc, false);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = k * 2 + half; a0[k] += (float)cc[k] * (dw * sHd[mr][0]) - mw * sHs[mr][0]; }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[16+r][0]),  true, wa, cc1, false);
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[16+r][16]), true, wb, cc1, false);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + k * 2 + half; a1[k] += (float)cc1[k] * (dw * sHd[mr][0]) - mw * sHs[mr][0]; }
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
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[r][32]), true, wa, cc, false);
                        cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[r][48]), true, wb, cc, false);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) { const int mr = k * 2 + half; a0[k] += (float)cc[k] * (dw * sHd[mr][1]) - mw * sHs[mr][1]; }
                        if (two_m) {
                            fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[16+r][32]), true, wa, cc1, false);
                            cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[16+r][48]), true, wb, cc1, false);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) { const int mr = 16 + k * 2 + half; a1[k] += (float)cc1[k] * (dw * sHd[mr][1]) - mw * sHs[mr][1]; }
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
                                cc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[r][ko]), true, w16, cc, false);
                                #pragma unroll
                                for (int k = 0; k < 8; ++k) { const int mr = k * 2 + half; a0[k] += (float)cc[k] * (dw * sHd[mr][sb]); }
                                if (two_m) {
                                    fc_i32x8 cc1 = {0,0,0,0,0,0,0,0};
                                    cc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const fc_i32x4*)(&sH[16+r][ko]), true, w16, cc1, false);
                                    #pragma unroll
                                    for (int k = 0; k < 8; ++k) { const int mr = 16 + k * 2 + half; a1[k] += (float)cc1[k] * (dw * sHd[mr][sb]); }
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
            const int mr = k * 2 + half;
            if (mr < n_t) atomicAdd(&block_out[(size_t)s_tok[mr] * N + row], s_wt[mr] * a0[k]);
        }
        if (two_m) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int mr = 16 + k * 2 + half;
                if (mr < n_t) atomicAdd(&block_out[(size_t)s_tok[mr] * N + row], s_wt[mr] * a1[k]);
            }
        }
        __syncthreads();
    }
}

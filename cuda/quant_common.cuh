#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

enum FcGgmlType {
    FC_TYPE_F32    = 0,
    FC_TYPE_F16    = 1,
    FC_TYPE_Q8_0   = 8,
    FC_TYPE_Q4_K   = 12,
    FC_TYPE_Q5_K   = 13,
    FC_TYPE_Q6_K   = 14,
    FC_TYPE_IQ4_NL = 20,
    FC_TYPE_BF16   = 30,
};

// 36 bytes per 32 floats (4-byte aligned): half2 ds = (d, d * sum(qs)), int8 qs[32]
struct alignas(4) FcBlockQ8_1 {
    __half2 ds;
    int8_t  qs[32];
};

__device__ __constant__ int8_t FC_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static __device__ __forceinline__ float fc_warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float fc_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float fc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float fc_load_f16_unaligned(const uint8_t* p) {
    uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return __half2float(__ushort_as_half(bits));
}

static __device__ __forceinline__ float fc_load_bf16_unaligned(const uint8_t* p) {
    uint32_t bits = ((uint32_t)p[0] | ((uint32_t)p[1] << 8)) << 16;
    return __uint_as_float(bits);
}

static __device__ __forceinline__ int fc_load_i32_from_u16(const uint8_t* p) {
    const uint16_t* p16 = (const uint16_t*)p;
    return (int)((uint32_t)p16[0] | ((uint32_t)p16[1] << 16));
}

static __device__ __forceinline__ void fc_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ======================== HARDWARE __dp4a DOT PRODUCTS (Q8_1 activations) ========================

// Q8_0 x Q8_1: 4 lanes/block -> 8 blocks in parallel per warp!
// Each lane loads 8 int8s (2 int32s via 2-byte aligned u16 loads) and runs 2 __dp4a instructions!
static __device__ __forceinline__ float fc_dp4a_q8_0_range(
    const uint8_t* __restrict__ row,
    const FcBlockQ8_1* __restrict__ qx,
    int K, int lane, int warp_id, int n_warps
) {
    const int nb = K >> 5;
    const int sub = lane & 3;     // 0..3 -> bytes sub*8 .. sub*8+7
    const int b_in_w = lane >> 2; // 0..7 -> 8 blocks per warp
    const int b_stride = n_warps * 8;
    float acc = 0.0f;

    for (int b = warp_id * 8 + b_in_w; b < nb; b += b_stride) {
        const uint8_t* blk = row + b * 34;
        const float d_w = __half2float(*(const __half*)blk);
        const float d_x = __low2float(qx[b].ds);

        const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
        const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
        const int* xp = (const int*)qx[b].qs;
        int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
        sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
        acc += (d_w * d_x) * (float)sumi;
    }
    return fc_warp_sum(acc);
}

// Q4_K x Q8_1: 8 lanes/super-block -> 4 super-blocks in parallel per warp!
// 100% 4-byte aligned loads on both block_q4_K (144 B) and FcBlockQ8_1 (36 B)!
static __device__ __forceinline__ float fc_dp4a_q4_k_range(
    const uint8_t* __restrict__ row,
    const FcBlockQ8_1* __restrict__ qx,
    int K, int lane, int warp_id, int n_warps
) {
    const int nb = K >> 8;
    const int sub = lane & 7;      // 0..7 -> chunk c=sub>>1 (0..3), half_32=sub&1 (0..1)
    const int c = sub >> 1;
    const int h32 = sub & 1;
    const int b_in_w = lane >> 3;  // 0..3 -> 4 super-blocks per warp
    const int b_stride = n_warps * 4;
    float acc = 0.0f;

    for (int b = warp_id * 4 + b_in_w; b < nb; b += b_stride) {
        const uint8_t* blk = row + b * 144;
        const float2 dm = __half22float2(*(const __half2*)blk);
        const uint8_t* scales = blk + 4;
        uint8_t sc1, m1, sc2, m2;
        fc_get_scale_min_k4(2 * c + 0, scales, sc1, m1);
        fc_get_scale_min_k4(2 * c + 1, scales, sc2, m2);

        const uint32_t* qsp = (const uint32_t*)(blk + 16 + c * 32 + h32 * 16);
        const FcBlockQ8_1* x0 = qx + b * 8 + 2 * c + 0;
        const FcBlockQ8_1* x1 = qx + b * 8 + 2 * c + 1;
        const int* xp0 = ((const int*)x0->qs) + h32 * 4;
        const int* xp1 = ((const int*)x1->qs) + h32 * 4;

        int sumi0 = 0;
        int sumi1 = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t v = qsp[u];
            sumi0 = __dp4a((int)(v & 0x0F0F0F0Fu),        xp0[u], sumi0);
            sumi1 = __dp4a((int)((v >> 4) & 0x0F0F0F0Fu), xp1[u], sumi1);
        }
        const float2 ds0 = __half22float2(x0->ds);
        const float2 ds1 = __half22float2(x1->ds);
        acc += dm.x * ((float)sc1 * ds0.x * (float)sumi0 + (float)sc2 * ds1.x * (float)sumi1);
        if (h32 == 0) {
            acc -= dm.y * ((float)m1 * ds0.y + (float)m2 * ds1.y);
        }
    }
    return fc_warp_sum(acc);
}

// Q5_K x Q8_1:
// - When nb == 2 (K == 512, e.g. moe_down_exps!): 16 lanes/super-block -> ALL 32 lanes work on the 2 super-blocks in 1 iteration!
// - Otherwise: 8 lanes/super-block -> 4 super-blocks/warp in parallel!
static __device__ __forceinline__ float fc_dp4a_q5_k_range(
    const uint8_t* __restrict__ row,
    const FcBlockQ8_1* __restrict__ qx,
    int K, int lane, int warp_id, int n_warps
) {
    const int nb = K >> 8;
    float acc = 0.0f;

    if (nb == 2 && n_warps == 1) {
        // Specialized zero-idle-lane path for K=512 (moe_down_exps!):
        // lane 0..15 -> super-block 0, lane 16..31 -> super-block 1
        // sub = lane & 15 -> chunk c = sub >> 2 (0..3), u = sub & 3 (each lane loads 2 uint32s: u and u+4)
        const int b = lane >> 4;
        const int sub = lane & 15;
        const int c = sub >> 2;
        const int u_pair = sub & 3; // 0..3 -> 2 uint32s (8 bytes = 1/4 of 32-byte chunk)

        const uint8_t* blk = row + b * 176;
        const float2 dm = __half22float2(*(const __half2*)blk);
        const uint8_t* scales = blk + 4;
        uint8_t sc1, m1, sc2, m2;
        fc_get_scale_min_k4(2 * c + 0, scales, sc1, m1);
        fc_get_scale_min_k4(2 * c + 1, scales, sc2, m2);

        const uint32_t* qhp = (const uint32_t*)(blk + 16);
        const uint32_t* qsp = (const uint32_t*)(blk + 48 + c * 32);
        const FcBlockQ8_1* x0 = qx + b * 8 + 2 * c + 0;
        const FcBlockQ8_1* x1 = qx + b * 8 + 2 * c + 1;
        const int* xp0 = (const int*)x0->qs;
        const int* xp1 = (const int*)x1->qs;

        int sumi0 = 0;
        int sumi1 = 0;
        const int sh0 = 2 * c;
        const int sh1 = 2 * c + 1;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int idx = u_pair * 2 + k;
            const uint32_t v  = qsp[idx];
            const uint32_t vh = qhp[idx];
            const uint32_t h0 = ((vh >> sh0) & 0x01010101u) << 4;
            const uint32_t h1 = ((vh >> sh1) & 0x01010101u) << 4;
            sumi0 = __dp4a((int)((v & 0x0F0F0F0Fu) | h0),        xp0[idx], sumi0);
            sumi1 = __dp4a((int)(((v >> 4) & 0x0F0F0F0Fu) | h1), xp1[idx], sumi1);
        }
        const float2 ds0 = __half22float2(x0->ds);
        const float2 ds1 = __half22float2(x1->ds);
        acc = dm.x * ((float)sc1 * ds0.x * (float)sumi0 + (float)sc2 * ds1.x * (float)sumi1);
        if (u_pair == 0) {
            acc -= dm.y * ((float)m1 * ds0.y + (float)m2 * ds1.y);
        }
        return fc_warp_sum(acc);
    }

    const int sub = lane & 7;
    const int c = sub >> 1;
    const int h32 = sub & 1;
    const int b_in_w = lane >> 3;
    const int b_stride = n_warps * 4;

    for (int b = warp_id * 4 + b_in_w; b < nb; b += b_stride) {
        const uint8_t* blk = row + b * 176;
        const float2 dm = __half22float2(*(const __half2*)blk);
        const uint8_t* scales = blk + 4;
        uint8_t sc1, m1, sc2, m2;
        fc_get_scale_min_k4(2 * c + 0, scales, sc1, m1);
        fc_get_scale_min_k4(2 * c + 1, scales, sc2, m2);

        const uint32_t* qhp = (const uint32_t*)(blk + 16 + h32 * 16);
        const uint32_t* qsp = (const uint32_t*)(blk + 48 + c * 32 + h32 * 16);
        const FcBlockQ8_1* x0 = qx + b * 8 + 2 * c + 0;
        const FcBlockQ8_1* x1 = qx + b * 8 + 2 * c + 1;
        const int* xp0 = ((const int*)x0->qs) + h32 * 4;
        const int* xp1 = ((const int*)x1->qs) + h32 * 4;

        int sumi0 = 0;
        int sumi1 = 0;
        const int sh0 = 2 * c;
        const int sh1 = 2 * c + 1;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t v  = qsp[u];
            const uint32_t vh = qhp[u];
            const uint32_t h0 = ((vh >> sh0) & 0x01010101u) << 4;
            const uint32_t h1 = ((vh >> sh1) & 0x01010101u) << 4;
            sumi0 = __dp4a((int)((v & 0x0F0F0F0Fu) | h0),        xp0[u], sumi0);
            sumi1 = __dp4a((int)(((v >> 4) & 0x0F0F0F0Fu) | h1), xp1[u], sumi1);
        }
        const float2 ds0 = __half22float2(x0->ds);
        const float2 ds1 = __half22float2(x1->ds);
        acc += dm.x * ((float)sc1 * ds0.x * (float)sumi0 + (float)sc2 * ds1.x * (float)sumi1);
        if (h32 == 0) {
            acc -= dm.y * ((float)m1 * ds0.y + (float)m2 * ds1.y);
        }
    }
    return fc_warp_sum(acc);
}

// ======================== FP32 FALLBACK DOT (Q6_K, IQ4_NL, BF16, F16, F32, and M>1 prefill) ========================
static __device__ __forceinline__ float fc_warp_dot_row(
    const uint8_t* __restrict__ row,
    int ggml_type,
    const float* __restrict__ x,
    int K,
    int lane
) {
    float acc = 0.0f;

    if (ggml_type == FC_TYPE_Q8_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 34;
            const float d = __half2float(*(const __half*)blk);
            const int8_t q = (int8_t)blk[2 + lane];
            acc += (d * (float)q) * x[(b << 5) + lane];
        }
    } else if (ggml_type == FC_TYPE_Q4_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 144;
            const float2 dm = __half22float2(*(const __half2*)blk);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            const float* xb = x + (b << 8);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t sc1, m1, sc2, m2;
                fc_get_scale_min_k4(2 * c + 0, scales, sc1, m1);
                fc_get_scale_min_k4(2 * c + 1, scales, sc2, m2);
                const uint8_t qbyte = qs[c * 32 + lane];
                acc += (dm.x * (float)sc1 * (float)(qbyte & 0x0F) - dm.y * (float)m1) * xb[c * 64 + lane]
                     + (dm.x * (float)sc2 * (float)(qbyte >> 4)   - dm.y * (float)m2) * xb[c * 64 + 32 + lane];
            }
        }
    } else if (ggml_type == FC_TYPE_Q5_K) {
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 176;
            const float2 dm = __half22float2(*(const __half2*)blk);
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            const float* xb = x + (b << 8);
            const uint8_t qh_byte = qh[lane];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t sc1, m1, sc2, m2;
                fc_get_scale_min_k4(2 * c + 0, scales, sc1, m1);
                fc_get_scale_min_k4(2 * c + 1, scales, sc2, m2);
                const uint8_t qbyte = qs[c * 32 + lane];
                const int h1 = ((qh_byte >> (2 * c + 0)) & 1) ? 16 : 0;
                const int h2 = ((qh_byte >> (2 * c + 1)) & 1) ? 16 : 0;
                acc += (dm.x * (float)sc1 * (float)((qbyte & 0x0F) + h1) - dm.y * (float)m1) * xb[c * 64 + lane]
                     + (dm.x * (float)sc2 * (float)((qbyte >> 4)   + h2) - dm.y * (float)m2) * xb[c * 64 + 32 + lane];
            }
        }
    } else if (ggml_type == FC_TYPE_Q6_K) {
        const int nb = K >> 8;
        const int is = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 210;
            const uint8_t* ql = blk + 0;
            const uint8_t* qh = blk + 128;
            const int8_t*  sc = (const int8_t*)(blk + 192);
            const float d = fc_load_f16_unaligned(blk + 208);
            const float* xb = x + (b << 8);
#pragma unroll
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const uint8_t* ql_h = ql + half_idx * 64;
                const uint8_t* qh_h = qh + half_idx * 32;
                const int8_t*  sc_h = sc + half_idx * 8;
                const float*   xh   = xb + half_idx * 128;

                const uint8_t ql0 = ql_h[lane];
                const uint8_t ql1 = ql_h[lane + 32];
                const uint8_t qhv = qh_h[lane];

                const int q1 = (int)((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32;
                const int q2 = (int)((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32;
                const int q3 = (int)((ql0 >>  4) | (((qhv >> 4) & 3) << 4)) - 32;
                const int q4 = (int)((ql1 >>  4) | (((qhv >> 6) & 3) << 4)) - 32;

                acc += d * (
                    (float)(sc_h[is + 0] * q1) * xh[lane + 0] +
                    (float)(sc_h[is + 2] * q2) * xh[lane + 32] +
                    (float)(sc_h[is + 4] * q3) * xh[lane + 64] +
                    (float)(sc_h[is + 6] * q4) * xh[lane + 96]
                );
            }
        }
    } else if (ggml_type == FC_TYPE_IQ4_NL) {
        const int nb = K >> 5;
        const int j = lane & 15;
        const int hi = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 18;
            const float d = fc_load_f16_unaligned(blk);
            const uint8_t qbyte = blk[2 + j];
            const int idx = hi ? (qbyte >> 4) : (qbyte & 0x0F);
            acc += (d * (float)FC_KVALUES_IQ4NL[idx]) * x[(b << 5) + lane];
        }
    } else if (ggml_type == FC_TYPE_BF16) {
        const uint16_t* w16 = (const uint16_t*)row;
        for (int i = lane; i < K; i += 32) {
            uint32_t bits = ((uint32_t)w16[i]) << 16;
            acc += __uint_as_float(bits) * x[i];
        }
    } else if (ggml_type == FC_TYPE_F16) {
        const __half* w16 = (const __half*)row;
        for (int i = lane; i < K; i += 32) {
            acc += __half2float(w16[i]) * x[i];
        }
    } else if (ggml_type == FC_TYPE_F32) {
        const float* wf = (const float*)row;
        for (int i = lane; i < K; i += 32) {
            acc += wf[i] * x[i];
        }
    }

    return fc_warp_sum(acc);
}

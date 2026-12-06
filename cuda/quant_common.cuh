#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

// Exact GGML quantization types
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

static __device__ __forceinline__ void fc_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static __device__ __forceinline__ size_t fc_row_bytes(int ggml_type, int K) {
    switch (ggml_type) {
        case FC_TYPE_F32:    return (size_t)K * 4;
        case FC_TYPE_F16:
        case FC_TYPE_BF16:   return (size_t)K * 2;
        case FC_TYPE_Q8_0:   return (size_t)(K / 32) * 34;
        case FC_TYPE_IQ4_NL: return (size_t)(K / 32) * 18;
        case FC_TYPE_Q4_K:   return (size_t)(K / 256) * 144;
        case FC_TYPE_Q5_K:   return (size_t)(K / 256) * 176;
        case FC_TYPE_Q6_K:   return (size_t)(K / 256) * 210;
        default: return 0;
    }
}

// Warp-level dot product: dot(row_ptr [K], x [K]), called by all 32 lanes of a warp.
// Returns full dot product in every lane.
static __device__ __forceinline__ float fc_warp_dot_row(
    const uint8_t* __restrict__ row,
    int ggml_type,
    const float* __restrict__ x,
    int K,
    int lane
) {
    float acc = 0.0f;

    if (ggml_type == FC_TYPE_Q8_0) {
        // 32 elements per block, 34 bytes: [2B f16 d][32B int8 qs]
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 34;
            const float d = fc_load_f16_unaligned(blk);
            const int8_t q = (int8_t)blk[2 + lane];
            acc += (d * (float)q) * x[(b << 5) + lane];
        }
    } else if (ggml_type == FC_TYPE_Q4_K) {
        // 256 elements per block, 144 bytes: [2B d][2B dmin][12B scales][128B qs]
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 144;
            const float d    = fc_load_f16_unaligned(blk + 0);
            const float dmin = fc_load_f16_unaligned(blk + 2);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            const float* xb = x + (b << 8);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t sc1, m1, sc2, m2;
                fc_get_scale_min_k4(2 * c + 0, scales, sc1, m1);
                fc_get_scale_min_k4(2 * c + 1, scales, sc2, m2);
                const float d1 = d * (float)sc1;
                const float min1 = dmin * (float)m1;
                const float d2 = d * (float)sc2;
                const float min2 = dmin * (float)m2;
                const uint8_t qbyte = qs[c * 32 + lane];
                const float w1 = d1 * (float)(qbyte & 0x0F) - min1;
                const float w2 = d2 * (float)(qbyte >> 4)   - min2;
                acc += w1 * xb[c * 64 + lane] + w2 * xb[c * 64 + 32 + lane];
            }
        }
    } else if (ggml_type == FC_TYPE_Q5_K) {
        // 256 elements per block, 176 bytes: [2B d][2B dmin][12B scales][32B qh][128B qs]
        const int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 176;
            const float d    = fc_load_f16_unaligned(blk + 0);
            const float dmin = fc_load_f16_unaligned(blk + 2);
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
                const float d1 = d * (float)sc1;
                const float min1 = dmin * (float)m1;
                const float d2 = d * (float)sc2;
                const float min2 = dmin * (float)m2;
                const uint8_t qbyte = qs[c * 32 + lane];
                const int h1 = ((qh_byte >> (2 * c + 0)) & 1) ? 16 : 0;
                const int h2 = ((qh_byte >> (2 * c + 1)) & 1) ? 16 : 0;
                const float w1 = d1 * (float)((qbyte & 0x0F) + h1) - min1;
                const float w2 = d2 * (float)((qbyte >> 4)   + h2) - min2;
                acc += w1 * xb[c * 64 + lane] + w2 * xb[c * 64 + 32 + lane];
            }
        }
    } else if (ggml_type == FC_TYPE_Q6_K) {
        // 256 elements per block, 210 bytes: [128B ql][64B qh][16B int8 scales][2B f16 d]
        const int nb = K >> 8;
        const int is = lane >> 4; // 0 for 0..15, 1 for 16..31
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
        // 32 elements per block, 18 bytes: [2B f16 d][16B qs]
        const int nb = K >> 5;
        const int j = lane & 15;
        const int hi = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 18;
            const float d = fc_load_f16_unaligned(blk);
            const uint8_t qbyte = blk[2 + j];
            const int idx = hi ? (qbyte >> 4) : (qbyte & 0x0F);
            const float w = d * (float)FC_KVALUES_IQ4NL[idx];
            acc += w * x[(b << 5) + lane];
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

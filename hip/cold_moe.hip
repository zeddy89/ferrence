// Standalone AMD ROCm/HIP Cold MoE Expert Worker for Dual-Vendor Hybrid Mode (RTX 4080 CUDA + Radeon 8060S HIP).
// Exports ONLY uniquely prefixed `fhc_*` C symbols so it links cleanly alongside NVIDIA `libcudart` + `libcublas`!
#include "hip_compat.h"
#include "quant_common.cuh"
#define FERRENCE_FHC_COLD_MOE 1
#include "prefill_wmma.cuh"
using namespace fhc_wmma;
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <csignal>
#include <mutex>
#include <thread>
#include <unistd.h>

namespace fhc {

struct MoeGroupMeta {
    int32_t n_unique;
    int32_t exp_id[128];
    uint8_t count[128];
    uint8_t toks[128][8];
    uint8_t slots[128][8];
};

static inline size_t row_bytes(int dtype, int K) {
    switch (dtype) {
        case FC_TYPE_Q5_1: return (size_t)(K / 32)  * 24;
        case FC_TYPE_Q4_K: return (size_t)(K / 256) * 144;
        case FC_TYPE_Q5_K: return (size_t)(K / 256) * 176;
        case FC_TYPE_Q6_K: return (size_t)(K / 256) * 210;
        case FC_TYPE_Q8_0: return (size_t)(K / 32)  * 34;
        case FC_TYPE_BF16: return (size_t)K * 2;
        default:           return (size_t)K * 4;
    }
}

// Interleaved Q4_K gate+up dot product: reads qx[b] ONCE for BOTH W_gate and W_up!
static __device__ __forceinline__ void fc_unpack_k4_u32(
    uint32_t w0, uint32_t w1, uint32_t w2, int c,
    uint8_t& s1, uint8_t& m1, uint8_t& s2, uint8_t& m2
) {
    if (c < 2) {
        const int sh = c * 16;
        s1 = (w0 >> sh) & 63;       m1 = (w1 >> sh) & 63;
        s2 = (w0 >> (sh + 8)) & 63; m2 = (w1 >> (sh + 8)) & 63;
    } else {
        const int sh = (c - 2) * 16;
        s1 = ((w2 >> sh) & 0xF)       | (((w0 >> (sh + 6)) & 3) << 4);
        m1 = ((w2 >> (sh + 4)) & 0xF) | (((w1 >> (sh + 6)) & 3) << 4);
        s2 = ((w2 >> (sh + 8)) & 0xF) | (((w0 >> (sh + 14)) & 3) << 4);
        m2 = ((w2 >> (sh + 12)) & 0xF)| (((w1 >> (sh + 14)) & 3) << 4);
    }
}

static __device__ __forceinline__ void fc_dp4a_q4_k_pair(
    const uint8_t* __restrict__ row_g,
    const uint8_t* __restrict__ row_u,
    const FcBlockQ8_1* __restrict__ qx,
    int K, int lane, float& out_g, float& out_u
) {
    const int nb = K >> 8;
    const int sub = lane & 7;
    const int c = sub >> 1;
    const int h32 = sub & 1;
    const int b_in_w = lane >> 3;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int b = b_in_w; b < nb; b += 4) {
        const FcBlockQ8_1* x0 = qx + b * 8 + 2 * c + 0;
        const FcBlockQ8_1* x1 = qx + b * 8 + 2 * c + 1;
        const int* xp0 = ((const int*)x0->qs) + h32 * 4;
        const int* xp1 = ((const int*)x1->qs) + h32 * 4;
        const int x0_0 = xp0[0], x0_1 = xp0[1], x0_2 = xp0[2], x0_3 = xp0[3];
        const int x1_0 = xp1[0], x1_1 = xp1[1], x1_2 = xp1[2], x1_3 = xp1[3];
        const float2 ds0 = __half22float2(x0->ds);
        const float2 ds1 = __half22float2(x1->ds);

        // Gate block
        {
            const uint8_t* blk = row_g + b * 144;
            const float2 dm = __half22float2(*(const __half2*)blk);
            uint8_t sc1, m1, sc2, m2;
            fc_get_scale_min_k4(2 * c + 0, blk + 4, sc1, m1);
            fc_get_scale_min_k4(2 * c + 1, blk + 4, sc2, m2);
            const uint32_t* qsp = (const uint32_t*)(blk + 16 + c * 32 + h32 * 16);
            int s0 = 0, s1 = 0;
            uint32_t v0 = qsp[0], v1 = qsp[1], v2 = qsp[2], v3 = qsp[3];
            s0 = __dp4a((int)(v0 & 0x0F0F0F0Fu), x0_0, s0); s1 = __dp4a((int)((v0 >> 4) & 0x0F0F0F0Fu), x1_0, s1);
            s0 = __dp4a((int)(v1 & 0x0F0F0F0Fu), x0_1, s0); s1 = __dp4a((int)((v1 >> 4) & 0x0F0F0F0Fu), x1_1, s1);
            s0 = __dp4a((int)(v2 & 0x0F0F0F0Fu), x0_2, s0); s1 = __dp4a((int)((v2 >> 4) & 0x0F0F0F0Fu), x1_2, s1);
            s0 = __dp4a((int)(v3 & 0x0F0F0F0Fu), x0_3, s0); s1 = __dp4a((int)((v3 >> 4) & 0x0F0F0F0Fu), x1_3, s1);
            acc_g += dm.x * ((float)sc1 * ds0.x * (float)s0 + (float)sc2 * ds1.x * (float)s1);
            if (h32 == 0) acc_g -= dm.y * ((float)m1 * ds0.y + (float)m2 * ds1.y);
        }
        // Up block (reusing x0_0..x1_3 already in registers!)
        {
            const uint8_t* blk = row_u + b * 144;
            const float2 dm = __half22float2(*(const __half2*)blk);
            uint8_t sc1, m1, sc2, m2;
            fc_get_scale_min_k4(2 * c + 0, blk + 4, sc1, m1);
            fc_get_scale_min_k4(2 * c + 1, blk + 4, sc2, m2);
            const uint32_t* qsp = (const uint32_t*)(blk + 16 + c * 32 + h32 * 16);
            int s0 = 0, s1 = 0;
            uint32_t v0 = qsp[0], v1 = qsp[1], v2 = qsp[2], v3 = qsp[3];
            s0 = __dp4a((int)(v0 & 0x0F0F0F0Fu), x0_0, s0); s1 = __dp4a((int)((v0 >> 4) & 0x0F0F0F0Fu), x1_0, s1);
            s0 = __dp4a((int)(v1 & 0x0F0F0F0Fu), x0_1, s0); s1 = __dp4a((int)((v1 >> 4) & 0x0F0F0F0Fu), x1_1, s1);
            s0 = __dp4a((int)(v2 & 0x0F0F0F0Fu), x0_2, s0); s1 = __dp4a((int)((v2 >> 4) & 0x0F0F0F0Fu), x1_2, s1);
            s0 = __dp4a((int)(v3 & 0x0F0F0F0Fu), x0_3, s0); s1 = __dp4a((int)((v3 >> 4) & 0x0F0F0F0Fu), x1_3, s1);
            acc_u += dm.x * ((float)sc1 * ds0.x * (float)s0 + (float)sc2 * ds1.x * (float)s1);
            if (h32 == 0) acc_u -= dm.y * ((float)m1 * ds0.y + (float)m2 * ds1.y);
        }
    }
    out_g = fc_warp_sum(acc_g);
    out_u = fc_warp_sum(acc_u);
}


// Fused Q8_1 quant + 16-element half-block int8 sums (zero extra shuffles, kills k_compute_xsum16!)
__global__ void k_quantize_q8_1_xsum16(
    const float* __restrict__ x,
    FcBlockQ8_1* __restrict__ out,
    int16_t* __restrict__ xsum16,
    int n_blocks_per_row
) {
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok = blockIdx.y;
    if (b >= n_blocks_per_row) return;
    const int lane = threadIdx.x;

    const float v = x[((size_t)tok * n_blocks_per_row + b) * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off));
    }
    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);

    int hsum = q;
    hsum += __shfl_xor(hsum, 8, 16);
    hsum += __shfl_xor(hsum, 4, 16);
    hsum += __shfl_xor(hsum, 2, 16);
    hsum += __shfl_xor(hsum, 1, 16);
    if (lane == 0)  xsum16[((size_t)tok * n_blocks_per_row + b) * 2 + 0] = (int16_t)hsum;
    if (lane == 16) xsum16[((size_t)tok * n_blocks_per_row + b) * 2 + 1] = (int16_t)hsum;
    const int tot = hsum + __shfl_xor(hsum, 16);

    FcBlockQ8_1* dst = out + (size_t)tok * n_blocks_per_row + b;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->ds = __halves2half2(__float2half(d), __float2half(d * (float)tot));
    }
}


__global__ void k_moe_build_groups(
    const int32_t* __restrict__ expert_ids, // [M, top_k]
    MoeGroupMeta* __restrict__ meta,
    int M, int top_k
) {
    const int tid = threadIdx.x; // 0..127
    __shared__ int s_eid_to_u[512];
    __shared__ int s_cnt[128];
    __shared__ int s_n_u;

    for (int e = tid; e < 512; e += 128) s_eid_to_u[e] = -1;
    s_cnt[tid] = 0;
    if (tid == 0) s_n_u = 0;
    __syncthreads();

    const int total = M * top_k;
    const int eid = (tid < total) ? expert_ids[tid] : -1;
    if (eid >= 0 && eid < 512) {
        s_eid_to_u[eid] = 1;
    }
    __syncthreads();

    for (int e = tid; e < 512; e += 128) {
        if (s_eid_to_u[e] == 1) {
            const int my_u = atomicAdd(&s_n_u, 1);
            if (my_u < 128) {
                s_eid_to_u[e] = my_u;
                meta->exp_id[my_u] = e;
            } else {
                s_eid_to_u[e] = -1;
            }
        }
    }
    __syncthreads();

    if (eid >= 0 && eid < 512) {
        const int u = s_eid_to_u[eid];
        if (u >= 0 && u < 128) {
            const int c = atomicAdd(&s_cnt[u], 1);
            if (c < 8) {
                meta->toks[u][c] = (uint8_t)(tid / top_k);
                meta->slots[u][c] = (uint8_t)(tid % top_k);
            }
        }
    }
    __syncthreads();

    const int n_u = (s_n_u < 128) ? s_n_u : 128;
    if (tid < n_u) meta->count[tid] = (uint8_t)(s_cnt[tid] < 8 ? s_cnt[tid] : 8);
    if (tid == 0) meta->n_unique = n_u;
}

// Fused build_groups + GTT->cached-VRAM staging (eliminates uncached hipHostRegister GTT reads in gate_up/down!)
__global__ void k_moe_build_groups_and_stage(
    const int32_t* __restrict__ cold_ids_gtt,
    const float*   __restrict__ cold_wts_gtt,
    const uint32_t* __restrict__ qx_gtt,
    int32_t* __restrict__ cold_ids_c,
    float*   __restrict__ cold_wts_c,
    uint32_t* __restrict__ qx_c,
    MoeGroupMeta* __restrict__ meta,
    int M, int top_k, int qx_u32
) {
    const int tid = threadIdx.x; // 0..255
    // 1. All 256 threads copy qx from GTT -> L2-cached VRAM
    for (int i = tid; i < qx_u32; i += 256) {
        qx_c[i] = qx_gtt[i];
    }

    // 2. Stage ids/wts + build unique expert groups (up to 512 experts, 128 slots)
    __shared__ int s_eid_to_u[512];
    __shared__ int s_cnt[128];
    __shared__ int s_n_u;

    s_eid_to_u[tid] = -1;
    s_eid_to_u[tid + 256] = -1;
    if (tid < 128) s_cnt[tid] = 0;
    if (tid == 0) s_n_u = 0;
    __syncthreads();

    const int total = M * top_k;
    int eid = -1;
    if (tid < total) {
        eid = cold_ids_gtt[tid];
        cold_ids_c[tid] = eid;
        cold_wts_c[tid] = cold_wts_gtt[tid];
        if (eid >= 0 && eid < 512) s_eid_to_u[eid] = 1;
    }
    __syncthreads();

    for (int e = tid; e < 512; e += 256) {
        if (s_eid_to_u[e] == 1) {
            const int my_u = atomicAdd(&s_n_u, 1);
            if (my_u < 128) {
                s_eid_to_u[e] = my_u;
                meta->exp_id[my_u] = e;
            } else {
                s_eid_to_u[e] = -1;
            }
        }
    }
    __syncthreads();

    if (tid < total && eid >= 0 && eid < 512) {
        const int u = s_eid_to_u[eid];
        if (u >= 0 && u < 128) {
            const int c = atomicAdd(&s_cnt[u], 1);
            if (c < 8) {
                meta->toks[u][c] = (uint8_t)(tid / top_k);
                meta->slots[u][c] = (uint8_t)(tid % top_k);
            }
        }
    }
    __syncthreads();

    const int n_u = (s_n_u < 128) ? s_n_u : 128;
    if (tid < n_u) meta->count[tid] = (uint8_t)(s_cnt[tid] < 8 ? s_cnt[tid] : 8);
    if (tid == 0) meta->n_unique = n_u;
}

// Fused GTT->packed-BF16x2 conversion + unique-expert grouping (1 CTA, 256 threads, ~3 us/layer).
// Converts M x K Q8_1 activations ONCE per layer into L1/L2-resident round-to-nearest-even BF16x2!
__global__ void k_moe_build_groups_and_stage_bf16(
    const int32_t* __restrict__ cold_ids_gtt,
    const float*   __restrict__ cold_wts_gtt,
    const FcBlockQ8_1* __restrict__ qx_gtt,
    int32_t* __restrict__ cold_ids_c,
    float*   __restrict__ cold_wts_c,
    float* __restrict__ x_f32_c,
    MoeGroupMeta* __restrict__ meta,
    int M, int top_k, int K
) {
    const int tid = threadIdx.x; // 0..255
    // Exact FP32 dequant of M x K Q8_1 activations ONCE per layer into L1/L2-cached VRAM (16 KB @ M=2, 32 KB @ M=4)
    const int total_q4 = M * (K >> 2);
    for (int idx = tid; idx < total_q4; idx += 256) {
        const int b = idx >> 3;         // 8 x float4 = 32 elements per Q8_1 block
        const int o = (idx & 7) * 4;
        const FcBlockQ8_1& blk = qx_gtt[b];
        const float dx = __low2float(blk.ds);
        float4 v;
        v.x = dx * (float)blk.qs[o + 0];
        v.y = dx * (float)blk.qs[o + 1];
        v.z = dx * (float)blk.qs[o + 2];
        v.w = dx * (float)blk.qs[o + 3];
        ((float4*)x_f32_c)[idx] = v;
    }

    __shared__ int s_eid_to_u[512];
    __shared__ int s_cnt[128];
    __shared__ int s_n_u;

    s_eid_to_u[tid] = -1;
    s_eid_to_u[tid + 256] = -1;
    if (tid < 128) s_cnt[tid] = 0;
    if (tid == 0) s_n_u = 0;
    __syncthreads();

    const int total = M * top_k;
    int eid = -1;
    if (tid < total) {
        eid = cold_ids_gtt[tid];
        cold_ids_c[tid] = eid;
        cold_wts_c[tid] = cold_wts_gtt[tid];
        if (eid >= 0 && eid < 512) s_eid_to_u[eid] = 1;
    }
    __syncthreads();

    for (int e = tid; e < 512; e += 256) {
        if (s_eid_to_u[e] == 1) {
            const int my_u = atomicAdd(&s_n_u, 1);
            if (my_u < 128) {
                s_eid_to_u[e] = my_u;
                meta->exp_id[my_u] = e;
            } else {
                s_eid_to_u[e] = -1;
            }
        }
    }
    __syncthreads();

    if (tid < total && eid >= 0 && eid < 512) {
        const int u = s_eid_to_u[eid];
        if (u >= 0 && u < 128) {
            const int c = atomicAdd(&s_cnt[u], 1);
            if (c < 8) {
                meta->toks[u][c] = (uint8_t)(tid / top_k);
                meta->slots[u][c] = (uint8_t)(tid % top_k);
            }
        }
    }
    __syncthreads();

    const int n_u = (s_n_u < 128) ? s_n_u : 128;
    if (tid < n_u) meta->count[tid] = (uint8_t)(s_cnt[tid] < 8 ? s_cnt[tid] : 8);
    if (tid == 0) meta->n_unique = n_u;
}

__global__ void k_stage_u32(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, size_t n_u32) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n_u32; i += stride) dst[i] = src[i];
}

// Exact FP32 dequant of M x K Q8_1 activations ONCE per layer for prefill (2 MiB @ M=256 -> fits in 4 MiB L2 / 32 MiB MALL!)
__global__ void k_stage_qx_to_f32(const FcBlockQ8_1* __restrict__ qx_gtt, float* __restrict__ x_f32_c, int M, int K) {
    const int total_q4 = M * (K >> 2);
    const int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int idx = tid; idx < total_q4; idx += stride) {
        const int b = idx >> 3;
        const int o = (idx & 7) * 4;
        const FcBlockQ8_1& blk = qx_gtt[b];
        const float dx = __low2float(blk.ds);
        float4 v;
        v.x = dx * (float)blk.qs[o + 0];
        v.y = dx * (float)blk.qs[o + 1];
        v.z = dx * (float)blk.qs[o + 2];
        v.w = dx * (float)blk.qs[o + 3];
        ((float4*)x_f32_c)[idx] = v;
    }
}


// V6B: ZERO-SPILL Grouped unique-expert MoE for M<=8 (static grid -> 100% CUDA-Graph safe!)
template <int GTYPE>
__global__ void k_moe_gate_up_grouped_dp4a(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
    const MoeGroupMeta* __restrict__ meta,
    float* __restrict__ h_out,
    int top_k, int inter, int K
) {
    const int u = blockIdx.y;
    if (u >= meta->n_unique) return;
    const int j = blockIdx.x * blockDim.y + threadIdx.y;

    __shared__ int s_exp_id;
    __shared__ int s_cnt;
    __shared__ uint8_t s_toks[8];
    __shared__ uint8_t s_slots[8];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid == 0) {
        s_exp_id = meta->exp_id[u];
        s_cnt = (int)meta->count[u];
    }
    if (tid < 8) {
        s_toks[tid]  = meta->toks[u][tid];
        s_slots[tid] = meta->slots[u][tid];
    }
    __syncthreads();

    if (j >= inter) return;
    const int lane = threadIdx.x;
    const int exp_id = s_exp_id;
    const int cnt = s_cnt;

    const size_t exp_row_idx = (size_t)exp_id * inter + j;
    const uint8_t* row_g = W_gate + exp_row_idx * gate_row_bytes;
    const uint8_t* row_u = W_up   + exp_row_idx * up_row_bytes;
    const int nb_q8 = K >> 5;

    if (cnt == 1) {
        const int tok = (int)s_toks[0];
        const int slot = (int)s_slots[0];
        const FcBlockQ8_1* qx_tok = qx + (size_t)tok * nb_q8;
        float g, u_v;
        if constexpr (GTYPE == FC_TYPE_Q4_K) {
            fc_dp4a_q4_k_pair(row_g, row_u, qx_tok, K, lane, g, u_v);
        } else if constexpr (GTYPE == FC_TYPE_Q5_K) {
            g   = fc_dp4a_q5_k_range(row_g, qx_tok, K, lane, 0, 1);
            u_v = fc_dp4a_q5_k_range(row_u, qx_tok, K, lane, 0, 1);
        } else {
            g   = fc_dp4a_q8_0_range(row_g, qx_tok, K, lane, 0, 1);
            u_v = fc_dp4a_q8_0_range(row_u, qx_tok, K, lane, 0, 1);
        }
        if (lane == 0) {
            h_out[((size_t)tok * top_k + slot) * inter + j] = fc_silu(g) * u_v;
        }
        return;
    }

    float acc_g[8], acc_u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    if constexpr (GTYPE == FC_TYPE_Q4_K) {
        const int nb = K >> 8;
        const int sub = lane & 7;
        const int c = sub >> 1;
        const int h32 = sub & 1;
        const int b_in_w = lane >> 3;
        for (int b = b_in_w; b < nb; b += 4) {
            const uint8_t* bg = row_g + b * 144;
            const float2 dmg = __half22float2(*(const __half2*)bg);
            uint8_t gsc1, gm1, gsc2, gm2;
            fc_get_scale_min_k4(2 * c + 0, bg + 4, gsc1, gm1);
            fc_get_scale_min_k4(2 * c + 1, bg + 4, gsc2, gm2);
            const uint32_t* gq = (const uint32_t*)(bg + 16 + c * 32 + h32 * 16);
            const uint32_t gv0 = gq[0], gv1 = gq[1], gv2 = gq[2], gv3 = gq[3];

            const uint8_t* bu = row_u + b * 144;
            const float2 dmu = __half22float2(*(const __half2*)bu);
            uint8_t usc1, um1, usc2, um2;
            fc_get_scale_min_k4(2 * c + 0, bu + 4, usc1, um1);
            fc_get_scale_min_k4(2 * c + 1, bu + 4, usc2, um2);
            const uint32_t* uq = (const uint32_t*)(bu + 16 + c * 32 + h32 * 16);
            const uint32_t uv0 = uq[0], uv1 = uq[1], uv2 = uq[2], uv3 = uq[3];

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < cnt) {
                    const int tok = (int)s_toks[i];
                    const FcBlockQ8_1* x0 = qx + (size_t)tok * nb_q8 + b * 8 + 2 * c + 0;
                    const FcBlockQ8_1* x1 = qx + (size_t)tok * nb_q8 + b * 8 + 2 * c + 1;
                    const int* xp0 = ((const int*)x0->qs) + h32 * 4;
                    const int* xp1 = ((const int*)x1->qs) + h32 * 4;
                    const int x00 = xp0[0], x01 = xp0[1], x02 = xp0[2], x03 = xp0[3];
                    const int x10 = xp1[0], x11 = xp1[1], x12 = xp1[2], x13 = xp1[3];
                    const float2 ds0 = __half22float2(x0->ds);
                    const float2 ds1 = __half22float2(x1->ds);

                    int gs0 = __dp4a((int)(gv0 & 0x0F0F0F0Fu), x00, 0);
                    gs0 = __dp4a((int)(gv1 & 0x0F0F0F0Fu), x01, gs0);
                    gs0 = __dp4a((int)(gv2 & 0x0F0F0F0Fu), x02, gs0);
                    gs0 = __dp4a((int)(gv3 & 0x0F0F0F0Fu), x03, gs0);
                    int gs1 = __dp4a((int)((gv0 >> 4) & 0x0F0F0F0Fu), x10, 0);
                    gs1 = __dp4a((int)((gv1 >> 4) & 0x0F0F0F0Fu), x11, gs1);
                    gs1 = __dp4a((int)((gv2 >> 4) & 0x0F0F0F0Fu), x12, gs1);
                    gs1 = __dp4a((int)((gv3 >> 4) & 0x0F0F0F0Fu), x13, gs1);
                    acc_g[i] += dmg.x * ((float)gsc1 * ds0.x * (float)gs0 + (float)gsc2 * ds1.x * (float)gs1);
                    if (h32 == 0) acc_g[i] -= dmg.y * ((float)gm1 * ds0.y + (float)gm2 * ds1.y);

                    int us0 = __dp4a((int)(uv0 & 0x0F0F0F0Fu), x00, 0);
                    us0 = __dp4a((int)(uv1 & 0x0F0F0F0Fu), x01, us0);
                    us0 = __dp4a((int)(uv2 & 0x0F0F0F0Fu), x02, us0);
                    us0 = __dp4a((int)(uv3 & 0x0F0F0F0Fu), x03, us0);
                    int us1 = __dp4a((int)((uv0 >> 4) & 0x0F0F0F0Fu), x10, 0);
                    us1 = __dp4a((int)((uv1 >> 4) & 0x0F0F0F0Fu), x11, us1);
                    us1 = __dp4a((int)((uv2 >> 4) & 0x0F0F0F0Fu), x12, us1);
                    us1 = __dp4a((int)((uv3 >> 4) & 0x0F0F0F0Fu), x13, us1);
                    acc_u[i] += dmu.x * ((float)usc1 * ds0.x * (float)us0 + (float)usc2 * ds1.x * (float)us1);
                    if (h32 == 0) acc_u[i] -= dmu.y * ((float)um1 * ds0.y + (float)um2 * ds1.y);
                }
            }
        }
    } else if constexpr (GTYPE == FC_TYPE_Q5_K) {
        const int nb = K >> 8;
        const int sub = lane & 7;
        const int c = sub >> 1;
        const int h32 = sub & 1;
        const int b_in_w = lane >> 3;
        const int sh0 = 2 * c, sh1 = 2 * c + 1;
        for (int b = b_in_w; b < nb; b += 4) {
            const uint8_t* bg = row_g + b * 176;
            const float2 dmg = __half22float2(*(const __half2*)bg);
            uint8_t gsc1, gm1, gsc2, gm2;
            fc_get_scale_min_k4(2 * c + 0, bg + 4, gsc1, gm1);
            fc_get_scale_min_k4(2 * c + 1, bg + 4, gsc2, gm2);
            const uint32_t* gqh = (const uint32_t*)(bg + 16 + h32 * 16);
            const uint32_t* gqs = (const uint32_t*)(bg + 48 + c * 32 + h32 * 16);
            int gql0, gql1, gql2, gql3, gqh0, gqh1, gqh2, gqh3;
            { uint32_t v=gqs[0], vh=gqh[0]; gql0=(int)((v&0x0F0F0F0Fu)|(((vh>>sh0)&0x01010101u)<<4)); gqh0=(int)(((v>>4)&0x0F0F0F0Fu)|(((vh>>sh1)&0x01010101u)<<4)); }
            { uint32_t v=gqs[1], vh=gqh[1]; gql1=(int)((v&0x0F0F0F0Fu)|(((vh>>sh0)&0x01010101u)<<4)); gqh1=(int)(((v>>4)&0x0F0F0F0Fu)|(((vh>>sh1)&0x01010101u)<<4)); }
            { uint32_t v=gqs[2], vh=gqh[2]; gql2=(int)((v&0x0F0F0F0Fu)|(((vh>>sh0)&0x01010101u)<<4)); gqh2=(int)(((v>>4)&0x0F0F0F0Fu)|(((vh>>sh1)&0x01010101u)<<4)); }
            { uint32_t v=gqs[3], vh=gqh[3]; gql3=(int)((v&0x0F0F0F0Fu)|(((vh>>sh0)&0x01010101u)<<4)); gqh3=(int)(((v>>4)&0x0F0F0F0Fu)|(((vh>>sh1)&0x01010101u)<<4)); }

            const uint8_t* bu = row_u + b * 176;
            const float2 dmu = __half22float2(*(const __half2*)bu);
            uint8_t usc1, um1, usc2, um2;
            fc_get_scale_min_k4(2 * c + 0, bu + 4, usc1, um1);
            fc_get_scale_min_k4(2 * c + 1, bu + 4, usc2, um2);
            const uint32_t* uqh = (const uint32_t*)(bu + 16 + h32 * 16);
            const uint32_t* uqs = (const uint32_t*)(bu + 48 + c * 32 + h32 * 16);
            int uql0, uql1, uql2, uql3, uqh0, uqh1, uqh2, uqh3;
            { uint32_t v=uqs[0], vh=uqh[0]; uql0=(int)((v&0x0F0F0F0Fu)|(((vh>>sh0)&0x01010101u)<<4)); uqh0=(int)(((v>>4)&0x0F0F0F0Fu)|(((vh>>sh1)&0x01010101u)<<4)); }
            { uint32_t v=uqs[1], vh=uqh[1]; uql1=(int)((v&0x0F0F0F0Fu)|(((vh>>sh0)&0x01010101u)<<4)); uqh1=(int)(((v>>4)&0x0F0F0F0Fu)|(((vh>>sh1)&0x01010101u)<<4)); }
            { uint32_t v=uqs[2], vh=uqh[2]; uql2=(int)((v&0x0F0F0F0Fu)|(((vh>>sh0)&0x01010101u)<<4)); uqh2=(int)(((v>>4)&0x0F0F0F0Fu)|(((vh>>sh1)&0x01010101u)<<4)); }
            { uint32_t v=uqs[3], vh=uqh[3]; uql3=(int)((v&0x0F0F0F0Fu)|(((vh>>sh0)&0x01010101u)<<4)); uqh3=(int)(((v>>4)&0x0F0F0F0Fu)|(((vh>>sh1)&0x01010101u)<<4)); }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < cnt) {
                    const int tok = (int)s_toks[i];
                    const FcBlockQ8_1* x0 = qx + (size_t)tok * nb_q8 + b * 8 + 2 * c + 0;
                    const FcBlockQ8_1* x1 = qx + (size_t)tok * nb_q8 + b * 8 + 2 * c + 1;
                    const int* xp0 = ((const int*)x0->qs) + h32 * 4;
                    const int* xp1 = ((const int*)x1->qs) + h32 * 4;
                    const float2 ds0 = __half22float2(x0->ds);
                    const float2 ds1 = __half22float2(x1->ds);
                    const int x00 = xp0[0], x01 = xp0[1], x02 = xp0[2], x03 = xp0[3];
                    const int x10 = xp1[0], x11 = xp1[1], x12 = xp1[2], x13 = xp1[3];
                    int gs0 = __dp4a(gql0, x00, 0); gs0 = __dp4a(gql1, x01, gs0); gs0 = __dp4a(gql2, x02, gs0); gs0 = __dp4a(gql3, x03, gs0);
                    int gs1 = __dp4a(gqh0, x10, 0); gs1 = __dp4a(gqh1, x11, gs1); gs1 = __dp4a(gqh2, x12, gs1); gs1 = __dp4a(gqh3, x13, gs1);
                    int us0 = __dp4a(uql0, x00, 0); us0 = __dp4a(uql1, x01, us0); us0 = __dp4a(uql2, x02, us0); us0 = __dp4a(uql3, x03, us0);
                    int us1 = __dp4a(uqh0, x10, 0); us1 = __dp4a(uqh1, x11, us1); us1 = __dp4a(uqh2, x12, us1); us1 = __dp4a(uqh3, x13, us1);
                    acc_g[i] += dmg.x * ((float)gsc1 * ds0.x * (float)gs0 + (float)gsc2 * ds1.x * (float)gs1);
                    if (h32 == 0) acc_g[i] -= dmg.y * ((float)gm1 * ds0.y + (float)gm2 * ds1.y);
                    acc_u[i] += dmu.x * ((float)usc1 * ds0.x * (float)us0 + (float)usc2 * ds1.x * (float)us1);
                    if (h32 == 0) acc_u[i] -= dmu.y * ((float)um1 * ds0.y + (float)um2 * ds1.y);
                }
            }
        }
    } else if constexpr (GTYPE == FC_TYPE_Q8_0) {
        const int sub = lane & 3;
        const int b_in_w = lane >> 2;
        for (int b = b_in_w; b < nb_q8; b += 8) {
            const uint8_t* bg = row_g + (size_t)b * 34;
            const float dg = fc_load_f16_unaligned(bg);
            const int gq0 = fc_load_i32_from_u16(bg + 2 + sub * 8);
            const int gq1 = fc_load_i32_from_u16(bg + 2 + sub * 8 + 4);

            const uint8_t* bu = row_u + (size_t)b * 34;
            const float du = fc_load_f16_unaligned(bu);
            const int uq0 = fc_load_i32_from_u16(bu + 2 + sub * 8);
            const int uq1 = fc_load_i32_from_u16(bu + 2 + sub * 8 + 4);

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < cnt) {
                    const int tok = (int)s_toks[i];
                    const FcBlockQ8_1* xblk = qx + (size_t)tok * nb_q8 + b;
                    const float dx = __low2float(xblk->ds);
                    const int* xp = ((const int*)xblk->qs) + sub * 2;
                    const int x0 = xp[0], x1 = xp[1];
                    const int gs = __dp4a(gq1, x1, __dp4a(gq0, x0, 0));
                    const int us = __dp4a(uq1, x1, __dp4a(uq0, x0, 0));
                    acc_g[i] += (dg * dx) * (float)gs;
                    acc_u[i] += (du * dx) * (float)us;
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < cnt) {
            const float g = fc_warp_sum(acc_g[i]);
            const float u_v = fc_warp_sum(acc_u[i]);
            if (lane == 0) {
                h_out[((size_t)s_toks[i] * top_k + s_slots[i]) * inter + j] = fc_silu(g) * u_v;
            }
        }
    }
}


// Q5_1 M<=8 grouped MoE Down (inter<=768, N%16==0): 2-row VMEM pipelining + LDS qh + 16-lane coalesced stores!
__global__ void k_moe_down_grouped_q5_1_pipe2(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const FcBlockQ8_1* __restrict__ qh_in,
    const float* __restrict__ expert_weights,
    const MoeGroupMeta* __restrict__ meta,
    float* __restrict__ tmp_out,
    int top_k, int N, int inter
) {
    const int u = blockIdx.y;
    if (u >= meta->n_unique) return;
    const int lane = threadIdx.x, wid = threadIdx.y, tid = wid * 32 + lane;
    const int j_cta = blockIdx.x * 16;
    const int j0 = j_cta + wid * 4;
    const int nb_i = inter >> 5;

    __shared__ int s_exp_id, s_cnt;
    __shared__ int s_flat_ts[8];
    __shared__ float s_wts[8];
    __shared__ float s_out[8][16];
    __shared__ FcBlockQ8_1 s_qh[8][24];

    if (tid == 0) { s_exp_id = meta->exp_id[u]; s_cnt = (int)meta->count[u]; }
    if (tid < 8) {
        const int t = (int)meta->toks[u][tid], sl = (int)meta->slots[u][tid];
        s_flat_ts[tid] = t * top_k + sl;
        s_wts[tid] = (tid < (int)meta->count[u]) ? expert_weights[(size_t)t * top_k + sl] : 0.0f;
    }
    __syncthreads();
    const int exp_id = s_exp_id, cnt = s_cnt;

    const int n_i32 = nb_i * 9;
    for (int i = 0; i < cnt; ++i) {
        const int* src = (const int*)(qh_in + (size_t)s_flat_ts[i] * nb_i);
        int* dst = (int*)s_qh[i];
        for (int k = tid; k < n_i32; k += 128) dst[k] = src[k];
    }
    __syncthreads();

    const int b_in_w = lane >> 1; // 0..15
    const int half = lane & 1;    // 0 or 1
    const int sh = half << 2;
    const uint8_t* w_exp = W_down + (size_t)exp_id * N * down_row_bytes;

#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        float accA[8], accB[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { accA[i] = 0.0f; accB[i] = 0.0f; }

        for (int b = b_in_w; b < nb_i; b += 16) {
            const uint8_t* blkA = w_exp + (size_t)(j0 + pair * 2 + 0) * down_row_bytes + (size_t)b * 24;
            const uint8_t* blkB = w_exp + (size_t)(j0 + pair * 2 + 1) * down_row_bytes + (size_t)b * 24;

            const float2 dmA = __half22float2(*(const __half2*)blkA);
            const uint32_t qhA = *(const uint32_t*)(blkA + 4);
            const uint2 vA0 = *(const uint2*)(blkA + 8), vA1 = *(const uint2*)(blkA + 16);

            const float2 dmB = __half22float2(*(const __half2*)blkB);
            const uint32_t qhB = *(const uint32_t*)(blkB + 4);
            const uint2 vB0 = *(const uint2*)(blkB + 8), vB1 = *(const uint2*)(blkB + 16);

            const uint32_t qhA_h = (half == 0) ? qhA : (qhA >> 16);
            const uint32_t qhB_h = (half == 0) ? qhB : (qhB >> 16);
            const int wA0 = (int)(((vA0.x >> sh) & 0x0F0F0F0Fu) | ((((qhA_h >>  0) & 0xFu) * 0x02040810u) & 0x10101010u));
            const int wA1 = (int)(((vA0.y >> sh) & 0x0F0F0F0Fu) | ((((qhA_h >>  4) & 0xFu) * 0x02040810u) & 0x10101010u));
            const int wA2 = (int)(((vA1.x >> sh) & 0x0F0F0F0Fu) | ((((qhA_h >>  8) & 0xFu) * 0x02040810u) & 0x10101010u));
            const int wA3 = (int)(((vA1.y >> sh) & 0x0F0F0F0Fu) | ((((qhA_h >> 12) & 0xFu) * 0x02040810u) & 0x10101010u));
            const int wB0 = (int)(((vB0.x >> sh) & 0x0F0F0F0Fu) | ((((qhB_h >>  0) & 0xFu) * 0x02040810u) & 0x10101010u));
            const int wB1 = (int)(((vB0.y >> sh) & 0x0F0F0F0Fu) | ((((qhB_h >>  4) & 0xFu) * 0x02040810u) & 0x10101010u));
            const int wB2 = (int)(((vB1.x >> sh) & 0x0F0F0F0Fu) | ((((qhB_h >>  8) & 0xFu) * 0x02040810u) & 0x10101010u));
            const int wB3 = (int)(((vB1.y >> sh) & 0x0F0F0F0Fu) | ((((qhB_h >> 12) & 0xFu) * 0x02040810u) & 0x10101010u));

            for (int i = 0; i < cnt; ++i) {
                const FcBlockQ8_1* xblk = &s_qh[i][b];
                const float2 ds = __half22float2(xblk->ds);
                const int* xp = ((const int*)xblk->qs) + half * 4;
                const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                int sA = __dp4a(wA0, x0, 0); sA = __dp4a(wA1, x1, sA); sA = __dp4a(wA2, x2, sA); sA = __dp4a(wA3, x3, sA);
                int sB = __dp4a(wB0, x0, 0); sB = __dp4a(wB1, x1, sB); sB = __dp4a(wB2, x2, sB); sB = __dp4a(wB3, x3, sB);
                accA[i] += (dmA.x * ds.x) * (float)sA;
                accB[i] += (dmB.x * ds.x) * (float)sB;
                if (half == 0) {
                    accA[i] += dmA.y * ds.y;
                    accB[i] += dmB.y * ds.y;
                }
            }
        }

        for (int i = 0; i < cnt; ++i) {
            const float dA = fc_warp_sum(accA[i]);
            const float dB = fc_warp_sum(accB[i]);
            if (lane == 0) {
                s_out[i][wid * 4 + pair * 2 + 0] = s_wts[i] * dA;
                s_out[i][wid * 4 + pair * 2 + 1] = s_wts[i] * dB;
            }
        }
    }
    __syncthreads();
    if (tid < cnt * 16) {
        const int i = tid >> 4, col = tid & 15;
        tmp_out[(size_t)s_flat_ts[i] * N + j_cta + col] = s_out[i][col];
    }
}

// Q8_0 M<=8 grouped MoE Down (inter<=768, N%16==0): 2-row VMEM pipelining + LDS qh + 16-lane coalesced stores!
// Grid: (N/16, max_u), Block: (32, 4) -> 16 rows/CTA (4 rows/warp, 2 pairs)
__global__ void k_moe_down_grouped_512_q8_0_pipe2(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const FcBlockQ8_1* __restrict__ qh_in,
    const float* __restrict__ expert_weights,
    const MoeGroupMeta* __restrict__ meta,
    float* __restrict__ tmp_out,
    int top_k, int N, int inter = 512
) {
    const int u = blockIdx.y;
    if (u >= meta->n_unique) return;
    const int lane = threadIdx.x, wid = threadIdx.y, tid = wid * 32 + lane;
    const int j_cta = blockIdx.x * 16;
    const int j0 = j_cta + wid * 4;
    const int nb_i = inter >> 5;

    __shared__ int s_exp_id, s_cnt;
    __shared__ int s_flat_ts[8];
    __shared__ float s_wts[8];
    __shared__ float s_out[8][16];
    __shared__ FcBlockQ8_1 s_qh[8][24];

    if (tid == 0) { s_exp_id = meta->exp_id[u]; s_cnt = (int)meta->count[u]; }
    if (tid < 8) {
        const int t = (int)meta->toks[u][tid], sl = (int)meta->slots[u][tid];
        s_flat_ts[tid] = t * top_k + sl;
        s_wts[tid] = (tid < (int)meta->count[u]) ? expert_weights[(size_t)t * top_k + sl] : 0.0f;
    }
    __syncthreads();
    const int exp_id = s_exp_id, cnt = s_cnt;

    const int n_i32 = nb_i * 9;
    for (int i = 0; i < cnt; ++i) {
        const int* src = (const int*)(qh_in + (size_t)s_flat_ts[i] * nb_i);
        int* dst = (int*)s_qh[i];
        for (int k = tid; k < n_i32; k += 128) dst[k] = src[k];
    }
    __syncthreads();

    const int b_in_w = lane >> 1; // 0..15
    const int half = lane & 1;    // 0 or 1 (16 elems = 4 int32s per lane)
    const uint8_t* w_exp = W_down + (size_t)exp_id * N * down_row_bytes;

#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        float accA[8], accB[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { accA[i] = 0.0f; accB[i] = 0.0f; }

        for (int b = b_in_w; b < nb_i; b += 16) {
            const uint8_t* blkA = w_exp + (size_t)(j0 + pair * 2 + 0) * down_row_bytes + (size_t)b * 34;
            const uint8_t* blkB = w_exp + (size_t)(j0 + pair * 2 + 1) * down_row_bytes + (size_t)b * 34;

            const float dwA = fc_load_f16_unaligned(blkA);
            const int wA0 = fc_load_i32_from_u16(blkA + 2 + half * 16 + 0);
            const int wA1 = fc_load_i32_from_u16(blkA + 2 + half * 16 + 4);
            const int wA2 = fc_load_i32_from_u16(blkA + 2 + half * 16 + 8);
            const int wA3 = fc_load_i32_from_u16(blkA + 2 + half * 16 + 12);

            const float dwB = fc_load_f16_unaligned(blkB);
            const int wB0 = fc_load_i32_from_u16(blkB + 2 + half * 16 + 0);
            const int wB1 = fc_load_i32_from_u16(blkB + 2 + half * 16 + 4);
            const int wB2 = fc_load_i32_from_u16(blkB + 2 + half * 16 + 8);
            const int wB3 = fc_load_i32_from_u16(blkB + 2 + half * 16 + 12);

            for (int i = 0; i < cnt; ++i) {
                const FcBlockQ8_1* xblk = &s_qh[i][b];
                const float dx = __low2float(xblk->ds);
                const int* xp = ((const int*)xblk->qs) + half * 4;
                const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

                int sA = __dp4a(wA0, x0, 0); sA = __dp4a(wA1, x1, sA); sA = __dp4a(wA2, x2, sA); sA = __dp4a(wA3, x3, sA);
                int sB = __dp4a(wB0, x0, 0); sB = __dp4a(wB1, x1, sB); sB = __dp4a(wB2, x2, sB); sB = __dp4a(wB3, x3, sB);

                accA[i] += (dwA * dx) * (float)sA;
                accB[i] += (dwB * dx) * (float)sB;
            }
        }

        for (int i = 0; i < cnt; ++i) {
            const float dA = fc_warp_sum(accA[i]);
            const float dB = fc_warp_sum(accB[i]);
            if (lane == 0) {
                s_out[i][wid * 4 + pair * 2 + 0] = s_wts[i] * dA;
                s_out[i][wid * 4 + pair * 2 + 1] = s_wts[i] * dB;
            }
        }
    }
    __syncthreads();
    if (tid < cnt * 16) {
        const int i = tid >> 4, col = tid & 15;
        tmp_out[(size_t)s_flat_ts[i] * N + j_cta + col] = s_out[i][col];
    }
}

// 16-byte direct load helper for 2-byte aligned Q8_0 weights (RDNA 3.5 hardware unaligned global_load_b128)
static __device__ __forceinline__ int4 fhc_load_i32x4_u16(const uint8_t* p) {
    int4 r;
    __builtin_memcpy(&r, p, 16);
    return r;
}

// 233 GB/s RDNA 3.5 Q8_0 cold MoE gate+up+SwiGLU (M <= 8, K == 2048, inter%2 == 0):
// - Split-K=2 (2 rows x 2 K-halves per CTA, grid=(inter/2, max_u), ONLY 128 B LDS!)
// - Sequential W_gate (1088 B = 32 Q8_0 blocks) then W_up (1088 B) with 128-bit direct loads + hardware __dp4a!
__global__ void k_moe_gate_up_grouped_q8_0_splitk2(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
    const MoeGroupMeta* __restrict__ gm,
    float* __restrict__ h_out,
    int top_k, int inter
) {
    const int u    = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int wid  = threadIdx.y; // 0..3 (2 rows x 2 K-halves)
    if (u >= gm->n_unique) return;
    const int exp_id = gm->exp_id[u];
    const int cnt    = (int)gm->count[u];
    if (exp_id < 0 || cnt <= 0) return;

    const int row_in_cta = wid >> 1; // 0..1
    const int khalf      = wid & 1;  // 0..1
    const int j = blockIdx.x * 2 + row_in_cta;
    if (j >= inter) return;

    const uint8_t* wg = W_gate + ((size_t)exp_id * inter + j) * gate_row_bytes + (size_t)khalf * 1088;
    const uint8_t* wu = W_up   + ((size_t)exp_id * inter + j) * up_row_bytes   + (size_t)khalf * 1088;

    const int b0_lane = lane >> 1; // 0..15 (2 blocks/lane = 32 blocks = 1024 elems/half!)
    const int h16     = lane & 1;  // 0..1 (16 bytes = 4 x dp4a per block)
    const int b_base  = khalf * 32;

    __shared__ float s_part_g[2][8];
    __shared__ float s_part_u[2][8];

    float ag[8], au[8];
    // Phase 1: W_gate (1088 B contiguous half-row)
    {
        const uint8_t* blk0 = wg + b0_lane * 34;
        const uint8_t* blk1 = wg + (b0_lane + 16) * 34;
        const float d0 = fc_load_f16_unaligned(blk0);
        const int4 w0  = fhc_load_i32x4_u16(blk0 + 2 + h16 * 16);
        const float d1 = fc_load_f16_unaligned(blk1);
        const int4 w1  = fhc_load_i32x4_u16(blk1 + 2 + h16 * 16);
        for (int c = 0; c < cnt; ++c) {
            const FcBlockQ8_1* xbase = qx + (size_t)gm->toks[u][c] * 64 + b_base;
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
    // Phase 2: W_up (1088 B contiguous half-row)
    {
        const uint8_t* blk0 = wu + b0_lane * 34;
        const uint8_t* blk1 = wu + (b0_lane + 16) * 34;
        const float d0 = fc_load_f16_unaligned(blk0);
        const int4 w0  = fhc_load_i32x4_u16(blk0 + 2 + h16 * 16);
        const float d1 = fc_load_f16_unaligned(blk1);
        const int4 w1  = fhc_load_i32x4_u16(blk1 + 2 + h16 * 16);
        for (int c = 0; c < cnt; ++c) {
            const FcBlockQ8_1* xbase = qx + (size_t)gm->toks[u][c] * 64 + b_base;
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
        for (int c = 0; c < cnt; ++c) {
            const float gv = ag[c] + s_part_g[row_in_cta][c];
            const float uv = au[c] + s_part_u[row_in_cta][c];
            h_out[((size_t)gm->toks[u][c] * top_k + (int)gm->slots[u][c]) * inter + j] = fc_silu(gv) * uv;
        }
    }
}

// 237 GB/s RDNA 3.5 Q8_0 cold MoE down projection (M <= 8, inter == 512, N%16 == 0):
// - ZERO LDS + ZERO barriers + eliminates k_quantize_q8_1_xsum16_active completely (40 fewer launches/step!)
// - Reads exact FP32 h_in directly from L1/L2 via float4 + 4 rows/warp 128-bit direct Q8_0 loads!
static __device__ __forceinline__ float fhc_dot_i8x16_f4(int4 w, float4 x0, float4 x1, float4 x2, float4 x3) {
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

__global__ void k_moe_down_grouped_512_q8_0_0lds(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const float* __restrict__ h_in,
    const float* __restrict__ cold_wts,
    const MoeGroupMeta* __restrict__ gm,
    float* __restrict__ tmp_out,
    int top_k, int N
) {
    const int u    = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    if (u >= gm->n_unique) return;
    const int exp_id = gm->exp_id[u];
    const int cnt    = (int)gm->count[u];
    if (exp_id < 0 || cnt <= 0) return;

    const int j0 = blockIdx.x * 16 + wid * 4;
    if (j0 >= N) return;
    const int b   = lane >> 1; // 0..15 (16 Q8_0 blocks = 512 elems)
    const int h16 = lane & 1;  // 0..1
    const uint8_t* p0 = W_down + ((size_t)exp_id * N + j0) * down_row_bytes + (size_t)b * 34;
    const uint8_t* p1 = p0 + down_row_bytes;
    const uint8_t* p2 = p1 + down_row_bytes;
    const uint8_t* p3 = p2 + down_row_bytes;

    const float d0 = fc_load_f16_unaligned(p0), d1 = fc_load_f16_unaligned(p1);
    const float d2 = fc_load_f16_unaligned(p2), d3 = fc_load_f16_unaligned(p3);
    const int4 w0 = fhc_load_i32x4_u16(p0 + 2 + h16 * 16);
    const int4 w1 = fhc_load_i32x4_u16(p1 + 2 + h16 * 16);
    const int4 w2 = fhc_load_i32x4_u16(p2 + 2 + h16 * 16);
    const int4 w3 = fhc_load_i32x4_u16(p3 + 2 + h16 * 16);

    for (int c = 0; c < cnt; ++c) {
        const int flat = (int)gm->toks[u][c] * top_k + (int)gm->slots[u][c];
        const float* hc = h_in + (size_t)flat * 512 + b * 32 + h16 * 16;
        const float4 x0 = *(const float4*)(hc + 0);
        const float4 x1 = *(const float4*)(hc + 4);
        const float4 x2 = *(const float4*)(hc + 8);
        const float4 x3 = *(const float4*)(hc + 12);
        float a0 = fc_warp_sum(d0 * fhc_dot_i8x16_f4(w0, x0, x1, x2, x3));
        float a1 = fc_warp_sum(d1 * fhc_dot_i8x16_f4(w1, x0, x1, x2, x3));
        float a2 = fc_warp_sum(d2 * fhc_dot_i8x16_f4(w2, x0, x1, x2, x3));
        float a3 = fc_warp_sum(d3 * fhc_dot_i8x16_f4(w3, x0, x1, x2, x3));
        if (lane == 0) {
            const float w = cold_wts[flat];
            float* dst = tmp_out + (size_t)flat * N + j0;
            dst[0] = w * a0;
            dst[1] = w * a1;
            dst[2] = w * a2;
            dst[3] = w * a3;
        }
    }
}

// Q5_K M<=8 grouped MoE Down (K=512, N%16==0): 2-row VMEM pipelining + LDS qh + 16-lane coalesced stores (204 GB/s!)
// Grid: (N/16, 64), Block: (32, 4) -> 16 rows/CTA
__global__ void k_moe_down_grouped_512_q5k_pipe2(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const FcBlockQ8_1* __restrict__ qh_in,
    const float* __restrict__ expert_weights,
    const MoeGroupMeta* __restrict__ meta,
    float* __restrict__ tmp_out,
    int top_k, int N
) {
    const int u = blockIdx.y;
    if (u >= meta->n_unique) return;
    const int lane = threadIdx.x, wid = threadIdx.y, tid = wid * 32 + lane;
    const int j_cta = blockIdx.x * 16;
    const int j0 = j_cta + wid * 4;

    __shared__ int s_exp_id, s_cnt;
    __shared__ int s_flat_ts[8];
    __shared__ float s_wts[8];
    __shared__ float s_out[8][16];
    __shared__ FcBlockQ8_1 s_qh[8][16];

    if (tid == 0) { s_exp_id = meta->exp_id[u]; s_cnt = (int)meta->count[u]; }
    if (tid < 8) {
        const int t = (int)meta->toks[u][tid], sl = (int)meta->slots[u][tid];
        s_flat_ts[tid] = t * top_k + sl;
        s_wts[tid] = (tid < (int)meta->count[u]) ? expert_weights[(size_t)t * top_k + sl] : 0.0f;
    }
    __syncthreads();
    const int exp_id = s_exp_id, cnt = s_cnt;

    for (int i = 0; i < cnt; ++i) {
        const int* src = (const int*)(qh_in + (size_t)s_flat_ts[i] * 16);
        int* dst = (int*)s_qh[i];
        dst[tid] = src[tid];
        if (tid < 16) dst[tid + 128] = src[tid + 128];
    }
    __syncthreads();

    const int b = lane >> 4, sub = lane & 15, c = sub >> 2, u_pair = sub & 3;
    const int sh0 = 2 * c, sh1 = 2 * c + 1;
    const int idx0 = u_pair * 2 + 0, idx1 = u_pair * 2 + 1;
    const uint8_t* w_exp = W_down + (size_t)exp_id * N * down_row_bytes;

#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const uint8_t* blkA = w_exp + (size_t)(j0 + pair * 2 + 0) * down_row_bytes + b * 176;
        const uint8_t* blkB = w_exp + (size_t)(j0 + pair * 2 + 1) * down_row_bytes + b * 176;

        const float2 dmA = __half22float2(*(const __half2*)blkA);
        const uint32_t scA0 = *(const uint32_t*)(blkA + 4), scA1 = *(const uint32_t*)(blkA + 8), scA2 = *(const uint32_t*)(blkA + 12);
        const uint2 vhA = *(const uint2*)(blkA + 16 + u_pair * 8), vqA = *(const uint2*)(blkA + 48 + c * 32 + u_pair * 8);

        const float2 dmB = __half22float2(*(const __half2*)blkB);
        const uint32_t scB0 = *(const uint32_t*)(blkB + 4), scB1 = *(const uint32_t*)(blkB + 8), scB2 = *(const uint32_t*)(blkB + 12);
        const uint2 vhB = *(const uint2*)(blkB + 16 + u_pair * 8), vqB = *(const uint2*)(blkB + 48 + c * 32 + u_pair * 8);

        uint8_t sA1, mA1, sA2, mA2, sB1, mB1, sB2, mB2;
        fc_unpack_k4_u32(scA0, scA1, scA2, c, sA1, mA1, sA2, mA2);
        fc_unpack_k4_u32(scB0, scB1, scB2, c, sB1, mB1, sB2, mB2);

        const int wA00 = (int)((vqA.x & 0x0F0F0F0Fu) | (((vhA.x >> sh0) & 0x01010101u) << 4));
        const int wA01 = (int)(((vqA.x >> 4) & 0x0F0F0F0Fu) | (((vhA.x >> sh1) & 0x01010101u) << 4));
        const int wA10 = (int)((vqA.y & 0x0F0F0F0Fu) | (((vhA.y >> sh0) & 0x01010101u) << 4));
        const int wA11 = (int)(((vqA.y >> 4) & 0x0F0F0F0Fu) | (((vhA.y >> sh1) & 0x01010101u) << 4));

        const int wB00 = (int)((vqB.x & 0x0F0F0F0Fu) | (((vhB.x >> sh0) & 0x01010101u) << 4));
        const int wB01 = (int)(((vqB.x >> 4) & 0x0F0F0F0Fu) | (((vhB.x >> sh1) & 0x01010101u) << 4));
        const int wB10 = (int)((vqB.y & 0x0F0F0F0Fu) | (((vhB.y >> sh0) & 0x01010101u) << 4));
        const int wB11 = (int)(((vqB.y >> 4) & 0x0F0F0F0Fu) | (((vhB.y >> sh1) & 0x01010101u) << 4));

        for (int i = 0; i < cnt; ++i) {
            const FcBlockQ8_1* qh = &s_qh[i][b * 8 + 2 * c];
            const int* xp0 = (const int*)qh[0].qs;
            const int* xp1 = (const int*)qh[1].qs;
            const int x00 = xp0[idx0], x01 = xp0[idx1], x10 = xp1[idx0], x11 = xp1[idx1];
            const float2 ds0 = __half22float2(qh[0].ds), ds1 = __half22float2(qh[1].ds);

            int s0A = __dp4a(wA00, x00, 0); s0A = __dp4a(wA10, x01, s0A);
            int s1A = __dp4a(wA01, x10, 0); s1A = __dp4a(wA11, x11, s1A);
            float accA = dmA.x * ((float)sA1 * ds0.x * (float)s0A + (float)sA2 * ds1.x * (float)s1A);
            if (u_pair == 0) accA -= dmA.y * ((float)mA1 * ds0.y + (float)mA2 * ds1.y);

            int s0B = __dp4a(wB00, x00, 0); s0B = __dp4a(wB10, x01, s0B);
            int s1B = __dp4a(wB01, x10, 0); s1B = __dp4a(wB11, x11, s1B);
            float accB = dmB.x * ((float)sB1 * ds0.x * (float)s0B + (float)sB2 * ds1.x * (float)s1B);
            if (u_pair == 0) accB -= dmB.y * ((float)mB1 * ds0.y + (float)mB2 * ds1.y);

            const float dA = fc_warp_sum(accA), dB = fc_warp_sum(accB);
            if (lane == 0) {
                s_out[i][wid * 4 + pair * 2 + 0] = s_wts[i] * dA;
                s_out[i][wid * 4 + pair * 2 + 1] = s_wts[i] * dB;
            }
        }
    }
    __syncthreads();
    if (tid < cnt * 16) {
        const int i = tid >> 4, col = tid & 15;
        tmp_out[(size_t)s_flat_ts[i] * N + j_cta + col] = s_out[i][col];
    }
}


// Q6_K M<=8 grouped MoE Down (K=512, N%16==0): 2-row VMEM pipelining + LDS qh/xsum16 + 16-lane coalesced stores (208 GB/s!)
__global__ void k_moe_down_grouped_512_q6k_pipe2(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const FcBlockQ8_1* __restrict__ qh_in,
    const int16_t* __restrict__ xsum16_moe,
    const float* __restrict__ expert_weights,
    const MoeGroupMeta* __restrict__ meta,
    float* __restrict__ tmp_out,
    int top_k, int N
) {
    const int u = blockIdx.y;
    if (u >= meta->n_unique) return;
    const int lane = threadIdx.x, wid = threadIdx.y, tid = wid * 32 + lane;
    const int j_cta = blockIdx.x * 16;
    const int j0 = j_cta + wid * 4;

    __shared__ int s_exp_id, s_cnt;
    __shared__ int s_flat_ts[8];
    __shared__ float s_wts[8];
    __shared__ float s_out[8][16];
    __shared__ FcBlockQ8_1 s_qh[8][16];
    __shared__ int16_t s_xs[8][32];

    if (tid == 0) { s_exp_id = meta->exp_id[u]; s_cnt = (int)meta->count[u]; }
    if (tid < 8) {
        const int t = (int)meta->toks[u][tid], sl = (int)meta->slots[u][tid];
        s_flat_ts[tid] = t * top_k + sl;
        s_wts[tid] = (tid < (int)meta->count[u]) ? expert_weights[(size_t)t * top_k + sl] : 0.0f;
    }
    __syncthreads();
    const int exp_id = s_exp_id, cnt = s_cnt;

    for (int i = 0; i < cnt; ++i) {
        const int fts = s_flat_ts[i];
        const int* src = (const int*)(qh_in + (size_t)fts * 16);
        int* dst = (int*)s_qh[i];
        dst[tid] = src[tid];
        if (tid < 16) dst[tid + 128] = src[tid + 128];
        if (tid < 32) s_xs[i][tid] = xsum16_moe[(size_t)fts * 32 + tid];
    }
    __syncthreads();

    const int sub = lane & 15, b = lane >> 4;
    const int half_idx = sub >> 3, q_grp = (sub >> 1) & 3, is = sub & 1;
    const int ql_off = half_idx * 64 + ((q_grp & 1) ? 32 : 0) + is * 16;
    const int qh_off = 128 + half_idx * 32 + is * 16;
    const int ql_shift = (q_grp >= 2) ? 4 : 0, qh_shift = 2 * q_grp;
    const int sc_idx = half_idx * 8 + is + 2 * q_grp;
    const int qx_off = b * 8 + half_idx * 4 + q_grp;
    const int xs_off = qx_off * 2 + is;
    const uint8_t* w_exp = W_down + (size_t)exp_id * N * down_row_bytes;

#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const uint8_t* blkA = w_exp + (size_t)(j0 + pair * 2 + 0) * down_row_bytes + b * 210;
        const uint8_t* blkB = w_exp + (size_t)(j0 + pair * 2 + 1) * down_row_bytes + b * 210;

        const float dA = fc_load_f16_unaligned(blkA + 208) * (float)((const int8_t*)(blkA + 192))[sc_idx];
        int qA0, qA1, qA2, qA3;
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blkA+ql_off+0),  vh=(uint32_t)fc_load_i32_from_u16(blkA+qh_off+0);  qA0=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blkA+ql_off+4),  vh=(uint32_t)fc_load_i32_from_u16(blkA+qh_off+4);  qA1=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blkA+ql_off+8),  vh=(uint32_t)fc_load_i32_from_u16(blkA+qh_off+8);  qA2=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blkA+ql_off+12), vh=(uint32_t)fc_load_i32_from_u16(blkA+qh_off+12); qA3=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }

        const float dB = fc_load_f16_unaligned(blkB + 208) * (float)((const int8_t*)(blkB + 192))[sc_idx];
        int qB0, qB1, qB2, qB3;
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blkB+ql_off+0),  vh=(uint32_t)fc_load_i32_from_u16(blkB+qh_off+0);  qB0=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blkB+ql_off+4),  vh=(uint32_t)fc_load_i32_from_u16(blkB+qh_off+4);  qB1=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blkB+ql_off+8),  vh=(uint32_t)fc_load_i32_from_u16(blkB+qh_off+8);  qB2=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blkB+ql_off+12), vh=(uint32_t)fc_load_i32_from_u16(blkB+qh_off+12); qB3=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }

        for (int i = 0; i < cnt; ++i) {
            const FcBlockQ8_1* xblk = &s_qh[i][qx_off];
            const int* xp = ((const int*)xblk->qs) + is * 4;
            const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float dx = __low2float(xblk->ds);
            const int xs32 = 32 * (int)s_xs[i][xs_off];

            int sA = __dp4a(qA0, x0, 0); sA = __dp4a(qA1, x1, sA); sA = __dp4a(qA2, x2, sA); sA = __dp4a(qA3, x3, sA);
            int sB = __dp4a(qB0, x0, 0); sB = __dp4a(qB1, x1, sB); sB = __dp4a(qB2, x2, sB); sB = __dp4a(qB3, x3, sB);
            const float vA = fc_warp_sum((dA * dx) * (float)(sA - xs32));
            const float vB = fc_warp_sum((dB * dx) * (float)(sB - xs32));
            if (lane == 0) {
                s_out[i][wid * 4 + pair * 2 + 0] = s_wts[i] * vA;
                s_out[i][wid * 4 + pair * 2 + 1] = s_wts[i] * vB;
            }
        }
    }
    __syncthreads();
    if (tid < cnt * 16) {
        const int i = tid >> 4, col = tid & 15;
        tmp_out[(size_t)s_flat_ts[i] * N + j_cta + col] = s_out[i][col];
    }
}


// Quantize only active cold slots (cold_ids[tok_slot] >= 0) from h_out[M*top_k, inter] -> qh + xsum16
__global__ void k_quantize_q8_1_xsum16_active(
    const float* __restrict__ x,
    const int32_t* __restrict__ cold_ids,
    FcBlockQ8_1* __restrict__ out,
    int16_t* __restrict__ xsum16,
    int n_blocks_per_row
) {
    const int tok = blockIdx.y;
    if (cold_ids[tok] < 0) return;
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_blocks_per_row) return;
    const int lane = threadIdx.x;

    const float v = x[((size_t)tok * n_blocks_per_row + b) * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off));
    }
    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);

    int hsum = q;
    hsum += __shfl_xor(hsum, 8, 16);
    hsum += __shfl_xor(hsum, 4, 16);
    hsum += __shfl_xor(hsum, 2, 16);
    hsum += __shfl_xor(hsum, 1, 16);
    if (lane == 0)  xsum16[((size_t)tok * n_blocks_per_row + b) * 2 + 0] = (int16_t)hsum;
    if (lane == 16) xsum16[((size_t)tok * n_blocks_per_row + b) * 2 + 1] = (int16_t)hsum;
    const int tot = hsum + __shfl_xor(hsum, 16);

    FcBlockQ8_1* dst = out + (size_t)tok * n_blocks_per_row + b;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->ds = __halves2half2(__float2half(d), __float2half(d * (float)tot));
    }
}

// Sum ONLY active cold slots (cold_ids[tok*top_k + k] >= 0) directly into zero-copy out_cold[M, N]


// Helper: dot 8 BF16s (packed in uint4) with 8 floats from bank-conflict-free LDS
static __device__ __forceinline__ float fhc_dot_bf16x8(const uint4 wv, const float* __restrict__ xp) {
    float sum = 0.0f;
    sum = fmaf(__uint_as_float(wv.x << 16),          xp[0], sum);
    sum = fmaf(__uint_as_float(wv.x & 0xFFFF0000u),  xp[1], sum);
    sum = fmaf(__uint_as_float(wv.y << 16),          xp[2], sum);
    sum = fmaf(__uint_as_float(wv.y & 0xFFFF0000u),  xp[3], sum);
    sum = fmaf(__uint_as_float(wv.z << 16),          xp[4], sum);
    sum = fmaf(__uint_as_float(wv.z & 0xFFFF0000u),  xp[5], sum);
    sum = fmaf(__uint_as_float(wv.w << 16),          xp[6], sum);
    sum = fmaf(__uint_as_float(wv.w & 0xFFFF0000u),  xp[7], sum);
    return sum;
}

// Helper: dot 8 BF16s (uint4) with 8 signed int8s (int2), returning unscaled sum (caller multiplies once by dx!)
static __device__ __forceinline__ float fhc_dot_bf16x8_i8x8(const uint4 wv, const int2 q8) {
    const int q0 = q8.x;
    const int q1 = q8.y;
    float sum = 0.0f;
    sum = fmaf(__uint_as_float(wv.x << 16),          (float)(int8_t)(q0 & 0xFF),         sum);
    sum = fmaf(__uint_as_float(wv.x & 0xFFFF0000u),  (float)(int8_t)((q0 >> 8) & 0xFF), sum);
    sum = fmaf(__uint_as_float(wv.y << 16),          (float)(int8_t)((q0 >> 16) & 0xFF),sum);
    sum = fmaf(__uint_as_float(wv.y & 0xFFFF0000u),  (float)(int8_t)(q0 >> 24),         sum);
    sum = fmaf(__uint_as_float(wv.z << 16),          (float)(int8_t)(q1 & 0xFF),         sum);
    sum = fmaf(__uint_as_float(wv.z & 0xFFFF0000u),  (float)(int8_t)((q1 >> 8) & 0xFF), sum);
    sum = fmaf(__uint_as_float(wv.w << 16),          (float)(int8_t)((q1 >> 16) & 0xFF),sum);
    sum = fmaf(__uint_as_float(wv.w & 0xFFFF0000u),  (float)(int8_t)(q1 >> 24),         sum);
    return sum;
}

// Fast RDNA 3.5 BF16 cold MoE gate+up+SwiGLU (M <= 8, K==2048 or K<=2560 & K%256==0, inter%16==0):
// - ONE single __syncthreads() in the entire kernel! Stages all cnt x nb_q8 Q8_1 blocks in 18 KB LDS.
// - 4 rows/warp (16 rows/CTA, grid=(inter/16, max_u)) -> 16x LDS activation reuse!
// - Double-buffered 128-bit uint4 weight loads + factored dx * dot(bf16x8, int8x8)!
__global__ void k_moe_gate_up_grouped_bf16_vec(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
    const MoeGroupMeta* __restrict__ gm,
    float* __restrict__ h_out,
    int top_k, int inter, int K
) {
    const int u = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = wid * 32 + lane;

    __shared__ int s_n_unique, s_exp_id, s_cnt;
    __shared__ uint8_t s_toks[8];
    __shared__ uint8_t s_slots[8];
    __shared__ FcBlockQ8_1 s_qx[8][80]; // supports up to K=2560 (80 blocks * 36 B * 8 = 23 KB LDS)

    if (tid == 0) {
        s_n_unique = gm->n_unique;
        if (u < s_n_unique) {
            s_exp_id = gm->exp_id[u];
            s_cnt    = (int)gm->count[u];
        } else {
            s_exp_id = -1;
            s_cnt    = 0;
        }
    }
    __syncthreads();
    if (u >= s_n_unique || s_exp_id < 0 || s_cnt <= 0) return;
    const int exp_id = s_exp_id;
    const int cnt    = s_cnt;
    if (tid < cnt) {
        s_toks[tid]  = gm->toks[u][tid];
        s_slots[tid] = gm->slots[u][tid];
    }
    __syncthreads();

    const int nb_q8 = K >> 5;
    // Cooperatively load ALL cnt x nb_q8 Q8_1 blocks ONCE into LDS (36 B = 9 int32s per block)
    const int n_i32 = nb_q8 * 9;
    for (int c = 0; c < cnt; ++c) {
        const int* src = (const int*)(qx + (size_t)s_toks[c] * nb_q8);
        int* dst = (int*)s_qx[c];
        for (int k = tid; k < n_i32; k += 128) dst[k] = src[k];
    }
    __syncthreads(); // LAST BARRIER IN THE ENTIRE KERNEL!

    const int j0 = blockIdx.x * 16 + wid * 4;
    if (j0 >= inter) return;

    const size_t base_r0 = (size_t)exp_id * inter + j0;
    const uint8_t* wg0 = W_gate + base_r0 * gate_row_bytes;
    const uint8_t* wg1 = wg0 + gate_row_bytes;
    const uint8_t* wg2 = wg1 + gate_row_bytes;
    const uint8_t* wg3 = wg2 + gate_row_bytes;
    const uint8_t* wu0 = W_up + base_r0 * up_row_bytes;
    const uint8_t* wu1 = wu0 + up_row_bytes;
    const uint8_t* wu2 = wu1 + up_row_bytes;
    const uint8_t* wu3 = wu2 + up_row_bytes;

    const int blk_in_tile = lane >> 2;      // 0..7
    const int sub_off     = (lane & 3) * 8; // 0, 8, 16, 24
    const size_t lane_boff = (size_t)lane * 16;

    if (cnt == 1) {
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        for (int b0 = 0; b0 < nb_q8; b0 += 8) {
            const size_t boff = (size_t)b0 * 64 + lane_boff;
            const uint4 g0 = *(const uint4*)(wg0 + boff);
            const uint4 g1 = *(const uint4*)(wg1 + boff);
            const uint4 g2 = *(const uint4*)(wg2 + boff);
            const uint4 g3 = *(const uint4*)(wg3 + boff);
            const uint4 u0 = *(const uint4*)(wu0 + boff);
            const uint4 u1 = *(const uint4*)(wu1 + boff);
            const uint4 u2 = *(const uint4*)(wu2 + boff);
            const uint4 u3 = *(const uint4*)(wu3 + boff);
            const FcBlockQ8_1& xb = s_qx[0][b0 + blk_in_tile];
            const float dx = __low2float(xb.ds);
            const int2 q8 = *(const int2*)(&xb.qs[sub_off]);
            ag0 = fmaf(dx, fhc_dot_bf16x8_i8x8(g0, q8), ag0);
            ag1 = fmaf(dx, fhc_dot_bf16x8_i8x8(g1, q8), ag1);
            ag2 = fmaf(dx, fhc_dot_bf16x8_i8x8(g2, q8), ag2);
            ag3 = fmaf(dx, fhc_dot_bf16x8_i8x8(g3, q8), ag3);
            au0 = fmaf(dx, fhc_dot_bf16x8_i8x8(u0, q8), au0);
            au1 = fmaf(dx, fhc_dot_bf16x8_i8x8(u1, q8), au1);
            au2 = fmaf(dx, fhc_dot_bf16x8_i8x8(u2, q8), au2);
            au3 = fmaf(dx, fhc_dot_bf16x8_i8x8(u3, q8), au3);
        }
        ag0 = fc_warp_sum(ag0); au0 = fc_warp_sum(au0);
        ag1 = fc_warp_sum(ag1); au1 = fc_warp_sum(au1);
        ag2 = fc_warp_sum(ag2); au2 = fc_warp_sum(au2);
        ag3 = fc_warp_sum(ag3); au3 = fc_warp_sum(au3);
        if (lane == 0) {
            float* dst = h_out + ((size_t)s_toks[0] * top_k + (int)s_slots[0]) * inter + j0;
            dst[0] = fc_silu(ag0) * au0;
            dst[1] = fc_silu(ag1) * au1;
            dst[2] = fc_silu(ag2) * au2;
            dst[3] = fc_silu(ag3) * au3;
        }
        return;
    }

    // General cnt = 2..8: 2 rows per pass (2 passes for 4 rows) -> 0 VGPR spills in LLVM 24
    // while keeping cnt==1 4-row path and static LDS 100% intact!
    for (int pass = 0; pass < 2; ++pass) {
        const uint8_t* pwg0 = (pass == 0) ? wg0 : wg2;
        const uint8_t* pwg1 = (pass == 0) ? wg1 : wg3;
        const uint8_t* pwu0 = (pass == 0) ? wu0 : wu2;
        const uint8_t* pwu1 = (pass == 0) ? wu1 : wu3;
        float ag0[8], au0[8], ag1[8], au1[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            ag0[c] = 0.0f; au0[c] = 0.0f; ag1[c] = 0.0f; au1[c] = 0.0f;
        }
        for (int b0 = 0; b0 < nb_q8; b0 += 8) {
            const size_t boff = (size_t)b0 * 64 + lane_boff;
            const uint4 g0 = *(const uint4*)(pwg0 + boff);
            const uint4 g1 = *(const uint4*)(pwg1 + boff);
            const uint4 u0 = *(const uint4*)(pwu0 + boff);
            const uint4 u1 = *(const uint4*)(pwu1 + boff);
            for (int c = 0; c < cnt; ++c) {
                const FcBlockQ8_1& xb = s_qx[c][b0 + blk_in_tile];
                const float dx = __low2float(xb.ds);
                const int2 q8 = *(const int2*)(&xb.qs[sub_off]);
                ag0[c] = fmaf(dx, fhc_dot_bf16x8_i8x8(g0, q8), ag0[c]);
                ag1[c] = fmaf(dx, fhc_dot_bf16x8_i8x8(g1, q8), ag1[c]);
                au0[c] = fmaf(dx, fhc_dot_bf16x8_i8x8(u0, q8), au0[c]);
                au1[c] = fmaf(dx, fhc_dot_bf16x8_i8x8(u1, q8), au1[c]);
            }
        }
        const int r_off = pass * 2;
        for (int c = 0; c < cnt; ++c) {
            const float g0v = fc_warp_sum(ag0[c]), u0v = fc_warp_sum(au0[c]);
            const float g1v = fc_warp_sum(ag1[c]), u1v = fc_warp_sum(au1[c]);
            if (lane == 0) {
                float* dst = h_out + ((size_t)s_toks[c] * top_k + (int)s_slots[c]) * inter + j0 + r_off;
                dst[0] = fc_silu(g0v) * u0v;
                dst[1] = fc_silu(g1v) * u1v;
            }
        }
    }
}

// Non-temporal 128-bit streaming load (keeps Radeon 8060S L1/L2/MALL hot for activations while streaming 6 MiB cold experts!)
static __device__ __forceinline__ uint4 fhc_ld16_nt(const uint8_t* ptr) {
    uint4 r;
    const uint32_t* p = (const uint32_t*)ptr;
    r.x = __builtin_nontemporal_load(p + 0);
    r.y = __builtin_nontemporal_load(p + 1);
    r.z = __builtin_nontemporal_load(p + 2);
    r.w = __builtin_nontemporal_load(p + 3);
    return r;
}

static __device__ __forceinline__ float fhc_fdot2_bf16_u32(uint32_t a, uint32_t b, float c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx1200__) || defined(__gfx1201__)
    typedef __bf16 bf16x2_t __attribute__((ext_vector_type(2)));
    bf16x2_t va, vb;
    __builtin_memcpy(&va, &a, 4);
    __builtin_memcpy(&vb, &b, 4);
    return __builtin_amdgcn_fdot2_f32_bf16(va, vb, c, false);
#else
    c = fmaf(__uint_as_float(a << 16),         __uint_as_float(b << 16),         c);
    c = fmaf(__uint_as_float(a & 0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u), c);
    return c;
#endif
}

static __device__ __forceinline__ float fhc_fdot8_bf16(uint4 w, uint4 x, float acc) {
    acc = fhc_fdot2_bf16_u32(w.x, x.x, acc);
    acc = fhc_fdot2_bf16_u32(w.y, x.y, acc);
    acc = fhc_fdot2_bf16_u32(w.z, x.z, acc);
    acc = fhc_fdot2_bf16_u32(w.w, x.w, acc);
    return acc;
}

// 238 GB/s RDNA 3.5 BF16 cold MoE gate+up+SwiGLU (M <= 8, K == 2048, inter%2 == 0):
// - Split-K=2 (2 warps/row, 2 rows/CTA, grid=(max_u, inter/2) swapped for 16-channel LPDDR5X spread!)
// - ZERO activation LDS (reads pre-staged L1/L2-resident x_bf16[M, 2048] directly!) + only 128 B LDS for K-half combine
// - Sequential 4-uint4 nontemporal burst on W_gate then W_up (zero DRAM row-buffer ping-pong!) + hardware v_dot2_f32_bf16!
static __device__ __forceinline__ float fhc_dot_bf16x8_f4(const uint4 wv, const float4 a, const float4 b, float acc) {
    acc = fmaf(__uint_as_float(wv.x << 16),         a.x, acc);
    acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), a.y, acc);
    acc = fmaf(__uint_as_float(wv.y << 16),         a.z, acc);
    acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), a.w, acc);
    acc = fmaf(__uint_as_float(wv.z << 16),         b.x, acc);
    acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), b.y, acc);
    acc = fmaf(__uint_as_float(wv.w << 16),         b.z, acc);
    acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), b.w, acc);
    return acc;
}

__global__ void k_moe_gate_up_grouped_bf16_splitk2(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const float4* __restrict__ x_f32_4, // [M][512] float4s = exact FP32 activations (L1/L2 cached!)
    const MoeGroupMeta* __restrict__ gm,
    float* __restrict__ h_out,
    int top_k, int inter
) {
    const int u    = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const int wid  = threadIdx.y; // 0..3 (2 rows x 2 K-halves)
    if (u >= gm->n_unique) return;
    const int exp_id = gm->exp_id[u];
    const int cnt    = (int)gm->count[u];
    if (exp_id < 0 || cnt <= 0) return;

    const int row_in_cta = wid >> 1; // 0..1
    const int khalf      = wid & 1;  // 0..1
    const int j = blockIdx.y * 2 + row_in_cta;
    if (j >= inter) return;

    const size_t kh_boff = (size_t)khalf * 2048 + (size_t)lane * 16;
    const uint8_t* wg = W_gate + ((size_t)exp_id * inter + j) * gate_row_bytes + kh_boff;
    const uint8_t* wu = W_up   + ((size_t)exp_id * inter + j) * up_row_bytes   + kh_boff;
    // Each 256-elem chunk = 64 float4s; lane handles 8 elems = float4 at [lane*2] and [lane*2+1]
    const int x4_base = khalf * 256 + lane * 2;

    __shared__ float s_part_g[2][8];
    __shared__ float s_part_u[2][8];

    float ag[8], au[8];
    // Phase 1: 4 x 128-bit contiguous nontemporal burst on W_gate half-row (2 KB)
    {
        const uint4 g0 = fhc_ld16_nt(wg + 0 * 512);
        const uint4 g1 = fhc_ld16_nt(wg + 1 * 512);
        const uint4 g2 = fhc_ld16_nt(wg + 2 * 512);
        const uint4 g3 = fhc_ld16_nt(wg + 3 * 512);
        for (int c = 0; c < cnt; ++c) {
            const float4* xc = x_f32_4 + (size_t)gm->toks[u][c] * 512 + x4_base;
            float s = 0.0f;
            s = fhc_dot_bf16x8_f4(g0, xc[0 * 64], xc[0 * 64 + 1], s);
            s = fhc_dot_bf16x8_f4(g1, xc[1 * 64], xc[1 * 64 + 1], s);
            s = fhc_dot_bf16x8_f4(g2, xc[2 * 64], xc[2 * 64 + 1], s);
            s = fhc_dot_bf16x8_f4(g3, xc[3 * 64], xc[3 * 64 + 1], s);
            ag[c] = fc_warp_sum(s);
            if (lane == 0 && khalf == 1) s_part_g[row_in_cta][c] = ag[c];
        }
    }
    // Phase 2: 4 x 128-bit contiguous nontemporal burst on W_up half-row (2 KB)
    {
        const uint4 u0 = fhc_ld16_nt(wu + 0 * 512);
        const uint4 u1 = fhc_ld16_nt(wu + 1 * 512);
        const uint4 u2 = fhc_ld16_nt(wu + 2 * 512);
        const uint4 u3 = fhc_ld16_nt(wu + 3 * 512);
        for (int c = 0; c < cnt; ++c) {
            const float4* xc = x_f32_4 + (size_t)gm->toks[u][c] * 512 + x4_base;
            float s = 0.0f;
            s = fhc_dot_bf16x8_f4(u0, xc[0 * 64], xc[0 * 64 + 1], s);
            s = fhc_dot_bf16x8_f4(u1, xc[1 * 64], xc[1 * 64 + 1], s);
            s = fhc_dot_bf16x8_f4(u2, xc[2 * 64], xc[2 * 64 + 1], s);
            s = fhc_dot_bf16x8_f4(u3, xc[3 * 64], xc[3 * 64 + 1], s);
            au[c] = fc_warp_sum(s);
            if (lane == 0 && khalf == 1) s_part_u[row_in_cta][c] = au[c];
        }
    }
    __syncthreads();
    if (lane == 0 && khalf == 0) {
        for (int c = 0; c < cnt; ++c) {
            const float gv = ag[c] + s_part_g[row_in_cta][c];
            const float uv = au[c] + s_part_u[row_in_cta][c];
            h_out[((size_t)gm->toks[u][c] * top_k + (int)gm->slots[u][c]) * inter + j] = fc_silu(gv) * uv;
        }
    }
}

// 239 GB/s RDNA 3.5 BF16 cold MoE down projection (M <= 8, inter == 512, N%16 == 0):
// - ZERO LDS + ZERO barriers (reads L1/L2-resident exact FP32 h_in directly via float4!)
// - 4 rows/warp (16 rows/CTA, grid=(N/16, max_u)), 8 x 128-bit nontemporal weight loads up front!
__global__ void k_moe_down_grouped_512_bf16_vec(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const float* __restrict__ h_in,
    const float* __restrict__ cold_wts,
    const MoeGroupMeta* __restrict__ gm,
    float* __restrict__ tmp_out,
    int top_k, int N
) {
    const int u = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    if (u >= gm->n_unique) return;
    const int exp_id = gm->exp_id[u];
    const int cnt    = (int)gm->count[u];
    if (exp_id < 0 || cnt <= 0) return;

    const int j0 = blockIdx.x * 16 + wid * 4;
    if (j0 >= N) return;
    const uint8_t* w0 = W_down + ((size_t)exp_id * N + j0) * down_row_bytes;
    const uint8_t* w1 = w0 + down_row_bytes;
    const uint8_t* w2 = w1 + down_row_bytes;
    const uint8_t* w3 = w2 + down_row_bytes;
    const size_t lo_off = (size_t)lane * 16;
    const size_t hi_off = 512 + lo_off;

    // Issue all 8 128-bit nontemporal weight loads (4 rows x 2 halves = 4 KB/warp) up front!
    const uint4 r0_lo = fhc_ld16_nt(w0 + lo_off);
    const uint4 r0_hi = fhc_ld16_nt(w0 + hi_off);
    const uint4 r1_lo = fhc_ld16_nt(w1 + lo_off);
    const uint4 r1_hi = fhc_ld16_nt(w1 + hi_off);
    const uint4 r2_lo = fhc_ld16_nt(w2 + lo_off);
    const uint4 r2_hi = fhc_ld16_nt(w2 + hi_off);
    const uint4 r3_lo = fhc_ld16_nt(w3 + lo_off);
    const uint4 r3_hi = fhc_ld16_nt(w3 + hi_off);

    for (int c = 0; c < cnt; ++c) {
        const int flat = (int)gm->toks[u][c] * top_k + (int)gm->slots[u][c];
        const float* hc = h_in + (size_t)flat * 512;
        const float4 x0a = *(const float4*)(hc + lane * 8 + 0);
        const float4 x0b = *(const float4*)(hc + lane * 8 + 4);
        const float4 x1a = *(const float4*)(hc + 256 + lane * 8 + 0);
        const float4 x1b = *(const float4*)(hc + 256 + lane * 8 + 4);
        float hp0[8] = { x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w };
        float hp1[8] = { x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w };
        float a0 = fc_warp_sum(fhc_dot_bf16x8(r0_lo, hp0) + fhc_dot_bf16x8(r0_hi, hp1));
        float a1 = fc_warp_sum(fhc_dot_bf16x8(r1_lo, hp0) + fhc_dot_bf16x8(r1_hi, hp1));
        float a2 = fc_warp_sum(fhc_dot_bf16x8(r2_lo, hp0) + fhc_dot_bf16x8(r2_hi, hp1));
        float a3 = fc_warp_sum(fhc_dot_bf16x8(r3_lo, hp0) + fhc_dot_bf16x8(r3_hi, hp1));
        if (lane == 0) {
            const float w = cold_wts[flat];
            float* dst = tmp_out + (size_t)flat * N + j0;
            dst[0] = w * a0;
            dst[1] = w * a1;
            dst[2] = w * a2;
            dst[3] = w * a3;
        }
    }
}

// Fast vectorized RDNA 3.5 BF16 prefill gate+up+SwiGLU (M = 9..256, K%256==0, inter%8==0)
__global__ void k_pf_moe_gu_bf16_vec(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ h_sorted,
    int inter, int K
) {
    const int e = blockIdx.y;
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = wid * 32 + lane;
    const int j0   = (blockIdx.x * 4 + wid) * 2;
    const int off  = exp_off[e];
    const int nb_q8 = K >> 5;
    const size_t base_r0 = (size_t)e * inter + j0;
    const uint8_t* wg0 = W_gate + base_r0 * gate_row_bytes;
    const uint8_t* wu0 = W_up   + base_r0 * up_row_bytes;
    const uint8_t* wg1 = wg0 + gate_row_bytes;
    const uint8_t* wu1 = wu0 + up_row_bytes;
    const bool valid = (j0 < inter);

    __shared__ int s_toks[8];
    __shared__ float s_x[8][288];

    for (int p0 = 0; p0 < cnt; p0 += 8) {
        const int n_t = (cnt - p0 < 8) ? (cnt - p0) : 8;
        if (tid < n_t) s_toks[tid] = sorted_tok[off + p0 + tid];
        __syncthreads();

        float ag0[8], au0[8], ag1[8], au1[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) { ag0[c] = 0.0f; au0[c] = 0.0f; ag1[c] = 0.0f; au1[c] = 0.0f; }

        const int total_elems = n_t * 256;
        for (int b0 = 0; b0 < nb_q8; b0 += 8) {
            for (int idx = tid; idx < total_elems; idx += 128) {
                const int c = idx >> 8;
                const int o = idx & 255;
                const FcBlockQ8_1& xb = qx[(size_t)s_toks[c] * nb_q8 + b0 + (o >> 5)];
                s_x[c][(o >> 3) * 9 + (o & 7)] = __low2float(xb.ds) * (float)xb.qs[o & 31];
            }
            __syncthreads();
            if (valid) {
                const size_t boff = (size_t)b0 * 64 + (size_t)lane * 16;
                const uint4 g0 = *(const uint4*)(wg0 + boff);
                const uint4 u0 = *(const uint4*)(wu0 + boff);
                const uint4 g1 = *(const uint4*)(wg1 + boff);
                const uint4 u1 = *(const uint4*)(wu1 + boff);
                for (int c = 0; c < n_t; ++c) {
                    const float* xp = &s_x[c][lane * 9];
                    ag0[c] += fhc_dot_bf16x8(g0, xp);
                    au0[c] += fhc_dot_bf16x8(u0, xp);
                    ag1[c] += fhc_dot_bf16x8(g1, xp);
                    au1[c] += fhc_dot_bf16x8(u1, xp);
                }
            }
            __syncthreads();
        }
        if (valid) {
            for (int c = 0; c < n_t; ++c) {
                const float g0v = fc_warp_sum(ag0[c]);
                const float u0v = fc_warp_sum(au0[c]);
                const float g1v = fc_warp_sum(ag1[c]);
                const float u1v = fc_warp_sum(au1[c]);
                if (lane == 0) {
                    float* dst = h_sorted + (size_t)(off + p0 + c) * inter + j0;
                    dst[0] = fc_silu(g0v) * u0v;
                    dst[1] = fc_silu(g1v) * u1v;
                }
            }
        }
    }
}

// 235 GB/s Single-Read 0-LDS BF16 Prefill Gate+Up+SwiGLU (M = 9..256, K == 2048, inter%2 == 0):
// - Reads W_gate and W_up EXACTLY ONCE per expert row regardless of cnt (1..256 tokens)!
// - Split-K=2 (2 rows x 2 K-halves per CTA, swapped grid=(512, inter/2) for 16-channel LPDDR5X spread)
// - ZERO activation LDS (128 B LDS total for K-half combine); reads exact FP32 x_f32_4 from L2/MALL!
__global__ void k_pf_moe_gu_bf16_splitk2(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const float4* __restrict__ x_f32_4, // [M][512] float4s = exact FP32 activations in L2/MALL
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ h_sorted,
    int inter
) {
    const int e = blockIdx.x;
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int lane = threadIdx.x; // 0..31
    const int wid  = threadIdx.y; // 0..3
    const int row_in_cta = wid >> 1; // 0..1
    const int khalf      = wid & 1;  // 0..1
    const int j = blockIdx.y * 2 + row_in_cta;
    if (j >= inter) return;

    const int off = exp_off[e];
    const size_t kh_boff = (size_t)khalf * 2048 + (size_t)lane * 16;
    const uint8_t* wg = W_gate + ((size_t)e * inter + j) * gate_row_bytes + kh_boff;
    const uint8_t* wu = W_up   + ((size_t)e * inter + j) * up_row_bytes   + kh_boff;
    const int x4_base = khalf * 256 + lane * 2;

    // Load W_gate and W_up half-rows ONCE into registers for ALL cnt tokens! (32 VGPRs total)
    const uint4 g0 = fhc_ld16_nt(wg + 0 * 512);
    const uint4 g1 = fhc_ld16_nt(wg + 1 * 512);
    const uint4 g2 = fhc_ld16_nt(wg + 2 * 512);
    const uint4 g3 = fhc_ld16_nt(wg + 3 * 512);
    const uint4 u0 = fhc_ld16_nt(wu + 0 * 512);
    const uint4 u1 = fhc_ld16_nt(wu + 1 * 512);
    const uint4 u2 = fhc_ld16_nt(wu + 2 * 512);
    const uint4 u3 = fhc_ld16_nt(wu + 3 * 512);

    __shared__ float s_part_g[2][8];
    __shared__ float s_part_u[2][8];

    for (int p0 = 0; p0 < cnt; p0 += 8) {
        const int n_t = (cnt - p0 < 8) ? (cnt - p0) : 8;
        float ag[8], au[8];
        for (int c = 0; c < n_t; ++c) {
            const int tok = sorted_tok[off + p0 + c];
            const float4* xc = x_f32_4 + (size_t)tok * 512 + x4_base;
            const float4 x0a = xc[0 * 64], x0b = xc[0 * 64 + 1];
            const float4 x1a = xc[1 * 64], x1b = xc[1 * 64 + 1];
            const float4 x2a = xc[2 * 64], x2b = xc[2 * 64 + 1];
            const float4 x3a = xc[3 * 64], x3b = xc[3 * 64 + 1];
            float gs = 0.0f, us = 0.0f;
            gs = fhc_dot_bf16x8_f4(g0, x0a, x0b, gs);
            gs = fhc_dot_bf16x8_f4(g1, x1a, x1b, gs);
            gs = fhc_dot_bf16x8_f4(g2, x2a, x2b, gs);
            gs = fhc_dot_bf16x8_f4(g3, x3a, x3b, gs);
            us = fhc_dot_bf16x8_f4(u0, x0a, x0b, us);
            us = fhc_dot_bf16x8_f4(u1, x1a, x1b, us);
            us = fhc_dot_bf16x8_f4(u2, x2a, x2b, us);
            us = fhc_dot_bf16x8_f4(u3, x3a, x3b, us);
            ag[c] = fc_warp_sum(gs);
            au[c] = fc_warp_sum(us);
            if (lane == 0 && khalf == 1) {
                s_part_g[row_in_cta][c] = ag[c];
                s_part_u[row_in_cta][c] = au[c];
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

// 235 GB/s 0-LDS BF16 prefill down projection (M = 9..256, inter == 512, N%16 == 0):
// - ZERO LDS + ZERO barriers! Reads W_down ONCE (nontemp) and exact FP32 h_sorted directly from L2/MALL!
__global__ void k_pf_moe_dn_512_bf16_vec(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const float* __restrict__ h_sorted,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    float* __restrict__ out_hip,
    int N
) {
    const int e = blockIdx.y;
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int j0   = blockIdx.x * 16 + wid * 4;
    if (j0 >= N) return;
    const int off  = exp_off[e];

    const uint8_t* w0 = W_down + ((size_t)e * N + j0) * down_row_bytes;
    const uint8_t* w1 = w0 + down_row_bytes;
    const uint8_t* w2 = w1 + down_row_bytes;
    const uint8_t* w3 = w2 + down_row_bytes;
    const size_t lo_off = (size_t)lane * 16;
    const size_t hi_off = 512 + lo_off;

    // Read 4 rows of W_down ONCE (nontemporal) for ALL cnt tokens of expert e!
    const uint4 r0_lo = fhc_ld16_nt(w0 + lo_off);
    const uint4 r0_hi = fhc_ld16_nt(w0 + hi_off);
    const uint4 r1_lo = fhc_ld16_nt(w1 + lo_off);
    const uint4 r1_hi = fhc_ld16_nt(w1 + hi_off);
    const uint4 r2_lo = fhc_ld16_nt(w2 + lo_off);
    const uint4 r2_hi = fhc_ld16_nt(w2 + hi_off);
    const uint4 r3_lo = fhc_ld16_nt(w3 + lo_off);
    const uint4 r3_hi = fhc_ld16_nt(w3 + hi_off);

    for (int p = 0; p < cnt; ++p) {
        const float* hc = h_sorted + (size_t)(off + p) * 512;
        const float4 x0a = *(const float4*)(hc + lane * 8 + 0);
        const float4 x0b = *(const float4*)(hc + lane * 8 + 4);
        const float4 x1a = *(const float4*)(hc + 256 + lane * 8 + 0);
        const float4 x1b = *(const float4*)(hc + 256 + lane * 8 + 4);
        float a0 = fc_warp_sum(fhc_dot_bf16x8_f4(r0_lo, x0a, x0b, 0.0f) + fhc_dot_bf16x8_f4(r0_hi, x1a, x1b, 0.0f));
        float a1 = fc_warp_sum(fhc_dot_bf16x8_f4(r1_lo, x0a, x0b, 0.0f) + fhc_dot_bf16x8_f4(r1_hi, x1a, x1b, 0.0f));
        float a2 = fc_warp_sum(fhc_dot_bf16x8_f4(r2_lo, x0a, x0b, 0.0f) + fhc_dot_bf16x8_f4(r2_hi, x1a, x1b, 0.0f));
        float a3 = fc_warp_sum(fhc_dot_bf16x8_f4(r3_lo, x0a, x0b, 0.0f) + fhc_dot_bf16x8_f4(r3_hi, x1a, x1b, 0.0f));
        if (lane == 0) {
            const int tok = sorted_tok[off + p];
            const float w = sorted_wt[off + p];
            float* dst = out_hip + (size_t)tok * N + j0;
            atomicAdd(&dst[0], w * a0);
            atomicAdd(&dst[1], w * a1);
            atomicAdd(&dst[2], w * a2);
            atomicAdd(&dst[3], w * a3);
        }
    }
}

// Grouped BF16 cold MoE gate+up+SwiGLU for M <= 8 (reads BF16 rows ONCE across up to 8 tokens, 64B coalesced!)
__global__ void k_moe_gate_up_grouped_bf16(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
    const MoeGroupMeta* __restrict__ gm,
    float* __restrict__ h_out,
    int top_k, int inter, int K
) {
    const int u = blockIdx.y;
    const int j = blockIdx.x * blockDim.y + threadIdx.y;

    __shared__ int s_n_unique;
    __shared__ int s_exp_id;
    __shared__ int s_cnt;
    __shared__ uint8_t s_toks[8];
    __shared__ uint8_t s_slots[8];

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        s_n_unique = gm->n_unique;
        if (u < s_n_unique) {
            s_exp_id = gm->exp_id[u];
            s_cnt    = (int)gm->count[u];
        } else {
            s_exp_id = -1;
            s_cnt    = 0;
        }
    }
    __syncthreads();
    if (u >= s_n_unique || s_exp_id < 0 || s_cnt <= 0) return;
    if (threadIdx.y == 0 && threadIdx.x < s_cnt) {
        s_toks[threadIdx.x]  = gm->toks[u][threadIdx.x];
        s_slots[threadIdx.x] = gm->slots[u][threadIdx.x];
    }
    __syncthreads();
    if (j >= inter) return;

    const int lane = threadIdx.x;
    const int exp_id = s_exp_id;
    const int cnt = s_cnt;
    const int nb_q8 = K >> 5;
    const size_t exp_row_idx = (size_t)exp_id * inter + j;
    const uint16_t* wg = (const uint16_t*)(W_gate + exp_row_idx * gate_row_bytes);
    const uint16_t* wu = (const uint16_t*)(W_up   + exp_row_idx * up_row_bytes);

    float acc_g[8], acc_u[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }

    for (int b = 0; b < nb_q8; ++b) {
        const int idx = (b << 5) + lane;
        const float gv = __uint_as_float((uint32_t)wg[idx] << 16);
        const float uv = __uint_as_float((uint32_t)wu[idx] << 16);
        for (int c = 0; c < cnt; ++c) {
            const FcBlockQ8_1& xb = qx[(size_t)s_toks[c] * nb_q8 + b];
            const float xv = __low2float(xb.ds) * (float)xb.qs[lane];
            acc_g[c] = fmaf(gv, xv, acc_g[c]);
            acc_u[c] = fmaf(uv, xv, acc_u[c]);
        }
    }

    for (int c = 0; c < cnt; ++c) {
        const float g = fc_warp_sum(acc_g[c]);
        const float u_v = fc_warp_sum(acc_u[c]);
        if (lane == 0) {
            const int tok = (int)s_toks[c];
            const int slot = (int)s_slots[c];
            h_out[((size_t)tok * top_k + slot) * inter + j] = fc_silu(g) * u_v;
        }
    }
}

// Grouped BF16 cold MoE down projection for M <= 8 (reads exact FP32 moe_h directly, 0 Q8_1 loss!)
__global__ void k_moe_down_grouped_bf16(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const float* __restrict__ h_in,
    const float* __restrict__ cold_wts,
    const MoeGroupMeta* __restrict__ gm,
    float* __restrict__ tmp_out,
    int top_k, int N, int inter
) {
    const int u = blockIdx.y;
    const int j = blockIdx.x * blockDim.y + threadIdx.y;

    __shared__ int s_n_unique;
    __shared__ int s_exp_id;
    __shared__ int s_cnt;
    __shared__ uint8_t s_toks[8];
    __shared__ uint8_t s_slots[8];
    __shared__ float s_wts[8];

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        s_n_unique = gm->n_unique;
        if (u < s_n_unique) {
            s_exp_id = gm->exp_id[u];
            s_cnt    = (int)gm->count[u];
        } else {
            s_exp_id = -1;
            s_cnt    = 0;
        }
    }
    __syncthreads();
    if (u >= s_n_unique || s_exp_id < 0 || s_cnt <= 0) return;
    if (threadIdx.y == 0 && threadIdx.x < s_cnt) {
        uint8_t t = gm->toks[u][threadIdx.x];
        uint8_t sl = gm->slots[u][threadIdx.x];
        s_toks[threadIdx.x]  = t;
        s_slots[threadIdx.x] = sl;
        s_wts[threadIdx.x]   = cold_wts[(size_t)t * top_k + sl];
    }
    __syncthreads();
    if (j >= N) return;

    const int lane = threadIdx.x;
    const int cnt = s_cnt;
    const size_t row_idx = (size_t)s_exp_id * N + j;
    const uint16_t* wd = (const uint16_t*)(W_down + row_idx * down_row_bytes);

    float acc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = 0.0f;

    for (int k = lane; k < inter; k += 32) {
        const float wv = __uint_as_float((uint32_t)wd[k] << 16);
        for (int c = 0; c < cnt; ++c) {
            const size_t pair_idx = (size_t)s_toks[c] * top_k + s_slots[c];
            acc[c] = fmaf(wv, h_in[pair_idx * inter + k], acc[c]);
        }
    }

    for (int c = 0; c < cnt; ++c) {
        const float v = fc_warp_sum(acc[c]);
        if (lane == 0) {
            const size_t pair_idx = (size_t)s_toks[c] * top_k + s_slots[c];
            tmp_out[pair_idx * N + j] = s_wts[c] * v;
        }
    }
}

// CSR-grouped BF16 cold MoE gate+up+SwiGLU for prefill (M = 9..256), tiled TM=8 tokens/weight-read!
__global__ void k_pf_moe_gu_bf16(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ h_sorted,
    int inter, int K
) {
    const int e = blockIdx.y;
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;
    const int j = blockIdx.x * blockDim.y + threadIdx.y;
    if (j >= inter) return;

    const int lane = threadIdx.x;
    const int off = exp_off[e];
    const int nb_q8 = K >> 5;
    const size_t exp_row_idx = (size_t)e * inter + j;
    const uint16_t* wg = (const uint16_t*)(W_gate + exp_row_idx * gate_row_bytes);
    const uint16_t* wu = (const uint16_t*)(W_up   + exp_row_idx * up_row_bytes);

    for (int p0 = 0; p0 < cnt; p0 += 8) {
        const int n_t = (cnt - p0 < 8) ? (cnt - p0) : 8;
        int toks[8];
        float acc_g[8], acc_u[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            toks[c] = (c < n_t) ? sorted_tok[off + p0 + c] : 0;
            acc_g[c] = 0.0f;
            acc_u[c] = 0.0f;
        }
        for (int b = 0; b < nb_q8; ++b) {
            const int idx = (b << 5) + lane;
            const float gv = __uint_as_float((uint32_t)wg[idx] << 16);
            const float uv = __uint_as_float((uint32_t)wu[idx] << 16);
            for (int c = 0; c < n_t; ++c) {
                const FcBlockQ8_1& xb = qx[(size_t)toks[c] * nb_q8 + b];
                const float xv = __low2float(xb.ds) * (float)xb.qs[lane];
                acc_g[c] = fmaf(gv, xv, acc_g[c]);
                acc_u[c] = fmaf(uv, xv, acc_u[c]);
            }
        }
        for (int c = 0; c < n_t; ++c) {
            const float g = fc_warp_sum(acc_g[c]);
            const float u_v = fc_warp_sum(acc_u[c]);
            if (lane == 0) {
                h_sorted[(size_t)(off + p0 + c) * inter + j] = fc_silu(g) * u_v;
            }
        }
    }
}

// CSR-grouped BF16 cold MoE down projection for prefill (M = 9..256), reading exact FP32 h_sorted!
__global__ void k_pf_moe_dn_bf16(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const float* __restrict__ h_sorted,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_wt,
    float* __restrict__ out_hip,
    int N, int inter
) {
    const int e = blockIdx.y;
    const int cnt = exp_cnt[e];
    if (cnt <= 0) return;
    const int j = blockIdx.x * blockDim.y + threadIdx.y;
    if (j >= N) return;

    const int lane = threadIdx.x;
    const int off = exp_off[e];
    const size_t row_idx = (size_t)e * N + j;
    const uint16_t* wd = (const uint16_t*)(W_down + row_idx * down_row_bytes);

    for (int p0 = 0; p0 < cnt; p0 += 8) {
        const int n_t = (cnt - p0 < 8) ? (cnt - p0) : 8;
        float acc[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[c] = 0.0f;

        for (int k = lane; k < inter; k += 32) {
            const float wv = __uint_as_float((uint32_t)wd[k] << 16);
            for (int c = 0; c < n_t; ++c) {
                acc[c] = fmaf(wv, h_sorted[(size_t)(off + p0 + c) * inter + k], acc[c]);
            }
        }
        for (int c = 0; c < n_t; ++c) {
            const float v = fc_warp_sum(acc[c]);
            if (lane == 0) {
                const int tok = sorted_tok[off + p0 + c];
                const float wt = sorted_wt[off + p0 + c];
                atomicAdd(&out_hip[(size_t)tok * N + j], wt * v);
            }
        }
    }
}

// Decode stores results by router slot. Prefill groups rows by expert, so
// look up each slot's row before summing in the same fixed router order.
template <bool SORTED>
__global__ void k_reduce_cold_sum(
    const float* __restrict__ tmp_out,
    const int32_t* __restrict__ slots,
    float* __restrict__ out_cold,
    int top_k, int N
) {
    #pragma clang fp reassociate(off)
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (j >= N) return;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = tok * top_k + k;
        const int pos = slots[slot];
        if (pos >= 0) {
            const int row = SORTED ? pos : slot;
            sum += tmp_out[(size_t)row * N + j];
        }
    }
    out_cold[(size_t)tok * N + j] = sum;
}

// Prefill CSR builder (ignores cold_ids[i] < 0)
__global__ void k_pf_build_csr(
    const int32_t* __restrict__ expert_ids,
    const float*   __restrict__ expert_wts,
    int32_t* __restrict__ exp_cnt,
    int32_t* __restrict__ exp_off,
    int32_t* __restrict__ sorted_tok,
    float*   __restrict__ sorted_wt,
    int32_t* __restrict__ route_pos,
    int M, int top_k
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
            route_pos[i] = p;
        } else {
            route_pos[i] = -1;
        }
    }
}

__global__ void k_pf_quantize_q8_1(
    const float* __restrict__ x,
    const int32_t* __restrict__ exp_off,
    FcBlockQ8_1* __restrict__ out,
    int n_blocks_per_row
) {
    const int row = blockIdx.y;
    if (row >= exp_off[512]) return;
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= n_blocks_per_row) return;
    const int lane = threadIdx.x;

    const float v = x[((size_t)row * n_blocks_per_row + b) * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    int sum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);

    FcBlockQ8_1* dst = out + (size_t)row * n_blocks_per_row + b;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __halves2half2(__float2half(d), __float2half(d * (float)sum));
}

struct State {
    bool ready = false;
    int max_batch = 0;
    int embd = 0;
    int inter = 0;
    int top_k = 0;
    hipStream_t stream = nullptr;
    MoeGroupMeta* grp = nullptr;
    float* moe_h = nullptr;        // hidden rows, then weighted prefill rows after quantization
    FcBlockQ8_1* qh = nullptr;     // [max_batch * top_k + 16, inter/32]
    int16_t* xsum16 = nullptr;     // [64, 32]
    float* tmp_out = nullptr;      // [64, 2048]
    int32_t* exp_cnt = nullptr;    // [256]
    int32_t* exp_off = nullptr;    // [257]
    int32_t* sorted_tok = nullptr; // [max_batch * top_k + 16]
    float* sorted_wt = nullptr;    // [max_batch * top_k + 16]
    FcBlockQ8_1* qx_c = nullptr;   // cached VRAM copy of qx_hip [max_batch, embd/32]
    float* x_f32_c = nullptr;      // exact FP32 dequant of qx_hip [max_batch, embd] (L1/L2 resident for 0-LDS BF16!)
    int32_t* cids_c = nullptr;     // cold IDs for decode, slot -> CSR row for prefill
    float* cwts_c = nullptr;       // cached VRAM copy of cold_wts [max_batch * top_k]
    uint64_t* rx_seq_dev = nullptr; // monotonic device-side completion counter for zero-ioctl host spin-poll
};

__global__ void k_signal_rx_seq(uint64_t* __restrict__ rx_seq_host_mapped, uint64_t* __restrict__ rx_seq_dev) {
    if (threadIdx.x == 0) {
        const uint64_t next = (*rx_seq_dev) + 1ULL;
        *rx_seq_dev = next;
        __threadfence_system();
        *(volatile uint64_t*)rx_seq_host_mapped = next;
    }
}

struct ColdGraphKey {
    const void* W_gate;
    const void* W_up;
    const void* W_down;
    const void* qx_hip;
    const void* cold_ids_hip;
    const void* cold_wts_hip;
    void* out_hip;
    uint64_t* rx_seq_hip;
    int M, top_k, N, inter, K;
    bool operator==(const ColdGraphKey& o) const {
        return W_gate == o.W_gate && W_up == o.W_up && W_down == o.W_down &&
               qx_hip == o.qx_hip && cold_ids_hip == o.cold_ids_hip && cold_wts_hip == o.cold_wts_hip &&
               out_hip == o.out_hip && rx_seq_hip == o.rx_seq_hip &&
               M == o.M && top_k == o.top_k && N == o.N && inter == o.inter && K == o.K;
    }
};

struct ColdGraphEntry {
    ColdGraphKey key;
    hipGraphExec_t exec;
};

static constexpr int MAX_COLD_GRAPHS = 512;
static ColdGraphEntry g_cold_graphs[MAX_COLD_GRAPHS];
static int g_cold_graph_cnt = 0;

static void clear_cold_graphs() {
    for (int i = 0; i < g_cold_graph_cnt; ++i) {
        if (g_cold_graphs[i].exec) {
            (void)hipGraphExecDestroy(g_cold_graphs[i].exec);
            g_cold_graphs[i].exec = nullptr;
        }
    }
    g_cold_graph_cnt = 0;
}

static State g_st;
static int g_cold_dev = 0;

struct ScopedColdDev {
    int prev = 0;
    hipError_t err = hipSuccess;
    ScopedColdDev() {
        (void)hipGetDevice(&prev);
        if (prev != g_cold_dev) {
            err = hipSetDevice(g_cold_dev);
        }
    }
    ~ScopedColdDev() {
        if (prev != g_cold_dev) {
            (void)hipSetDevice(prev);
        }
    }
};

} // namespace fhc

extern "C" {

int fhc_release_scratch();

int fhc_set_device(int dev) {
    if (dev < 0) return (int)hipErrorInvalidDevice;
    if (fhc::g_cold_dev != dev) {
        (void)fhc_release_scratch();
        if (fhc::g_st.stream) {
            fhc::ScopedColdDev _g;
            (void)hipStreamSynchronize(fhc::g_st.stream);
            (void)hipStreamDestroy(fhc::g_st.stream);
            fhc::g_st.stream = nullptr;
        }
        fhc::g_cold_dev = dev;
    }
    return 0;
}

int fhc_get_device() {
    return fhc::g_cold_dev;
}

int fhc_init(int max_batch, int embd, int inter, int top_k) {
    fhc::ScopedColdDev _dev_guard;
    if (_dev_guard.err != hipSuccess) return (int)_dev_guard.err;
    if (fhc::g_st.ready && fhc::g_st.stream) {
        (void)hipStreamSynchronize(fhc::g_st.stream);
    }
    fhc::clear_cold_graphs();
    if (fhc::g_st.ready && fhc::g_st.max_batch >= max_batch && fhc::g_st.embd >= embd && fhc::g_st.inter >= inter && fhc::g_st.top_k >= top_k) {
        return (int)hipMemsetAsync(fhc::g_st.rx_seq_dev, 0, sizeof(uint64_t), fhc::g_st.stream);
    }
    (void)hipSetDeviceFlags(hipDeviceScheduleSpin);
    hipError_t e = hipSuccess;
    if (fhc::g_st.ready) {
        hipStreamSynchronize(fhc::g_st.stream);
        if (fhc::g_st.grp) hipFree(fhc::g_st.grp);
        if (fhc::g_st.moe_h) hipFree(fhc::g_st.moe_h);
        if (fhc::g_st.qh) hipFree(fhc::g_st.qh);
        if (fhc::g_st.xsum16) hipFree(fhc::g_st.xsum16);
        if (fhc::g_st.tmp_out) hipFree(fhc::g_st.tmp_out);
        if (fhc::g_st.exp_cnt) hipFree(fhc::g_st.exp_cnt);
        if (fhc::g_st.exp_off) hipFree(fhc::g_st.exp_off);
        if (fhc::g_st.sorted_tok) hipFree(fhc::g_st.sorted_tok);
        if (fhc::g_st.sorted_wt) hipFree(fhc::g_st.sorted_wt);
        if (fhc::g_st.qx_c) hipFree(fhc::g_st.qx_c);
        if (fhc::g_st.x_f32_c) hipFree(fhc::g_st.x_f32_c);
        if (fhc::g_st.cids_c) hipFree(fhc::g_st.cids_c);
        if (fhc::g_st.cwts_c) hipFree(fhc::g_st.cwts_c);
        if (fhc::g_st.rx_seq_dev) hipFree(fhc::g_st.rx_seq_dev);
    } else if (!fhc::g_st.stream) {
        e = hipStreamCreateWithFlags(&fhc::g_st.stream, hipStreamNonBlocking);
        if (e != hipSuccess) return (int)e;
    }

    const size_t max_pairs = (size_t)(max_batch + 2) * top_k + 16;
    if ((e = hipMalloc(&fhc::g_st.grp, sizeof(fhc::MoeGroupMeta))) != hipSuccess) return (int)e;
    const int row_width = max_batch > 8 && embd > inter ? embd : inter;
    if ((e = hipMalloc(&fhc::g_st.moe_h, max_pairs * row_width * sizeof(float))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.qh, max_pairs * (inter >> 5) * sizeof(FcBlockQ8_1))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.xsum16, 128 * (inter >> 4) * sizeof(int16_t))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.tmp_out, 128 * embd * sizeof(float))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.exp_cnt, 512 * sizeof(int32_t))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.exp_off, 513 * sizeof(int32_t))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.sorted_tok, max_pairs * sizeof(int32_t))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.sorted_wt, max_pairs * sizeof(float))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.qx_c, (size_t)(max_batch + 2) * (embd >> 5) * sizeof(FcBlockQ8_1))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.x_f32_c, (size_t)(max_batch + 2) * embd * sizeof(float))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.cids_c, max_pairs * sizeof(int32_t))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.cwts_c, max_pairs * sizeof(float))) != hipSuccess) return (int)e;
    if ((e = hipMalloc(&fhc::g_st.rx_seq_dev, sizeof(uint64_t))) != hipSuccess) return (int)e;
    // Order initialization before the first use on the nonblocking worker stream.
    const auto s = fhc::g_st.stream;
    if ((e = hipMemsetAsync(fhc::g_st.rx_seq_dev, 0, sizeof(uint64_t), s)) != hipSuccess) return (int)e;
    if ((e = hipMemsetAsync(fhc::g_st.grp, 0, sizeof(fhc::MoeGroupMeta), s)) != hipSuccess) return (int)e;
    if ((e = hipMemsetAsync(fhc::g_st.qh, 0, max_pairs * (inter >> 5) * sizeof(FcBlockQ8_1), s)) != hipSuccess) return (int)e;
    if ((e = hipMemsetAsync(fhc::g_st.xsum16, 0, 128 * (inter >> 4) * sizeof(int16_t), s)) != hipSuccess) return (int)e;
    if ((e = hipMemsetAsync(fhc::g_st.tmp_out, 0, 128 * embd * sizeof(float), s)) != hipSuccess) return (int)e;

    fhc::g_st.max_batch = max_batch;
    fhc::g_st.embd = embd;
    fhc::g_st.inter = inter;
    fhc::g_st.top_k = top_k;
    fhc::g_st.ready = true;
    return 0;
}

static void* g_fhc_h2d_stage[2] = {nullptr, nullptr};
static hipStream_t g_fhc_h2d_stream = nullptr;
static hipEvent_t g_fhc_h2d_ev[2] = {nullptr, nullptr};
static std::mutex g_fhc_stage_mu;
static constexpr size_t FHC_STAGE_BYTES = 32ULL * 1024 * 1024;

static void fhc_parallel_memcpy(uint8_t* dst, const uint8_t* src, size_t n) {
    if (n < 4ULL * 1024 * 1024) {
        __builtin_memcpy(dst, src, n);
        return;
    }
    constexpr int NT = 4;
    const size_t part = (n / NT) & ~size_t(63);
    std::thread ths[NT - 1];
    for (int t = 0; t < NT - 1; ++t) {
        const size_t off = (size_t)t * part;
        ths[t] = std::thread([dst, src, off, part]() {
            __builtin_memcpy(dst + off, src + off, part);
        });
    }
    const size_t last_off = (size_t)(NT - 1) * part;
    __builtin_memcpy(dst + last_off, src + last_off, n - last_off);
    for (int t = 0; t < NT - 1; ++t) ths[t].join();
}

static hipError_t fhc_staged_h2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return hipSuccess;
    std::lock_guard<std::mutex> lock(g_fhc_stage_mu);
    if (!g_fhc_h2d_stage[0]) {
        hipError_t se = hipHostMalloc(&g_fhc_h2d_stage[0], FHC_STAGE_BYTES, hipHostMallocDefault);
        if (se != hipSuccess) return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
    }
    const uint8_t* sp = (const uint8_t*)src;
    uint8_t* dp = (uint8_t*)dst;
    // Small transfers (e.g. live hot/cold single-expert swap): zero-overhead single-buffer sync path
    if (bytes <= 8ULL * 1024 * 1024) {
        __builtin_memcpy(g_fhc_h2d_stage[0], sp, bytes);
        return hipMemcpy(dp, g_fhc_h2d_stage[0], bytes, hipMemcpyHostToDevice);
    }
    // Large model-weight transfers: 2x32 MiB async double-buffered H2D + 4-thread parallel CPU memcpy!
    if (!g_fhc_h2d_stage[1]) {
        if (hipHostMalloc(&g_fhc_h2d_stage[1], FHC_STAGE_BYTES, hipHostMallocDefault) != hipSuccess) {
            g_fhc_h2d_stage[1] = nullptr;
        }
    }
    if (!g_fhc_h2d_stream && g_fhc_h2d_stage[1]) {
        (void)hipStreamCreateWithFlags(&g_fhc_h2d_stream, hipStreamNonBlocking);
        (void)hipEventCreateWithFlags(&g_fhc_h2d_ev[0], hipEventDisableTiming);
        (void)hipEventCreateWithFlags(&g_fhc_h2d_ev[1], hipEventDisableTiming);
    }
    if (!g_fhc_h2d_stage[1] || !g_fhc_h2d_stream) {
        size_t off = 0;
        while (off < bytes) {
            size_t chunk = (bytes - off > FHC_STAGE_BYTES) ? FHC_STAGE_BYTES : (bytes - off);
            fhc_parallel_memcpy((uint8_t*)g_fhc_h2d_stage[0], sp + off, chunk);
            hipError_t e = hipMemcpy(dp + off, g_fhc_h2d_stage[0], chunk, hipMemcpyHostToDevice);
            if (e != hipSuccess) return e;
            off += chunk;
        }
        return hipSuccess;
    }
    int cur = 0;
    int launched = 0;
    size_t off = 0;
    while (off < bytes) {
        size_t chunk = (bytes - off > FHC_STAGE_BYTES) ? FHC_STAGE_BYTES : (bytes - off);
        if (launched >= 2) {
            hipError_t e = hipEventSynchronize(g_fhc_h2d_ev[cur]);
            if (e != hipSuccess) return e;
        }
        fhc_parallel_memcpy((uint8_t*)g_fhc_h2d_stage[cur], sp + off, chunk);
        hipError_t e = hipMemcpyAsync(dp + off, g_fhc_h2d_stage[cur], chunk, hipMemcpyHostToDevice, g_fhc_h2d_stream);
        if (e != hipSuccess) return e;
        e = hipEventRecord(g_fhc_h2d_ev[cur], g_fhc_h2d_stream);
        if (e != hipSuccess) return e;
        cur ^= 1;
        launched++;
        off += chunk;
    }
    return hipStreamSynchronize(g_fhc_h2d_stream);
}

static hipError_t fhc_staged_d2h(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return hipSuccess;
    std::lock_guard<std::mutex> lock(g_fhc_stage_mu);
    if (!g_fhc_h2d_stage[0]) {
        hipError_t se = hipHostMalloc(&g_fhc_h2d_stage[0], FHC_STAGE_BYTES, hipHostMallocDefault);
        if (se != hipSuccess) return hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost);
    }
    const uint8_t* sp = (const uint8_t*)src;
    uint8_t* dp = (uint8_t*)dst;
    size_t off = 0;
    while (off < bytes) {
        size_t chunk = bytes - off;
        if (chunk > FHC_STAGE_BYTES) chunk = FHC_STAGE_BYTES;
        hipError_t e = hipMemcpy(g_fhc_h2d_stage[0], sp + off, chunk, hipMemcpyDeviceToHost);
        if (e != hipSuccess) return e;
        __builtin_memcpy(dp + off, g_fhc_h2d_stage[0], chunk);
        off += chunk;
    }
    return hipSuccess;
}

int fhc_alloc_upload(void** out_ptr, const void* host_src, size_t bytes) {
    fhc::ScopedColdDev _dev_guard;
    if (_dev_guard.err != hipSuccess) return (int)_dev_guard.err;
    hipError_t e = hipSuccess;
    void* p = nullptr;
    if (bytes == 0) { *out_ptr = nullptr; return 0; }
    e = hipMalloc(&p, bytes);
    if (e != hipSuccess) return (int)e;
    e = fhc_staged_h2d(p, host_src, bytes);
    if (e != hipSuccess) { hipFree(p); return (int)e; }
    *out_ptr = p;
    return 0;
}

int fhc_free(void* ptr) {
    if (!ptr) return 0;
    fhc::ScopedColdDev _dev_guard;
    return (int)hipFree(ptr);
}

int fhc_register_shared(void* host_ptr, size_t bytes, void** out_hip_dev_ptr) {
    fhc::ScopedColdDev _dev_guard;
    if (_dev_guard.err != hipSuccess) return (int)_dev_guard.err;
    hipError_t e = hipSuccess;
    e = hipHostRegister(host_ptr, bytes, hipHostRegisterMapped);
    if (e == hipErrorHostMemoryAlreadyRegistered) {
        (void)hipGetLastError(); // clear sticky thread-local error!
    } else if (e != hipSuccess) {
        return (int)e;
    }
    return (int)hipHostGetDevicePointer(out_hip_dev_ptr, host_ptr, 0);
}

int fhc_unregister_shared(void* host_ptr) {
    if (!host_ptr) return 0;
    fhc::ScopedColdDev _dev_guard;
    hipError_t e = hipHostUnregister(host_ptr);
    if (e == hipErrorHostMemoryNotRegistered) {
        (void)hipGetLastError();
        return 0;
    }
    return (int)e;
}

#ifndef FERRENCE_HIP_DEBUG_SYNC_DEFAULT
#define FERRENCE_HIP_DEBUG_SYNC_DEFAULT 0
#endif

static char g_fhc_active_stage_msg[192] = "";
static volatile sig_atomic_t g_fhc_in_stage = 0;

static void fhc_sigabrt_stage_handler(int sig) {
    if (g_fhc_in_stage && g_fhc_active_stage_msg[0] != '\0') {
        size_t len = 0;
        while (len < sizeof(g_fhc_active_stage_msg) && g_fhc_active_stage_msg[len] != '\0') ++len;
        ssize_t unused = ::write(STDERR_FILENO, g_fhc_active_stage_msg, len);
        (void)unused;
    }
    ::raise(sig);
}

static inline int fhc_debug_sync_level() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("FERRENCE_HIP_DEBUG_SYNC");
        if (v && v[0] != '\0') {
            if (v[0] == '2') cached = 2;
            else if (v[0] == '1' || v[0] == 'y' || v[0] == 'Y') cached = 1;
            else cached = 0;
        } else {
            cached = FERRENCE_HIP_DEBUG_SYNC_DEFAULT;
        }
        if (cached > 0) {
            static std::once_flag once;
            std::call_once(once, []() {
                struct sigaction sa;
                std::memset(&sa, 0, sizeof(sa));
                sa.sa_handler = fhc_sigabrt_stage_handler;
                sa.sa_flags = SA_RESETHAND;
                ::sigaction(SIGABRT, &sa, nullptr);
            });
        }
    }
    return cached;
}

static inline int fhc_stage_sync_check(
    hipStream_t s, const char* stage,
    int M, int top_k, int n_cold, int gate_type, int up_type, int down_type
) {
    const int lvl = fhc_debug_sync_level();
    if (lvl <= 0) return 0;
    std::snprintf(
        g_fhc_active_stage_msg, sizeof(g_fhc_active_stage_msg),
        "[FHC_DEBUG_SYNC] ABORT during active HIP stage=%s M=%d top_k=%d n_cold=%d dtypes=(%d,%d,%d)\n",
        stage, M, top_k, n_cold, gate_type, up_type, down_type
    );
    g_fhc_in_stage = 1;
    hipError_t e = hipGetLastError();
    if (e == hipSuccess) e = hipStreamSynchronize(s);
    g_fhc_in_stage = 0;
    if (e != hipSuccess) {
        std::fprintf(
            stderr,
            "[FHC_DEBUG_SYNC] HIP fault at stage=%s M=%d top_k=%d n_cold=%d dtypes=(%d,%d,%d) rc=%d (%s)\n",
            stage, M, top_k, n_cold, gate_type, up_type, down_type, (int)e, hipGetErrorString(e)
        );
        std::fflush(stderr);
        return (int)e;
    }
    if (lvl >= 2) {
        std::fprintf(
            stderr,
            "[FHC_DEBUG_SYNC] OK stage=%s M=%d top_k=%d n_cold=%d dtypes=(%d,%d,%d)\n",
            stage, M, top_k, n_cold, gate_type, up_type, down_type
        );
        std::fflush(stderr);
    }
    return 0;
}

// Launch cold-only MoE on Radeon 8060S asynchronously!
// Reads qx_hip, cold_ids_hip, cold_wts_hip ZERO-COPY from Strix Halo unified RAM,
// writes weighted cold expert sum [M, N] FP32 directly into zero-copy out_hip!
static int fhc_launch_cold_m8_body(
    hipStream_t s,
    const void* W_gate, int gate_type, size_t grb,
    const void* W_up,   int up_type,   size_t urb,
    const void* W_down, int down_type, size_t drb,
    const void* qx_hip, const int32_t* cold_ids_hip, const float* cold_wts_hip,
    float* out_hip, uint64_t* rx_seq_hip,
    int M, int top_k, int n_cold, int max_u, int N, int inter, int K, size_t qx_u32
) {
    int rc = 0;
    const bool use_bf16_splitk2 = (gate_type == FC_TYPE_BF16 && up_type == FC_TYPE_BF16 && K == 2048 && (inter & 1) == 0);
    if (use_bf16_splitk2) {
        fhc::k_moe_build_groups_and_stage_bf16<<<1, 256, 0, s>>>(
            cold_ids_hip, cold_wts_hip, (const FcBlockQ8_1*)qx_hip,
            fhc::g_st.cids_c, fhc::g_st.cwts_c, fhc::g_st.x_f32_c,
            fhc::g_st.grp, M, top_k, K
        );
    } else {
        fhc::k_moe_build_groups_and_stage<<<1, 256, 0, s>>>(
            cold_ids_hip, cold_wts_hip, (const uint32_t*)qx_hip,
            fhc::g_st.cids_c, fhc::g_st.cwts_c, (uint32_t*)fhc::g_st.qx_c,
            fhc::g_st.grp, M, top_k, (int)qx_u32
        );
    }
    if ((rc = fhc_stage_sync_check(s, "verify:build_groups_and_stage", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

    dim3 b_gu(32, 4);
    dim3 g_gu((inter + 3) / 4, max_u);
    if (gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K) {
        fhc::k_moe_gate_up_grouped_dp4a<FC_TYPE_Q4_K><<<g_gu, b_gu, 0, s>>>(
            (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb,
            fhc::g_st.qx_c, fhc::g_st.grp, fhc::g_st.moe_h, top_k, inter, K
        );
    } else if (gate_type == FC_TYPE_Q5_K && up_type == FC_TYPE_Q5_K) {
        fhc::k_moe_gate_up_grouped_dp4a<FC_TYPE_Q5_K><<<g_gu, b_gu, 0, s>>>(
            (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb,
            fhc::g_st.qx_c, fhc::g_st.grp, fhc::g_st.moe_h, top_k, inter, K
        );
    } else if (gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0) {
        if (K == 2048 && (inter & 1) == 0) {
            dim3 g_gu_q8(inter / 2, max_u);
            fhc::k_moe_gate_up_grouped_q8_0_splitk2<<<g_gu_q8, b_gu, 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb,
                fhc::g_st.qx_c, fhc::g_st.grp, fhc::g_st.moe_h, top_k, inter
            );
        } else {
            fhc::k_moe_gate_up_grouped_dp4a<FC_TYPE_Q8_0><<<g_gu, b_gu, 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb,
                fhc::g_st.qx_c, fhc::g_st.grp, fhc::g_st.moe_h, top_k, inter, K
            );
        }
    } else if (gate_type == FC_TYPE_BF16 && up_type == FC_TYPE_BF16) {
        if (use_bf16_splitk2) {
            dim3 g_gu_sk(max_u, inter / 2);
            fhc::k_moe_gate_up_grouped_bf16_splitk2<<<g_gu_sk, b_gu, 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb,
                (const float4*)fhc::g_st.x_f32_c, fhc::g_st.grp, fhc::g_st.moe_h, top_k, inter
            );
        } else if ((K & 255) == 0 && K <= 2560 && (inter & 15) == 0) {
            dim3 g_gu_v(inter / 16, max_u);
            fhc::k_moe_gate_up_grouped_bf16_vec<<<g_gu_v, b_gu, 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb,
                fhc::g_st.qx_c, fhc::g_st.grp, fhc::g_st.moe_h, top_k, inter, K
            );
        } else {
            fhc::k_moe_gate_up_grouped_bf16<<<g_gu, b_gu, 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb,
                fhc::g_st.qx_c, fhc::g_st.grp, fhc::g_st.moe_h, top_k, inter, K
            );
        }
    } else {
        return -2;
    }
    if ((rc = fhc_stage_sync_check(s, "verify:gate_up_grouped", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

    if (down_type == FC_TYPE_BF16) {
        dim3 b_dn(32, 4);
        if (inter == 512 && (N & 15) == 0) {
            dim3 g_dn(N / 16, max_u);
            fhc::k_moe_down_grouped_512_bf16_vec<<<g_dn, b_dn, 0, s>>>(
                (const uint8_t*)W_down, drb, fhc::g_st.moe_h, fhc::g_st.cwts_c, fhc::g_st.grp, fhc::g_st.tmp_out, top_k, N
            );
        } else {
            dim3 g_dn((N + 3) / 4, max_u);
            fhc::k_moe_down_grouped_bf16<<<g_dn, b_dn, 0, s>>>(
                (const uint8_t*)W_down, drb, fhc::g_st.moe_h, fhc::g_st.cwts_c, fhc::g_st.grp, fhc::g_st.tmp_out, top_k, N, inter
            );
        }
    } else if (down_type == FC_TYPE_Q8_0 && inter == 512 && (N & 15) == 0) {
        dim3 b_dn(32, 4);
        dim3 g_dn(N / 16, max_u);
        fhc::k_moe_down_grouped_512_q8_0_0lds<<<g_dn, b_dn, 0, s>>>(
            (const uint8_t*)W_down, drb, fhc::g_st.moe_h, fhc::g_st.cwts_c, fhc::g_st.grp, fhc::g_st.tmp_out, top_k, N
        );
    } else {
        const int nb_i = inter >> 5;
        fhc::k_quantize_q8_1_xsum16_active<<<dim3((nb_i + 3) / 4, M * top_k), dim3(32, 4), 0, s>>>(
            fhc::g_st.moe_h, fhc::g_st.cids_c, fhc::g_st.qh, fhc::g_st.xsum16, nb_i
        );
        if ((rc = fhc_stage_sync_check(s, "verify:quantize_q8_1_active", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

        dim3 b_dn(32, 4);
        dim3 g_dn(N / 16, max_u);
        if (down_type == FC_TYPE_Q5_K) {
            fhc::k_moe_down_grouped_512_q5k_pipe2<<<g_dn, b_dn, 0, s>>>(
                (const uint8_t*)W_down, drb, fhc::g_st.qh, fhc::g_st.cwts_c, fhc::g_st.grp, fhc::g_st.tmp_out, top_k, N
            );
        } else if (down_type == FC_TYPE_Q6_K) {
            fhc::k_moe_down_grouped_512_q6k_pipe2<<<g_dn, b_dn, 0, s>>>(
                (const uint8_t*)W_down, drb, fhc::g_st.qh, fhc::g_st.xsum16, fhc::g_st.cwts_c, fhc::g_st.grp, fhc::g_st.tmp_out, top_k, N
            );
        } else if (down_type == FC_TYPE_Q5_1) {
            fhc::k_moe_down_grouped_q5_1_pipe2<<<g_dn, b_dn, 0, s>>>(
                (const uint8_t*)W_down, drb, fhc::g_st.qh, fhc::g_st.cwts_c, fhc::g_st.grp, fhc::g_st.tmp_out, top_k, N, inter
            );
        } else if (down_type == FC_TYPE_Q8_0) {
            fhc::k_moe_down_grouped_512_q8_0_pipe2<<<g_dn, b_dn, 0, s>>>(
                (const uint8_t*)W_down, drb, fhc::g_st.qh, fhc::g_st.cwts_c, fhc::g_st.grp, fhc::g_st.tmp_out, top_k, N, inter
            );
        } else {
            return -3;
        }
    }
    if ((rc = fhc_stage_sync_check(s, "verify:down_grouped_pipe2", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

    fhc::k_reduce_cold_sum<false><<<dim3((N + 63) / 64, M), 64, 0, s>>>(
        fhc::g_st.tmp_out, fhc::g_st.cids_c, out_hip, top_k, N
    );
    if ((rc = fhc_stage_sync_check(s, "verify:reduce_cold_sum", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

    if (rx_seq_hip != nullptr) {
        fhc::k_signal_rx_seq<<<1, 1, 0, s>>>(rx_seq_hip, fhc::g_st.rx_seq_dev);
    }
    return 0;
}

int fhc_moe_cold_run_async_seq(
    const void* W_gate, int gate_type,
    const void* W_up,   int up_type,
    const void* W_down, int down_type,
    const void* qx_hip,
    const int32_t* cold_ids_hip,
    const float* cold_wts_hip,
    float* out_hip,
    uint64_t* rx_seq_hip,
    int M, int top_k, int n_cold, int N, int inter, int K
) {
    fhc::ScopedColdDev _dev_guard;
    if (_dev_guard.err != hipSuccess) return (int)_dev_guard.err;
    hipStream_t s = fhc::g_st.stream;
    const size_t grb = fhc::row_bytes(gate_type, K);
    const size_t urb = fhc::row_bytes(up_type, K);
    const size_t drb = fhc::row_bytes(down_type, inter);
    const size_t qx_u32 = ((size_t)M * (K >> 5) * sizeof(FcBlockQ8_1)) >> 2;
    int rc = 0;

    if (M <= 8) {
        static int use_cold_graphs = -1;
        if (use_cold_graphs < 0) {
            const char* env = std::getenv("FERRENCE_COLD_GRAPHS");
            use_cold_graphs = (env && env[0] == '0') ? 0 : 1;
        }
        if (use_cold_graphs && fhc_debug_sync_level() == 0) {
            fhc::ColdGraphKey key{W_gate, W_up, W_down, qx_hip, cold_ids_hip, cold_wts_hip, out_hip, rx_seq_hip, M, top_k, N, inter, K};
            for (int i = 0; i < fhc::g_cold_graph_cnt; ++i) {
                if (fhc::g_cold_graphs[i].key == key) {
                    hipError_t e = hipGraphLaunch(fhc::g_cold_graphs[i].exec, s);
                    if (e != hipSuccess) return (int)e;
                    if (rx_seq_hip != nullptr) (void)hipStreamQuery(s);
                    return 0;
                }
            }
            if (fhc::g_cold_graph_cnt < fhc::MAX_COLD_GRAPHS) {
                int max_u_fixed = M * top_k;
                if (max_u_fixed > 128) max_u_fixed = 128;
                max_u_fixed |= 1;
                hipError_t ce = hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed);
                if (ce == hipSuccess) {
                    rc = fhc_launch_cold_m8_body(
                        s, W_gate, gate_type, grb, W_up, up_type, urb, W_down, down_type, drb,
                        qx_hip, cold_ids_hip, cold_wts_hip, out_hip, rx_seq_hip,
                        M, top_k, max_u_fixed, max_u_fixed, N, inter, K, qx_u32
                    );
                    hipGraph_t gr = nullptr;
                    hipError_t ee = hipStreamEndCapture(s, &gr);
                    if (rc == 0 && ee == hipSuccess && gr != nullptr) {
                        hipGraphExec_t exec = nullptr;
                        hipError_t ie = hipGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
                        (void)hipGraphDestroy(gr);
                        if (ie == hipSuccess && exec != nullptr) {
                            fhc::g_cold_graphs[fhc::g_cold_graph_cnt++] = {key, exec};
                            hipError_t le = hipGraphLaunch(exec, s);
                            if (le != hipSuccess) return (int)le;
                            if (rx_seq_hip != nullptr) (void)hipStreamQuery(s);
                            return 0;
                        }
                    } else if (gr != nullptr) {
                        (void)hipGraphDestroy(gr);
                    }
                    if (rc != 0) return rc;
                }
            }
        }
        int max_u = (n_cold > 0) ? n_cold : (M * top_k);
        if (max_u > 128) max_u = 128;
        max_u |= 1;
        rc = fhc_launch_cold_m8_body(
            s, W_gate, gate_type, grb, W_up, up_type, urb, W_down, down_type, drb,
            qx_hip, cold_ids_hip, cold_wts_hip, out_hip, rx_seq_hip,
            M, top_k, n_cold, max_u, N, inter, K, qx_u32
        );
        if (rc != 0) return rc;
        if (rx_seq_hip != nullptr) (void)hipStreamQuery(s);
        return (int)hipGetLastError();
    } else {
        const bool use_bf16_pf_sk2 = (gate_type == FC_TYPE_BF16 && up_type == FC_TYPE_BF16 && down_type == FC_TYPE_BF16 && K == 2048 && (inter & 1) == 0);
        if (use_bf16_pf_sk2) {
            fhc::k_stage_qx_to_f32<<<32, 256, 0, s>>>((const FcBlockQ8_1*)qx_hip, fhc::g_st.x_f32_c, M, K);
        } else {
            // Stage qx GTT -> cached VRAM for WMMA_I8 prefill!
            fhc::k_stage_u32<<<32, 256, 0, s>>>((const uint32_t*)qx_hip, (uint32_t*)fhc::g_st.qx_c, qx_u32);
        }
        if ((rc = fhc_stage_sync_check(s, "prefill:stage_qx", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

        // Zero-spill RDNA 3.5 WMMA_I8 prefill path (M = 9..256)
        fhc::k_pf_build_csr<<<1, 256, 0, s>>>(
            cold_ids_hip, cold_wts_hip,
            fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.sorted_wt,
            fhc::g_st.cids_c, M, top_k
        );
        if ((rc = fhc_stage_sync_check(s, "prefill:build_csr", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

        if (gate_type == FC_TYPE_BF16 && up_type == FC_TYPE_BF16 && down_type == FC_TYPE_BF16) {
            if (use_bf16_pf_sk2) {
                dim3 g_gu_bf(512, inter / 2);
                fhc::k_pf_moe_gu_bf16_splitk2<<<g_gu_bf, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const float4*)fhc::g_st.x_f32_c,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.moe_h, inter
                );
            } else if ((K & 255) == 0 && (inter & 7) == 0) {
                dim3 g_gu_bf(inter / 8, 512);
                fhc::k_pf_moe_gu_bf16_vec<<<g_gu_bf, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, fhc::g_st.qx_c,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.moe_h, inter, K
                );
            } else {
                dim3 g_gu_bf((inter + 3) / 4, 512);
                fhc::k_pf_moe_gu_bf16<<<g_gu_bf, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, fhc::g_st.qx_c,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.moe_h, inter, K
                );
            }
            if ((rc = fhc_stage_sync_check(s, "prefill:bf16_gu", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

            hipMemsetAsync(out_hip, 0, (size_t)M * N * sizeof(float), s);
            if ((rc = fhc_stage_sync_check(s, "prefill:memset_out", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

            if (inter == 512 && (N & 15) == 0) {
                dim3 g_dn_bf(N / 16, 512);
                fhc::k_pf_moe_dn_512_bf16_vec<<<g_dn_bf, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_down, drb, fhc::g_st.moe_h,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.sorted_wt, out_hip, N
                );
            } else {
                dim3 g_dn_bf((N + 3) / 4, 512);
                fhc::k_pf_moe_dn_bf16<<<g_dn_bf, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_down, drb, fhc::g_st.moe_h,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.sorted_wt, out_hip, N, inter
                );
            }
        } else {
            dim3 g_gu(inter / 64, 512);
            if (gate_type == FC_TYPE_Q4_K) {
                k_hip_moe_wmma_proj<FC_TYPE_Q4_K, false><<<g_gu, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_gate, grb, fhc::g_st.qx_c,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.moe_h, inter, K
                );
            } else if (gate_type == FC_TYPE_Q5_K) {
                k_hip_moe_wmma_proj<FC_TYPE_Q5_K, false><<<g_gu, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_gate, grb, fhc::g_st.qx_c,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.moe_h, inter, K
                );
            } else if (gate_type == FC_TYPE_Q8_0) {
                k_hip_moe_wmma_proj<FC_TYPE_Q8_0, false><<<g_gu, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_gate, grb, fhc::g_st.qx_c,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.moe_h, inter, K
                );
            } else { return -2; }
            if ((rc = fhc_stage_sync_check(s, "prefill:wmma_gate", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

            if (up_type == FC_TYPE_Q4_K) {
                k_hip_moe_wmma_proj<FC_TYPE_Q4_K, true><<<g_gu, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_up, urb, fhc::g_st.qx_c,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.moe_h, inter, K
                );
            } else if (up_type == FC_TYPE_Q5_K) {
                k_hip_moe_wmma_proj<FC_TYPE_Q5_K, true><<<g_gu, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_up, urb, fhc::g_st.qx_c,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.moe_h, inter, K
                );
            } else if (up_type == FC_TYPE_Q8_0) {
                k_hip_moe_wmma_proj<FC_TYPE_Q8_0, true><<<g_gu, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_up, urb, fhc::g_st.qx_c,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.moe_h, inter, K
                );
            } else { return -2; }
            if ((rc = fhc_stage_sync_check(s, "prefill:wmma_up", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

            const int nb_i = inter >> 5;
            fhc::k_pf_quantize_q8_1<<<dim3((nb_i + 3) / 4, M * top_k), dim3(32, 4), 0, s>>>(
                fhc::g_st.moe_h, fhc::g_st.exp_off, fhc::g_st.qh, nb_i
            );
            if ((rc = fhc_stage_sync_check(s, "prefill:quantize_q8_1", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;

            // The quantized rows in qh are now the only input to the down
            // projection. Reuse moe_h for one result per active CSR row.
            float* parts = fhc::g_st.moe_h;
            dim3 g_dn(N / 64, 512);
            if (down_type == FC_TYPE_Q5_K) {
                k_hip_moe_wmma_dn<FC_TYPE_Q5_K, true><<<g_dn, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_down, drb, fhc::g_st.qh,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.sorted_wt, parts, N, inter
                );
            } else if (down_type == FC_TYPE_Q6_K) {
                k_hip_moe_wmma_dn<FC_TYPE_Q6_K, true><<<g_dn, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_down, drb, fhc::g_st.qh,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.sorted_wt, parts, N, inter
                );
            } else if (down_type == FC_TYPE_Q5_1) {
                k_hip_moe_wmma_dn<FC_TYPE_Q5_1, true><<<g_dn, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_down, drb, fhc::g_st.qh,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.sorted_wt, parts, N, inter
                );
            } else if (down_type == FC_TYPE_Q8_0) {
                k_hip_moe_wmma_dn<FC_TYPE_Q8_0, true><<<g_dn, dim3(32, 4), 0, s>>>(
                    (const uint8_t*)W_down, drb, fhc::g_st.qh,
                    fhc::g_st.exp_cnt, fhc::g_st.exp_off, fhc::g_st.sorted_tok, fhc::g_st.sorted_wt, parts, N, inter
                );
            } else { return -3; }
            fhc::k_reduce_cold_sum<true><<<dim3((N + 255) / 256, M), 256, 0, s>>>(
                parts, fhc::g_st.cids_c, out_hip, top_k, N
            );
        }
        if ((rc = fhc_stage_sync_check(s, "prefill:wmma_down", M, top_k, n_cold, gate_type, up_type, down_type)) != 0) return rc;
    }
    return (int)hipGetLastError();
}

int fhc_moe_cold_run_async(
    const void* W_gate, int gate_type,
    const void* W_up,   int up_type,
    const void* W_down, int down_type,
    const void* qx_hip,
    const int32_t* cold_ids_hip,
    const float* cold_wts_hip,
    float* out_hip,
    int M, int top_k, int n_cold, int N, int inter, int K
) {
    return fhc_moe_cold_run_async_seq(
        W_gate, gate_type, W_up, up_type, W_down, down_type,
        qx_hip, cold_ids_hip, cold_wts_hip, out_hip, nullptr,
        M, top_k, n_cold, N, inter, K
    );
}

int fhc_sync() {
    if (!fhc::g_st.ready) return 0;
    fhc::ScopedColdDev _dev_guard;
    return (int)hipStreamSynchronize(fhc::g_st.stream);
}

int fhc_memcpy_d2h(void* host_dst, const void* hip_src, size_t bytes) {
    fhc::ScopedColdDev _dev_guard;
    return (int)fhc_staged_d2h(host_dst, hip_src, bytes);
}

int fhc_memcpy_h2d(void* hip_dst, const void* host_src, size_t bytes) {
    fhc::ScopedColdDev _dev_guard;
    return (int)fhc_staged_h2d(hip_dst, host_src, bytes);
}

int fhc_release_scratch() {
    fhc::ScopedColdDev _dev_guard;
    if (fhc::g_st.ready) {
        if (fhc::g_st.stream) (void)hipStreamSynchronize(fhc::g_st.stream);
        if (fhc::g_st.grp) { hipFree(fhc::g_st.grp); fhc::g_st.grp = nullptr; }
        if (fhc::g_st.moe_h) { hipFree(fhc::g_st.moe_h); fhc::g_st.moe_h = nullptr; }
        if (fhc::g_st.qh) { hipFree(fhc::g_st.qh); fhc::g_st.qh = nullptr; }
        if (fhc::g_st.xsum16) { hipFree(fhc::g_st.xsum16); fhc::g_st.xsum16 = nullptr; }
        if (fhc::g_st.tmp_out) { hipFree(fhc::g_st.tmp_out); fhc::g_st.tmp_out = nullptr; }
        if (fhc::g_st.exp_cnt) { hipFree(fhc::g_st.exp_cnt); fhc::g_st.exp_cnt = nullptr; }
        if (fhc::g_st.exp_off) { hipFree(fhc::g_st.exp_off); fhc::g_st.exp_off = nullptr; }
        if (fhc::g_st.sorted_tok) { hipFree(fhc::g_st.sorted_tok); fhc::g_st.sorted_tok = nullptr; }
        if (fhc::g_st.sorted_wt) { hipFree(fhc::g_st.sorted_wt); fhc::g_st.sorted_wt = nullptr; }
        if (fhc::g_st.qx_c) { hipFree(fhc::g_st.qx_c); fhc::g_st.qx_c = nullptr; }
        if (fhc::g_st.x_f32_c) { hipFree(fhc::g_st.x_f32_c); fhc::g_st.x_f32_c = nullptr; }
        if (fhc::g_st.cids_c) { hipFree(fhc::g_st.cids_c); fhc::g_st.cids_c = nullptr; }
        if (fhc::g_st.cwts_c) { hipFree(fhc::g_st.cwts_c); fhc::g_st.cwts_c = nullptr; }
        if (fhc::g_st.rx_seq_dev) { hipFree(fhc::g_st.rx_seq_dev); fhc::g_st.rx_seq_dev = nullptr; }
        fhc::clear_cold_graphs();
        fhc::g_st.max_batch = 0;
        fhc::g_st.embd = 0;
        fhc::g_st.inter = 0;
        fhc::g_st.top_k = 0;
        fhc::g_st.ready = false;
    }
    {
        std::lock_guard<std::mutex> lock(g_fhc_stage_mu);
        if (g_fhc_h2d_stream) {
            (void)hipStreamSynchronize(g_fhc_h2d_stream);
            (void)hipStreamDestroy(g_fhc_h2d_stream);
            g_fhc_h2d_stream = nullptr;
        }
        for (int i = 0; i < 2; ++i) {
            if (g_fhc_h2d_ev[i]) { (void)hipEventDestroy(g_fhc_h2d_ev[i]); g_fhc_h2d_ev[i] = nullptr; }
            if (g_fhc_h2d_stage[i]) { (void)hipHostFree(g_fhc_h2d_stage[i]); g_fhc_h2d_stage[i] = nullptr; }
        }
    }
    return 0;
}

} // extern "C"

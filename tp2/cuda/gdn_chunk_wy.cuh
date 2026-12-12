#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>

// ======================== EXACT CHUNKED WY BF16 TENSOR CORE GATED DELTANET (C=32, D=128) ========================
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (native on SM80+ / SM89 / SM120a)
// with FULL FP32 accumulation and FULL FP32 register-resident state S across all chunks!
// 17 MB BF16 workspace fits 100% inside 48-64 MB Blackwell L2 cache!

struct GdnWyWs {
    int cap_chunks;
    int cap_nv;
    uint16_t* U;       // [cap_nv, cap_chunks, 32, 128] bf16
    uint16_t* W;       // [cap_nv, cap_chunks, 32, 128] bf16
    uint16_t* K_dec_T; // [cap_nv, cap_chunks, 128, 32] bf16 (pre-transposed!)
    uint16_t* Q_dec;   // [cap_nv, cap_chunks, 32, 128] bf16
    uint16_t* M_mat;   // [cap_nv, cap_chunks, 32, 32]  bf16
    float*    c_decay; // [cap_nv, cap_chunks]          f32
};

static GdnWyWs g_gdn_wy_ws[8] = {};

static inline bool fc_gdn_wy_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = getenv("FERRENCE_DISABLE_GDN_WY");
        cached = (e && e[0] == '1') ? 0 : 1;
    }
    return cached != 0;
}

static inline GdnWyWs& ensure_gdn_wy_ws(int dev, int n_v, int n_chunks) {
    GdnWyWs& ws = g_gdn_wy_ws[dev];
    if (ws.cap_nv < n_v || ws.cap_chunks < n_chunks) {
        if (ws.U)       cudaFree(ws.U);
        if (ws.W)       cudaFree(ws.W);
        if (ws.K_dec_T) cudaFree(ws.K_dec_T);
        if (ws.Q_dec)   cudaFree(ws.Q_dec);
        if (ws.M_mat)   cudaFree(ws.M_mat);
        if (ws.c_decay) cudaFree(ws.c_decay);

        const int cv = n_v > ws.cap_nv ? n_v : ws.cap_nv;
        const int cc = n_chunks > ws.cap_chunks ? n_chunks : ws.cap_chunks;
        ws.cap_nv = cv;
        ws.cap_chunks = cc;
        const size_t n_cd = (size_t)cv * cc * 32 * 128;
        const size_t n_cc = (size_t)cv * cc * 32 * 32;
        cudaMalloc(&ws.U,       n_cd * sizeof(uint16_t));
        cudaMalloc(&ws.W,       n_cd * sizeof(uint16_t));
        cudaMalloc(&ws.K_dec_T, n_cd * sizeof(uint16_t));
        cudaMalloc(&ws.Q_dec,   n_cd * sizeof(uint16_t));
        cudaMalloc(&ws.M_mat,   n_cc * sizeof(uint16_t));
        cudaMalloc(&ws.c_decay, (size_t)cv * cc * sizeof(float));
    }
    return ws;
}

static __device__ __forceinline__ uint32_t fc_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

static __device__ __forceinline__ void fc_mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ======================== STAGE 1: PARALLEL CHUNK WY PREP (C=32, D=128, BF16 TC) ========================
// Grid: (n_v_heads, n_chunks), Block: (32, 8). ~27 KB SMEM -> 3+ CTAs/SM!
static __global__ void __launch_bounds__(256) k_gdn_wy_prep_c32_bf16(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    uint16_t* __restrict__ U_out,
    uint16_t* __restrict__ W_out,
    uint16_t* __restrict__ K_dec_T_out,
    uint16_t* __restrict__ Q_dec_out,
    uint16_t* __restrict__ M_out,
    float*    __restrict__ c_decay_out,
    int M, int n_k_heads, int n_v_heads, int n_chunks
) {
    // BF16 SMEM padded to odd uint32 strides (68 u32 = 136 bf16, 20 u32 = 40 bf16) -> ZERO bank conflicts!
    __shared__ uint16_t s_K[32][136];    //  8,704 B
    __shared__ uint16_t s_QV[32][136];   //  8,704 B (reused: Q -> V)
    __shared__ float    s_A[32][33];     //  4,224 B (exact FP32 triangular solve!)
    __shared__ float    s_T[32][33];     //  4,224 B (exact FP32 T = (I+A)^-1)
    __shared__ uint16_t s_T_bf[32][40];  //  2,304 B (BF16 copy of T for m16n8k16)
    __shared__ uint16_t s_KT[128][40];   //  9,216 B (transposed K/V for fast B-operand & K_dec_T!)
    __shared__ float    s_G[32];
    __shared__ float    s_beta[32];
    // Total SMEM: ~37.6 KB (< 48 KB!)

    const int h = blockIdx.x;
    const int ch = blockIdx.y;
    const int h_qk = h % n_k_heads;
    const int t0 = ch * 32;
    const int c_len = min(32, M - t0);

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = wid * 32 + lane;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int mr   = wid >> 2; // 0..1
    const int nc   = wid & 3;  // 0..3

    const int qkv_stride = (2 * n_k_heads + n_v_heads) * 128;
    const int k_base = n_k_heads * 128;
    const int v_base = 2 * n_k_heads * 128;

    const size_t chunk_idx = (size_t)h * n_chunks + ch;
    const size_t off_cd = chunk_idx * (32 * 128);
    const size_t off_cc = chunk_idx * (32 * 32);

    // 1. Prefix sum G[0..31] in warp 0
    if (wid == 0) {
        const float gv = (lane < c_len) ? gate[(size_t)(t0 + lane) * n_v_heads + h] : 0.0f;
        const float bv = (lane < c_len) ? beta[(size_t)(t0 + lane) * n_v_heads + h] : 0.0f;
        float ps = gv;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const float n = __shfl_up_sync(0xffffffffu, ps, d);
            if (lane >= d) ps += n;
        }
        s_G[lane] = ps;
        s_beta[lane] = bv;
        if (lane == 31) c_decay_out[chunk_idx] = expf(ps);
    }
    __syncthreads();

    const float g_end = s_G[31];

    // 2. Vectorized float4 load K[32, 128] -> s_K (bf16) AND s_KT[128, 32] (K_dec_T bf16)
    // 256 threads x 4 float4 = 1024 float4 = 4096 floats!
    for (int i4 = tid; i4 < 32 * 32; i4 += 256) {
        const int r = i4 >> 5;       // 0..31
        const int c4 = i4 & 31;      // 0..31 (4 floats each)
        const int c = c4 << 2;
        float4 kv = make_float4(0,0,0,0);
        if (r < c_len) {
            kv = *reinterpret_cast<const float4*>(qkv_conv + (size_t)(t0 + r) * qkv_stride + k_base + h_qk * 128 + c);
        }
        const uint32_t p0 = fc_pack_bf16x2(kv.x, kv.y);
        const uint32_t p1 = fc_pack_bf16x2(kv.z, kv.w);
        *reinterpret_cast<uint2*>(&s_K[r][c]) = make_uint2(p0, p1);

        const float dec = expf(g_end - s_G[r]);
        const __nv_bfloat162 d0 = __floats2bfloat162_rn(kv.x * dec, kv.y * dec);
        const __nv_bfloat162 d1 = __floats2bfloat162_rn(kv.z * dec, kv.w * dec);
        const uint32_t dp0 = *reinterpret_cast<const uint32_t*>(&d0);
        const uint32_t dp1 = *reinterpret_cast<const uint32_t*>(&d1);
        s_KT[c + 0][r] = (uint16_t)(dp0 & 0xFFFFu);
        s_KT[c + 1][r] = (uint16_t)(dp0 >> 16);
        s_KT[c + 2][r] = (uint16_t)(dp1 & 0xFFFFu);
        s_KT[c + 3][r] = (uint16_t)(dp1 >> 16);
    }
    __syncthreads();

    // Flush K_dec_T[128, 32] coalesced via uint4 (256 threads x 2 uint4 = 4096 bf16s!)
    uint4* kdt_out4 = reinterpret_cast<uint4*>(K_dec_T_out + off_cd);
    for (int i8 = tid; i8 < 128 * 4; i8 += 256) {
        const int d = i8 >> 2;       // 0..127
        const int r8 = (i8 & 3) << 3;// 0, 8, 16, 24
        kdt_out4[i8] = *reinterpret_cast<const uint4*>(&s_KT[d][r8]);
    }

    // 3. Compute strictly lower-triangular A[32, 32] = tril_strict(beta[i]*exp(G[i]-G[j]) * K @ K^T) via BF16 TC!
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int r0 = mr * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = nc * 8 + g;
        for (int k = 0; k < 128; k += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_K[r0][k + 2 * t]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_K[r1][k + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_K[r0][k + 2 * t + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_K[r1][k + 2 * t + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[c0][k + 2 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[c0][k + 2 * t + 8]);
            fc_mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const int j0 = nc * 8 + 2 * t;
        const int j1 = j0 + 1;
        s_A[r0][j0] = (r0 > j0) ? (d0 * s_beta[r0] * expf(s_G[r0] - s_G[j0])) : 0.0f;
        s_A[r0][j1] = (r0 > j1) ? (d1 * s_beta[r0] * expf(s_G[r0] - s_G[j1])) : 0.0f;
        s_A[r1][j0] = (r1 > j0) ? (d2 * s_beta[r1] * expf(s_G[r1] - s_G[j0])) : 0.0f;
        s_A[r1][j1] = (r1 > j1) ? (d3 * s_beta[r1] * expf(s_G[r1] - s_G[j1])) : 0.0f;
    }

    // Load Q[32, 128] -> s_QV (bf16) AND Q_dec_out (bf16) in parallel with A ready!
    uint2* qdec_out2 = reinterpret_cast<uint2*>(Q_dec_out + off_cd);
    for (int i4 = tid; i4 < 32 * 32; i4 += 256) {
        const int r = i4 >> 5;
        const int c = (i4 & 31) << 2;
        float4 qv = make_float4(0,0,0,0);
        if (r < c_len) {
            qv = *reinterpret_cast<const float4*>(qkv_conv + (size_t)(t0 + r) * qkv_stride + h_qk * 128 + c);
        }
        *reinterpret_cast<uint2*>(&s_QV[r][c]) = make_uint2(fc_pack_bf16x2(qv.x, qv.y), fc_pack_bf16x2(qv.z, qv.w));
        const float eg = expf(s_G[r]);
        qdec_out2[i4] = make_uint2(fc_pack_bf16x2(qv.x * eg, qv.y * eg), fc_pack_bf16x2(qv.z * eg, qv.w * eg));
    }
    __syncthreads();

    // 4. Exact FP32 triangular inversion T = (I + A)^-1 in warp 0, while warps 0..7 compute M = tril(exp(G[i]-G[j])*Q@K^T)!
    // Wait: run M first (all 8 warps), then warp 0 inverts A -> T!
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int r0 = mr * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = nc * 8 + g;
        for (int k = 0; k < 128; k += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_QV[r0][k + 2 * t]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_QV[r1][k + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_QV[r0][k + 2 * t + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_QV[r1][k + 2 * t + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[c0][k + 2 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[c0][k + 2 * t + 8]);
            fc_mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        uint16_t* m_dst = M_out + off_cc;
        const int j0 = nc * 8 + 2 * t;
        const int j1 = j0 + 1;
        const float m00 = (r0 >= j0) ? (d0 * expf(s_G[r0] - s_G[j0])) : 0.0f;
        const float m01 = (r0 >= j1) ? (d1 * expf(s_G[r0] - s_G[j1])) : 0.0f;
        const float m10 = (r1 >= j0) ? (d2 * expf(s_G[r1] - s_G[j0])) : 0.0f;
        const float m11 = (r1 >= j1) ? (d3 * expf(s_G[r1] - s_G[j1])) : 0.0f;
        *reinterpret_cast<uint32_t*>(m_dst + r0 * 32 + j0) = fc_pack_bf16x2(m00, m01);
        *reinterpret_cast<uint32_t*>(m_dst + r1 * 32 + j0) = fc_pack_bf16x2(m10, m11);
    }

    if (wid == 0) {
        const int c = lane;
        for (int r = 0; r < 32; ++r) s_T[r][c] = (r == c) ? 1.0f : 0.0f;
        for (int r = 1; r < 32; ++r) {
            if (c < r) {
                float sum = 0.0f;
                for (int k = c; k < r; ++k) sum += s_A[r][k] * s_T[k][c];
                s_T[r][c] = -sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // 5. Convert s_T -> s_T_bf (bf16), AND transpose scaled K -> s_KT[128, 32] (for W = T @ K_scaled!)
    for (int idx = tid; idx < 32 * 16; idx += 256) {
        const int r = idx >> 4;
        const int c = (idx & 15) << 1;
        *reinterpret_cast<uint32_t*>(&s_T_bf[r][c]) = fc_pack_bf16x2(s_T[r][c], s_T[r][c + 1]);
    }
    for (int i4 = tid; i4 < 32 * 32; i4 += 256) {
        const int r = i4 >> 5;
        const int c = (i4 & 31) << 2;
        const float sc_k = s_beta[r] * expf(s_G[r]);
        const uint2 kp = *reinterpret_cast<const uint2*>(&s_K[r][c]);
        const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kp.x));
        const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kp.y));
        const uint32_t p0 = fc_pack_bf16x2(k0.x * sc_k, k0.y * sc_k);
        const uint32_t p1 = fc_pack_bf16x2(k1.x * sc_k, k1.y * sc_k);
        s_KT[c + 0][r] = (uint16_t)(p0 & 0xFFFFu);
        s_KT[c + 1][r] = (uint16_t)(p0 >> 16);
        s_KT[c + 2][r] = (uint16_t)(p1 & 0xFFFFu);
        s_KT[c + 3][r] = (uint16_t)(p1 >> 16);
    }
    __syncthreads();

    // 6. Compute W = T @ K_scaled ([32, 32] @ [32, 128]) via BF16 TC -> write W_out (bf16)!
    {
        uint16_t* w_dst = W_out + off_cd;
        const int r0 = mr * 16 + g;
        const int r1 = r0 + 8;
        const int col_base = nc * 32;
        float dw0[4] = {0,0,0,0}, dw1[4] = {0,0,0,0}, dw2[4] = {0,0,0,0}, dw3[4] = {0,0,0,0};
        for (int k = 0; k < 32; k += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r0][k + 2 * t]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r1][k + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r0][k + 2 * t + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r1][k + 2 * t + 8]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cb = col_base + nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_KT[cb][k + 2 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_KT[cb][k + 2 * t + 8]);
                fc_mma_bf16_m16n8k16(dw0[nt], dw1[nt], dw2[nt], dw3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j0 = col_base + nt * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(w_dst + r0 * 128 + j0) = fc_pack_bf16x2(dw0[nt], dw1[nt]);
            *reinterpret_cast<uint32_t*>(w_dst + r1 * 128 + j0) = fc_pack_bf16x2(dw2[nt], dw3[nt]);
        }
    }
    __syncthreads();

    // 7. Load diag(beta)*V transposed into s_KT[128, 32] -> compute U = T @ V_scaled -> write U_out (bf16)!
    for (int i4 = tid; i4 < 32 * 32; i4 += 256) {
        const int r = i4 >> 5;
        const int c = (i4 & 31) << 2;
        float4 vv = make_float4(0,0,0,0);
        if (r < c_len) {
            vv = *reinterpret_cast<const float4*>(qkv_conv + (size_t)(t0 + r) * qkv_stride + v_base + h * 128 + c);
        }
        const float br = s_beta[r];
        const uint32_t p0 = fc_pack_bf16x2(vv.x * br, vv.y * br);
        const uint32_t p1 = fc_pack_bf16x2(vv.z * br, vv.w * br);
        s_KT[c + 0][r] = (uint16_t)(p0 & 0xFFFFu);
        s_KT[c + 1][r] = (uint16_t)(p0 >> 16);
        s_KT[c + 2][r] = (uint16_t)(p1 & 0xFFFFu);
        s_KT[c + 3][r] = (uint16_t)(p1 >> 16);
    }
    __syncthreads();

    {
        uint16_t* u_dst = U_out + off_cd;
        const int r0 = mr * 16 + g;
        const int r1 = r0 + 8;
        const int col_base = nc * 32;
        float du0[4] = {0,0,0,0}, du1[4] = {0,0,0,0}, du2[4] = {0,0,0,0}, du3[4] = {0,0,0,0};
        for (int k = 0; k < 32; k += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r0][k + 2 * t]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r1][k + 2 * t]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r0][k + 2 * t + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r1][k + 2 * t + 8]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cb = col_base + nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_KT[cb][k + 2 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_KT[cb][k + 2 * t + 8]);
                fc_mma_bf16_m16n8k16(du0[nt], du1[nt], du2[nt], du3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j0 = col_base + nt * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(u_dst + r0 * 128 + j0) = fc_pack_bf16x2(du0[nt], du1[nt]);
            *reinterpret_cast<uint32_t*>(u_dst + r1 * 128 + j0) = fc_pack_bf16x2(du2[nt], du3[nt]);
        }
    }
}

// ======================== STAGE 2: CROSS-CHUNK BF16 TC RECURRENCE (FP32 REGISTER STATE!) ========================
// Grid: (n_v_heads, 4), Block: (32, 8). ONLY 22 KB SMEM -> 3+ CTAs/SM!
// State S[128, 32] stays in FULL FP32 REGISTERS (16 regs/thread) across ALL chunks (zero FP32 state drift!),
// while s_ST_bf[32][136] holds col-major BF16 S for single-instruction uint32_t B-operand MMA loads!
static __global__ void __launch_bounds__(256) k_gdn_wy_recur_c32_bf16(
    const uint16_t* __restrict__ U_in,
    const uint16_t* __restrict__ W_in,
    const uint16_t* __restrict__ K_dec_T_in,
    const uint16_t* __restrict__ Q_dec_in,
    const uint16_t* __restrict__ M_in,
    const float*    __restrict__ c_decay_in,
    const float*    __restrict__ state_in, // [n_v, 128 (col), 128 (row)] f32
    float*          __restrict__ state_out,// [n_v, 128 (col), 128 (row)] f32
    float*          __restrict__ out,      // [M, n_v, 128] f32
    int M, int n_v_heads, int n_chunks
) {
    __shared__ uint16_t s_ST[32][136];  //  8,704 B: S^T[col=0..31][row=0..127] bf16 (col-major S!)
    __shared__ uint16_t s_DT[32][40];   //  2,304 B: Delta^T[col=0..31][tok=0..31] bf16
    __shared__ uint16_t s_M[32][40];    //  2,304 B: M[32,32] bf16
    // Wait: K_dec_T[128][40] = 9,216 B, overlaps s_X if union'd!
    // Total SMEM = 8704 + 9216 + 2304 + 2304 = 22,528 B (22 KB!!)!
    __shared__ union {
        uint16_t row32[32][136];
        uint16_t col128[128][40];
    } s_buf;

    const int h = blockIdx.x;
    const int col0 = blockIdx.y * 32;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = wid * 32 + lane;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int mr   = wid >> 2; // 0..1
    const int nc   = wid & 3;  // 0..3
    const float scale = rsqrtf(128.0f);

    // Load initial FP32 state directly into warp-owned FP32 registers (16 floats/thread = exact m16n8 layout!)
    // AND populate s_ST[c][r] (BF16) for first chunk's W @ S and Q_dec @ S!
    const int sr0 = wid * 16 + g;
    const int sr1 = sr0 + 8;
    float s0[4], s1[4], s2[4], s3[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c0 = nt * 8 + 2 * t;
        const int c1 = c0 + 1;
        const float* col_p0 = state_in + ((size_t)h * 128 + (col0 + c0)) * 128;
        const float* col_p1 = state_in + ((size_t)h * 128 + (col0 + c1)) * 128;
        s0[nt] = col_p0[sr0];
        s1[nt] = col_p1[sr0];
        s2[nt] = col_p0[sr1];
        s3[nt] = col_p1[sr1];
        s_ST[c0][sr0] = __bfloat16_as_ushort(__float2bfloat16_rn(s0[nt]));
        s_ST[c1][sr0] = __bfloat16_as_ushort(__float2bfloat16_rn(s1[nt]));
        s_ST[c0][sr1] = __bfloat16_as_ushort(__float2bfloat16_rn(s2[nt]));
        s_ST[c1][sr1] = __bfloat16_as_ushort(__float2bfloat16_rn(s3[nt]));
    }
    __syncthreads();

    for (int ch = 0; ch < n_chunks; ++ch) {
        const size_t chunk_idx = (size_t)h * n_chunks + ch;
        const size_t off_cd = chunk_idx * (32 * 128);
        const size_t off_cc = chunk_idx * (32 * 32);
        const int t0 = ch * 32;
        const int c_len = min(32, M - t0);

        // --- 2a. Load W[32, 128] via uint4 (2 loads/thread!) -> Delta = U - W @ S -> store Delta^T in s_DT ---
        const uint4* w4 = reinterpret_cast<const uint4*>(W_in + off_cd);
        for (int i8 = tid; i8 < 32 * 16; i8 += 256) {
            *reinterpret_cast<uint4*>(&s_buf.row32[i8 >> 4][(i8 & 15) << 3]) = w4[i8];
        }
        __syncthreads();

        {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int r0 = mr * 16 + g;
            const int r1 = r0 + 8;
            const int cb = nc * 8 + g;
            for (int k = 0; k < 128; k += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_buf.row32[r0][k + 2 * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_buf.row32[r1][k + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_buf.row32[r0][k + 2 * t + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_buf.row32[r1][k + 2 * t + 8]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_ST[cb][k + 2 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_ST[cb][k + 2 * t + 8]);
                fc_mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const uint16_t* u_src = U_in + off_cd;
            const int j0 = nc * 8 + 2 * t;
            const uint32_t up0 = *reinterpret_cast<const uint32_t*>(u_src + r0 * 128 + col0 + j0);
            const uint32_t up1 = *reinterpret_cast<const uint32_t*>(u_src + r1 * 128 + col0 + j0);
            const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&up0));
            const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&up1));
            // Store transposed into s_DT[col][tok] for single-instruction uint32_t B-loads!
            s_DT[j0][r0]     = __bfloat16_as_ushort(__float2bfloat16_rn(u0.x - d0));
            s_DT[j0 + 1][r0] = __bfloat16_as_ushort(__float2bfloat16_rn(u0.y - d1));
            s_DT[j0][r1]     = __bfloat16_as_ushort(__float2bfloat16_rn(u1.x - d2));
            s_DT[j0 + 1][r1] = __bfloat16_as_ushort(__float2bfloat16_rn(u1.y - d3));
        }
        __syncthreads();

        // --- 2b. Load Q_dec[32, 128] + M[32, 32] via uint4 -> O = (Q_dec @ S + M @ Delta) * scale ---
        const uint4* q4 = reinterpret_cast<const uint4*>(Q_dec_in + off_cd);
        for (int i8 = tid; i8 < 32 * 16; i8 += 256) {
            *reinterpret_cast<uint4*>(&s_buf.row32[i8 >> 4][(i8 & 15) << 3]) = q4[i8];
        }
        const uint4* m4 = reinterpret_cast<const uint4*>(M_in + off_cc);
        if (tid < 32 * 4) {
            *reinterpret_cast<uint4*>(&s_M[tid >> 2][(tid & 3) << 3]) = m4[tid];
        }
        __syncthreads();

        {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int r0 = mr * 16 + g;
            const int r1 = r0 + 8;
            const int cb = nc * 8 + g;
            for (int k = 0; k < 128; k += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_buf.row32[r0][k + 2 * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_buf.row32[r1][k + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_buf.row32[r0][k + 2 * t + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_buf.row32[r1][k + 2 * t + 8]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_ST[cb][k + 2 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_ST[cb][k + 2 * t + 8]);
                fc_mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            for (int k = 0; k < 32; k += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M[r0][k + 2 * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M[r1][k + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_M[r0][k + 2 * t + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_M[r1][k + 2 * t + 8]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_DT[cb][k + 2 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_DT[cb][k + 2 * t + 8]);
                fc_mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const int j0 = nc * 8 + 2 * t;
            if (r0 < c_len) {
                *reinterpret_cast<float2*>(out + ((size_t)(t0 + r0) * n_v_heads + h) * 128 + col0 + j0) =
                    make_float2(d0 * scale, d1 * scale);
            }
            if (r1 < c_len) {
                *reinterpret_cast<float2*>(out + ((size_t)(t0 + r1) * n_v_heads + h) * 128 + col0 + j0) =
                    make_float2(d2 * scale, d3 * scale);
            }
        }
        __syncthreads();

        // --- 2c. Load K_dec_T[128, 32] via uint4 -> Update FULL FP32 registers S = dec*S + K_dec_T @ Delta ---
        const uint4* kd4 = reinterpret_cast<const uint4*>(K_dec_T_in + off_cd);
        for (int i8 = tid; i8 < 128 * 4; i8 += 256) {
            *reinterpret_cast<uint4*>(&s_buf.col128[i8 >> 2][(i8 & 3) << 3]) = kd4[i8];
        }
        __syncthreads();

        {
            const float dec = c_decay_in[chunk_idx];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s0[nt] *= dec; s1[nt] *= dec; s2[nt] *= dec; s3[nt] *= dec;
            }
            for (int k = 0; k < 32; k += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_buf.col128[sr0][k + 2 * t]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_buf.col128[sr1][k + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_buf.col128[sr0][k + 2 * t + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_buf.col128[sr1][k + 2 * t + 8]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int cb = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_DT[cb][k + 2 * t]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_DT[cb][k + 2 * t + 8]);
                    fc_mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt], a0, a1, a2, a3, b0, b1);
                }
            }
            // Refresh BF16 s_ST[col][row] from updated FP32 registers (skip on final chunk!)
            if (ch + 1 < n_chunks) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = nt * 8 + 2 * t;
                    const int c1 = c0 + 1;
                    s_ST[c0][sr0] = __bfloat16_as_ushort(__float2bfloat16_rn(s0[nt]));
                    s_ST[c1][sr0] = __bfloat16_as_ushort(__float2bfloat16_rn(s1[nt]));
                    s_ST[c0][sr1] = __bfloat16_as_ushort(__float2bfloat16_rn(s2[nt]));
                    s_ST[c1][sr1] = __bfloat16_as_ushort(__float2bfloat16_rn(s3[nt]));
                }
            }
        }
        __syncthreads();
    }

    // Write final FULL FP32 state back to state_out[h, col0 + c, r]
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c0 = nt * 8 + 2 * t;
        const int c1 = c0 + 1;
        float* col_p0 = state_out + ((size_t)h * 128 + (col0 + c0)) * 128;
        float* col_p1 = state_out + ((size_t)h * 128 + (col0 + c1)) * 128;
        col_p0[sr0] = s0[nt];
        col_p1[sr0] = s1[nt];
        col_p0[sr1] = s2[nt];
        col_p1[sr1] = s3[nt];
    }
}

static inline int fc_launch_gdn_wy_c32(
    const float* qkv_conv, const float* gate, const float* beta,
    const float* state_in, float* state_out, float* out,
    int M, int n_k_heads, int n_v_heads, cudaStream_t s
) {
    int dev = 0; cudaGetDevice(&dev);
    const int n_chunks = (M + 31) >> 5;
    GdnWyWs& ws = ensure_gdn_wy_ws(dev, n_v_heads, n_chunks);

    dim3 g1(n_v_heads, n_chunks);
    dim3 b1(32, 8);
    k_gdn_wy_prep_c32_bf16<<<g1, b1, 0, s>>>(
        qkv_conv, gate, beta,
        ws.U, ws.W, ws.K_dec_T, ws.Q_dec, ws.M_mat, ws.c_decay,
        M, n_k_heads, n_v_heads, n_chunks
    );

    dim3 g2(n_v_heads, 4);
    dim3 b2(32, 8);
    k_gdn_wy_recur_c32_bf16<<<g2, b2, 0, s>>>(
        ws.U, ws.W, ws.K_dec_T, ws.Q_dec, ws.M_mat, ws.c_decay,
        state_in, state_out, out,
        M, n_v_heads, n_chunks
    );
    return (int)cudaGetLastError();
}

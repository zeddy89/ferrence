#include <cstring>
#include <cstdlib>
#include "ferrence_cuda.h"
#include "quant_common.cuh"

static size_t host_row_bytes(int t, int K) {
    switch (t) {
        case FC_TYPE_F32:    return (size_t)K * 4;
        case FC_TYPE_F16:
        case FC_TYPE_BF16:   return (size_t)K * 2;
        case FC_TYPE_Q5_1:   return (size_t)(K / 32) * 24;
        case FC_TYPE_Q8_0:   return (size_t)(K / 32) * 34;
        case FC_TYPE_IQ4_NL: return (size_t)(K / 32) * 18;
        case FC_TYPE_Q4_K:   return (size_t)(K / 256) * 144;
        case FC_TYPE_Q5_K:   return (size_t)(K / 256) * 176;
        case FC_TYPE_Q6_K:   return (size_t)(K / 256) * 210;
        default: return 0;
    }
}

// Per-device pre-allocated Q8_1 activation scratch (max 64 tokens x 8192 floats = 16384 blocks = 590 KB)
static FcBlockQ8_1* g_q8_1_buf[8] = { nullptr };
static FcBlockQ8_1* g_q8_1_moe_buf[8] = { nullptr };
static float*       g_shexp_scalar_dev[8] = { nullptr };

struct MoeGroupMeta {
    int32_t n_unique;
    int32_t exp_id[128];
    uint8_t count[128];
    uint8_t toks[128][8];
    uint8_t slots[128][8];
};

static MoeGroupMeta* g_moe_grp[8] = { nullptr };
static float*        g_moe_down_tmp[8] = { nullptr };
static int16_t*      g_xsum16_buf[8]     = { nullptr };
static int16_t*      g_xsum16_moe_buf[8] = { nullptr };

static void ensure_dev_scratch(int dev) {
    if (!g_q8_1_buf[dev]) {
        cudaSetDevice(dev);
        cudaMalloc(&g_q8_1_buf[dev], 64 * 512 * sizeof(FcBlockQ8_1));
        cudaMalloc(&g_q8_1_moe_buf[dev], 64 * 16 * 32 * sizeof(FcBlockQ8_1));
        cudaMalloc(&g_shexp_scalar_dev[dev], 4096 * sizeof(float));
        cudaMalloc(&g_moe_grp[dev], sizeof(MoeGroupMeta));
        cudaMalloc(&g_moe_down_tmp[dev], 128 * 4096 * sizeof(float));
        cudaMalloc(&g_xsum16_buf[dev],     64 * 1024 * sizeof(int16_t));
        cudaMalloc(&g_xsum16_moe_buf[dev], 64 * 16 * 64 * sizeof(int16_t));
    }
}

// Quantize x[M, K] FP32 -> Q8_1[M, K/32] (1 warp per 32-element block, 4 warps/CTA)
// Grid: (ceil((K/32)/4), M), Block: (32, 4)
__global__ void k_quantize_q8_1(
    const float* __restrict__ x,
    FcBlockQ8_1* __restrict__ out,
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
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * id);
    const float sum_f = fc_warp_sum((float)q);

    FcBlockQ8_1* dst = out + (size_t)tok * n_blocks_per_row + b;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->ds = __halves2half2(__float2half(d), __float2half(d * sum_f));
    }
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

static inline void launch_quant_q8_1_xsum16(const float* x, FcBlockQ8_1* out, int16_t* xs, int M, int K, cudaStream_t s) {
    int nb = K >> 5;
    dim3 block(32, 4);
    dim3 grid((nb + 3) / 4, M);
    k_quantize_q8_1_xsum16<<<grid, block, 0, s>>>(x, out, xs, nb);
}

// Wide __dp4a GEMV: 4 rows/CTA (Q8_0, Q4_K, Q5_K)
// Grid: (ceil(N/4), M), Block: (32, 4)
template <int TYPE>
__global__ void k_gemv_dp4a(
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
    const uint8_t* w_row = W + (size_t)row_idx * row_stride;
    const FcBlockQ8_1* qx_tok = qx + (size_t)tok_idx * (K >> 5);

    float val = 0.0f;
    if constexpr (TYPE == FC_TYPE_Q8_0)      val = fc_dp4a_q8_0_range(w_row, qx_tok, K, lane, 0, 1);
    else if constexpr (TYPE == FC_TYPE_Q4_K) val = fc_dp4a_q4_k_range(w_row, qx_tok, K, lane, 0, 1);
    else if constexpr (TYPE == FC_TYPE_Q5_K) val = fc_dp4a_q5_k_range(w_row, qx_tok, K, lane, 0, 1);
    else if constexpr (TYPE == FC_TYPE_Q6_K) val = fc_dp4a_q6_k_range(w_row, qx_tok, K, lane, 0, 1);

    if (lane == 0) {
        y[(size_t)tok_idx * N + row_idx] = val;
    }
}

// Narrow Split-K __dp4a GEMV: 1 CTA per output row, N_WARPS warps split K!
// Grid: (N, M), Block: (32, N_WARPS)
template <int TYPE, int N_WARPS>
__global__ void k_gemv_dp4a_splitk(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int N, int K
) {
    const int row_idx = blockIdx.x;
    if (row_idx >= N) return;
    const int tok_idx = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const uint8_t* w_row = W + (size_t)row_idx * row_stride;
    const FcBlockQ8_1* qx_tok = qx + (size_t)tok_idx * (K >> 5);

    float wsum = 0.0f;
    if constexpr (TYPE == FC_TYPE_Q8_0)      wsum = fc_dp4a_q8_0_range(w_row, qx_tok, K, lane, wid, N_WARPS);
    else if constexpr (TYPE == FC_TYPE_Q4_K) wsum = fc_dp4a_q4_k_range(w_row, qx_tok, K, lane, wid, N_WARPS);
    else if constexpr (TYPE == FC_TYPE_Q5_K) wsum = fc_dp4a_q5_k_range(w_row, qx_tok, K, lane, wid, N_WARPS);

    __shared__ float s_w[N_WARPS];
    if (lane == 0) s_w[wid] = wsum;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < N_WARPS; ++i) tot += s_w[i];
        y[(size_t)tok_idx * N + row_idx] = tot;
    }
}

// Narrow Split-K FP32 GEMV for F32/BF16/F16 (e.g. MoE router F32 [256x2048]!)
template <int N_WARPS>
__global__ void k_gemv_f32_splitk(
    const uint8_t* __restrict__ W,
    int ggml_type,
    size_t row_stride,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K
) {
    const int row_idx = blockIdx.x;
    if (row_idx >= N) return;
    const int tok_idx = blockIdx.y;
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const uint8_t* w_row = W + (size_t)row_idx * row_stride;
    const float* x_tok = x + (size_t)tok_idx * K;

    float acc = 0.0f;
    const int stride = N_WARPS * 32;
    if (ggml_type == FC_TYPE_F32) {
        const float* wf = (const float*)w_row;
        for (int i = wid * 32 + lane; i < K; i += stride) acc += wf[i] * x_tok[i];
    } else if (ggml_type == FC_TYPE_BF16) {
        const uint16_t* w16 = (const uint16_t*)w_row;
        for (int i = wid * 32 + lane; i < K; i += stride) acc += __uint_as_float(((uint32_t)w16[i]) << 16) * x_tok[i];
    } else if (ggml_type == FC_TYPE_F16) {
        const __half* w16 = (const __half*)w_row;
        for (int i = wid * 32 + lane; i < K; i += stride) acc += __half2float(w16[i]) * x_tok[i];
    }
    const float wsum = fc_warp_sum(acc);
    __shared__ float s_w[N_WARPS];
    if (lane == 0) s_w[wid] = wsum;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < N_WARPS; ++i) tot += s_w[i];
        y[(size_t)tok_idx * N + row_idx] = tot;
    }
}

// Wide FP32 fallback GEMV (Q6_K = 904 GB/s on 5080, 646 GB/s on 4080!, BF16, F16, F32, IQ4_NL)
__global__ void k_gemv(
    const uint8_t* __restrict__ W,
    int ggml_type,
    size_t row_stride,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K
) {
    const int row_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok_idx = blockIdx.y;
    if (row_idx >= N) return;
    const int lane = threadIdx.x;
    const float val = fc_warp_dot_row(W + (size_t)row_idx * row_stride, ggml_type, x + (size_t)tok_idx * K, K, lane);
    if (lane == 0) y[(size_t)tok_idx * N + row_idx] = val;
}

// Fused hc_up (__dp4a Q8_0!) + sigmoid gate + mean over hc streams
// Quantizes lo[256] directly into 8 Q8_1 blocks in shared memory -> ZERO extra kernel launch!
// Grid: (ceil(embd/4), M), Block: (32, 4)
__global__ void k_hc_up_pre_mix_dp4a(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int embd, int hc, int lr
) {
    __shared__ FcBlockQ8_1 s_qlo[8]; // lr = 256 -> 8 blocks = 288 bytes!
    const int tok = blockIdx.y;
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const float* lo_tok = lo + (size_t)tok * lr;

    // 4 warps quantize 8 blocks (2 blocks per warp) into shared memory in ~10 cycles!
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int b = wid + iter * 4;
        if (b < (lr >> 5)) {
            const float v = lo_tok[b * 32 + lane];
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            const float d  = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = __float2int_rn(v * id);
            s_qlo[b].qs[lane] = (int8_t)q;
            if (lane == 0) s_qlo[b].ds = __halves2half2(__float2half(d), __float2half(0.0f));
        }
    }
    __syncthreads();

    const int d_idx = blockIdx.x * blockDim.y + wid;
    if (d_idx >= embd) return;

    float sum = 0.0f;
    const size_t xn_base = (size_t)tok * hc * embd;
    for (int c = 0; c < hc; ++c) {
        const size_t row_idx = (size_t)c * embd + d_idx;
        const float gate_val = fc_dp4a_q8_0_range(W_up + row_idx * row_stride, s_qlo, lr, lane, 0, 1);
        if (lane == 0) {
            sum += xn[xn_base + row_idx] * fc_sigmoid(gate_val);
        }
    }
    if (lane == 0) {
        mixed[(size_t)tok * embd + d_idx] = sum / (float)hc;
    }
}

// Fused MoE top-K gate + up + SwiGLU using __dp4a Q8_1!
// Notice: qx[64] is only 2.3 KB (fits 100% in L1!), zero shared memory needed -> MAX occupancy!
// Grid: (ceil(inter/4), top_k, M), Block: (32, 4)
template <int GTYPE, int UTYPE>
__global__ void k_moe_gate_up_swiglu_dp4a(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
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
    if (exp_id < 0) return;
    const size_t exp_row_idx = (size_t)exp_id * inter + j;
    const FcBlockQ8_1* qx_tok = qx + (size_t)tok * (K >> 5);

    float g = 0.0f, u = 0.0f;
    if constexpr (GTYPE == FC_TYPE_Q4_K)      g = fc_dp4a_q4_k_range(W_gate + exp_row_idx * gate_row_bytes, qx_tok, K, lane, 0, 1);
    else if constexpr (GTYPE == FC_TYPE_Q5_K) g = fc_dp4a_q5_k_range(W_gate + exp_row_idx * gate_row_bytes, qx_tok, K, lane, 0, 1);
    else if constexpr (GTYPE == FC_TYPE_Q8_0) g = fc_dp4a_q8_0_range(W_gate + exp_row_idx * gate_row_bytes, qx_tok, K, lane, 0, 1);

    if constexpr (UTYPE == FC_TYPE_Q4_K)      u = fc_dp4a_q4_k_range(W_up + exp_row_idx * up_row_bytes, qx_tok, K, lane, 0, 1);
    else if constexpr (UTYPE == FC_TYPE_Q5_K) u = fc_dp4a_q5_k_range(W_up + exp_row_idx * up_row_bytes, qx_tok, K, lane, 0, 1);
    else if constexpr (UTYPE == FC_TYPE_Q8_0) u = fc_dp4a_q8_0_range(W_up + exp_row_idx * up_row_bytes, qx_tok, K, lane, 0, 1);

    if (lane == 0) {
        h_out[((size_t)tok * top_k + k_slot) * inter + j] = fc_silu(g) * u;
    }
}

// Fallback MoE gate+up for non-dp4a types (Q6_K etc.)
__global__ void k_moe_gate_up_swiglu_fb(
    const uint8_t* __restrict__ W_gate, int gate_type, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   int up_type,   size_t up_row_bytes,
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
    if (exp_id < 0) return;
    const size_t exp_row_idx = (size_t)exp_id * inter + j;
    const float* x_tok = x + (size_t)tok * K;
    const float g = fc_warp_dot_row(W_gate + exp_row_idx * gate_row_bytes, gate_type, x_tok, K, lane);
    const float u = fc_warp_dot_row(W_up   + exp_row_idx * up_row_bytes,   up_type,   x_tok, K, lane);
    if (lane == 0) h_out[((size_t)tok * top_k + k_slot) * inter + j] = fc_silu(g) * u;
}

__global__ void k_shexp_gate_scalar(
    const float* __restrict__ shexp_gate_w,
    const float* __restrict__ cur_x,
    float* __restrict__ out_scalar,
    int K
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float* x_tok = cur_x + (size_t)tok * K;
    float acc = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) acc += shexp_gate_w[i] * x_tok[i];
    acc = fc_warp_sum(acc);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += s_w[i];
        out_scalar[tok] = fc_sigmoid(tot);
    }
}

// Parallel 8-warp-per-output-row MoE down projection using __dp4a Q8_1 (Q5_K uses zero-idle 16-lane/sb path!)
template <int DTYPE>
__global__ void k_moe_down_combine_dp4a(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const FcBlockQ8_1* __restrict__ qh_in,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalar,
    float* __restrict__ y_out,
    int top_k, int N, int inter
) {
    const int j = blockIdx.x;
    if (j >= N) return;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const int k_slot = threadIdx.y;

    float contrib = 0.0f;
    if (k_slot < top_k) {
        const int exp_id = expert_ids[(size_t)tok * top_k + k_slot];
        if (exp_id >= 0) {
            const float w_exp = expert_weights[(size_t)tok * top_k + k_slot];
            const size_t row_idx = (size_t)exp_id * N + j;
            const FcBlockQ8_1* qh_vec = qh_in + ((size_t)tok * top_k + k_slot) * (inter >> 5);
            float dval = 0.0f;
            if constexpr (DTYPE == FC_TYPE_Q5_K)      dval = fc_dp4a_q5_k_range(W_down + row_idx * down_row_bytes, qh_vec, inter, lane, 0, 1);
            else if constexpr (DTYPE == FC_TYPE_Q4_K) dval = fc_dp4a_q4_k_range(W_down + row_idx * down_row_bytes, qh_vec, inter, lane, 0, 1);
            else if constexpr (DTYPE == FC_TYPE_Q5_1) dval = fc_dp4a_q5_1_range(W_down + row_idx * down_row_bytes, qh_vec, inter, lane, 0, 1);
            else if constexpr (DTYPE == FC_TYPE_Q8_0) dval = fc_dp4a_q8_0_range(W_down + row_idx * down_row_bytes, qh_vec, inter, lane, 0, 1);
            else if constexpr (DTYPE == FC_TYPE_Q6_K) dval = fc_dp4a_q6_k_range(W_down + row_idx * down_row_bytes, qh_vec, inter, lane, 0, 1);
            contrib = w_exp * dval;
        }
    }

    __shared__ float s_contrib[16];
    if (lane == 0 && k_slot < 16) s_contrib[k_slot] = contrib;
    __syncthreads();

    if (k_slot == 0 && lane == 0) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum += s_contrib[k];
        y_out[(size_t)tok * N + j] = sum + shexp_out[(size_t)tok * N + j] * shexp_gate_scalar[tok];
    }
}

__global__ void k_moe_down_combine_fb(
    const uint8_t* __restrict__ W_down, int down_type, size_t down_row_bytes,
    const float* __restrict__ h_in,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalar,
    float* __restrict__ y_out,
    int top_k, int N, int inter
) {
    const int j = blockIdx.x;
    if (j >= N) return;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const int k_slot = threadIdx.y;

    float contrib = 0.0f;
    if (k_slot < top_k) {
        const int exp_id = expert_ids[(size_t)tok * top_k + k_slot];
        if (exp_id >= 0) {
            const float w_exp = expert_weights[(size_t)tok * top_k + k_slot];
            const size_t row_idx = (size_t)exp_id * N + j;
            const float* h_vec = h_in + ((size_t)tok * top_k + k_slot) * inter;
            contrib = w_exp * fc_warp_dot_row(W_down + row_idx * down_row_bytes, down_type, h_vec, inter, lane);
        }
    }
    __shared__ float s_contrib[16];
    if (lane == 0 && k_slot < 16) s_contrib[k_slot] = contrib;
    __syncthreads();
    if (k_slot == 0 && lane == 0) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum += s_contrib[k];
        y_out[(size_t)tok * N + j] = sum + shexp_out[(size_t)tok * N + j] * shexp_gate_scalar[tok];
    }
}

// Fused shared expert gate+up+SwiGLU using __dp4a Q8_0!
__global__ void k_dense_gate_up_swiglu_dp4a_q8_0(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ h_out,
    int inter, int K
) {
    const int j = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok = blockIdx.y;
    if (j >= inter) return;
    const int lane = threadIdx.x;
    const FcBlockQ8_1* qx_tok = qx + (size_t)tok * (K >> 5);
    const float g = fc_dp4a_q8_0_range(W_gate + (size_t)j * gate_row_bytes, qx_tok, K, lane, 0, 1);
    const float u = fc_dp4a_q8_0_range(W_up   + (size_t)j * up_row_bytes,   qx_tok, K, lane, 0, 1);
    if (lane == 0) h_out[(size_t)tok * inter + j] = fc_silu(g) * u;
}

__global__ void k_dense_gate_up_swiglu_fb(
    const uint8_t* __restrict__ W_gate, int gate_type, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   int up_type,   size_t up_row_bytes,
    const float* __restrict__ x,
    float* __restrict__ h_out,
    int inter, int K
) {
    const int j = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok = blockIdx.y;
    if (j >= inter) return;
    const int lane = threadIdx.x;
    const float* x_tok = x + (size_t)tok * K;
    const float g = fc_warp_dot_row(W_gate + (size_t)j * gate_row_bytes, gate_type, x_tok, K, lane);
    const float u = fc_warp_dot_row(W_up   + (size_t)j * up_row_bytes,   up_type,   x_tok, K, lane);
    if (lane == 0) h_out[(size_t)tok * inter + j] = fc_silu(g) * u;
}

static inline void launch_quant_q8_1(const float* x, FcBlockQ8_1* out, int M, int K, cudaStream_t s) {
    const int nb = K >> 5;
    dim3 block(32, 4);
    dim3 grid((nb + 3) / 4, M);
    k_quantize_q8_1<<<grid, block, 0, s>>>(x, out, nb);
}


// Interleaved Q4_K gate+up dot product: reads qx[b] ONCE for BOTH W_gate and W_up!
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

// Interleaved Q4_K MoE gate+up+SwiGLU with register-reused Q8_1!
__global__ void k_moe_gate_up_q4k_pair(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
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
    if (exp_id < 0) return;
    const size_t exp_row_idx = (size_t)exp_id * inter + j;
    const FcBlockQ8_1* qx_tok = qx + (size_t)tok * (K >> 5);
    float g, u;
    fc_dp4a_q4_k_pair(W_gate + exp_row_idx * gate_row_bytes, W_up + exp_row_idx * up_row_bytes, qx_tok, K, lane, g, u);
    if (lane == 0) {
        h_out[((size_t)tok * top_k + k_slot) * inter + j] = fc_silu(g) * u;
    }
}

// Fused HC RMSNorm + inline Q8_1 quantization! Eliminates 81 k_quantize_q8_1 launches per token!
// Grid: (hc, M), Block: (256)  (embd = 2048 -> 64 blocks of 32 -> 8 warps each quantize 8 blocks!)
// HIP_V5A: Single-pass register-cached HC combine + RMSNorm + Q8_1 quantization!
template <bool DO_COMBINE>
__global__ void k_hc_norm_q8_1_v5a(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_out,
    FcBlockQ8_1* __restrict__ qx_out,
    int embd, int hc, float eps
) {
    const int c = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float* x = res_hc + ((size_t)tok * hc + c) * embd;
    const float* w = w_norm + (size_t)c * embd;
    float* out = xn_out + ((size_t)tok * hc + c) * embd;
    FcBlockQ8_1* q_dst = qx_out + ((size_t)tok * hc + c) * (embd >> 5);
    const float* bo = DO_COMBINE ? (block_out + (size_t)tok * embd) : nullptr;
    const float w_inj = DO_COMBINE ? (2.0f * fc_sigmoid(inject[(size_t)tok * hc + c])) : 0.0f;

    __shared__ float s_sum[8];
    if (embd == 2048) {
        float r[8];
        float ss = 0.0f;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int b = wid + it * 8;
            const int d = (b << 5) + lane;
            float v = x[d];
            if constexpr (DO_COMBINE) {
                v += bo[d] * w_inj;
                x[d] = v;
            }
            r[it] = v;
            ss += v * v;
        }
        ss = fc_warp_sum(ss);
        if (lane == 0) s_sum[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7];
            s_sum[0] = rsqrtf(tot / 2048.0f + eps);
        }
        __syncthreads();
        const float inv_rms = s_sum[0];
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int b = wid + it * 8;
            const int d = (b << 5) + lane;
            const float val = r[it] * inv_rms * w[d];
            out[d] = val;
            const float amax = fc_warp_max(fabsf(val));
            const float sc = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = __float2int_rn(val * id);
            const float sum_f = fc_warp_sum((float)q);
            q_dst[b].qs[lane] = (int8_t)q;
            if (lane == 0) q_dst[b].ds = __halves2half2(__float2half(sc), __float2half(sc * sum_f));
        }
        return;
    }
    if (embd == 2560) {
        float r[10];
        float ss = 0.0f;
#pragma unroll
        for (int it = 0; it < 10; ++it) {
            const int b = wid + it * 8;
            const int d = (b << 5) + lane;
            float v = x[d];
            if constexpr (DO_COMBINE) {
                v += bo[d] * w_inj;
                x[d] = v;
            }
            r[it] = v;
            ss += v * v;
        }
        ss = fc_warp_sum(ss);
        if (lane == 0) s_sum[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7];
            s_sum[0] = rsqrtf(tot / 2560.0f + eps);
        }
        __syncthreads();
        const float inv_rms = s_sum[0];
#pragma unroll
        for (int it = 0; it < 10; ++it) {
            const int b = wid + it * 8;
            const int d = (b << 5) + lane;
            const float val = r[it] * inv_rms * w[d];
            out[d] = val;
            const float amax = fc_warp_max(fabsf(val));
            const float sc = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = __float2int_rn(val * id);
            const float sum_f = fc_warp_sum((float)q);
            q_dst[b].qs[lane] = (int8_t)q;
            if (lane == 0) q_dst[b].ds = __halves2half2(__float2half(sc), __float2half(sc * sum_f));
        }
        return;
    }

    float ss = 0.0f;
    for (int d = tid; d < embd; d += blockDim.x) {
        float v = x[d];
        if constexpr (DO_COMBINE) { v += bo[d] * w_inj; x[d] = v; }
        ss += v * v;
    }
    ss = fc_warp_sum(ss);
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / (float)embd + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];
    const int nb = embd >> 5;
    for (int b = wid; b < nb; b += 8) {
        const int d = (b << 5) + lane;
        const float val = x[d] * inv_rms * w[d];
        out[d] = val;
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
        const float sc = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * id);
        const float sum_f = fc_warp_sum((float)q);
        q_dst[b].qs[lane] = (int8_t)q;
        if (lane == 0) q_dst[b].ds = __halves2half2(__float2half(sc), __float2half(sc * sum_f));
    }
}

// HIP_V5A: Super-fused shexp_gate_scalar + moe_down_reduce_combine + hc_combine + optional next_hc_norm_q8_1!
template <bool DO_NORM>
__global__ void k_moe_combine_hc_norm_q8_1(
    const float* __restrict__ tmp_out,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_w,
    const float* __restrict__ cur_x,
    float* __restrict__ res_hc,
    const float* __restrict__ inject,
    const float* __restrict__ next_w_norm,
    float* __restrict__ next_xn,
    FcBlockQ8_1* __restrict__ next_qx,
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
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int d = ((wid + it * 8) << 5) + lane;
        sg += shexp_gate_w[d] * cx[d];
    }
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
    const float* sh_p = shexp_out + (size_t)tok * embd;
    const float* tmp_base = tmp_out + (size_t)tok * 8 * embd;
    const float w_inj = 2.0f * fc_sigmoid(inject[(size_t)tok * hc + c]);

    float r[8];
    float ss = 0.0f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int b = wid + it * 8;
        const int d = (b << 5) + lane;
        float bo = tmp_base[0 * embd + d] + tmp_base[1 * embd + d]
                 + tmp_base[2 * embd + d] + tmp_base[3 * embd + d]
                 + tmp_base[4 * embd + d] + tmp_base[5 * embd + d]
                 + tmp_base[6 * embd + d] + tmp_base[7 * embd + d]
                 + sh_p[d] * sh_sc;
        float v = x[d] + bo * w_inj;
        x[d] = v;
        if constexpr (DO_NORM) {
            r[it] = v;
            ss += v * v;
        }
    }
    if constexpr (!DO_NORM) return;

    ss = fc_warp_sum(ss);
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7];
        s_inv_rms = rsqrtf(tot / 2048.0f + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    const float* w = next_w_norm + (size_t)c * embd;
    float* out = next_xn + ((size_t)tok * hc + c) * embd;
    FcBlockQ8_1* q_dst = next_qx + ((size_t)tok * hc + c) * (embd >> 5);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int b = wid + it * 8;
        const int d = (b << 5) + lane;
        const float val = r[it] * inv_rms * w[d];
        out[d] = val;
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
        const float sc = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * id);
        const float sum_f = fc_warp_sum((float)q);
        q_dst[b].qs[lane] = (int8_t)q;
        if (lane == 0) q_dst[b].ds = __halves2half2(__float2half(sc), __float2half(sc * sum_f));
    }
}

// HIP_V5A: Fused hc_scale_silu_split + quant_q8_1(lo)!
__global__ void k_hc_scale_silu_split_q8_1(
    const float* __restrict__ lo_inject,
    FcBlockQ8_1* __restrict__ qlo_out,
    float* __restrict__ inject_out,
    int lr, int hc, int has_inject
) {
    const int tok = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = has_inject ? (lr + hc) : lr;
    const float inv_hc = 1.0f / (float)hc;
    const float* src = lo_inject + (size_t)tok * stride;

    const int d = (wid << 5) + lane;
    const float val = fc_silu(src[d] * inv_hc);
    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float sc = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(val * id);
    const float sum_f = fc_warp_sum((float)q);
    FcBlockQ8_1* dst = qlo_out + (size_t)tok * (lr >> 5) + wid;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __halves2half2(__float2half(sc), __float2half(sc * sum_f));

    if (has_inject && inject_out != nullptr && wid == 0 && lane < hc) {
        inject_out[(size_t)tok * hc + lane] = src[lr + lane] * inv_hc;
    }
}

// Fused HC Mix (lr=256, hc=4, Q8_0 W_up, M=1..8):
// Collapses hc_scale_silu_split_q8_1 + hc_up_pre_mix_qlo + quantize_q8_1(cur->qx_cur) into ONE kernel!
template <int FIXED_M>
__global__ void k_hc_mix_fused_q8_1(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const float* __restrict__ lo_inject,
    const float* __restrict__ xn,
    float* __restrict__ inject_out,
    float* __restrict__ cur_out,
    FcBlockQ8_1* __restrict__ qx_cur_out,
    int embd, int has_inject
) {
    __shared__ FcBlockQ8_1 s_qlo[FIXED_M][8];
    __shared__ float s_mixed[FIXED_M][32];

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int stride = has_inject ? 260 : 256;
    const float inv_hc = 0.25f;

#pragma unroll
    for (int t = 0; t < FIXED_M; ++t) {
        const float* src = lo_inject + (size_t)t * stride;
        const float val = fc_silu(src[wid * 32 + lane] * inv_hc);
        const float amax = fc_warp_max(fabsf(val));
        const float sc = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        s_qlo[t][wid].qs[lane] = (int8_t)__float2int_rn(val * id);
        if (lane == 0) s_qlo[t][wid].ds = __halves2half2(__float2half(sc), __float2half(0.0f));
        if (blockIdx.x == 0 && has_inject && inject_out != nullptr && wid == 0 && lane < 4) {
            inject_out[(size_t)t * 4 + lane] = src[256 + lane] * inv_hc;
        }
    }
    __syncthreads();

    const int c = lane >> 3;
    const int b = lane & 7;
    const int d_base = blockIdx.x * 32;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int d_local = wid * 4 + r;
        const int d_idx = d_base + d_local;
        const size_t row_idx = (size_t)c * embd + d_idx;
        const uint8_t* blk = W_up + row_idx * row_stride + b * 34;
        const float dw = fc_load_f16_unaligned(blk);
        int qw[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) qw[k] = fc_load_i32_from_u16(blk + 2 + k * 4);
#pragma unroll
        for (int t = 0; t < FIXED_M; ++t) {
            const int* xp = (const int*)s_qlo[t][b].qs;
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = __dp4a(qw[k], xp[k], sumi);
            const float gate = fc_warp_sum8((dw * __low2float(s_qlo[t][b].ds)) * (float)sumi);
            float contrib = (b == 0) ? (xn[(size_t)t * 4 * embd + row_idx] * fc_sigmoid(gate)) : 0.0f;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
            contrib += __int_as_float(__builtin_amdgcn_permlane16(__float_as_int(contrib), __float_as_int(contrib), 0xfedcba98u, 0x76543210u, true, false));
            contrib += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(contrib), __float_as_int(contrib), 0x76543210u, 0xfedcba98u, true, false));
#else
            contrib += __shfl_xor_sync(0xffffffff, contrib, 8);
            contrib += __shfl_xor_sync(0xffffffff, contrib, 16);
#endif
            if (lane == 0) s_mixed[t][d_local] = contrib * inv_hc;
        }
    }
    __syncthreads();

    if (wid < FIXED_M) {
        const float val = s_mixed[wid][lane];
        cur_out[(size_t)wid * embd + d_base + lane] = val;
        if (qx_cur_out != nullptr) {
            const float amax = fc_warp_max(fabsf(val));
            const float sc = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = __float2int_rn(val * id);
            const float sum_f = fc_warp_sum((float)q);
            FcBlockQ8_1* dst = qx_cur_out + (size_t)wid * (embd >> 5) + blockIdx.x;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __halves2half2(__float2half(sc), __float2half(sc * sum_f));
        }
    }
}

// Fused HC Mix (lr=320, hc=4, Q8_0 W_up, M=1..8) for 177B qwen3.8-flash-next:
// Collapses hc_scale_silu_split_q8_1 + hc_up_pre_mix_qlo + quantize_q8_1(cur->qx_cur) into ONE kernel!
template <int FIXED_M>
__global__ void k_hc_mix_fused_q8_1_lr320(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const float* __restrict__ lo_inject,
    const float* __restrict__ xn,
    float* __restrict__ inject_out,
    float* __restrict__ cur_out,
    FcBlockQ8_1* __restrict__ qx_cur_out,
    int embd, int has_inject
) {
    const int d_base = blockIdx.x * 32;
    if (d_base >= embd) return;

    __shared__ FcBlockQ8_1 s_qlo[FIXED_M][10];
    __shared__ float s_mixed[FIXED_M][32];

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int stride = has_inject ? 324 : 320;
    const float inv_hc = 0.25f;

#pragma unroll
    for (int t = 0; t < FIXED_M; ++t) {
        const float* src = lo_inject + (size_t)t * stride;
        {
            const float val = fc_silu(src[wid * 32 + lane] * inv_hc);
            const float amax = fc_warp_max(fabsf(val));
            const float sc = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_qlo[t][wid].qs[lane] = (int8_t)__float2int_rn(val * id);
            if (lane == 0) s_qlo[t][wid].ds = __halves2half2(__float2half(sc), __float2half(0.0f));
        }
        if (wid < 2) {
            const int blk_idx = 8 + wid;
            const float val = fc_silu(src[blk_idx * 32 + lane] * inv_hc);
            const float amax = fc_warp_max(fabsf(val));
            const float sc = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_qlo[t][blk_idx].qs[lane] = (int8_t)__float2int_rn(val * id);
            if (lane == 0) s_qlo[t][blk_idx].ds = __halves2half2(__float2half(sc), __float2half(0.0f));
        }
        if (blockIdx.x == 0 && has_inject && inject_out != nullptr && wid == 0 && lane < 4) {
            inject_out[(size_t)t * 4 + lane] = src[320 + lane] * inv_hc;
        }
    }
    __syncthreads();

    const int c = lane >> 3;
    const int b = lane & 7;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int d_local = wid * 4 + r;
        const int d_idx = d_base + d_local;
        const size_t row_idx = (size_t)c * embd + d_idx;
        const uint8_t* row_ptr = W_up + row_idx * row_stride;
        const uint8_t* blk = row_ptr + b * 34;
        const float dw = fc_load_f16_unaligned(blk);
        int qw[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) qw[k] = fc_load_i32_from_u16(blk + 2 + k * 4);
        float dw2 = 0.0f;
        int qw2[8];
        if (b < 2) {
            const uint8_t* blk2 = row_ptr + (8 + b) * 34;
            dw2 = fc_load_f16_unaligned(blk2);
#pragma unroll
            for (int k = 0; k < 8; ++k) qw2[k] = fc_load_i32_from_u16(blk2 + 2 + k * 4);
        }
#pragma unroll
        for (int t = 0; t < FIXED_M; ++t) {
            const int* xp = (const int*)s_qlo[t][b].qs;
            int sumi = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sumi = __dp4a(qw[k], xp[k], sumi);
            float partial = (dw * __low2float(s_qlo[t][b].ds)) * (float)sumi;
            if (b < 2) {
                const int* xp2 = (const int*)s_qlo[t][8 + b].qs;
                int sumi2 = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sumi2 = __dp4a(qw2[k], xp2[k], sumi2);
                partial += (dw2 * __low2float(s_qlo[t][8 + b].ds)) * (float)sumi2;
            }
            const float gate = fc_warp_sum8(partial);
            float contrib = (b == 0) ? (xn[(size_t)t * 4 * embd + row_idx] * fc_sigmoid(gate)) : 0.0f;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
            contrib += __int_as_float(__builtin_amdgcn_permlane16(__float_as_int(contrib), __float_as_int(contrib), 0xfedcba98u, 0x76543210u, true, false));
            contrib += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(contrib), __float_as_int(contrib), 0x76543210u, 0xfedcba98u, true, false));
#else
            contrib += __shfl_xor_sync(0xffffffff, contrib, 8);
            contrib += __shfl_xor_sync(0xffffffff, contrib, 16);
#endif
            if (lane == 0) s_mixed[t][d_local] = contrib * inv_hc;
        }
    }
    __syncthreads();

    if (wid < FIXED_M) {
        const float val = s_mixed[wid][lane];
        cur_out[(size_t)wid * embd + d_base + lane] = val;
        if (qx_cur_out != nullptr) {
            const float amax = fc_warp_max(fabsf(val));
            const float sc = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = __float2int_rn(val * id);
            const float sum_f = fc_warp_sum((float)q);
            FcBlockQ8_1* dst = qx_cur_out + (size_t)wid * (embd >> 5) + blockIdx.x;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __halves2half2(__float2half(sc), __float2half(sc * sum_f));
        }
    }
}

// HIP_V5A: Branch-free pre-quantized hc_up_pre_mix for FIXED_M in {1,4,5,6,7,8}!
template <int FIXED_M>
__global__ void k_hc_up_pre_mix_qlo_tpl(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const FcBlockQ8_1* __restrict__ qlo,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int embd, int hc
) {
    const int d_idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (d_idx >= embd) return;
    const int lane = threadIdx.x;
    const int sub = lane & 3, b_in_w = lane >> 2;
    float my_sum = 0.0f;

    for (int c = 0; c < hc; ++c) {
        const size_t row_idx = (size_t)c * embd + d_idx;
        const uint8_t* blk = W_up + row_idx * row_stride + b_in_w * 34;
        const float d_w = __half2float(*(const __half*)blk);
        const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
        const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
        float my_gate = 0.0f;
#pragma unroll
        for (int t = 0; t < FIXED_M; ++t) {
            const FcBlockQ8_1* xb = qlo + t * 8 + b_in_w;
            const int* xp = (const int*)xb->qs;
            int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
            sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
            const float g = fc_warp_sum((d_w * __low2float(xb->ds)) * (float)sumi);
            if (lane == t) my_gate = g;
        }
        if (lane < FIXED_M) {
            my_sum += xn[(size_t)lane * hc * embd + row_idx] * fc_sigmoid(my_gate);
        }
    }
    if (lane < FIXED_M) {
        mixed[(size_t)lane * embd + d_idx] = my_sum * (1.0f / (float)hc);
    }
}

__global__ void k_hc_up_pre_mix_qlo_gen(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const FcBlockQ8_1* __restrict__ qlo,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int M, int embd, int hc, int lr
) {
    const int d_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int m0 = blockIdx.y * 8;
    if (d_idx >= embd || m0 >= M) return;
    const int m_cnt = min(8, M - m0);
    const int lane = threadIdx.x;
    const int sub = lane & 3, b_in_w = lane >> 2;
    const int nb_lr = lr >> 5;
    float my_sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t row_idx = (size_t)c * embd + d_idx;
        float acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (int b = b_in_w; b < nb_lr; b += 8) {
            const uint8_t* blk = W_up + row_idx * row_stride + b * 34;
            const float d_w = __half2float(*(const __half*)blk);
            const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
            const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
            for (int t = 0; t < m_cnt; ++t) {
                const FcBlockQ8_1* xb = qlo + (size_t)(m0 + t) * nb_lr + b;
                const int* xp = (const int*)xb->qs;
                int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                acc[t] += (d_w * __low2float(xb->ds)) * (float)sumi;
            }
        }
        float my_gate = 0.0f;
        for (int t = 0; t < m_cnt; ++t) {
            const float g = fc_warp_sum(acc[t]);
            if (lane == t) my_gate = g;
        }
        if (lane < m_cnt) {
            my_sum += xn[(size_t)(m0 + lane) * hc * embd + row_idx] * fc_sigmoid(my_gate);
        }
    }
    if (lane < m_cnt) {
        mixed[(size_t)(m0 + lane) * embd + d_idx] = my_sum * (1.0f / (float)hc);
    }
}

// HIP_V5A: Half-warp Q8_0 GEMM for K=512 (shexp_down 2048x512): 100% lane utilization!
template <int FIXED_M>
__global__ void k_q8_0_k512_halfwarp(
    const uint8_t* __restrict__ W, size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx, float* __restrict__ y, int N
) {
    const int lane = threadIdx.x;
    const int hw = lane >> 4;
    const int hl = lane & 15;
    const int row = (blockIdx.x * 4 + threadIdx.y) * 2 + hw;
    if (row >= N) return;
    const uint8_t* blk = W + (size_t)row * row_stride + hl * 34;
    const float dw = __half2float(*(const __half*)blk);
    int qw[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) qw[k] = fc_load_i32_from_u16(blk + 2 + k * 4);
#pragma unroll
    for (int t = 0; t < FIXED_M; ++t) {
        const FcBlockQ8_1* xb = qx + (size_t)t * 16 + hl;
        const int* xp = (const int*)xb->qs;
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sumi = __dp4a(qw[k], xp[k], sumi);
        float v = (dw * __low2float(xb->ds)) * (float)sumi;
        v = fc_warp_sum16(v);
        if (hl == 0) y[(size_t)t * N + row] = v;
    }
}

// Fused FP32->LDS-Q8_1 + half-warp Q8_0 K=512 GEMM (shexp_down 2048x512): skips k_quantize_q8_1!
template <int FIXED_M>
__global__ void k_q8_0_k512_halfwarp_f32(
    const uint8_t* __restrict__ W, size_t row_stride,
    const float* __restrict__ x, float* __restrict__ y, int N
) {
    __shared__ FcBlockQ8_1 s_qx[FIXED_M][16];
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    for (int idx = wid; idx < FIXED_M * 16; idx += 4) {
        const int t = idx >> 4;
        const int b = idx & 15;
        const float val = x[(size_t)t * 512 + b * 32 + lane];
        const float amax = fc_warp_max(fabsf(val));
        const float sc = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        s_qx[t][b].qs[lane] = (int8_t)__float2int_rn(val * id);
        if (lane == 0) s_qx[t][b].ds = __halves2half2(__float2half(sc), __float2half(0.0f));
    }
    __syncthreads();

    const int hw = lane >> 4;
    const int hl = lane & 15;
    const int row = (blockIdx.x * 4 + wid) * 2 + hw;
    if (row >= N) return;
    const uint8_t* blk = W + (size_t)row * row_stride + hl * 34;
    const float dw = fc_load_f16_unaligned(blk);
    int qw[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) qw[k] = fc_load_i32_from_u16(blk + 2 + k * 4);
#pragma unroll
    for (int t = 0; t < FIXED_M; ++t) {
        const int* xp = (const int*)s_qx[t][hl].qs;
        int sumi = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sumi = __dp4a(qw[k], xp[k], sumi);
        float v = fc_warp_sum16((dw * __low2float(s_qx[t][hl].ds)) * (float)sumi);
        if (hl == 0) y[(size_t)t * N + row] = v;
    }
}


// ======================== V5A: SINGLE-WEIGHT-READ BATCHED GEMM (M=2..8) ========================
// Reads each weight block ONCE from GDDR7/GDDR6X and dots against ALL M tokens in registers/L1!
// Cuts M=8 verify & prefill DRAM traffic by up to 8x!
// Grid: (ceil(N/4), ceil(M/8)), Block: (32, 4)
template <int TYPE, int TILE_M>
__global__ void k_gemm_dp4a_tile(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int m0 = blockIdx.y * TILE_M;
    if (row_idx >= N) return;
    const int m_cnt = min(TILE_M, M - m0);
    const int lane = threadIdx.x;
    const uint8_t* w_row = W + (size_t)row_idx * row_stride;
    const int nb_q8 = K >> 5;

    float acc[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if constexpr (TYPE == FC_TYPE_Q8_0) {
        const int sub = lane & 3;
        const int b_in_w = lane >> 2;
        if (m_cnt == TILE_M) {
            for (int b = b_in_w; b < nb_q8; b += 8) {
                const uint8_t* blk = w_row + b * 34;
                const float d_w = __half2float(*(const __half*)blk);
                const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
                const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
#pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    const FcBlockQ8_1* xb = qx + (size_t)(m0 + t) * nb_q8 + b;
                    const float d_x = __low2float(xb->ds);
                    const int* xp = (const int*)xb->qs;
                    int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                    sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                    acc[t] += (d_w * d_x) * (float)sumi;
                }
            }
        } else if (m_cnt == TILE_M - 1) {
            for (int b = b_in_w; b < nb_q8; b += 8) {
                const uint8_t* blk = w_row + b * 34;
                const float d_w = __half2float(*(const __half*)blk);
                const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
                const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
#pragma unroll
                for (int t = 0; t < TILE_M - 1; ++t) {
                    const FcBlockQ8_1* xb = qx + (size_t)(m0 + t) * nb_q8 + b;
                    const float d_x = __low2float(xb->ds);
                    const int* xp = (const int*)xb->qs;
                    int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                    sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                    acc[t] += (d_w * d_x) * (float)sumi;
                }
            }
        } else {
            for (int b = b_in_w; b < nb_q8; b += 8) {
                const uint8_t* blk = w_row + b * 34;
                const float d_w = __half2float(*(const __half*)blk);
                const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
                const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
                for (int t = 0; t < m_cnt; ++t) {
                    const FcBlockQ8_1* xb = qx + (size_t)(m0 + t) * nb_q8 + b;
                    const float d_x = __low2float(xb->ds);
                    const int* xp = (const int*)xb->qs;
                    int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                    sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                    acc[t] += (d_w * d_x) * (float)sumi;
                }
            }
        }
    } else if constexpr (TYPE == FC_TYPE_Q4_K) {
        const int nb = K >> 8;
        const int sub = lane & 7;
        const int c = sub >> 1;
        const int h32 = sub & 1;
        const int b_in_w = lane >> 3;
        if (m_cnt == TILE_M) {
            for (int b = b_in_w; b < nb; b += 4) {
                const uint8_t* blk = w_row + b * 144;
                const float2 dm = __half22float2(*(const __half2*)blk);
                uint8_t sc1, m1, sc2, m2;
                fc_get_scale_min_k4(2 * c + 0, blk + 4, sc1, m1);
                fc_get_scale_min_k4(2 * c + 1, blk + 4, sc2, m2);
                const uint32_t* qsp = (const uint32_t*)(blk + 16 + c * 32 + h32 * 16);
                const uint32_t v0 = qsp[0], v1 = qsp[1], v2 = qsp[2], v3 = qsp[3];
                const int ql0 = (int)(v0 & 0x0F0F0F0Fu), qh0 = (int)((v0 >> 4) & 0x0F0F0F0Fu);
                const int ql1 = (int)(v1 & 0x0F0F0F0Fu), qh1 = (int)((v1 >> 4) & 0x0F0F0F0Fu);
                const int ql2 = (int)(v2 & 0x0F0F0F0Fu), qh2 = (int)((v2 >> 4) & 0x0F0F0F0Fu);
                const int ql3 = (int)(v3 & 0x0F0F0F0Fu), qh3 = (int)((v3 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    const FcBlockQ8_1* x0 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 0;
                    const FcBlockQ8_1* x1 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 1;
                    const int* xp0 = ((const int*)x0->qs) + h32 * 4;
                    const int* xp1 = ((const int*)x1->qs) + h32 * 4;
                    int s0 = __dp4a(ql0, xp0[0], 0); s0 = __dp4a(ql1, xp0[1], s0); s0 = __dp4a(ql2, xp0[2], s0); s0 = __dp4a(ql3, xp0[3], s0);
                    int s1 = __dp4a(qh0, xp1[0], 0); s1 = __dp4a(qh1, xp1[1], s1); s1 = __dp4a(qh2, xp1[2], s1); s1 = __dp4a(qh3, xp1[3], s1);
                    const float2 ds0 = __half22float2(x0->ds);
                    const float2 ds1 = __half22float2(x1->ds);
                    acc[t] += dm.x * ((float)sc1 * ds0.x * (float)s0 + (float)sc2 * ds1.x * (float)s1);
                    if (h32 == 0) acc[t] -= dm.y * ((float)m1 * ds0.y + (float)m2 * ds1.y);
                }
            }
        } else {
            for (int b = b_in_w; b < nb; b += 4) {
                const uint8_t* blk = w_row + b * 144;
                const float2 dm = __half22float2(*(const __half2*)blk);
                uint8_t sc1, m1, sc2, m2;
                fc_get_scale_min_k4(2 * c + 0, blk + 4, sc1, m1);
                fc_get_scale_min_k4(2 * c + 1, blk + 4, sc2, m2);
                const uint32_t* qsp = (const uint32_t*)(blk + 16 + c * 32 + h32 * 16);
                const uint32_t v0 = qsp[0], v1 = qsp[1], v2 = qsp[2], v3 = qsp[3];
                const int ql0 = (int)(v0 & 0x0F0F0F0Fu), qh0 = (int)((v0 >> 4) & 0x0F0F0F0Fu);
                const int ql1 = (int)(v1 & 0x0F0F0F0Fu), qh1 = (int)((v1 >> 4) & 0x0F0F0F0Fu);
                const int ql2 = (int)(v2 & 0x0F0F0F0Fu), qh2 = (int)((v2 >> 4) & 0x0F0F0F0Fu);
                const int ql3 = (int)(v3 & 0x0F0F0F0Fu), qh3 = (int)((v3 >> 4) & 0x0F0F0F0Fu);
                for (int t = 0; t < m_cnt; ++t) {
                    const FcBlockQ8_1* x0 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 0;
                    const FcBlockQ8_1* x1 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 1;
                    const int* xp0 = ((const int*)x0->qs) + h32 * 4;
                    const int* xp1 = ((const int*)x1->qs) + h32 * 4;
                    int s0 = __dp4a(ql0, xp0[0], 0); s0 = __dp4a(ql1, xp0[1], s0); s0 = __dp4a(ql2, xp0[2], s0); s0 = __dp4a(ql3, xp0[3], s0);
                    int s1 = __dp4a(qh0, xp1[0], 0); s1 = __dp4a(qh1, xp1[1], s1); s1 = __dp4a(qh2, xp1[2], s1); s1 = __dp4a(qh3, xp1[3], s1);
                    const float2 ds0 = __half22float2(x0->ds);
                    const float2 ds1 = __half22float2(x1->ds);
                    acc[t] += dm.x * ((float)sc1 * ds0.x * (float)s0 + (float)sc2 * ds1.x * (float)s1);
                    if (h32 == 0) acc[t] -= dm.y * ((float)m1 * ds0.y + (float)m2 * ds1.y);
                }
            }
        }
    } else if constexpr (TYPE == FC_TYPE_Q6_K) {
        const int nb = K >> 8;
        const int sub = lane & 15;
        const int b_in_w = lane >> 4;
        const int half_idx = sub >> 3;
        const int q_grp = (sub >> 1) & 3;
        const int is = sub & 1;
        const int ql_off = half_idx * 64 + ((q_grp & 1) ? 32 : 0) + is * 16;
        const int qh_off = 128 + half_idx * 32 + is * 16;
        const int ql_shift = (q_grp >= 2) ? 4 : 0;
        const int qh_shift = 2 * q_grp;
        const int sc_idx = half_idx * 8 + is + 2 * q_grp;
        const int qx_off = half_idx * 4 + q_grp;
        for (int b = b_in_w; b < nb; b += 2) {
            const uint8_t* blk = w_row + b * 210;
            const float d = fc_load_f16_unaligned(blk + 208);
            const int8_t sc = ((const int8_t*)(blk + 192))[sc_idx];
            int q_u8[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t vl = (uint32_t)fc_load_i32_from_u16(blk + ql_off + u * 4);
                const uint32_t vh = (uint32_t)fc_load_i32_from_u16(blk + qh_off + u * 4);
                q_u8[u] = (int)(((vl >> ql_shift) & 0x0F0F0F0Fu) | (((vh >> qh_shift) & 0x03030303u) << 4));
            }
            for (int t = 0; t < m_cnt; ++t) {
                const FcBlockQ8_1* xblk = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + qx_off;
                const float d_x = __low2float(xblk->ds);
                const int* xp = ((const int*)xblk->qs) + is * 4;
                int sumi = 0;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    sumi = __dp4a(q_u8[u], xp[u], sumi);
                    sumi -= 32 * __dp4a(0x01010101, xp[u], 0);
                }
                acc[t] += (d * d_x * (float)sc) * (float)sumi;
            }
        }
    }

    if (m_cnt == TILE_M) {
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            const float v = fc_warp_sum(acc[t]);
            if (lane == 0) y[(size_t)(m0 + t) * N + row_idx] = v;
        }
    } else {
        for (int t = 0; t < m_cnt; ++t) {
            const float v = fc_warp_sum(acc[t]);
            if (lane == 0) y[(size_t)(m0 + t) * N + row_idx] = v;
        }
    }
}

// Single-weight-read batched F32/BF16 GEMM (for router F32 & PLE BF16 when M > 1!)
template <int TILE_M>
__global__ void k_gemm_f32_bf16_tile(
    const uint8_t* __restrict__ W,
    int ggml_type,
    size_t row_stride,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int m0 = blockIdx.y * TILE_M;
    if (row_idx >= N) return;
    const int m_cnt = min(TILE_M, M - m0);
    const int lane = threadIdx.x;
    const uint8_t* w_row = W + (size_t)row_idx * row_stride;

    float acc[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if (ggml_type == FC_TYPE_F32) {
        const float* wf = (const float*)w_row;
        for (int i = lane; i < K; i += 32) {
            const float wv = wf[i];
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < m_cnt) acc[t] += wv * x[(size_t)(m0 + t) * K + i];
            }
        }
    } else if (ggml_type == FC_TYPE_BF16) {
        const uint16_t* w16 = (const uint16_t*)w_row;
        for (int i = lane; i < K; i += 32) {
            const float wv = __uint_as_float(((uint32_t)w16[i]) << 16);
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < m_cnt) acc[t] += wv * x[(size_t)(m0 + t) * K + i];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < m_cnt) {
            const float v = fc_warp_sum(acc[t]);
            if (lane == 0) y[(size_t)(m0 + t) * N + row_idx] = v;
        }
    }
}


// ======================== V6: TILED M<=8 HC_UP + DENSE_GATE_UP + GROUPED MoE ========================



// V7E: Shared-memory qx tiled Q8_0 M<=8 GEMM (8 warps = 8 rows/CTA, 0 bank conflicts because 36B = 9 words coprime to 32!)
// Cuts qx L1/L2 traffic by 8x and doubles warp occupancy per CTA!
// Grid: (ceil(N/8), ceil(M/8)), Block: (32, 8)
__global__ void k_gemm_dp4a_q8_0_tile8_smem(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int wid = threadIdx.y;  // 0..7
    const int lane = threadIdx.x; // 0..31
    const int row_idx = blockIdx.x * 8 + wid;
    const int m0 = blockIdx.y * 8;
    const int m_cnt = min(8, M - m0);
    const int nb_q8 = K >> 5;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;
    const uint8_t* w_row = (row_idx < N) ? (W + (size_t)row_idx * row_stride) : nullptr;

    __shared__ FcBlockQ8_1 s_qx[8][8]; // 2,304 bytes

    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

    for (int b0 = 0; b0 < nb_q8; b0 += 8) {
        if (wid < m_cnt) {
            const int* src_i32 = (const int*)(qx + (size_t)(m0 + wid) * nb_q8 + b0);
            int* dst_i32 = (int*)s_qx[wid];
            dst_i32[lane]      = src_i32[lane];
            dst_i32[lane + 32] = src_i32[lane + 32];
            if (lane < 8) dst_i32[lane + 64] = src_i32[lane + 64];
        }
        __syncthreads();

        if (w_row != nullptr) {
            const uint8_t* blk = w_row + (b0 + b_in_w) * 34;
            const float d_w = __half2float(*(const __half*)blk);
            const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
            const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
            if (m_cnt == 8) {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const FcBlockQ8_1* xb = &s_qx[t][b_in_w];
                    const float d_x = __low2float(xb->ds);
                    const int* xp = (const int*)xb->qs;
                    int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                    sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                    acc[t] += (d_w * d_x) * (float)sumi;
                }
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < m_cnt) {
                        const FcBlockQ8_1* xb = &s_qx[t][b_in_w];
                        const float d_x = __low2float(xb->ds);
                        const int* xp = (const int*)xb->qs;
                        int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                        sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                        acc[t] += (d_w * d_x) * (float)sumi;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_idx < N) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < m_cnt) {
                const float val = fc_warp_sum(acc[t]);
                if (lane == 0) y[(size_t)(m0 + t) * N + row_idx] = val;
            }
        }
    }
}

// V6B: Split-K tiled M<=8 GEMM for narrow matrices (hc_down N=260 K=8192, attn_k/v N=256, beta/alpha N=64)!
// Keeps all 76-84 SMs saturated instead of launching only 16..65 CTAs!
template <int TYPE, int TILE_M, int WARPS>
__global__ void k_gemm_dp4a_tile_splitk(
    const uint8_t* __restrict__ W,
    size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x;
    const int m0 = blockIdx.y * TILE_M;
    if (row_idx >= N) return;
    const int m_cnt = min(TILE_M, M - m0);
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const uint8_t* w_row = W + (size_t)row_idx * row_stride;
    const int nb_q8 = K >> 5;

    float acc[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if constexpr (TYPE == FC_TYPE_Q8_0) {
        const int sub = lane & 3;
        const int b_in_w = lane >> 2;
        if (m_cnt == TILE_M) {
            for (int b = wid * 8 + b_in_w; b < nb_q8; b += WARPS * 8) {
                const uint8_t* blk = w_row + b * 34;
                const float d_w = __half2float(*(const __half*)blk);
                const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
                const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
#pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    const FcBlockQ8_1* xb = qx + (size_t)(m0 + t) * nb_q8 + b;
                    const float d_x = __low2float(xb->ds);
                    const int* xp = (const int*)xb->qs;
                    int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                    sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                    acc[t] += (d_w * d_x) * (float)sumi;
                }
            }
        } else if (m_cnt == TILE_M - 1) {
            for (int b = wid * 8 + b_in_w; b < nb_q8; b += WARPS * 8) {
                const uint8_t* blk = w_row + b * 34;
                const float d_w = __half2float(*(const __half*)blk);
                const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
                const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
#pragma unroll
                for (int t = 0; t < TILE_M - 1; ++t) {
                    const FcBlockQ8_1* xb = qx + (size_t)(m0 + t) * nb_q8 + b;
                    const float d_x = __low2float(xb->ds);
                    const int* xp = (const int*)xb->qs;
                    int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                    sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                    acc[t] += (d_w * d_x) * (float)sumi;
                }
            }
        } else {
            for (int b = wid * 8 + b_in_w; b < nb_q8; b += WARPS * 8) {
                const uint8_t* blk = w_row + b * 34;
                const float d_w = __half2float(*(const __half*)blk);
                const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
                const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
                for (int t = 0; t < m_cnt; ++t) {
                    const FcBlockQ8_1* xb = qx + (size_t)(m0 + t) * nb_q8 + b;
                    const float d_x = __low2float(xb->ds);
                    const int* xp = (const int*)xb->qs;
                    int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                    sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                    acc[t] += (d_w * d_x) * (float)sumi;
                }
            }
        }
    } else if constexpr (TYPE == FC_TYPE_Q4_K) {
        const int nb = K >> 8;
        const int sub = lane & 7;
        const int c = sub >> 1;
        const int h32 = sub & 1;
        const int b_in_w = lane >> 3;
        if (m_cnt == TILE_M) {
            for (int b = wid * 4 + b_in_w; b < nb; b += WARPS * 4) {
                const uint8_t* blk = w_row + b * 144;
                const float2 dm = __half22float2(*(const __half2*)blk);
                uint8_t sc1, m1, sc2, m2;
                fc_get_scale_min_k4(2 * c + 0, blk + 4, sc1, m1);
                fc_get_scale_min_k4(2 * c + 1, blk + 4, sc2, m2);
                const uint32_t* qsp = (const uint32_t*)(blk + 16 + c * 32 + h32 * 16);
                const uint32_t v0 = qsp[0], v1 = qsp[1], v2 = qsp[2], v3 = qsp[3];
                const int ql0 = (int)(v0 & 0x0F0F0F0Fu), qh0 = (int)((v0 >> 4) & 0x0F0F0F0Fu);
                const int ql1 = (int)(v1 & 0x0F0F0F0Fu), qh1 = (int)((v1 >> 4) & 0x0F0F0F0Fu);
                const int ql2 = (int)(v2 & 0x0F0F0F0Fu), qh2 = (int)((v2 >> 4) & 0x0F0F0F0Fu);
                const int ql3 = (int)(v3 & 0x0F0F0F0Fu), qh3 = (int)((v3 >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    const FcBlockQ8_1* x0 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 0;
                    const FcBlockQ8_1* x1 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 1;
                    const int* xp0 = ((const int*)x0->qs) + h32 * 4;
                    const int* xp1 = ((const int*)x1->qs) + h32 * 4;
                    int s0 = __dp4a(ql0, xp0[0], 0); s0 = __dp4a(ql1, xp0[1], s0); s0 = __dp4a(ql2, xp0[2], s0); s0 = __dp4a(ql3, xp0[3], s0);
                    int s1 = __dp4a(qh0, xp1[0], 0); s1 = __dp4a(qh1, xp1[1], s1); s1 = __dp4a(qh2, xp1[2], s1); s1 = __dp4a(qh3, xp1[3], s1);
                    const float2 ds0 = __half22float2(x0->ds);
                    const float2 ds1 = __half22float2(x1->ds);
                    acc[t] += dm.x * ((float)sc1 * ds0.x * (float)s0 + (float)sc2 * ds1.x * (float)s1);
                    if (h32 == 0) acc[t] -= dm.y * ((float)m1 * ds0.y + (float)m2 * ds1.y);
                }
            }
        } else {
            for (int b = wid * 4 + b_in_w; b < nb; b += WARPS * 4) {
                const uint8_t* blk = w_row + b * 144;
                const float2 dm = __half22float2(*(const __half2*)blk);
                uint8_t sc1, m1, sc2, m2;
                fc_get_scale_min_k4(2 * c + 0, blk + 4, sc1, m1);
                fc_get_scale_min_k4(2 * c + 1, blk + 4, sc2, m2);
                const uint32_t* qsp = (const uint32_t*)(blk + 16 + c * 32 + h32 * 16);
                const uint32_t v0 = qsp[0], v1 = qsp[1], v2 = qsp[2], v3 = qsp[3];
                const int ql0 = (int)(v0 & 0x0F0F0F0Fu), qh0 = (int)((v0 >> 4) & 0x0F0F0F0Fu);
                const int ql1 = (int)(v1 & 0x0F0F0F0Fu), qh1 = (int)((v1 >> 4) & 0x0F0F0F0Fu);
                const int ql2 = (int)(v2 & 0x0F0F0F0Fu), qh2 = (int)((v2 >> 4) & 0x0F0F0F0Fu);
                const int ql3 = (int)(v3 & 0x0F0F0F0Fu), qh3 = (int)((v3 >> 4) & 0x0F0F0F0Fu);
                for (int t = 0; t < m_cnt; ++t) {
                    const FcBlockQ8_1* x0 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 0;
                    const FcBlockQ8_1* x1 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 1;
                    const int* xp0 = ((const int*)x0->qs) + h32 * 4;
                    const int* xp1 = ((const int*)x1->qs) + h32 * 4;
                    int s0 = __dp4a(ql0, xp0[0], 0); s0 = __dp4a(ql1, xp0[1], s0); s0 = __dp4a(ql2, xp0[2], s0); s0 = __dp4a(ql3, xp0[3], s0);
                    int s1 = __dp4a(qh0, xp1[0], 0); s1 = __dp4a(qh1, xp1[1], s1); s1 = __dp4a(qh2, xp1[2], s1); s1 = __dp4a(qh3, xp1[3], s1);
                    const float2 ds0 = __half22float2(x0->ds);
                    const float2 ds1 = __half22float2(x1->ds);
                    acc[t] += dm.x * ((float)sc1 * ds0.x * (float)s0 + (float)sc2 * ds1.x * (float)s1);
                    if (h32 == 0) acc[t] -= dm.y * ((float)m1 * ds0.y + (float)m2 * ds1.y);
                }
            }
        }
    }

    __shared__ float s_acc[WARPS][TILE_M];
    if (m_cnt == TILE_M) {
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            float v = fc_warp_sum(acc[t]);
            if (lane == 0) s_acc[wid][t] = v;
        }
    } else {
        for (int t = 0; t < m_cnt; ++t) {
            float v = fc_warp_sum(acc[t]);
            if (lane == 0) s_acc[wid][t] = v;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < m_cnt) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += s_acc[w][lane];
        y[(size_t)(m0 + lane) * N + row_idx] = tot;
    }
}

template <int TILE_M, int WARPS>
__global__ void k_gemm_f32_bf16_tile_splitk(
    const uint8_t* __restrict__ W, int ggml_type, size_t row_stride,
    const float* __restrict__ x, float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x;
    const int m0 = blockIdx.y * TILE_M;
    if (row_idx >= N) return;
    const int m_cnt = min(TILE_M, M - m0);
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const uint8_t* w_row = W + (size_t)row_idx * row_stride;

    float acc[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    const int stride = WARPS * 32;
    const int start = wid * 32 + lane;
    if (ggml_type == FC_TYPE_F32) {
        const float* wf = (const float*)w_row;
        for (int k = start; k < K; k += stride) {
            const float wv = wf[k];
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < m_cnt) acc[t] += wv * x[(size_t)(m0 + t) * K + k];
            }
        }
    } else if (ggml_type == FC_TYPE_BF16) {
        const uint16_t* wb = (const uint16_t*)w_row;
        for (int k = start; k < K; k += stride) {
            const float wv = __uint_as_float(((uint32_t)wb[k]) << 16);
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < m_cnt) acc[t] += wv * x[(size_t)(m0 + t) * K + k];
            }
        }
    }

    __shared__ float s_acc[WARPS][TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < m_cnt) {
            float v = fc_warp_sum(acc[t]);
            if (lane == 0) s_acc[wid][t] = v;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < m_cnt) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += s_acc[w][lane];
        y[(size_t)(m0 + lane) * N + row_idx] = tot;
    }
}

template <int TILE_M, int WARPS>
__global__ void k_dense_gate_up_swiglu_dp4a_q8_0_tile_splitk(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ h_out,
    int M, int inter, int K
) {
    const int j = blockIdx.x;
    const int m0 = blockIdx.y * TILE_M;
    if (j >= inter) return;
    const int m_cnt = min(TILE_M, M - m0);
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int nb_q8 = K >> 5;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;

    const uint8_t* row_g = W_gate + (size_t)j * gate_row_bytes;
    const uint8_t* row_u = W_up   + (size_t)j * up_row_bytes;

    float acc_g[TILE_M], acc_u[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    if (m_cnt == TILE_M) {
        for (int b = wid * 8 + b_in_w; b < nb_q8; b += WARPS * 8) {
            const uint8_t* blkg = row_g + b * 34;
            const float dg = __half2float(*(const __half*)blkg);
            const int qg0 = fc_load_i32_from_u16(blkg + 2 + sub * 8);
            const int qg1 = fc_load_i32_from_u16(blkg + 2 + sub * 8 + 4);

            const uint8_t* blku = row_u + b * 34;
            const float du = __half2float(*(const __half*)blku);
            const int qu0 = fc_load_i32_from_u16(blku + 2 + sub * 8);
            const int qu1 = fc_load_i32_from_u16(blku + 2 + sub * 8 + 4);
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                const FcBlockQ8_1* xb = qx + (size_t)(m0 + t) * nb_q8 + b;
                const float d_x = __low2float(xb->ds);
                const int* xp = (const int*)xb->qs;
                const int x0 = xp[sub * 2 + 0];
                const int x1 = xp[sub * 2 + 1];
                int sg = __dp4a(qg0, x0, 0); sg = __dp4a(qg1, x1, sg);
                int su = __dp4a(qu0, x0, 0); su = __dp4a(qu1, x1, su);
                acc_g[t] += (dg * d_x) * (float)sg;
                acc_u[t] += (du * d_x) * (float)su;
            }
        }
    } else {
        for (int b = wid * 8 + b_in_w; b < nb_q8; b += WARPS * 8) {
            const uint8_t* blkg = row_g + b * 34;
            const float dg = __half2float(*(const __half*)blkg);
            const int qg0 = fc_load_i32_from_u16(blkg + 2 + sub * 8);
            const int qg1 = fc_load_i32_from_u16(blkg + 2 + sub * 8 + 4);

            const uint8_t* blku = row_u + b * 34;
            const float du = __half2float(*(const __half*)blku);
            const int qu0 = fc_load_i32_from_u16(blku + 2 + sub * 8);
            const int qu1 = fc_load_i32_from_u16(blku + 2 + sub * 8 + 4);
            for (int t = 0; t < m_cnt; ++t) {
                const FcBlockQ8_1* xb = qx + (size_t)(m0 + t) * nb_q8 + b;
                const float d_x = __low2float(xb->ds);
                const int* xp = (const int*)xb->qs;
                const int x0 = xp[sub * 2 + 0];
                const int x1 = xp[sub * 2 + 1];
                int sg = __dp4a(qg0, x0, 0); sg = __dp4a(qg1, x1, sg);
                int su = __dp4a(qu0, x0, 0); su = __dp4a(qu1, x1, su);
                acc_g[t] += (dg * d_x) * (float)sg;
                acc_u[t] += (du * d_x) * (float)su;
            }
        }
    }

    __shared__ float s_g[WARPS][TILE_M];
    __shared__ float s_u[WARPS][TILE_M];
    if (m_cnt == TILE_M) {
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            float vg = fc_warp_sum(acc_g[t]);
            float vu = fc_warp_sum(acc_u[t]);
            if (lane == 0) { s_g[wid][t] = vg; s_u[wid][t] = vu; }
        }
    } else {
        for (int t = 0; t < m_cnt; ++t) {
            float vg = fc_warp_sum(acc_g[t]);
            float vu = fc_warp_sum(acc_u[t]);
            if (lane == 0) { s_g[wid][t] = vg; s_u[wid][t] = vu; }
        }
    }
    __syncthreads();
    if (wid == 0 && lane < m_cnt) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) { g += s_g[w][lane]; u += s_u[w][lane]; }
        h_out[(size_t)(m0 + lane) * inter + j] = fc_silu(g) * u;
    }
}

// Tiled M<=8 hc_up_pre_mix: quantizes all M<=8 lo[256] vectors into smem ONCE, reads W_up ONCE for all M tokens!
// Cuts M=8 verify hc_up DRAM traffic by 8x (1.45 GB -> 181 MB)!
template <int TILE_M>
__global__ void k_hc_up_pre_mix_dp4a_tile(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int M, int embd, int hc, int lr
) {
    __shared__ FcBlockQ8_1 s_qlo[TILE_M][8]; // 8 * 8 * 36 = 2304 bytes!
    const int m0 = blockIdx.y * TILE_M;
    const int m_cnt = min(TILE_M, M - m0);
    const int wid = threadIdx.y;  // 0..3
    const int lane = threadIdx.x; // 0..31

    // 4 warps cooperatively quantize m_cnt * 8 blocks (up to 64 blocks -> 16 blocks/warp)
    const int total_blks = m_cnt * 8;
    for (int idx = wid; idx < total_blks; idx += 4) {
        const int t = idx >> 3;
        const int b = idx & 7;
        const float v = lo[(size_t)(m0 + t) * lr + b * 32 + lane];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        const float d  = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(v * id);
        s_qlo[t][b].qs[lane] = (int8_t)q;
        if (lane == 0) s_qlo[t][b].ds = __halves2half2(__float2half(d), __float2half(0.0f));
    }
    __syncthreads();

    const int d_idx = blockIdx.x * blockDim.y + wid;
    if (d_idx >= embd) return;

    float sum[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) sum[t] = 0.0f;

    const int sub = lane & 3;
    const int b_in_w = lane >> 2; // 0..7 -> ALL 8 blocks of lr=256 in ONE single step!

    for (int c = 0; c < hc; ++c) {
        const size_t row_idx = (size_t)c * embd + d_idx;
        const uint8_t* blk = W_up + row_idx * row_stride + b_in_w * 34;
        const float d_w = __half2float(*(const __half*)blk);
        const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
        const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < m_cnt) {
                const FcBlockQ8_1* xb = &s_qlo[t][b_in_w];
                const float d_x = __low2float(xb->ds);
                const int* xp = (const int*)xb->qs;
                int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                const float gate_val = fc_warp_sum((d_w * d_x) * (float)sumi);
                if (lane == 0) {
                    sum[t] += xn[(size_t)(m0 + t) * hc * embd + row_idx] * fc_sigmoid(gate_val);
                }
            }
        }
    }
    if (lane == 0) {
        const float inv_hc = 1.0f / (float)hc;
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (t < m_cnt) mixed[(size_t)(m0 + t) * embd + d_idx] = sum[t] * inv_hc;
        }
    }
}

// Tiled M<=8 dense gate+up+SwiGLU (Q8_0): reads W_gate & W_up ONCE for all M<=8 tokens!
// Cuts DFlash2 5-layer FFN DRAM traffic by 8x (1.07 GB -> 134 MB) AND target shexp by 8x (712 MB -> 89 MB)!
template <int TILE_M>
__global__ void k_dense_gate_up_swiglu_dp4a_q8_0_tile(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ h_out,
    int M, int inter, int K
) {
    const int j = blockIdx.x * blockDim.y + threadIdx.y;
    const int m0 = blockIdx.y * TILE_M;
    if (j >= inter) return;
    const int m_cnt = min(TILE_M, M - m0);
    const int lane = threadIdx.x;
    const int nb_q8 = K >> 5;
    const int sub = lane & 3;
    const int b_in_w = lane >> 2;

    const uint8_t* row_g = W_gate + (size_t)j * gate_row_bytes;
    const uint8_t* row_u = W_up   + (size_t)j * up_row_bytes;

    float acc_g[TILE_M], acc_u[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    if (m_cnt == TILE_M) {
        for (int b = b_in_w; b < nb_q8; b += 8) {
            const uint8_t* blkg = row_g + b * 34;
            const float dg = __half2float(*(const __half*)blkg);
            const int qg0 = fc_load_i32_from_u16(blkg + 2 + sub * 8);
            const int qg1 = fc_load_i32_from_u16(blkg + 2 + sub * 8 + 4);

            const uint8_t* blku = row_u + b * 34;
            const float du = __half2float(*(const __half*)blku);
            const int qu0 = fc_load_i32_from_u16(blku + 2 + sub * 8);
            const int qu1 = fc_load_i32_from_u16(blku + 2 + sub * 8 + 4);
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                const FcBlockQ8_1* xb = qx + (size_t)(m0 + t) * nb_q8 + b;
                const float dx = __low2float(xb->ds);
                const int* xp = (const int*)xb->qs;
                const int x0 = xp[sub * 2 + 0];
                const int x1 = xp[sub * 2 + 1];
                int sg = __dp4a(qg0, x0, 0); sg = __dp4a(qg1, x1, sg);
                int su = __dp4a(qu0, x0, 0); su = __dp4a(qu1, x1, su);
                acc_g[t] += (dg * dx) * (float)sg;
                acc_u[t] += (du * dx) * (float)su;
            }
        }
    } else {
        for (int b = b_in_w; b < nb_q8; b += 8) {
            const uint8_t* blkg = row_g + b * 34;
            const float dg = __half2float(*(const __half*)blkg);
            const int qg0 = fc_load_i32_from_u16(blkg + 2 + sub * 8);
            const int qg1 = fc_load_i32_from_u16(blkg + 2 + sub * 8 + 4);

            const uint8_t* blku = row_u + b * 34;
            const float du = __half2float(*(const __half*)blku);
            const int qu0 = fc_load_i32_from_u16(blku + 2 + sub * 8);
            const int qu1 = fc_load_i32_from_u16(blku + 2 + sub * 8 + 4);
            for (int t = 0; t < m_cnt; ++t) {
                const FcBlockQ8_1* xb = qx + (size_t)(m0 + t) * nb_q8 + b;
                const float dx = __low2float(xb->ds);
                const int* xp = (const int*)xb->qs;
                const int x0 = xp[sub * 2 + 0];
                const int x1 = xp[sub * 2 + 1];
                int sg = __dp4a(qg0, x0, 0); sg = __dp4a(qg1, x1, sg);
                int su = __dp4a(qu0, x0, 0); su = __dp4a(qu1, x1, su);
                acc_g[t] += (dg * dx) * (float)sg;
                acc_u[t] += (du * dx) * (float)su;
            }
        }
    }
    if (m_cnt == TILE_M) {
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            const float g = fc_warp_sum(acc_g[t]);
            const float u = fc_warp_sum(acc_u[t]);
            if (lane == 0) h_out[(size_t)(m0 + t) * inter + j] = fc_silu(g) * u;
        }
    } else {
        for (int t = 0; t < m_cnt; ++t) {
            const float g = fc_warp_sum(acc_g[t]);
            const float u = fc_warp_sum(acc_u[t]);
            if (lane == 0) h_out[(size_t)(m0 + t) * inter + j] = fc_silu(g) * u;
        }
    }
}

// Grouped unique-expert MoE for M<=8 (static grid -> 100% CUDA-Graph safe!)
// Deduplicates repeated experts across the 8 verify tokens so each unique expert's Q4_K/Q5_K weights are read ONCE!
// MoeGroupMeta declared at top of file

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
        } else {
            g   = fc_dp4a_q5_k_range(row_g, qx_tok, K, lane, 0, 1);
            u_v = fc_dp4a_q5_k_range(row_u, qx_tok, K, lane, 0, 1);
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


// V7A: ZERO-LOOP, ZERO-SPILL Grouped Unique-Expert MoE Down for M<=8, K=512 (Q5_K & Q6_K)!
// Reads each unique expert's W_down row ONCE into registers (16 lanes/super-block covers all 512 elements with NO loop!),
// dots against all tokens routing to that expert, and writes to deterministic 512KB L2-resident tmp buffer!
// Grid: (ceil(N/4), 64), Block: (32, 4) -> 100% static grid, 100% CUDA-Graph safe!
template <int DTYPE>
__global__ void k_moe_down_grouped_512_dp4a(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const FcBlockQ8_1* __restrict__ qh_in,
    const float* __restrict__ expert_weights,
    const MoeGroupMeta* __restrict__ meta,
    float* __restrict__ tmp_out, // [M * top_k, N]
    int top_k, int N
) {
    const int u = blockIdx.y;
    if (u >= meta->n_unique) return;
    const int j = blockIdx.x * blockDim.y + threadIdx.y;

    __shared__ int s_exp_id;
    __shared__ int s_cnt;
    __shared__ uint8_t s_toks[8];
    __shared__ uint8_t s_slots[8];
    __shared__ float s_wts[8];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid == 0) {
        s_exp_id = meta->exp_id[u];
        s_cnt = (int)meta->count[u];
    }
    if (tid < 8) {
        const uint8_t t = meta->toks[u][tid];
        const uint8_t sl = meta->slots[u][tid];
        s_toks[tid] = t;
        s_slots[tid] = sl;
        s_wts[tid] = (tid < (int)meta->count[u]) ? expert_weights[(size_t)t * top_k + sl] : 0.0f;
    }
    __syncthreads();

    if (j >= N) return;
    const int lane = threadIdx.x;
    const int exp_id = s_exp_id;
    const int cnt = s_cnt;
    const uint8_t* w_row = W_down + ((size_t)exp_id * N + j) * down_row_bytes;

    if constexpr (DTYPE == FC_TYPE_Q5_K) {
        const int b = lane >> 4;     // 0 or 1
        const int sub = lane & 15;
        const int c = sub >> 2;      // 0..3
        const int u_pair = sub & 3;  // 0..3
        const uint8_t* blk = w_row + b * 176;
        const float2 dm = __half22float2(*(const __half2*)blk);
        uint8_t sc1, m1, sc2, m2;
        fc_get_scale_min_k4(2 * c + 0, blk + 4, sc1, m1);
        fc_get_scale_min_k4(2 * c + 1, blk + 4, sc2, m2);
        const uint32_t* qhp = (const uint32_t*)(blk + 16);
        const uint32_t* qsp = (const uint32_t*)(blk + 48 + c * 32);
        const int sh0 = 2 * c, sh1 = 2 * c + 1;
        const int idx0 = u_pair * 2 + 0;
        const int idx1 = u_pair * 2 + 1;
        const uint32_t v0 = qsp[idx0], vh0 = qhp[idx0];
        const uint32_t v1 = qsp[idx1], vh1 = qhp[idx1];
        const int w00 = (int)((v0 & 0x0F0F0F0Fu) | (((vh0 >> sh0) & 0x01010101u) << 4));
        const int w01 = (int)(((v0 >> 4) & 0x0F0F0F0Fu) | (((vh0 >> sh1) & 0x01010101u) << 4));
        const int w10 = (int)((v1 & 0x0F0F0F0Fu) | (((vh1 >> sh0) & 0x01010101u) << 4));
        const int w11 = (int)(((v1 >> 4) & 0x0F0F0F0Fu) | (((vh1 >> sh1) & 0x01010101u) << 4));

        for (int i = 0; i < cnt; ++i) {
            const int flat_ts = (int)s_toks[i] * top_k + (int)s_slots[i];
            const FcBlockQ8_1* qh = qh_in + (size_t)flat_ts * 16;
            const FcBlockQ8_1* x0 = qh + b * 8 + 2 * c + 0;
            const FcBlockQ8_1* x1 = qh + b * 8 + 2 * c + 1;
            const int* xp0 = (const int*)x0->qs;
            const int* xp1 = (const int*)x1->qs;
            int sumi0 = __dp4a(w00, xp0[idx0], 0);
            sumi0     = __dp4a(w10, xp0[idx1], sumi0);
            int sumi1 = __dp4a(w01, xp1[idx0], 0);
            sumi1     = __dp4a(w11, xp1[idx1], sumi1);
            const float2 ds0 = __half22float2(x0->ds);
            const float2 ds1 = __half22float2(x1->ds);
            float acc = dm.x * ((float)sc1 * ds0.x * (float)sumi0 + (float)sc2 * ds1.x * (float)sumi1);
            if (u_pair == 0) acc -= dm.y * ((float)m1 * ds0.y + (float)m2 * ds1.y);
            const float dval = fc_warp_sum(acc);
            if (lane == 0) tmp_out[(size_t)flat_ts * N + j] = s_wts[i] * dval;
        }
    } else if constexpr (DTYPE == FC_TYPE_Q6_K) {
        const int sub = lane & 15;
        const int b = lane >> 4; // 0 or 1
        const int half_idx = sub >> 3;
        const int q_grp    = (sub >> 1) & 3;
        const int is       = sub & 1;
        const int ql_off   = half_idx * 64 + ((q_grp & 1) ? 32 : 0) + is * 16;
        const int qh_off   = 128 + half_idx * 32 + is * 16;
        const int ql_shift = (q_grp >= 2) ? 4 : 0;
        const int qh_shift = 2 * q_grp;
        const int sc_idx   = half_idx * 8 + is + 2 * q_grp;
        const int qx_off   = half_idx * 4 + q_grp;

        const uint8_t* blk = w_row + b * 210;
        const float d_sc = fc_load_f16_unaligned(blk + 208) * (float)((const int8_t*)(blk + 192))[sc_idx];
        int q0, q1, q2, q3;
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+0),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+0);  q0=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+4),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+4);  q1=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+8),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+8);  q2=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+12), vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+12); q3=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }

        for (int i = 0; i < cnt; ++i) {
            const int flat_ts = (int)s_toks[i] * top_k + (int)s_slots[i];
            const FcBlockQ8_1* xblk = qh_in + (size_t)flat_ts * 16 + b * 8 + qx_off;
            const float d_x = __low2float(xblk->ds);
            const int* xp = ((const int*)xblk->qs) + is * 4;
            const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            int sumi = __dp4a(q0, x0, 0);
            sumi     = __dp4a(q1, x1, sumi);
            sumi     = __dp4a(q2, x2, sumi);
            sumi     = __dp4a(q3, x3, sumi);
            int xsum = __dp4a(0x01010101, x0, 0);
            xsum     = __dp4a(0x01010101, x1, xsum);
            xsum     = __dp4a(0x01010101, x2, xsum);
            xsum     = __dp4a(0x01010101, x3, xsum);
            const float dval = fc_warp_sum((d_sc * d_x) * (float)(sumi - 32 * xsum));
            if (lane == 0) tmp_out[(size_t)flat_ts * N + j] = s_wts[i] * dval;
        }
    }
}

// Deterministic exact k=0..7 combine from 512KB L2-resident tmp_out + gated shared expert!
// Grid: (ceil(N/64), M), Block: (64)
__global__ void k_moe_down_reduce_combine(
    const float* __restrict__ tmp_out,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalar,
    float* __restrict__ y_out,
    int top_k, int N
) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (j >= N) return;
    float sum = 0.0f;
    const size_t base = (size_t)tok * top_k * N + j;
    for (int k = 0; k < top_k; ++k) {
        sum += tmp_out[base + (size_t)k * N];
    }
    y_out[(size_t)tok * N + j] = sum + shexp_out[(size_t)tok * N + j] * shexp_gate_scalar[tok];
}


// ======================== HIP V2A: RDNA 3.5 (gfx1151) BRANCH-FREE WAVE32 KERNELS ========================
typedef float fc_v4f __attribute__((ext_vector_type(4)));

// Precompute 16-element int8 half-block sums for Q8_1 -> eliminates 50% of v_dot4_i32_iu8 in Q6_K LM head & MoE down!
__global__ void k_compute_xsum16(const FcBlockQ8_1* __restrict__ qx, int16_t* __restrict__ xsum16, int nb_q8) {
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok = blockIdx.y;
    if (b >= nb_q8) return;
    const int lane = threadIdx.x;
    const FcBlockQ8_1* xb = qx + (size_t)tok * nb_q8 + b;
    int v = (int)xb->qs[lane];
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor(v, off, 16);
    if (lane == 0)  xsum16[((size_t)tok * nb_q8 + b) * 2 + 0] = (int16_t)v;
    if (lane == 16) xsum16[((size_t)tok * nb_q8 + b) * 2 + 1] = (int16_t)v;
}

// LDS-staged + xsum16 branch-free Q6_K GEMM (TILE_M=8, 8 warps/CTA = 8 rows/CTA, cached weight loads!)
// Grid: (ceil(N/8), ceil(M/8)), Block: (32, 8). Requires (K & 511) == 0 (nb even, e.g. K=2048 -> 4 iters).
__global__ void k_gemm_dp4a_q6_k_smem_xsum8(
    const uint8_t* __restrict__ W, size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    const int16_t* __restrict__ xsum16,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int wid = threadIdx.y;  // 0..7
    const int lane = threadIdx.x; // 0..31
    const int row_idx = blockIdx.x * 8 + wid;
    const int m0 = blockIdx.y * 8;
    const int m_cnt = min(8, M - m0);
    const int nb = K >> 8;
    const int nb_q8 = K >> 5;
    const uint8_t* w_row = (row_idx < N) ? (W + (size_t)row_idx * row_stride) : nullptr;

    const int sub = lane & 15;
    const int b_in_w = lane >> 4; // 0 or 1
    const int half_idx = sub >> 3;
    const int q_grp    = (sub >> 1) & 3;
    const int is       = sub & 1;
    const int ql_off   = half_idx * 64 + ((q_grp & 1) ? 32 : 0) + is * 16;
    const int qh_off   = 128 + half_idx * 32 + is * 16;
    const int ql_shift = (q_grp >= 2) ? 4 : 0;
    const int qh_shift = 2 * q_grp;
    const int sc_idx   = half_idx * 8 + is + 2 * q_grp;
    const int qx_off   = b_in_w * 8 + half_idx * 4 + q_grp; // 0..15 in 2-superblock LDS tile!
    const int xs_off   = qx_off * 2 + is;                    // 0..31

    __shared__ FcBlockQ8_1 s_qx[8][16];
    __shared__ int16_t     s_xs[8][32];

    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

    if (m_cnt == 8) {
        for (int b0 = 0; b0 < nb; b0 += 2) {
            const int* src_i32 = (const int*)(qx + (size_t)(m0 + wid) * nb_q8 + b0 * 8);
            int* dst_i32 = (int*)s_qx[wid];
            dst_i32[lane]       = src_i32[lane];
            dst_i32[lane + 32]  = src_i32[lane + 32];
            dst_i32[lane + 64]  = src_i32[lane + 64];
            dst_i32[lane + 96]  = src_i32[lane + 96];
            if (lane < 16) dst_i32[lane + 128] = src_i32[lane + 128];
            s_xs[wid][lane] = xsum16[((size_t)(m0 + wid) * nb_q8 + b0 * 8) * 2 + lane];
            __syncthreads();

            if (w_row != nullptr) {
                const uint8_t* blk = w_row + (b0 + b_in_w) * 210;
                const float d_sc = fc_load_f16_unaligned(blk + 208) * (float)((const int8_t*)(blk + 192))[sc_idx];
                int q0, q1, q2, q3;
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+0),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+0);  q0=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+4),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+4);  q1=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+8),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+8);  q2=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+12), vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+12); q3=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const FcBlockQ8_1* xblk = &s_qx[t][qx_off];
                    const int* xp = ((const int*)xblk->qs) + is * 4;
                    int sumi = __dp4a(q0, xp[0], 0);
                    sumi     = __dp4a(q1, xp[1], sumi);
                    sumi     = __dp4a(q2, xp[2], sumi);
                    sumi     = __dp4a(q3, xp[3], sumi);
                    acc[t] += (d_sc * __low2float(xblk->ds)) * (float)(sumi - 32 * (int)s_xs[t][xs_off]);
                }
            }
            __syncthreads();
        }
        if (w_row != nullptr) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float val = fc_warp_sum(acc[t]);
                if (lane == 0) y[(size_t)(m0 + t) * N + row_idx] = val;
            }
        }
    } else if (m_cnt == 7) {
        for (int b0 = 0; b0 < nb; b0 += 2) {
            if (wid < 7) {
                const int* src_i32 = (const int*)(qx + (size_t)(m0 + wid) * nb_q8 + b0 * 8);
                int* dst_i32 = (int*)s_qx[wid];
                dst_i32[lane]       = src_i32[lane];
                dst_i32[lane + 32]  = src_i32[lane + 32];
                dst_i32[lane + 64]  = src_i32[lane + 64];
                dst_i32[lane + 96]  = src_i32[lane + 96];
                if (lane < 16) dst_i32[lane + 128] = src_i32[lane + 128];
                s_xs[wid][lane] = xsum16[((size_t)(m0 + wid) * nb_q8 + b0 * 8) * 2 + lane];
            }
            __syncthreads();

            if (w_row != nullptr) {
                const uint8_t* blk = w_row + (b0 + b_in_w) * 210;
                const float d_sc = fc_load_f16_unaligned(blk + 208) * (float)((const int8_t*)(blk + 192))[sc_idx];
                int q0, q1, q2, q3;
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+0),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+0);  q0=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+4),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+4);  q1=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+8),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+8);  q2=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+12), vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+12); q3=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
#pragma unroll
                for (int t = 0; t < 7; ++t) {
                    const FcBlockQ8_1* xblk = &s_qx[t][qx_off];
                    const int* xp = ((const int*)xblk->qs) + is * 4;
                    int sumi = __dp4a(q0, xp[0], 0);
                    sumi     = __dp4a(q1, xp[1], sumi);
                    sumi     = __dp4a(q2, xp[2], sumi);
                    sumi     = __dp4a(q3, xp[3], sumi);
                    acc[t] += (d_sc * __low2float(xblk->ds)) * (float)(sumi - 32 * (int)s_xs[t][xs_off]);
                }
            }
            __syncthreads();
        }
        if (w_row != nullptr) {
#pragma unroll
            for (int t = 0; t < 7; ++t) {
                const float val = fc_warp_sum(acc[t]);
                if (lane == 0) y[(size_t)(m0 + t) * N + row_idx] = val;
            }
        }
    } else {
        for (int b0 = 0; b0 < nb; b0 += 2) {
            if (wid < m_cnt) {
                const int* src_i32 = (const int*)(qx + (size_t)(m0 + wid) * nb_q8 + b0 * 8);
                int* dst_i32 = (int*)s_qx[wid];
                dst_i32[lane]       = src_i32[lane];
                dst_i32[lane + 32]  = src_i32[lane + 32];
                dst_i32[lane + 64]  = src_i32[lane + 64];
                dst_i32[lane + 96]  = src_i32[lane + 96];
                if (lane < 16) dst_i32[lane + 128] = src_i32[lane + 128];
                s_xs[wid][lane] = xsum16[((size_t)(m0 + wid) * nb_q8 + b0 * 8) * 2 + lane];
            }
            __syncthreads();

            if (w_row != nullptr) {
                const uint8_t* blk = w_row + (b0 + b_in_w) * 210;
                const float d_sc = fc_load_f16_unaligned(blk + 208) * (float)((const int8_t*)(blk + 192))[sc_idx];
                int q0, q1, q2, q3;
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+0),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+0);  q0=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+4),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+4);  q1=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+8),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+8);  q2=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
                { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+12), vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+12); q3=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
                for (int t = 0; t < m_cnt; ++t) {
                    const FcBlockQ8_1* xblk = &s_qx[t][qx_off];
                    const int* xp = ((const int*)xblk->qs) + is * 4;
                    int sumi = __dp4a(q0, xp[0], 0);
                    sumi     = __dp4a(q1, xp[1], sumi);
                    sumi     = __dp4a(q2, xp[2], sumi);
                    sumi     = __dp4a(q3, xp[3], sumi);
                    acc[t] += (d_sc * __low2float(xblk->ds)) * (float)(sumi - 32 * (int)s_xs[t][xs_off]);
                }
            }
            __syncthreads();
        }
        if (w_row != nullptr) {
            for (int t = 0; t < m_cnt; ++t) {
                const float val = fc_warp_sum(acc[t]);
                if (lane == 0) y[(size_t)(m0 + t) * N + row_idx] = val;
            }
        }
    }
}

// Q6_K Grouped MoE Down (K=512 zero-loop) using precomputed xsum16 (50% fewer v_dot4!)
__global__ void k_moe_down_grouped_512_q6k_xsum(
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
    const int j = blockIdx.x * blockDim.y + threadIdx.y;

    __shared__ int s_exp_id, s_cnt;
    __shared__ uint8_t s_toks[8], s_slots[8];
    __shared__ float s_wts[8];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid == 0) { s_exp_id = meta->exp_id[u]; s_cnt = (int)meta->count[u]; }
    if (tid < 8) {
        const uint8_t t = meta->toks[u][tid], sl = meta->slots[u][tid];
        s_toks[tid] = t; s_slots[tid] = sl;
        s_wts[tid] = (tid < (int)meta->count[u]) ? expert_weights[(size_t)t * top_k + sl] : 0.0f;
    }
    __syncthreads();
    if (j >= N) return;

    const int lane = threadIdx.x;
    const uint8_t* w_row = W_down + ((size_t)s_exp_id * N + j) * down_row_bytes;
    const int sub = lane & 15, b = lane >> 4;
    const int half_idx = sub >> 3, q_grp = (sub >> 1) & 3, is = sub & 1;
    const int ql_off = half_idx * 64 + ((q_grp & 1) ? 32 : 0) + is * 16;
    const int qh_off = 128 + half_idx * 32 + is * 16;
    const int ql_shift = (q_grp >= 2) ? 4 : 0, qh_shift = 2 * q_grp;
    const int sc_idx = half_idx * 8 + is + 2 * q_grp, qx_off = half_idx * 4 + q_grp;

    const uint8_t* blk = w_row + b * 210;
    const float d_sc = fc_load_f16_unaligned(blk + 208) * (float)((const int8_t*)(blk + 192))[sc_idx];
    int q0, q1, q2, q3;
    { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+0),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+0);  q0=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
    { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+4),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+4);  q1=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
    { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+8),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+8);  q2=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
    { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+12), vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+12); q3=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }

    const int cnt = s_cnt;
    const int blk_off = b * 8 + qx_off;
    for (int i = 0; i < cnt; ++i) {
        const int flat_ts = (int)s_toks[i] * top_k + (int)s_slots[i];
        const size_t q_flat = (size_t)flat_ts * 16 + blk_off;
        const FcBlockQ8_1* xblk = qh_in + q_flat;
        const int* xp = ((const int*)xblk->qs) + is * 4;
        int sumi = __dp4a(q0, xp[0], 0);
        sumi     = __dp4a(q1, xp[1], sumi);
        sumi     = __dp4a(q2, xp[2], sumi);
        sumi     = __dp4a(q3, xp[3], sumi);
        const int xs = (int)xsum16_moe[q_flat * 2 + is];
        const float dval = fc_warp_sum((d_sc * __low2float(xblk->ds)) * (float)(sumi - 32 * xs));
        if (lane == 0) tmp_out[(size_t)flat_ts * N + j] = s_wts[i] * dval;
    }
}

// Branch-free vectorized float4 Split-K F32 GEMV/GEMM for MoE router (21 GB/s -> ~200 GB/s!)
template <int TILE_M, int WARPS>
__global__ void k_gemm_f32_tile_splitk_vec4(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x;
    const int m0 = blockIdx.y * TILE_M;
    if (row_idx >= N) return;
    const int m_cnt = min(TILE_M, M - m0);
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int K4 = K >> 2;
    const fc_v4f* wr = (const fc_v4f*)(W + (size_t)row_idx * K);

    float acc[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    const int stride = WARPS * 32;
    // HIP_V6A: LPDDR5X channel swizzle eliminates 2^13 row-stride channel camping (+55-79% BW on gfx1151!)
    const bool is_p2 = (K4 & (K4 - 1)) == 0;
    const int koff = is_p2 ? ((row_idx * 32) & (K4 - 1)) : 0;
    if (m_cnt == TILE_M) {
        for (int step = wid * 32 + lane; step < K4; step += stride) {
            const int k = is_p2 ? ((step + koff) & (K4 - 1)) : step;
            const fc_v4f wv = wr[k];
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                const fc_v4f xv = ((const fc_v4f*)(x + (size_t)(m0 + t) * K))[k];
                acc[t] += wv[0]*xv[0] + wv[1]*xv[1] + wv[2]*xv[2] + wv[3]*xv[3];
            }
        }
    } else if (m_cnt == 1) {
        const fc_v4f* xr = (const fc_v4f*)(x + (size_t)m0 * K);
        for (int step = wid * 32 + lane; step < K4; step += stride) {
            const int k = is_p2 ? ((step + koff) & (K4 - 1)) : step;
            const fc_v4f wv = wr[k];
            const fc_v4f xv = xr[k];
            acc[0] += wv[0]*xv[0] + wv[1]*xv[1] + wv[2]*xv[2] + wv[3]*xv[3];
        }
    } else {
        for (int step = wid * 32 + lane; step < K4; step += stride) {
            const int k = is_p2 ? ((step + koff) & (K4 - 1)) : step;
            const fc_v4f wv = wr[k];
            for (int t = 0; t < m_cnt; ++t) {
                const fc_v4f xv = ((const fc_v4f*)(x + (size_t)(m0 + t) * K))[k];
                acc[t] += wv[0]*xv[0] + wv[1]*xv[1] + wv[2]*xv[2] + wv[3]*xv[3];
            }
        }
    }

    __shared__ float s_acc[WARPS][TILE_M];
    if (m_cnt == TILE_M) {
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            float v = fc_warp_sum(acc[t]);
            if (lane == 0) s_acc[wid][t] = v;
        }
    } else {
        for (int t = 0; t < m_cnt; ++t) {
            float v = fc_warp_sum(acc[t]);
            if (lane == 0) s_acc[wid][t] = v;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < m_cnt) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += s_acc[w][lane];
        y[(size_t)(m0 + lane) * N + row_idx] = tot;
    }
}

// Branch-free fast hc_up_pre_mix for M<=8: 8 warps/CTA + 8-lane parallel xn loads & sigmoids
template <int TILE_M>
__global__ void k_hc_up_pre_mix_dp4a_tile_fast(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int M, int embd, int hc, int lr
) {
    __shared__ FcBlockQ8_1 s_qlo[TILE_M][8];
    const int m0 = blockIdx.y * TILE_M;
    const int m_cnt = min(TILE_M, M - m0);
    const int wid = threadIdx.y;  // 0..7
    const int lane = threadIdx.x; // 0..31

    if (wid < m_cnt) {
        const float* lo_t = lo + (size_t)(m0 + wid) * lr;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float v = lo_t[b * 32 + lane];
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
            const float d = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_qlo[wid][b].qs[lane] = (int8_t)__float2int_rn(v * id);
            if (lane == 0) s_qlo[wid][b].ds = __halves2half2(__float2half(d), __float2half(0.0f));
        }
    }
    __syncthreads();

    const int d_idx = blockIdx.x * 8 + wid;
    if (d_idx >= embd) return;

    const int sub = lane & 3;
    const int b_in_w = lane >> 2;
    float my_sum = 0.0f;

    if (m_cnt == TILE_M) {
        for (int c = 0; c < hc; ++c) {
            const size_t row_idx = (size_t)c * embd + d_idx;
            const uint8_t* blk = W_up + row_idx * row_stride + b_in_w * 34;
            const float d_w = __half2float(*(const __half*)blk);
            const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
            const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
            float my_gate = 0.0f;
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                const FcBlockQ8_1* xb = &s_qlo[t][b_in_w];
                const int* xp = (const int*)xb->qs;
                int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                const float g = fc_warp_sum((d_w * __low2float(xb->ds)) * (float)sumi);
                if (lane == t) my_gate = g;
            }
            if (lane < TILE_M) {
                my_sum += xn[(size_t)(m0 + lane) * hc * embd + row_idx] * fc_sigmoid(my_gate);
            }
        }
        if (lane < TILE_M) {
            mixed[(size_t)(m0 + lane) * embd + d_idx] = my_sum * (1.0f / (float)hc);
        }
    } else {
        for (int c = 0; c < hc; ++c) {
            const size_t row_idx = (size_t)c * embd + d_idx;
            const uint8_t* blk = W_up + row_idx * row_stride + b_in_w * 34;
            const float d_w = __half2float(*(const __half*)blk);
            const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
            const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
            float my_gate = 0.0f;
            for (int t = 0; t < m_cnt; ++t) {
                const FcBlockQ8_1* xb = &s_qlo[t][b_in_w];
                const int* xp = (const int*)xb->qs;
                int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
                sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
                const float g = fc_warp_sum((d_w * __low2float(xb->ds)) * (float)sumi);
                if (lane == t) my_gate = g;
            }
            if (lane < m_cnt) {
                my_sum += xn[(size_t)(m0 + lane) * hc * embd + row_idx] * fc_sigmoid(my_gate);
            }
        }
        if (lane < m_cnt) {
            mixed[(size_t)(m0 + lane) * embd + d_idx] = my_sum * (1.0f / (float)hc);
        }
    }
}


// ======================== HIP V3A: 2-ROW PIPELINED + COALESCED MOE DOWN (Q5_K & Q6_K, M=8 & M=1) ========================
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

// M=1 contiguous-expert 2-row pipelined MoE Down Q5_K & Q6_K (180-188 GB/s vs 116-145 GB/s!)

// ======================== 235-239 GB/s 0-LDS SPLIT-K=2 Q8_0 & BF16 GROUPED MoE (M=1..8) ========================
static __device__ __forceinline__ int4 fc_hip_load_i32x4_u16(const uint8_t* p) {
    int4 r;
    __builtin_memcpy(&r, p, 16);
    return r;
}

static __device__ __forceinline__ float fc_hip_dot_i8x16_f4(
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

static __device__ __forceinline__ uint4 fc_hip_ld16_nt(const uint8_t* ptr) {
    typedef uint32_t fc_nt_u32x4 __attribute__((ext_vector_type(4)));
    fc_nt_u32x4 v = __builtin_nontemporal_load((const fc_nt_u32x4*)ptr);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

static __device__ __forceinline__ float fc_hip_dot_bf16x8_f4(uint4 w, float4 xa, float4 xb, float acc) {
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

// 235 GB/s RDNA 3.5 Q8_0 grouped MoE gate+up+SwiGLU (M=1..8, K=2048, inter%2==0)
// Swapped grid=(M*top_k, inter/2) spreads CTAs across all 16 LPDDR5X channels!
__global__ void k_moe_gate_up_grouped_q8_0_splitk2(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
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

    const int row_in_cta = wid >> 1;
    const int khalf      = wid & 1;
    const int j = blockIdx.y * 2 + row_in_cta;
    if (j >= inter) return;

    const uint8_t* wg = W_gate + ((size_t)exp_id * inter + j) * gate_row_bytes + (size_t)khalf * 1088;
    const uint8_t* wu = W_up   + ((size_t)exp_id * inter + j) * up_row_bytes   + (size_t)khalf * 1088;

    const int b0_lane = lane >> 1; // 0..15 (2 blocks/lane = 32 blocks = 1024 elems/half)
    const int h16     = lane & 1;
    const int b_base  = khalf * 32;

    __shared__ float s_part_g[2][8];
    __shared__ float s_part_u[2][8];

    float ag[8], au[8];
    {
        const uint8_t* blk0 = wg + b0_lane * 34;
        const uint8_t* blk1 = wg + (b0_lane + 16) * 34;
        const float d0 = fc_load_f16_unaligned(blk0);
        const int4 w0  = fc_hip_load_i32x4_u16(blk0 + 2 + h16 * 16);
        const float d1 = fc_load_f16_unaligned(blk1);
        const int4 w1  = fc_hip_load_i32x4_u16(blk1 + 2 + h16 * 16);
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
    {
        const uint8_t* blk0 = wu + b0_lane * 34;
        const uint8_t* blk1 = wu + (b0_lane + 16) * 34;
        const float d0 = fc_load_f16_unaligned(blk0);
        const int4 w0  = fc_hip_load_i32x4_u16(blk0 + 2 + h16 * 16);
        const float d1 = fc_load_f16_unaligned(blk1);
        const int4 w1  = fc_hip_load_i32x4_u16(blk1 + 2 + h16 * 16);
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

// 237 GB/s RDNA 3.5 Q8_0 0-LDS grouped MoE down projection (M=1..8, inter=512, N%16==0)
__global__ void k_moe_down_grouped_512_q8_0_0lds(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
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
    const int b   = lane >> 1;
    const int h16 = lane & 1;
    const uint8_t* p0 = W_down + ((size_t)exp_id * N + j0) * down_row_bytes + (size_t)b * 34;
    const uint8_t* p1 = p0 + down_row_bytes;
    const uint8_t* p2 = p1 + down_row_bytes;
    const uint8_t* p3 = p2 + down_row_bytes;

    const float d0 = fc_load_f16_unaligned(p0), d1 = fc_load_f16_unaligned(p1);
    const float d2 = fc_load_f16_unaligned(p2), d3 = fc_load_f16_unaligned(p3);
    const int4 w0 = fc_hip_load_i32x4_u16(p0 + 2 + h16 * 16);
    const int4 w1 = fc_hip_load_i32x4_u16(p1 + 2 + h16 * 16);
    const int4 w2 = fc_hip_load_i32x4_u16(p2 + 2 + h16 * 16);
    const int4 w3 = fc_hip_load_i32x4_u16(p3 + 2 + h16 * 16);

    for (int c = 0; c < cnt; ++c) {
        const int flat = (int)gm->toks[u][c] * top_k + (int)gm->slots[u][c];
        const float* hc = h_in + (size_t)flat * 512 + b * 32 + h16 * 16;
        const float4 x0 = *(const float4*)(hc + 0);
        const float4 x1 = *(const float4*)(hc + 4);
        const float4 x2 = *(const float4*)(hc + 8);
        const float4 x3 = *(const float4*)(hc + 12);
        float a0 = fc_warp_sum(d0 * fc_hip_dot_i8x16_f4(w0, x0, x1, x2, x3));
        float a1 = fc_warp_sum(d1 * fc_hip_dot_i8x16_f4(w1, x0, x1, x2, x3));
        float a2 = fc_warp_sum(d2 * fc_hip_dot_i8x16_f4(w2, x0, x1, x2, x3));
        float a3 = fc_warp_sum(d3 * fc_hip_dot_i8x16_f4(w3, x0, x1, x2, x3));
        if (lane == 0) {
            const float w = expert_weights[flat];
            float* dst = tmp_out + (size_t)flat * N + j0;
            dst[0] = w * a0;
            dst[1] = w * a1;
            dst[2] = w * a2;
            dst[3] = w * a3;
        }
    }
}

// 235 GB/s RDNA 3.5 BF16 grouped MoE gate+up+SwiGLU (M=1..8, K=2048, inter%2==0)
// Reads exact FP32 x_fb directly via float4! Swapped grid=(M*top_k, inter/2).
__global__ void k_moe_gate_up_grouped_bf16_splitk2(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const float4* __restrict__ x_f32_4,
    const MoeGroupMeta* __restrict__ gm,
    float* __restrict__ h_out,
    int top_k, int inter
) {
    const int u    = blockIdx.x;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    if (u >= gm->n_unique) return;
    const int exp_id = gm->exp_id[u];
    const int cnt    = (int)gm->count[u];
    if (exp_id < 0 || cnt <= 0) return;

    const int row_in_cta = wid >> 1;
    const int khalf      = wid & 1;
    const int j = blockIdx.y * 2 + row_in_cta;
    if (j >= inter) return;

    const uint8_t* wg = W_gate + ((size_t)exp_id * inter + j) * gate_row_bytes + (size_t)khalf * 2048 + (size_t)lane * 16;
    const uint8_t* wu = W_up   + ((size_t)exp_id * inter + j) * up_row_bytes   + (size_t)khalf * 2048 + (size_t)lane * 16;
    const int x4_base = khalf * 256 + lane * 2;

    __shared__ float s_part_g[2][8];
    __shared__ float s_part_u[2][8];

    float ag[8], au[8];
    {
        const uint4 g0 = fc_hip_ld16_nt(wg + 0 * 512);
        const uint4 g1 = fc_hip_ld16_nt(wg + 1 * 512);
        const uint4 g2 = fc_hip_ld16_nt(wg + 2 * 512);
        const uint4 g3 = fc_hip_ld16_nt(wg + 3 * 512);
        for (int c = 0; c < cnt; ++c) {
            const float4* xc = x_f32_4 + (size_t)gm->toks[u][c] * 512 + x4_base;
            float s = 0.0f;
            s = fc_hip_dot_bf16x8_f4(g0, xc[0 * 64], xc[0 * 64 + 1], s);
            s = fc_hip_dot_bf16x8_f4(g1, xc[1 * 64], xc[1 * 64 + 1], s);
            s = fc_hip_dot_bf16x8_f4(g2, xc[2 * 64], xc[2 * 64 + 1], s);
            s = fc_hip_dot_bf16x8_f4(g3, xc[3 * 64], xc[3 * 64 + 1], s);
            ag[c] = fc_warp_sum(s);
            if (lane == 0 && khalf == 1) s_part_g[row_in_cta][c] = ag[c];
        }
    }
    {
        const uint4 u0 = fc_hip_ld16_nt(wu + 0 * 512);
        const uint4 u1 = fc_hip_ld16_nt(wu + 1 * 512);
        const uint4 u2 = fc_hip_ld16_nt(wu + 2 * 512);
        const uint4 u3 = fc_hip_ld16_nt(wu + 3 * 512);
        for (int c = 0; c < cnt; ++c) {
            const float4* xc = x_f32_4 + (size_t)gm->toks[u][c] * 512 + x4_base;
            float s = 0.0f;
            s = fc_hip_dot_bf16x8_f4(u0, xc[0 * 64], xc[0 * 64 + 1], s);
            s = fc_hip_dot_bf16x8_f4(u1, xc[1 * 64], xc[1 * 64 + 1], s);
            s = fc_hip_dot_bf16x8_f4(u2, xc[2 * 64], xc[2 * 64 + 1], s);
            s = fc_hip_dot_bf16x8_f4(u3, xc[3 * 64], xc[3 * 64 + 1], s);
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

// 239 GB/s RDNA 3.5 BF16 0-LDS grouped MoE down projection (M=1..8, inter=512, N%16==0)
__global__ void k_moe_down_grouped_512_bf16_vec(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const float* __restrict__ h_in,
    const float* __restrict__ expert_weights,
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
    const uint8_t* w0 = W_down + ((size_t)exp_id * N + j0) * down_row_bytes;
    const uint8_t* w1 = w0 + down_row_bytes;
    const uint8_t* w2 = w1 + down_row_bytes;
    const uint8_t* w3 = w2 + down_row_bytes;
    const size_t lo_off = (size_t)lane * 16;
    const size_t hi_off = 512 + lo_off;

    const uint4 r0_lo = fc_hip_ld16_nt(w0 + lo_off);
    const uint4 r0_hi = fc_hip_ld16_nt(w0 + hi_off);
    const uint4 r1_lo = fc_hip_ld16_nt(w1 + lo_off);
    const uint4 r1_hi = fc_hip_ld16_nt(w1 + hi_off);
    const uint4 r2_lo = fc_hip_ld16_nt(w2 + lo_off);
    const uint4 r2_hi = fc_hip_ld16_nt(w2 + hi_off);
    const uint4 r3_lo = fc_hip_ld16_nt(w3 + lo_off);
    const uint4 r3_hi = fc_hip_ld16_nt(w3 + hi_off);

    for (int c = 0; c < cnt; ++c) {
        const int flat = (int)gm->toks[u][c] * top_k + (int)gm->slots[u][c];
        const float* hc = h_in + (size_t)flat * 512;
        const float4 x0a = *(const float4*)(hc + lane * 8 + 0);
        const float4 x0b = *(const float4*)(hc + lane * 8 + 4);
        const float4 x1a = *(const float4*)(hc + 256 + lane * 8 + 0);
        const float4 x1b = *(const float4*)(hc + 256 + lane * 8 + 4);
        float a0 = fc_warp_sum(fc_hip_dot_bf16x8_f4(r0_hi, x1a, x1b, fc_hip_dot_bf16x8_f4(r0_lo, x0a, x0b, 0.0f)));
        float a1 = fc_warp_sum(fc_hip_dot_bf16x8_f4(r1_hi, x1a, x1b, fc_hip_dot_bf16x8_f4(r1_lo, x0a, x0b, 0.0f)));
        float a2 = fc_warp_sum(fc_hip_dot_bf16x8_f4(r2_hi, x1a, x1b, fc_hip_dot_bf16x8_f4(r2_lo, x0a, x0b, 0.0f)));
        float a3 = fc_warp_sum(fc_hip_dot_bf16x8_f4(r3_hi, x1a, x1b, fc_hip_dot_bf16x8_f4(r3_lo, x0a, x0b, 0.0f)));
        if (lane == 0) {
            const float w = expert_weights[flat];
            float* dst = tmp_out + (size_t)flat * N + j0;
            dst[0] = w * a0;
            dst[1] = w * a1;
            dst[2] = w * a2;
            dst[3] = w * a3;
        }
    }
}

// Grid: (N/16, top_k), Block: (32, 4) -> writes tmp_out[top_k, N], followed by k_moe_down_reduce_combine!
__global__ void k_moe_down_m1_pipe2_q5k(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const FcBlockQ8_1* __restrict__ qh_in,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    float* __restrict__ tmp_out,
    int N
) {
    const int k = blockIdx.y;
    if (k >= 8) return;
    const int lane = threadIdx.x, wid = threadIdx.y, tid = wid * 32 + lane;
    const int j_cta = blockIdx.x * 16, j0 = j_cta + wid * 4;
    const int exp_id = expert_ids[k];
    if (exp_id < 0) return;
    const float wt = expert_weights[k];
    __shared__ float s_out[16];

    const int b = lane >> 4, sub = lane & 15, c = sub >> 2, u_pair = sub & 3;
    const int sh0 = 2 * c, sh1 = 2 * c + 1;
    const int idx0 = u_pair * 2 + 0, idx1 = u_pair * 2 + 1;
    const uint8_t* w_exp = W_down + (size_t)exp_id * N * down_row_bytes;

    const FcBlockQ8_1* qh = qh_in + (size_t)k * 16 + b * 8 + 2 * c;
    const int* xp0 = (const int*)qh[0].qs;
    const int* xp1 = (const int*)qh[1].qs;
    const int x00 = xp0[idx0], x01 = xp0[idx1], x10 = xp1[idx0], x11 = xp1[idx1];
    const float2 ds0 = __half22float2(qh[0].ds), ds1 = __half22float2(qh[1].ds);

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

        int s0A = __dp4a((int)((vqA.x & 0x0F0F0F0Fu) | (((vhA.x >> sh0) & 0x01010101u) << 4)), x00, 0);
        s0A     = __dp4a((int)((vqA.y & 0x0F0F0F0Fu) | (((vhA.y >> sh0) & 0x01010101u) << 4)), x01, s0A);
        int s1A = __dp4a((int)(((vqA.x >> 4) & 0x0F0F0F0Fu) | (((vhA.x >> sh1) & 0x01010101u) << 4)), x10, 0);
        s1A     = __dp4a((int)(((vqA.y >> 4) & 0x0F0F0F0Fu) | (((vhA.y >> sh1) & 0x01010101u) << 4)), x11, s1A);
        float accA = dmA.x * ((float)sA1 * ds0.x * (float)s0A + (float)sA2 * ds1.x * (float)s1A);
        if (u_pair == 0) accA -= dmA.y * ((float)mA1 * ds0.y + (float)mA2 * ds1.y);

        int s0B = __dp4a((int)((vqB.x & 0x0F0F0F0Fu) | (((vhB.x >> sh0) & 0x01010101u) << 4)), x00, 0);
        s0B     = __dp4a((int)((vqB.y & 0x0F0F0F0Fu) | (((vhB.y >> sh0) & 0x01010101u) << 4)), x01, s0B);
        int s1B = __dp4a((int)(((vqB.x >> 4) & 0x0F0F0F0Fu) | (((vhB.x >> sh1) & 0x01010101u) << 4)), x10, 0);
        s1B     = __dp4a((int)(((vqB.y >> 4) & 0x0F0F0F0Fu) | (((vhB.y >> sh1) & 0x01010101u) << 4)), x11, s1B);
        float accB = dmB.x * ((float)sB1 * ds0.x * (float)s0B + (float)sB2 * ds1.x * (float)s1B);
        if (u_pair == 0) accB -= dmB.y * ((float)mB1 * ds0.y + (float)mB2 * ds1.y);

        const float dA = fc_warp_sum(accA), dB = fc_warp_sum(accB);
        if (lane == 0) { s_out[wid * 4 + pair * 2 + 0] = wt * dA; s_out[wid * 4 + pair * 2 + 1] = wt * dB; }
    }
    __syncthreads();
    if (tid < 16) tmp_out[(size_t)k * N + j_cta + tid] = s_out[tid];
}

__global__ void k_moe_down_m1_pipe2_q6k(
    const uint8_t* __restrict__ W_down, size_t down_row_bytes,
    const FcBlockQ8_1* __restrict__ qh_in,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    float* __restrict__ tmp_out,
    int N
) {
    const int k = blockIdx.y;
    if (k >= 8) return;
    const int lane = threadIdx.x, wid = threadIdx.y, tid = wid * 32 + lane;
    const int j_cta = blockIdx.x * 16, j0 = j_cta + wid * 4;
    const int exp_id = expert_ids[k];
    if (exp_id < 0) return;
    const float wt = expert_weights[k];
    __shared__ float s_out[16];

    const int sub = lane & 15, b = lane >> 4;
    const int half_idx = sub >> 3, q_grp = (sub >> 1) & 3, is = sub & 1;
    const int ql_off = half_idx * 64 + ((q_grp & 1) ? 32 : 0) + is * 16;
    const int qh_off = 128 + half_idx * 32 + is * 16;
    const int ql_shift = (q_grp >= 2) ? 4 : 0, qh_shift = 2 * q_grp;
    const int sc_idx = half_idx * 8 + is + 2 * q_grp;
    const int qx_off = b * 8 + half_idx * 4 + q_grp;

    const FcBlockQ8_1* xblk = qh_in + (size_t)k * 16 + qx_off;
    const int* xp = ((const int*)xblk->qs) + is * 4;
    const int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const float dx = __low2float(xblk->ds);
    int xsum = __dp4a(0x01010101, x0, 0); xsum = __dp4a(0x01010101, x1, xsum);
    xsum = __dp4a(0x01010101, x2, xsum); xsum = __dp4a(0x01010101, x3, xsum);
    const int xs32 = 32 * xsum;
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

        int sA = __dp4a(qA0, x0, 0); sA = __dp4a(qA1, x1, sA); sA = __dp4a(qA2, x2, sA); sA = __dp4a(qA3, x3, sA);
        int sB = __dp4a(qB0, x0, 0); sB = __dp4a(qB1, x1, sB); sB = __dp4a(qB2, x2, sB); sB = __dp4a(qB3, x3, sB);
        const float vA = fc_warp_sum((dA * dx) * (float)(sA - xs32));
        const float vB = fc_warp_sum((dB * dx) * (float)(sB - xs32));
        if (lane == 0) { s_out[wid * 4 + pair * 2 + 0] = wt * vA; s_out[wid * 4 + pair * 2 + 1] = wt * vB; }
    }
    __syncthreads();
    if (tid < 16) tmp_out[(size_t)k * N + j_cta + tid] = s_out[tid];
}


// ======================== HIP V3B: BF16 VEC8 (PLE 7.3x!), Q6_K OCC16, HC_UP QLO ========================
template <int FIXED_M>
__global__ void k_q6k_smem_xsum_tpl8w(
    const uint8_t* __restrict__ W, size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    const int16_t* __restrict__ xsum16,
    float* __restrict__ y,
    int N, int K
) {
    const int wid = threadIdx.y, lane = threadIdx.x;
    const int row_idx = blockIdx.x * 8 + wid;
    const int nb = K >> 8, nb_q8 = K >> 5;
    const uint8_t* w_row = (row_idx < N) ? (W + (size_t)row_idx * row_stride) : nullptr;

    const int sub = lane & 15, b_in_w = lane >> 4;
    const int half_idx = sub >> 3, q_grp = (sub >> 1) & 3, is = sub & 1;
    const int ql_off = half_idx * 64 + ((q_grp & 1) ? 32 : 0) + is * 16;
    const int qh_off = 128 + half_idx * 32 + is * 16;
    const int ql_shift = (q_grp >= 2) ? 4 : 0, qh_shift = 2 * q_grp;
    const int sc_idx = half_idx * 8 + is + 2 * q_grp;
    const int qx_off = b_in_w * 8 + half_idx * 4 + q_grp;
    const int xs_off = qx_off * 2 + is;

    __shared__ FcBlockQ8_1 s_qx[FIXED_M][16];
    __shared__ int16_t     s_xs[FIXED_M][32];
    float acc[FIXED_M];
#pragma unroll
    for (int t = 0; t < FIXED_M; ++t) acc[t] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 2) {
        if (wid < FIXED_M) {
            const int* src_i32 = (const int*)(qx + (size_t)wid * nb_q8 + b0 * 8);
            int* dst_i32 = (int*)s_qx[wid];
            dst_i32[lane] = src_i32[lane]; dst_i32[lane+32] = src_i32[lane+32];
            dst_i32[lane+64] = src_i32[lane+64]; dst_i32[lane+96] = src_i32[lane+96];
            if (lane < 16) dst_i32[lane+128] = src_i32[lane+128];
            s_xs[wid][lane] = xsum16[((size_t)wid * nb_q8 + b0 * 8) * 2 + lane];
        }
        __syncthreads();
        if (w_row != nullptr) {
            const uint8_t* blk = w_row + (b0 + b_in_w) * 210;
            const float d_sc = fc_load_f16_unaligned(blk + 208) * (float)((const int8_t*)(blk + 192))[sc_idx];
            int q0, q1, q2, q3;
            { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+0),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+0);  q0=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
            { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+4),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+4);  q1=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
            { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+8),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+8);  q2=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
            { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+12), vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+12); q3=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
#pragma unroll
            for (int t = 0; t < FIXED_M; ++t) {
                const FcBlockQ8_1* xblk = &s_qx[t][qx_off];
                const int* xp = ((const int*)xblk->qs) + is * 4;
                int sumi = __dp4a(q0, xp[0], 0); sumi = __dp4a(q1, xp[1], sumi);
                sumi = __dp4a(q2, xp[2], sumi); sumi = __dp4a(q3, xp[3], sumi);
                acc[t] += (d_sc * __low2float(xblk->ds)) * (float)(sumi - 32 * (int)s_xs[t][xs_off]);
            }
        }
        __syncthreads();
    }
    if (w_row != nullptr) {
#pragma unroll
        for (int t = 0; t < FIXED_M; ++t) {
            const float val = fc_warp_sum(acc[t]);
            if (lane == 0) y[(size_t)t * N + row_idx] = val;
        }
    }
}

// L0-resident direct Q6_K for M=7 (DFlash2 draft LM head: 207 GB/s, zero __syncthreads!)
template <int FIXED_M>
__global__ void k_q6k_direct_xsum_tpl(
    const uint8_t* __restrict__ W, size_t row_stride,
    const FcBlockQ8_1* __restrict__ qx,
    const int16_t* __restrict__ xsum16,
    float* __restrict__ y,
    int N, int K
) {
    const int row_idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (row_idx >= N) return;
    const int lane = threadIdx.x;
    const uint8_t* w_row = W + (size_t)row_idx * row_stride;
    const int nb = K >> 8, nb_q8 = K >> 5;
    const int sub = lane & 15, b_in_w = lane >> 4;
    const int half_idx = sub >> 3, q_grp = (sub >> 1) & 3, is = sub & 1;
    const int ql_off = half_idx * 64 + ((q_grp & 1) ? 32 : 0) + is * 16;
    const int qh_off = 128 + half_idx * 32 + is * 16;
    const int ql_shift = (q_grp >= 2) ? 4 : 0, qh_shift = 2 * q_grp;
    const int sc_idx = half_idx * 8 + is + 2 * q_grp;
    const int qx_off = half_idx * 4 + q_grp;

    float acc[FIXED_M];
#pragma unroll
    for (int t = 0; t < FIXED_M; ++t) acc[t] = 0.0f;

    for (int b = b_in_w; b < nb; b += 2) {
        const uint8_t* blk = w_row + b * 210;
        const float d_sc = fc_load_f16_unaligned(blk + 208) * (float)((const int8_t*)(blk + 192))[sc_idx];
        int q0, q1, q2, q3;
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+0),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+0);  q0=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+4),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+4);  q1=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+8),  vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+8);  q2=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        { uint32_t vl=(uint32_t)fc_load_i32_from_u16(blk+ql_off+12), vh=(uint32_t)fc_load_i32_from_u16(blk+qh_off+12); q3=(int)(((vl>>ql_shift)&0x0F0F0F0Fu)|(((vh>>qh_shift)&0x03030303u)<<4)); }
        const int blk_idx = b * 8 + qx_off;
#pragma unroll
        for (int t = 0; t < FIXED_M; ++t) {
            const size_t q_flat = (size_t)t * nb_q8 + blk_idx;
            const FcBlockQ8_1* xblk = qx + q_flat;
            const int* xp = ((const int*)xblk->qs) + is * 4;
            int sumi = __dp4a(q0, xp[0], 0); sumi = __dp4a(q1, xp[1], sumi);
            sumi = __dp4a(q2, xp[2], sumi); sumi = __dp4a(q3, xp[3], sumi);
            acc[t] += (d_sc * __low2float(xblk->ds)) * (float)(sumi - 32 * (int)xsum16[q_flat * 2 + is]);
        }
    }
#pragma unroll
    for (int t = 0; t < FIXED_M; ++t) {
        const float val = fc_warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * N + row_idx] = val;
    }
}

// Vectorized 128-bit BF16 Split-K GEMM (N<=512, K>=2048, K%8==0: hc_down_inject [260,8192], ssm_beta_alpha, QSA q/k!)
// Grid: (N, ceil(M/TILE_M)), Block: (32, WARPS) -> WARPS*32 threads/row with LPDDR5X channel swizzle + NT loads (225+ GB/s!)
template <int TILE_M, int WARPS>
__global__ void k_gemm_bf16_vec8_tile_splitk(
    const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x;
    const int m0 = blockIdx.y * TILE_M;
    if (row_idx >= N) return;
    const int m_cnt = min(TILE_M, M - m0);
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int K8 = K >> 3;
    const uint8_t* wr = (const uint8_t*)(W + (size_t)row_idx * K);

    float acc[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    const int stride = WARPS * 32;
    const bool is_p2 = (K8 & (K8 - 1)) == 0;
    const int koff = is_p2 ? ((row_idx * 16) & (K8 - 1)) : 0;

    if (m_cnt == TILE_M) {
        for (int step = wid * 32 + lane; step < K8; step += stride) {
            const int k = is_p2 ? ((step + koff) & (K8 - 1)) : step;
            const uint4 wv = fc_hip_ld16_nt(wr + (size_t)k * 16);
            const float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            const float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                const fc_v4f* xr = (const fc_v4f*)(x + (size_t)(m0 + t) * K);
                const fc_v4f x0 = xr[k * 2 + 0];
                const fc_v4f x1 = xr[k * 2 + 1];
                acc[t] = fmaf(w0, x0[0], acc[t]); acc[t] = fmaf(w1, x0[1], acc[t]);
                acc[t] = fmaf(w2, x0[2], acc[t]); acc[t] = fmaf(w3, x0[3], acc[t]);
                acc[t] = fmaf(w4, x1[0], acc[t]); acc[t] = fmaf(w5, x1[1], acc[t]);
                acc[t] = fmaf(w6, x1[2], acc[t]); acc[t] = fmaf(w7, x1[3], acc[t]);
            }
        }
    } else if (m_cnt == 1) {
        const fc_v4f* xr = (const fc_v4f*)(x + (size_t)m0 * K);
        float a0 = 0.0f;
        for (int step = wid * 32 + lane; step < K8; step += stride) {
            const int k = is_p2 ? ((step + koff) & (K8 - 1)) : step;
            const uint4 wv = fc_hip_ld16_nt(wr + (size_t)k * 16);
            const fc_v4f x0 = xr[k * 2 + 0];
            const fc_v4f x1 = xr[k * 2 + 1];
            a0 = fmaf(__uint_as_float((wv.x & 0xFFFFu) << 16), x0[0], a0);
            a0 = fmaf(__uint_as_float(wv.x & 0xFFFF0000u),     x0[1], a0);
            a0 = fmaf(__uint_as_float((wv.y & 0xFFFFu) << 16), x0[2], a0);
            a0 = fmaf(__uint_as_float(wv.y & 0xFFFF0000u),     x0[3], a0);
            a0 = fmaf(__uint_as_float((wv.z & 0xFFFFu) << 16), x1[0], a0);
            a0 = fmaf(__uint_as_float(wv.z & 0xFFFF0000u),     x1[1], a0);
            a0 = fmaf(__uint_as_float((wv.w & 0xFFFFu) << 16), x1[2], a0);
            a0 = fmaf(__uint_as_float(wv.w & 0xFFFF0000u),     x1[3], a0);
        }
        acc[0] = a0;
    } else {
        for (int step = wid * 32 + lane; step < K8; step += stride) {
            const int k = is_p2 ? ((step + koff) & (K8 - 1)) : step;
            const uint4 wv = fc_hip_ld16_nt(wr + (size_t)k * 16);
            const float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            const float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
            for (int t = 0; t < m_cnt; ++t) {
                const fc_v4f* xr = (const fc_v4f*)(x + (size_t)(m0 + t) * K);
                const fc_v4f x0 = xr[k * 2 + 0];
                const fc_v4f x1 = xr[k * 2 + 1];
                acc[t] = fmaf(w0, x0[0], acc[t]); acc[t] = fmaf(w1, x0[1], acc[t]);
                acc[t] = fmaf(w2, x0[2], acc[t]); acc[t] = fmaf(w3, x0[3], acc[t]);
                acc[t] = fmaf(w4, x1[0], acc[t]); acc[t] = fmaf(w5, x1[1], acc[t]);
                acc[t] = fmaf(w6, x1[2], acc[t]); acc[t] = fmaf(w7, x1[3], acc[t]);
            }
        }
    }

    __shared__ float s_part[WARPS][TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        float v = fc_warp_sum(acc[t]);
        if (lane == 0) s_part[wid][t] = v;
    }
    __syncthreads();
    if (wid == 0 && lane < m_cnt) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += s_part[w][lane];
        y[(size_t)(m0 + lane) * N + row_idx] = sum;
    }
}

// Vectorized 128-bit BF16 GEMM (8 BF16 per uint4 load -> 7.3x faster on PLE_KEY / PLE_VALUE!)
template <int TILE_M>
__global__ void k_gemm_bf16_vec8_tile(
    const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
    int M, int N, int K
) {
    const int row_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int m0 = blockIdx.y * TILE_M;
    if (row_idx >= N) return;
    const int m_cnt = min(TILE_M, M - m0);
    const int lane = threadIdx.x;
    const int K8 = K >> 3;
    const uint4* wr = (const uint4*)(W + (size_t)row_idx * K);

    float acc[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    // HIP_V6A: LPDDR5X channel swizzle for power-of-2 BF16 row stride (4096 B -> 145 -> 225 GB/s!)
    const bool is_p2 = (K8 & (K8 - 1)) == 0;
    const int koff = is_p2 ? ((row_idx * 16) & (K8 - 1)) : 0;
    if (m_cnt == TILE_M) {
        for (int step = lane; step < K8; step += 32) {
            const int k = is_p2 ? ((step + koff) & (K8 - 1)) : step;
            const uint4 wv = wr[k];
            const float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            const float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                const fc_v4f* xr = (const fc_v4f*)(x + (size_t)(m0 + t) * K);
                const fc_v4f x0 = xr[k * 2 + 0];
                const fc_v4f x1 = xr[k * 2 + 1];
                acc[t] += w0*x0[0] + w1*x0[1] + w2*x0[2] + w3*x0[3]
                        + w4*x1[0] + w5*x1[1] + w6*x1[2] + w7*x1[3];
            }
        }
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            const float v = fc_warp_sum(acc[t]);
            if (lane == 0) y[(size_t)(m0 + t) * N + row_idx] = v;
        }
    } else if (m_cnt == 1) {
        const fc_v4f* xr = (const fc_v4f*)(x + (size_t)m0 * K);
        float a0 = 0.0f;
        for (int step = lane; step < K8; step += 32) {
            const int k = is_p2 ? ((step + koff) & (K8 - 1)) : step;
            const uint4 wv = wr[k];
            const fc_v4f x0 = xr[k * 2 + 0];
            const fc_v4f x1 = xr[k * 2 + 1];
            a0 += __uint_as_float((wv.x & 0xFFFFu) << 16) * x0[0]
                + __uint_as_float(wv.x & 0xFFFF0000u)     * x0[1]
                + __uint_as_float((wv.y & 0xFFFFu) << 16) * x0[2]
                + __uint_as_float(wv.y & 0xFFFF0000u)     * x0[3]
                + __uint_as_float((wv.z & 0xFFFFu) << 16) * x1[0]
                + __uint_as_float(wv.z & 0xFFFF0000u)     * x1[1]
                + __uint_as_float((wv.w & 0xFFFFu) << 16) * x1[2]
                + __uint_as_float(wv.w & 0xFFFF0000u)     * x1[3];
        }
        const float v = fc_warp_sum(a0);
        if (lane == 0) y[(size_t)m0 * N + row_idx] = v;
    } else {
        for (int k = lane; k < K8; k += 32) {
            const uint4 wv = wr[k];
            const float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            const float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
            for (int t = 0; t < m_cnt; ++t) {
                const fc_v4f* xr = (const fc_v4f*)(x + (size_t)(m0 + t) * K);
                const fc_v4f x0 = xr[k * 2 + 0];
                const fc_v4f x1 = xr[k * 2 + 1];
                acc[t] += w0*x0[0] + w1*x0[1] + w2*x0[2] + w3*x0[3]
                        + w4*x1[0] + w5*x1[1] + w6*x1[2] + w7*x1[3];
            }
        }
        for (int t = 0; t < m_cnt; ++t) {
            const float v = fc_warp_sum(acc[t]);
            if (lane == 0) y[(size_t)(m0 + t) * N + row_idx] = v;
        }
    }
}

// Zero-sync pre-quantized hc_up_pre_mix for M==8 (no 256x redundant s_qlo quant + no __syncthreads!)
__global__ void k_hc_up_pre_mix_qlo_m8(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const FcBlockQ8_1* __restrict__ qlo,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int embd, int hc
) {
    const int d_idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (d_idx >= embd) return;
    const int lane = threadIdx.x;
    const int sub = lane & 3, b_in_w = lane >> 2;
    float my_sum = 0.0f;

    for (int c = 0; c < hc; ++c) {
        const size_t row_idx = (size_t)c * embd + d_idx;
        const uint8_t* blk = W_up + row_idx * row_stride + b_in_w * 34;
        const float d_w = __half2float(*(const __half*)blk);
        const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
        const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
        float my_gate = 0.0f;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const FcBlockQ8_1* xb = qlo + t * 8 + b_in_w;
            const int* xp = (const int*)xb->qs;
            int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
            sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
            const float g = fc_warp_sum((d_w * __low2float(xb->ds)) * (float)sumi);
            if (lane == t) my_gate = g;
        }
        if (lane < 8) {
            my_sum += xn[(size_t)lane * hc * embd + row_idx] * fc_sigmoid(my_gate);
        }
    }
    if (lane < 8) {
        mixed[(size_t)lane * embd + d_idx] = my_sum * (1.0f / (float)hc);
    }
}


// Tiled M<=8 dense gate+up+SwiGLU (Q4_K): for Q4_K_M DFlash2 draft model! Branch-free M==8 with uint4 loads!
template <int TILE_M>
__global__ void k_dense_gate_up_swiglu_dp4a_q4_k_tile(
    const uint8_t* __restrict__ W_gate, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   size_t up_row_bytes,
    const FcBlockQ8_1* __restrict__ qx,
    float* __restrict__ h_out,
    int M, int inter, int K
) {
    const int j = blockIdx.x * blockDim.y + threadIdx.y;
    const int m0 = blockIdx.y * TILE_M;
    if (j >= inter) return;
    const int m_cnt = min(TILE_M, M - m0);
    const int lane = threadIdx.x;
    const int nb = K >> 8;
    const int nb_q8 = K >> 5;
    const int sub = lane & 7;
    const int c = sub >> 1;
    const int h32 = sub & 1;
    const int b_in_w = lane >> 3;

    const uint8_t* row_g = W_gate + (size_t)j * gate_row_bytes;
    const uint8_t* row_u = W_up   + (size_t)j * up_row_bytes;

    float acc_g[TILE_M], acc_u[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    if (m_cnt == TILE_M) {
        for (int b = b_in_w; b < nb; b += 4) {
            const uint8_t* bg = row_g + b * 144;
            const float2 dmg = __half22float2(*(const __half2*)bg);
            uint8_t gsc1, gm1, gsc2, gm2;
            fc_get_scale_min_k4(2 * c + 0, bg + 4, gsc1, gm1);
            fc_get_scale_min_k4(2 * c + 1, bg + 4, gsc2, gm2);
            const uint4 gv = *(const uint4*)(bg + 16 + c * 32 + h32 * 16);

            const uint8_t* bu = row_u + b * 144;
            const float2 dmu = __half22float2(*(const __half2*)bu);
            uint8_t usc1, um1, usc2, um2;
            fc_get_scale_min_k4(2 * c + 0, bu + 4, usc1, um1);
            fc_get_scale_min_k4(2 * c + 1, bu + 4, usc2, um2);
            const uint4 uv = *(const uint4*)(bu + 16 + c * 32 + h32 * 16);

#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                const FcBlockQ8_1* x0 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 0;
                const FcBlockQ8_1* x1 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 1;
                const int* xp0 = ((const int*)x0->qs) + h32 * 4;
                const int* xp1 = ((const int*)x1->qs) + h32 * 4;
                const int x00 = xp0[0], x01 = xp0[1], x02 = xp0[2], x03 = xp0[3];
                const int x10 = xp1[0], x11 = xp1[1], x12 = xp1[2], x13 = xp1[3];
                const float2 ds0 = __half22float2(x0->ds), ds1 = __half22float2(x1->ds);

                int gs0 = __dp4a((int)(gv.x & 0x0F0F0F0Fu), x00, 0); gs0 = __dp4a((int)(gv.y & 0x0F0F0F0Fu), x01, gs0);
                gs0 = __dp4a((int)(gv.z & 0x0F0F0F0Fu), x02, gs0); gs0 = __dp4a((int)(gv.w & 0x0F0F0F0Fu), x03, gs0);
                int gs1 = __dp4a((int)((gv.x >> 4) & 0x0F0F0F0Fu), x10, 0); gs1 = __dp4a((int)((gv.y >> 4) & 0x0F0F0F0Fu), x11, gs1);
                gs1 = __dp4a((int)((gv.z >> 4) & 0x0F0F0F0Fu), x12, gs1); gs1 = __dp4a((int)((gv.w >> 4) & 0x0F0F0F0Fu), x13, gs1);
                acc_g[t] += dmg.x * ((float)gsc1 * ds0.x * (float)gs0 + (float)gsc2 * ds1.x * (float)gs1);
                if (h32 == 0) acc_g[t] -= dmg.y * ((float)gm1 * ds0.y + (float)gm2 * ds1.y);

                int us0 = __dp4a((int)(uv.x & 0x0F0F0F0Fu), x00, 0); us0 = __dp4a((int)(uv.y & 0x0F0F0F0Fu), x01, us0);
                us0 = __dp4a((int)(uv.z & 0x0F0F0F0Fu), x02, us0); us0 = __dp4a((int)(uv.w & 0x0F0F0F0Fu), x03, us0);
                int us1 = __dp4a((int)((uv.x >> 4) & 0x0F0F0F0Fu), x10, 0); us1 = __dp4a((int)((uv.y >> 4) & 0x0F0F0F0Fu), x11, us1);
                us1 = __dp4a((int)((uv.z >> 4) & 0x0F0F0F0Fu), x12, us1); us1 = __dp4a((int)((uv.w >> 4) & 0x0F0F0F0Fu), x13, us1);
                acc_u[t] += dmu.x * ((float)usc1 * ds0.x * (float)us0 + (float)usc2 * ds1.x * (float)us1);
                if (h32 == 0) acc_u[t] -= dmu.y * ((float)um1 * ds0.y + (float)um2 * ds1.y);
            }
        }
#pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            const float g = fc_warp_sum(acc_g[t]);
            const float u = fc_warp_sum(acc_u[t]);
            if (lane == 0) h_out[(size_t)(m0 + t) * inter + j] = fc_silu(g) * u;
        }
    } else {
        for (int b = b_in_w; b < nb; b += 4) {
            const uint8_t* bg = row_g + b * 144;
            const float2 dmg = __half22float2(*(const __half2*)bg);
            uint8_t gsc1, gm1, gsc2, gm2;
            fc_get_scale_min_k4(2 * c + 0, bg + 4, gsc1, gm1);
            fc_get_scale_min_k4(2 * c + 1, bg + 4, gsc2, gm2);
            const uint4 gv = *(const uint4*)(bg + 16 + c * 32 + h32 * 16);

            const uint8_t* bu = row_u + b * 144;
            const float2 dmu = __half22float2(*(const __half2*)bu);
            uint8_t usc1, um1, usc2, um2;
            fc_get_scale_min_k4(2 * c + 0, bu + 4, usc1, um1);
            fc_get_scale_min_k4(2 * c + 1, bu + 4, usc2, um2);
            const uint4 uv = *(const uint4*)(bu + 16 + c * 32 + h32 * 16);

            for (int t = 0; t < m_cnt; ++t) {
                const FcBlockQ8_1* x0 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 0;
                const FcBlockQ8_1* x1 = qx + (size_t)(m0 + t) * nb_q8 + b * 8 + 2 * c + 1;
                const int* xp0 = ((const int*)x0->qs) + h32 * 4;
                const int* xp1 = ((const int*)x1->qs) + h32 * 4;
                const int x00 = xp0[0], x01 = xp0[1], x02 = xp0[2], x03 = xp0[3];
                const int x10 = xp1[0], x11 = xp1[1], x12 = xp1[2], x13 = xp1[3];
                const float2 ds0 = __half22float2(x0->ds), ds1 = __half22float2(x1->ds);

                int gs0 = __dp4a((int)(gv.x & 0x0F0F0F0Fu), x00, 0); gs0 = __dp4a((int)(gv.y & 0x0F0F0F0Fu), x01, gs0);
                gs0 = __dp4a((int)(gv.z & 0x0F0F0F0Fu), x02, gs0); gs0 = __dp4a((int)(gv.w & 0x0F0F0F0Fu), x03, gs0);
                int gs1 = __dp4a((int)((gv.x >> 4) & 0x0F0F0F0Fu), x10, 0); gs1 = __dp4a((int)((gv.y >> 4) & 0x0F0F0F0Fu), x11, gs1);
                gs1 = __dp4a((int)((gv.z >> 4) & 0x0F0F0F0Fu), x12, gs1); gs1 = __dp4a((int)((gv.w >> 4) & 0x0F0F0F0Fu), x13, gs1);
                acc_g[t] += dmg.x * ((float)gsc1 * ds0.x * (float)gs0 + (float)gsc2 * ds1.x * (float)gs1);
                if (h32 == 0) acc_g[t] -= dmg.y * ((float)gm1 * ds0.y + (float)gm2 * ds1.y);

                int us0 = __dp4a((int)(uv.x & 0x0F0F0F0Fu), x00, 0); us0 = __dp4a((int)(uv.y & 0x0F0F0F0Fu), x01, us0);
                us0 = __dp4a((int)(uv.z & 0x0F0F0F0Fu), x02, us0); us0 = __dp4a((int)(uv.w & 0x0F0F0F0Fu), x03, us0);
                int us1 = __dp4a((int)((uv.x >> 4) & 0x0F0F0F0Fu), x10, 0); us1 = __dp4a((int)((uv.y >> 4) & 0x0F0F0F0Fu), x11, us1);
                us1 = __dp4a((int)((uv.z >> 4) & 0x0F0F0F0Fu), x12, us1); us1 = __dp4a((int)((uv.w >> 4) & 0x0F0F0F0Fu), x13, us1);
                acc_u[t] += dmu.x * ((float)usc1 * ds0.x * (float)us0 + (float)usc2 * ds1.x * (float)us1);
                if (h32 == 0) acc_u[t] -= dmu.y * ((float)um1 * ds0.y + (float)um2 * ds1.y);
            }
        }
        for (int t = 0; t < m_cnt; ++t) {
            const float g = fc_warp_sum(acc_g[t]);
            const float u = fc_warp_sum(acc_u[t]);
            if (lane == 0) h_out[(size_t)(m0 + t) * inter + j] = fc_silu(g) * u;
        }
    }
}



// Work around RDNA 4 (gfx1201) CP/SPI dispatch cliff where total_threads landing in
// [k*65536 - 4*blk + 1 .. k*65536] (e.g. N=2048/4096/6144/8192/10240 with blk=128/256)
// adds a fixed ~45-55 us stall per launch (even inside HIP Graphs). Adding +1 bounds-checked
// CTA eliminates the cliff (3.5x-8x faster on gfx1201) with 0.0 us overhead on gfx1151/gfx1100.
// Native GFX11/GFX12 Wave32 INT8 WMMA small-M Q8_0 dense GEMM (M<=16, N>=1024, K%32==0).
// Consumes already-quantized FcBlockQ8_1 (zero extra quantize launch), 4 warps Split-K along K,
// 16 output rows x up to 16 tokens per CTA. Hits 508-523 GB/s on R9700 (gfx1201) vs 268-354 GB/s dp4a!
typedef int fc_gemv_i32x2 __attribute__((ext_vector_type(2)));
typedef int fc_gemv_i32x4 __attribute__((ext_vector_type(4)));
typedef int fc_gemv_i32x8 __attribute__((ext_vector_type(8)));

#if defined(__gfx1200__) || defined(__gfx1201__)
#define FC_GEMV_WMMA_GFX12 1
#define FC_GEMV_WMMA_C_ROW(k, half) (((half) << 3) + (k))
#else
#define FC_GEMV_WMMA_GFX12 0
#define FC_GEMV_WMMA_C_ROW(k, half) (((k) << 1) + (half))
#endif

static __device__ __forceinline__ fc_gemv_i32x8 fc_gemv_wmma_iu8(
    fc_gemv_i32x4 a, fc_gemv_i32x4 b, fc_gemv_i32x8 c, int half
) {
#if FC_GEMV_WMMA_GFX12
    const fc_gemv_i32x2 a2 = (half == 0) ? fc_gemv_i32x2{a[0], a[1]} : fc_gemv_i32x2{a[2], a[3]};
    const fc_gemv_i32x2 b2 = (half == 0) ? fc_gemv_i32x2{b[0], b[1]} : fc_gemv_i32x2{b[2], b[3]};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, c, false);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    (void)half;
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b; (void)half;
    return c;
#endif
}

static __device__ __forceinline__ fc_gemv_i32x4 fc_gemv_wmma_ld16(const uint8_t* p) {
    fc_gemv_i32x4 r;
    __builtin_memcpy(&r, p, 16);
    return r;
}

__global__ void k_gemm_q8_0_wmma_smalln(
    const uint8_t* __restrict__ W,
    const FcBlockQ8_1* __restrict__ qX,
    float* __restrict__ Y,
    int M, int N, int K
) {
    __shared__ int8_t sX[4][16][32 + 16];
    __shared__ float  sXd[4][16];
    __shared__ float  sOut[4][16][16];

    const int bn = blockIdx.x * 16;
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
        if (mr < M) {
            const FcBlockQ8_1* xb = qX + (size_t)mr * nb + b;
            *(int4*)(&sX[wid][mr][seg * 16]) = *(const int4*)(xb->qs + seg * 16);
            if (seg == 0) sXd[wid][mr] = __low2float(xb->ds);
        } else {
            *(int4*)(&sX[wid][mr][seg * 16]) = make_int4(0, 0, 0, 0);
            if (seg == 0) sXd[wid][mr] = 0.0f;
        }
        __builtin_amdgcn_s_waitcnt(0);

        const fc_gemv_i32x4 xa0 = *(const fc_gemv_i32x4*)(&sX[wid][r][0]);
        const fc_gemv_i32x4 xa1 = *(const fc_gemv_i32x4*)(&sX[wid][r][16]);

        const uint8_t* blk = w_row + (size_t)b * 34;
        const float wd = fc_load_f16_unaligned(blk);
        const fc_gemv_i32x4 wb0 = fc_gemv_wmma_ld16(blk + 2);
        const fc_gemv_i32x4 wb1 = fc_gemv_wmma_ld16(blk + 18);

        fc_gemv_i32x8 c = {0,0,0,0,0,0,0,0};
        c = fc_gemv_wmma_iu8(xa0, wb0, c, half);
        c = fc_gemv_wmma_iu8(xa1, wb1, c, half);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int mr_out = FC_GEMV_WMMA_C_ROW(k, half);
            acc[k] += (float)c[k] * (wd * sXd[wid][mr_out]);
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int mr = FC_GEMV_WMMA_C_ROW(k, half);
        sOut[wid][mr][r] = acc[k];
    }
    __syncthreads();

    if (wid == 0 && n0 < N) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int mr = FC_GEMV_WMMA_C_ROW(k, half);
            if (mr < M) {
                Y[(size_t)mr * N + n0] = sOut[0][mr][r] + sOut[1][mr][r] + sOut[2][mr][r] + sOut[3][mr][r];
            }
        }
    }
}

// Fused multi-matrix (2 or 3) INT8 WMMA small-M Q8_0 GEMM sharing identical qX!
// Precondition: N0 and N1 are multiples of 16, so every 16-row CTA maps cleanly to one matrix.
template <int N_MATS>
__global__ void k_gemm_q8_0_wmma_smalln_multi(
    const uint8_t* __restrict__ W0, float* __restrict__ Y0, int N0,
    const uint8_t* __restrict__ W1, float* __restrict__ Y1, int N1,
    const uint8_t* __restrict__ W2, float* __restrict__ Y2, int N2,
    const FcBlockQ8_1* __restrict__ qX,
    int M, int K
) {
    const int bn_g = blockIdx.x * 16;
    const uint8_t* W_sel;
    float* Y_sel;
    int bn, N_sel;
    if (bn_g < N0) {
        W_sel = W0; Y_sel = Y0; bn = bn_g; N_sel = N0;
    } else if (bn_g < N0 + N1) {
        W_sel = W1; Y_sel = Y1; bn = bn_g - N0; N_sel = N1;
    } else if constexpr (N_MATS == 3) {
        if (bn_g >= N0 + N1 + N2) return;
        W_sel = W2; Y_sel = Y2; bn = bn_g - N0 - N1; N_sel = N2;
    } else {
        return;
    }

    __shared__ int8_t sX[4][16][32 + 16];
    __shared__ float  sXd[4][16];
    __shared__ float  sOut[4][16][16];

    const int wid = threadIdx.y, lane = threadIdx.x;
    const int r = lane & 15, half = lane >> 4;
    const int nb = K >> 5;
    const size_t wrb = (size_t)nb * 34;

    const int n0 = bn + r;
    const uint8_t* w_row = (n0 < N_sel) ? (W_sel + (size_t)n0 * wrb) : W_sel;

    float acc[8] = {0};

    #pragma unroll 1
    for (int b = wid; b < nb; b += 4) {
        const int mr = lane >> 1, seg = lane & 1;
        if (mr < M) {
            const FcBlockQ8_1* xb = qX + (size_t)mr * nb + b;
            *(int4*)(&sX[wid][mr][seg * 16]) = *(const int4*)(xb->qs + seg * 16);
            if (seg == 0) sXd[wid][mr] = __low2float(xb->ds);
        } else {
            *(int4*)(&sX[wid][mr][seg * 16]) = make_int4(0, 0, 0, 0);
            if (seg == 0) sXd[wid][mr] = 0.0f;
        }
        __builtin_amdgcn_s_waitcnt(0);

        const fc_gemv_i32x4 xa0 = *(const fc_gemv_i32x4*)(&sX[wid][r][0]);
        const fc_gemv_i32x4 xa1 = *(const fc_gemv_i32x4*)(&sX[wid][r][16]);

        const uint8_t* blk = w_row + (size_t)b * 34;
        const float wd = fc_load_f16_unaligned(blk);
        const fc_gemv_i32x4 wb0 = fc_gemv_wmma_ld16(blk + 2);
        const fc_gemv_i32x4 wb1 = fc_gemv_wmma_ld16(blk + 18);

        fc_gemv_i32x8 c = {0,0,0,0,0,0,0,0};
        c = fc_gemv_wmma_iu8(xa0, wb0, c, half);
        c = fc_gemv_wmma_iu8(xa1, wb1, c, half);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int mr_out = FC_GEMV_WMMA_C_ROW(k, half);
            acc[k] += (float)c[k] * (wd * sXd[wid][mr_out]);
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int mr = FC_GEMV_WMMA_C_ROW(k, half);
        sOut[wid][mr][r] = acc[k];
    }
    __syncthreads();

    if (wid == 0 && n0 < N_sel) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int mr = FC_GEMV_WMMA_C_ROW(k, half);
            if (mr < M) {
                Y_sel[(size_t)mr * N_sel + n0] = sOut[0][mr][r] + sOut[1][mr][r] + sOut[2][mr][r] + sOut[3][mr][r];
            }
        }
    }
}

// Per-device small-M INT8 WMMA threshold (FERRENCE_WMMA_M overrides; default 2 on gfx12*, 16 on gfx11*).
static int fc_wmma_m_threshold() {
    static int cached[16] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    int v = cached[dev];
    if (v != 0) return v;
    const char* env = getenv("FERRENCE_WMMA_M");
    if (env && env[0]) {
        v = atoi(env);
        if (v < 1) v = 99;
    } else {
        hipDeviceProp_t prop{};
        hipGetDeviceProperties(&prop, dev);
        bool is_gfx12 = (strstr(prop.gcnArchName, "gfx12") != nullptr) || (strstr(prop.name, "R9700") != nullptr) || (strstr(prop.name, "9070") != nullptr);
        v = is_gfx12 ? 2 : 16;
    }
    cached[dev] = v;
    return v;
}

template <int AXIS = 0>
static inline dim3 fc_gfx12_safe_grid_axis(dim3 g, dim3 b) {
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
static inline dim3 fc_gfx12_safe_grid(dim3 g, dim3 b)   { return fc_gfx12_safe_grid_axis<0>(g, b); }
static inline dim3 fc_gfx12_safe_grid_y(dim3 g, dim3 b) { return fc_gfx12_safe_grid_axis<1>(g, b); }

template <int TYPE, int TM>
static inline void launch_gemm_dp4a_sk_tm(const uint8_t* W, size_t rb, const FcBlockQ8_1* qx, float* y, int M, int N, int K, dim3 g, cudaStream_t s) {
    if (N <= 64) { dim3 b(32, 8); k_gemm_dp4a_tile_splitk<TYPE, TM, 8><<<fc_gfx12_safe_grid(g, b), b, 0, s>>>(W, rb, qx, y, M, N, K); }
    else if (K >= 4096 || N <= 260) { dim3 b(32, 4); k_gemm_dp4a_tile_splitk<TYPE, TM, 4><<<fc_gfx12_safe_grid(g, b), b, 0, s>>>(W, rb, qx, y, M, N, K); }
    else { dim3 b(32, 2); k_gemm_dp4a_tile_splitk<TYPE, TM, 2><<<fc_gfx12_safe_grid(g, b), b, 0, s>>>(W, rb, qx, y, M, N, K); }
}

template <int TYPE>
static inline void launch_gemm_dp4a_bf(const uint8_t* W, size_t rb, const FcBlockQ8_1* qx, float* y, int M, int N, int K, cudaStream_t s) {
    if (N <= 512 && K >= 2048) {
        dim3 g1(N, 1);
        switch (M) {
            case 2: launch_gemm_dp4a_sk_tm<TYPE, 2>(W, rb, qx, y, M, N, K, g1, s); return;
            case 3: launch_gemm_dp4a_sk_tm<TYPE, 3>(W, rb, qx, y, M, N, K, g1, s); return;
            case 4: launch_gemm_dp4a_sk_tm<TYPE, 4>(W, rb, qx, y, M, N, K, g1, s); return;
            case 5: launch_gemm_dp4a_sk_tm<TYPE, 5>(W, rb, qx, y, M, N, K, g1, s); return;
            case 6: launch_gemm_dp4a_sk_tm<TYPE, 6>(W, rb, qx, y, M, N, K, g1, s); return;
            case 7: launch_gemm_dp4a_sk_tm<TYPE, 7>(W, rb, qx, y, M, N, K, g1, s); return;
            default: launch_gemm_dp4a_sk_tm<TYPE, 8>(W, rb, qx, y, M, N, K, dim3(N, (M + 7) / 8), s); return;
        }
    }
    dim3 block(32, 4);
    dim3 g1 = fc_gfx12_safe_grid(dim3((N + 3) / 4, 1), block);
    dim3 g8 = fc_gfx12_safe_grid(dim3((N + 3) / 4, (M + 7) / 8), block);
    switch (M) {
        case 2: k_gemm_dp4a_tile<TYPE, 2><<<g1, block, 0, s>>>(W, rb, qx, y, M, N, K); return;
        case 3: k_gemm_dp4a_tile<TYPE, 3><<<g1, block, 0, s>>>(W, rb, qx, y, M, N, K); return;
        case 4: k_gemm_dp4a_tile<TYPE, 4><<<g1, block, 0, s>>>(W, rb, qx, y, M, N, K); return;
        case 5: k_gemm_dp4a_tile<TYPE, 5><<<g1, block, 0, s>>>(W, rb, qx, y, M, N, K); return;
        case 6: k_gemm_dp4a_tile<TYPE, 6><<<g1, block, 0, s>>>(W, rb, qx, y, M, N, K); return;
        case 7: k_gemm_dp4a_tile<TYPE, 7><<<g1, block, 0, s>>>(W, rb, qx, y, M, N, K); return;
        default: k_gemm_dp4a_tile<TYPE, 8><<<g8, block, 0, s>>>(W, rb, qx, y, M, N, K); return;
    }
}

// HIP_V6A: Fused multi-matrix Q8_0 GEMM sharing identical qx_cur (eliminates 50 launches/forward: 30x qkvz+ba, 20x Q+K+V!)
template <int FIXED_M, int N_MATS>
__global__ void k_gemm_q8_0_multi(
    const uint8_t* __restrict__ W0, float* __restrict__ y0, int N0,
    const uint8_t* __restrict__ W1, float* __restrict__ y1, int N1,
    const uint8_t* __restrict__ W2, float* __restrict__ y2, int N2,
    size_t rb, const FcBlockQ8_1* __restrict__ qx, int K
) {
    const int g_row = blockIdx.x * 4 + threadIdx.y;
    const uint8_t* W_sel;
    float* y_sel;
    int l_row, N_sel;
    if (g_row < N0) {
        W_sel = W0; y_sel = y0; l_row = g_row; N_sel = N0;
    } else if (g_row < N0 + N1) {
        W_sel = W1; y_sel = y1; l_row = g_row - N0; N_sel = N1;
    } else if constexpr (N_MATS == 3) {
        if (g_row >= N0 + N1 + N2) return;
        W_sel = W2; y_sel = y2; l_row = g_row - N0 - N1; N_sel = N2;
    } else {
        return;
    }
    const int lane = threadIdx.x;
    const int sub = lane & 3, b_in_w = lane >> 2;
    const int nb_q8 = K >> 5;
    const uint8_t* w_row = W_sel + (size_t)l_row * rb;
    float acc[FIXED_M];
#pragma unroll
    for (int t = 0; t < FIXED_M; ++t) acc[t] = 0.0f;
    for (int b = b_in_w; b < nb_q8; b += 8) {
        const uint8_t* blk = w_row + b * 34;
        const float d_w = __half2float(*(const __half*)blk);
        const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
        const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
#pragma unroll
        for (int t = 0; t < FIXED_M; ++t) {
            const FcBlockQ8_1* xb = qx + (size_t)t * nb_q8 + b;
            const int* xp = (const int*)xb->qs;
            int sumi = __dp4a(qw0, xp[sub * 2 + 0], 0);
            sumi     = __dp4a(qw1, xp[sub * 2 + 1], sumi);
            acc[t] += (d_w * __low2float(xb->ds)) * (float)sumi;
        }
    }
#pragma unroll
    for (int t = 0; t < FIXED_M; ++t) {
        const float v = fc_warp_sum(acc[t]);
        if (lane == 0) y_sel[(size_t)t * N_sel + l_row] = v;
    }
}

static inline void launch_gemm_bf16_vec8(
    const uint16_t* W, const float* x, float* y, int M, int N, int K, cudaStream_t s
) {
    if (N <= 512 && K >= 2048) {
        dim3 b_sk(32, 4);
        dim3 g1 = fc_gfx12_safe_grid(dim3(N, 1), b_sk);
        dim3 g8 = fc_gfx12_safe_grid(dim3(N, (M + 7) / 8), b_sk);
        switch (M) {
            case 1: k_gemm_bf16_vec8_tile_splitk<1, 4><<<g1, b_sk, 0, s>>>(W, x, y, M, N, K); return;
            case 2: k_gemm_bf16_vec8_tile_splitk<2, 4><<<g1, b_sk, 0, s>>>(W, x, y, M, N, K); return;
            case 3: k_gemm_bf16_vec8_tile_splitk<3, 4><<<g1, b_sk, 0, s>>>(W, x, y, M, N, K); return;
            case 4: k_gemm_bf16_vec8_tile_splitk<4, 4><<<g1, b_sk, 0, s>>>(W, x, y, M, N, K); return;
            case 5: k_gemm_bf16_vec8_tile_splitk<5, 4><<<g1, b_sk, 0, s>>>(W, x, y, M, N, K); return;
            case 6: k_gemm_bf16_vec8_tile_splitk<6, 4><<<g1, b_sk, 0, s>>>(W, x, y, M, N, K); return;
            case 7: k_gemm_bf16_vec8_tile_splitk<7, 4><<<g1, b_sk, 0, s>>>(W, x, y, M, N, K); return;
            default: k_gemm_bf16_vec8_tile_splitk<8, 4><<<g8, b_sk, 0, s>>>(W, x, y, M, N, K); return;
        }
    }
    dim3 block(32, 4);
    dim3 g1 = fc_gfx12_safe_grid(dim3((N + 3) / 4, 1), block);
    dim3 g8 = fc_gfx12_safe_grid(dim3((N + 3) / 4, (M + 7) / 8), block);
    switch (M) {
        case 1: k_gemm_bf16_vec8_tile<1><<<g1, block, 0, s>>>(W, x, y, M, N, K); return;
        case 2: k_gemm_bf16_vec8_tile<2><<<g1, block, 0, s>>>(W, x, y, M, N, K); return;
        case 3: k_gemm_bf16_vec8_tile<3><<<g1, block, 0, s>>>(W, x, y, M, N, K); return;
        case 4: k_gemm_bf16_vec8_tile<4><<<g1, block, 0, s>>>(W, x, y, M, N, K); return;
        case 5: k_gemm_bf16_vec8_tile<5><<<g1, block, 0, s>>>(W, x, y, M, N, K); return;
        case 6: k_gemm_bf16_vec8_tile<6><<<g1, block, 0, s>>>(W, x, y, M, N, K); return;
        case 7: k_gemm_bf16_vec8_tile<7><<<g1, block, 0, s>>>(W, x, y, M, N, K); return;
        default: k_gemm_bf16_vec8_tile<8><<<g8, block, 0, s>>>(W, x, y, M, N, K); return;
    }
}

template <int TILE_M>
__global__ void k_hc_up_pre_mix_bf16_tile(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int M, int embd, int hc
) {
    __shared__ float s_lo[TILE_M][256];
    const int m0 = blockIdx.y * TILE_M;
    const int m_cnt = min(TILE_M, M - m0);
    const int wid = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = wid * 32 + lane;

    for (int t = 0; t < m_cnt; ++t) {
        s_lo[t][tid] = lo[(size_t)(m0 + t) * 256 + tid];
    }
    __syncthreads();

    const int d_idx = blockIdx.x * blockDim.y + wid;
    if (d_idx >= embd) return;

    float sum[TILE_M];
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) sum[t] = 0.0f;

    const int kl = (lane + ((d_idx * 5) & 31)) & 31;

    if (m_cnt == TILE_M) {
        for (int c = 0; c < hc; ++c) {
            const size_t row_idx = (size_t)c * embd + d_idx;
            const uint4 wv = fc_hip_ld16_nt(W_up + row_idx * row_stride + kl * 16);
            const float w0 = __uint_as_float(wv.x << 16);
            const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(wv.y << 16);
            const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(wv.z << 16);
            const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(wv.w << 16);
            const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                const float4 x0 = *(const float4*)(&s_lo[t][kl * 8 + 0]);
                const float4 x1 = *(const float4*)(&s_lo[t][kl * 8 + 4]);
                float dot = w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w;
                dot = fmaf(w4, x1.x, dot); dot = fmaf(w5, x1.y, dot);
                dot = fmaf(w6, x1.z, dot); dot = fmaf(w7, x1.w, dot);
                const float gate_val = fc_warp_sum(dot);
                if (lane == 0) {
                    sum[t] += xn[(size_t)(m0 + t) * hc * embd + row_idx] * fc_sigmoid(gate_val);
                }
            }
        }
        if (lane == 0) {
            const float inv_hc = 1.0f / (float)hc;
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                mixed[(size_t)(m0 + t) * embd + d_idx] = sum[t] * inv_hc;
            }
        }
    } else {
        for (int c = 0; c < hc; ++c) {
            const size_t row_idx = (size_t)c * embd + d_idx;
            const uint4 wv = fc_hip_ld16_nt(W_up + row_idx * row_stride + kl * 16);
            const float w0 = __uint_as_float(wv.x << 16);
            const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(wv.y << 16);
            const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            const float w4 = __uint_as_float(wv.z << 16);
            const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            const float w6 = __uint_as_float(wv.w << 16);
            const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
            for (int t = 0; t < m_cnt; ++t) {
                const float4 x0 = *(const float4*)(&s_lo[t][kl * 8 + 0]);
                const float4 x1 = *(const float4*)(&s_lo[t][kl * 8 + 4]);
                float dot = w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w;
                dot = fmaf(w4, x1.x, dot); dot = fmaf(w5, x1.y, dot);
                dot = fmaf(w6, x1.z, dot); dot = fmaf(w7, x1.w, dot);
                const float gate_val = fc_warp_sum(dot);
                if (lane == 0) {
                    sum[t] += xn[(size_t)(m0 + t) * hc * embd + row_idx] * fc_sigmoid(gate_val);
                }
            }
        }
        if (lane == 0) {
            const float inv_hc = 1.0f / (float)hc;
            for (int t = 0; t < m_cnt; ++t) {
                mixed[(size_t)(m0 + t) * embd + d_idx] = sum[t] * inv_hc;
            }
        }
    }
}

extern "C" {

extern void fc_init_argmax_scratch_dev(int dev);
extern void fc_init_attn_splitk_scratch_dev(int dev);
extern void fc_init_dflash_attn_scratch_dev(int dev);
extern void fc_init_attn_wmma_scratch_dev(int dev);
int fc_init_scratch(int dev) {
    ensure_dev_scratch(dev);
    fc_init_argmax_scratch_dev(dev);
    fc_init_attn_splitk_scratch_dev(dev);
    fc_init_dflash_attn_scratch_dev(dev);
    fc_init_attn_wmma_scratch_dev(dev);
    return (int)cudaGetLastError();
}

int fc_gemv(
    const void* W, int ggml_type,
    const float* x, float* y,
    int M, int N, int K,
    void* stream
) {
    size_t rb = host_row_bytes(ggml_type, K);
    if (rb == 0) return -1;
    cudaStream_t s = (cudaStream_t)stream;

    // Hardware __dp4a path for Q8_0, Q4_K, Q5_K!
    if ((ggml_type == FC_TYPE_Q8_0 || ggml_type == FC_TYPE_Q4_K || ggml_type == FC_TYPE_Q5_K) && M <= 64 && K <= 16384) {
        int dev = 0;
        cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        // Fused FP32->LDS-Q8_1 K=512 half-warp Q8_0 (shexp_down 2048x512): skips launch_quant_q8_1!
        if (ggml_type == FC_TYPE_Q8_0 && K == 512 && N >= 512 && M >= 1 && M <= 8) {
            dim3 b_hw(32, 4);
            dim3 g_hw = fc_gfx12_safe_grid(dim3((N + 7) / 8, 1), b_hw);
            switch (M) {
                case 1: k_q8_0_k512_halfwarp_f32<1><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, x, y, N); break;
                case 2: k_q8_0_k512_halfwarp_f32<2><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, x, y, N); break;
                case 3: k_q8_0_k512_halfwarp_f32<3><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, x, y, N); break;
                case 4: k_q8_0_k512_halfwarp_f32<4><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, x, y, N); break;
                case 5: k_q8_0_k512_halfwarp_f32<5><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, x, y, N); break;
                case 6: k_q8_0_k512_halfwarp_f32<6><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, x, y, N); break;
                case 7: k_q8_0_k512_halfwarp_f32<7><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, x, y, N); break;
                default: k_q8_0_k512_halfwarp_f32<8><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, x, y, N); break;
            }
            return (int)cudaGetLastError();
        }
        launch_quant_q8_1(x, qx, M, K, s);
        // Narrow Split-K dispatch (M==1; M>=2 uses single-weight-read tiled split-K)
        if (M == 1 && N <= 512 && K >= 2048) {
            if (K >= 4096 || N <= 260) {
                dim3 block(32, 4); // 4 warps x 8 blocks/warp = 32 blocks in parallel!
                dim3 grid = fc_gfx12_safe_grid(dim3(N, M), block);
                if (ggml_type == FC_TYPE_Q8_0)      k_gemv_dp4a_splitk<FC_TYPE_Q8_0, 4><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
                else if (ggml_type == FC_TYPE_Q4_K) k_gemv_dp4a_splitk<FC_TYPE_Q4_K, 4><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
                else                                k_gemv_dp4a_splitk<FC_TYPE_Q5_K, 4><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            } else {
                dim3 block(32, 2);
                dim3 grid(N, M);
                if (ggml_type == FC_TYPE_Q8_0)      k_gemv_dp4a_splitk<FC_TYPE_Q8_0, 2><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
                else if (ggml_type == FC_TYPE_Q4_K) k_gemv_dp4a_splitk<FC_TYPE_Q4_K, 2><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
                else                                k_gemv_dp4a_splitk<FC_TYPE_Q5_K, 2><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            }
            return (int)cudaGetLastError();
        }

        if (M > 1 && (ggml_type == FC_TYPE_Q8_0 || ggml_type == FC_TYPE_Q4_K)) {
            if (ggml_type == FC_TYPE_Q8_0) {
                if (M <= 16 && N >= 1024 && (K & 31) == 0 && M >= fc_wmma_m_threshold()) {
                    dim3 b(32, 4), g = fc_gfx12_safe_grid(dim3((N + 15) / 16, 1), b);
                    k_gemm_q8_0_wmma_smalln<<<g, b, 0, s>>>((const uint8_t*)W, qx, y, M, N, K);
                } else {
                    launch_gemm_dp4a_bf<FC_TYPE_Q8_0>((const uint8_t*)W, rb, qx, y, M, N, K, s);
                }
            }
            else                           launch_gemm_dp4a_bf<FC_TYPE_Q4_K>((const uint8_t*)W, rb, qx, y, M, N, K, s);
            return (int)cudaGetLastError();
        }
        dim3 block(32, 4);
        dim3 grid = fc_gfx12_safe_grid(dim3((N + 3) / 4, M), block);
        if (ggml_type == FC_TYPE_Q8_0)      k_gemv_dp4a<FC_TYPE_Q8_0><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
        else if (ggml_type == FC_TYPE_Q4_K) k_gemv_dp4a<FC_TYPE_Q4_K><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
        else                                k_gemv_dp4a<FC_TYPE_Q5_K><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
        return (int)cudaGetLastError();
    }

    // Narrow Split-K for F32/BF16/F16 (e.g. MoE router F32 [256x2048])
    if (M <= 2 && N <= 512 && K >= 2048 && (ggml_type == FC_TYPE_F32 || ggml_type == FC_TYPE_BF16 || ggml_type == FC_TYPE_F16)) {
        if (ggml_type == FC_TYPE_F32 && (K & 3) == 0) {
            dim3 block(32, 4);
            dim3 grid = fc_gfx12_safe_grid(dim3(N, 1), block);
            if (M == 1) k_gemm_f32_tile_splitk_vec4<1, 4><<<grid, block, 0, s>>>((const float*)W, x, y, M, N, K);
            else        k_gemm_f32_tile_splitk_vec4<2, 4><<<grid, block, 0, s>>>((const float*)W, x, y, M, N, K);
            return (int)cudaGetLastError();
        }
        dim3 block(32, 8);
        dim3 grid = fc_gfx12_safe_grid(dim3(N, M), block);
        k_gemv_f32_splitk<8><<<grid, block, 0, s>>>((const uint8_t*)W, ggml_type, rb, x, y, N, K);
        return (int)cudaGetLastError();
    }

    if (ggml_type == FC_TYPE_Q6_K && M <= 64 && K <= 16384) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        dim3 block(32, 4);
        if ((M >= 2 && M <= 8) && (K & 511) == 0) {
            launch_quant_q8_1_xsum16(x, qx, g_xsum16_buf[dev], M, K, s);
            dim3 grid = fc_gfx12_safe_grid(dim3((N + 3) / 4, 1), block);
            switch (M) {
                case 2: k_q6k_direct_xsum_tpl<2><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                case 3: k_q6k_direct_xsum_tpl<3><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                case 4: k_q6k_direct_xsum_tpl<4><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                case 5: k_q6k_direct_xsum_tpl<5><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                case 6: k_q6k_direct_xsum_tpl<6><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                case 7: k_q6k_direct_xsum_tpl<7><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                default: k_q6k_direct_xsum_tpl<8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
            }
        } else if (M > 1 && (K & 511) == 0) {
            launch_quant_q8_1_xsum16(x, qx, g_xsum16_buf[dev], M, K, s);
            dim3 b8(32, 8);
            dim3 grid((N + 7) / 8, (M + 7) / 8);
            k_gemm_dp4a_q6_k_smem_xsum8<<<grid, b8, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, M, N, K);
        } else if (M > 1) {
            launch_quant_q8_1(x, qx, M, K, s);
            dim3 grid((N + 3) / 4, (M + 7) / 8);
            k_gemm_dp4a_tile<FC_TYPE_Q6_K, 8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else {
            launch_quant_q8_1(x, qx, M, K, s);
            dim3 grid((N + 3) / 4, M);
            k_gemv_dp4a<FC_TYPE_Q6_K><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
        }
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_BF16 && (K & 7) == 0) {
        launch_gemm_bf16_vec8((const uint16_t*)W, x, y, M, N, K, s);
        return (int)cudaGetLastError();
    }
    if (M > 1 && (ggml_type == FC_TYPE_F32 || ggml_type == FC_TYPE_BF16)) {
        if (N <= 512 && K >= 2048) {
            if (ggml_type == FC_TYPE_F32 && (K & 3) == 0) {
                dim3 b_sk(32, 4);
                dim3 g1 = fc_gfx12_safe_grid(dim3(N, 1), b_sk);
                dim3 g8 = fc_gfx12_safe_grid(dim3(N, (M + 7) / 8), b_sk);
                switch (M) {
                    case 2: k_gemm_f32_tile_splitk_vec4<2, 4><<<g1, b_sk, 0, s>>>((const float*)W, x, y, M, N, K); break;
                    case 3: k_gemm_f32_tile_splitk_vec4<3, 4><<<g1, b_sk, 0, s>>>((const float*)W, x, y, M, N, K); break;
                    case 4: k_gemm_f32_tile_splitk_vec4<4, 4><<<g1, b_sk, 0, s>>>((const float*)W, x, y, M, N, K); break;
                    case 5: k_gemm_f32_tile_splitk_vec4<5, 4><<<g1, b_sk, 0, s>>>((const float*)W, x, y, M, N, K); break;
                    case 6: k_gemm_f32_tile_splitk_vec4<6, 4><<<g1, b_sk, 0, s>>>((const float*)W, x, y, M, N, K); break;
                    case 7: k_gemm_f32_tile_splitk_vec4<7, 4><<<g1, b_sk, 0, s>>>((const float*)W, x, y, M, N, K); break;
                    default: k_gemm_f32_tile_splitk_vec4<8, 4><<<g8, b_sk, 0, s>>>((const float*)W, x, y, M, N, K); break;
                }
                return (int)cudaGetLastError();
            }
            dim3 b_sk(32, 4);
            dim3 g_sk(N, (M + 7) / 8);
            k_gemm_f32_bf16_tile_splitk<8, 4><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, ggml_type, rb, x, y, M, N, K);
            return (int)cudaGetLastError();
        }
        dim3 block(32, 4);
        dim3 grid((N + 3) / 4, (M + 7) / 8);
        k_gemm_f32_bf16_tile<8><<<grid, block, 0, s>>>((const uint8_t*)W, ggml_type, rb, x, y, M, N, K);
        return (int)cudaGetLastError();
    }
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4, M);
    k_gemv<<<grid, block, 0, s>>>((const uint8_t*)W, ggml_type, rb, x, y, N, K);
    return (int)cudaGetLastError();
}

int fc_hc_up_pre_mix(
    const void* W_up, int up_type,
    const float* lo, const float* xn, float* mixed,
    int M, int embd, int hc, int lr,
    void* stream
) {
    size_t rb = host_row_bytes(up_type, lr);
    dim3 block(32, 4);
    dim3 grid((embd + 3) / 4, M);
    if (up_type == FC_TYPE_Q8_0 && lr == 256) {
        if (M == 8) {
            int dev = 0; cudaGetDevice(&dev);
            FcBlockQ8_1* qlo = g_q8_1_buf[dev];
            if (!qlo) { ensure_dev_scratch(dev); qlo = g_q8_1_buf[dev]; }
            launch_quant_q8_1(lo, qlo, 8, lr, (cudaStream_t)stream);
            dim3 g4 = fc_gfx12_safe_grid(dim3((embd + 3) / 4, 1), block);
            k_hc_up_pre_mix_qlo_m8<<<g4, block, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)W_up, rb, qlo, xn, mixed, embd, hc
            );
        } else if (M > 1) {
            dim3 b8(32, 8);
            dim3 g_tile = fc_gfx12_safe_grid(dim3((embd + 7) / 8, (M + 7) / 8), b8);
            k_hc_up_pre_mix_dp4a_tile_fast<8><<<g_tile, b8, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc, lr
            );
        } else {
            k_hc_up_pre_mix_dp4a<<<grid, block, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)W_up, rb, lo, xn, mixed, embd, hc, lr
            );
        }
    } else if (up_type == FC_TYPE_BF16 && lr == 256) {
        dim3 b8(32, 8);
        dim3 g1 = fc_gfx12_safe_grid(dim3((embd + 7) / 8, 1), b8);
        cudaStream_t cs = (cudaStream_t)stream;
        switch (M) {
            case 1: k_hc_up_pre_mix_bf16_tile<1><<<g1, b8, 0, cs>>>((const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc); break;
            case 2: k_hc_up_pre_mix_bf16_tile<2><<<g1, b8, 0, cs>>>((const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc); break;
            case 3: k_hc_up_pre_mix_bf16_tile<3><<<g1, b8, 0, cs>>>((const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc); break;
            case 4: k_hc_up_pre_mix_bf16_tile<4><<<g1, b8, 0, cs>>>((const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc); break;
            case 5: k_hc_up_pre_mix_bf16_tile<5><<<g1, b8, 0, cs>>>((const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc); break;
            case 6: k_hc_up_pre_mix_bf16_tile<6><<<g1, b8, 0, cs>>>((const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc); break;
            case 7: k_hc_up_pre_mix_bf16_tile<7><<<g1, b8, 0, cs>>>((const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc); break;
            default: k_hc_up_pre_mix_bf16_tile<8><<<dim3((embd + 7) / 8, (M + 7) / 8), b8, 0, cs>>>((const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc); break;
        }
    } else {
        return -2;
    }
    return (int)cudaGetLastError();
}

int fc_moe_gate_up_swiglu(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const float* x,
    const int32_t* expert_ids,
    float* h_out,
    int M, int top_k, int inter, int K,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 block(32, 4);
    dim3 grid((inter + 3) / 4, top_k, M);
    size_t grb = host_row_bytes(gate_type, K);
    size_t urb = host_row_bytes(up_type, K);

    if (M <= 64 && K <= 16384 &&
        (gate_type == FC_TYPE_Q4_K || gate_type == FC_TYPE_Q5_K || gate_type == FC_TYPE_Q8_0) &&
        (up_type   == FC_TYPE_Q4_K || up_type   == FC_TYPE_Q5_K || up_type   == FC_TYPE_Q8_0)) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        launch_quant_q8_1(x, qx, M, K, s);

        if (gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K) {
            k_moe_gate_up_swiglu_dp4a<FC_TYPE_Q4_K, FC_TYPE_Q4_K><<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, expert_ids, h_out, top_k, inter, K);
        } else if (gate_type == FC_TYPE_Q5_K && up_type == FC_TYPE_Q5_K) {
            k_moe_gate_up_swiglu_dp4a<FC_TYPE_Q5_K, FC_TYPE_Q5_K><<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, expert_ids, h_out, top_k, inter, K);
        } else if (gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0) {
            k_moe_gate_up_swiglu_dp4a<FC_TYPE_Q8_0, FC_TYPE_Q8_0><<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, expert_ids, h_out, top_k, inter, K);
        } else {
            k_moe_gate_up_swiglu_fb<<<grid, block, 0, s>>>((const uint8_t*)W_gate, gate_type, grb, (const uint8_t*)W_up, up_type, urb, x, expert_ids, h_out, top_k, inter, K);
        }
        return (int)cudaGetLastError();
    }

    k_moe_gate_up_swiglu_fb<<<grid, block, 0, s>>>((const uint8_t*)W_gate, gate_type, grb, (const uint8_t*)W_up, up_type, urb, x, expert_ids, h_out, top_k, inter, K);
    return (int)cudaGetLastError();
}

int fc_moe_down_combine_scratch(
    const void* W_down, int down_type,
    const float* h_in,
    const int32_t* expert_ids,
    const float* expert_weights,
    const float* shexp_out,
    const float* shexp_gate_w,
    const float* cur_x,
    float* shexp_scalar_scratch,
    float* y_out,
    int M, int top_k, int N, int inter, int K,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    k_shexp_gate_scalar<<<M, 256, 0, s>>>(shexp_gate_w, cur_x, shexp_scalar_scratch, K);
    size_t drb = host_row_bytes(down_type, inter);
    dim3 block(32, top_k);
    dim3 grid(N, M);

    if (M <= 64 && top_k <= 16 && inter <= 1024 &&
        (down_type == FC_TYPE_Q5_K || down_type == FC_TYPE_Q4_K || down_type == FC_TYPE_Q8_0 || down_type == FC_TYPE_Q5_1)) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qh = g_q8_1_moe_buf[dev];
        if (!qh) { ensure_dev_scratch(dev); qh = g_q8_1_moe_buf[dev]; }
        launch_quant_q8_1(h_in, qh, M * top_k, inter, s);

        if (down_type == FC_TYPE_Q5_K) {
            k_moe_down_combine_dp4a<FC_TYPE_Q5_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
        } else if (down_type == FC_TYPE_Q4_K) {
            k_moe_down_combine_dp4a<FC_TYPE_Q4_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
        } else if (down_type == FC_TYPE_Q5_1) {
            k_moe_down_combine_dp4a<FC_TYPE_Q5_1><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
        } else {
            k_moe_down_combine_dp4a<FC_TYPE_Q8_0><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
        }
        return (int)cudaGetLastError();
    }

    k_moe_down_combine_fb<<<grid, block, 0, s>>>((const uint8_t*)W_down, down_type, drb, h_in, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
    return (int)cudaGetLastError();
}

int fc_moe_down_combine(
    const void* W_down, int down_type,
    const float* h_in,
    const int32_t* expert_ids,
    const float* expert_weights,
    const float* shexp_out,
    const float* shexp_gate_w,
    const float* cur_x,
    float* y_out,
    int M, int top_k, int N, int inter, int K,
    void* stream
) {
    int dev = 0; cudaGetDevice(&dev);
    ensure_dev_scratch(dev);
    return fc_moe_down_combine_scratch(
        W_down, down_type, h_in, expert_ids, expert_weights, shexp_out, shexp_gate_w, cur_x,
        g_shexp_scalar_dev[dev], y_out, M, top_k, N, inter, K, stream
    );
}

int fc_dense_gate_up_swiglu(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const float* x,
    float* h_out,
    int M, int inter, int K,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 block(32, 4);
    dim3 grid((inter + 3) / 4, M);
    size_t grb = host_row_bytes(gate_type, K);
    size_t urb = host_row_bytes(up_type, K);
    if (((gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0) || (gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K)) && M <= 64 && K <= 16384) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        launch_quant_q8_1(x, qx, M, K, s);
        if (gate_type == FC_TYPE_Q4_K) {
            dim3 g_tile = fc_gfx12_safe_grid(dim3((inter + 3) / 4, (M + 7) / 8), block);
            k_dense_gate_up_swiglu_dp4a_q4_k_tile<8><<<g_tile, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, h_out, M, inter, K);
        } else if (M > 1) {
            dim3 g_tile = fc_gfx12_safe_grid(dim3((inter + 3) / 4, (M + 7) / 8), block);
            k_dense_gate_up_swiglu_dp4a_q8_0_tile<8><<<g_tile, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, h_out, M, inter, K);
        } else {
            k_dense_gate_up_swiglu_dp4a_q8_0<<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, h_out, inter, K);
        }
        return (int)cudaGetLastError();
    }
    k_dense_gate_up_swiglu_fb<<<grid, block, 0, s>>>((const uint8_t*)W_gate, gate_type, grb, (const uint8_t*)W_up, up_type, urb, x, h_out, inter, K);
    return (int)cudaGetLastError();
}


int fc_quantize_q8_1(const float* x, void* qx_out, int M, int K, void* stream) {
    launch_quant_q8_1(x, (FcBlockQ8_1*)qx_out, M, K, (cudaStream_t)stream);
    return (int)cudaGetLastError();
}

int fc_gemv_q8_1(
    const void* W, int ggml_type,
    const void* qx_ptr, const float* x_fb, float* y,
    int M, int N, int K,
    void* stream
) {
    size_t rb = host_row_bytes(ggml_type, K);
    cudaStream_t s = (cudaStream_t)stream;
    if (ggml_type == FC_TYPE_Q8_0 && M <= 16 && N >= 1024 && (K & 31) == 0 && M >= fc_wmma_m_threshold()) {
        dim3 b(32, 4);
        dim3 g = fc_gfx12_safe_grid(dim3((N + 15) / 16, 1), b);
        k_gemm_q8_0_wmma_smalln<<<g, b, 0, s>>>((const uint8_t*)W, (const FcBlockQ8_1*)qx_ptr, y, M, N, K);
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_Q6_K && M > 1 && (K & 511) == 0) {
        int dev = 0; cudaGetDevice(&dev);
        const FcBlockQ8_1* qx = (const FcBlockQ8_1*)qx_ptr;
        int nb_q8 = K >> 5;
        dim3 g_xs((nb_q8 + 3) / 4, M);
        k_compute_xsum16<<<g_xs, dim3(32, 4), 0, s>>>(qx, g_xsum16_buf[dev], nb_q8);
        if (M <= 8) {
            dim3 block(32, 4);
            dim3 grid = fc_gfx12_safe_grid(dim3((N + 3) / 4, 1), block);
            switch (M) {
                case 2: k_q6k_direct_xsum_tpl<2><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                case 3: k_q6k_direct_xsum_tpl<3><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                case 4: k_q6k_direct_xsum_tpl<4><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                case 5: k_q6k_direct_xsum_tpl<5><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                case 6: k_q6k_direct_xsum_tpl<6><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                case 7: k_q6k_direct_xsum_tpl<7><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
                default: k_q6k_direct_xsum_tpl<8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, N, K); break;
            }
        } else {
            dim3 b8(32, 8);
            dim3 grid = fc_gfx12_safe_grid(dim3((N + 7) / 8, (M + 7) / 8), b8);
            k_gemm_dp4a_q6_k_smem_xsum8<<<grid, b8, 0, s>>>((const uint8_t*)W, rb, qx, g_xsum16_buf[dev], y, M, N, K);
        }
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_BF16 && (K & 7) == 0) {
        launch_gemm_bf16_vec8((const uint16_t*)W, x_fb, y, M, N, K, s);
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_F32 && N <= 512 && K >= 2048 && (K & 3) == 0) {
        dim3 b_sk(32, 4);
        dim3 g1 = fc_gfx12_safe_grid(dim3(N, 1), b_sk);
        dim3 g8 = fc_gfx12_safe_grid(dim3(N, (M + 7) / 8), b_sk);
        switch (M) {
            case 1: k_gemm_f32_tile_splitk_vec4<1, 4><<<g1, b_sk, 0, s>>>((const float*)W, x_fb, y, M, N, K); break;
            case 2: k_gemm_f32_tile_splitk_vec4<2, 4><<<g1, b_sk, 0, s>>>((const float*)W, x_fb, y, M, N, K); break;
            case 3: k_gemm_f32_tile_splitk_vec4<3, 4><<<g1, b_sk, 0, s>>>((const float*)W, x_fb, y, M, N, K); break;
            case 4: k_gemm_f32_tile_splitk_vec4<4, 4><<<g1, b_sk, 0, s>>>((const float*)W, x_fb, y, M, N, K); break;
            case 5: k_gemm_f32_tile_splitk_vec4<5, 4><<<g1, b_sk, 0, s>>>((const float*)W, x_fb, y, M, N, K); break;
            case 6: k_gemm_f32_tile_splitk_vec4<6, 4><<<g1, b_sk, 0, s>>>((const float*)W, x_fb, y, M, N, K); break;
            case 7: k_gemm_f32_tile_splitk_vec4<7, 4><<<g1, b_sk, 0, s>>>((const float*)W, x_fb, y, M, N, K); break;
            default: k_gemm_f32_tile_splitk_vec4<8, 4><<<g8, b_sk, 0, s>>>((const float*)W, x_fb, y, M, N, K); break;
        }
        return (int)cudaGetLastError();
    }
    if (ggml_type != FC_TYPE_Q8_0 && ggml_type != FC_TYPE_Q4_K && ggml_type != FC_TYPE_Q5_K) {
        dim3 block(32, 4);
        dim3 grid((N + 3) / 4, M);
        k_gemv<<<grid, block, 0, s>>>((const uint8_t*)W, ggml_type, rb, x_fb, y, N, K);
        return (int)cudaGetLastError();
    }
    const FcBlockQ8_1* qx = (const FcBlockQ8_1*)qx_ptr;
    if (ggml_type == FC_TYPE_Q8_0 && K == 512 && N >= 512 && M >= 1 && M <= 8) {
        dim3 g_hw((N + 7) / 8, 1);
        dim3 b_hw(32, 4);
        switch (M) {
            case 1: k_q8_0_k512_halfwarp<1><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, qx, y, N); break;
            case 2: k_q8_0_k512_halfwarp<2><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, qx, y, N); break;
            case 3: k_q8_0_k512_halfwarp<3><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, qx, y, N); break;
            case 4: k_q8_0_k512_halfwarp<4><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, qx, y, N); break;
            case 5: k_q8_0_k512_halfwarp<5><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, qx, y, N); break;
            case 6: k_q8_0_k512_halfwarp<6><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, qx, y, N); break;
            case 7: k_q8_0_k512_halfwarp<7><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, qx, y, N); break;
            default: k_q8_0_k512_halfwarp<8><<<g_hw, b_hw, 0, s>>>((const uint8_t*)W, rb, qx, y, N); break;
        }
        return (int)cudaGetLastError();
    }
    if (M == 1 && N <= 512 && K >= 2048) {
        if (K >= 4096 || N <= 260) {
            dim3 block(32, 4); dim3 grid = fc_gfx12_safe_grid(dim3(N, M), block);
            if (ggml_type == FC_TYPE_Q8_0)      k_gemv_dp4a_splitk<FC_TYPE_Q8_0, 4><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            else if (ggml_type == FC_TYPE_Q4_K) k_gemv_dp4a_splitk<FC_TYPE_Q4_K, 4><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            else                                k_gemv_dp4a_splitk<FC_TYPE_Q5_K, 4><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
        } else {
            dim3 block(32, 2); dim3 grid(N, M);
            if (ggml_type == FC_TYPE_Q8_0)      k_gemv_dp4a_splitk<FC_TYPE_Q8_0, 2><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            else if (ggml_type == FC_TYPE_Q4_K) k_gemv_dp4a_splitk<FC_TYPE_Q4_K, 2><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            else                                k_gemv_dp4a_splitk<FC_TYPE_Q5_K, 2><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
        }
        return (int)cudaGetLastError();
    }
    if (M > 1 && (ggml_type == FC_TYPE_Q8_0 || ggml_type == FC_TYPE_Q4_K)) {
        if (ggml_type == FC_TYPE_Q8_0) launch_gemm_dp4a_bf<FC_TYPE_Q8_0>((const uint8_t*)W, rb, qx, y, M, N, K, s);
        else                           launch_gemm_dp4a_bf<FC_TYPE_Q4_K>((const uint8_t*)W, rb, qx, y, M, N, K, s);
        return (int)cudaGetLastError();
    }
    dim3 block(32, 4);
    dim3 grid = fc_gfx12_safe_grid(dim3((N + 3) / 4, M), block);
    if (ggml_type == FC_TYPE_Q8_0)      k_gemv_dp4a<FC_TYPE_Q8_0><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
    else if (ggml_type == FC_TYPE_Q4_K) k_gemv_dp4a<FC_TYPE_Q4_K><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
    else                                k_gemv_dp4a<FC_TYPE_Q5_K><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
    return (int)cudaGetLastError();
}

int fc_moe_gate_up_swiglu_q8_1(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const void* qx_ptr, const float* x_fb,
    const int32_t* expert_ids,
    float* h_out,
    void* qh_out,
    int M, int top_k, int inter, int K,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    const FcBlockQ8_1* qx = (const FcBlockQ8_1*)qx_ptr;
    dim3 block(32, 4);
    dim3 grid((inter + 3) / 4, top_k, M);
    size_t grb = host_row_bytes(gate_type, K);
    size_t urb = host_row_bytes(up_type, K);
    if (M >= 1 && M <= 8 && top_k <= 16 && (M * top_k) <= 128 && K == 2048 && (inter & 1) == 0 && ((gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0) || (gate_type == FC_TYPE_BF16 && up_type == FC_TYPE_BF16))) {
        int dev = 0; cudaGetDevice(&dev);
        MoeGroupMeta* gm = g_moe_grp[dev];
        k_moe_build_groups<<<1, 128, 0, s>>>(expert_ids, gm, M, top_k);
        dim3 g_sk2 = fc_gfx12_safe_grid(dim3(M * top_k, inter / 2), block);
        if (gate_type == FC_TYPE_Q8_0) {
            k_moe_gate_up_grouped_q8_0_splitk2<<<g_sk2, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, gm, h_out, top_k, inter);
        } else {
            k_moe_gate_up_grouped_bf16_splitk2<<<g_sk2, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const float4*)x_fb, gm, h_out, top_k, inter);
        }
    } else if (M >= 2 && M <= 8 && top_k <= 16 && (M * top_k) <= 128 && ((gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K) || (gate_type == FC_TYPE_Q5_K && up_type == FC_TYPE_Q5_K))) {
        int dev = 0; cudaGetDevice(&dev);
        MoeGroupMeta* gm = g_moe_grp[dev];
        k_moe_build_groups<<<1, 128, 0, s>>>(expert_ids, gm, M, top_k);
        dim3 g_grp = fc_gfx12_safe_grid_y(dim3((inter + 3) / 4, M * top_k), block);
        if (gate_type == FC_TYPE_Q4_K) {
            k_moe_gate_up_grouped_dp4a<FC_TYPE_Q4_K><<<g_grp, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, gm, h_out, top_k, inter, K);
        } else {
            k_moe_gate_up_grouped_dp4a<FC_TYPE_Q5_K><<<g_grp, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, gm, h_out, top_k, inter, K);
        }
    } else if (gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K) {
        grid = fc_gfx12_safe_grid(grid, block);
        k_moe_gate_up_q4k_pair<<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, expert_ids, h_out, top_k, inter, K);
    } else if (gate_type == FC_TYPE_Q5_K && up_type == FC_TYPE_Q5_K) {
        grid = fc_gfx12_safe_grid(grid, block);
        k_moe_gate_up_swiglu_dp4a<FC_TYPE_Q5_K, FC_TYPE_Q5_K><<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, expert_ids, h_out, top_k, inter, K);
    } else if (gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0) {
        grid = fc_gfx12_safe_grid(grid, block);
        k_moe_gate_up_swiglu_dp4a<FC_TYPE_Q8_0, FC_TYPE_Q8_0><<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, expert_ids, h_out, top_k, inter, K);
    } else {
        grid = fc_gfx12_safe_grid(grid, block);
        k_moe_gate_up_swiglu_fb<<<grid, block, 0, s>>>((const uint8_t*)W_gate, gate_type, grb, (const uint8_t*)W_up, up_type, urb, x_fb, expert_ids, h_out, top_k, inter, K);
    }
    if (qh_out) {
        if (M >= 2 && M <= 8 && top_k == 8 && inter == 512) {
            int dev = 0; cudaGetDevice(&dev);
            launch_quant_q8_1_xsum16(h_out, (FcBlockQ8_1*)qh_out, g_xsum16_moe_buf[dev], M * top_k, inter, s);
        } else {
            launch_quant_q8_1(h_out, (FcBlockQ8_1*)qh_out, M * top_k, inter, s);
        }
    }
    return (int)cudaGetLastError();
}

int fc_moe_down_combine_q8_1(
    const void* W_down, int down_type,
    const void* qh_in, const float* h_fb,
    const int32_t* expert_ids,
    const float* expert_weights,
    const float* shexp_out,
    const float* shexp_gate_w,
    const float* cur_x,
    float* shexp_scalar_scratch,
    float* y_out,
    int M, int top_k, int N, int inter, int K,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    k_shexp_gate_scalar<<<M, 256, 0, s>>>(shexp_gate_w, cur_x, shexp_scalar_scratch, K);
    size_t drb = host_row_bytes(down_type, inter);
    dim3 block(32, top_k);
    dim3 grid = fc_gfx12_safe_grid(dim3(N, M), block);
    const FcBlockQ8_1* qh = (const FcBlockQ8_1*)qh_in;
    if (M >= 1 && M <= 8 && top_k == 8 && inter == 512 && (N & 15) == 0 && N <= 2048 && (down_type == FC_TYPE_Q8_0 || down_type == FC_TYPE_BF16)) {
        int dev = 0; cudaGetDevice(&dev);
        MoeGroupMeta* gm = g_moe_grp[dev];
        float* tmp = g_moe_down_tmp[dev];
        k_moe_build_groups<<<1, 128, 0, s>>>(expert_ids, gm, M, top_k);
        dim3 b_g(32, 4);
        dim3 g_g = fc_gfx12_safe_grid_y(dim3(N / 16, M * top_k), b_g);
        if (down_type == FC_TYPE_Q8_0) {
            k_moe_down_grouped_512_q8_0_0lds<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, h_fb, expert_weights, gm, tmp, top_k, N);
        } else {
            k_moe_down_grouped_512_bf16_vec<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, h_fb, expert_weights, gm, tmp, top_k, N);
        }
        dim3 g_r((N + 63) / 64, M);
        k_moe_down_reduce_combine<<<g_r, 64, 0, s>>>(tmp, shexp_out, shexp_scalar_scratch, y_out, top_k, N);
        return (int)cudaGetLastError();
    }
    if (M == 1 && top_k == 8 && inter == 512 && (N & 15) == 0 && N <= 2048 && (down_type == FC_TYPE_Q5_K || down_type == FC_TYPE_Q6_K)) {
        int dev = 0; cudaGetDevice(&dev);
        float* tmp = g_moe_down_tmp[dev];
        dim3 b_p(32, 4);
        dim3 g_p = fc_gfx12_safe_grid_y(dim3(N / 16, top_k), b_p);
        if (down_type == FC_TYPE_Q5_K) {
            k_moe_down_m1_pipe2_q5k<<<g_p, b_p, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, tmp, N);
        } else {
            k_moe_down_m1_pipe2_q6k<<<g_p, b_p, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, tmp, N);
        }
        dim3 g_r((N + 63) / 64, 1);
        k_moe_down_reduce_combine<<<g_r, 64, 0, s>>>(tmp, shexp_out, shexp_scalar_scratch, y_out, top_k, N);
        return (int)cudaGetLastError();
    }
    if (M >= 2 && M <= 8 && top_k == 8 && inter == 512 && (N & 15) == 0 && N <= 2048 && (down_type == FC_TYPE_Q5_K || down_type == FC_TYPE_Q6_K)) {
        int dev = 0; cudaGetDevice(&dev);
        MoeGroupMeta* gm = g_moe_grp[dev];
        float* tmp = g_moe_down_tmp[dev];
        dim3 b_g(32, 4);
        dim3 g_g = fc_gfx12_safe_grid_y(dim3(N / 16, M * top_k), b_g);
        if (down_type == FC_TYPE_Q5_K) {
            k_moe_down_grouped_512_q5k_pipe2<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_weights, gm, tmp, top_k, N);
        } else {
            k_moe_down_grouped_512_q6k_pipe2<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, qh, g_xsum16_moe_buf[dev], expert_weights, gm, tmp, top_k, N);
        }
        dim3 g_r((N + 63) / 64, M);
        k_moe_down_reduce_combine<<<g_r, 64, 0, s>>>(tmp, shexp_out, shexp_scalar_scratch, y_out, top_k, N);
        return (int)cudaGetLastError();
    }
    if (down_type == FC_TYPE_Q5_K)      k_moe_down_combine_dp4a<FC_TYPE_Q5_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
    else if (down_type == FC_TYPE_Q4_K) k_moe_down_combine_dp4a<FC_TYPE_Q4_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
    else if (down_type == FC_TYPE_Q5_1) k_moe_down_combine_dp4a<FC_TYPE_Q5_1><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
    else if (down_type == FC_TYPE_Q8_0) k_moe_down_combine_dp4a<FC_TYPE_Q8_0><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
    else if (down_type == FC_TYPE_Q6_K) k_moe_down_combine_dp4a<FC_TYPE_Q6_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
    else                                k_moe_down_combine_fb<<<grid, block, 0, s>>>((const uint8_t*)W_down, down_type, drb, h_fb, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
    return (int)cudaGetLastError();
}

int fc_dense_gate_up_swiglu_q8_1(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const void* qx_ptr, const float* x_fb,
    float* h_out,
    int M, int inter, int K,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    dim3 block(32, 4);
    dim3 grid((inter + 3) / 4, M);
    size_t grb = host_row_bytes(gate_type, K);
    size_t urb = host_row_bytes(up_type, K);
    if (gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0) {
        if (M > 1) {
            if (inter <= 512 && K >= 2048) {
                dim3 b_sk(32, 2);
                switch (M) {
                    case 2: k_dense_gate_up_swiglu_dp4a_q8_0_tile_splitk<2, 2><<<dim3(inter, 1), b_sk, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    case 3: k_dense_gate_up_swiglu_dp4a_q8_0_tile_splitk<3, 2><<<dim3(inter, 1), b_sk, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    case 4: k_dense_gate_up_swiglu_dp4a_q8_0_tile_splitk<4, 2><<<dim3(inter, 1), b_sk, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    case 5: k_dense_gate_up_swiglu_dp4a_q8_0_tile_splitk<5, 2><<<dim3(inter, 1), b_sk, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    case 6: k_dense_gate_up_swiglu_dp4a_q8_0_tile_splitk<6, 2><<<dim3(inter, 1), b_sk, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    case 7: k_dense_gate_up_swiglu_dp4a_q8_0_tile_splitk<7, 2><<<dim3(inter, 1), b_sk, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    default: k_dense_gate_up_swiglu_dp4a_q8_0_tile_splitk<8, 2><<<dim3(inter, (M + 7) / 8), b_sk, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                }
            } else {
                dim3 g1 = fc_gfx12_safe_grid(dim3((inter + 3) / 4, 1), block);
                switch (M) {
                    case 2: k_dense_gate_up_swiglu_dp4a_q8_0_tile<2><<<g1, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    case 3: k_dense_gate_up_swiglu_dp4a_q8_0_tile<3><<<g1, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    case 4: k_dense_gate_up_swiglu_dp4a_q8_0_tile<4><<<g1, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    case 5: k_dense_gate_up_swiglu_dp4a_q8_0_tile<5><<<g1, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    case 6: k_dense_gate_up_swiglu_dp4a_q8_0_tile<6><<<g1, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    case 7: k_dense_gate_up_swiglu_dp4a_q8_0_tile<7><<<g1, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                    default: k_dense_gate_up_swiglu_dp4a_q8_0_tile<8><<<fc_gfx12_safe_grid(dim3((inter + 3) / 4, (M + 7) / 8), block), block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K); break;
                }
            }
        } else {
            k_dense_gate_up_swiglu_dp4a_q8_0<<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, inter, K);
        }
    } else {
        k_dense_gate_up_swiglu_fb<<<grid, block, 0, s>>>((const uint8_t*)W_gate, gate_type, grb, (const uint8_t*)W_up, up_type, urb, x_fb, h_out, inter, K);
    }
    return (int)cudaGetLastError();
}

int fc_hc_norm_q8_1(
    const float* res_hc, const float* w_norm,
    float* xn_out, void* qx_xn_out,
    int M, int embd, int hc, float eps, void* stream
) {
    dim3 grid(hc, M);
    k_hc_norm_q8_1_v5a<false><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (float*)res_hc, nullptr, nullptr, w_norm, xn_out, (FcBlockQ8_1*)qx_xn_out, embd, hc, eps
    );
    return (int)cudaGetLastError();
}


int fc_hc_combine_norm_q8_1(
    float* res_hc, const float* block_out, const float* inject,
    const float* w_norm, float* xn_out, void* qx_out,
    int M, int embd, int hc, float eps, void* stream
) {
    dim3 grid(hc, M);
    k_hc_norm_q8_1_v5a<true><<<grid, 256, 0, (cudaStream_t)stream>>>(
        res_hc, block_out, inject, w_norm, xn_out, (FcBlockQ8_1*)qx_out, embd, hc, eps
    );
    return (int)cudaGetLastError();
}

int fc_hc_scale_silu_split_q8_1(
    const float* lo_inject, void* qlo_out, float* inject_out,
    int M, int lr, int hc, int has_inject, void* stream
) {
    if ((lr & 31) != 0 || lr <= 0 || lr > 1024) return -2;
    k_hc_scale_silu_split_q8_1<<<M, lr, 0, (cudaStream_t)stream>>>(
        lo_inject, (FcBlockQ8_1*)qlo_out, inject_out, lr, hc, has_inject
    );
    return (int)cudaGetLastError();
}

int fc_hc_mix_fused_q8_1(
    const void* W_up, int up_type,
    const float* lo_inject, const float* xn,
    float* inject_out, float* cur_out, void* qx_cur_out,
    int M, int embd, int hc, int lr, int has_inject,
    void* stream
) {
    if (up_type != FC_TYPE_Q8_0 || (lr != 256 && lr != 320) || hc != 4 || (embd & 31) != 0 || M < 1 || M > 8) {
        return -1;
    }
    cudaStream_t s = (cudaStream_t)stream;
    size_t rb = host_row_bytes(FC_TYPE_Q8_0, lr);
    dim3 b(32, 8);
    dim3 g = fc_gfx12_safe_grid(dim3(embd / 32, 1), b);
    FcBlockQ8_1* qx = (FcBlockQ8_1*)qx_cur_out;
    if (lr == 256) {
        switch (M) {
            case 1: k_hc_mix_fused_q8_1<1><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 2: k_hc_mix_fused_q8_1<2><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 3: k_hc_mix_fused_q8_1<3><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 4: k_hc_mix_fused_q8_1<4><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 5: k_hc_mix_fused_q8_1<5><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 6: k_hc_mix_fused_q8_1<6><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 7: k_hc_mix_fused_q8_1<7><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            default: k_hc_mix_fused_q8_1<8><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
        }
    } else {
        switch (M) {
            case 1: k_hc_mix_fused_q8_1_lr320<1><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 2: k_hc_mix_fused_q8_1_lr320<2><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 3: k_hc_mix_fused_q8_1_lr320<3><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 4: k_hc_mix_fused_q8_1_lr320<4><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 5: k_hc_mix_fused_q8_1_lr320<5><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 6: k_hc_mix_fused_q8_1_lr320<6><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            case 7: k_hc_mix_fused_q8_1_lr320<7><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
            default: k_hc_mix_fused_q8_1_lr320<8><<<g, b, 0, s>>>((const uint8_t*)W_up, rb, lo_inject, xn, inject_out, cur_out, qx, embd, has_inject); break;
        }
    }
    return (int)cudaGetLastError();
}

int fc_hc_up_pre_mix_qlo(
    const void* W_up, int up_type,
    const void* qlo_ptr, const float* xn, float* mixed,
    int M, int embd, int hc, int lr, void* stream
) {
    if (up_type != FC_TYPE_Q8_0 || (lr & 31) != 0 || lr <= 0) return -2;
    size_t rb = host_row_bytes(up_type, lr);
    const FcBlockQ8_1* qlo = (const FcBlockQ8_1*)qlo_ptr;
    dim3 block(32, 4);
    dim3 g4 = fc_gfx12_safe_grid(dim3((embd + 3) / 4, 1), block);
    cudaStream_t s = (cudaStream_t)stream;
    if (lr == 256 && M == 8)      k_hc_up_pre_mix_qlo_tpl<8><<<g4, block, 0, s>>>((const uint8_t*)W_up, rb, qlo, xn, mixed, embd, hc);
    else if (lr == 256 && M == 1) k_hc_up_pre_mix_qlo_tpl<1><<<g4, block, 0, s>>>((const uint8_t*)W_up, rb, qlo, xn, mixed, embd, hc);
    else if (lr == 256 && M == 7) k_hc_up_pre_mix_qlo_tpl<7><<<g4, block, 0, s>>>((const uint8_t*)W_up, rb, qlo, xn, mixed, embd, hc);
    else if (lr == 256 && M == 6) k_hc_up_pre_mix_qlo_tpl<6><<<g4, block, 0, s>>>((const uint8_t*)W_up, rb, qlo, xn, mixed, embd, hc);
    else if (lr == 256 && M == 5) k_hc_up_pre_mix_qlo_tpl<5><<<g4, block, 0, s>>>((const uint8_t*)W_up, rb, qlo, xn, mixed, embd, hc);
    else if (lr == 256 && M == 4) k_hc_up_pre_mix_qlo_tpl<4><<<g4, block, 0, s>>>((const uint8_t*)W_up, rb, qlo, xn, mixed, embd, hc);
    else if (lr == 256 && M == 3) k_hc_up_pre_mix_qlo_tpl<3><<<g4, block, 0, s>>>((const uint8_t*)W_up, rb, qlo, xn, mixed, embd, hc);
    else if (lr == 256 && M == 2) k_hc_up_pre_mix_qlo_tpl<2><<<g4, block, 0, s>>>((const uint8_t*)W_up, rb, qlo, xn, mixed, embd, hc);
    else {
        dim3 g_gen = fc_gfx12_safe_grid(dim3((embd + 3) / 4, (M + 7) / 8), block);
        k_hc_up_pre_mix_qlo_gen<<<g_gen, block, 0, s>>>((const uint8_t*)W_up, rb, qlo, xn, mixed, M, embd, hc, lr);
    }
    return (int)cudaGetLastError();
}

extern int fc_hc_combine(float*, const float*, const float*, int, int, int, void*);

int fc_moe_down_combine_hc_norm_q8_1(
    const void* W_down, int down_type,
    const void* qh_in, const float* h_fb,
    const int32_t* expert_ids, const float* expert_weights,
    const float* shexp_out, const float* shexp_gate_w, const float* cur_x,
    float* shexp_scalar_scratch, float* block_out_fb,
    float* res_hc, const float* inject,
    const float* next_w_norm, float* next_xn, void* next_qx,
    int M, int top_k, int N, int inter, int K, int hc, float eps,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    size_t drb = host_row_bytes(down_type, inter);
    const FcBlockQ8_1* qh = (const FcBlockQ8_1*)qh_in;
    if (M >= 1 && M <= 8 && top_k == 8 && inter == 512 && N == 2048 && (down_type == FC_TYPE_Q8_0 || down_type == FC_TYPE_BF16)) {
        int dev = 0; cudaGetDevice(&dev);
        MoeGroupMeta* gm = g_moe_grp[dev];
        float* tmp = g_moe_down_tmp[dev];
        // g_moe_grp[dev] already built by fc_moe_gate_up_swiglu_q8_1 on the exact same expert_ids!
        dim3 b_g(32, 4);
        dim3 g_g = fc_gfx12_safe_grid_y(dim3(N / 16, M * top_k), b_g);
        if (down_type == FC_TYPE_Q8_0) {
            k_moe_down_grouped_512_q8_0_0lds<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, h_fb, expert_weights, gm, tmp, top_k, N);
        } else {
            k_moe_down_grouped_512_bf16_vec<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, h_fb, expert_weights, gm, tmp, top_k, N);
        }
        dim3 g_hc(hc, M);
        if (next_w_norm != nullptr) {
            k_moe_combine_hc_norm_q8_1<true><<<g_hc, 256, 0, s>>>(
                tmp, shexp_out, shexp_gate_w, cur_x, res_hc, inject,
                next_w_norm, next_xn, (FcBlockQ8_1*)next_qx, N, hc, eps
            );
        } else {
            k_moe_combine_hc_norm_q8_1<false><<<g_hc, 256, 0, s>>>(
                tmp, shexp_out, shexp_gate_w, cur_x, res_hc, inject,
                nullptr, nullptr, nullptr, N, hc, eps
            );
        }
        return (int)cudaGetLastError();
    }
    if (M >= 1 && M <= 8 && top_k == 8 && inter == 512 && N == 2048 && (down_type == FC_TYPE_Q5_K || down_type == FC_TYPE_Q6_K)) {
        int dev = 0; cudaGetDevice(&dev);
        float* tmp = g_moe_down_tmp[dev];
        if (M == 1) {
            dim3 b_p(32, 4); dim3 g_p = fc_gfx12_safe_grid_y(dim3(N / 16, top_k), b_p);
            if (down_type == FC_TYPE_Q5_K)
                k_moe_down_m1_pipe2_q5k<<<g_p, b_p, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, tmp, N);
            else
                k_moe_down_m1_pipe2_q6k<<<g_p, b_p, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, tmp, N);
        } else {
            MoeGroupMeta* gm = g_moe_grp[dev];
            dim3 b_g(32, 4); dim3 g_g = fc_gfx12_safe_grid_y(dim3(N / 16, M * top_k), b_g);
            if (down_type == FC_TYPE_Q5_K)
                k_moe_down_grouped_512_q5k_pipe2<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_weights, gm, tmp, top_k, N);
            else
                k_moe_down_grouped_512_q6k_pipe2<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, qh, g_xsum16_moe_buf[dev], expert_weights, gm, tmp, top_k, N);
        }
        dim3 g_hc(hc, M);
        if (next_w_norm != nullptr) {
            k_moe_combine_hc_norm_q8_1<true><<<g_hc, 256, 0, s>>>(
                tmp, shexp_out, shexp_gate_w, cur_x, res_hc, inject,
                next_w_norm, next_xn, (FcBlockQ8_1*)next_qx, N, hc, eps
            );
        } else {
            k_moe_combine_hc_norm_q8_1<false><<<g_hc, 256, 0, s>>>(
                tmp, shexp_out, shexp_gate_w, cur_x, res_hc, inject,
                nullptr, nullptr, nullptr, N, hc, eps
            );
        }
        return (int)cudaGetLastError();
    }
    int rc = fc_moe_down_combine_q8_1(
        W_down, down_type, qh_in, h_fb, expert_ids, expert_weights,
        shexp_out, shexp_gate_w, cur_x, shexp_scalar_scratch, block_out_fb,
        M, top_k, N, inter, K, stream
    );
    if (rc != 0) return rc;
    if (next_w_norm != nullptr) {
        return fc_hc_combine_norm_q8_1(res_hc, block_out_fb, inject, next_w_norm, next_xn, next_qx, M, N, hc, eps, stream);
    }
    return fc_hc_combine(res_hc, block_out_fb, inject, M, N, hc, stream);
}


int fc_gemv_q8_1_dual(
    const void* W0, int dt0, float* y0, int N0,
    const void* W1, int dt1, float* y1, int N1,
    const void* qx_ptr, const float* x_fb,
    int M, int K, void* stream
) {
    if (dt0 == FC_TYPE_Q8_0 && dt1 == FC_TYPE_Q8_0 && M <= 16 && (N0 & 15) == 0 && (N0 + N1) >= 1024 && (K & 31) == 0 && M >= fc_wmma_m_threshold()) {
        dim3 b(32, 4), g = fc_gfx12_safe_grid(dim3((N0 + N1 + 15) / 16, 1), b);
        k_gemm_q8_0_wmma_smalln_multi<2><<<g, b, 0, (cudaStream_t)stream>>>(
            (const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, nullptr, nullptr, 0,
            (const FcBlockQ8_1*)qx_ptr, M, K
        );
        return (int)cudaGetLastError();
    }
    if (dt0 == FC_TYPE_Q8_0 && dt1 == FC_TYPE_Q8_0 && M >= 1 && M <= 8) {
        size_t rb = host_row_bytes(FC_TYPE_Q8_0, K);
        dim3 b(32, 4), g = fc_gfx12_safe_grid(dim3((N0 + N1 + 3) / 4, 1), b);
        cudaStream_t s = (cudaStream_t)stream;
        const FcBlockQ8_1* qx = (const FcBlockQ8_1*)qx_ptr;
        switch (M) {
            case 1: k_gemm_q8_0_multi<1, 2><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, nullptr, nullptr, 0, rb, qx, K); break;
            case 2: k_gemm_q8_0_multi<2, 2><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, nullptr, nullptr, 0, rb, qx, K); break;
            case 3: k_gemm_q8_0_multi<3, 2><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, nullptr, nullptr, 0, rb, qx, K); break;
            case 4: k_gemm_q8_0_multi<4, 2><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, nullptr, nullptr, 0, rb, qx, K); break;
            case 5: k_gemm_q8_0_multi<5, 2><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, nullptr, nullptr, 0, rb, qx, K); break;
            case 6: k_gemm_q8_0_multi<6, 2><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, nullptr, nullptr, 0, rb, qx, K); break;
            case 7: k_gemm_q8_0_multi<7, 2><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, nullptr, nullptr, 0, rb, qx, K); break;
            default: k_gemm_q8_0_multi<8, 2><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, nullptr, nullptr, 0, rb, qx, K); break;
        }
        return (int)cudaGetLastError();
    }
    int rc = fc_gemv_q8_1(W0, dt0, qx_ptr, x_fb, y0, M, N0, K, stream);
    if (rc != 0) return rc;
    return fc_gemv_q8_1(W1, dt1, qx_ptr, x_fb, y1, M, N1, K, stream);
}

int fc_gemv_q8_1_triple(
    const void* W0, int dt0, float* y0, int N0,
    const void* W1, int dt1, float* y1, int N1,
    const void* W2, int dt2, float* y2, int N2,
    const void* qx_ptr, const float* x_fb,
    int M, int K, void* stream
) {
    if (dt0 == FC_TYPE_Q8_0 && dt1 == FC_TYPE_Q8_0 && dt2 == FC_TYPE_Q8_0 && M <= 16 && (N0 & 15) == 0 && (N1 & 15) == 0 && (N0 + N1 + N2) >= 1024 && (K & 31) == 0 && M >= fc_wmma_m_threshold()) {
        dim3 b(32, 4), g = fc_gfx12_safe_grid(dim3((N0 + N1 + N2 + 15) / 16, 1), b);
        k_gemm_q8_0_wmma_smalln_multi<3><<<g, b, 0, (cudaStream_t)stream>>>(
            (const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, (const uint8_t*)W2, y2, N2,
            (const FcBlockQ8_1*)qx_ptr, M, K
        );
        return (int)cudaGetLastError();
    }
    if (dt0 == FC_TYPE_Q8_0 && dt1 == FC_TYPE_Q8_0 && dt2 == FC_TYPE_Q8_0 && M >= 1 && M <= 8) {
        size_t rb = host_row_bytes(FC_TYPE_Q8_0, K);
        dim3 b(32, 4), g = fc_gfx12_safe_grid(dim3((N0 + N1 + N2 + 3) / 4, 1), b);
        cudaStream_t s = (cudaStream_t)stream;
        const FcBlockQ8_1* qx = (const FcBlockQ8_1*)qx_ptr;
        switch (M) {
            case 1: k_gemm_q8_0_multi<1, 3><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, (const uint8_t*)W2, y2, N2, rb, qx, K); break;
            case 2: k_gemm_q8_0_multi<2, 3><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, (const uint8_t*)W2, y2, N2, rb, qx, K); break;
            case 3: k_gemm_q8_0_multi<3, 3><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, (const uint8_t*)W2, y2, N2, rb, qx, K); break;
            case 4: k_gemm_q8_0_multi<4, 3><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, (const uint8_t*)W2, y2, N2, rb, qx, K); break;
            case 5: k_gemm_q8_0_multi<5, 3><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, (const uint8_t*)W2, y2, N2, rb, qx, K); break;
            case 6: k_gemm_q8_0_multi<6, 3><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, (const uint8_t*)W2, y2, N2, rb, qx, K); break;
            case 7: k_gemm_q8_0_multi<7, 3><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, (const uint8_t*)W2, y2, N2, rb, qx, K); break;
            default: k_gemm_q8_0_multi<8, 3><<<g, b, 0, s>>>((const uint8_t*)W0, y0, N0, (const uint8_t*)W1, y1, N1, (const uint8_t*)W2, y2, N2, rb, qx, K); break;
        }
        return (int)cudaGetLastError();
    }
    int rc = fc_gemv_q8_1(W0, dt0, qx_ptr, x_fb, y0, M, N0, K, stream);
    if (rc != 0) return rc;
    rc = fc_gemv_q8_1(W1, dt1, qx_ptr, x_fb, y1, M, N1, K, stream);
    if (rc != 0) return rc;
    return fc_gemv_q8_1(W2, dt2, qx_ptr, x_fb, y2, M, N2, K, stream);
}

} // extern "C"  


// ======================== HYBRID HOT/COLD MoE KERNELS (DUAL-HIP) ========================
static inline size_t fc_align64(size_t x) { return (x + 63ull) & ~63ull; }

template <bool HAS_COLD, bool HAS_NORM, int EMBD>
__global__ void k_cold_hc_combine_norm_q8_1_2048(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ cold_out,
    const float* __restrict__ inject,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_out,
    FcBlockQ8_1* __restrict__ qx_out,
    int hc, float eps
) {
    constexpr int K_ITERS = EMBD / 256;
    constexpr int NB = EMBD / 32;
    const int c = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float* res_c = res_hc + ((size_t)tok * hc + c) * EMBD;
    const float* bo_t = block_out + (size_t)tok * EMBD;
    const float* co_t = HAS_COLD ? (cold_out + (size_t)tok * EMBD) : nullptr;
    const float inj_w = 2.0f * fc_sigmoid(inject[(size_t)tok * hc + c]);

    float vals[K_ITERS];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < K_ITERS; ++k) {
        const int b = wid + (k << 3);
        const int d = (b << 5) + lane;
        float bo = bo_t[d];
        if (HAS_COLD) bo += co_t[d];
        const float v = res_c[d] + bo * inj_w;
        res_c[d] = v;
        if (HAS_NORM) {
            vals[k] = v;
            ss += v * v;
        }
    }
    if (!HAS_NORM) return;

    __shared__ float s_sum[8];
    ss = fc_warp_sum(ss);
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot * (1.0f / (float)EMBD) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    const float* w = w_norm + (size_t)c * EMBD;
    float* xn_c = xn_out + ((size_t)tok * hc + c) * EMBD;
    FcBlockQ8_1* qx_c = qx_out + ((size_t)tok * hc + c) * NB;

#pragma unroll
    for (int k = 0; k < K_ITERS; ++k) {
        const int b = wid + (k << 3);
        const int d = (b << 5) + lane;
        const float y = vals[k] * inv_rms * w[d];
        xn_c[d] = y;
        float amax = fabsf(y);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float dsc = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(y * inv);
        qx_c[b].qs[lane] = (int8_t)q;
        float sum_q = fc_warp_sum((float)q);
        if (lane == 0) qx_c[b].ds = __halves2half2(__float2half(dsc), __float2half(dsc * sum_q));
    }
}

__global__ void k_moe_split_pack_tx(
    const int32_t* __restrict__ expert_ids,
    const float*   __restrict__ expert_wts,
    const int32_t* __restrict__ expert_map,
    const uint8_t* __restrict__ qx_cur,
    int32_t* __restrict__ hot_ids,
    uint8_t* __restrict__ tx_dev,
    uint32_t* __restrict__ expert_hist,
    int total_slots,
    size_t off_cids, size_t off_cwts, size_t off_qx, size_t qx_bytes
) {
    int32_t* n_cold_ptr = (int32_t*)tx_dev;
    int32_t* cold_ids   = (int32_t*)(tx_dev + off_cids);
    float*   cold_wts   = (float*)(tx_dev + off_cwts);
    uint8_t* qx_dst     = tx_dev + off_qx;

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    for (int i = tid; i < total_slots; i += stride) {
        const int e = expert_ids[i];
        if (expert_hist != nullptr && e >= 0 && e < 512) {
            atomicAdd(&expert_hist[e], 1u);
        }
        const int m = (e >= 0 && e < 512) ? expert_map[e] : -1;
        if (m >= 0) {
            hot_ids[i] = m;
            cold_ids[i] = -1;
            cold_wts[i] = 0.0f;
        } else {
            hot_ids[i] = -1;
            cold_ids[i] = -m - 1;
            cold_wts[i] = expert_wts[i];
            atomicAdd(n_cold_ptr, 1);
        }
    }

    const size_t n_u32 = qx_bytes >> 2;
    const uint32_t* src32 = (const uint32_t*)qx_cur;
    uint32_t* dst32 = (uint32_t*)qx_dst;
    for (size_t i = (size_t)tid; i < n_u32; i += (size_t)stride) {
        dst32[i] = src32[i];
    }
}

// Q5_1 M<=8 grouped MoE Down (inter<=768, N%16==0): 2-row VMEM pipelining + LDS qh + 16-lane coalesced stores!
// Grid: (N/16, max_u), Block: (32, 4) -> 16 rows/CTA (4 rows/warp, 2 pairs)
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
        const int c_u = (int)meta->count[u];
        if (tid < c_u) {
            const int t = (int)meta->toks[u][tid], sl = (int)meta->slots[u][tid];
            s_flat_ts[tid] = t * top_k + sl;
            s_wts[tid] = expert_weights[(size_t)t * top_k + sl];
        } else {
            s_flat_ts[tid] = 0;
            s_wts[tid] = 0.0f;
        }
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
__global__ void k_moe_down_grouped_q8_0_pipe2(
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
        const int c_u = (int)meta->count[u];
        if (tid < c_u) {
            const int t = (int)meta->toks[u][tid], sl = (int)meta->slots[u][tid];
            s_flat_ts[tid] = t * top_k + sl;
            s_wts[tid] = expert_weights[(size_t)t * top_k + sl];
        } else {
            s_flat_ts[tid] = 0;
            s_wts[tid] = 0.0f;
        }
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

__global__ void k_moe_down_reduce_combine_masked(
    const float* __restrict__ tmp_out,
    const int32_t* __restrict__ active_ids,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_scalar,
    float* __restrict__ y_out,
    int top_k, int N
) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (j >= N) return;
    float sum = 0.0f;
    const size_t base = (size_t)tok * top_k * N + j;
    const int32_t* aids = active_ids + (size_t)tok * top_k;
    for (int k = 0; k < top_k; ++k) {
        if (aids[k] >= 0) sum += tmp_out[base + (size_t)k * N];
    }
    y_out[(size_t)tok * N + j] = sum + shexp_out[(size_t)tok * N + j] * shexp_gate_scalar[tok];
}

__global__ void k_add_vec_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_add_vec_f4(float4* __restrict__ dst, const float4* __restrict__ src, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 a = dst[i];
        float4 b = src[i];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        dst[i] = a;
    }
}

__global__ void k_moe_split_pack_tx_zc(
    const int32_t* __restrict__ expert_ids,
    const float*   __restrict__ expert_wts,
    const int32_t* __restrict__ expert_map,
    const uint4*   __restrict__ qx_cur4,
    int32_t* __restrict__ hot_ids,
    uint8_t* __restrict__ tx_dev_mapped,
    uint32_t* __restrict__ expert_hist,
    int total_slots,
    size_t off_cids, size_t off_cwts, size_t off_qx, int qx_n16,
    uint64_t* __restrict__ tx_seq_dev
) {
    __shared__ int s_ncold;
    const int tid = threadIdx.x;
    if (tid == 0) s_ncold = 0;
    __syncthreads();

    int32_t* cold_ids = (int32_t*)(tx_dev_mapped + off_cids);
    float*   cold_wts = (float*)(tx_dev_mapped + off_cwts);
    uint4*   qx_dst4  = (uint4*)(tx_dev_mapped + off_qx);

    if (tid < total_slots) {
        const int e = expert_ids[tid];
        if (expert_hist != nullptr && e >= 0 && e < 512) {
            atomicAdd(&expert_hist[e], 1u);
        }
        const int m = (e >= 0 && e < 512) ? expert_map[e] : -1;
        if (m >= 0) {
            hot_ids[tid] = m;
            cold_ids[tid] = -1;
            cold_wts[tid] = 0.0f;
        } else {
            hot_ids[tid] = -1;
            cold_ids[tid] = -m - 1;
            cold_wts[tid] = expert_wts[tid];
            atomicAdd(&s_ncold, 1);
        }
    }

    for (int i = tid; i < qx_n16; i += 256) {
        qx_dst4[i] = qx_cur4[i];
    }

    __syncthreads();
    if (tid == 0) {
        uint64_t seq = (*tx_seq_dev) + 1ull;
        *tx_seq_dev = seq;
        __threadfence_system();
        volatile uint64_t* hdr = (volatile uint64_t*)tx_dev_mapped;
        *hdr = (seq << 32) | (uint64_t)(uint32_t)s_ncold;
        __threadfence_system();
    }
}

extern "C" {

int fc_moe_split_pack_tx(
    const int32_t* expert_ids, const float* expert_wts,
    const int32_t* expert_map, const void* qx_cur,
    int32_t* hot_ids, void* tx_dev, void* tx_host,
    uint32_t* expert_hist,
    int M, int top_k, int nb_k,
    void* ev_tx, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    const int total_slots = M * top_k;
    const size_t off_cids = 64;
    const size_t off_cwts = off_cids + fc_align64((size_t)total_slots * 4);
    const size_t off_qx   = off_cwts + fc_align64((size_t)total_slots * 4);
    const size_t qx_bytes = (size_t)M * nb_k * sizeof(FcBlockQ8_1);
    const size_t total_tx = off_qx + qx_bytes;

    cudaMemsetAsync(tx_dev, 0, 8, s);
    int n_blk = (M <= 8) ? 16 : 64;
    k_moe_split_pack_tx<<<n_blk, 256, 0, s>>>(
        expert_ids, expert_wts, expert_map, (const uint8_t*)qx_cur,
        hot_ids, (uint8_t*)tx_dev, expert_hist,
        total_slots, off_cids, off_cwts, off_qx, qx_bytes
    );
    cudaError_t e = cudaMemcpyAsync(tx_host, tx_dev, total_tx, cudaMemcpyDeviceToHost, s);
    if (e != cudaSuccess) return (int)e;
    if (ev_tx != nullptr) {
        e = hipEventRecord((hipEvent_t)ev_tx, (hipStream_t)s);
        if (e != cudaSuccess) return (int)e;
    }
    return (int)cudaGetLastError();
}

int fc_moe_split_pack_tx_zc(
    const int32_t* expert_ids, const float* expert_wts,
    const int32_t* expert_map, const void* qx_cur,
    int32_t* hot_ids, void* tx_dev_mapped,
    uint32_t* expert_hist,
    int M, int top_k, int nb_k,
    uint64_t* tx_seq_dev, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    const int total_slots = M * top_k;
    const size_t off_cids = 64;
    const size_t off_cwts = off_cids + fc_align64((size_t)total_slots * 4);
    const size_t off_qx   = off_cwts + fc_align64((size_t)total_slots * 4);
    const size_t qx_bytes = (size_t)M * nb_k * sizeof(FcBlockQ8_1);
    const int qx_n16 = (int)(qx_bytes >> 4);
    k_moe_split_pack_tx_zc<<<1, 256, 0, s>>>(
        expert_ids, expert_wts, expert_map, (const uint4*)qx_cur,
        hot_ids, (uint8_t*)tx_dev_mapped, expert_hist,
        total_slots, off_cids, off_cwts, off_qx, qx_n16, tx_seq_dev
    );
    return (int)cudaGetLastError();
}

int fc_moe_down_hot_only_q8_1(
    const void* W_down, int down_type,
    const void* qh_in, const float* h_fb,
    const int32_t* hot_ids, const float* expert_weights,
    const float* shexp_out, const float* shexp_gate_w, const float* cur_x,
    float* shexp_scalar_scratch, float* block_out,
    int M, int top_k, int N, int inter, int K,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    k_shexp_gate_scalar<<<M, 256, 0, s>>>(shexp_gate_w, cur_x, shexp_scalar_scratch, K);
    size_t drb = host_row_bytes(down_type, inter);
    const FcBlockQ8_1* qh = (const FcBlockQ8_1*)qh_in;

    if (M >= 1 && M <= 8 && top_k == 8 && inter == 512 && (N & 15) == 0 && N <= 2048 && (down_type == FC_TYPE_Q8_0 || down_type == FC_TYPE_BF16)) {
        int dev = 0; cudaGetDevice(&dev);
        MoeGroupMeta* gm = g_moe_grp[dev];
        float* tmp = g_moe_down_tmp[dev];
        // Note: fc_moe_gate_up_swiglu_q8_1 just populated g_moe_grp[dev] from identical hot_ids!
        dim3 b_g(32, 4);
        dim3 g_g = fc_gfx12_safe_grid_y(dim3(N / 16, M * top_k), b_g);
        if (down_type == FC_TYPE_Q8_0) {
            k_moe_down_grouped_512_q8_0_0lds<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, h_fb, expert_weights, gm, tmp, top_k, N);
        } else {
            k_moe_down_grouped_512_bf16_vec<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, h_fb, expert_weights, gm, tmp, top_k, N);
        }
        dim3 g_r((N + 63) / 64, M);
        k_moe_down_reduce_combine_masked<<<g_r, 64, 0, s>>>(tmp, hot_ids, shexp_out, shexp_scalar_scratch, block_out, top_k, N);
        return (int)cudaGetLastError();
    }
    if (M == 1 && top_k == 8 && inter == 512 && (N & 15) == 0 && N <= 2048 && (down_type == FC_TYPE_Q5_K || down_type == FC_TYPE_Q6_K)) {
        int dev = 0; cudaGetDevice(&dev);
        float* tmp = g_moe_down_tmp[dev];
        dim3 b_p(32, 4);
        dim3 g_p = fc_gfx12_safe_grid_y(dim3(N / 16, top_k), b_p);
        if (down_type == FC_TYPE_Q5_K) {
            k_moe_down_m1_pipe2_q5k<<<g_p, b_p, 0, s>>>((const uint8_t*)W_down, drb, qh, hot_ids, expert_weights, tmp, N);
        } else {
            k_moe_down_m1_pipe2_q6k<<<g_p, b_p, 0, s>>>((const uint8_t*)W_down, drb, qh, hot_ids, expert_weights, tmp, N);
        }
        dim3 g_r((N + 63) / 64, 1);
        k_moe_down_reduce_combine_masked<<<g_r, 64, 0, s>>>(tmp, hot_ids, shexp_out, shexp_scalar_scratch, block_out, top_k, N);
        return (int)cudaGetLastError();
    }
    if (M >= 2 && M <= 8 && top_k == 8 && inter == 512 && (N & 15) == 0 && N <= 2048 && (down_type == FC_TYPE_Q5_K || down_type == FC_TYPE_Q6_K)) {
        int dev = 0; cudaGetDevice(&dev);
        MoeGroupMeta* gm = g_moe_grp[dev];
        float* tmp = g_moe_down_tmp[dev];
        k_moe_build_groups<<<1, 128, 0, s>>>(hot_ids, gm, M, top_k);
        dim3 b_g(32, 4);
        dim3 g_g = fc_gfx12_safe_grid_y(dim3(N / 16, M * top_k), b_g);
        if (down_type == FC_TYPE_Q5_K) {
            k_moe_down_grouped_512_q5k_pipe2<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_weights, gm, tmp, top_k, N);
        } else {
            k_moe_down_grouped_512_q6k_pipe2<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, qh, g_xsum16_moe_buf[dev], expert_weights, gm, tmp, top_k, N);
        }
        dim3 g_r((N + 63) / 64, M);
        k_moe_down_reduce_combine_masked<<<g_r, 64, 0, s>>>(tmp, hot_ids, shexp_out, shexp_scalar_scratch, block_out, top_k, N);
        return (int)cudaGetLastError();
    }
    if (M >= 1 && M <= 8 && top_k <= 16 && (M * top_k) <= 128 && (inter & 31) == 0 && inter <= 768 && (N & 15) == 0 && N <= 4096 && qh != nullptr && (down_type == FC_TYPE_Q5_1 || down_type == FC_TYPE_Q8_0)) {
        int dev = 0; cudaGetDevice(&dev);
        MoeGroupMeta* gm = g_moe_grp[dev];
        float* tmp = g_moe_down_tmp[dev];
        k_moe_build_groups<<<1, 128, 0, s>>>(hot_ids, gm, M, top_k);
        dim3 b_g(32, 4);
        dim3 g_g = fc_gfx12_safe_grid_y(dim3(N / 16, M * top_k), b_g);
        if (down_type == FC_TYPE_Q5_1) {
            k_moe_down_grouped_q5_1_pipe2<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_weights, gm, tmp, top_k, N, inter);
        } else {
            k_moe_down_grouped_q8_0_pipe2<<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_weights, gm, tmp, top_k, N, inter);
        }
        dim3 g_r((N + 63) / 64, M);
        k_moe_down_reduce_combine_masked<<<g_r, 64, 0, s>>>(tmp, hot_ids, shexp_out, shexp_scalar_scratch, block_out, top_k, N);
        return (int)cudaGetLastError();
    }
    dim3 block(32, top_k);
    dim3 grid = fc_gfx12_safe_grid(dim3(N, M), block);
    if (down_type == FC_TYPE_Q5_K)      k_moe_down_combine_dp4a<FC_TYPE_Q5_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, hot_ids, expert_weights, shexp_out, shexp_scalar_scratch, block_out, top_k, N, inter);
    else if (down_type == FC_TYPE_Q4_K) k_moe_down_combine_dp4a<FC_TYPE_Q4_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, hot_ids, expert_weights, shexp_out, shexp_scalar_scratch, block_out, top_k, N, inter);
    else if (down_type == FC_TYPE_Q5_1) k_moe_down_combine_dp4a<FC_TYPE_Q5_1><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, hot_ids, expert_weights, shexp_out, shexp_scalar_scratch, block_out, top_k, N, inter);
    else if (down_type == FC_TYPE_Q8_0) k_moe_down_combine_dp4a<FC_TYPE_Q8_0><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, hot_ids, expert_weights, shexp_out, shexp_scalar_scratch, block_out, top_k, N, inter);
    else if (down_type == FC_TYPE_Q6_K) k_moe_down_combine_dp4a<FC_TYPE_Q6_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, hot_ids, expert_weights, shexp_out, shexp_scalar_scratch, block_out, top_k, N, inter);
    else                                k_moe_down_combine_fb<<<grid, block, 0, s>>>((const uint8_t*)W_down, down_type, drb, h_fb, hot_ids, expert_weights, shexp_out, shexp_scalar_scratch, block_out, top_k, N, inter);
    return (int)cudaGetLastError();
}

int fc_add_cold_and_hc_combine_norm_q8_1(
    float* block_out, const float* cold_out,
    float* res_hc, const float* inject,
    const float* next_w_norm, float* next_xn, void* next_qx,
    int M, int N, int hc, float eps,
    void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    if (N == 2048 || N == 2560) {
        dim3 grid(hc, M);
        if (N == 2048) {
            if (cold_out != nullptr) {
                if (next_w_norm != nullptr) k_cold_hc_combine_norm_q8_1_2048<true, true, 2048><<<grid, 256, 0, s>>>(res_hc, block_out, cold_out, inject, next_w_norm, next_xn, (FcBlockQ8_1*)next_qx, hc, eps);
                else                         k_cold_hc_combine_norm_q8_1_2048<true, false, 2048><<<grid, 256, 0, s>>>(res_hc, block_out, cold_out, inject, nullptr, nullptr, nullptr, hc, eps);
            } else {
                if (next_w_norm != nullptr) k_cold_hc_combine_norm_q8_1_2048<false, true, 2048><<<grid, 256, 0, s>>>(res_hc, block_out, nullptr, inject, next_w_norm, next_xn, (FcBlockQ8_1*)next_qx, hc, eps);
                else                         k_cold_hc_combine_norm_q8_1_2048<false, false, 2048><<<grid, 256, 0, s>>>(res_hc, block_out, nullptr, inject, nullptr, nullptr, nullptr, hc, eps);
            }
        } else {
            if (cold_out != nullptr) {
                if (next_w_norm != nullptr) k_cold_hc_combine_norm_q8_1_2048<true, true, 2560><<<grid, 256, 0, s>>>(res_hc, block_out, cold_out, inject, next_w_norm, next_xn, (FcBlockQ8_1*)next_qx, hc, eps);
                else                         k_cold_hc_combine_norm_q8_1_2048<true, false, 2560><<<grid, 256, 0, s>>>(res_hc, block_out, cold_out, inject, nullptr, nullptr, nullptr, hc, eps);
            } else {
                if (next_w_norm != nullptr) k_cold_hc_combine_norm_q8_1_2048<false, true, 2560><<<grid, 256, 0, s>>>(res_hc, block_out, nullptr, inject, next_w_norm, next_xn, (FcBlockQ8_1*)next_qx, hc, eps);
                else                         k_cold_hc_combine_norm_q8_1_2048<false, false, 2560><<<grid, 256, 0, s>>>(res_hc, block_out, nullptr, inject, nullptr, nullptr, nullptr, hc, eps);
            }
        }
        return (int)cudaGetLastError();
    }
    if (cold_out != nullptr) {
        int n = M * N;
        if ((n & 3) == 0) {
            int n4 = n >> 2;
            k_add_vec_f4<<<(n4 + 255) / 256, 256, 0, s>>>((float4*)block_out, (const float4*)cold_out, n4);
        } else {
            k_add_vec_f32<<<(n + 255) / 256, 256, 0, s>>>(block_out, cold_out, n);
        }
    }
    if (next_w_norm != nullptr) {
        return fc_hc_combine_norm_q8_1(res_hc, block_out, inject, next_w_norm, next_xn, next_qx, M, N, hc, eps, stream);
    }
    return fc_hc_combine(res_hc, block_out, inject, M, N, hc, stream);
}

} // extern "C"

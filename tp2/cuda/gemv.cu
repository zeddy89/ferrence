#include "ferrence_cuda.h"
#include "quant_common.cuh"
#include "basalt_kernels.cuh"
#include "nvfp4_prefill_tc.cuh"

static size_t host_row_bytes(int t, int K) {
    switch (t) {
        case FC_TYPE_F32:     return (size_t)K * 4;
        case FC_TYPE_F16:
        case FC_TYPE_BF16:    return (size_t)K * 2;
        case FC_TYPE_Q8_0:    return (size_t)(K / 32) * 34;
        case FC_TYPE_IQ4_NL:  return (size_t)(K / 32) * 18;
        case FC_TYPE_Q4_K:    return (size_t)(K / 256) * 144;
        case FC_TYPE_Q5_K:    return (size_t)(K / 256) * 176;
        case FC_TYPE_Q6_K:    return (size_t)(K / 256) * 210;
        case FC_TYPE_NVFP4:   return (size_t)(K / 64) * 36;
        case FC_TYPE_ROW_I8:
        case FC_TYPE_ROW_FP8: return (size_t)K + 16;
        case FC_TYPE_Q8_0_SOA: return (size_t)K + ((((size_t)(K / 32) * 2) + 15) & ~(size_t)15);
        default: return 0;
    }
}

// Per-device pre-allocated Q8_1 activation scratch (max 64 tokens x 8192 floats = 16384 blocks = 590 KB)
static FcBlockQ8_1* g_q8_1_buf[8] = { nullptr };
static FcBlockQ8_1* g_q8_1_moe_buf[8] = { nullptr };
static float*       g_shexp_scalar_dev[8] = { nullptr };

// MoeGroupMeta defined in quant_common.cuh

static MoeGroupMeta* g_moe_grp[8] = { nullptr };
static float*        g_moe_down_tmp[8] = { nullptr };

static void ensure_dev_scratch(int dev) {
    if (!g_q8_1_buf[dev]) {
        cudaSetDevice(dev);
        cudaMalloc(&g_q8_1_buf[dev], 64 * 256 * sizeof(FcBlockQ8_1));
        cudaMalloc(&g_q8_1_moe_buf[dev], 64 * 8 * 16 * sizeof(FcBlockQ8_1));
        cudaMalloc(&g_shexp_scalar_dev[dev], 4096 * sizeof(float));
        cudaMalloc(&g_moe_grp[dev], sizeof(MoeGroupMeta));
        cudaMalloc(&g_moe_down_tmp[dev], 64 * 2048 * sizeof(float));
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
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const int k_slot = threadIdx.y;

    float contrib = 0.0f;
    if (k_slot < top_k) {
        const int exp_id = expert_ids[(size_t)tok * top_k + k_slot];
        const float w_exp = expert_weights[(size_t)tok * top_k + k_slot];
        const size_t row_idx = (size_t)exp_id * N + j;
        const FcBlockQ8_1* qh_vec = qh_in + ((size_t)tok * top_k + k_slot) * (inter >> 5);
        float dval = 0.0f;
        if constexpr (DTYPE == FC_TYPE_Q5_K)      dval = fc_dp4a_q5_k_range(W_down + row_idx * down_row_bytes, qh_vec, inter, lane, 0, 1);
        else if constexpr (DTYPE == FC_TYPE_Q4_K) dval = fc_dp4a_q4_k_range(W_down + row_idx * down_row_bytes, qh_vec, inter, lane, 0, 1);
        else if constexpr (DTYPE == FC_TYPE_Q8_0) dval = fc_dp4a_q8_0_range(W_down + row_idx * down_row_bytes, qh_vec, inter, lane, 0, 1);
        else if constexpr (DTYPE == FC_TYPE_Q6_K) dval = fc_dp4a_q6_k_range(W_down + row_idx * down_row_bytes, qh_vec, inter, lane, 0, 1);
        contrib = w_exp * dval;
    }

    __shared__ float s_contrib[8];
    if (lane == 0) s_contrib[k_slot] = contrib;
    __syncthreads();

    if (k_slot == 0 && lane == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += s_contrib[k];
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
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const int k_slot = threadIdx.y;

    float contrib = 0.0f;
    if (k_slot < top_k) {
        const int exp_id = expert_ids[(size_t)tok * top_k + k_slot];
        const float w_exp = expert_weights[(size_t)tok * top_k + k_slot];
        const size_t row_idx = (size_t)exp_id * N + j;
        const float* h_vec = h_in + ((size_t)tok * top_k + k_slot) * inter;
        contrib = w_exp * fc_warp_dot_row(W_down + row_idx * down_row_bytes, down_type, h_vec, inter, lane);
    }
    __shared__ float s_contrib[8];
    if (lane == 0) s_contrib[k_slot] = contrib;
    __syncthreads();
    if (k_slot == 0 && lane == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += s_contrib[k];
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
__global__ void k_hc_norm_q8_1(
    const float* __restrict__ res_hc,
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
    const float* x = res_hc + ((size_t)tok * hc + c) * embd;
    const float* w = w_norm + (size_t)c * embd;
    float* out = xn_out + ((size_t)tok * hc + c) * embd;
    FcBlockQ8_1* q_dst = qx_out + ((size_t)tok * hc + c) * (embd >> 5);

    __shared__ float s_sum[8];
    float ss = 0.0f;
    for (int d = tid; d < embd; d += blockDim.x) {
        float v = x[d];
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

    // Each warp handles contiguous 32-element blocks so it can warp-reduce amax & quantize to Q8_1 inline!
    const int nb = embd >> 5;
    for (int b = wid; b < nb; b += 8) {
        const int d = (b << 5) + lane;
        const float val = x[d] * inv_rms * w[d];
        out[d] = val;

        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        const float sc = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = __float2int_rn(val * id);
        const float sum_f = fc_warp_sum((float)q);
        q_dst[b].qs[lane] = (int8_t)q;
        if (lane == 0) {
            q_dst[b].ds = __halves2half2(__float2half(sc), __float2half(sc * sum_f));
        }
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
        for (int b = b_in_w; b < nb_q8; b += 8) {
            const uint8_t* blk = w_row + b * 34;
            const float d_w = __half2float(*(const __half*)blk);
            const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
            const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < m_cnt) {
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
                if (t < m_cnt) {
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
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < m_cnt) {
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
    }

#pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < m_cnt) {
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
        for (int b = wid * 8 + b_in_w; b < nb_q8; b += WARPS * 8) {
            const uint8_t* blk = w_row + b * 34;
            const float d_w = __half2float(*(const __half*)blk);
            const int qw0 = fc_load_i32_from_u16(blk + 2 + sub * 8);
            const int qw1 = fc_load_i32_from_u16(blk + 2 + sub * 8 + 4);
#pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (t < m_cnt) {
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
                if (t < m_cnt) {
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
            if (t < m_cnt) {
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
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < m_cnt) {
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
            if (t < m_cnt) {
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
#pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < m_cnt) {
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
    int M, int top_k, const float* __restrict__ x, __half2* __restrict__ packed
) {
    const int tid = threadIdx.x; // 0..63
    // CTA 0 groups the routes. Other CTAs pack 512 activations apiece,
    // pairing lane j with j+8 in each group of 16 as required by NVFP4.
    if (blockIdx.x != 0) {
        const int vec = (blockIdx.x - 1) * 64 + tid;
        const int lo = (vec >> 1) * 16 + (vec & 1) * 4;
        const float4 a = *reinterpret_cast<const float4*>(x + lo);
        const float4 b = *reinterpret_cast<const float4*>(x + lo + 8);
        packed[vec * 4 + 0] = __floats2half2_rn(a.x, b.x);
        packed[vec * 4 + 1] = __floats2half2_rn(a.y, b.y);
        packed[vec * 4 + 2] = __floats2half2_rn(a.z, b.z);
        packed[vec * 4 + 3] = __floats2half2_rn(a.w, b.w);
        return;
    }
    __shared__ int s_eid_to_u[256];
    __shared__ int s_cnt[64];
    __shared__ int s_n_u;

    for (int e = tid; e < 256; e += 64) s_eid_to_u[e] = -1;
    s_cnt[tid] = 0;
    if (tid == 0) s_n_u = 0;
    __syncthreads();

    const int total = M * top_k;
    const int eid = (tid < total) ? expert_ids[tid] : -1;
    if (eid >= 0) {
        s_eid_to_u[eid] = 1;
    }
    __syncthreads();

    for (int e = tid; e < 256; e += 64) {
        if (s_eid_to_u[e] == 1) {
            const int my_u = atomicAdd(&s_n_u, 1);
            s_eid_to_u[e] = my_u;
            meta->exp_id[my_u] = e;
        }
    }
    __syncthreads();

    if (eid >= 0) {
        const int u = s_eid_to_u[eid];
        const int c = atomicAdd(&s_cnt[u], 1);
        meta->toks[u][c] = (uint8_t)(tid / top_k);
        meta->slots[u][c] = (uint8_t)(tid % top_k);
    }
    __syncthreads();

    const int n_u = s_n_u;
    if (tid < n_u) meta->count[tid] = (uint8_t)s_cnt[tid];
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
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < top_k) sum += tmp_out[base + (size_t)k * N];
    }
    y_out[(size_t)tok * N + j] = sum + shexp_out[(size_t)tok * N + j] * shexp_gate_scalar[tok];
}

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
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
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

// HIP_V5A: Branch-free pre-quantized hc_up_pre_mix for FIXED_M in {1,4,5,6,7,8}!

__global__ void k_hc_up_pre_mix_qlo_gen(
    const uint8_t* __restrict__ W_up, size_t row_stride,
    const FcBlockQ8_1* __restrict__ qlo,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int M, int embd, int hc
) {
    const int d_idx = blockIdx.x * blockDim.y + threadIdx.y;
    const int m0 = blockIdx.y * 8;
    if (d_idx >= embd || m0 >= M) return;
    const int m_cnt = min(8, M - m0);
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
        for (int t = 0; t < m_cnt; ++t) {
            const FcBlockQ8_1* xb = qlo + (m0 + t) * 8 + b_in_w;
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


extern "C" {

extern void fc_init_argmax_scratch_dev(int dev);
extern void fc_init_attn_splitk_scratch_dev(int dev);
extern void fc_init_dflash_attn_scratch_dev(int dev);
int fc_init_scratch(int dev) {
    ensure_dev_scratch(dev);
    fc_init_argmax_scratch_dev(dev);
    fc_init_attn_splitk_scratch_dev(dev);
    fc_init_dflash_attn_scratch_dev(dev);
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

    if (ggml_type == FC_TYPE_Q8_0_SOA && M <= 64 && K <= 16384) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        launch_quant_q8_1(x, qx, M, K, s);
        if (M == 1) {
            if (N <= 512 && K >= 2048) {
                k_gemm_dp4a_q8_0_soa_tile_splitk<1, 4><<<dim3(N, 1), dim3(32, 4), 0, s>>>((const uint8_t*)W, rb, qx, y, 1, N, K);
            } else {
                k_gemv_dp4a_q8_0_soa<<<dim3((N + 3) / 4, 1), dim3(32, 4), 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            }
        } else if (N <= 512 && K >= 2048) {
            k_gemm_dp4a_q8_0_soa_tile_splitk<8, 4><<<dim3(N, (M + 7) / 8), dim3(32, 4), 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else if ((K & 511) == 0) {
            k_gemm_dp4a_q8_0_soa_tile8_smem16<<<dim3((N + 7) / 8, (M + 7) / 8), dim3(32, 8), 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else {
            k_gemm_dp4a_q8_0_soa_tile_splitk<8, 2><<<dim3(N, (M + 7) / 8), dim3(32, 2), 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        }
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_ROW_I8 && M <= 64 && K <= 8192) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        launch_quant_q8_1(x, qx, M, K, s);
        if (M == 1) {
            if (N <= 512 && K >= 2048) {
                dim3 block(32, 4); dim3 grid(N, 1);
                k_gemv_dp4a_row_i8_splitk<4><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            } else {
                dim3 block(32, 4); dim3 grid((N + 3) / 4, 1);
                k_gemv_dp4a_row_i8<<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            }
        } else if (N <= 512 && K >= 2048) {
            dim3 g_sk(N, (M + 7) / 8); dim3 b_sk(32, 4);
            k_gemm_dp4a_row_i8_tile_splitk<8, 4><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else if ((K & 511) == 0) {
            dim3 block(32, 8); dim3 grid((N + 7) / 8, (M + 7) / 8);
            k_gemm_dp4a_row_i8_tile8_smem16<<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else if ((K & 255) == 0) {
            dim3 block(32, 8); dim3 grid((N + 7) / 8, (M + 7) / 8);
            k_gemm_dp4a_row_i8_tile8_smem<<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else {
            dim3 block(32, 4); dim3 grid((N + 3) / 4, (M + 7) / 8);
            k_gemm_dp4a_row_i8_tile<8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        }
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_ROW_FP8 && M <= 8 && N <= 512 && K >= 2048) {
        dim3 g_sk(N, (M + 7) / 8); dim3 b_sk(32, 4);
        k_gemm_row_fp8_tile_splitk<8, 4><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, x, y, M, N, K);
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_BF16 && M <= 8 && N <= 256 && K >= 2048 && (K & 7) == 0) {
        if (N <= 16) {
            k_gemm_bf16_wide_det_2d<<<dim3(N, M), dim3(32, 8), 0, s>>>((const uint16_t*)W, x, y, N, K);
        } else if (N <= 64) {
            k_gemm_bf16_wide_det<8, 8><<<dim3(N, 1), dim3(32, 8), 0, s>>>((const uint16_t*)W, x, y, M, N, K);
        } else {
            k_gemm_bf16_wide_det<8, 4><<<dim3(N, 1), dim3(32, 4), 0, s>>>((const uint16_t*)W, x, y, M, N, K);
        }
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_BF16 && M >= 2 && M <= 8 && N > 256 && (K & 255) == 0) {
        dim3 block(32, 8);
        dim3 grid((N + 7) / 8, (M + 7) / 8);
        k_gemm_bf16_tile8_smem<<<grid, block, 0, s>>>((const uint16_t*)W, x, y, M, N, K);
        return (int)cudaGetLastError();
    }
    // Hardware __dp4a path for Q8_0, Q4_K, Q5_K!
    if ((ggml_type == FC_TYPE_Q8_0 || ggml_type == FC_TYPE_Q4_K || ggml_type == FC_TYPE_Q5_K) && M <= 64 && K <= 8192) {
        int dev = 0;
        cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        launch_quant_q8_1(x, qx, M, K, s);

        // Narrow Split-K dispatch to keep all 76-84 SMs busy!
        if (M <= 2 && N <= 512 && K >= 2048) {
            if (K >= 4096 || N <= 260) {
                dim3 block(32, 4); // 4 warps x 8 blocks/warp = 32 blocks in parallel!
                dim3 grid(N, M);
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
            if (N <= 512 && K >= 2048) {
                dim3 g_sk(N, (M + 7) / 8);
                if (N <= 64) {
                    dim3 b_sk(32, 8);
                    if (ggml_type == FC_TYPE_Q8_0) k_gemm_dp4a_tile_splitk<FC_TYPE_Q8_0, 8, 8><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
                    else                           k_gemm_dp4a_tile_splitk<FC_TYPE_Q4_K, 8, 8><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
                } else if (K >= 4096 || N <= 260) {
                    dim3 b_sk(32, 4);
                    if (ggml_type == FC_TYPE_Q8_0) k_gemm_dp4a_tile_splitk<FC_TYPE_Q8_0, 8, 4><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
                    else                           k_gemm_dp4a_tile_splitk<FC_TYPE_Q4_K, 8, 4><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
                } else {
                    dim3 b_sk(32, 2);
                    if (ggml_type == FC_TYPE_Q8_0) k_gemm_dp4a_tile_splitk<FC_TYPE_Q8_0, 8, 2><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
                    else                           k_gemm_dp4a_tile_splitk<FC_TYPE_Q4_K, 8, 2><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
                }
                return (int)cudaGetLastError();
            }
            if (ggml_type == FC_TYPE_Q8_0 && (K & 255) == 0) {
                dim3 b8(32, 8);
                dim3 g8((N + 7) / 8, (M + 7) / 8);
                k_gemm_dp4a_q8_0_tile8_smem<<<g8, b8, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
            } else {
                dim3 block(32, 4);
                dim3 grid((N + 3) / 4, (M + 7) / 8);
                if (ggml_type == FC_TYPE_Q8_0) k_gemm_dp4a_tile<FC_TYPE_Q8_0, 8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
                else                           k_gemm_dp4a_tile<FC_TYPE_Q4_K, 8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
            }
            return (int)cudaGetLastError();
        }
        dim3 block(32, 4);
        dim3 grid((N + 3) / 4, M);
        if (ggml_type == FC_TYPE_Q8_0)      k_gemv_dp4a<FC_TYPE_Q8_0><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
        else if (ggml_type == FC_TYPE_Q4_K) k_gemv_dp4a<FC_TYPE_Q4_K><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
        else                                k_gemv_dp4a<FC_TYPE_Q5_K><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
        return (int)cudaGetLastError();
    }

    // Narrow Split-K for F32/BF16/F16 (e.g. MoE router F32 [256x2048])
    if (M <= 2 && N <= 512 && K >= 2048 && (ggml_type == FC_TYPE_F32 || ggml_type == FC_TYPE_BF16 || ggml_type == FC_TYPE_F16)) {
        dim3 block(32, 8);
        dim3 grid(N, M);
        k_gemv_f32_splitk<8><<<grid, block, 0, s>>>((const uint8_t*)W, ggml_type, rb, x, y, N, K);
        return (int)cudaGetLastError();
    }

    if (ggml_type == FC_TYPE_Q6_K && M <= 64 && K <= 8192) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        launch_quant_q8_1(x, qx, M, K, s);
        dim3 block(32, 4);
        if (M > 1) {
            dim3 grid((N + 3) / 4, (M + 7) / 8);
            k_gemm_dp4a_tile<FC_TYPE_Q6_K, 8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else {
            dim3 grid((N + 3) / 4, M);
            k_gemv_dp4a<FC_TYPE_Q6_K><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
        }
        return (int)cudaGetLastError();
    }
    if (M > 1 && (ggml_type == FC_TYPE_F32 || ggml_type == FC_TYPE_BF16)) {
        if (N <= 512 && K >= 2048) {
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
    if (up_type == FC_TYPE_ROW_FP8 && lr == 256) {
        if (M == 1) {
            dim3 g_t((embd + 7) / 8, 1);
            dim3 b_t(32, 4);
            k_hc_up_pre_mix_row_fp8_fast<1><<<g_t, b_t, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)W_up, rb, lo, xn, mixed, 1, embd, hc
            );
        } else if (M <= 8) {
            dim3 g_t((embd + 7) / 8, 1);
            dim3 b_t(32, 4);
            k_hc_up_pre_mix_row_fp8_fast<8><<<g_t, b_t, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc
            );
        } else {
            dim3 g_tile((embd + 3) / 4, (M + 7) / 8);
            k_hc_up_pre_mix_row_fp8_tile<8><<<g_tile, block, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc
            );
        }
        return (int)cudaGetLastError();
    }
    if (up_type == FC_TYPE_Q8_0 && lr == 256) {
        if (M > 1) {
            dim3 g_tile((embd + 3) / 4, (M + 7) / 8);
            k_hc_up_pre_mix_dp4a_tile<8><<<g_tile, block, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)W_up, rb, lo, xn, mixed, M, embd, hc, lr
            );
        } else {
            k_hc_up_pre_mix_dp4a<<<grid, block, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)W_up, rb, lo, xn, mixed, embd, hc, lr
            );
        }
    } else {
        // fallback shouldn't be hit on UD-Q4_K_XL trunk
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

    if (M <= 64 && K <= 8192 &&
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
    dim3 block(32, 8);
    dim3 grid(N, M);

    if (M <= 64 && top_k <= 8 && inter <= 512 &&
        (down_type == FC_TYPE_Q5_K || down_type == FC_TYPE_Q4_K || down_type == FC_TYPE_Q8_0)) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qh = g_q8_1_moe_buf[dev];
        if (!qh) { ensure_dev_scratch(dev); qh = g_q8_1_moe_buf[dev]; }
        launch_quant_q8_1(h_in, qh, M * top_k, inter, s);

        if (down_type == FC_TYPE_Q5_K) {
            k_moe_down_combine_dp4a<FC_TYPE_Q5_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
        } else if (down_type == FC_TYPE_Q4_K) {
            k_moe_down_combine_dp4a<FC_TYPE_Q4_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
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
    if (gate_type == FC_TYPE_Q8_0_SOA && up_type == FC_TYPE_Q8_0_SOA && M <= 64 && K <= 8192 && (K & 511) == 0) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        launch_quant_q8_1(x, qx, M, K, s);
        k_dense_gate_up_swiglu_q8_0_soa_smem16<<<dim3((inter + 7) / 8, (M + 7) / 8), dim3(32, 8), 0, s>>>(
            (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, h_out, M, inter, K
        );
        return (int)cudaGetLastError();
    }
    if (gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0 && M <= 64 && K <= 8192) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        launch_quant_q8_1(x, qx, M, K, s);
        if (M > 1) {
            dim3 g_tile((inter + 3) / 4, (M + 7) / 8);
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
    if (ggml_type == FC_TYPE_Q8_0_SOA) {
        const FcBlockQ8_1* qx = (const FcBlockQ8_1*)qx_ptr;
        if (M == 1) {
            if (N <= 512 && K >= 2048) {
                k_gemm_dp4a_q8_0_soa_tile_splitk<1, 4><<<dim3(N, 1), dim3(32, 4), 0, s>>>((const uint8_t*)W, rb, qx, y, 1, N, K);
            } else {
                k_gemv_dp4a_q8_0_soa<<<dim3((N + 3) / 4, 1), dim3(32, 4), 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            }
        } else if (N <= 512 && K >= 2048) {
            k_gemm_dp4a_q8_0_soa_tile_splitk<8, 4><<<dim3(N, (M + 7) / 8), dim3(32, 4), 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else if ((K & 511) == 0) {
            k_gemm_dp4a_q8_0_soa_tile8_smem16<<<dim3((N + 7) / 8, (M + 7) / 8), dim3(32, 8), 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else {
            k_gemm_dp4a_q8_0_soa_tile_splitk<8, 2><<<dim3(N, (M + 7) / 8), dim3(32, 2), 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        }
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_BF16) {
        return fc_gemv(W, ggml_type, x_fb, y, M, N, K, stream);
    }
    if (ggml_type == FC_TYPE_ROW_I8) {
        const FcBlockQ8_1* qx = (const FcBlockQ8_1*)qx_ptr;
        if (M == 1) {
            if (N <= 512 && K >= 2048) {
                dim3 block(32, 4); dim3 grid(N, 1);
                k_gemv_dp4a_row_i8_splitk<4><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            } else {
                dim3 block(32, 4); dim3 grid((N + 3) / 4, 1);
                k_gemv_dp4a_row_i8<<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, N, K);
            }
        } else if (N <= 512 && K >= 2048) {
            dim3 g_sk(N, (M + 7) / 8); dim3 b_sk(32, 4);
            k_gemm_dp4a_row_i8_tile_splitk<8, 4><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else if ((K & 511) == 0) {
            dim3 block(32, 8); dim3 grid((N + 7) / 8, (M + 7) / 8);
            k_gemm_dp4a_row_i8_tile8_smem16<<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else if ((K & 255) == 0) {
            dim3 block(32, 8); dim3 grid((N + 7) / 8, (M + 7) / 8);
            k_gemm_dp4a_row_i8_tile8_smem<<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else {
            dim3 block(32, 4); dim3 grid((N + 3) / 4, (M + 7) / 8);
            k_gemm_dp4a_row_i8_tile<8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        }
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_ROW_FP8 && M <= 8 && N <= 512 && K >= 2048) {
        dim3 g_sk(N, (M + 7) / 8); dim3 b_sk(32, 4);
        k_gemm_row_fp8_tile_splitk<8, 4><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, x_fb, y, M, N, K);
        return (int)cudaGetLastError();
    }
    if (ggml_type == FC_TYPE_BF16 && M <= 8 && N <= 256 && K >= 2048 && (K & 7) == 0) {
        if (N <= 16) {
            k_gemm_bf16_wide_det_2d<<<dim3(N, M), dim3(32, 8), 0, s>>>((const uint16_t*)W, x_fb, y, N, K);
        } else if (N <= 64) {
            k_gemm_bf16_wide_det<8, 8><<<dim3(N, 1), dim3(32, 8), 0, s>>>((const uint16_t*)W, x_fb, y, M, N, K);
        } else {
            k_gemm_bf16_wide_det<8, 4><<<dim3(N, 1), dim3(32, 4), 0, s>>>((const uint16_t*)W, x_fb, y, M, N, K);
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
    if (M <= 2 && N <= 512 && K >= 2048) {
        if (K >= 4096 || N <= 260) {
            dim3 block(32, 4); dim3 grid(N, M);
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
        if (N <= 512 && K >= 2048) {
            dim3 g_sk(N, (M + 7) / 8);
            if (N <= 64) {
                dim3 b_sk(32, 8);
                if (ggml_type == FC_TYPE_Q8_0) k_gemm_dp4a_tile_splitk<FC_TYPE_Q8_0, 8, 8><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
                else                           k_gemm_dp4a_tile_splitk<FC_TYPE_Q4_K, 8, 8><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
            } else if (K >= 4096 || N <= 260) {
                dim3 b_sk(32, 4);
                if (ggml_type == FC_TYPE_Q8_0) k_gemm_dp4a_tile_splitk<FC_TYPE_Q8_0, 8, 4><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
                else                           k_gemm_dp4a_tile_splitk<FC_TYPE_Q4_K, 8, 4><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
            } else {
                dim3 b_sk(32, 2);
                if (ggml_type == FC_TYPE_Q8_0) k_gemm_dp4a_tile_splitk<FC_TYPE_Q8_0, 8, 2><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
                else                           k_gemm_dp4a_tile_splitk<FC_TYPE_Q4_K, 8, 2><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
            }
            return (int)cudaGetLastError();
        }
        if (ggml_type == FC_TYPE_Q8_0 && (K & 255) == 0) {
            dim3 b8(32, 8);
            dim3 g8((N + 7) / 8, (M + 7) / 8);
            k_gemm_dp4a_q8_0_tile8_smem<<<g8, b8, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        } else {
            dim3 block(32, 4);
            dim3 grid((N + 3) / 4, (M + 7) / 8);
            if (ggml_type == FC_TYPE_Q8_0) k_gemm_dp4a_tile<FC_TYPE_Q8_0, 8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
            else                           k_gemm_dp4a_tile<FC_TYPE_Q4_K, 8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        }
        return (int)cudaGetLastError();
    }
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4, M);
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
    MoeGroupMeta* gm = nullptr;
    __half2* packed = nullptr;
    if (M >= 2 && M <= 8 && top_k == 8) {
        int dev = 0; cudaGetDevice(&dev);
        gm = g_moe_grp[dev];
        // Reuse the down-projection workspace until gate/up completes on this stream.
        if (gate_type == FC_TYPE_NVFP4 && up_type == FC_TYPE_NVFP4 &&
            (K & 511) == 0 && (size_t)M * K * sizeof(__half) <= 64 * 2048 * sizeof(float)) {
            packed = reinterpret_cast<__half2*>(g_moe_down_tmp[dev]);
        }
        const int pack_blocks = packed ? M * (K / 512) : 0;
        k_moe_build_groups<<<1 + pack_blocks, 64, 0, s>>>(expert_ids, gm, M, top_k, x_fb, packed);
    }
    if (gate_type == FC_TYPE_NVFP4 && up_type == FC_TYPE_NVFP4) {
        const size_t g_exp_stride = 16 + (size_t)inter * grb;
        const size_t u_exp_stride = 16 + (size_t)inter * urb;
        if (gm != nullptr) {
            if ((K & 511) == 0) {
                dim3 b_g(32, 8);
                // The number of distinct experts cannot exceed the number of routes.
                dim3 g_g((inter + 7) / 8, M * top_k);
                if (packed) {
                    k_moe_gate_up_nvfp4_grouped_smem<true><<<g_g, b_g, 0, s>>>(
                        (const uint8_t*)W_gate, g_exp_stride, grb,
                        (const uint8_t*)W_up,   u_exp_stride, urb,
                        x_fb, packed, gm, h_out, top_k, inter, K
                    );
                } else {
                    k_moe_gate_up_nvfp4_grouped_smem<false><<<g_g, b_g, 0, s>>>(
                        (const uint8_t*)W_gate, g_exp_stride, grb,
                        (const uint8_t*)W_up,   u_exp_stride, urb,
                        x_fb, nullptr, gm, h_out, top_k, inter, K
                    );
                }
            } else {
                dim3 b_g(32, 4);
                dim3 g_g((inter + 3) / 4, M * top_k);
                k_moe_gate_up_nvfp4_grouped<<<g_g, b_g, 0, s>>>(
                    (const uint8_t*)W_gate, g_exp_stride, grb,
                    (const uint8_t*)W_up,   u_exp_stride, urb,
                    x_fb, gm, h_out, top_k, inter, K
                );
            }
        } else {
            int dev = 0; cudaGetDevice(&dev);
            if (fc_can_nvfp4_pf_tc_gu(dev, M, top_k, inter, K)) {
                return fc_launch_nvfp4_pf_gate_up_tc(
                    dev,
                    (const uint8_t*)W_gate, g_exp_stride, grb,
                    (const uint8_t*)W_up,   u_exp_stride, urb,
                    x_fb, expert_ids, M, top_k, inter, K, s
                );
            }
            k_moe_gate_up_nvfp4_gen<<<grid, block, 0, s>>>(
                (const uint8_t*)W_gate, g_exp_stride, grb,
                (const uint8_t*)W_up,   u_exp_stride, urb,
                x_fb, expert_ids, h_out, top_k, inter, K
            );
        }
        return (int)cudaGetLastError();
    }
    if (gm && ((gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K) || (gate_type == FC_TYPE_Q5_K && up_type == FC_TYPE_Q5_K))) {
        dim3 g_grp((inter + 3) / 4, 64);
        if (gate_type == FC_TYPE_Q4_K) {
            k_moe_gate_up_grouped_dp4a<FC_TYPE_Q4_K><<<g_grp, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, gm, h_out, top_k, inter, K);
        } else {
            k_moe_gate_up_grouped_dp4a<FC_TYPE_Q5_K><<<g_grp, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, gm, h_out, top_k, inter, K);
        }
    } else if (gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K) {
        k_moe_gate_up_q4k_pair<<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, expert_ids, h_out, top_k, inter, K);
    } else if (gate_type == FC_TYPE_Q5_K && up_type == FC_TYPE_Q5_K) {
        k_moe_gate_up_swiglu_dp4a<FC_TYPE_Q5_K, FC_TYPE_Q5_K><<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, expert_ids, h_out, top_k, inter, K);
    } else if (gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0) {
        k_moe_gate_up_swiglu_dp4a<FC_TYPE_Q8_0, FC_TYPE_Q8_0><<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, expert_ids, h_out, top_k, inter, K);
    } else {
        k_moe_gate_up_swiglu_fb<<<grid, block, 0, s>>>((const uint8_t*)W_gate, gate_type, grb, (const uint8_t*)W_up, up_type, urb, x_fb, expert_ids, h_out, top_k, inter, K);
    }
    if (qh_out) {
        launch_quant_q8_1(h_out, (FcBlockQ8_1*)qh_out, M * top_k, inter, s);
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
    size_t drb = host_row_bytes(down_type, inter);
    if (down_type == FC_TYPE_NVFP4) {
        const size_t d_exp_stride = 16 + (size_t)N * drb;
        int dev_dn = 0;
        if (M >= 16) cudaGetDevice(&dev_dn);
        if (M >= 16 && fc_can_nvfp4_pf_tc_dn(dev_dn, M, top_k, N, inter)) {
            return fc_launch_nvfp4_pf_down_tc(
                dev_dn,
                (const uint8_t*)W_down, d_exp_stride, drb,
                expert_weights, shexp_out, shexp_gate_w, cur_x, y_out,
                M, top_k, N, inter, K, s
            );
        }
        if (M >= 2 && M <= 8 && top_k == 8 && N <= 2048) {
            int dev = 0; cudaGetDevice(&dev);
            MoeGroupMeta* gm = g_moe_grp[dev];
            float* tmp = g_moe_down_tmp[dev];
            if (inter == 256) {
                dim3 b_g(32, 8);
                dim3 g_g((N + 127) / 128, M * top_k);
                k_moe_down_nvfp4_grouped_k256<<<g_g, b_g, 0, s>>>(
                    (const uint8_t*)W_down, d_exp_stride, drb,
                    h_fb, expert_weights, gm, tmp, top_k, N
                );
            } else {
                dim3 b_g(32, 4);
                dim3 g_g((N + 3) / 4, M * top_k);
                k_moe_down_nvfp4_grouped<<<g_g, b_g, 0, s>>>(
                    (const uint8_t*)W_down, d_exp_stride, drb,
                    h_fb, expert_weights, gm, tmp, top_k, N, inter
                );
            }
            if ((K & 3) == 0) {
                dim3 g_r((N + 255) / 256, M);
                k_moe_down_reduce_combine_fused<<<g_r, 256, 0, s>>>(tmp, shexp_out, shexp_gate_w, cur_x, y_out, top_k, N, K);
            } else {
                k_shexp_gate_scalar<<<M, 256, 0, s>>>(shexp_gate_w, cur_x, shexp_scalar_scratch, K);
                dim3 g_r((N + 63) / 64, M);
                k_moe_down_reduce_combine<<<g_r, 64, 0, s>>>(tmp, shexp_out, shexp_scalar_scratch, y_out, top_k, N);
            }
        } else if (inter == 256) {
            k_shexp_gate_scalar<<<M, 256, 0, s>>>(shexp_gate_w, cur_x, shexp_scalar_scratch, K);
            dim3 block(32, 8);
            dim3 grid((N + 1) / 2, M);
            k_moe_down_combine_nvfp4_k256_gen<<<grid, block, 0, s>>>(
                (const uint8_t*)W_down, d_exp_stride, drb,
                h_fb, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out,
                top_k, N
            );
        } else {
            k_shexp_gate_scalar<<<M, 256, 0, s>>>(shexp_gate_w, cur_x, shexp_scalar_scratch, K);
            dim3 block(32, 8);
            dim3 grid(N, M);
            k_moe_down_combine_nvfp4_gen<<<grid, block, 0, s>>>(
                (const uint8_t*)W_down, d_exp_stride, drb,
                h_fb, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out,
                top_k, N, inter
            );
        }
        return (int)cudaGetLastError();
    }
    k_shexp_gate_scalar<<<M, 256, 0, s>>>(shexp_gate_w, cur_x, shexp_scalar_scratch, K);
    dim3 block(32, 8);
    dim3 grid(N, M);
    const FcBlockQ8_1* qh = (const FcBlockQ8_1*)qh_in;
    if (M >= 2 && M <= 8 && top_k == 8 && inter == 512 && N <= 2048 && (down_type == FC_TYPE_Q5_K || down_type == FC_TYPE_Q6_K)) {
        int dev = 0; cudaGetDevice(&dev);
        MoeGroupMeta* gm = g_moe_grp[dev];
        float* tmp = g_moe_down_tmp[dev];
        dim3 b_g(32, 4);
        dim3 g_g((N + 3) / 4, 64);
        if (down_type == FC_TYPE_Q5_K) {
            k_moe_down_grouped_512_dp4a<FC_TYPE_Q5_K><<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_weights, gm, tmp, top_k, N);
        } else {
            k_moe_down_grouped_512_dp4a<FC_TYPE_Q6_K><<<g_g, b_g, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_weights, gm, tmp, top_k, N);
        }
        dim3 g_r((N + 63) / 64, M);
        k_moe_down_reduce_combine<<<g_r, 64, 0, s>>>(tmp, shexp_out, shexp_scalar_scratch, y_out, top_k, N);
        return (int)cudaGetLastError();
    }
    if (down_type == FC_TYPE_Q5_K)      k_moe_down_combine_dp4a<FC_TYPE_Q5_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
    else if (down_type == FC_TYPE_Q4_K) k_moe_down_combine_dp4a<FC_TYPE_Q4_K><<<grid, block, 0, s>>>((const uint8_t*)W_down, drb, qh, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out, top_k, N, inter);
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
    if (gate_type == FC_TYPE_Q8_0_SOA && up_type == FC_TYPE_Q8_0_SOA && (K & 511) == 0) {
        k_dense_gate_up_swiglu_q8_0_soa_smem16<<<dim3((inter + 7) / 8, (M + 7) / 8), dim3(32, 8), 0, s>>>(
            (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K
        );
        return (int)cudaGetLastError();
    }
    if (gate_type == FC_TYPE_ROW_I8 && up_type == FC_TYPE_ROW_I8) {
        if (M > 1 && (K & 511) == 0) {
            dim3 b_s(32, 4);
            dim3 g_s((inter + 3) / 4, (M + 7) / 8);
            k_dense_gate_up_swiglu_row_i8_smem16<<<g_s, b_s, 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K
            );
        } else {
            dim3 b_sk(32, 4);
            dim3 g_sk(inter, (M + 7) / 8);
            k_dense_gate_up_swiglu_row_i8_tile_splitk<8, 4><<<g_sk, b_sk, 0, s>>>(
                (const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K
            );
        }
    } else if (gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0) {
        if (M > 1) {
            if (inter <= 512 && K >= 2048) {
                dim3 b_sk(32, 2);
                dim3 g_sk(inter, (M + 7) / 8);
                k_dense_gate_up_swiglu_dp4a_q8_0_tile_splitk<8, 2><<<g_sk, b_sk, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K);
            } else {
                dim3 g_tile((inter + 3) / 4, (M + 7) / 8);
                k_dense_gate_up_swiglu_dp4a_q8_0_tile<8><<<g_tile, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, M, inter, K);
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
    k_hc_norm_q8_1<<<grid, 256, 0, (cudaStream_t)stream>>>(
        res_hc, w_norm, xn_out, (FcBlockQ8_1*)qx_xn_out, embd, hc, eps
    );
    return (int)cudaGetLastError();
}


extern int fc_hc_combine(float*, const float*, const float*, int, int, int, void*);

int fc_hc_combine_norm_q8_1(
    float* res_hc, const float* block_out, const float* inject,
    const float* w_norm, float* xn_out, void* qx_out,
    int M, int embd, int hc, float eps, void* stream
) {
    int rc = fc_hc_combine(res_hc, block_out, inject, M, embd, hc, stream);
    if (rc != 0) return rc;
    return fc_hc_norm_q8_1(res_hc, w_norm, xn_out, qx_out, M, embd, hc, eps, stream);
}

int fc_hc_scale_silu_split_q8_1(
    const float* lo_inject, void* qlo_out, float* inject_out,
    int M, int lr, int hc, int has_inject, void* stream
) {
    k_hc_scale_silu_split_q8_1<<<M, 256, 0, (cudaStream_t)stream>>>(
        lo_inject, (FcBlockQ8_1*)qlo_out, inject_out, lr, hc, has_inject
    );
    return (int)cudaGetLastError();
}

int fc_hc_up_pre_mix_qlo(
    const void* W_up, int up_type,
    const void* qlo_ptr, const float* xn, float* mixed,
    int M, int embd, int hc, int lr, void* stream
) {
    if (up_type != FC_TYPE_Q8_0 || lr != 256) return -2;
    size_t rb = host_row_bytes(up_type, lr);
    dim3 block(32, 4);
    dim3 g_gen((embd + 3) / 4, (M + 7) / 8);
    k_hc_up_pre_mix_qlo_gen<<<g_gen, block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)W_up, rb, (const FcBlockQ8_1*)qlo_ptr, xn, mixed, M, embd, hc
    );
    return (int)cudaGetLastError();
}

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
    int rc = fc_gemv_q8_1(W0, dt0, qx_ptr, x_fb, y0, M, N0, K, stream);
    if (rc != 0) return rc;
    rc = fc_gemv_q8_1(W1, dt1, qx_ptr, x_fb, y1, M, N1, K, stream);
    if (rc != 0) return rc;
    return fc_gemv_q8_1(W2, dt2, qx_ptr, x_fb, y2, M, N2, K, stream);
}


} // extern "C"

static float* g_fp8_tc_part[8] = {nullptr};

// Apply SiLU only after the full FP32 reduction and row scale. The raw GEMV
// specialization retains the original output for callers outside TP2.
template <bool HC_SILU>
static int launch_row_fp8_bf16(
    const void* W, const void* x_bf16, float* y, int M, int N, int K, float inv_hc, void* stream
) {
    size_t rb = host_row_bytes(FC_TYPE_ROW_FP8, K);
    cudaStream_t s = (cudaStream_t)stream;
    if (M == 1) {
        k_gemm_row_fp8_h2_256cta<1, 4, HC_SILU><<<dim3(N, 1), dim3(32, 4), 0, s>>>(
            (const uint8_t*)W, rb, (const __nv_bfloat16*)x_bf16, y, 1, N, K, inv_hc
        );
    } else {
        static int g_fp8_vtc = -1;
        if (g_fp8_vtc < 0) {
            const char* e = getenv("FERRENCE_DISABLE_FP8_VERIFY_TC");
            g_fp8_vtc = (e && e[0] == '1') ? 0 : 1;
        }
        if (g_fp8_vtc && M >= 2 && M <= 8 && (N & 15) == 0 && (K & 511) == 0 && N <= 512 && K <= 8192) {
            int dev = 0; cudaGetDevice(&dev);
            if (!g_fp8_tc_part[dev]) cudaMalloc(&g_fp8_tc_part[dev], (size_t)16 * 8 * 512 * sizeof(float));
            const int sk = K / 512;
            k_gemm_row_fp8_tc_m8_bf16_sk16<<<dim3(N / 16, sk), dim3(32, 4), 0, s>>>(
                (const uint8_t*)W, rb, (const __nv_bfloat16*)x_bf16, g_fp8_tc_part[dev], M, N, K
            );
            k_gemm_row_fp8_tc_m8_reduce<HC_SILU><<<dim3((N + 127) / 128, M), 128, 0, s>>>(
                g_fp8_tc_part[dev], (const uint8_t*)W, rb, y, M, N, K, sk, inv_hc
            );
        } else {
            k_gemm_row_fp8_h2_256cta<8, 4, HC_SILU><<<dim3(N, 1), dim3(32, 4), 0, s>>>(
                (const uint8_t*)W, rb, (const __nv_bfloat16*)x_bf16, y, M, N, K, inv_hc
            );
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int fc_gemv_row_fp8_f16(
    const void* W, const void* x_f16, float* y, int M, int N, int K, void* stream
) {
    return launch_row_fp8_bf16<false>(W, x_f16, y, M, N, K, 1.0f, stream);
}

extern "C" int fc_hc_down_silu_row_fp8_bf16(
    const void* W, const void* x_bf16, float* lo, int M, int lr, int hc_dim, int hc, void* stream
) {
    if (M < 1 || M > 8 || hc < 1) return -1;
    return launch_row_fp8_bf16<true>(W, x_bf16, lo, M, lr, hc_dim, 1.0f / (float)hc, stream);
}

#include "ferrence_cuda.h"
#include "quant_common.cuh"

static size_t host_row_bytes(int t, int K) {
    switch (t) {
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

// Per-device pre-allocated Q8_1 activation scratch (max 64 tokens x 8192 floats = 16384 blocks = 590 KB)
static FcBlockQ8_1* g_q8_1_buf[8] = { nullptr };
static FcBlockQ8_1* g_q8_1_moe_buf[8] = { nullptr };
static float*       g_shexp_scalar_dev[8] = { nullptr };

static void ensure_dev_scratch(int dev) {
    if (!g_q8_1_buf[dev]) {
        cudaSetDevice(dev);
        cudaMalloc(&g_q8_1_buf[dev], 64 * 256 * sizeof(FcBlockQ8_1));
        cudaMalloc(&g_q8_1_moe_buf[dev], 64 * 8 * 16 * sizeof(FcBlockQ8_1));
        cudaMalloc(&g_shexp_scalar_dev[dev], 4096 * sizeof(float));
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

extern "C" {

int fc_init_scratch(int dev) {
    ensure_dev_scratch(dev);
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
            dim3 block(32, 4);
            dim3 grid((N + 3) / 4, (M + 7) / 8);
            if (ggml_type == FC_TYPE_Q8_0) k_gemm_dp4a_tile<FC_TYPE_Q8_0, 8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
            else                           k_gemm_dp4a_tile<FC_TYPE_Q4_K, 8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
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

    if (M > 1 && ggml_type == FC_TYPE_Q6_K && M <= 64 && K <= 8192) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        launch_quant_q8_1(x, qx, M, K, s);
        dim3 block(32, 4);
        dim3 grid((N + 3) / 4, (M + 7) / 8);
        k_gemm_dp4a_tile<FC_TYPE_Q6_K, 8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        return (int)cudaGetLastError();
    }
    if (M > 1 && (ggml_type == FC_TYPE_F32 || ggml_type == FC_TYPE_BF16)) {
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
        k_hc_up_pre_mix_dp4a<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const uint8_t*)W_up, rb, lo, xn, mixed, embd, hc, lr
        );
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
    if (gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0 && M <= 64 && K <= 8192) {
        int dev = 0; cudaGetDevice(&dev);
        FcBlockQ8_1* qx = g_q8_1_buf[dev];
        if (!qx) { ensure_dev_scratch(dev); qx = g_q8_1_buf[dev]; }
        launch_quant_q8_1(x, qx, M, K, s);
        k_dense_gate_up_swiglu_dp4a_q8_0<<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, qx, h_out, inter, K);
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
        dim3 block(32, 4);
        dim3 grid((N + 3) / 4, (M + 7) / 8);
        if (ggml_type == FC_TYPE_Q8_0) k_gemm_dp4a_tile<FC_TYPE_Q8_0, 8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
        else                           k_gemm_dp4a_tile<FC_TYPE_Q4_K, 8><<<grid, block, 0, s>>>((const uint8_t*)W, rb, qx, y, M, N, K);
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
    if (gate_type == FC_TYPE_Q4_K && up_type == FC_TYPE_Q4_K) {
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
    k_shexp_gate_scalar<<<M, 256, 0, s>>>(shexp_gate_w, cur_x, shexp_scalar_scratch, K);
    size_t drb = host_row_bytes(down_type, inter);
    dim3 block(32, 8);
    dim3 grid(N, M);
    const FcBlockQ8_1* qh = (const FcBlockQ8_1*)qh_in;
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
    if (gate_type == FC_TYPE_Q8_0 && up_type == FC_TYPE_Q8_0) {
        k_dense_gate_up_swiglu_dp4a_q8_0<<<grid, block, 0, s>>>((const uint8_t*)W_gate, grb, (const uint8_t*)W_up, urb, (const FcBlockQ8_1*)qx_ptr, h_out, inter, K);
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

} // extern "C"

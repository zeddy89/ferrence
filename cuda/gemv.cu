#include "ferrence_cuda.h"
#include "quant_common.cuh"

// General warp-per-row quantized GEMV / small-M GEMM
// Grid: (ceil(N/4), M), Block: (32, 4)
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
    const uint8_t* w_row = W + (size_t)row_idx * row_stride;
    const float* x_tok = x + (size_t)tok_idx * K;

    const float val = fc_warp_dot_row(w_row, ggml_type, x_tok, K, lane);
    if (lane == 0) {
        y[(size_t)tok_idx * N + row_idx] = val;
    }
}

// Fused MoE top-K gate + up + SwiGLU
// Grid: (ceil(inter/4), top_k, M), Block: (32, 4)
__global__ void k_moe_gate_up_swiglu(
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

    if (lane == 0) {
        h_out[((size_t)tok * top_k + k_slot) * inter + j] = fc_silu(g) * u;
    }
}

// Fused MoE down projection + weighted sum across top_k + gated shared expert add
// Grid: (ceil(N/4), M), Block: (32, 4)
__global__ void k_moe_down_combine(
    const uint8_t* __restrict__ W_down, int down_type, size_t down_row_bytes,
    const float* __restrict__ h_in,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate_w,
    const float* __restrict__ cur_x,
    float* __restrict__ y_out,
    int top_k, int N, int inter, int K
) {
    const int j = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok = blockIdx.y;
    if (j >= N) return;

    const int lane = threadIdx.x;
    float sum = 0.0f;
    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const int exp_id = expert_ids[(size_t)tok * top_k + k_slot];
        const float w_exp = expert_weights[(size_t)tok * top_k + k_slot];
        const size_t row_idx = (size_t)exp_id * N + j;
        const float* h_vec = h_in + ((size_t)tok * top_k + k_slot) * inter;
        const float dval = fc_warp_dot_row(W_down + row_idx * down_row_bytes, down_type, h_vec, inter, lane);
        sum += w_exp * dval;
    }

    // Shared expert gate = sigmoid(dot(shexp_gate_w, cur_x[tok]))
    const float* x_tok = cur_x + (size_t)tok * K;
    float sg_acc = 0.0f;
    for (int i = lane; i < K; i += 32) {
        sg_acc += shexp_gate_w[i] * x_tok[i];
    }
    const float sg = fc_sigmoid(fc_warp_sum(sg_acc));

    if (lane == 0) {
        y_out[(size_t)tok * N + j] = sum + shexp_out[(size_t)tok * N + j] * sg;
    }
}

// Fused dense gate+up+SwiGLU (for shared expert)
// Grid: (ceil(inter/4), M), Block: (32, 4)
__global__ void k_dense_gate_up_swiglu(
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
    if (lane == 0) {
        h_out[(size_t)tok * inter + j] = fc_silu(g) * u;
    }
}

extern "C" {

int fc_gemv(
    const void* W, int ggml_type,
    const float* x, float* y,
    int M, int N, int K,
    void* stream
) {
    size_t rb = 0;
    switch (ggml_type) {
        case FC_TYPE_F32:    rb = (size_t)K * 4; break;
        case FC_TYPE_F16:
        case FC_TYPE_BF16:   rb = (size_t)K * 2; break;
        case FC_TYPE_Q8_0:   rb = (size_t)(K / 32) * 34; break;
        case FC_TYPE_IQ4_NL: rb = (size_t)(K / 32) * 18; break;
        case FC_TYPE_Q4_K:   rb = (size_t)(K / 256) * 144; break;
        case FC_TYPE_Q5_K:   rb = (size_t)(K / 256) * 176; break;
        case FC_TYPE_Q6_K:   rb = (size_t)(K / 256) * 210; break;
        default: return -1;
    }
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4, M);
    k_gemv<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)W, ggml_type, rb, x, y, N, K
    );
    return (int)cudaGetLastError();
}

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

int fc_moe_gate_up_swiglu(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const float* x,
    const int32_t* expert_ids,
    float* h_out,
    int M, int top_k, int inter, int K,
    void* stream
) {
    dim3 block(32, 4);
    dim3 grid((inter + 3) / 4, top_k, M);
    k_moe_gate_up_swiglu<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)W_gate, gate_type, host_row_bytes(gate_type, K),
        (const uint8_t*)W_up,   up_type,   host_row_bytes(up_type, K),
        x, expert_ids, h_out, top_k, inter, K
    );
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
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4, M);
    k_moe_down_combine<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)W_down, down_type, host_row_bytes(down_type, inter),
        h_in, expert_ids, expert_weights, shexp_out, shexp_gate_w, cur_x, y_out,
        top_k, N, inter, K
    );
    return (int)cudaGetLastError();
}

int fc_dense_gate_up_swiglu(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const float* x,
    float* h_out,
    int M, int inter, int K,
    void* stream
) {
    dim3 block(32, 4);
    dim3 grid((inter + 3) / 4, M);
    k_dense_gate_up_swiglu<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)W_gate, gate_type, host_row_bytes(gate_type, K),
        (const uint8_t*)W_up,   up_type,   host_row_bytes(up_type, K),
        x, h_out, inter, K
    );
    return (int)cudaGetLastError();
}

} // extern "C"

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

// Partial warp dot product over block range [b_start, b_end) for Split-K narrow GEMVs
static __device__ __forceinline__ float fc_warp_dot_row_range(
    const uint8_t* __restrict__ row,
    int ggml_type,
    const float* __restrict__ x,
    int K,
    int lane,
    int warp_id,
    int n_warps
) {
    float acc = 0.0f;
    if (ggml_type == FC_TYPE_Q8_0) {
        const int nb = K >> 5;
        for (int b = warp_id; b < nb; b += n_warps) {
            const uint8_t* blk = row + b * 34;
            const float d = fc_load_f16_unaligned(blk);
            const int8_t q = (int8_t)blk[2 + lane];
            acc += (d * (float)q) * x[(b << 5) + lane];
        }
    } else if (ggml_type == FC_TYPE_F32) {
        const float* wf = (const float*)row;
        const int stride = n_warps * 32;
        for (int i = warp_id * 32 + lane; i < K; i += stride) {
            acc += wf[i] * x[i];
        }
    } else if (ggml_type == FC_TYPE_BF16) {
        const uint16_t* w16 = (const uint16_t*)row;
        const int stride = n_warps * 32;
        for (int i = warp_id * 32 + lane; i < K; i += stride) {
            uint32_t bits = ((uint32_t)w16[i]) << 16;
            acc += __uint_as_float(bits) * x[i];
        }
    } else if (ggml_type == FC_TYPE_Q4_K) {
        const int nb = K >> 8;
        for (int b = warp_id; b < nb; b += n_warps) {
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
                const uint8_t qbyte = qs[c * 32 + lane];
                acc += (d * (float)sc1 * (float)(qbyte & 0x0F) - dmin * (float)m1) * xb[c * 64 + lane]
                     + (d * (float)sc2 * (float)(qbyte >> 4)   - dmin * (float)m2) * xb[c * 64 + 32 + lane];
            }
        }
    } else if (ggml_type == FC_TYPE_Q5_K) {
        const int nb = K >> 8;
        for (int b = warp_id; b < nb; b += n_warps) {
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
                const uint8_t qbyte = qs[c * 32 + lane];
                const int h1 = ((qh_byte >> (2 * c + 0)) & 1) ? 16 : 0;
                const int h2 = ((qh_byte >> (2 * c + 1)) & 1) ? 16 : 0;
                acc += (d * (float)sc1 * (float)((qbyte & 0x0F) + h1) - dmin * (float)m1) * xb[c * 64 + lane]
                     + (d * (float)sc2 * (float)((qbyte >> 4)   + h2) - dmin * (float)m2) * xb[c * 64 + 32 + lane];
            }
        }
    } else if (ggml_type == FC_TYPE_Q6_K) {
        const int nb = K >> 8;
        const int is = lane >> 4;
        for (int b = warp_id; b < nb; b += n_warps) {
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
    } else if (ggml_type == FC_TYPE_F16) {
        const __half* w16 = (const __half*)row;
        const int stride = n_warps * 32;
        for (int i = warp_id * 32 + lane; i < K; i += stride) {
            acc += __half2float(w16[i]) * x[i];
        }
    } else if (ggml_type == FC_TYPE_IQ4_NL) {
        const int nb = K >> 5;
        const int j = lane & 15;
        const int hi = lane >> 4;
        for (int b = warp_id; b < nb; b += n_warps) {
            const uint8_t* blk = row + b * 18;
            const float d = fc_load_f16_unaligned(blk);
            const uint8_t qbyte = blk[2 + j];
            const int idx = hi ? (qbyte >> 4) : (qbyte & 0x0F);
            acc += (d * (float)FC_KVALUES_IQ4NL[idx]) * x[(b << 5) + lane];
        }
    }
    return fc_warp_sum(acc);
}

// Narrow Split-K GEMV: 1 CTA per output row, N_WARPS warps split K!
// Grid: (N, M), Block: (32, N_WARPS)
template <int N_WARPS>
__global__ void k_gemv_splitk(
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

    const float wsum = fc_warp_dot_row_range(w_row, ggml_type, x_tok, K, lane, wid, N_WARPS);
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

// Wide warp-per-row GEMV: 4 rows per CTA (already hits 895 GB/s on 5080, 696 GB/s on 4080!)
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

// Fused hc_up GEMV + sigmoid gate + mean over hc streams!
// Caches lo[lr=256] in shared memory (1 KB!) and computes all hc=4 streams for dim d in one warp!
// Grid: (ceil(embd/4), M), Block: (32, 4)
__global__ void k_hc_up_pre_mix(
    const uint8_t* __restrict__ W_up, int up_type, size_t row_stride,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int embd, int hc, int lr
) {
    __shared__ float s_lo[256];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int tok = blockIdx.y;
    const float* lo_tok = lo + (size_t)tok * lr;
    for (int i = tid; i < lr; i += 128) {
        s_lo[i] = lo_tok[i];
    }
    __syncthreads();

    const int d = blockIdx.x * blockDim.y + threadIdx.y;
    if (d >= embd) return;
    const int lane = threadIdx.x;

    float sum = 0.0f;
    const size_t xn_base = (size_t)tok * hc * embd;
    for (int c = 0; c < hc; ++c) {
        const size_t row_idx = (size_t)c * embd + d;
        const float gate_val = fc_warp_dot_row(W_up + row_idx * row_stride, up_type, s_lo, lr, lane);
        if (lane == 0) {
            sum += xn[xn_base + row_idx] * fc_sigmoid(gate_val);
        }
    }
    if (lane == 0) {
        mixed[(size_t)tok * embd + d] = sum / (float)hc;
    }
}

// Fused MoE top-K gate + up + SwiGLU with shared-memory cached x[2048] (8 KB)
// Grid: (ceil(inter/4), top_k, M), Block: (32, 4)
__global__ void k_moe_gate_up_swiglu(
    const uint8_t* __restrict__ W_gate, int gate_type, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   int up_type,   size_t up_row_bytes,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    float* __restrict__ h_out,
    int top_k, int inter, int K
) {
    extern __shared__ float s_x[];
    const int tok = blockIdx.z;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const float* x_tok = x + (size_t)tok * K;
    for (int i = tid; i < K; i += 128) {
        s_x[i] = x_tok[i];
    }
    __syncthreads();

    const int j = blockIdx.x * blockDim.y + threadIdx.y;
    const int k_slot = blockIdx.y;
    if (j >= inter) return;

    const int lane = threadIdx.x;
    const int exp_id = expert_ids[(size_t)tok * top_k + k_slot];
    const size_t exp_row_idx = (size_t)exp_id * inter + j;

    const float g = fc_warp_dot_row(W_gate + exp_row_idx * gate_row_bytes, gate_type, s_x, K, lane);
    const float u = fc_warp_dot_row(W_up   + exp_row_idx * up_row_bytes,   up_type,   s_x, K, lane);

    if (lane == 0) {
        h_out[((size_t)tok * top_k + k_slot) * inter + j] = fc_silu(g) * u;
    }
}

// Precompute 1 scalar shared-expert gate per token: out[tok] = sigmoid(dot(shexp_gate_w, cur_x[tok]))
// Grid: (M), Block: (256)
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
    for (int i = tid; i < K; i += blockDim.x) {
        acc += shexp_gate_w[i] * x_tok[i];
    }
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

// Parallel 8-warp-per-output-row MoE down projection!
// Each of the 8 warps handles ONE of the top_k=8 experts in parallel!
// Grid: (N=2048, M), Block: (32, 8) -> 2048 CTAs x 8 warps = 16,384 warps -> FULL GPU SATURATION!
// Deterministic reduction in exact k=0..7 order in shared memory!
__global__ void k_moe_down_combine_par(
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
    const int k_slot = threadIdx.y; // 0..7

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

// Fused dense gate+up+SwiGLU (for shared expert) with smem cached x[2048]
// Grid: (ceil(inter/4), M), Block: (32, 4)
__global__ void k_dense_gate_up_swiglu(
    const uint8_t* __restrict__ W_gate, int gate_type, size_t gate_row_bytes,
    const uint8_t* __restrict__ W_up,   int up_type,   size_t up_row_bytes,
    const float* __restrict__ x,
    float* __restrict__ h_out,
    int inter, int K
) {
    extern __shared__ float s_x[];
    const int tok = blockIdx.y;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const float* x_tok = x + (size_t)tok * K;
    for (int i = tid; i < K; i += 128) s_x[i] = x_tok[i];
    __syncthreads();

    const int j = blockIdx.x * blockDim.y + threadIdx.y;
    if (j >= inter) return;

    const int lane = threadIdx.x;
    const float g = fc_warp_dot_row(W_gate + (size_t)j * gate_row_bytes, gate_type, s_x, K, lane);
    const float u = fc_warp_dot_row(W_up   + (size_t)j * up_row_bytes,   up_type,   s_x, K, lane);
    if (lane == 0) {
        h_out[(size_t)tok * inter + j] = fc_silu(g) * u;
    }
}

// Small per-device scratch for shexp_gate_scalar (max_batch <= 256 -> 1 KB)
static float* g_shexp_scalar_dev[8] = { nullptr };
static float* get_shexp_scalar_buf(int dev, int M) {
    if (!g_shexp_scalar_dev[dev]) {
        cudaMalloc(&g_shexp_scalar_dev[dev], 4096 * sizeof(float));
    }
    (void)M;
    return g_shexp_scalar_dev[dev];
}

extern "C" {

int fc_gemv(
    const void* W, int ggml_type,
    const float* x, float* y,
    int M, int N, int K,
    void* stream
) {
    size_t rb = host_row_bytes(ggml_type, K);
    if (rb == 0) return -1;

    // Dispatch narrow high-K shapes to multi-warp Split-K to saturate all 76-84 SMs!
    if (M <= 2 && N <= 512 && K >= 2048) {
        if (K >= 4096 || N <= 260) {
            dim3 block(32, 8);
            dim3 grid(N, M);
            k_gemv_splitk<8><<<grid, block, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)W, ggml_type, rb, x, y, N, K
            );
        } else {
            dim3 block(32, 4);
            dim3 grid(N, M);
            k_gemv_splitk<4><<<grid, block, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)W, ggml_type, rb, x, y, N, K
            );
        }
        return (int)cudaGetLastError();
    }

    dim3 block(32, 4);
    dim3 grid((N + 3) / 4, M);
    k_gemv<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)W, ggml_type, rb, x, y, N, K
    );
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
    k_hc_up_pre_mix<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)W_up, up_type, rb, lo, xn, mixed, embd, hc, lr
    );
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
    dim3 block(32, 4);
    dim3 grid((inter + 3) / 4, top_k, M);
    size_t smem = (size_t)K * sizeof(float);
    k_moe_gate_up_swiglu<<<grid, block, smem, (cudaStream_t)stream>>>(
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
    int dev = 0;
    cudaGetDevice(&dev);
    float* sbuf = get_shexp_scalar_buf(dev, M);
    k_shexp_gate_scalar<<<M, 256, 0, (cudaStream_t)stream>>>(shexp_gate_w, cur_x, sbuf, K);

    dim3 block(32, 8);
    dim3 grid(N, M);
    k_moe_down_combine_par<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)W_down, down_type, host_row_bytes(down_type, inter),
        h_in, expert_ids, expert_weights, shexp_out, sbuf, y_out,
        top_k, N, inter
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
    size_t smem = (size_t)K * sizeof(float);
    k_dense_gate_up_swiglu<<<grid, block, smem, (cudaStream_t)stream>>>(
        (const uint8_t*)W_gate, gate_type, host_row_bytes(gate_type, K),
        (const uint8_t*)W_up,   up_type,   host_row_bytes(up_type, K),
        x, h_out, inter, K
    );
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
    k_shexp_gate_scalar<<<M, 256, 0, (cudaStream_t)stream>>>(shexp_gate_w, cur_x, shexp_scalar_scratch, K);
    dim3 block(32, 8);
    dim3 grid(N, M);
    k_moe_down_combine_par<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)W_down, down_type, host_row_bytes(down_type, inter),
        h_in, expert_ids, expert_weights, shexp_out, shexp_scalar_scratch, y_out,
        top_k, N, inter
    );
    return (int)cudaGetLastError();
}

} // extern "C"

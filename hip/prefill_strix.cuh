#pragma once

// CSR positions within an expert can change between runs. Accumulate its
// FP32 contributions in the original router order. Skip masked routes.
static __global__ void k_strix_sum_routes(
    const float* __restrict__ parts, const int32_t* __restrict__ positions,
    float* __restrict__ out, int n
) {
    const int t = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int p = positions[t * 8 + r];
        if (p >= 0) sum += parts[(size_t)p * n + col];
    }
    out[(size_t)t * n + col] = sum;
}

template<int DType>
static inline void fc_strix_down(
    const void* weights, size_t row_bytes, const FcPrefillWs& ws,
    int n, int inter, cudaStream_t stream
) {
    k_hip_moe_wmma_dn<DType, true><<<dim3(n / 64, 512), dim3(32, 4), 0, stream>>>(
        (const uint8_t*)weights, row_bytes, ws.qh_sorted,
        ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, ws.tmp_f32, n, inter
    );
}

// Tile both operands while converting them. One 128 x 32 stripe is 512
// adjacent uint4 loads. The 4 x 4 waves consume two consecutive K=16
// fragments in the same order as the ordinary row-major FP16 kernel.
static __global__ void k_strix_pack_x(
    const float* __restrict__ src, __half* __restrict__ dst, int m, int k
) {
    const int row = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    float4 v = {};
    if (row < m) v = *(const float4*)(src + (size_t)row * k + col);
    const size_t tile = (size_t)(row / 128) * (128 * k) + (col / 32) * (128 * 32);
    auto* out = (__half2*)(dst + tile + (row % 128) * 32 + col % 32);
    out[0] = __floats2half2_rn(v.x, v.y);
    out[1] = __floats2half2_rn(v.z, v.w);
}

static __global__ void __launch_bounds__(512) k_strix_gemm_f16(
    const uint4* __restrict__ w, const uint4* __restrict__ x,
    float* __restrict__ out, int m, int n, int k
) {
    // One spare vector per row separates simultaneous LDS reads.
    __shared__ uint4 sx[128][5], sw[128][5];
    const int tid = threadIdx.x;
    const int lane = tid & 15;
    const int side = (tid >> 4) & 1;
    const int wm = (tid >> 7) * 32;
    const int wn = ((tid >> 5) & 3) * 32;
    const int bm = blockIdx.x * 128;
    const int bn = blockIdx.y * 128;
    x += (size_t)bm * (k / 8) + tid;
    w += (size_t)bn * (k / 8) + tid;

    fc_f32x8 acc[2][2] = {};
    uint4 a = *x, b = *w;
#pragma unroll 1
    for (int r = 0; r < k; r += 32) {
        sx[tid / 4][tid % 4] = a;
        sw[tid / 4][tid % 4] = b;
        __syncthreads();
        if (r + 32 < k) {
            x += 512;
            w += 512;
            a = *x;
            b = *w;
        }
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const auto x0 = fc_wmma_load_f16x16(&sx[wm + lane][i]);
            const auto x1 = fc_wmma_load_f16x16(&sx[wm + lane + 16][i]);
            const auto w0 = fc_wmma_load_f16x16(&sw[wn + lane][i]);
            const auto w1 = fc_wmma_load_f16x16(&sw[wn + lane + 16][i]);
            acc[0][0] = fc_wmma_f16(x0, w0, acc[0][0], side);
            acc[1][0] = fc_wmma_f16(x1, w0, acc[1][0], side);
            acc[0][1] = fc_wmma_f16(x0, w1, acc[0][1], side);
            acc[1][1] = fc_wmma_f16(x1, w1, acc[1][1], side);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int row = bm + wm + i * 16 + 2 * l + side;
            if (row < m) {
                float* dst = out + (size_t)row * n + bn + wn + lane;
                dst[0] = acc[i][0][l];
                dst[16] = acc[i][1][l];
            }
        }
    }
}

static inline int fc_strix_q6_gemm(
    int dev, const void* w, const float* x, float* out, int m, int n, int k, cudaStream_t s
) {
    const size_t elems = (size_t)n * k;
    const int padded = (m + 127) / 128 * 128;
    FcPrefillWs& ws = ensure_pf_ws(dev, elems, (size_t)padded * k, 0);
    if (!ws.w_f16 || !ws.x_f16) return (int)hipErrorOutOfMemory;
    k_pf_dequant_q6_k_f16<128><<<elems / 1024, dim3(32, 4), 0, s>>>(
        (const uint8_t*)w, ws.w_f16, elems / 256, k);
    k_strix_pack_x<<<dim3(k / 1024, padded), 256, 0, s>>>(x, ws.x_f16, m, k);
    k_strix_gemm_f16<<<dim3(padded / 128, n / 128), 512, 0, s>>>(
        (const uint4*)ws.w_f16, (const uint4*)ws.x_f16, out, m, n, k);
    return (int)cudaGetLastError();
}

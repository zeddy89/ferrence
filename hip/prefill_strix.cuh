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

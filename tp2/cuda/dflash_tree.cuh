// Score every predecessor/child pair on the existing 16-token shortlists.
// The first position has only one predecessor, the known anchor. Later
// positions can choose a different successor after each fork in the tree.
__global__ void k_dflash2_tree_scores(
    const uint8_t* __restrict__ prev, const uint8_t* __restrict__ next,
    const float* __restrict__ gate, const int32_t* __restrict__ ids,
    const float* __restrict__ unary, const int32_t* __restrict__ meta,
    float* __restrict__ scores
) {
    constexpr int rank = 256, k = 16, bytes = (rank / 32) * 34;
    const int row = blockIdx.x;
    const int step = (row + k - 1) / k;
    const int parent = row == 0 ? meta[2] : ids[row - 1];
    const int child = ids[step * k + threadIdx.y];
    const int lane = threadIdx.x;
    const uint8_t* a = prev + (size_t)parent * bytes;
    const uint8_t* b = next + (size_t)child * bytes;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < rank / 32; ++i) {
        const uint8_t* x = a + 34 * i;
        const uint8_t* y = b + 34 * i;
        float p = fc_load_f16_unaligned(x) * (float)(int8_t)x[2 + lane];
        float q = fc_load_f16_unaligned(y) * (float)(int8_t)y[2 + lane];
        acc += q * (p * gate[step * rank + i * 32 + lane]);
    }
    const float pair = fc_warp_sum(acc);
    if (lane == 0) scores[row * k + threadIdx.y] = unary[step * k + threadIdx.y] + pair;
}

extern "C" int fc_dflash2_tree_scores(
    const void* prev, const void* next, const float* gate, const int32_t* ids,
    const float* unary, const int32_t* meta, float* scores, void* stream
) {
    k_dflash2_tree_scores<<<1 + 6 * 16, dim3(32, 16), 0, (cudaStream_t)stream>>>(
        (const uint8_t*)prev, (const uint8_t*)next, gate, ids, unary, meta, scores
    );
    return (int)cudaGetLastError();
}

#pragma once

// All participating token indices fit exactly in FP32. Resolve ties by
// lowest index, including when a token from a later stride wins a wave.
static __device__ __forceinline__ int strix_argmax(float& value, int id) {
    const float peak = fc_warp_max(value);
    const int candidate = value == peak ? id : (1 << 24);
    value = peak;
    return (int)-fc_warp_max(-(float)candidate);
}

// One pass over global memory. Keep *every* element of a lane's stride
// in registers, as all 16 winners may belong to the same lane.
template<int Items, bool Strided>
static __global__ void __launch_bounds__(256) k_strix_top16_parts(
    const float* __restrict__ logits, int32_t* __restrict__ ids,
    float* __restrict__ values, int vocab
) {
    static_assert(Items <= 32);
    const int part = blockIdx.x, row = blockIdx.y;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int size = (vocab + 31) / 32;
    // Strided partitions retain the sampler's exact per-block cutoff.
    constexpr int step = Strided ? 8192 : 256;
    const int first = Strided ? (wave * 32 + part) * 32 + lane : part * size + threadIdx.x;
    const int end = Strided ? vocab : min(vocab, (part + 1) * size);
    const int dst = (row * 32 + part) * 16;
    float x[Items], best = -FLT_MAX;
    constexpr int missing = 1 << 24;
    int id = missing;
    uint32_t active = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int token = first + j * step;
        x[j] = token < end ? logits[(size_t)row * vocab + token] : -FLT_MAX;
        if constexpr (Strided) {
            if (token < end) active |= 1u << j;
        }
        if (x[j] > best || (Strided && token < end && id == missing && x[j] == best)) {
            best = x[j];
            id = token;
        }
    }

    __shared__ float peaks[8];
    __shared__ int tokens[8], picked;
    for (int rank = 0; rank < 16; ++rank) {
        float value = best;
        const int top = strix_argmax(value, id);
        if (!lane) {
            peaks[wave] = value;
            tokens[wave] = top;
        }
        __syncthreads();
        if (!wave) {
            value = lane < 8 ? peaks[lane] : -FLT_MAX;
            const int winner = strix_argmax(value, lane < 8 ? tokens[lane] : missing);
            if (!lane) {
                picked = winner;
                ids[dst + rank] = winner == missing ? -1 : winner;
                values[dst + rank] = value;
            }
        }
        __syncthreads();
        if (rank < 15 && id == picked && id != missing) {
            if constexpr (Strided) active &= ~(1u << ((picked - first) / step));
            best = -FLT_MAX;
            id = missing;
#pragma unroll
            for (int j = 0; j < Items; ++j) {
                const int token = first + j * step;
                if constexpr (Strided) {
                    if (!(active & (1u << j))) continue;
                } else if (token == picked) {
                    x[j] = -FLT_MAX;
                }
                if (x[j] > best || (Strided && id == missing && x[j] == best)) {
                    best = x[j];
                    id = token;
                }
            }
        }
    }
}

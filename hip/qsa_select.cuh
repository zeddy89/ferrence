#pragma once

// Eight Wave32s select the exact same threshold and earliest ties as the
// portable radix selector. All scans are integer operations on nonnegative
// score bits. Every wave must participate, including a partial final tile.
static __device__ __forceinline__ void fc_qsa_select_wave32(
    const float* scores, int32_t* dst, int n, int k
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t counts[8];
    __shared__ uint32_t prefix;
    __shared__ int need;

    auto key = [scores](int i) {
        const float v = scores[i];
        return v > 0.0f ? __float_as_uint(v) : 0u;
    };

    if (!tid) {
        prefix = 0;
        need = k;
    }
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = pass == 0 ? 0u : (~0u << (shift + 8));
        hist[tid] = 0;
        __syncthreads();
        const uint32_t high = prefix;
        const int rank = need;
        for (int i = tid; i < n; i += 256) {
            const uint32_t u = key(i);
            if ((u & mask) == high) atomicAdd(&hist[(u >> shift) & 255], 1u);
        }
        __syncthreads();

        // Scan the histogram from high to low, then let the single bin
        // containing rank publish the prefix for the next pass.
        const int bin = 255 - tid;
        const int count = hist[bin];
        int sum = count;
#pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            const int earlier = __shfl_up(sum, step, 32);
            if (lane >= step) sum += earlier;
        }
        if (lane == 31) counts[wave] = sum;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wave) sum += counts[w];
        }
        if (sum >= rank && sum - count < rank) {
            prefix = high | (uint32_t(bin) << shift);
            need = rank - (sum - count);
        }
        __syncthreads();
    }

    const uint32_t threshold = prefix;
    const int ties = need;
    const uint32_t before = (1u << lane) - 1u;
    int greater = 0, equal = 0;
    for (int base = 0; base < n; base += 256) {
        const int i = base + tid;
        const uint32_t u = i < n ? key(i) : 0;
        const uint32_t gt = (uint32_t)__ballot(i < n && u > threshold);
        const uint32_t eq = (uint32_t)__ballot(i < n && u == threshold);
        // Each tile contributes at most 256 of either kind, so its two
        // population counts can be summed in parallel in one dword.
        if (!lane) counts[wave] = __popc(gt) | (__popc(eq) << 16);
        __syncthreads();
        uint32_t prior = 0, total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t c = counts[w];
            if (w < wave) prior += c;
            total += c;
        }
        __syncthreads();
        const int ng = greater + int(prior & 0xffff) + __popc(gt & before);
        const int ne = equal + int(prior >> 16) + __popc(eq & before);
        if (i < n && (u > threshold || (u == threshold && ne < ties))) {
            dst[ng + min(ne, ties)] = i;
        }
        greater += int(total & 0xffff);
        equal += int(total >> 16);
        if (greater + min(equal, ties) == k) break;
    }
}

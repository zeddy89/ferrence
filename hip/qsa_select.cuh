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
    // Replicate contended upper score bins. Four ballots per wave
    // amortize the inter-wave prefix scan over 1024 keys.
    constexpr int replicas = 4, items = 4;
    __shared__ uint32_t hist[replicas][256];
    __shared__ uint32_t counts[8];
    __shared__ uint32_t prefix;
    __shared__ int need;
    __shared__ int final_shift;

    auto key = [scores](int i) {
        const float v = scores[i];
        return v > 0.0f ? __float_as_uint(v) : 0u;
    };

    if (!tid) {
        prefix = 0;
        need = k;
        final_shift = -1;
    }
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = pass == 0 ? 0u : (~0u << (shift + 8));
#pragma unroll
        for (int r = 0; r < replicas; ++r) hist[r][tid] = 0;
        __syncthreads();
        const uint32_t high = prefix;
        const int rank = need;
        for (int i = tid; i < n; i += 256) {
            const uint32_t u = key(i);
            if ((u & mask) == high) atomicAdd(&hist[(lane + wave) % replicas][(u >> shift) & 255], 1u);
        }
        __syncthreads();

        // Scan the histogram from high to low, then let the single bin
        // containing rank publish the prefix for the next pass.
        const int bin = 255 - tid;
        int count = 0;
#pragma unroll
        for (int r = 0; r < replicas; ++r) count += hist[r][bin];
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
            // A complete boundary bin is kept in its entirety. Remaining
            // digits cannot change membership or the ascending block order.
            if (sum == rank || shift == 0) final_shift = shift;
        }
        __syncthreads();
        if (final_shift >= 0) break;
    }

    const uint32_t threshold = prefix;
    const int ties = need;
    const uint32_t before = (1u << lane) - 1u;
    int greater = 0, equal = 0;
    const uint32_t mask = ~0u << final_shift;
    for (int base = 0; base < n; base += 256 * items) {
        const int i0 = base + wave * 32 * items + lane;
        uint32_t gt[items], eq[items];
        uint32_t here = 0;
#pragma unroll
        for (int j = 0; j < items; ++j) {
            const int i = i0 + 32 * j;
            const uint32_t u = i < n ? key(i) & mask : 0;
            gt[j] = (uint32_t)__ballot(i < n && u > threshold);
            eq[j] = (uint32_t)__ballot(i < n && u == threshold);
            // Each tile contributes at most 1024 of either kind, so two
            // population counts can be summed in parallel in one dword.
            here += __popc(gt[j]) | (__popc(eq[j]) << 16);
        }
        if (!lane) counts[wave] = here;
        __syncthreads();
        uint32_t prior = 0, total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t c = counts[w];
            if (w < wave) prior += c;
            total += c;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < items; ++j) {
            const int ng = greater + int(prior & 0xffff) + __popc(gt[j] & before);
            const int ne = equal + int(prior >> 16) + __popc(eq[j] & before);
            if ((gt[j] & (1u << lane)) || (ne < ties && (eq[j] & (1u << lane)))) {
                dst[ng + min(ne, ties)] = i0 + 32 * j;
            }
            prior += __popc(gt[j]) | (__popc(eq[j]) << 16);
        }
        greater += int(total & 0xffff);
        equal += int(total >> 16);
        if (greater + min(equal, ties) == k) break;
    }
}

// Each part emits 512 scores and 512 indices. Index -> float is exact
// up to 2^24, including a one-million-token KV. A zero row count denotes
// prefill where more queries are already available to fill the device.
static __host__ __device__ __forceinline__ int fc_qsa_parts(int n, int m) {
    if (m == 0) {
        if (n < 49152 || n > (1 << 24)) return 1;
        return n < 131072 ? 8 : 12;
    }
    if (n < 8192 || n > (1 << 24)) return 1;
    if (n < 16384) return 4;
    if (n < 49152) return 8;
    if (n < 131072 || m > 4) return 16;
    return 32;
}

// A global winner must be among the best 512 of its own contiguous
// part. Compact in original order so a tie still favors the earliest ID.
static __global__ void k_strix_qsa_parts(
    float* scratch, int m, const int32_t* pos, int start, int stride, size_t offset
) {
    const int row = blockIdx.y, part = blockIdx.x;
    const int n = ((pos ? pos[0] : start) + row + 1) >> 2;
    const int parts = fc_qsa_parts(n, m);
    if (parts == 1 || part >= parts) return;
    const int begin = (n * part) / parts;
    const int end = (n * (part + 1)) / parts;
    const float* scores = scratch + (size_t)row * stride;
    float* aux = scratch + (size_t)row * stride + offset + part * 512;
    __shared__ int local[512];
    fc_qsa_select_wave32(scores + begin, local, end - begin, 512);
    __syncthreads();
    for (int j = threadIdx.x; j < 512; j += 256) {
        const int i = local[j] + begin;
        aux[j] = scores[i];
        aux[parts * 512 + j] = (float)i;
    }
}

// Keep a small group of BF16 queries in registers for the entire scan.
// All four heads of each key use the same 32 lanes and the original
// FP32 sum order. Only complete blocks are visible to a query.
template<int Rows, int Waves>
static __global__ void __launch_bounds__(128) k_strix_qsa_scores(
    const uint16_t* __restrict__ queries, const uint16_t* __restrict__ keys,
    float* __restrict__ scores, int q0, int count, int start, const int32_t* d_pos,
    int stride, int top_k
) {
    static_assert(Rows == 2 || Rows == 4 || Rows == 8);
    const int pos = d_pos ? d_pos[0] : start;
    if (d_pos && ((pos + count) >> 2) <= top_k) return;
    const int tile = blockIdx.y * Rows;
    const int rows = min(Rows, count - tile);
    const int first = pos + q0 + tile;
    const int n = (first + rows) >> 2;
    const int lane = threadIdx.x;
    queries += (size_t)(q0 + tile) * 512;
    scores += (size_t)tile * stride;

    uint2 q[Rows][4];
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            q[i][h] = ((const uint2*)queries)[(min(i, rows - 1) * 4 + h) * 32 + lane];
        }
    }
#pragma unroll 1
    for (int b = blockIdx.x * Waves + threadIdx.y; b < n; b += gridDim.x * Waves) {
        const uint2 k = ((const uint2*)keys)[(size_t)b * 32 + lane];
        const float k0 = fc_bf16_to_f32((uint16_t)k.x);
        const float k1 = fc_bf16_to_f32((uint16_t)(k.x >> 16));
        const float k2 = fc_bf16_to_f32((uint16_t)k.y);
        const float k3 = fc_bf16_to_f32((uint16_t)(k.y >> 16));
        auto dot = [&](const uint2 v) {
            return fc_bf16_to_f32((uint16_t)v.x) * k0
                 + fc_bf16_to_f32((uint16_t)(v.x >> 16)) * k1
                 + fc_bf16_to_f32((uint16_t)v.y) * k2
                 + fc_bf16_to_f32((uint16_t)(v.y >> 16)) * k3;
        };
        // XOR 1 duplicates every sum. Keep a different query in each
        // lane of the pair, then do the same after XOR 2. Shifts by 4
        // and 8 add the same groups as the original mirror reductions.
        // Shift right (0x114) for the second group so that lanes 4..7
        // carry queries 4..7. Only lanes 0..Rows-1 store scores.
        auto reduce = [&](int h) {
            float partial[Rows / 2];
#pragma unroll
            for (int i = 0; i < Rows; i += 2) {
                float a = dot(q[i][h]);
                float b = dot(q[i + 1][h]);
                a += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(a), 0xb1, 0xf, 0xf, true));
                b += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(b), 0xb1, 0xf, 0xf, true));
                float p = (lane & 1) ? b : a;
                p += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(p), 0x4e, 0xf, 0xf, true));
                partial[i / 2] = p;
            }
            float z = partial[0];
            if constexpr (Rows >= 4) z = (lane & 2) ? partial[1] : z;
            z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0x104, 0xf, 0xf, true));
            if constexpr (Rows == 8) {
                float other = (lane & 2) ? partial[3] : partial[2];
                other += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(other), 0x114, 0xf, 0xf, true));
                if (lane & 4) z = other;
            }
            z += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z), 0x108, 0xf, 0xf, true));
            z += __int_as_float(__builtin_amdgcn_permlanex16(
                __float_as_int(z), __float_as_int(z), 0x76543210u, 0xfedcba98u, true, false));
            return z;
        };
        const float d0 = reduce(0);
        const float d1 = reduce(1);
        const float d2 = reduce(2);
        const float d3 = reduce(3);
        const float score = fmaxf(0.f, d0) + fmaxf(0.f, d1)
                          + fmaxf(0.f, d2) + fmaxf(0.f, d3);
        if (lane < rows && b < ((first + lane + 1) >> 2)) {
            scores[(size_t)lane * stride + b] = score;
        }
    }
}

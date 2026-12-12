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

// Tile both operands while converting them. One 128 x 32 stripe is 512
// adjacent uint4 loads. The 4 x 4 waves consume two consecutive K=16
// fragments in the same order as the ordinary row-major FP16 kernel.
template<int Rows, int Width>
static __global__ void k_strix_pack_x(
    const float* __restrict__ src, __half* __restrict__ dst, int m, int k
) {
    const int row = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    float4 v = {};
    if (row < m) v = *(const float4*)(src + (size_t)row * k + col);
    const size_t tile = (size_t)(row / Rows) * (Rows * k) + (col / Width) * (Rows * Width);
    auto* out = (__half2*)(dst + tile + (row % Rows) * Width + col % Width);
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

static __device__ __forceinline__ fc_pf_f16x16 strix_q6_fragment(
    fc_i32x4 low, fc_i32x4 high, int pair, float scale
) {
    const auto packed = ((low >> (2 * (pair & 2))) & 0x0f0f0f0f) |
                        (((high >> (2 * pair)) & 0x03030303) << 4);
    fc_pf_f16x16 fragment;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int q = (packed[i >> 2] >> ((i & 3) * 8)) & 63;
        fragment[i] = (_Float16)(float(q - 32) * scale);
    }
    return fragment;
}

// The small FP16 reference splits K=2048 into four interleaved sums.
// Decode just one WMMA weight fragment into registers at a time. This
// avoids writing and reloading the entire 48 MiB expanded weight matrix.
static __global__ void __launch_bounds__(128) k_strix_q6_short(
    const uint8_t* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ out, int m
) {
    constexpr int n = 12288, k = 2048;
    const int lane = threadIdx.x, wave = threadIdx.y;
    const int r = lane & 15, side = lane >> 4;
    const int col = blockIdx.x * 16 + r, base = blockIdx.y * 16;
    const int off = 16 * wave;
    w += (size_t)col * 8 * 210;
    x += min(m - 1, base + r) * k;
    fc_f32x8 sum = {};
#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
        const auto* block = w + b * 210;
        const auto* scales = (const int8_t*)(block + 192);
        const float global = fc_load_f16_unaligned(block + 208);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const auto low = fc_wmma_load_i32x4(block + 64 * j + off);
            const auto high = fc_wmma_load_i32x4(block + 128 + 32 * j + (off & 31));
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                const int v = j * 128 + 64 * z + off;
                const auto fragment = strix_q6_fragment(
                    low, high, (wave >> 1) + 2 * z, global * float(scales[v / 16]));
                sum = fc_wmma_f16(fc_wmma_load_f16x16(x + b * 256 + v), fragment, sum, side);
            }
        }
    }
    __shared__ float part[4][16][18];
#pragma unroll
    for (int l = 0; l < 8; ++l) part[wave][2 * l + side][r] = sum[l];
    __syncthreads();
    if (!wave) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int i = 2 * l + side;
            if (base + i < m) {
                out[(base + i) * n + col] = part[0][i][r] + part[1][i][r]
                                          + part[2][i][r] + part[3][i][r];
            }
        }
    }
}

// Once the reference uses one K sum, reuse each decoded fragment for
// several complete WMMA tiles. For larger batches the full matrix pack
// wins back its extra bandwidth by sharing the weights across waves.
template<int Tiles>
static __global__ void __launch_bounds__(128) k_strix_q6_direct(
    const uint8_t* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ out, int m
) {
    constexpr int n = 12288, k = 2048;
    const int r = threadIdx.x & 15, side = threadIdx.x >> 4;
    const int base = blockIdx.x * 16 * Tiles;
    const int col = (blockIdx.y * 4 + threadIdx.y) * 16 + r;
    w += (size_t)col * 8 * 210;
    fc_f32x8 sum[Tiles] = {};
#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
        const auto* block = w + b * 210;
        const auto* scales = (const int8_t*)(block + 192);
        const float global = fc_load_f16_unaligned(block + 208);
#pragma unroll 1
        for (int j = 0; j < 2; ++j) {
            fc_i32x4 low[4], high[2];
#pragma unroll
            for (int u = 0; u < 4; ++u) low[u] = fc_wmma_load_i32x4(block + 64 * j + 16 * u);
#pragma unroll
            for (int u = 0; u < 2; ++u) high[u] = fc_wmma_load_i32x4(block + 128 + 32 * j + 16 * u);
#pragma unroll
            for (int z = 0; z < 8; ++z) {
                const int v = j * 128 + 16 * z;
                const auto fragment = strix_q6_fragment(
                    low[z & 3], high[z & 1], z >> 1, global * float(scales[v / 16]));
#pragma unroll
                for (int t = 0; t < Tiles; ++t) {
                    const int row = min(m - 1, base + 16 * t + r);
                    const int tile = (row / 16) * (16 * k) + (b * 256 + v) * 16;
                    const auto a = fc_wmma_load_f16x16(x + tile + (row & 15) * 16);
                    sum[t] = fc_wmma_f16(a, fragment, sum[t], side);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = base + 16 * t + 2 * e + side;
            if (row < m) out[row * n + col] = sum[t][e];
        }
    }
}

static inline int fc_strix_q6_gemm(
    int dev, const void* w, const float* x, float* out, int m, int n, int k, cudaStream_t s
) {
    if (m <= 256) {
        auto& ws = ensure_pf_ws(dev, 0, (size_t)((m + 15) / 16 * 16) * k, 0);
        if (!ws.x_f16) return (int)hipErrorOutOfMemory;
        const auto* weights = (const uint8_t*)w;
        if (m < 32) {
            k_pf_f32_to_f16<<<m * k / 1024, 256, 0, s>>>(x, ws.x_f16, (size_t)m * k);
            k_strix_q6_short<<<dim3(n / 16, (m + 15) / 16), dim3(32, 4), 0, s>>>(
                weights, ws.x_f16, out, m);
        } else {
            k_strix_pack_x<16, 16><<<dim3(k / 1024, m), 256, 0, s>>>(x, ws.x_f16, m, k);
            const dim3 block(32, 4);
            if (m == 32) {
                k_strix_q6_direct<2><<<dim3(1, n / 64), block, 0, s>>>(weights, ws.x_f16, out, m);
            } else if (m <= 64) {
                k_strix_q6_direct<4><<<dim3(1, n / 64), block, 0, s>>>(weights, ws.x_f16, out, m);
            } else {
                k_strix_q6_direct<8><<<dim3((m + 127) / 128, n / 64), block, 0, s>>>(
                    weights, ws.x_f16, out, m);
            }
        }
        return (int)cudaGetLastError();
    }
    const size_t elems = (size_t)n * k;
    const int padded = (m + 127) / 128 * 128;
    FcPrefillWs& ws = ensure_pf_ws(dev, elems, (size_t)padded * k, 0);
    if (!ws.w_f16 || !ws.x_f16) return (int)hipErrorOutOfMemory;
    k_pf_dequant_q6_k_f16<128><<<elems / 1024, dim3(32, 4), 0, s>>>(
        (const uint8_t*)w, ws.w_f16, elems / 256, k);
    k_strix_pack_x<128, 32><<<dim3(k / 1024, padded), 256, 0, s>>>(x, ws.x_f16, m, k);
    k_strix_gemm_f16<<<dim3(padded / 128, n / 128), 512, 0, s>>>(
        (const uint4*)ws.w_f16, (const uint4*)ws.x_f16, out, m, n, k);
    return (int)cudaGetLastError();
}

// One group of sixteen rows per strip, with a compact final strip.
// Keep the existing 36 B/block scratch allocation. Put all quant bytes
// first for aligned 128-bit loads, then the FP16 scale in a separate word.
static __device__ __forceinline__ int strix_block(int t, int b, int m, int nb) {
    const int start = t & ~15;
    return start * nb + b * min(16, m - start) + (t & 15);
}

static __global__ void k_strix_pack_q8(
    const float4* __restrict__ x, uint32_t* __restrict__ dst, int m, int nb
) {
    const int lane = threadIdx.x & 7;
    const int t = blockIdx.y * 4 + (threadIdx.x >> 3);
    const int b = blockIdx.x * 4 + threadIdx.y;
    float4 v = {};
    if (t < m) v = x[((size_t)t * nb + b) * 8 + lane];
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int i = 4; i; i >>= 1) a = fmaxf(a, __shfl_xor(a, i, 8));
    if (t >= m) return;

    // Match the scalar gfx1151 quantizer under -ffast-math. Factoring
    // 127 / a across the four inputs can change a tie by one integer.
    const float inv = a > 0.f ? 1.f / a : 0.f;
    const int idx = strix_block(t, b, m, nb);
    {
#pragma clang fp reassociate(off)
        dst[(size_t)idx * 8 + lane] =
            (uint8_t)__float2int_rn((v.x * 127.f) * inv) |
            ((uint32_t)(uint8_t)__float2int_rn((v.y * 127.f) * inv) << 8) |
            ((uint32_t)(uint8_t)__float2int_rn((v.z * 127.f) * inv) << 16) |
            ((uint32_t)(uint8_t)__float2int_rn((v.w * 127.f) * inv) << 24);
    }
    if (lane == 0) {
        const __half scale = __float2half(a / 127.f);
        uint16_t bits;
        __builtin_memcpy(&bits, &scale, sizeof(bits));
        dst[(size_t)m * nb * 8 + idx] = bits;
    }
}

// Each wave keeps four WMMA tiles in registers. Narrow projections
// retain the original four-way split along K and reduction order.
template<bool Split, bool Hc = false>
static __global__ void __launch_bounds__(128) k_strix_gemm_q8(
    const uint8_t* __restrict__ w, const uint32_t* __restrict__ x,
    float* __restrict__ out, int m, int n, int blocks,
    const float* __restrict__ xn = nullptr
) {
    static_assert(!(Hc && Split));
    const int nb = Hc ? 8 : blocks;
    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int r = lane & 15;
    const int side = lane >> 4;
    const uint32_t* scales = x + (size_t)m * nb * 8;
    int bm, bn;
    if constexpr (Hc) {
        // Same 32x32 tile for each residual stream. Keep gate values in
        // LDS so the gated mean needs no global [m, 4, 2048] intermediate.
        bm = blockIdx.y * 32;
        bn = blockIdx.x * 32 + wave * 2048;
    } else if constexpr (Split) {
        bm = blockIdx.y * 32;
        bn = blockIdx.x * 32;
    } else if (nb <= 16) {
        bm = (blockIdx.y * 2 + wave / 2) * 32;
        bn = (blockIdx.x * 2 + wave % 2) * 32;
    } else {
        bm = (blockIdx.x * 4 + wave) * 32;
        bn = blockIdx.y * 32;
    }
    // Non-split waves are independent. Skip complete tiles beyond a
    // partial final group before accessing either operand.
    if constexpr (!Split && !Hc) {
        if (bm >= m || bn >= n) return;
    }
    float acc[2][2][8] = {};
#pragma unroll (Hc ? 8 : 1)
    for (int b = Split ? wave : 0; b < nb; b += Split ? 4 : 1) {
        fc_i32x4 x0[2], x1[2];
        float d[2][8];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = min(m - 1, bm + i * 16 + r);
            const int idx = strix_block(row, b, m, nb);
            const auto* q = (const fc_i32x4*)(x + (size_t)8 * idx);
            x0[i] = q[0];
            x1[i] = q[1];
            const float scale = __half2float(fc_ushort_as_half((uint16_t)scales[idx]));
#pragma unroll
            for (int l = 0; l < 8; ++l) d[i][l] = __shfl(scale, 2 * l + side, 32);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = Hc ? bn + j * 16 + r : min(n - 1, bn + j * 16 + r);
            const auto* q = w + ((size_t)col * nb + b) * 34;
            const float dw = fc_load_f16_unaligned(q);
            const auto w0 = fc_wmma_load_i32x4(q + 2);
            const auto w1 = fc_wmma_load_i32x4(q + 18);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                fc_i32x8 dot = {};
                dot = fc_wmma_iu8(x0[i], w0, dot, side);
                dot = fc_wmma_iu8(x1[i], w1, dot, side);
#pragma unroll
                for (int l = 0; l < 8; ++l) acc[i][j][l] += (float)dot[l] * (dw * d[i][l]);
            }
        }
    }
    if constexpr (Hc) {
        __shared__ float gates[4][32][32];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    gates[wave][16 * i + 2 * l + side][16 * j + r] = acc[i][j][l];
                }
            }
        }
        __syncthreads();
        const int col = blockIdx.x * 32 + lane;
#pragma unroll
        for (int i = wave; i < 32; i += 4) {
            const int row = bm + i;
            if (row < m) {
                float sum = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float x = xn[((size_t)row * 4 + c) * 2048 + col];
                    sum = fmaf(x, fc_sigmoid(gates[c][i][lane]), sum);
                }
                out[(size_t)row * 2048 + col] = 0.25f * sum;
            }
        }
    } else if constexpr (Split) {
        __shared__ float part[4][2][2][16][16];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int l = 0; l < 8; ++l) part[wave][i][j][2 * l + side][r] = acc[i][j][l];
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const int y = 2 * wave + side + 8 * l;
                    const int row = bm + 16 * i + y, col = bn + 16 * j + r;
                    if (row < m && col < n) {
                        out[(size_t)row * n + col] =
                            part[0][i][j][y][r] + part[1][i][j][y][r] +
                            part[2][i][j][y][r] + part[3][i][j][y][r];
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int row = bm + i * 16 + 2 * l + side, col = bn + j * 16 + r;
                    if (row < m && col < n) out[(size_t)row * n + col] = acc[i][j][l];
                }
            }
        }
    }
}

static inline int fc_strix_q8_gemm(
    const void* w, const float* x, float* out, FcBlockQ8_1* scratch,
    int m, int n, int nb, cudaStream_t s
) {
    if (!scratch) return (int)hipErrorOutOfMemory;
    auto* packed = reinterpret_cast<uint32_t*>(scratch);
    const dim3 block(32, 4);
    k_strix_pack_q8<<<dim3(nb / 4, (m + 3) / 4), block, 0, s>>>(
        (const float4*)x, packed, m, nb);
    if (n <= 512) {
        const dim3 grid((n + 31) / 32, (m + 31) / 32);
        k_strix_gemm_q8<true><<<grid, block, 0, s>>>((const uint8_t*)w, packed, out, m, n, nb);
    } else {
        const dim3 grid = nb <= 16 ? dim3((n + 63) / 64, (m + 63) / 64)
                                   : dim3((m + 127) / 128, (n + 31) / 32);
        k_strix_gemm_q8<false><<<grid, block, 0, s>>>((const uint8_t*)w, packed, out, m, n, nb);
    }
    return (int)cudaGetLastError();
}

// Stage a full 256-column group of Q8_1 activations once for eight
// Wave32s. Each wave owns 16 output columns and two 16-row WMMA tiles.
// Consume 32-column scales in order, including the Q4_K/Q5_K minimum.
template<int Type, bool Up, bool Down = false>
static __global__ void __launch_bounds__(256) k_strix_expert_projection(
    const uint8_t* __restrict__ w, const FcBlockQ8_1* __restrict__ x,
    const int* __restrict__ count, const int* __restrict__ offset,
    const int* __restrict__ tokens, float* __restrict__ h,
    const float* __restrict__ weights = nullptr
) {
    constexpr int inter = Down ? 2048 : 512, nb = Down ? 16 : 64;
    constexpr int bytes = Type == FC_TYPE_Q4_K ? 144 : Type == FC_TYPE_Q5_K ? 176 :
                          Type == FC_TYPE_Q6_K ? 210 : 34;
    constexpr int stride = Type == FC_TYPE_Q8_0 ? bytes * nb : bytes * (nb / 8);
    const int e = blockIdx.y;
    const int rows = count[e];
    if (rows == 0) return;
    const int off = offset[e], lane = threadIdx.x, wave = threadIdx.y;
    const int r = lane & 15, side = lane >> 4;
    const int col = (blockIdx.x * 8 + wave) * 16 + r;
    w += ((size_t)e * inter + col) * stride;
    // Adjacent chunks now start four LDS banks apart in both arrays.
    // Keep the 16-byte halves together across chunks so each wave can
    // fetch the same operand from all eight scales without a 1 KiB stride.
    __shared__ fc_i32x4 qx[2][8][33];
    __shared__ float2 scale[8][34];
    const int local = wave * 4 + (lane >> 3);
    const int chunk = lane & 7;
    for (int start = 0; start < rows; start += 32) {
        // Pad the final tile with a valid row. Never read a masked CSR entry.
        const int row_in = off + min(rows - 1, start + local);
        const int t = Down ? row_in : tokens[row_in];
        float acc[2][8] = {};
#pragma unroll 1
        for (int b = 0; b < nb / 8; ++b) {
            const auto* block = w + b * bytes;
            float2 dm;
            if constexpr (Type == FC_TYPE_Q4_K || Type == FC_TYPE_Q5_K) {
                dm = __half22float2(*(const __half2*)block);
            }
            const auto* p = x + (size_t)t * nb + 8 * b + chunk;
            const auto* qs = (const uint8_t*)p->qs;
            qx[0][chunk][local] = fc_wmma_load_i32x4(qs);
            qx[1][chunk][local] = fc_wmma_load_i32x4(qs + 16);
            scale[chunk][local] = __half22float2(p->ds);
            __syncthreads();
#pragma unroll (Type == FC_TYPE_Q6_K ? 4 : 8)
            for (int j = 0; j < 8; ++j) {
                if constexpr (Type == FC_TYPE_Q6_K) {
                    // A Q6_K scale applies to 16 entries. Accumulate the
                    // two halves separately in the original WMMA order.
                    const float global = fc_load_f16_unaligned(block + 208);
                    const auto* scales = (const int8_t*)(block + 192);
#pragma unroll
                    for (int half_block = 0; half_block < 2; ++half_block) {
                        const int shift = (j & 2) * 2;
                        const int hshift = 2 * (j & 3);
                        const auto* low = block + (j >> 2) * 64 + (j & 1) * 32 + half_block * 16;
                        const auto* high = block + 128 + (j >> 2) * 32 + half_block * 16;
                        fc_i32x4 q;
#pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            const uint32_t l = fc_load_i32_from_u16(low + 4 * v);
                            const uint32_t u = fc_load_i32_from_u16(high + 4 * v);
                            q[v] = fc_q6_to_s8x4(((l >> shift) & 0x0f0f0f0fu) |
                                                 (((u >> hshift) & 0x03030303u) << 4));
                        }
                        const float d = global * (float)scales[2 * j + half_block];
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const auto dot = fc_wmma_iu8(qx[half_block][j][16 * i + r], q, {}, side);
#pragma unroll
                            for (int k = 0; k < 8; ++k) {
#pragma clang fp reassociate(off)
                                const float sx = scale[j][16 * i + 2 * k + side].x;
                                acc[i][k] = fmaf((float)dot[k] * d, sx, acc[i][k]);
                            }
                        }
                    }
                    continue;
                }
                fc_i32x4 lo, hi;
                float d, m;
                if constexpr (Type == FC_TYPE_Q8_0) {
                    const auto* q = w + (b * 8 + j) * 34;
                    lo = fc_wmma_load_i32x4(q + 2);
                    hi = fc_wmma_load_i32x4(q + 18);
                    d = fc_load_f16_unaligned(q);
                } else {
                    uint8_t ds, ms;
                    fc_get_scale_min_k4(j, block + 4, ds, ms);
                    d = dm.x * ds;
                    m = dm.y * ms;
                    constexpr int data = Type == FC_TYPE_Q4_K ? 16 : 48;
                    const auto* q = (const fc_i32x4*)(block + data + (j >> 1) * 32);
                    const int shift = (j & 1) * 4;
                    lo = (q[0] >> shift) & 0x0f0f0f0f;
                    hi = (q[1] >> shift) & 0x0f0f0f0f;
                    if constexpr (Type == FC_TYPE_Q5_K) {
                        const auto* high = (const fc_i32x4*)(block + 16);
                        lo |= ((high[0] >> j) & 0x01010101) << 4;
                        hi |= ((high[1] >> j) & 0x01010101) << 4;
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    fc_i32x8 dot = {};
                    dot = fc_wmma_iu8(qx[0][j][16 * i + r], lo, dot, side);
                    dot = fc_wmma_iu8(qx[1][j][16 * i + r], hi, dot, side);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float2 s = scale[j][16 * i + 2 * k + side];
                        if constexpr (Type == FC_TYPE_Q8_0) acc[i][k] += (float)dot[k] * (d * s.x);
                        else acc[i][k] += (float)dot[k] * (d * s.x) - m * s.y;
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int row = start + 16 * i + 2 * k + side;
                if (row < rows) {
                    auto* dst = h + (size_t)(off + row) * inter + col;
                    if constexpr (Down) *dst = weights[off + row] * acc[i][k];
                    else if constexpr (Up) *dst *= acc[i][k];
                    else *dst = fc_silu(acc[i][k]);
                }
            }
        }
    }
}

template<int Type>
static void fc_strix_expert_pair(
    const void* gate, const void* up, const FcPrefillWs& ws, cudaStream_t stream
) {
    const dim3 grid(4, 512), block(32, 8);
    k_strix_expert_projection<Type, false><<<grid, block, 0, stream>>>(
        (const uint8_t*)gate, ws.qx_pf, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted);
    k_strix_expert_projection<Type, true><<<grid, block, 0, stream>>>(
        (const uint8_t*)up, ws.qx_pf, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted);
}

template<int Type>
static void fc_strix_down(const void* weights, const FcPrefillWs& ws, cudaStream_t stream) {
    k_strix_expert_projection<Type, false, true><<<dim3(16, 512), dim3(32, 8), 0, stream>>>(
        (const uint8_t*)weights, ws.qh_sorted, ws.exp_cnt, ws.exp_off, nullptr,
        ws.tmp_f32, ws.sorted_wt);
}

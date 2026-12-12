#pragma once

// Reuse each decoded Q8 row across the eight query heads. Keep the
// per-32 key scale outside the dot product, matching the gfx1151 build
// of the shared implementation. Load the next pair during this tile.
static __device__ __forceinline__ void fc_strix_qsa_tiles(
    const float* query, const FcKvRowQ8* keys, const FcKvRowQ8* values,
    const int32_t* selected, int begin, int end, int pos, int n_kv, int kh,
    FcKvSpillArg sp, bool valid_h, float* acc, float& m_max, float& l_sum
) {
    const int lane = threadIdx.x, wave = threadIdx.y;
    __shared__ float4 k0[8][32], k1[8][32], v0[8][32], v1[8][32];
    __shared__ float scale[8][8];
    __shared__ int valid[8];

    uint2 kq{}, vq{};
    float kd = 0, vd = 0;
    bool ok = false;
    auto load = [&](int sb) {
        const int b = sb + (wave >> 2);
        const int block = b < end ? selected[b] : -1;
        const int t = block * 4 + (wave & 3);
        ok = t >= 0 && t <= pos;
        if (ok) {
            const auto* k = fc_kv_row_const(keys, (const FcKvRowQ8*)sp.k_spill,
                                             sp.vram_ctx, t, n_kv, kh, 1);
            const auto* v = fc_kv_row_const(values, (const FcKvRowQ8*)sp.v_spill,
                                             sp.vram_ctx, t, n_kv, kh, 1);
            kq = ((const uint2*)k->q)[lane];
            vq = ((const uint2*)v->q)[lane];
            kd = __half2float(k->d[lane >> 2]);
            vd = __half2float(v->d[lane >> 2]);
        }
    };
    load(begin);
    for (int sb = begin; sb < end; sb += 2) {
        if (!lane) valid[wave] = ok;
        if (!(lane & 3)) scale[wave][lane >> 2] = kd;
        float key[8], val[8];
        fc_unpack_i8x4(kq.x, 1.f, key);
        fc_unpack_i8x4(kq.y, 1.f, key + 4);
        fc_unpack_i8x4(vq.x, vd, val);
        fc_unpack_i8x4(vq.y, vd, val + 4);
        __builtin_memcpy(&k0[wave][lane], key, 16);
        __builtin_memcpy(&k1[wave][lane], key + 4, 16);
        __builtin_memcpy(&v0[wave][lane], val, 16);
        __builtin_memcpy(&v1[wave][lane], val + 4, 16);
        __syncthreads();
        load(sb + 2);
        if (valid_h) {
#pragma unroll
            for (int base = 0; base < 8; base += 2) {
                // Evaluate two independent reductions before the dependent
                // softmax steps. Do not reorder either accumulation.
                float logits[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int r = base + i;
                    __builtin_memcpy(key, &k0[r][lane], 16);
                    __builtin_memcpy(key + 4, &k1[r][lane], 16);
                    // Pin the existing multiply-add order under -ffast-math.
                    float dot;
                    {
#pragma clang fp reassociate(off)
                        dot = key[6] * query[6];
                        dot = fmaf(key[7], query[7], dot);
                        dot = fmaf(key[5], query[5], dot);
                        dot = fmaf(key[4], query[4], dot);
                        dot = fmaf(key[3], query[3], dot);
                        dot = fmaf(key[2], query[2], dot);
                        dot = fmaf(key[0], query[0], dot);
                        dot = fmaf(key[1], query[1], dot);
                    }
                    logits[i] = fc_warp_sum(dot * scale[r][lane >> 2]);
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int r = base + i;
                    __builtin_memcpy(val, &v0[r][lane], 16);
                    __builtin_memcpy(val + 4, &v1[r][lane], 16);
                    const float score = valid[r] ? logits[i] : -FLT_MAX;
                    const float peak = fmaxf(m_max, score);
                    // The larger operand has unit weight. Only evaluate
                    // exp for the smaller one, masking unused keys.
                    const float decay = expf(-fabsf(m_max - score));
                    const float alpha = l_sum == 0.f ? 0.f : (m_max >= score ? 1.f : decay);
                    const float p = valid[r] ? (score >= m_max ? 1.f : decay) : 0.f;
                    l_sum = l_sum * alpha + p;
                    m_max = peak;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = fmaf(acc[j], alpha, p * val[j]);
                }
            }
        }
        __syncthreads();
    }
}

// The short, incomplete suffix has its own accumulation order in the
// original device code. Explicit FMAs keep that order after tiling.
static __device__ __forceinline__ float fc_strix_tail_dot(const float* q, const float* k) {
#pragma clang fp reassociate(off)
    float dot = q[6] * k[6];
    dot = fmaf(q[4], k[4], dot);
    dot = fmaf(q[5], k[5], dot);
    dot = fmaf(q[3], k[3], dot);
    dot = fmaf(q[7], k[7], dot);
    dot = fmaf(q[0], k[0], dot);
    dot = fmaf(q[2], k[2], dot);
    return fmaf(q[1], k[1], dot);
}

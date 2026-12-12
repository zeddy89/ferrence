// TP2 tree metadata: [position, 8 path masks, 8 leaf descriptors, 8 KV maps].
// Bit i in a path selects physical row i. Parents precede their children.
// A leaf descriptor also records the rows that this leaf owns in bits 8..15.
// No convolution or recurrence below mutates committed history. The existing
// rollback kernels replay the selected path after the target chooses it.

static __device__ __forceinline__ int fc_tree_prior(unsigned path, int back) {
    // 'back' counts rows from the current one. Negative results address
    // pre-block history, with -1 denoting the last committed input row.
    for (int n = 0; n < back; ++n) {
        if (!path) return n - back - 1;
        path &= ~(1u << (31 - __clz(path)));
    }
    return 31 - __clz(path);
}

__global__ void k_tree_conv(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ state, float* __restrict__ out,
    const int32_t* __restrict__ meta, int dim, int stride
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const int row = blockIdx.y;
    const unsigned path = meta[row + 1];
    auto lag = [&](int n) {
        const int i = fc_tree_prior(path, n);
        return i >= 0 ? x[i * stride + c] : state[c * 3 + 3 + i];
    };
    w += c * 4;
    out[row * dim + c] = fc_silu(fc_conv4(w[0], w[1], w[2], w[3],
        lag(3), lag(2), lag(1), x[row * stride + c]));
}

__global__ void k_tree_ple(
    float* __restrict__ res, const float* __restrict__ gated,
    const float* __restrict__ normed, const __half* __restrict__ weights,
    const float* __restrict__ state, const int32_t* __restrict__ meta, int dim
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const int row = blockIdx.y;
    const unsigned path = meta[row + 1];
    auto lag = [&](int n) {
        const int i = fc_tree_prior(path, n);
        return i >= 0 ? normed[i * dim + c] : state[c * 9 + 9 + i];
    };
    const int idx = row * dim + c;
    const __half* w = weights + c * 4;
    float y = fc_conv4(__half2float(w[0]), __half2float(w[1]), __half2float(w[2]),
        __half2float(w[3]), lag(9), lag(6), lag(3), normed[idx]);
    res[idx] += gated[idx] + fc_silu(y);
}

extern "C" int fc_tree_ple(
    float* res, const float* gated, const float* normed, const void* weights,
    const float* state, const int32_t* meta, int m, int dim, void* stream
) {
    k_tree_ple<<<dim3((dim+255)/256, m), 256, 0, (cudaStream_t)stream>>>(
        res, gated, normed, (const __half*)weights, state, meta, dim);
    return (int)cudaGetLastError();
}

extern "C" int fc_tree_conv(
    const float* x, const float* w, const float* state, float* out,
    const int32_t* meta, int m, int dim, int stride, int nk, float eps, void* stream
) {
    k_tree_conv<<<dim3((dim+255)/256, m), 256, 0, (cudaStream_t)stream>>>(
        x, w, state, out, meta, dim, stride);
    k_gdn_l2_norm_qk<<<dim3(2*nk, m), 32, 0, (cudaStream_t)stream>>>(out, dim, nk, 128, eps);
    return (int)cudaGetLastError();
}

extern "C" int fc_tree_recurrence(
    const float* qkv, const float* gate, const float* beta, const float* state,
    float* out, const int32_t* meta, int m, int nk, int nv, void* stream
) {
    k_gdn_recurrence_128_io<true><<<dim3(nv, 8, m - 1), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        qkv, gate, beta, state, nullptr, out, m, nk, nv, meta);
    return (int)cudaGetLastError();
}

extern "C" int fc_tree_attention(
    const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
    float* q, float* gate, void* kc, void* vc, void* out, const int32_t* meta,
    int m, int heads, int kv_heads, int rope_dim, float base, float eps, void* stream
) {
    const auto s = (cudaStream_t)stream;
    int dev = 0;
    cudaGetDevice(&dev);
    const auto sp = fc_kv_lookup_host(kc, vc);
    k_attn_prep_qk_store_kv_q8<true, true><<<dim3(heads + kv_heads, m), 64, 0, s>>>(
        q_full, k, v, q_norm, k_norm, q, gate, (FcKvRowQ8*)kc, (FcKvRowQ8*)vc,
        0, meta, heads, kv_heads, 256, rope_dim, base, eps, sp);
    auto launch = [&](auto size) {
        k_attn_gqa_wmma_decode_p1<decltype(size)::value, true, true, true>
            <<<dim3(kv_heads, FC_ATTN_NS_MAX + 2 * (m - 2)), dim3(32, 4), 0, s>>>(
                q, kc, vc, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
                0, meta, heads, kv_heads, sp);
    };
    switch (m) {
        case 4: launch(std::integral_constant<int,4>()); break;
        case 5: launch(std::integral_constant<int,5>()); break;
        case 6: launch(std::integral_constant<int,6>()); break;
        case 7: launch(std::integral_constant<int,7>()); break;
        case 8: launch(std::integral_constant<int,8>()); break;
        default: return (int)cudaErrorInvalidValue;
    }
    k_attn_gqa_splitk_p2<true, true><<<dim3(heads, m), 32, 0, s>>>(
        g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
        gate, out, m, 0, meta, -1, heads);
    return (int)cudaGetLastError();
}

// Match TreeRows in tp_engine.rs. All buffers have a multiple of four bytes
// per row. Only the KV tensors use absolute positions and can straddle tiers.
struct FcTreeRows {
    uint32_t* data;
    uint32_t* spill;
    int words;
    int vram_ctx;
};

__global__ void k_tree_compact(const FcTreeRows* buffers, int start, unsigned path) {
    const auto b = buffers[blockIdx.y];
    const int base = b.vram_ctx ? start : 0;
    auto at = [&](int row) {
        const int pos = base + row;
        return b.vram_ctx && pos >= b.vram_ctx
            ? b.spill + (size_t)(pos - b.vram_ctx) * b.words
            : b.data + (size_t)pos * b.words;
    };
    // Each thread owns its column through the whole gather. Since src >= dst
    // and both advance strictly, an in-place copy cannot overwrite unread data.
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < b.words; c += gridDim.x * blockDim.x) {
        int dst = 0;
        for (unsigned mask = path; mask; mask &= mask - 1) {
            int src = __ffs(mask) - 1;
            if (src != dst) at(dst)[c] = at(src)[c];
            ++dst;
        }
    }
}

extern "C" int fc_tree_compact(const void* buffers, int count, int start, unsigned path, void* stream) {
    k_tree_compact<<<dim3(4, count), 256, 0, (cudaStream_t)stream>>>(
        (const FcTreeRows*)buffers, start, path);
    return (int)cudaGetLastError();
}

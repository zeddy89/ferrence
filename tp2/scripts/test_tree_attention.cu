// Standalone, single-GPU check for tree attention. No model weights or
// inter-device synchronization. Link against the same objects as Ferrence.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "ferrence_cuda.h"

extern "C" void fc_init_attn_splitk_scratch_dev(int);
extern "C" int fc_tree_attention(
    const float*, const float*, const float*, const float*, const float*,
    float*, float*, void*, void*, void*, const int32_t*,
    int, int, int, int, float, float, void*);

static void check(int rc) {
    if (rc != 0) {
        std::fprintf(stderr, "CUDA error %d (%s)\n", rc, cudaGetErrorString((cudaError_t)rc));
        std::exit(1);
    }
}

template<class T>
struct Buffer {
    std::vector<T> host;
    T* dev = nullptr;
    explicit Buffer(size_t n): host(n) { check(cudaMalloc(&dev, n * sizeof(T))); }
    ~Buffer() { cudaFree(dev); }
    void upload() { check(cudaMemcpy(dev, host.data(), host.size()*sizeof(T), cudaMemcpyHostToDevice)); }
    void download() { check(cudaMemcpy(host.data(), dev, host.size()*sizeof(T), cudaMemcpyDeviceToHost)); }
};

int main(int argc, char** argv) {
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    check(cudaSetDevice(device));
    fc_init_attn_splitk_scratch_dev(device);
    constexpr int h = 8, kv = 1, d = 256, qdim = h*d, kdim = kv*d;
    constexpr int n = 8, bytes = h * (d / 32) * 36, cache_rows = 8192;
    constexpr int rope_dim = 64;
    constexpr float base = 10000000.f, eps = 1e-6f;
    Buffer<float> qf(n*2*qdim), k(n*kdim), v(n*kdim), norm(d), q(n*qdim), gate(n*qdim);
    Buffer<uint8_t> kc(cache_rows*kv*272), vc(cache_rows*kv*272), result(n*bytes);
    Buffer<int32_t> meta(25);
    std::mt19937 rng(721);
    std::uniform_real_distribution<float> f(-1, 1);
    for (auto buf : {&qf, &k, &v, &norm}) {
        for (auto& x : buf->host) x = f(rng);
    }
    norm.upload();
    for (auto buf : {&kc, &vc}) {
        for (int i = 0; i < cache_rows*kv; ++i) {
            auto p = &buf->host[i*272];
            for (int j = 0; j < 256; ++j) p[j] = rng() & 255;
            for (int j = 0; j < 8; ++j) {
                __half scale = __float2half(0.0078125f);
                std::memcpy(p + 256 + j*2, &scale, 2);
            }
        }
        buf->upload();
    }
    const auto q0 = qf.host, k0 = k.host, v0 = v.host;
    int checked = 0;
    for (int start : {0, 1, 23, 25, 30, 31, 32, 62, 125, 127, 2229, 2239, 2240, 2271, 4509}) {
        for (int m = 4; m <= 8; ++m) {
            for (int shape = 0; shape < 3; ++shape) {
                // A wide fork, a deep fork, and an interleaved tree.
                constexpr int parents[3][8] = {
                    {0,0,0,0,0,0,0,0}, {0,0,0,2,3,4,5,6}, {0,0,0,2,1,3,0,5}
                };
                auto& a = meta.host;
                std::fill(a.begin(), a.end(), 0);
                a[0] = start;
                a[1] = 1;
                for (int i = 1; i < m; ++i) a[1+i] = a[1+parents[shape][i]] | (1 << i);
                int seen = 0, leaf = 0;
                for (int i = m-1; i >= 0; --i) {
                    const int path = a[1+i];
                    if (!(path & ~seen)) continue;
                    a[9+leaf] = path | ((path & ~seen) << 8);
                    int depth = 0;
                    for (int j = 0; j < m; ++j) {
                        if (path & (1 << j)) a[17+leaf] |= j << (3 * depth++);
                    }
                    ++leaf;
                    seen |= path;
                }
                meta.upload();
                qf.host = q0; k.host = k0; v.host = v0;
                qf.upload(); k.upload(); v.upload();
                check(fc_tree_attention(qf.dev, k.dev, v.dev, norm.dev, norm.dev, q.dev, gate.dev,
                    kc.dev, vc.dev, result.dev, meta.dev, m, h, kv, rope_dim, base, eps, nullptr));
                result.download();
                const auto tree = result.host;
                // Replace the physical rows with exactly the selected path.
                // Other positions are masked by linear causality.
                for (int row = 0; row < m; ++row) {
                    int len = 0;
                    for (int i = 0; i <= row; ++i) {
                        if (!(a[row+1] & (1 << i))) continue;
                        std::copy_n(&q0[i*2*qdim], 2*qdim, &qf.host[len*2*qdim]);
                        std::copy_n(&k0[i*kdim], kdim, &k.host[len*kdim]);
                        std::copy_n(&v0[i*kdim], kdim, &v.host[len*kdim]);
                        ++len;
                    }
                    qf.upload(); k.upload(); v.upload();
                    const int width = std::max(len, 2);
                    check(fc_attn_prep_qk_store_kv_dpos_m_q8(qf.dev, k.dev, v.dev, norm.dev,
                        norm.dev, q.dev, gate.dev, kc.dev, vc.dev, meta.dev, width,
                        h, kv, d, rope_dim, base, eps, nullptr));
                    check(fc_attn_gqa_causal_gated_dpos_m_q8_1_kvq8(q.dev, gate.dev, kc.dev,
                        vc.dev, result.dev, meta.dev, width, h, kv, d, nullptr));
                    result.download();
                    if (std::memcmp(&tree[row*bytes], &result.host[(len-1)*bytes], bytes) != 0) {
                        std::fprintf(stderr, "Mismatch start=%d width=%d shape=%d row=%d\n",
                                     start, m, shape, row);
                        return 1;
                    }
                    ++checked;
                }
            }
        }
    }
    std::printf("GPU %d: %d tree attention rows matched linear paths exactly.\n", device, checked);
    return 0;
}

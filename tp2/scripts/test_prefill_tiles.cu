// nvcc -std=c++17 -O3 --use_fast_math -arch=sm_89 -Icuda scripts/test_prefill_tiles.cu -o test_prefill_tiles
// Run once per device. No model or inter-device synchronization required.
#include "basalt_kernels.cuh"
#include "nvfp4_prefill_tc.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { auto rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); std::exit(1); } } while (0)

template<typename T> T* allocate(size_t n) {
    T* p;
    CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
template<typename T> T* upload(const std::vector<T>& v) {
    auto p = allocate<T>(v.size());
    CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

int main(int argc, char** argv) {
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    CHECK(cudaSetDevice(device));
    constexpr int experts = 256, k = 8, inter = 256, cols = 256;
    constexpr int max_routes = 2048 * k, max_tiles = max_routes / 32 + experts;
    constexpr int rb = inter / 64 * 36, stride = cols * rb + 16;
    std::mt19937 random(19);
    std::vector<uint8_t> weights(experts * stride);
    for (auto& v : weights) v = random();
    for (int i = 0; i < experts; ++i) {
        const float scale = 0.004f;
        std::memcpy(&weights[i * stride], &scale, sizeof(scale));
        for (int j = 16; j < stride; j += 36)
            for (int l = 0; l < 4; ++l) weights[i * stride + j + l] = 20 + random() % 48;
    }
    std::vector<uint16_t> hidden(max_routes * inter);
    for (auto& v : hidden) {
        __half_raw h = __float2half_rn((int(random() % 4001) - 2000) * .001f);
        v = h.x;
    }
    std::vector<int> ids(max_routes);
    std::vector<float> mix(max_routes);
    for (auto& v : mix) v = (1 + random() % 64) / 256.f;
    auto w = upload(weights);
    auto h = upload(hidden);
    auto scales = upload(std::vector<float>(max_routes, 1.f));
    auto ew = upload(mix);
    auto tiles = allocate<PfMoeTile>(max_tiles);
    auto ntiles = allocate<int>(1);
    auto tok = allocate<int>(max_routes);
    auto slot = allocate<int>(max_routes);
    auto out = allocate<uint16_t>(max_routes * cols);
    auto gold = allocate<uint16_t>(max_routes * cols);

    for (int m : {1, 31, 32, 33, 63, 64, 65, 97, 513, 1535, 1536, 2048}) {
        const int routes = m * k;
        int counts[experts] = {};
        for (int i = 0; i < routes; ++i) {
            // Uniform runs hit exact tile boundaries. Larger requests skew
            // toward a few popular experts with a long tail of small groups.
            ids[i] = m < 128 ? i % k : int(random() % (random() % 5 ? 256 : 24));
            ++counts[ids[i]];
        }
        auto indices = upload(ids);
        k_moe_pf_build_tiles_256_m32<<<1, 256>>>(indices, tiles, ntiles, tok, slot, m);
        CHECK(cudaGetLastError());
        int n;
        CHECK(cudaMemcpy(&n, ntiles, sizeof(n), cudaMemcpyDeviceToHost));
        if (n < 1 || n > max_tiles) return 1;
        std::vector<PfMoeTile> table(n);
        CHECK(cudaMemcpy(table.data(), tiles, n * sizeof(PfMoeTile), cudaMemcpyDeviceToHost));
        int row = 0, t = 0;
        for (int e = 0; e < experts; ++e) {
            for (int i = 0; i < counts[e]; i += 32) {
                if (t >= n) return 1;
                const auto& tile = table[t++];
                int left = counts[e] - i;
                if (tile.exp_id != e || tile.tok_start != row + i ||
                    tile.tok_cnt != std::min(32, left) ||
                    tile.down_cnt != ((i & 32) ? 0 : std::min(64, left))) {
                    std::fprintf(stderr, "Invalid tile %d for expert %d, M=%d\n", t-1, e, m);
                    return 1;
                }
            }
            row += counts[e];
        }
        if (t != n || row != routes) return 1;
        const dim3 grid(cols / 128, std::min(routes, routes / 32 + experts)), block(32, 8);
        const size_t bytes = routes * cols * sizeof(uint16_t);
        // Distinct sentinels catch a missing write in either kernel.
        CHECK(cudaMemset(gold, 0xff, bytes));
        CHECK(cudaMemset(out, 0x7f, bytes));
        k_moe_pf_down_w4a16_bf16<32><<<grid, block>>>(
            w, stride, rb, h, scales, tiles, ntiles, tok, slot, ew, gold, k, cols, inter);
        CHECK(cudaGetLastError());
        k_moe_pf_down_w4a16_bf16<64><<<grid, block>>>(
            w, stride, rb, h, scales, tiles, ntiles, tok, slot, ew, out, k, cols, inter);
        CHECK(cudaGetLastError());
        std::vector<uint16_t> a(routes * cols), b(routes * cols);
        CHECK(cudaMemcpy(a.data(), gold, bytes, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(b.data(), out, bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i] || (a[i] & 0x7f80) == 0x7f80) {
                std::fprintf(stderr, "M=%d index=%zu: %04x vs %04x\n", m, i, a[i], b[i]);
                return 1;
            }
        }
        CHECK(cudaFree(indices));
    }
    CHECK(cudaFree(w)); CHECK(cudaFree(h)); CHECK(cudaFree(scales)); CHECK(cudaFree(ew));
    CHECK(cudaFree(tiles)); CHECK(cudaFree(ntiles)); CHECK(cudaFree(tok)); CHECK(cudaFree(slot));
    CHECK(cudaFree(out)); CHECK(cudaFree(gold));
    std::printf("GPU %d: 12 tile layouts and BF16 outputs matched\n", device);
}

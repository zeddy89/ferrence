// Build with nvcc -O3 --use_fast_math -std=c++17 -Icuda <arch flags> scripts/test_tp_prefill.cu
// Test independently of model loading. Buffers and streams use the real communicator.
#include "tp_p2p.cu"
#include <chrono>
#include <cstdio>
#include <vector>

#define CHECK(call) do { int e = (int)(call); if (e) { \
    std::fprintf(stderr, "%s: CUDA error %d\n", #call, e); return 1; } } while (0)

int main() {
    constexpr int n = 2048 * 512;
    FcTpComm c{};
    CHECK(fc_tp_init_comm(0, 1, 80, 16384, n, &c));
    float *buf[2];
    cudaStream_t st[2];
    std::vector<float> host(n);
    for (int r = 0; r < 2; ++r) {
        CHECK(cudaSetDevice(r));
        CHECK(cudaStreamCreateWithFlags(st+r, cudaStreamNonBlocking));
        CHECK(cudaMalloc(buf+r, n * sizeof(float)));
    }
    // Small and odd tails interleave the original kernel and pipelined path.
    // All intermediate results are exactly representable in BF16.
    for (int count : {512, 256, 511, 0, 512}) {
        for (int r = 0; r < 2; ++r) {
            CHECK(cudaSetDevice(r));
            for (int i = 0; i < n; ++i) host[i] = float(i % 32 + r);
            CHECK(cudaMemcpy(buf[r], host.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CHECK(cudaDeviceSynchronize());
        }
        constexpr int iters = 96;
        const int sizes[] = {512, 17, 255, 256, 381, 17, 512, 511};
        auto start = std::chrono::steady_clock::now();
        for (int j = 0; j < iters; ++j) {
            const int m = count ? count : sizes[j % 8];
            CHECK(fc_tp_allreduce_prefill_f32(buf[0], buf[1], m * 2048, &c, st[0], st[1]));
        }
        for (int r = 0; r < 2; ++r) {
            CHECK(cudaSetDevice(r));
            CHECK(cudaStreamSynchronize(st[r]));
        }
        double us = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() * 1e6 / iters;
        for (int r = 0; r < 2; ++r) {
            CHECK(cudaSetDevice(r));
            CHECK(cudaMemcpy(host.data(), buf[r], n * sizeof(float), cudaMemcpyDeviceToHost));
            for (int row = 0; row < 512; ++row) {
                int updates = 0;
                for (int j = 0; j < iters; ++j) updates += row < (count ? count : sizes[j % 8]);
                for (int col = 0; col < 2048; ++col) {
                    const int i = row * 2048 + col;
                    const float expected = updates ? ldexpf(float(2 * (i % 32) + 1), updates - 1) : float(i % 32 + r);
                    if (host[i] != expected) {
                        std::fprintf(stderr, "rank %d index %d expected %g got %g\n", r, i, expected, host[i]);
                        return 1;
                    }
                }
            }
        }
        std::printf("M=%d (0=mixed): %.2f us per reduction, both ranks exact\n", count, us);
    }
    for (int r = 0; r < 2; ++r) {
        CHECK(cudaSetDevice(r));
        CHECK(cudaFree(buf[r]));
        CHECK(cudaStreamDestroy(st[r]));
    }
    CHECK(fc_tp_destroy_comm(&c));
}

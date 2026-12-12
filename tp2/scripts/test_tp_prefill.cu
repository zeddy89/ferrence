// Build with nvcc -O3 --use_fast_math -std=c++17 -Icuda <arch flags> scripts/test_tp_prefill.cu
// Test independently of model loading. Buffers and streams use the real communicator.
#include "tp_p2p.cu"
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>

#define CHECK(call) do { int e = (int)(call); if (e) { \
    std::fprintf(stderr, "%s: CUDA error %d\n", #call, e); return 1; } } while (0)

int main() {
    constexpr int n = 2048 * 2048;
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
    // Each group includes an exact maximum 127, with all remaining
    // elements even. Repeated sums are representable in both wire formats.
    auto value = [](int i, int rank) {
        if ((i & 31) == 31) return 127.f;
        return float(2 * ((i & 31) - 16 + rank + (i / 32) % 5));
    };
    for (int count : {512, 256, 511, 0, 512, 1024, 2048}) {
        for (int r = 0; r < 2; ++r) {
            CHECK(cudaSetDevice(r));
            for (int i = 0; i < n; ++i) host[i] = value(i, r);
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
            for (int row = 0; row < n / 2048; ++row) {
                int updates = 0;
                for (int j = 0; j < iters; ++j) updates += row < (count ? count : sizes[j % 8]);
                for (int col = 0; col < 2048; ++col) {
                    const int i = row * 2048 + col;
                    const float expected = updates ? ldexpf(value(i, 0) + value(i, 1), updates - 1) : value(i, r);
                    if (host[i] != expected) {
                        std::fprintf(stderr, "rank %d index %d expected %g got %g\n", r, i, expected, host[i]);
                        return 1;
                    }
                }
            }
        }
        std::printf("M=%d (0=mixed): %.2f us per reduction, both ranks exact\n", count, us);
    }
    // Arbitrary signs, different per-rank scales, zeros, incomplete stripes.
    // The two rounded sums must be identical even for lossy transport.
    // Include a stripe that ends partway through a CTA and one with a
    // single extra quantization group above the pipeline threshold.
    for (int test_n : {n - 96, n - 32 * 17, 256 * 2048 + 32}) {
        std::vector<float> src[2] = {std::vector<float>(n), std::vector<float>(n)};
        std::vector<float> result[2] = {std::vector<float>(n), std::vector<float>(n)};
        for (int r = 0; r < 2; ++r) {
            CHECK(cudaSetDevice(r));
            for (int i = 0; i < n; ++i) {
                src[r][i] = (i / 32) % 7 == r ? 0.f :
                    float(((i * (301 + 19 * r) + 5) % 65537) - 32768) / (145.3f + r * 173.1f);
            }
            CHECK(cudaMemcpy(buf[r], src[r].data(), n * sizeof(float), cudaMemcpyHostToDevice));
        }
        CHECK(fc_tp_allreduce_prefill_f32(buf[0], buf[1], test_n, &c, st[0], st[1]));
        for (int r = 0; r < 2; ++r) {
            CHECK(cudaSetDevice(r));
            CHECK(cudaStreamSynchronize(st[r]));
            CHECK(cudaMemcpy(result[r].data(), buf[r], n * sizeof(float), cudaMemcpyDeviceToHost));
        }
        for (int r = 0; r < 2; ++r) {
            if (std::memcmp(result[r].data() + test_n, src[r].data() + test_n, (n - test_n) * sizeof(float))) {
                std::fprintf(stderr, "reduction changed the tail on rank %d at n=%d\n", r, test_n);
                return 1;
            }
        }
        if (std::memcmp(result[0].data(), result[1].data(), test_n * sizeof(float))) {
            std::fprintf(stderr, "rank outputs diverged\n");
            return 1;
        }
        for (int base = 0; base < test_n; base += 32) {
            float bound = 0;
            for (int r = 0; r < 2; ++r) {
                float peak = 0;
                for (int j = 0; j < 32; ++j) peak = fmaxf(peak, fabsf(src[r][base + j]));
                bound += peak / 253.f;
            }
            for (int j = 0; j < 32; ++j) {
                int i = base + j;
                if (!(fabsf(result[0][i] - (src[0][i] + src[1][i])) <= bound + 1e-5f)) {
                    std::fprintf(stderr, "reduction error exceeded bound at %d\n", i);
                    return 1;
                }
            }
        }
    }
    std::printf("Identical rank results within quantization bound\n");
    for (int r = 0; r < 2; ++r) {
        CHECK(cudaSetDevice(r));
        CHECK(cudaFree(buf[r]));
        CHECK(cudaStreamDestroy(st[r]));
    }
    CHECK(fc_tp_destroy_comm(&c));
}

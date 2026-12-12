// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_80 -Icuda scripts/test_cuda_prefill_order.cu -lcublas -o /tmp/test_cuda_prefill_order
// Run /tmp/test_cuda_prefill_order on one SM80+ GPU. No model files required.
#include "prefill_blas_impl.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); std::exit(1); } } while (0)

template<class T> struct Device {
    T* ptr;
    explicit Device(size_t count) { CHECK(cudaMalloc(&ptr, count * sizeof(T))); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { CHECK(cudaFree(ptr)); }
    void upload(const std::vector<T>& data, cudaStream_t stream) {
        CHECK(cudaMemcpyAsync(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
};

struct Q8Block {
    __half scale;
    int8_t values[32];
};
static_assert(sizeof(Q8Block) == 34);

int main() {
    constexpr int experts = 13, routes = 8, width = 2048, inter = 512, hc = 4;
    constexpr int blocks = experts * width * inter / 32;
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::mt19937 rng(5);
    Device<Q8Block> gate(blocks), up(blocks), down(blocks);
    for (auto matrix : {&gate, &up, &down}) {
        std::vector<Q8Block> data(blocks);
        for (auto& block : data) {
            block.scale = __float2half_rn(1.f / 2048);
            for (auto& q : block.values) q = int(rng() % 255) - 127;
        }
        matrix->upload(data, stream);
        CHECK(cudaStreamSynchronize(stream));
    }

    // The issue uses 128+128+128+61. Grow the workspace, then reuse it.
    for (int m : {128, 61, 257, 16}) {
        const int size = m * width;
        const size_t bytes = size * sizeof(float);
        std::vector<float> input(size), weights(m * routes);
        std::vector<int32_t> ids(m * routes);
        for (auto& v : input) v = (int(rng() % 2049) - 1024) / 1024.f;
        // Three experts see every token. Rotate their ranks and give the
        // last expert a short tail to exercise partial and multi-tile groups.
        for (int t = 0; t < m; ++t) {
            for (int r = 0; r < routes; ++r) {
                const int i = t * routes + r;
                const int j = (r + 3 * t) % routes;
                ids[i] = j < 3 ? j : 3 + (j - 3 + 5 * t) % 9;
                if (j == 7 && t % 23 == 0) ids[i] = 12;
                weights[i] = float(8 - r + t % 3) / (36 + 8 * (t % 3));
            }
        }

        Device<int32_t> expert(ids.size());
        Device<float> x(size), weight(weights.size()), out(size), residual(size * hc);
        Device<float> shared(size), shared_gate(width), inject(m * hc);
        x.upload(input, stream);
        expert.upload(ids, stream);
        CHECK(cudaMemsetAsync(shared.ptr, 0, bytes, stream));
        CHECK(cudaMemsetAsync(shared_gate.ptr, 0, width * sizeof(float), stream));
        CHECK(cudaMemsetAsync(inject.ptr, 0, m * hc * sizeof(float), stream));

        std::vector<float> result(size);
        auto run = [&](const std::vector<float>& mix) {
            weight.upload(mix, stream);
            CHECK(cudaMemsetAsync(out.ptr, 0xff, bytes, stream));
            CHECK(cudaMemsetAsync(residual.ptr, 0, bytes * hc, stream));
            const int rc = fc_moe_prefill_fused(
                gate.ptr, FC_TYPE_Q8_0, up.ptr, FC_TYPE_Q8_0, down.ptr, FC_TYPE_Q8_0,
                x.ptr, expert.ptr, weight.ptr, shared.ptr, shared_gate.ptr, out.ptr,
                residual.ptr, inject.ptr, nullptr, nullptr, m, routes, width, inter, width, hc, 1e-6f, stream);
            if (rc) {
                std::fprintf(stderr, "fc_moe_prefill_fused failed at M=%d, code %d\n", m, rc);
                std::exit(1);
            }
            // Zero shared expert and initial residual, 2 * sigmoid(0) = 1.
            // Read back the first residual channel for each token.
            const size_t row = width * sizeof(float);
            CHECK(cudaMemcpy2DAsync(result.data(), row, residual.ptr, hc * row, row, m,
                                    cudaMemcpyDeviceToHost, stream));
            CHECK(cudaStreamSynchronize(stream));
        };

        // Isolate each weighted contribution while preserving the full CSR.
        // One nonzero term per token removes any dependence on atomic order.
        std::vector<int32_t> hot_ids = ids;
        for (int i = 0; i < m * routes; ++i) {
            if (i < routes || i % 3 == 0) hot_ids[i] = -1;
        }
        std::vector<float> expected(size), expected_hot(size), masked(weights.size());
        for (int slot = 0; slot < routes; ++slot) {
            std::fill(masked.begin(), masked.end(), 0.f);
            for (int i = slot; i < m * routes; i += routes) masked[i] = weights[i];
            run(masked);
            for (int t = 0; t < m; ++t) {
                bool nonzero = false;
                for (int i = t * width; i < (t + 1) * width; ++i) {
                    if (!std::isfinite(result[i])) {
                        std::fprintf(stderr, "M=%d rank=%d index=%d is nonfinite\n", m, slot, i);
                        return 1;
                    }
                    nonzero |= result[i] != 0.f;
                    expected[i] += result[i];
                    if (hot_ids[t * routes + slot] >= 0) expected_hot[i] += result[i];
                }
                if (!nonzero) {
                    std::fprintf(stderr, "M=%d rank=%d token=%d has no contribution\n", m, slot, t);
                    return 1;
                }
            }
        }
        for (int trial = 0; trial < 8; ++trial) {
            run(weights);
            for (int i = 0; i < size; ++i) {
                if (std::memcmp(&expected[i], &result[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "M=%d trial=%d token=%d column=%d expected %a, got %a\n",
                                 m, trial, i / width, i % width, expected[i], result[i]);
                    return 1;
                }
            }
        }
        // The hybrid entry point shares the projection. A cold route must
        // never contribute a stale value, even when every route is cold.
        // Also exercise a masked first call on a freshly allocated workspace.
        if (m == 61) CHECK(static_cast<cudaError_t>(fc_release_prefill_scratch(0)));
        expert.upload(hot_ids, stream);
        CHECK(cudaMemsetAsync(out.ptr, 0xff, bytes, stream));
        CHECK(static_cast<cudaError_t>(fc_moe_prefill_hot_only(
            gate.ptr, FC_TYPE_Q8_0, up.ptr, FC_TYPE_Q8_0, down.ptr, FC_TYPE_Q8_0,
            x.ptr, nullptr, expert.ptr, weight.ptr, out.ptr, m, routes, width, inter, width, stream)));
        CHECK(cudaMemcpyAsync(result.data(), out.ptr, bytes, cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));
        if (std::memcmp(result.data(), expected_hot.data(), bytes) != 0) {
            std::fprintf(stderr, "M=%d masked hot contributions differ\n", m);
            return 1;
        }
        std::printf("M=%d: eight CUDA Q8_0 runs and masked routes matched the FP32 reference bit for bit\n", m);
    }
    CHECK(cudaStreamDestroy(stream));
    CHECK(static_cast<cudaError_t>(fc_release_prefill_scratch(0)));
}

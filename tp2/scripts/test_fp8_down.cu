// nvcc -std=c++17 -O3 --use_fast_math -arch=sm_89 -Icuda scripts/test_fp8_down.cu -o test_fp8_down
// Each weight row selects one activation per split. This isolates the BF16
// outlier guard, E4M3 packing, tensor-core lanes and row scale from rounding
// differences in a dense dot product. Run once on each GPU with its ordinal.
#include "basalt_kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { auto e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); std::exit(1); } } while (0)

template <class T> static T* upload(const std::vector<T>& host) {
    T* ptr;
    CHECK(cudaMalloc(&ptr, host.size() * sizeof(T)));
    CHECK(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

static void test(int N, int K) {
    const int splits = K / 512, stride = K + 16;
    std::mt19937 gen(256);
    std::vector<__nv_bfloat16> x(8 * K);
    std::vector<uint8_t> w(N * stride);
    std::vector<float> expected(8 * N), actual(8 * N);
    for (int r = 0; r < N; ++r) {
        for (int s = 0; s < splits; ++s)
            w[r * stride + s * 512 + (r + s * 97) % 512] = 0x38; // E4M3 +1
        const __nv_bfloat16 scale = (r & 1) ? 0.5f : 2.f;
        std::memcpy(w.data() + r * stride + K, &scale, 2);
    }
    for (int m = 0; m < 8; ++m) {
        for (int s = 0; s < splits; ++s) {
            auto* src = x.data() + m * K + s * 512;
            for (int j = 0; j < 512; ++j)
                src[j] = float(int(gen() % 4097) - 2048) / 32.f;
            const float maxima[] = {64.f, 400.f, 800.f, 1600.f};
            float peak = maxima[(m + s) % 4];
            src[(m * 73 + s * 17) % 512] = -peak;
            const float scale = std::max(1.f, peak / 400.f);
            for (int r = 0; r < N; ++r) {
                float v = float(src[(r + s * 97) % 512]) / scale;
                expected[m * N + r] += float(__nv_fp8_e4m3(v)) * scale;
            }
        }
        for (int r = 0; r < N; ++r)
            expected[m * N + r] *= (r & 1) ? 0.5f : 2.f;
    }
    auto* dx = upload(x);
    auto* dw = upload(w);
    auto* dy = upload(actual);
    float* scratch;
    CHECK(cudaMalloc(&scratch, (splits * 8) * N * sizeof(float)));
    for (int M = 2; M <= 8; ++M) {
        CHECK(cudaMemset(dy, 0xff, M * N * sizeof(float)));
        CHECK(cudaMemset(scratch, 0xff, (splits * 8) * N * sizeof(float)));
        k_gemm_row_fp8_tc_m8_bf16_sk16<<<dim3(N / 16, splits), dim3(32, 4)>>>(
            dw, stride, dx, scratch, M, N, K);
        k_gemm_row_fp8_tc_m8_reduce<false><<<dim3((N + 63) / 64, M), 64>>>(
            scratch, dw, stride, dy, M, N, K, splits, 1.f);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(actual.data(), dy, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < M * N; ++i) {
            if (actual[i] != expected[i]) {
                std::fprintf(stderr, "M%d N%d K%d [%d] %.8g != %.8g\n",
                             M, N, K, i, actual[i], expected[i]);
                std::exit(1);
            }
        }
    }
    CHECK(cudaFree(scratch));
    CHECK(cudaFree(dy));
    CHECK(cudaFree(dw));
    CHECK(cudaFree(dx));
}

int main(int argc, char** argv) {
    CHECK(cudaSetDevice(argc > 1 ? std::atoi(argv[1]) : 0));
    test(16, 512);
    test(144, 3584);
    test(256, 8192);
    test(512, 8192);
    std::puts("Passed 28 FP8 projection cases");
}

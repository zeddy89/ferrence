// Device equivalence tests for the native gfx1151 prefill path. Compile as
// a standalone translation unit to exercise both kernels with identical inputs.
#include "hip/prefill_blas.hip"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(int rc) {
    if (rc) {
        std::fprintf(stderr, "HIP error %d\n", rc);
        std::exit(1);
    }
}

template<class T>
static T* allocate(size_t n) {
    T* data = nullptr;
    check(hipMalloc(&data, n * sizeof(T)));
    return data;
}

template<class F>
static float time_ms(F fn) {
    hipEvent_t begin, end;
    check(hipEventCreate(&begin));
    check(hipEventCreate(&end));
    fn();
    check(hipDeviceSynchronize());
    float times[11];
    for (auto& ms : times) {
        check(hipEventRecord(begin));
        fn();
        check(hipEventRecord(end));
        check(hipEventSynchronize(end));
        check(hipEventElapsedTime(&ms, begin, end));
    }
    check(hipEventDestroy(begin));
    check(hipEventDestroy(end));
    std::sort(times, times + 11);
    return times[5];
}

static void test(int m, int n, int k, int type) {
    const size_t bytes = (size_t)n * (k / 256) * 210;
    std::mt19937 rng(131);
    std::vector<uint8_t> weights(bytes);
    for (auto& byte : weights) byte = (uint8_t)rng();
    std::vector<float> input((size_t)m * k);
    for (auto& v : input) v = (int(rng() & 65535) - 32768) * 1e-5f;
    // Include all-zero activation groups and values exactly halfway to a half.
    std::fill_n(input.begin(), 32, 0.f);
    input.back() = 1.00048828125f;
    for (size_t b = 0; b < bytes; b += 210) {
        weights[b + 209] = 0x08 + (rng() & 3);
    }

    auto* w = allocate<uint8_t>(bytes);
    auto* x = allocate<float>(input.size());
    auto* y = allocate<float>((size_t)m * n + 128);
    check(hipMemcpy(w, weights.data(), bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(x, input.data(), input.size() * 4, hipMemcpyHostToDevice));
    check(hipMemset(y, 0x51, ((size_t)m * n + 128) * 4));

    auto reference = [&]() {
        auto& ws = ensure_pf_ws(0, (size_t)n * k, (size_t)m * k, 0);
        k_pf_dequant_q6_k_f16<<<n * k / 1024, dim3(32, 4)>>>(w, ws.w_f16, n * k / 256);
        k_pf_f32_to_f16<<<m * k / 1024, 256>>>(x, ws.x_f16, m * k);
        k_hip_wmma_dense_f16_64x64<<<dim3((m + 63) / 64, n / 64), dim3(32, 4)>>>(
            ws.w_f16, ws.x_f16, y, m, n, k);
    };
    auto candidate = [&]() { check(fc_blas_gemm(w, type, x, y, m, n, k, nullptr)); };
    std::vector<uint32_t> ref((size_t)m * n + 128), got(ref.size());
    const float old_ms = time_ms(reference);
    check(hipMemcpy(ref.data(), y, ref.size() * 4, hipMemcpyDeviceToHost));
    check(hipMemset(y, 0x51, got.size() * 4));
    const float new_ms = time_ms(candidate);
    check(hipMemcpy(got.data(), y, got.size() * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < ref.size(); ++i) {
        const bool tail = i >= (size_t)m * n;
        if (ref[i] != got[i] || (tail && got[i] != 0x51515151u) ||
            (!tail && ((got[i] & 0x7f800000u) == 0x7f800000u || got[i] == 0x51515151u))) {
            std::fprintf(stderr, "type=%d M=%d N=%d K=%d offset=%zu want=%08x got=%08x\n",
                         type, m, n, k, i, ref[i], got[i]);
            std::exit(1);
        }
    }
    std::printf("type=%d M=%d N=%d K=%d reference_ms=%.5f candidate_ms=%.5f\n",
                type, m, n, k, old_ms, new_ms);
    check(hipFree(w));
    check(hipFree(x));
    check(hipFree(y));
}

int main() {
    for (int m : {32, 89, 127, 128, 129, 512, 1024, 1536}) {
        test(m, 12288, 2048, FC_TYPE_Q6_K);
    }
    std::puts("All prefill outputs matched bitwise");
}

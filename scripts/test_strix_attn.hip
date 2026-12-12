// Compare the graph-compatible dense/sparse dispatcher (including the M=16
// copy verifier), eager prefill and tiered KV reads with scalar FP64 softmax.
#include "ferrence_cuda.h"
#include "hip/quant_common.cuh"
#include "attn_flash.cuh"
#include "qsa_ops.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static void check(int rc) {
    if (rc) {
        std::fprintf(stderr, "HIP error %d\n", rc);
        std::exit(1);
    }
}

template<typename T>
static T* upload(const std::vector<T>& x) {
    T* p;
    check(hipMalloc(&p, x.size() * sizeof(T)));
    check(hipMemcpy(p, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

template<bool Q8>
static void test(int m, int start, int topk, int spill, int heads = 16) {
    constexpr int kv = 2, d = 256;
    const int n = start + m;
    const bool sparse = n / 4 > topk;
    std::mt19937 rng(867 + n);
    // Exactly representable Q/16 isolates summation error from HIP's packed Q.
    auto fill = [&rng](std::vector<float>& x) {
        for (auto& v : x) v = (int(rng() % 255) - 127) / 128.f;
    };
    std::vector<float> q(m * heads * d), gate(q.size()), out(q.size() + d, 12345.f);
    fill(q);
    fill(gate);
    auto* dq = upload(q);
    auto* dg = upload(gate);
    auto* result = upload(out);
    auto* pos = upload(std::vector<int>{start});
    std::vector<float> k(n * kv * d), v(k.size());
    auto pack = [&](std::vector<float>& a) -> void* {
        if constexpr (Q8) {
            std::vector<FcKvRowQ8> data(n * kv);
            for (int r = 0; r < n * kv; ++r) {
                for (auto& s : data[r].d) s = __float2half((rng() % 12 + 1) * 0.001f);
                for (int i = 0; i < d; ++i) {
                    data[r].q[i] = int8_t(rng());
                    a[r * d + i] = data[r].q[i] * __half2float(data[r].d[i / 32]);
                }
            }
            return upload(data);
        } else {
            fill(a);
            std::vector<__half> data(a.begin(), a.end());
            return upload(data);
        }
    };
    void* dk = pack(k);
    void* dv = pack(v);
    void* tail[2] = {};
    if (spill > 0) {
        const size_t bytes = kv * (Q8 ? sizeof(FcKvRowQ8) : d * sizeof(__half));
        const void* base[] = {dk, dv};
        for (int i = 0; i < 2; ++i) {
            auto* p = (uint8_t*)base[i] + spill * bytes;
            check(hipMalloc(&tail[i], (n - spill) * bytes));
            check(hipMemcpy(tail[i], p, (n - spill) * bytes, hipMemcpyDeviceToDevice));
            check(hipMemset(p, 0, (n - spill) * bytes));
        }
        check(fc_kv_spill_register(0, base, tail, 2, spill));
    }

    std::vector<int> sel(m * topk, -1);
    std::vector<std::vector<int>> visible(m);
    for (int t = 0; t < m; ++t) {
        const int count = start + t + 1;
        std::vector<int> order(count / 4);
        std::iota(order.begin(), order.end(), 0);
        if (int(order.size()) > topk) {
            std::shuffle(order.begin(), order.end(), rng);
            order.resize(topk);
            std::sort(order.begin(), order.end());
        }
        std::copy(order.begin(), order.end(), sel.begin() + t * topk);
        for (int b : order) {
            for (int j = 0; j < 4; ++j) visible[t].push_back(4 * b + j);
        }
        for (int j = count & ~3; j < count; ++j) visible[t].push_back(j);
    }
    auto* ds = upload(sel);
    if (m <= 16) {
        check(fc_launch_attn_qsa_dpos<Q8, false>(
            dq, dg, dk, dv, ds, result, m, pos, heads, kv, topk, nullptr));
    } else {
        check(fc_launch_attn_qsa_host<Q8, false>(
            dq, dg, dk, dv, ds, result, m, start, heads, kv, topk, nullptr));
    }
    check(hipMemcpy(out.data(), result, out.size() * sizeof(float), hipMemcpyDeviceToHost));
    double peak = 0;
    for (int t = 0; t < m; ++t) {
        for (int h = 0; h < heads; ++h) {
            const int base = (t * heads + h) * d;
            const int kh = h / (heads / kv);
            double sum = 0, values[d] = {};
            for (int j : visible[t]) {
                const int row = (j * kv + kh) * d;
                double score = 0;
                for (int i = 0; i < d; ++i) score += double(q[base + i]) * k[row + i];
                const double prob = std::exp(score / 16.);
                sum += prob;
                for (int i = 0; i < d; ++i) values[i] += prob * v[row + i];
            }
            for (int i = 0; i < d; ++i) {
                const double ref = values[i] / sum / (1. + std::exp(-double(gate[base + i])));
                uint32_t bits;
                std::memcpy(&bits, &out[base + i], sizeof(bits));
                const double diff = std::abs(ref - out[base + i]);
                if ((bits & 0x7f800000U) == 0x7f800000U || diff > 1e-5) {
                    std::fprintf(stderr, "Q8=%d M=%d pos=%d row=%d h=%d i=%d want=%.7g got=%.7g\n",
                                 int(Q8), m, start, t, h, i, ref, out[base + i]);
                    std::exit(1);
                }
                peak = std::max(peak, diff);
            }
        }
    }
    for (size_t i = q.size(); i < out.size(); ++i) {
        if (out[i] != 12345.f) std::exit(1);
    }
    std::printf("Q8=%d M=%d start=%d sparse=%d spill=%d peak=%.6g\n",
                int(Q8), m, start, int(sparse), spill, peak);
    check(fc_kv_spill_register(0, nullptr, nullptr, 0, 0));
    for (auto* p : tail) if (p) check(hipFree(p));
    for (auto* p : {dk, dv}) check(hipFree(p));
    for (auto* p : {dq, dg, result}) check(hipFree(p));
    for (auto* p : {ds, pos}) check(hipFree(p));
}

// Check the FP32 scores before selection as well as the final block IDs.
// Four unequal query heads expose a change in any of the reduction trees.
template<int Rows, int Waves>
static void scores_exact(int m, int start, int q0) {
    const int stride = (start + m) / 4 + 5;
    std::mt19937 rng(718 + start + m);
    auto bf16 = [&rng]() { return uint16_t((rng() & 0x8000) | (0x3bd0 + rng() % 1460)); };
    std::vector<uint16_t> q((m + q0) * 512), k(stride * 128);
    std::generate(q.begin(), q.end(), bf16);
    std::generate(k.begin(), k.end(), bf16);
    auto dq = upload(q);
    auto dk = upload(k);
    std::vector<float> expected((m + 1) * stride, -123.f), actual = expected;
    auto ref = upload(expected);
    auto got = upload(actual);
    for (int t = 0; t < m; t += 16) {
        k_qsa_score_blocks<false><<<128, 256>>>(
            dq, dk, ref + size_t(t) * stride, m + q0, q0 + t, std::min(16, m - t),
            start - q0, nullptr, stride, 512);
    }
    k_strix_qsa_scores<Rows, Waves><<<dim3(128, (m + Rows - 1) / Rows), dim3(32, Waves)>>>(
        dq, dk, got, q0, m, start - q0, nullptr, stride, 512);
    check(hipGetLastError());
    check(hipMemcpy(expected.data(), ref, expected.size() * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(actual.data(), got, actual.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (expected != actual) {
        std::fprintf(stderr, "QSA score differed at start=%d m=%d q0=%d\n", start, m, q0);
        std::exit(1);
    }
    for (auto p : {dq, dk}) check(hipFree(p));
    for (auto p : {ref, got}) check(hipFree(p));
}

int main() {
    scores_exact<2, 4>(1, 32765, 0);
    scores_exact<2, 4>(2, 65531, 0);
    scores_exact<4, 4>(3, 196604, 0);
    scores_exact<8, 1>(7, 196604, 0);
    scores_exact<8, 1>(16, 262141, 0);
    scores_exact<8, 1>(129, 32768, 193);
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 16}) {
        test<true>(m, 0, 512, 0);
        test<true>(m, 126, 512, 61, 10);
        test<false>(m, 254, 512, 133);
    }
    for (int p : {7, 13, 117, 127, 241, 512, 2035, 2036, 2049}) {
        test<true>(16, p, 512, 0);
        test<false>(16, p, 512, p);
    }
    for (int m : {1, 8, 16, 33}) {
        test<true>(m, 2049, 512, 1011);
        test<true>(m, 4101, 512, 0);
        test<false>(m, 147, 31, 128);
    }
    std::puts("Dense and sparse attention passed");
}

// Independent CPU reference for the complete DFlash2 top-16 path.
// Zero selector weights make the greedy walk choose the first candidate.
#include "ferrence_cuda.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
static T* zeros(size_t count) {
    T* ptr;
    check(hipMalloc(&ptr, count * sizeof(T)));
    check(hipMemset(ptr, 0, count * sizeof(T)));
    return ptr;
}

int main() {
    constexpr int rows = 7, rank = 256, k = 16, max_vocab = 262145;
    auto* logits = zeros<float>(max_vocab * rows);
    auto* weights = zeros<uint8_t>(max_vocab * (rank / 32) * 34);
    auto* gate = zeros<float>(rows * rank);
    auto* meta = zeros<int>(3);
    auto* parts = zeros<int>(rows * 512);
    auto* scores = zeros<float>(rows * 512);
    auto* ids = zeros<int>(rows * k);
    auto* values = zeros<float>(rows * k);
    auto* draft = zeros<int>(2 * rows);
    std::mt19937 rng(71);
    for (int n : {16, 511, 512, 513, 65536, 98303, 98304, 131072, 131073, 248320, 262144, 262145}) {
        std::vector<float> x(rows * n), vals(rows * k);
        std::vector<int> best(rows * k), order(n), result(rows * k), chosen(rows);
        for (int r = 0; r < rows; ++r) {
            float* row = x.data() + r * n;
            for (int i = 0; i < n; ++i) {
                if (r < 3) row[i] = (int32_t)rng() * 1.0e-8f;
                if (r == 3) row[i] = float(rng() % 64);
            }
            // Row 4 is all ties. Concentrate the winners in a single lane
            // of the first partition, including ties in the final row.
            if (r >= 5 && n >= 131072) {
                for (int j = 0; j < k; ++j) row[7 + j * 256] = r == 5 ? 1.f + j : 1.f;
            }
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
                return row[a] > row[b] || (row[a] == row[b] && a < b);
            });
            std::copy_n(order.begin(), k, best.begin() + r * k);
        }
        check(hipMemcpy(logits, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
        for (bool indirect : {false, true}) {
            if (indirect) {
                check(fc_dflash2_select_draft_dmeta(logits, weights, weights, gate, meta, parts,
                    scores, ids, values, draft, rows, n, k, rank, nullptr));
            } else {
                check(fc_dflash2_select_draft(logits, weights, weights, gate, 0, parts,
                    scores, ids, values, draft, rows, n, k, rank, nullptr));
            }
            check(hipMemcpy(result.data(), ids, result.size() * sizeof(int), hipMemcpyDeviceToHost));
            check(hipMemcpy(vals.data(), values, vals.size() * sizeof(float), hipMemcpyDeviceToHost));
            check(hipMemcpy(chosen.data(), draft, chosen.size() * sizeof(int), hipMemcpyDeviceToHost));
            if (indirect) {
                float confidence[rows];
                check(hipMemcpy(confidence, draft + rows, sizeof(confidence), hipMemcpyDeviceToHost));
                for (int r = 0; r < rows; ++r) {
                    double sum = 0;
                    for (int j = 0; j < k; ++j) sum += std::exp(double(vals[r * k + j]) - vals[r * k]);
                    if (!(std::abs(confidence[r] - 1.0 / sum) < 2e-6)) {
                        std::fprintf(stderr, "Confidence mismatch vocab=%d row=%d\n", n, r);
                        return 1;
                    }
                }
            }
            for (int i = 0; i < rows * k; ++i) {
                int row = i / k;
                if (result[i] != best[i] || vals[i] != x[row * n + best[i]]
                    || chosen[row] != best[row * k]) {
                    std::fprintf(stderr, "Mismatch vocab=%d indirect=%d row=%d rank=%d\n",
                                 n, int(indirect), row, i % k);
                    return 1;
                }
            }
        }
        // The target sampler retains 16 per strided partition, then
        // applies the existing CPU sampling policy to those 512 entries.
        std::fill_n(x.begin(), n, -FLT_MAX);
        if (n >= 131072) {
            for (int j = 0; j < k; ++j) x[n + 7 + j * 8192] = 100.f;
        }
        check(hipMemcpy(logits, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
        check(fc_topk_candidates_batch_f32(logits, scores, parts, rows, n, nullptr));
        result.resize(rows * 512);
        vals.resize(rows * 512);
        check(hipMemcpy(result.data(), parts, result.size() * sizeof(int), hipMemcpyDeviceToHost));
        check(hipMemcpy(vals.data(), scores, vals.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (int r = 0; r < rows; ++r) {
            const float* row = x.data() + r * n;
            std::vector<int> buckets[32];
            for (int i = 0; i < n; ++i) buckets[(i / 32) % 32].push_back(i);
            for (int b = 0; b < 32; ++b) {
                auto& bucket = buckets[b];
                int size = std::min(k, (int)bucket.size());
                std::partial_sort(bucket.begin(), bucket.begin() + size, bucket.end(), [&](int a, int c) {
                    return row[a] > row[c] || (row[a] == row[c] && a < c);
                });
                for (int j = 0; j < k; ++j) {
                    const int i = (r * 32 + b) * k + j;
                    const int want = j < size ? bucket[j] : -1;
                    if (result[i] != want || vals[i] != (want < 0 ? -FLT_MAX : row[want])) {
                        std::fprintf(stderr, "Sampler mismatch vocab=%d row=%d part=%d rank=%d\n",
                                     n, r, b, j);
                        return 1;
                    }
                }
            }
        }
    }
    for (auto p : {logits, gate, scores, values}) check(hipFree(p));
    for (auto p : {meta, parts, ids, draft}) check(hipFree(p));
    check(hipFree(weights));
    std::puts("All DFlash2 and sampler top-16 tests passed");
}

// Check native HIP QSA selection against an independent CPU ordering of BF16 keys.
// Also time score + selection, including the graph-compatible device-position path.
#include "ferrence_cuda.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

static void check(int rc) {
    if (rc) {
        std::fprintf(stderr, "HIP error %d\n", rc);
        std::exit(1);
    }
}

static int test(int workspace) {
    constexpr int stride = 262144, top = 512, max_m = 129;
    hipStream_t stream;
    check(hipStreamCreate(&stream));
    uint16_t *q, *k;
    float* scores;
    int *selected, *pos;
    check(hipMalloc(&q, max_m * 4 * 128 * sizeof(uint16_t)));
    check(hipMalloc(&k, stride * 128 * sizeof(uint16_t)));
    check(hipMalloc(&scores, (16 * workspace + 256) * sizeof(float)));
    check(hipMalloc(&selected, max_m * top * sizeof(int)));
    check(hipMalloc(&pos, sizeof(int)));
    check(hipMemset(scores + 16 * workspace, 0x55, 256 * sizeof(float)));

    // Each tile uses a distinct coordinate. All four heads read it, so
    // the exact score is four times the positive BF16 value in that column.
    std::vector<uint16_t> queries(max_m * 4 * 128);
    for (size_t i = 0; i < queries.size(); i += 128) queries[i + i / (16 * 4 * 128)] = 0x3f80;
    check(hipMemcpy(q, queries.data(), queries.size() * 2, hipMemcpyHostToDevice));
    std::vector<uint16_t> keys(stride * 128);
    std::vector<int> ids(max_m * top), order(stride);
    hipEvent_t begin, end;
    check(hipEventCreate(&begin));
    check(hipEventCreate(&end));
    for (int pattern = 0; pattern < 3; ++pattern) {
        for (unsigned i = 0; i < stride; ++i) {
            for (int col = 0; col <= max_m / 16; ++col) {
                const unsigned hash = ((i + col * 33) * 2654435761u) >> 16;
                keys[i * 128 + col] = pattern == 0 ? 0 : pattern == 1 ? 0x3f80 + hash % 5
                                                                     : 0x100 + hash % 0x7d00;
            }
        }
        check(hipMemcpy(k, keys.data(), keys.size() * 2, hipMemcpyHostToDevice));
        for (int ctx : {2045, 2051, 3075, 17129, 32765, 65535, 196604, 262143, 524282, 1048447, 1048560}) {
            for (int m : {1, 3, 4, 5, 8, 9, 16, 17, 64, 129}) {
                if (workspace > stride && (ctx < 262143 || m != max_m)) continue;
                if ((ctx + m) / 4 > stride) continue;
                if ((ctx + m) / 4 <= top) continue;
                check(hipMemcpy(pos, &ctx, sizeof(ctx), hipMemcpyHostToDevice));
                for (bool dynamic : {false, true}) {
                    if (dynamic && m > 16) continue;
                    auto launch = [&]() {
                        check(fc_qsa_score_and_select(q, k, scores, selected, m,
                              dynamic ? 0 : ctx, dynamic ? pos : nullptr, workspace, 4, 128, top, stream));
                    };
                    check(hipMemsetAsync(selected, 0x80, ids.size() * 4, stream));
                    launch();
                    check(hipStreamSynchronize(stream));
                    check(hipMemcpy(ids.data(), selected, m * top * 4, hipMemcpyDeviceToHost));
                    for (int t = 0; t < m; ++t) {
                        const int n = (ctx + t + 1) / 4;
                        std::iota(order.begin(), order.begin() + n, 0);
                        const int take = std::min(n, top);
                        std::partial_sort(order.begin(), order.begin() + take, order.begin() + n,
                            [&](int a, int b) {
                                const auto x = keys[a * 128 + t / 16], y = keys[b * 128 + t / 16];
                                return x == y ? a < b : x > y;
                            });
                        std::sort(order.begin(), order.begin() + take);
                        for (int j = 0; j < top; ++j) {
                            const int ref = j < take ? order[j] : -1;
                            if (ids[t * top + j] != ref) {
                                std::fprintf(stderr, "Mismatch pattern=%d ctx=%d m=%d device_pos=%d "
                                    "query=%d j=%d expected=%d got=%d\n",
                                    pattern, ctx, m, dynamic, t, j, ref, ids[t * top + j]);
                                return 1;
                            }
                        }
                    }
                    if (pattern != 2 || !(dynamic ? m == 8 : (m == 16 || m == 129))) continue;
                    constexpr int reps = 15;
                    std::vector<float> us;
                    for (int i = 0; i < reps; ++i) {
                        check(hipEventRecord(begin, stream));
                        launch();
                        check(hipEventRecord(end, stream));
                        check(hipEventSynchronize(end));
                        float ms;
                        check(hipEventElapsedTime(&ms, begin, end));
                        us.push_back(ms * 1000);
                    }
                    std::sort(us.begin(), us.end());
                    std::printf("ctx=%d m=%d device_pos=%d median_us=%.2f\n",
                                ctx, m, dynamic, us[reps / 2]);
                }
            }
        }
    }
    check(hipEventDestroy(begin));
    check(hipEventDestroy(end));
    check(hipFree(q));
    check(hipFree(k));
    int guard[256];
    check(hipMemcpy(guard, scores + 16 * workspace, sizeof(guard), hipMemcpyDeviceToHost));
    for (int word : guard) {
        if (word != 0x55555555) {
            std::fprintf(stderr, "QSA exceeded its 16-row score workspace\n");
            return 1;
        }
    }
    check(hipFree(scores));
    check(hipFree(selected));
    check(hipFree(pos));
    check(hipStreamDestroy(stream));
    return 0;
}

int main() {
    // Cover callers providing the minimum scratch and the native 40-row
    // group at 1M tokens. The same ordering and canary checks apply.
    if (test(262144) || test(40 * (262144 + 12 * 1024) / 16)) return 1;
    std::puts("All QSA selections matched");
}

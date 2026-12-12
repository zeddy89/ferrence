// hipcc -O3 -ffast-math -std=c++17 --offload-arch=gfx1151 -I. scripts/test_hip_cold_order.hip -o /tmp/test_hip_cold_order
// Run /tmp/test_hip_cold_order with the cold GPU visible as HIP device 0.
#include "hip/cold_moe.hip"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call) do { int rc = (call); if (rc) { \
    std::fprintf(stderr, "%s returned %d\n", #call, rc); std::exit(1); } } while (0)

template<class T> struct ColdBuffer {
    T* ptr;
    explicit ColdBuffer(const std::vector<T>& data) {
        void* p = nullptr;
        CHECK(fhc_alloc_upload(&p, data.data(), data.size() * sizeof(T)));
        ptr = static_cast<T*>(p);
    }
    ColdBuffer(const ColdBuffer&) = delete;
    ColdBuffer& operator=(const ColdBuffer&) = delete;
    ~ColdBuffer() { CHECK(fhc_free(ptr)); }
    void upload(const std::vector<T>& data) {
        CHECK(fhc_memcpy_h2d(ptr, data.data(), data.size() * sizeof(T)));
    }
};

struct Q8Weight { _Float16 d; int8_t q[32]; };
struct Q8Input { _Float16 d, sum; int8_t q[32]; };
static_assert(sizeof(Q8Weight) == 34 && sizeof(Q8Input) == sizeof(FcBlockQ8_1));

// Inspect bits directly because the production HIP build uses -ffast-math.
static uint32_t bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

int main() {
    constexpr int width = 2048, inter = 512, routes = 8, experts = 9;
    CHECK(fhc_set_device(0));
    CHECK(fhc_init(128, width, inter, routes));
    std::mt19937 rng(5);
    auto matrix = [&]() {
        std::vector<Q8Weight> data(experts * width * inter / 32);
        for (auto& block : data) {
            block.d = 1.f / 2048;
            for (auto& q : block.q) q = int(rng() % 255) - 127;
        }
        return data;
    };
    ColdBuffer<Q8Weight> gate(matrix()), up(matrix()), down(matrix());

    // The real bridge hands the cold worker a page-aligned, host-mapped
    // return buffer. Read it on the CPU as soon as the worker finishes.
    constexpr size_t bytes = 128 * width * sizeof(float);
    auto* got = static_cast<float*>(std::aligned_alloc(4096, bytes));
    if (!got) return 1;
    void* out = nullptr;
    CHECK(fhc_register_shared(got, bytes, &out));
    for (int m : {128, 61, 9, 8, 1}) {
        std::vector<Q8Input> input(m * width / 32);
        for (auto& block : input) {
            int sum = 0;
            for (auto& q : block.q) {
                q = int(rng() % 255) - 127;
                sum += q;
            }
            block.d = 1.f / 128;
            block.sum = sum / 128.f;
        }
        // Rotate ranks within long expert groups and give expert 8 a short tail.
        // The mixed batch has holes, inactive tokens and fully cold tokens.
        std::vector<int32_t> ids(m * routes), mixed(ids.size());
        std::vector<float> weights(ids.size()), cold(ids.size());
        for (int t = 0; t < m; ++t) {
            for (int r = 0; r < routes; ++r) {
                const int i = t * routes + r;
                ids[i] = (3 * t + r) % routes;
                if (r == 2 && t % 23 == 1) ids[i] = 8;
                weights[i] = float(routes - r) / 36;
                const bool active = t % 11 != 0 && t != m - 1 && (t % 5 == 0 || i % 3 == 0);
                mixed[i] = active ? ids[i] : -1;
                cold[i] = active ? weights[i] : 0.f;
            }
        }
        ColdBuffer<Q8Input> x(input);
        ColdBuffer<int32_t> experts_dev(ids);
        ColdBuffer<float> scores(weights);
        auto run = [&](const std::vector<int32_t>& indices, const std::vector<float>& mix) {
            const int count = std::count_if(indices.begin(), indices.end(), [](int e) { return e >= 0; });
            experts_dev.upload(indices);
            scores.upload(mix);
            std::memset(got, 0xff, m * width * sizeof(float));
            CHECK(fhc_moe_cold_run_async(
                gate.ptr, FC_TYPE_Q8_0, up.ptr, FC_TYPE_Q8_0, down.ptr, FC_TYPE_Q8_0,
                x.ptr, experts_dev.ptr, scores.ptr, static_cast<float*>(out),
                m, routes, count, width, inter, width));
            CHECK(fhc_sync());
        };

        // One nonzero weight per token removes atomic ordering from the
        // reference. Derive both sums from the fully populated route table.
        std::vector<float> expected(m * width), expected_mixed(m * width), isolated(ids.size());
        for (int r = 0; r < routes; ++r) {
            std::fill(isolated.begin(), isolated.end(), 0.f);
            for (int i = r; i < m * routes; i += routes) isolated[i] = weights[i];
            run(ids, isolated);
            for (int t = 0; t < m; ++t) {
                bool nonzero = false;
                for (int i = t * width; i < (t + 1) * width; ++i) {
                    const uint32_t magnitude = bits(got[i]) & 0x7fffffffu;
                    if (magnitude >= 0x7f800000u) {
                        std::fprintf(stderr, "M=%d rank=%d index=%d is nonfinite\n", m, r, i);
                        return 1;
                    }
                    nonzero |= magnitude != 0;
                    expected[i] += got[i];
                    if (mixed[t * routes + r] >= 0) expected_mixed[i] += got[i];
                }
                if (!nonzero) {
                    std::fprintf(stderr, "M=%d rank=%d token=%d has no contribution\n", m, r, t);
                    return 1;
                }
            }
        }
        // Alternate the layouts so stale entries in reused scratch are visible.
        for (int trial = 0; trial < 8; ++trial) {
            const bool masked = trial % 2 == 0;
            run(masked ? mixed : ids, masked ? cold : weights);
            const auto& ref = masked ? expected_mixed : expected;
            for (int i = 0; i < m * width; ++i) {
                if (bits(got[i]) != bits(ref[i])) {
                    std::fprintf(stderr, "M=%d trial=%d masked=%d token=%d column=%d expected=%08x got=%08x\n",
                                 m, trial, masked, i / width, i % width, bits(ref[i]), bits(got[i]));
                    return 1;
                }
            }
        }
        std::printf("M=%d: dense and masked cold Q8_0 outputs matched the FP32 router-order sum bit for bit\n", m);
    }
    CHECK(fhc_release_scratch());
    CHECK(fhc_unregister_shared(got));
    std::free(got);
}

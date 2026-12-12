// Exercise the shared DFlash ABI without loading a model. Build in tp2/:
// hipcc -O3 -std=c++17 -ffast-math --offload-arch=gfx1151 -Ihip -Icuda scripts/test_dflash_portable.cpp hip/{dflash_ops,probe}.hip -o test_df_hip
// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_89 -Icuda scripts/test_dflash_portable.cpp cuda/{dflash_ops,probe}.cu -o test_df_cuda
#include "ferrence_cuda.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); std::exit(1); \
} } while (0)
#define RUN(expr) do { int rc = (expr); if (rc) { \
    std::fprintf(stderr, "%s failed: %d\n", #expr, rc); std::exit(1); \
} } while (0)

template<class T> struct Buffer {
    T *p = nullptr;
    std::vector<T> cpu;
    explicit Buffer(size_t n) : cpu(n) {
        void *ptr = nullptr;
        RUN(fc_malloc(&ptr, n * sizeof(T)));
        p = static_cast<T*>(ptr);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { RUN(fc_free(p)); }
    T *upload() { RUN(fc_memcpy_h2d(p, cpu.data(), sizeof(T)*cpu.size())); return p; }
    void read() { RUN(fc_memcpy_d2h(cpu.data(), p, sizeof(T)*cpu.size())); }
};

static void copies() {
    for (int width : {63, 2048}) {
        Buffer<float> input(3 * width), features(3 * 5 * width);
        std::iota(input.cpu.begin(), input.cpu.end(), 1.f);
        RUN(fc_copy_tap_f32(input.upload(), features.upload(), 3, width, 5, 2, nullptr));
        features.read();
        for (int t = 0; t < 15; ++t)
            for (int d = 0; d < width; ++d)
                CHECK(features.cpu[t*width+d] == (t % 5 == 2 ? input.cpu[(t/5)*width+d] : 0));
    }
    for (int width : {2064, 2176}) {
        Buffer<uint8_t> src(9*width), dst(4*width);
        Buffer<int32_t> slots(2), ids(2), map(4);
        slots.cpu = {3, 1};
        ids.cpu = {2, 7};
        std::iota(src.cpu.begin(), src.cpu.end(), 1);
        RUN(fc_df_update_ctx_rows(dst.upload(), src.upload(), map.upload(), slots.upload(),
                                   ids.upload(), 2, width, nullptr));
        dst.read();
        map.read();
        for (int i = 0; i < 4; ++i) {
            int id = i == 3 ? 2 : i == 1 ? 7 : 0;
            CHECK(map.cpu[i] == id);
            for (int d = 0; d < width; ++d)
                CHECK(dst.cpu[i*width+d] == (id ? src.cpu[id*width+d] : 0));
        }
    }
}

static float as_float(int32_t word) {
    float v;
    std::memcpy(&v, &word, sizeof(v));
    return v;
}

static void selector(bool bf16) {
    constexpr int n = 7, k = 16, vocab = 1024, rank = 256, anchor = 8;
    const int bytes = bf16 ? 2*rank : 8*34;
    Buffer<uint8_t> rows(vocab*bytes);
    Buffer<float> logits(n*vocab), gate(n*rank), part(n*512), vals(n*k);
    Buffer<int32_t> remap(vocab), partial(n*512), ids(n*k), meta(7), output(n*34);
    for (int t = 0; t < vocab; ++t) {
        remap.cpu[t] = vocab-1-t;
        auto row = rows.cpu.data() + t*bytes;
        for (int d = 0; d < rank; ++d) {
            if (bf16) {
                const uint16_t v = t%2 ? 0xbf80 : 0x3f80; // -1 or +1
                std::memcpy(row + 2*d, &v, 2);
            } else {
                row[d/32*34+1] = 0x3c; // FP16 unit scale
                row[d/32*34+2+d%32] = t%2 ? 255 : 1;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        std::fill_n(gate.cpu.begin()+i*rank, rank, (i%2 ? -1.f : 1.f)/rank);
        std::fill_n(logits.cpu.begin()+i*vocab, vocab, -100.f);
        for (int j = 0; j < k; ++j) logits.cpu[i*vocab + j*33+i] = -0.25f*j;
    }
    rows.upload(); gate.upload(); logits.upload(); remap.upload();
    for (int mode : {0, 1, 2}) {
        const int type = bf16 ? 30 : 8;
        if (mode == 0) {
            RUN(fc_dflash2_select_draft_ext(logits.p, rows.p, rows.p, type, gate.p,
                anchor, remap.p, partial.p, part.p, ids.p, vals.p, output.p, n, vocab, k, rank, nullptr));
        } else {
            meta.cpu = {0, 0, anchor, mode == 2 ? 0x3f800000 : 0, 0x3f800000, 17, 0};
            RUN(fc_dflash2_select_draft_dmeta_ext(logits.p, rows.p, rows.p, type, gate.p,
                meta.upload(), remap.p, partial.p, part.p, ids.p, vals.p, output.p, n, vocab, k, rank, nullptr));
        }
        output.read();
        ids.read();
        int prev = anchor;
        for (int i = 0; i < n; ++i) {
            float scores[k], sum = 0;
            int chosen = output.cpu[i], hit = -1;
            for (int j = 0; j < k; ++j) {
                int tok = vocab-1-(j*33+i);
                CHECK(ids.cpu[i*k+j] == tok);
                if (tok == chosen) hit = j;
                scores[j] = -0.25f*j + ((prev ^ tok ^ i) & 1 ? -1.f : 1.f);
                sum += std::exp(scores[j]);
            }
            const int best = std::max_element(scores, scores+k)-scores;
            CHECK(hit >= 0 && (mode == 2 || hit == best));
            CHECK(std::abs(as_float(output.cpu[n+i])-std::exp(scores[best])/sum) < 1e-5f);
            if (mode != 0) {
                for (int j = 0; j < k; ++j) {
                    CHECK(output.cpu[2*n+i*k+j] == ids.cpu[i*k+j]);
                    float expected = mode == 2 ? std::exp(scores[j])/sum : float(j == best);
                    CHECK(std::abs(as_float(output.cpu[18*n+i*k+j])-expected) < 1e-5f);
                }
            }
            prev = chosen;
        }
    }
}

int main(int argc, char** argv) {
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    FerrenceDeviceInfo info{};
    RUN(fc_set_device(device));
    RUN(fc_device_info(device, &info));
    copies();
    selector(false);
    selector(true);
    RUN(fc_device_sync());
    std::printf("%s passed feature and vocabulary copies, Q8 and BF16 greedy and sampled selection\n", info.name);
}

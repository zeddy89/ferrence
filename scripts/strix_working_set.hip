// How much time does keeping the weights in cache save at constant work?
// Directly run the native grouped projection kernels without rebuilding
// the routing table. Repeat one random matrix at distinct addresses, then
// change only the expert -> address mapping in that table.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "hip/gemv.hip"

static void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(rc));
        std::exit(1);
    }
}

template<class T> struct Device {
    T* ptr = nullptr;
    explicit Device(size_t n) { check(hipMalloc(&ptr, n * sizeof(T))); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { check(hipFree(ptr)); }
};

static constexpr int M = 8, K = 2048, I = 512, top = 8, groups = 52, pairs = M * top;

static void matrices(uint8_t* dst, int type, size_t bytes, std::mt19937& rng) {
    std::vector<uint8_t> matrix(bytes);
    for (auto& b : matrix) b = uint8_t(rng());
    // Populate scale fields with small, finite half values.
    const int block = int(host_row_bytes(type, type == FC_TYPE_Q8_0 ? 32 : 256));
    for (size_t offset = 0; offset < bytes; offset += block) {
        size_t scale = type == FC_TYPE_Q6_K ? offset + 208 : offset;
        matrix[scale] = 0;
        matrix[scale + 1] = 0x10;
        if (type == FC_TYPE_Q4_K || type == FC_TYPE_Q5_K) {
            matrix[scale + 2] = 0;
            matrix[scale + 3] = 0x14;
        }
    }
    for (int e = 0; e < groups; ++e)
        check(hipMemcpy(dst + e * bytes, matrix.data(), bytes, hipMemcpyHostToDevice));
}

template<class Run>
static void sweep(int type, const char* phase, size_t bytes, Run run, MoeGroupMeta* table,
                  float* out, size_t n) {
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    std::vector<float> ref, result(n);
    MoeGroupMeta meta{};
    meta.n_unique = groups;
    for (int p = 0; p < pairs; ++p) {
        const int u = p % groups, i = meta.count[u]++;
        meta.toks[u][i] = p / top;
        meta.slots[u][i] = p % top;
    }
    for (int copies : {52, 32, 24, 16, 12, 8, 4, 2, 1, 2, 4, 8, 12, 16, 24, 32, 52}) {
        for (int i = 0; i < groups; ++i) meta.exp_id[i] = i % copies;
        check(hipMemcpy(table, &meta, sizeof(meta), hipMemcpyHostToDevice));
        check(hipMemset(out, 0xff, n * sizeof(float)));
        run();
        check(hipMemcpy(result.data(), out, n * sizeof(float), hipMemcpyDeviceToHost));
        for (float v : result) {
            uint32_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            if ((bits & 0x7f800000u) == 0x7f800000u) std::abort();
        }
        if (ref.empty()) ref = result;
        if (std::memcmp(ref.data(), result.data(), n * sizeof(float))) std::abort();
        for (int w = 0; w < 8; ++w) run();
        constexpr int samples = 15, batch = 8;
        float us[samples];
        for (float& t : us) {
            check(hipEventRecord(start));
            for (int i = 0; i < batch; ++i) run();
            check(hipEventRecord(stop));
            check(hipEventSynchronize(stop));
            check(hipEventElapsedTime(&t, start, stop));
            t *= 1000.f / batch;
        }
        std::sort(us, us + samples);
        std::printf("%d %s %d %.3f %.2f\n", type, phase, copies,
                    bytes * copies / 1048576., us[samples / 2]);
    }
    check(hipEventDestroy(stop));
    check(hipEventDestroy(start));
}

template<int Gate, int Down>
static void measure() {
    const size_t g = host_row_bytes(Gate, K), d = host_row_bytes(Down, I);
    Device<uint8_t> wg(g * I * groups), wu(g * I * groups), wd(d * K * groups);
    Device<float> x(M * K), h(pairs * I), out(pairs * K), weights(pairs);
    Device<FcBlockQ8_1> qx(M * K / 32), qh(pairs * I / 32);
    Device<int16_t> sums(pairs * I / 16);
    Device<MoeGroupMeta> table(1);
    std::mt19937 rng(316);
    matrices(wg.ptr, Gate, g * I, rng);
    matrices(wu.ptr, Gate, g * I, rng);
    matrices(wd.ptr, Down, d * K, rng);
    std::vector<float> src(pairs * I);
    for (float& z : src) z = (int(rng() % 20001) - 10000) * 0.0001f;
    check(hipMemcpy(x.ptr, src.data(), M * K * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(h.ptr, src.data(), src.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(weights.ptr, src.data(), pairs * sizeof(float), hipMemcpyHostToDevice));
    if (fc_quantize_q8_1(x.ptr, qx.ptr, M, K, nullptr)) std::abort();
    launch_quant_q8_1_xsum16(h.ptr, qh.ptr, sums.ptr, pairs, I, nullptr);
    check(hipDeviceSynchronize());
    dim3 b(32, 4);
    sweep(Gate, "gate_up", 2 * g * I, [&] {
        if constexpr (Gate == FC_TYPE_Q8_0) {
            k_moe_gate_up_grouped_q8_0_splitk2<<<dim3(pairs, I / 2), b>>>(
                wg.ptr, g, wu.ptr, g, qx.ptr, table.ptr, out.ptr, top, I);
        } else {
            k_moe_gate_up_grouped_dp4a<Gate><<<dim3(I / 4, pairs), b>>>(
                wg.ptr, g, wu.ptr, g, qx.ptr, table.ptr, out.ptr, top, I, K);
        }
    }, table.ptr, out.ptr, pairs * I);

    dim3 grid(K / 16, pairs);
    sweep(Down, "down", d * K, [&] {
        if constexpr (Down == FC_TYPE_Q8_0) {
            k_moe_down_grouped_512_q8_0_0lds<<<grid, b>>>(
                wd.ptr, d, h.ptr, weights.ptr, table.ptr, out.ptr, top, K);
        } else if constexpr (Down == FC_TYPE_Q5_K) {
            k_moe_down_grouped_512_q5k_pipe2<<<grid, b>>>(
                wd.ptr, d, qh.ptr, weights.ptr, table.ptr, out.ptr, top, K);
        } else {
            k_moe_down_grouped_512_q6k_pipe2<<<grid, b>>>(
                wd.ptr, d, qh.ptr, sums.ptr, weights.ptr, table.ptr, out.ptr, top, K);
        }
    }, table.ptr, out.ptr, pairs * K);
}

int main() {
    std::puts("type phase address_count weight_MiB median_us");
    measure<FC_TYPE_Q4_K, FC_TYPE_Q5_K>();
    measure<FC_TYPE_Q5_K, FC_TYPE_Q6_K>();
    measure<FC_TYPE_Q8_0, FC_TYPE_Q8_0>();
}

// Device equivalence tests for the native gfx1151 prefill path. Compile as
// a standalone translation unit to exercise both kernels with identical inputs.
#include "hip/prefill_blas.hip"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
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
    const bool q8 = type == FC_TYPE_Q8_0;
    const size_t bytes = (size_t)n * (q8 ? (k / 32) * 34 : (k / 256) * 210);
    std::mt19937 rng(131);
    std::vector<uint8_t> weights(bytes);
    for (auto& byte : weights) byte = (uint8_t)rng();
    std::vector<float> input((size_t)m * k);
    for (auto& v : input) v = (int(rng() & 65535) - 32768) * 1e-5f;
    // Include all-zero activation groups and values exactly halfway to a half.
    std::fill_n(input.begin(), 32, 0.f);
    input.back() = 1.00048828125f;
    const int stride = q8 ? 34 : 210;
    for (size_t b = 0; b < bytes; b += stride) {
        weights[b + (q8 ? 1 : 209)] = (q8 ? 0x18 : 0x08) + (rng() & 3);
    }

    auto* w = allocate<uint8_t>(bytes);
    auto* x = allocate<float>(input.size());
    auto* y = allocate<float>((size_t)m * n + 128);
    check(hipMemcpy(w, weights.data(), bytes, hipMemcpyHostToDevice));
    check(hipMemcpy(x, input.data(), input.size() * 4, hipMemcpyHostToDevice));
    check(hipMemset(y, 0x51, ((size_t)m * n + 128) * 4));

    auto reference = [&]() {
        if (q8) {
            auto* qx = ensure_pf_qx(0, (size_t)m * (k / 32));
            k_pf_quantize_q8_1<<<dim3(k / 128, m), dim3(32, 4)>>>(x, qx, k / 32);
            if (n <= 512) {
                const dim3 grid((n + 15) / 16, (m + 15) / 16);
                k_hip_wmma_dense_q8_0_smalln<<<grid, dim3(32, 4)>>>(w, qx, y, m, n, k);
            } else {
                const dim3 grid((m + 63) / 64, (n + 63) / 64);
                k_hip_wmma_dense_q8_0<<<grid, dim3(32, 4)>>>(w, qx, y, m, n, k);
            }
            return;
        }
        auto& ws = ensure_pf_ws(0, (size_t)n * k, (size_t)m * k, 0);
        k_pf_dequant_q6_k_f16<<<n * k / 1024, dim3(32, 4)>>>(w, ws.w_f16, n * k / 256);
        k_pf_f32_to_f16<<<m * k / 1024, 256>>>(x, ws.x_f16, m * k);
        if (m < 32) {
            k_hip_wmma_dense_f16<<<dim3(n / 16, (m + 15) / 16), dim3(32, 4)>>>(
                ws.w_f16, ws.x_f16, y, m, n, k);
            return;
        }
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

// Include duplicated experts, invalid routes, partial tiles and counts above
// 32. Compare the actual down projection with its original atomic scatter.
template<int Type>
static void test_routes() {
    constexpr int m = 97, n = 2048, k = 512, top = 8, routes = m * top;
    constexpr int stride = Type == FC_TYPE_Q6_K ? 210 : Type == FC_TYPE_Q5_K ? 176 : 34;
    constexpr int row_bytes = Type == FC_TYPE_Q8_0 ? stride * 16 : stride * 2;
    std::vector<uint8_t> weights((size_t)row_bytes * n * 8);
    std::mt19937 rng(214);
    for (auto& byte : weights) byte = (uint8_t)rng();
    for (size_t b = 0; b < weights.size(); b += stride) {
        if (Type == FC_TYPE_Q6_K) weights[b + 209] = 0x08;
        if (Type == FC_TYPE_Q5_K) weights[b + 1] = weights[b + 3] = 0x08;
        if (Type == FC_TYPE_Q8_0) weights[b + 1] = 0x14;
    }
    std::vector<int> ids(routes);
    std::vector<float> prob(routes), activations(routes * k);
    for (int i = 0; i < routes; ++i) {
        ids[i] = i < top || i % 11 == 0 ? -1 : i % 13 == 0 ? 512 : int(rng() % 7);
        prob[i] = float(rng() % 256) / 1024;
    }
    for (int i = 0; i < 13; ++i) ids[top + i] = 7;
    for (auto& v : activations) v = (int(rng() & 65535) - 32768) * 1e-5f;

    auto* w = allocate<uint8_t>(weights.size());
    auto* x = allocate<float>(activations.size());
    auto* experts = allocate<int>(routes);
    auto* scores = allocate<float>(routes);
    auto* y = allocate<float>(m * n);
    check(hipMemcpy(w, weights.data(), weights.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(x, activations.data(), activations.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(experts, ids.data(), routes * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(scores, prob.data(), routes * 4, hipMemcpyHostToDevice));
    // Exercise the first route table after growth on the same kind of
    // nonblocking stream the engine uses. Its contents must survive
    // both the compute stream and any outstanding default-stream work.
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(fc_release_prefill_scratch(0));
    ensure_pf_ws(0, 0, 0, routes * n);
    auto& ws = ensure_pf_moe(0, m + 2, top, k, n, stream);
    auto* indices = reinterpret_cast<int32_t*>(ws.xsum16_sorted);
    k_pf_moe_build_csr<<<1, 256, 0, stream>>>(
        experts, scores, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, m, top, indices);
    check(hipStreamSynchronize(stream));
    check(hipStreamSynchronize(nullptr));
    check(hipStreamDestroy(stream));
    std::vector<int> positions(routes), tokens(routes);
    check(hipMemcpy(positions.data(), indices, routes * 4, hipMemcpyDeviceToHost));
    check(hipMemcpy(tokens.data(), ws.sorted_tok, routes * 4, hipMemcpyDeviceToHost));
    for (int i = 0; i < routes; ++i) {
        const int pos = positions[i];
        const bool missing = ids[i] < 0 || ids[i] >= 512;
        if (missing ? pos != -1 : (pos < 0 || pos >= routes || tokens[pos] != i / top)) {
            std::fprintf(stderr, "Invalid CSR position %d for route %d\n", pos, i);
            std::exit(1);
        }
    }
    const dim3 block(32, 4);
    k_pf_quantize_q8_1<<<dim3(k / 128, routes), block>>>(x, ws.qh_sorted, k / 32);
    std::vector<float> ref(m * n), got(m * n);
    check(hipMemset(y, 0, ref.size() * 4));
    k_hip_moe_wmma_dn<Type><<<dim3(n / 64, 512), block>>>(
        w, row_bytes, ws.qh_sorted, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.sorted_wt, y, n, k);
    check(hipMemcpy(ref.data(), y, ref.size() * 4, hipMemcpyDeviceToHost));
    check(hipMemset(y, 0xff, ref.size() * 4));
    // Compare the individual FP32 contributions before summation. Fill
    // inactive workspace with a canary and check that it remains untouched.
    std::vector<uint32_t> expected(routes * n), actual(routes * n);
    check(hipMemset(ws.tmp_f32, 0x51, expected.size() * 4));
    k_hip_moe_wmma_dn<Type, true><<<dim3(n / 64, 512), block>>>(
        w, row_bytes, ws.qh_sorted, ws.exp_cnt, ws.exp_off,
        ws.sorted_tok, ws.sorted_wt, ws.tmp_f32, n, k);
    check(hipMemcpy(expected.data(), ws.tmp_f32, expected.size() * 4, hipMemcpyDeviceToHost));
    check(hipMemset(ws.tmp_f32, 0x51, actual.size() * 4));
    fc_strix_down<Type>(w, ws, nullptr);
    check(hipMemcpy(actual.data(), ws.tmp_f32, actual.size() * 4, hipMemcpyDeviceToHost));
    if (actual != expected) {
        size_t at = std::mismatch(expected.begin(), expected.end(), actual.begin()).first - expected.begin();
        std::fprintf(stderr, "Down type=%d at %zu want=%08x got=%08x\n",
                     Type, at, expected[at], actual[at]);
        std::exit(1);
    }
    k_strix_sum_routes<<<dim3(n / 256, m), 256>>>(ws.tmp_f32, indices, y, n);
    check(hipMemcpy(got.data(), y, got.size() * 4, hipMemcpyDeviceToHost));
    float peak = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        // Inspect the exponent explicitly because this test uses -ffast-math.
        uint32_t bits;
        const float abs_diff = fabsf(got[i] - ref[i]);
        std::memcpy(&bits, &abs_diff, 4);
        if (bits >= 0x7f800000u || abs_diff >= 1e-3f || (i < n && got[i] != 0)) {
            std::fprintf(stderr, "type=%d route offset=%zu abs_diff=%.8g\n", Type, i, abs_diff);
            std::exit(1);
        }
        peak = std::max(peak, abs_diff);
    }
    std::printf("type=%d route reduction max_abs=%.8g\n", Type, peak);
    check(hipFree(w));
    check(hipFree(x));
    check(hipFree(experts));
    check(hipFree(scores));
    check(hipFree(y));
}

// Include empty, partially filled and long expert segments. Compare both
// passes so a multiply by zero in the second one cannot hide a gate error.
template<int Type>
static void test_experts() {
    constexpr int k = 2048, inter = 512, m = 97;
    constexpr int bytes = Type == FC_TYPE_Q4_K ? 144 : Type == FC_TYPE_Q5_K ? 176 : 34;
    constexpr int stride = Type == FC_TYPE_Q8_0 ? bytes * 64 : bytes * 8;
    std::vector<int> count = {0, 1, 16, 17, 31, 32, 33, 97, 7};
    const int experts = (int)count.size();
    std::vector<uint8_t> weights((size_t)stride * inter * experts);
    std::vector<int> off(512);
    count.resize(512);
    int total = 0;
    for (int e = 0; e < experts; ++e) {
        off[e] = total;
        total += count[e];
    }
    std::mt19937 rng(281);
    std::vector<int> ids(total);
    for (int& i : ids) i = rng() % m;
    std::vector<float> input(m * k);
    for (auto& v : input) v = (int(rng() & 65535) - 32768) * 3e-6f;
    std::fill_n(input.begin(), k, 0.f);
    auto* w = allocate<uint8_t>(weights.size());
    auto* x = allocate<float>(input.size());
    auto& ws = ensure_pf_moe(0, m + 2, 8, inter, k, nullptr);
    check(hipMemcpy(x, input.data(), input.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(ws.exp_cnt, count.data(), count.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(ws.exp_off, off.data(), off.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(ws.sorted_tok, ids.data(), total * 4, hipMemcpyHostToDevice));
    const dim3 block(32, 4);
    k_pf_quantize_q8_1<<<dim3(k / 128, m), block>>>(x, ws.qx_pf, k / 32);
    auto* reference = allocate<float>((total + 1) * inter);
    std::vector<uint32_t> a((total + 1) * inter), b(a.size());
    check(hipMemset(reference, 0x51, a.size() * 4));
    check(hipMemset(ws.h_sorted, 0x51, a.size() * 4));
    auto pass = [&](auto up) {
        for (auto& byte : weights) byte = (uint8_t)rng();
        for (size_t i = 0; i < weights.size(); i += bytes) {
            if constexpr (Type == FC_TYPE_Q8_0) weights[i+1] = 0x14;
            else weights[i+1] = weights[i+3] = 0x08;
        }
        check(hipMemcpy(w, weights.data(), weights.size(), hipMemcpyHostToDevice));
        const dim3 grid(8, 512);
        k_hip_moe_wmma_proj<Type, decltype(up)::value><<<grid, block>>>(
            w, stride, ws.qx_pf, ws.exp_cnt, ws.exp_off, ws.sorted_tok, reference, inter, k);
        k_strix_expert_projection<Type, decltype(up)::value><<<dim3(4, 512), dim3(32, 8)>>>(
            w, ws.qx_pf, ws.exp_cnt, ws.exp_off, ws.sorted_tok, ws.h_sorted);
        check(hipMemcpy(a.data(), reference, a.size() * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(b.data(), ws.h_sorted, b.size() * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i] || (b[i] == 0x51515151u) != (i >= total * inter)) {
                std::fprintf(stderr, "Expert type=%d up=%d offset=%zu want=%08x got=%08x\n",
                             Type, (int)up, i, a[i], b[i]);
                std::exit(1);
            }
        }
    };
    pass(std::false_type{});
    pass(std::true_type{});
    check(hipFree(reference));
    check(hipFree(w));
    check(hipFree(x));
}

static void test_hc(int m) {
    constexpr int d = 2048, n = 4 * d, k = 256;
    std::vector<uint8_t> weights(n * k / 32 * 34);
    std::vector<float> input(m * k), norm(m * n);
    std::mt19937 rng(17 + m);
    for (auto& v : weights) v = (uint8_t)rng();
    for (size_t i = 1; i < weights.size(); i += 34) weights[i] = 0x13 + (rng() & 3);
    for (auto& v : input) v = (int32_t)rng() * 4e-11f;
    for (auto& v : norm) v = (int32_t)rng() * 1e-9f;
    std::fill_n(input.begin(), k, 0.f);
    auto* w = allocate<uint8_t>(weights.size());
    auto* lo = allocate<float>(input.size());
    auto* xn = allocate<float>(norm.size());
    auto* gate = allocate<float>(norm.size());
    auto* mixed = allocate<float>(m * d + 32);
    check(hipMemcpy(w, weights.data(), weights.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(lo, input.data(), input.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(xn, norm.data(), norm.size() * 4, hipMemcpyHostToDevice));
    auto reference = [&]() {
        check(fc_blas_gemm(w, FC_TYPE_Q8_0, lo, gate, m, n, k, nullptr));
        k_pf_hc_apply_gate_mean<<<dim3(d / 256, m), 256>>>(gate, xn, mixed, m, d, 4);
    };
    auto fused = [&]() {
        check(fc_blas_hc_up_pre_mix(w, FC_TYPE_Q8_0, lo, xn, mixed, m, d, 4, k, nullptr));
    };
    std::vector<uint32_t> ref(m * d + 32), got(ref.size());
    check(hipMemset(mixed, 0x51, ref.size() * 4));
    const float old_ms = time_ms(reference);
    check(hipMemcpy(ref.data(), mixed, ref.size() * 4, hipMemcpyDeviceToHost));
    check(hipMemset(mixed, 0x51, ref.size() * 4));
    const float new_ms = time_ms(fused);
    check(hipMemcpy(got.data(), mixed, got.size() * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < got.size(); ++i) {
        if (ref[i] != got[i] || (i >= m * d) != (got[i] == 0x51515151u)) {
            std::fprintf(stderr, "HC M=%d offset=%zu want=%08x got=%08x\n", m, i, ref[i], got[i]);
            std::exit(1);
        }
    }
    std::printf("HC M=%d reference_ms=%.5f candidate_ms=%.5f\n", m, old_ms, new_ms);
    for (auto* p : {lo, xn, gate, mixed}) check(hipFree(p));
    check(hipFree(w));
}

int main() {
    for (int m : {16, 17, 22, 31}) test(m, 12288, 2048, FC_TYPE_Q6_K);
    for (int m : {32, 51, 127, 239, 512, 1024, 1536}) test_hc(m);
    test_experts<FC_TYPE_Q4_K>();
    test_experts<FC_TYPE_Q5_K>();
    test_experts<FC_TYPE_Q8_0>();
    test_routes<FC_TYPE_Q5_K>();
    test_routes<FC_TYPE_Q6_K>();
    test_routes<FC_TYPE_Q8_0>();
    for (int m : {32, 33, 49, 64, 65, 89, 127, 128, 129, 255, 256, 257, 512, 1024, 1536}) {
        test(m, 12288, 2048, FC_TYPE_Q6_K);
    }
    for (int m : {32, 89, 127, 128, 129, 512, 1024, 1536}) {
        test(m, 260, 8192, FC_TYPE_Q8_0);
        test(m, 512, 2048, FC_TYPE_Q8_0);
        test(m, 8192, 256, FC_TYPE_Q8_0);
        test(m, 2048, 4096, FC_TYPE_Q8_0);
        test(m, 12288, 2048, FC_TYPE_Q8_0);
    }
    test(47, 65, 128, FC_TYPE_Q8_0);
    test(143, 517, 384, FC_TYPE_Q8_0);
    std::puts("Prefill comparisons passed");
}

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
extern "C" int fc_blas_gemm(const void* W, int ggml_type, const float* x, float* y, int M, int N, int K, void* stream);
#include <vector>
#include <algorithm>
#include "cuda/ferrence_cuda.h"

__global__ void k_noop() {}

__global__ void k_stream_copy(const float4* __restrict__ src, float4* __restrict__ dst, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n4; i += stride) dst[i] = src[i];
}

__global__ void k_cliff_probe(float* __restrict__ out, int max_y) {
    if ((int)blockIdx.y >= max_y) return;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) out[0] = 1.0f;
}

static double time_us(hipStream_t s, int warmup, int iters, auto fn) {
    for (int i = 0; i < warmup; ++i) fn();
    hipStreamSynchronize(s);
    hipEvent_t e0, e1;
    hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0, s);
    for (int i = 0; i < iters; ++i) fn();
    hipEventRecord(e1, s);
    hipEventSynchronize(e1);
    float ms = 0.0f;
    hipEventElapsedTime(&ms, e0, e1);
    hipEventDestroy(e0); hipEventDestroy(e1);
    return (ms * 1000.0) / iters;
}

static double time_graph_us(hipStream_t s, int n_nodes, int iters, auto emit_one) {
    hipGraph_t g; hipGraphExec_t ge;
    hipStreamBeginCapture(s, hipStreamCaptureModeGlobal);
    for (int i = 0; i < n_nodes; ++i) emit_one();
    hipStreamEndCapture(s, &g);
    hipGraphInstantiate(&ge, g, nullptr, nullptr, 0);
    for (int i = 0; i < 5; ++i) hipGraphLaunch(ge, s);
    hipStreamSynchronize(s);
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0, s);
    for (int i = 0; i < iters; ++i) hipGraphLaunch(ge, s);
    hipEventRecord(e1, s);
    hipEventSynchronize(e1);
    float ms = 0.0f; hipEventElapsedTime(&ms, e0, e1);
    hipEventDestroy(e0); hipEventDestroy(e1);
    hipGraphExecDestroy(ge); hipGraphDestroy(g);
    return (ms * 1000.0) / iters;
}

int main() {
    int ndev = 0; hipGetDeviceCount(&ndev);
    int dev = 0;
    for (int i = 0; i < ndev; ++i) {
        hipDeviceProp_t p; hipGetDeviceProperties(&p, i);
        printf("GPU %d: %s (arch=%s, CUs=%d, VRAM=%.2f GiB)\n", i, p.name, p.gcnArchName, p.multiProcessorCount, p.totalGlobalMem / (1024.0*1024*1024));
        if (strstr(p.name, "R9700") || strstr(p.gcnArchName, "gfx1201")) dev = i;
    }
    printf("\n=== R9700 (GPU %d) ROOFLINE & PER-KERNEL MICROBENCH ===\n", dev);
    hipSetDevice(dev);
    fc_init_scratch(dev);
    hipStream_t s; hipStreamCreate(&s);

    // 1. Real GDDR6 bandwidth (256 MiB -> 512 MiB R+W, busts 64 MiB Infinity Cache)
    size_t sz = 256ULL * 1024 * 1024;
    void *a = nullptr, *b = nullptr;
    hipMalloc(&a, sz); hipMalloc(&b, sz);
    hipMemset(a, 1, sz); hipMemset(b, 0, sz);
    double copy_us = time_us(s, 5, 30, [&]() {
        k_stream_copy<<<4097, 256, 0, s>>>((const float4*)a, (float4*)b, sz / 16);
    });
    double d2d_us = time_us(s, 5, 30, [&]() {
        hipMemcpyAsync(b, a, sz, hipMemcpyDeviceToDevice, s);
    });
    printf("1. GDDR6 Bandwidth (256 MiB R+W = 536.9 MB):\n");
    printf("   float4 copy kernel : %7.1f us -> %6.1f GB/s\n", copy_us, (2.0 * sz / 1e9) / (copy_us / 1e6));
    printf("   hipMemcpy D2D      : %7.1f us -> %6.1f GB/s\n", d2d_us,  (2.0 * sz / 1e9) / (d2d_us  / 1e6));
    hipFree(a); hipFree(b);

    // 2. Empty launch & gfx1201 65536-thread cliff probe on MoE grids
    float* dummy = nullptr; hipMalloc(&dummy, 256);
    double noop_eager = time_us(s, 20, 500, [&]() { k_noop<<<1, 32, 0, s>>>(); });
    double noop_graph = time_graph_us(s, 500, 30, [&]() { k_noop<<<1, 32, 0, s>>>(); }) / 500.0;
    printf("\n2. Launch Latency (libhrx over TB5):\n");
    printf("   500x noop eager    : %6.2f us/launch\n", noop_eager);
    printf("   500x noop graph    : %6.2f us/launch\n", noop_graph);

    printf("\n3. gfx1201 65536-thread Cliff Probe (MoE grid shapes, graph 80 launches = 40 layers x 2):\n");
    for (int M : {1, 2, 4, 8}) {
        int gy = M * 8;
        double raw_ms = time_graph_us(s, 80, 30, [&]() {
            k_cliff_probe<<<dim3(128, gy), dim3(32, 4), 0, s>>>(dummy, gy);
        }) / 1000.0;
        double pad_ms = time_graph_us(s, 80, 30, [&]() {
            k_cliff_probe<<<dim3(128, gy + 1), dim3(32, 4), 0, s>>>(dummy, gy);
        }) / 1000.0;
        printf("   M=%d (128x%2d vs 128x%2d, blk=128): raw=%6.3f ms (%5.1f us/ea) | pad_y+1=%6.3f ms (%5.1f us/ea) | DELTA=%+6.3f ms\n",
               M, gy, gy + 1, raw_ms, raw_ms*1000/80, pad_ms, pad_ms*1000/80, raw_ms - pad_ms);
    }
    hipFree(dummy);

    // 4. Dense Spine Q8_0: dp4a Split-K (fc_gemv_q8_1) vs INT8 WMMA (fc_blas_gemm)
    // Allocate 64 MiB weight ring to defeat Infinity Cache across iterations? Wait: allocate 4 distinct weight buffers (each ~22 MB -> 88 MB > 64 MB L3) to measure true cold-DRAM GB/s!
    printf("\n4. Dense Spine Q8_0 (fc_gemv_q8_1 dp4a vs fc_blas_gemm WMMA, cold-L3 rotating 4x weights):\n");
    struct Shape { const char* name; int N; int K; };
    Shape shapes[] = {
        {"qkvz    [10240x2048]", 10240, 2048},
        {"attn_q  [8192x2048]",   8192, 2048},
        {"ssm_out [2048x4096]",   2048, 4096},
        {"attn_o  [2048x4096]",   2048, 4096},
    };
    float *x_f32 = nullptr, *y_f32 = nullptr; void* qx = nullptr;
    hipMalloc(&x_f32, 16 * 8192 * sizeof(float));
    hipMalloc(&y_f32, 16 * 12288 * sizeof(float));
    hipMalloc(&qx, 16 * 256 * 36);
    hipMemset(x_f32, 0, 16 * 8192 * sizeof(float));
    hipMemset(qx, 0, 16 * 256 * 36);

    for (auto& sh : shapes) {
        size_t wbytes = (size_t)sh.N * (sh.K / 32) * 34;
        int nbuf = std::max(4, (int)((96ULL * 1024 * 1024) / wbytes) + 1);
        std::vector<void*> ws(nbuf);
        for (int i = 0; i < nbuf; ++i) { hipMalloc(&ws[i], wbytes); hipMemset(ws[i], 0, wbytes); }
        printf("  %s (%.2f MB, %dx ring):\n", sh.name, wbytes / 1e6, nbuf);
        for (int M : {1, 2, 4, 8, 16}) {
            int idx = 0;
            double dp_us = time_us(s, 8, 40, [&]() {
                fc_gemv_q8_1(ws[idx++ % nbuf], 8, qx, x_f32, y_f32, M, sh.N, sh.K, s);
            });
            idx = 0;
            double wm_us = time_us(s, 8, 40, [&]() {
                fc_blas_gemm(ws[idx++ % nbuf], 8, x_f32, y_f32, M, sh.N, sh.K, s);
            });
            double dp_gb = (wbytes / 1e9) / (dp_us / 1e6);
            double wm_gb = (wbytes / 1e9) / (wm_us / 1e6);
            printf("    M=%2d | dp4a: %6.1f us (%5.1f GB/s) | WMMA: %6.1f us (%5.1f GB/s) | ratio=%.2fx\n",
                   M, dp_us, dp_gb, wm_us, wm_gb, dp_us / wm_us);
        }
        for (auto p : ws) hipFree(p);
    }

    // 5. LM Head Q6_K [248320 x 2048]
    {
        size_t wbytes = (size_t)248320 * (2048 / 256) * 210; // 417.2 MB
        void* w = nullptr; float* logits = nullptr;
        hipMalloc(&w, wbytes); hipMemset(w, 0, wbytes);
        hipMalloc(&logits, 8ULL * 248320 * sizeof(float));
        printf("\n5. LM Head Q6_K [248320x2048] (%.1f MB):\n", wbytes / 1e6);
        for (int M : {1, 2, 4, 8}) {
            double us = time_us(s, 4, 20, [&]() {
                fc_gemv_q8_1(w, 14, qx, x_f32, logits, M, 248320, 2048, s);
            });
            printf("    M=%d | %7.1f us (%5.1f GB/s)\n", M, us, (wbytes / 1e9) / (us / 1e6));
        }
        hipFree(w); hipFree(logits);
    }

    // 6. MoE Gate+Up & MoE Down (256 experts in VRAM, realistic 52 unique experts @ M=8)
    {
        printf("\n6. MoE Kernels (256 experts in VRAM, realistic routing: 8 uniq@M=1, 52 uniq@M=8):\n");
        const int n_exp = 256, inter = 512, K = 2048, N = 2048, top_k = 8;
        int32_t h_ids[64];
        float h_wts[64];
        // Realistic: first 52 slots unique (0..51), remaining 12 repeat (0..11) -> 52 unique experts at M=8!
        for (int i = 0; i < 64; ++i) { h_ids[i] = (i < 52) ? (i * 4) % 256 : ((i - 52) * 4) % 256; h_wts[i] = 0.125f; }
        int32_t* d_ids = nullptr; float *d_wts = nullptr, *d_h = nullptr, *d_shexp = nullptr, *d_sg = nullptr, *d_sc = nullptr;
        void* d_qh = nullptr;
        hipMalloc(&d_ids, 64 * sizeof(int32_t)); hipMemcpy(d_ids, h_ids, sizeof(h_ids), hipMemcpyHostToDevice);
        hipMalloc(&d_wts, 64 * sizeof(float));   hipMemcpy(d_wts, h_wts, sizeof(h_wts), hipMemcpyHostToDevice);
        hipMalloc(&d_h, 64 * inter * sizeof(float)); hipMemset(d_h, 0, 64 * inter * sizeof(float));
        hipMalloc(&d_qh, 64 * (inter / 32) * 36);    hipMemset(d_qh, 0, 64 * (inter / 32) * 36);
        hipMalloc(&d_shexp, 8 * N * sizeof(float));  hipMemset(d_shexp, 0, 8 * N * sizeof(float));
        hipMalloc(&d_sg, K * sizeof(float));         hipMemset(d_sg, 0, K * sizeof(float));
        hipMalloc(&d_sc, 8 * sizeof(float));

        // 6a. UD-Q4_K_XL MoE: Q4_K gate+up (type 12), Q5_K down (type 13)
        size_t q4k_rb = (K / 256) * 144;
        size_t q5k_rb = (inter / 256) * 176;
        void *wg = nullptr, *wu = nullptr, *wd = nullptr;
        hipMalloc(&wg, (size_t)n_exp * inter * q4k_rb); hipMemset(wg, 0, (size_t)n_exp * inter * q4k_rb);
        hipMalloc(&wu, (size_t)n_exp * inter * q4k_rb); hipMemset(wu, 0, (size_t)n_exp * inter * q4k_rb);
        hipMalloc(&wd, (size_t)n_exp * N * q5k_rb);     hipMemset(wd, 0, (size_t)n_exp * N * q5k_rb);
        for (int M : {1, 2, 4, 8}) {
            int uniq = std::min(M * 8, 52);
            double gu_bytes = (double)uniq * inter * q4k_rb * 2.0;
            double dn_bytes = (double)uniq * N * q5k_rb;
            double gu_us = time_us(s, 6, 30, [&]() {
                fc_moe_gate_up_swiglu_q8_1(wg, 12, wu, 12, qx, x_f32, d_ids, d_h, d_qh, M, top_k, inter, K, s);
            });
            double dn_us = time_us(s, 6, 30, [&]() {
                fc_moe_down_combine_q8_1(wd, 13, d_qh, d_h, d_ids, d_wts, d_shexp, d_sg, x_f32, d_sc, y_f32, M, top_k, N, inter, K, s);
            });
            printf("  UD-Q4 M=%d (%2d uniq) | gate_up Q4_K: %6.1f us (%5.1f GB/s) | down Q5_K: %6.1f us (%5.1f GB/s) | 40L=%5.2f ms\n",
                   M, uniq, gu_us, (gu_bytes/1e9)/(gu_us/1e6), dn_us, (dn_bytes/1e9)/(dn_us/1e6), 40.0*(gu_us+dn_us)/1000.0);
        }
        hipFree(wg); hipFree(wu); hipFree(wd);

        // 6b. Q8_0 MoE: Q8_0 gate+up (type 8), Q8_0 down (type 8)
        size_t q8_gu_rb = (K / 32) * 34;
        size_t q8_dn_rb = (inter / 32) * 34;
        hipMalloc(&wg, (size_t)n_exp * inter * q8_gu_rb); hipMemset(wg, 0, (size_t)n_exp * inter * q8_gu_rb);
        hipMalloc(&wu, (size_t)n_exp * inter * q8_gu_rb); hipMemset(wu, 0, (size_t)n_exp * inter * q8_gu_rb);
        hipMalloc(&wd, (size_t)n_exp * N * q8_dn_rb);     hipMemset(wd, 0, (size_t)n_exp * N * q8_dn_rb);
        for (int M : {1, 2, 4, 8}) {
            int uniq = std::min(M * 8, 52);
            double gu_bytes = (double)uniq * inter * q8_gu_rb * 2.0;
            double dn_bytes = (double)uniq * N * q8_dn_rb;
            double gu_us = time_us(s, 6, 30, [&]() {
                fc_moe_gate_up_swiglu_q8_1(wg, 8, wu, 8, qx, x_f32, d_ids, d_h, d_qh, M, top_k, inter, K, s);
            });
            double dn_us = time_us(s, 6, 30, [&]() {
                fc_moe_down_combine_q8_1(wd, 8, d_qh, d_h, d_ids, d_wts, d_shexp, d_sg, x_f32, d_sc, y_f32, M, top_k, N, inter, K, s);
            });
            printf("  Q8_0  M=%d (%2d uniq) | gate_up Q8_0: %6.1f us (%5.1f GB/s) | down Q8_0: %6.1f us (%5.1f GB/s) | 40L=%5.2f ms\n",
                   M, uniq, gu_us, (gu_bytes/1e9)/(gu_us/1e6), dn_us, (dn_bytes/1e9)/(dn_us/1e6), 40.0*(gu_us+dn_us)/1000.0);
        }
        hipFree(wg); hipFree(wu); hipFree(wd);
        hipFree(d_ids); hipFree(d_wts); hipFree(d_h); hipFree(d_qh); hipFree(d_shexp); hipFree(d_sg); hipFree(d_sc);
    }

    hipFree(x_f32); hipFree(y_f32); hipFree(qx);
    hipStreamDestroy(s);
    return 0;
}

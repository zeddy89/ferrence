#include "ferrence_cuda.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

static void bench(const char* name, int dev, double bytes, int iters, void (*fn)(cudaStream_t, void*, float*, float*)) {
    cudaSetDevice(dev);
    cudaStream_t s; cudaStreamCreate(&s);
    void* w; float* x; float* y;
    cudaMalloc(&w, (size_t)bytes + 4096);
    cudaMalloc(&x, 16384 * sizeof(float));
    cudaMalloc(&y, 262144 * sizeof(float));
    cudaMemset(w, 0, (size_t)bytes + 4096);
    cudaMemset(x, 0, 16384 * sizeof(float));
    for (int i = 0; i < 10; ++i) fn(s, w, x, y);
    cudaStreamSynchronize(s);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, s);
    for (int i = 0; i < iters; ++i) fn(s, w, x, y);
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    double us = (ms * 1000.0) / iters;
    double gbps = (bytes / 1e9) / (us / 1e6);
    printf("  GPU%d %-28s %7.2f us  (%6.1f GB/s)\n", dev, name, us, gbps);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(w); cudaFree(x); cudaFree(y); cudaStreamDestroy(s);
}

static void f_hc_down(cudaStream_t s, void* w, float* x, float* y) { fc_gemv(w, 8, x, y, 1, 260, 8192, s); }
static void f_hc_up(cudaStream_t s, void* w, float* x, float* y)   { fc_gemv(w, 8, x, y, 1, 8192, 256, s); }
static void f_qkvz(cudaStream_t s, void* w, float* x, float* y)    { fc_gemv(w, 8, x, y, 1, 12288, 2048, s); }
static void f_ssm_out(cudaStream_t s, void* w, float* x, float* y) { fc_gemv(w, 8, x, y, 1, 2048, 4096, s); }
static void f_attn_q(cudaStream_t s, void* w, float* x, float* y)  { fc_gemv(w, 8, x, y, 1, 8192, 2048, s); }
static void f_attn_k(cudaStream_t s, void* w, float* x, float* y)  { fc_gemv(w, 8, x, y, 1, 512, 2048, s); }
static void f_router(cudaStream_t s, void* w, float* x, float* y)  { fc_gemv(w, 0, x, y, 1, 256, 2048, s); }
static void f_lm_head(cudaStream_t s, void* w, float* x, float* y) { fc_gemv(w, 14, x, y, 1, 248320, 2048, s); }

int main() {
    printf("=== V1 KERNEL BANDWIDTH MICROBENCHMARK ===\n");
    for (int dev : {1, 0}) {
        bench("hc_down Q8_0 [260x8192]", dev, 260.0*256*34, 400, f_hc_down);
        bench("hc_up   Q8_0 [8192x256]", dev, 8192.0*8*34,  400, f_hc_up);
        bench("qkvz    Q8_0 [12288x2048]", dev, 12288.0*64*34, 200, f_qkvz);
        bench("ssm_out Q8_0 [2048x4096]", dev, 2048.0*128*34, 200, f_ssm_out);
        bench("attn_q  Q8_0 [8192x2048]", dev, 8192.0*64*34, 200, f_attn_q);
        bench("attn_k  Q8_0 [512x2048]",  dev, 512.0*64*34,  400, f_attn_k);
        bench("router  F32  [256x2048]",  dev, 256.0*2048*4, 400, f_router);
        if (dev == 0) bench("lm_head Q6_K [248320x2048]", dev, 248320.0*8*210, 50, f_lm_head);
    }
    return 0;
}

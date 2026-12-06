#include "ferrence_cuda.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

static void bench_uncached(int dev, const char* name, int dt, int N, int K, size_t rb) {
    cudaSetDevice(dev);
    cudaStream_t s; cudaStreamCreate(&s);
    size_t mat_bytes = (size_t)N * rb;
    // Allocate >= 320 MB worth of distinct matrices so NOTHING fits in 64 MiB L2!
    int copies = (int)((320ULL * 1024 * 1024 + mat_bytes - 1) / mat_bytes);
    if (copies < 2) copies = 2;
    size_t tot = (size_t)copies * mat_bytes;
    uint8_t* W; float* x; float* y;
    cudaMalloc(&W, tot);
    cudaMalloc(&x, (size_t)K * 4);
    cudaMalloc(&y, (size_t)N * 4);
    cudaMemset(W, 0, tot);
    cudaMemset(x, 0, (size_t)K * 4);

    // Warmup
    for (int i = 0; i < copies; ++i) fc_gemv(W + (size_t)i * mat_bytes, dt, x, y, 1, N, K, s);
    cudaStreamSynchronize(s);

    int rounds = 4;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, s);
    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < copies; ++i) {
            fc_gemv(W + (size_t)i * mat_bytes, dt, x, y, 1, N, K, s);
        }
    }
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    double per_call_us = (ms * 1000.0) / (rounds * copies);
    double gbps = (mat_bytes / 1e9) / (per_call_us / 1e6);
    printf("  GPU%d %-26s %7.2f us  (%6.1f GB/s uncached DRAM)\n", dev, name, per_call_us, gbps);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(W); cudaFree(x); cudaFree(y); cudaStreamDestroy(s);
}

int main() {
    for (int dev : {1, 0}) {
        printf("=== GPU %d TRUE UNCACHED DRAM GEMV BW ===\n", dev);
        bench_uncached(dev, "Q8_0 [12288x2048] (26.7MB)", 8,  12288, 2048, (2048/32)*34);
        bench_uncached(dev, "Q8_0 [2048x4096]  ( 8.9MB)", 8,  2048,  4096, (4096/32)*34);
        bench_uncached(dev, "Q8_0 [260x8192]   ( 2.3MB)", 8,  260,   8192, (8192/32)*34);
        bench_uncached(dev, "Q4_K [4096x2048]  ( 4.7MB)", 12, 4096,  2048, (2048/256)*144);
        bench_uncached(dev, "Q5_K [4096x2048]  ( 5.8MB)", 13, 4096,  2048, (2048/256)*176);
        bench_uncached(dev, "Q6_K [248320x2048](417MB)",  14, 248320,2048, (2048/256)*210);
    }
    return 0;
}

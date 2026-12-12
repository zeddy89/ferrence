// nvcc -O3 --use_fast_math -arch=sm_89 -Icuda scripts/test_fp4_unpack.cu -o test_fp4_unpack
#include "basalt_kernels.cuh"
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void unpack(uint32_t *out) {
    __half2 x = fc_e2m1x2_to_h2(static_cast<uint8_t>(threadIdx.x));
    out[threadIdx.x] = __half_as_ushort(x.x) | (uint32_t(__half_as_ushort(x.y)) << 16);
}

// Vary both words so every possible two-byte input occurs at each position.
__global__ void check_groups(int *bad) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t q[] = { i | ((i ^ 0xa55au) << 16), (i << 16) | (i ^ 0xffffu) };
    __half2 w[8];
    fc_nvfp4_decode_h2(q[0], q[1], w);
    for (int j = 0; j < 8; ++j) {
        const __half2 ref = fc_e2m1x2_to_h2(uint8_t(q[j/4] >> (8 * (j % 4))));
        if (__half_as_ushort(w[j].x) != __half_as_ushort(ref.x) ||
            __half_as_ushort(w[j].y) != __half_as_ushort(ref.y)) atomicAdd(bad, 1);
    }
}

int main(int argc, char **argv) {
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    CHECK(cudaSetDevice(device));
    uint32_t *buf, out[256];
    CHECK(cudaMalloc(&buf, sizeof(out)));
    unpack<<<1, 256>>>(buf);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(out, buf, sizeof(out), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(buf));
    const float lut[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                         -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    for (int i = 0; i < 256; ++i) {
        const __half_raw a = __float2half_rn(lut[i & 15]);
        const __half_raw b = __float2half_rn(lut[i >> 4]);
        uint32_t expected = a.x | (uint32_t(b.x) << 16);
        if (out[i] != expected) {
            std::fprintf(stderr, "%02x: expected %08x, got %08x\n", i, expected, out[i]);
            return 1;
        }
    }
    int *bad, mismatches;
    CHECK(cudaMalloc(&bad, sizeof(int)));
    CHECK(cudaMemset(bad, 0, sizeof(int)));
    check_groups<<<256, 256>>>(bad);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(&mismatches, bad, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(bad));
    if (mismatches) {
        std::fprintf(stderr, "%d grouped unpack errors\n", mismatches);
        return 1;
    }
    std::printf("GPU %d: all 256 pairs and 65536 packed groups match, including signed zeros\n", device);
}

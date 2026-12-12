#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <float.h>
#include <stdint.h>
#include <math.h>

// RDNA 3.5 (gfx1151) native Wave32 4-way int8/uint8 hardware dot product (v_dot4_i32_iu8)
static __device__ __forceinline__ int fc_dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}
static __device__ __forceinline__ int fc_udot4_su(int u_a, int s_b, int c) {
    return __builtin_amdgcn_sudot4(false, u_a, true, s_b, c, false);
}
#define __dp4a(a, b, c) fc_dp4a((a), (b), (c))
#define __shfl_xor_sync(mask, ...) __shfl_xor(__VA_ARGS__)

// Native Wave32 warp shuffle (gfx1151 warpSize == 32)

// Bit-exact uint16 -> __half helper
static __device__ __forceinline__ __half fc_ushort_as_half(uint16_t u) {
    union { uint16_t u16; __half h; } cvt;
    cvt.u16 = u;
    return cvt.h;
}
#define __ushort_as_half(u) fc_ushort_as_half((uint16_t)(u))

// CUDA runtime API -> HIP runtime API thin compatibility layer for kernel translation units
#define cudaError_t               hipError_t
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaSuccess               hipSuccess
#define cudaStream_t              hipStream_t
#define cudaEvent_t               hipEvent_t
#define cudaGraph_t               hipGraph_t
#define cudaGraphExec_t           hipGraphExec_t
#define cudaGetDevice             hipGetDevice
#define cudaSetDevice             hipSetDevice
#define cudaMalloc                hipMalloc
#define cudaFree                  hipFree
#define cudaMemcpy                hipMemcpy
#define cudaMemcpyAsync           hipMemcpyAsync
#define cudaMemcpyDeviceToDevice  hipMemcpyDeviceToDevice
#define cudaMemcpyHostToDevice    hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost    hipMemcpyDeviceToHost
#define cudaMemset                hipMemset
#define cudaMemsetAsync           hipMemsetAsync
#define cudaGetLastError          hipGetLastError

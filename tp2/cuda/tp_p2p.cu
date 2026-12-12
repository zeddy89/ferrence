#include "ferrence_cuda.h"
#include "quant_common.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

// ======================== GPU-SIDE P2P ALLREDUCE (CUDA-GRAPH SAFE) ========================

// Exact commutative FP32 P2P AllReduce:
// 1 CTA x 512 threads: push local -> peer_recv[slot], threadfence_system, atomicExch_system(peer_flag, gen),
// acquire-spin on local my_flag >= gen (zero PCIe read traffic!), then local += my_recv[slot].
// Because f32(a) + f32(b) == f32(b) + f32(a), both GPUs produce BIT-IDENTICAL results!
__global__ void k_tp_allreduce_f32(
    float* __restrict__ local_buf,
    float* __restrict__ peer_recv_base,
    const float* __restrict__ my_recv_base,
    uint32_t* __restrict__ peer_flag,
    const uint32_t* __restrict__ my_flag,
    const uint32_t* __restrict__ d_epoch,
    int n, int max_n
) {
    const uint32_t gen = *d_epoch;
    const int slot = (int)(gen & 1u);
    float* peer_dst = peer_recv_base + (size_t)slot * max_n;
    const float* my_src = my_recv_base + (size_t)slot * max_n;

    const int n4 = n >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        ((float4*)peer_dst)[i] = ((const float4*)local_buf)[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_flag), "r"(gen) : "memory");
        uint32_t cur = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(my_flag));
        } while (cur < gen);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 a = ((const float4*)local_buf)[i];
        float4 b = ((const float4*)my_src)[i];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        ((float4*)local_buf)[i] = a;
    }
}

// BF16-wire exact-commutative P2P AllReduce (HALF the PCIe bytes for M=2..8!):
// Both GPUs round their local value to BF16 before pushing AND before adding, so
// f32(bf16(a)) + f32(bf16(b)) == f32(bf16(b)) + f32(bf16(a)) is BIT-IDENTICAL on both GPUs!
__global__ void k_tp_allreduce_bf16_wire(
    float* __restrict__ local_buf,
    uint16_t* __restrict__ peer_recv_base,
    const uint16_t* __restrict__ my_recv_base,
    uint32_t* __restrict__ peer_flag,
    const uint32_t* __restrict__ my_flag,
    const uint32_t* __restrict__ d_epoch,
    int n, int max_n
) {
    const uint32_t gen = *d_epoch;
    const int slot = (int)(gen & 1u);
    uint16_t* peer_dst = peer_recv_base + (size_t)slot * max_n;
    const uint16_t* my_src = my_recv_base + (size_t)slot * max_n;

    const int n4 = n >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 a = ((const float4*)local_buf)[i];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&b0);
        pack.y = *reinterpret_cast<const uint32_t*>(&b1);
        ((uint2*)peer_dst)[i] = pack;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_flag), "r"(gen) : "memory");
        uint32_t cur = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(my_flag));
        } while (cur < gen);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 a = ((const float4*)local_buf)[i];
        // Round local to BF16 too so both GPUs compute exact commutative bf16(a) + bf16(b)
        const __nv_bfloat162 a0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 a1 = __floats2bfloat162_rn(a.z, a.w);
        const float2 fa0 = __bfloat1622float2(a0);
        const float2 fa1 = __bfloat1622float2(a1);
        const uint2 p = ((const uint2*)my_src)[i];
        const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
        const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
        float4 out;
        out.x = fa0.x + fb0.x;
        out.y = fa0.y + fb0.y;
        out.z = fa1.x + fb1.x;
        out.w = fa1.y + fb1.y;
        ((float4*)local_buf)[i] = out;
    }
}

__global__ void k_tp_inc_epoch(uint32_t* d_epoch) {
    if (threadIdx.x == 0) (*d_epoch)++;
}


// Zero-event multi-CTA SM P2P prefill AllReduce (exact-commutative BF16 wire, double-buffered in pf_buf!).
// Eliminates cudaMemcpyPeerAsync DMA handoffs, 4x cudaEventRecord/Wait, and separate pack/add launches!
__global__ void k_tp_pf_allreduce_bf16_sm(
    float* __restrict__ local_buf,
    uint16_t* __restrict__ peer_recv,
    const uint16_t* __restrict__ my_recv,
    uint32_t* __restrict__ local_done,
    uint32_t* __restrict__ peer_flag,
    const uint32_t* __restrict__ my_flag,
    uint32_t gen, int n, int n_blocks
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = n_blocks * blockDim.x;
    const int n4 = n >> 2;
    for (int i = tid; i < n4; i += stride) {
        const float4 a = reinterpret_cast<const float4*>(local_buf)[i];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&b0);
        pack.y = *reinterpret_cast<const uint32_t*>(&b1);
        reinterpret_cast<uint2*>(peer_recv)[i] = pack;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t done = atomicAdd(local_done, 1u) + 1u;
        if (done == (uint32_t)n_blocks) {
            *local_done = 0u;
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_flag), "r"(gen) : "memory");
        }
        uint32_t cur = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(my_flag));
        } while (cur < gen);
    }
    __syncthreads();
    for (int i = tid; i < n4; i += stride) {
        const float4 a = reinterpret_cast<const float4*>(local_buf)[i];
        const __nv_bfloat162 a0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 a1 = __floats2bfloat162_rn(a.z, a.w);
        const float2 fa0 = __bfloat1622float2(a0);
        const float2 fa1 = __bfloat1622float2(a1);
        const uint2 p = reinterpret_cast<const uint2*>(my_recv)[i];
        const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
        const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
        reinterpret_cast<float4*>(local_buf)[i] = make_float4(
            fa0.x + fb0.x, fa0.y + fb0.y, fa1.x + fb1.x, fa1.y + fb1.y
        );
    }
}

// Mapped host buffers on non-peer GPUs use PCIe in both directions.
// While writing stripe S, consume the peer's completed stripe S-1.
// The first and last launches only send and only receive, respectively.
static __global__ void k_tp_pf_exchange_stripe(
    float* __restrict__ buf, uint2* __restrict__ send,
    const uint2* __restrict__ recv, int start, int chunk, int n4
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= chunk) return;
    const int prev = start - chunk + i;
    const int next = start + i;
    uint2 p;
    if (prev >= 0 && prev < n4) p = recv[prev];
    if (next < n4) {
        const float4 a = reinterpret_cast<const float4*>(buf)[next];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        send[next] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }
    if (prev >= 0 && prev < n4) {
        const float4 a = reinterpret_cast<const float4*>(buf)[prev];
        const float2 fa0 = __bfloat1622float2(__floats2bfloat162_rn(a.x, a.y));
        const float2 fa1 = __bfloat1622float2(__floats2bfloat162_rn(a.z, a.w));
        const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
        const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
        reinterpret_cast<float4*>(buf)[prev] = make_float4(
            fa0.x + fb0.x, fa0.y + fb0.y, fa1.x + fb1.x, fa1.y + fb1.y);
    }
}

// Optional host-staged prefill transport. Each group of eight lanes owns
// 32 consecutive floats and transmits 32 signed bytes plus one float scale.
// Round the local copy on send so both devices add the same two operands.
// The normal BF16 buffers have room for the packed words and the scale tail.
static __global__ void k_tp_pf_exchange_q8_stripe(
    float4* __restrict__ buf, uint32_t* __restrict__ send,
    const uint32_t* __restrict__ recv, int start, int chunk, int n4
) {
    // Each CTA packs 256 words, with one scale per group of eight words.
    // One warp exchanges all 32 scales as contiguous PCIe transactions.
    // The last CTA must participate in the barrier even for a short stripe.
    __shared__ float scales_in[32], scales_out[32];
    const int tid = threadIdx.x;
    const int base = blockIdx.x * blockDim.x;
    const int i = base + tid;
    const int prev = start - chunk + i;
    const int next = start + i;
    const int group = base + tid * 8;
    const int src = start - chunk + group;
    const int dst = start + group;
    const bool scale_lane = tid < 32 && group < chunk;
    const bool receive = i < chunk && prev >= 0 && prev < n4;
    uint32_t peer = 0;
    if (receive) peer = recv[prev];
    if (scale_lane && src >= 0 && src < n4)
        scales_in[tid] = __uint_as_float(recv[n4 + (src >> 3)]);
    __syncthreads();
    const float peer_scale = receive ? scales_in[tid >> 3] : 0.f;
    if (i < chunk && next < n4) {
        const float4 a = buf[next];
        float mag = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        const unsigned mask = 0xffu << (threadIdx.x & 24);
#pragma unroll
        for (int shift = 4; shift; shift >>= 1)
            mag = fmaxf(mag, __shfl_xor_sync(mask, mag, shift, 8));
        const float scale = mag * (1.f / 127.f);
        const float inv = mag > 0.f ? 127.f / mag : 0.f;
        const int x = __float2int_rn(a.x * inv);
        const int y = __float2int_rn(a.y * inv);
        const int z = __float2int_rn(a.z * inv);
        const int w = __float2int_rn(a.w * inv);
        send[next] = (x & 255u) | ((y & 255u) << 8) | ((z & 255u) << 16) | ((w & 255u) << 24);
        if (!(tid & 7)) scales_out[tid >> 3] = scale;
        buf[next] = make_float4(__fmul_rn(x, scale), __fmul_rn(y, scale),
                                __fmul_rn(z, scale), __fmul_rn(w, scale));
    }
    __syncthreads();
    if (scale_lane && dst < n4)
        send[n4 + (dst >> 3)] = __float_as_uint(scales_out[tid]);
    if (receive) {
        const float4 a = buf[prev];
        // An implicit fused multiply-add here would cause rank divergence.
        buf[prev] = make_float4(
            a.x + __fmul_rn((int8_t)peer, peer_scale),
            a.y + __fmul_rn((int8_t)(peer >> 8), peer_scale),
            a.z + __fmul_rn((int8_t)(peer >> 16), peer_scale),
            a.w + __fmul_rn((int8_t)(peer >> 24), peer_scale));
    }
}

static int tp_pf_exchange_host(
    float* buf0, float* buf1, int n, const FcTpComm* c,
    cudaStream_t s0, cudaStream_t s1, int slot
) {
    static const int stripes = [] {
        const char* e = getenv("FERRENCE_PF_STRIPES");
        const int v = e ? atoi(e) : 4;
        return (v == 2 || v == 8 || v == 16) ? v : 4;
    }();
    static const bool enable_q8 = [] {
        const char* e = getenv("FERRENCE_PF_AR_Q8");
        return e && e[0] == '1';
    }();
    const bool q8 = enable_q8 && (n & 31) == 0;
    const int n4 = n / 4;
    const int chunk = ((n4 + stripes - 1) / stripes + 7) & ~7;
    const size_t offset = (size_t)slot * (c->max_pf_n / 4);
    uint2* recv[2] = {
        static_cast<uint2*>(c->pf_buf[0]) + offset,
        static_cast<uint2*>(c->pf_buf[1]) + offset,
    };
    const cudaStream_t streams[2] = {s0, s1};
    float* bufs[2] = {buf0, buf1};
    for (int step = 0; step <= stripes; ++step) {
        for (int r = 0; r < 2; ++r) {
            cudaError_t e = cudaSetDevice(c->dev[r]);
            if (e != cudaSuccess) return (int)e;
            const cudaStream_t stream = streams[r];
            if (step > 0) {
                e = cudaStreamWaitEvent(stream, (cudaEvent_t)c->ev_pf[1-r], 0);
                if (e != cudaSuccess) return (int)e;
            }
            if (q8) {
                k_tp_pf_exchange_q8_stripe<<<(chunk + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<float4*>(bufs[r]), reinterpret_cast<uint32_t*>(recv[1-r]),
                    reinterpret_cast<const uint32_t*>(recv[r]), step * chunk, chunk, n4
                );
            } else {
                k_tp_pf_exchange_stripe<<<(chunk + 255) / 256, 256, 0, stream>>>(
                    bufs[r], recv[1-r], recv[r], step * chunk, chunk, n4
                );
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) return (int)e;
        }
        // Both waits must bind to the previous recordings before either
        // event is reused. Alternating buffers protect the final reads.
        if (step < stripes) {
            for (int r = 0; r < 2; ++r) {
                cudaError_t e = cudaSetDevice(c->dev[r]);
                if (e != cudaSuccess) return (int)e;
                e = cudaEventRecord((cudaEvent_t)c->ev_pf[r], streams[r]);
                if (e != cudaSuccess) return (int)e;
            }
        }
    }
    return 0;
}

static uint32_t g_pf_sm_ar_gen = 0;
static int g_pf_sm_ar_blocks = 48;
static uint32_t* g_pf_local_done[2] = { nullptr, nullptr };
static int g_tp_host_comm = 0;

__global__ void k_tp_pack_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n >> 2;
    if (i < n4) {
        const float4 a = reinterpret_cast<const float4*>(src)[i];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&b0);
        pack.y = *reinterpret_cast<const uint32_t*>(&b1);
        reinterpret_cast<uint2*>(dst)[i] = pack;
    }
}

__global__ void k_tp_add_bf16_comm(float* __restrict__ local_buf, const uint16_t* __restrict__ peer_bf16, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n >> 2;
    if (i < n4) {
        const float4 a = reinterpret_cast<const float4*>(local_buf)[i];
        const __nv_bfloat162 a0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 a1 = __floats2bfloat162_rn(a.z, a.w);
        const float2 fa0 = __bfloat1622float2(a0);
        const float2 fa1 = __bfloat1622float2(a1);
        const uint2 p = reinterpret_cast<const uint2*>(peer_bf16)[i];
        const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
        const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
        float4 out;
        out.x = fa0.x + fb0.x;
        out.y = fa0.y + fb0.y;
        out.z = fa1.x + fb1.x;
        out.w = fa1.y + fb1.y;
        reinterpret_cast<float4*>(local_buf)[i] = out;
    }
}

__global__ void k_tp_add_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        float4 a = *(const float4*)(dst + i);
        float4 b = *(const float4*)(src + i);
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        *(float4*)(dst + i) = a;
    } else {
        for (int j = i; j < n && j < i + 4; ++j) dst[j] += src[j];
    }
}

// OPT-D8: 2-stage 256-CTA float4 split-V argmax (reduces 152 us -> ~12 us!)
static constexpr int AM_SPLITS = 32;
static float*   g_am_val[8] = { nullptr };
static int32_t* g_am_idx[8] = { nullptr };

static void ensure_am_scratch(int dev) {
    if (dev >= 0 && dev < 8 && g_am_val[dev] == nullptr) {
        cudaSetDevice(dev);
        cudaMalloc(&g_am_val[dev], 8 * AM_SPLITS * sizeof(float));
        cudaMalloc(&g_am_idx[dev], 8 * AM_SPLITS * sizeof(int32_t));
    }
}

__global__ void k_argmax_val_split_p1(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int n_vocab, int id_offset
) {
    const int sp = blockIdx.x;   // 0..31
    const int tok = blockIdx.y;  // 0..M-1
    const int tid = threadIdx.x; // 0..255
    const float* row = logits + (size_t)tok * n_vocab;

    const int chunk = ((n_vocab + AM_SPLITS - 1) / AM_SPLITS + 3) & ~3;
    const int lo = sp * chunk;
    const int hi = min(n_vocab, lo + chunk);

    float best_v = -FLT_MAX;
    int best_i = lo;
    const int hi4 = hi & ~3;
    for (int i = lo + tid * 4; i < hi4; i += 256 * 4) {
        const float4 v = *(const float4*)(row + i);
        if (v.x > best_v) { best_v = v.x; best_i = i; }
        if (v.y > best_v) { best_v = v.y; best_i = i + 1; }
        if (v.z > best_v) { best_v = v.z; best_i = i + 2; }
        if (v.w > best_v) { best_v = v.w; best_i = i + 3; }
    }
    for (int i = hi4 + tid; i < hi; i += 256) {
        const float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_v, off);
        int oi   = __shfl_xor_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0]; int bi = s_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) { bv = s_v[w]; bi = s_i[w]; }
        }
        part_vals[tok * AM_SPLITS + sp] = bv;
        part_ids[tok * AM_SPLITS + sp] = bi + id_offset;
    }
}

__global__ void k_argmax_val_split_p2(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids
) {
    const int tok = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    float bv = part_vals[tok * AM_SPLITS + lane];
    int bi   = part_ids[tok * AM_SPLITS + lane];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, bv, off);
        int oi   = __shfl_xor_sync(0xffffffff, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        out_vals[tok] = bv;
        out_ids[tok] = bi;
    }
}

// Per-row argmax returning BOTH max value and argmax index (for 2-GPU vocab-sharded lm_head!)
// Grid: (M), Block: (256)
__global__ void k_argmax_val_batch_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int n_vocab,
    int id_offset
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)tok * n_vocab;

    float best_v = -FLT_MAX;
    int best_i = 0;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, best_v, off);
        const int oi = __shfl_xor_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float s_v[8];
    __shared__ int s_i[8];
    if ((tid & 31) == 0) {
        s_v[tid >> 5] = best_v;
        s_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0];
        int bi = s_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) { bv = s_v[w]; bi = s_i[w]; }
        }
        out_vals[tok] = bv;
        out_ids[tok] = bi + id_offset;
    }
}


// ======================== OPT-C2a: 512-THREAD 4-BARRIER FUSED PER-TOKEN P2P ALLREDUCE + HC_COMBINE + NORM_BF16 ========================
// Grid: (M), Block: (512) -> 16 warps/CTA, 1 float4/thread, ALL 4 streams normed in 1 single barrier!
template <bool BF16_WIRE>
__global__ void k_tp_allreduce_hc_combine_norm_f16(
    const float* __restrict__ local_block_out, // [M, 2048]
    float* __restrict__ res_hc,                // [M, 4, 2048]
    const float* __restrict__ inject,          // [M, 4]
    const float* __restrict__ next_hc_norm,    // [4, 2048] or nullptr
    float* __restrict__ xn_out,                // [M, 4, 2048] or nullptr
    __nv_bfloat16* __restrict__ xn_f16_out,    // [M, 4, 2048] or nullptr
    float* __restrict__ tap_out,               // [M, n_taps, 2048] or nullptr
    int n_taps, int tap_idx,
    void* __restrict__ peer_recv_base,
    const void* __restrict__ my_recv_base,
    uint32_t* __restrict__ peer_flag_site,     // [8]
    const uint32_t* __restrict__ my_flag_site, // [8]
    const uint32_t* __restrict__ d_epoch,
    int max_n, float eps
) {
    const int tok = blockIdx.x;  // 0..M-1
    const int tid = threadIdx.x; // 0..511 (1 float4 = 4 floats/thread -> 2048 floats!)
    const int lane = tid & 31;
    const int wid = tid >> 5;    // 0..15
    const uint32_t gen = *d_epoch;
    const int slot = (int)(gen & 1u);

    const float4 a0 = reinterpret_cast<const float4*>(local_block_out + (size_t)tok * 2048)[tid];

    if (BF16_WIRE) {
        uint2* pdst = reinterpret_cast<uint2*>(((uint16_t*)peer_recv_base) + (size_t)slot * max_n + (size_t)tok * 2048);
        __nv_bfloat162 b00 = __floats2bfloat162_rn(a0.x, a0.y);
        __nv_bfloat162 b01 = __floats2bfloat162_rn(a0.z, a0.w);
        pdst[tid] = make_uint2(*reinterpret_cast<const uint32_t*>(&b00), *reinterpret_cast<const uint32_t*>(&b01));
    } else {
        float4* pdst = reinterpret_cast<float4*>(((float*)peer_recv_base) + (size_t)slot * max_n + (size_t)tok * 2048);
        pdst[tid] = a0;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_flag_site + tok), "r"(gen) : "memory");
        uint32_t cur = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(my_flag_site + tok));
        } while (cur < gen);
    }
    __syncthreads();

    float4 s0;
    if (BF16_WIRE) {
        const uint2 p0 = reinterpret_cast<const uint2*>(((const uint16_t*)my_recv_base) + (size_t)slot * max_n + (size_t)tok * 2048)[tid];
        const float2 fa00 = __bfloat1622float2(__floats2bfloat162_rn(a0.x, a0.y));
        const float2 fa01 = __bfloat1622float2(__floats2bfloat162_rn(a0.z, a0.w));
        const float2 fb00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p0.x));
        const float2 fb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p0.y));
        s0 = make_float4(fa00.x + fb00.x, fa00.y + fb00.y, fa01.x + fb01.x, fa01.y + fb01.y);
    } else {
        const float4 b0 = reinterpret_cast<const float4*>(((const float*)my_recv_base) + (size_t)slot * max_n + (size_t)tok * 2048)[tid];
        s0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
    }

    const float4 inj4 = *reinterpret_cast<const float4*>(inject + (size_t)tok * 4);
    const float wc[4] = {
        2.0f * fc_sigmoid(inj4.x),
        2.0f * fc_sigmoid(inj4.y),
        2.0f * fc_sigmoid(inj4.z),
        2.0f * fc_sigmoid(inj4.w)
    };

    float4 r[4];
    __shared__ float s_wsum[4][16];
    __shared__ float s_inv[4];

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float w = wc[c];
        float4* rp = reinterpret_cast<float4*>(res_hc + ((size_t)tok * 4 + c) * 2048);
        float4 rv = rp[tid];
        rv.x += s0.x * w; rv.y += s0.y * w; rv.z += s0.z * w; rv.w += s0.w * w;
        rp[tid] = rv;
        r[c] = rv;
        if (next_hc_norm != nullptr) {
            float ss = fc_warp_sum(rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w);
            if (lane == 0) s_wsum[c][wid] = ss;
        }
    }

    if (tap_out != nullptr) {
        float4 mean0;
        mean0.x = (r[0].x + r[1].x + r[2].x + r[3].x) * 0.25f;
        mean0.y = (r[0].y + r[1].y + r[2].y + r[3].y) * 0.25f;
        mean0.z = (r[0].z + r[1].z + r[2].z + r[3].z) * 0.25f;
        mean0.w = (r[0].w + r[1].w + r[2].w + r[3].w) * 0.25f;
        reinterpret_cast<float4*>(tap_out + ((size_t)tok * n_taps + tap_idx) * 2048)[tid] = mean0;
    }

    if (next_hc_norm != nullptr) {
        __syncthreads();
        if (tid < 4) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) tot += s_wsum[tid][w];
            s_inv[tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float inv = s_inv[c];
            const float4 nw = reinterpret_cast<const float4*>(next_hc_norm + (size_t)c * 2048)[tid];
            const float4 x0 = make_float4(r[c].x * inv * nw.x, r[c].y * inv * nw.y, r[c].z * inv * nw.z, r[c].w * inv * nw.w);
            reinterpret_cast<float4*>(xn_out + ((size_t)tok * 4 + c) * 2048)[tid] = x0;
            if (xn_f16_out != nullptr) {
                __nv_bfloat162 h00 = __floats2bfloat162_rn(x0.x, x0.y);
                __nv_bfloat162 h01 = __floats2bfloat162_rn(x0.z, x0.w);
                reinterpret_cast<uint2*>(xn_f16_out + ((size_t)tok * 4 + c) * 2048)[tid] =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&h00), *reinterpret_cast<const uint32_t*>(&h01));
            }
        }
    }
}

// Standalone HC RMSNorm outputting BOTH FP32 xn and FP16 xn_f16 (used for Layer 0 and PLE Layer 1)
// Grid: (hc, M), Block: (256)
__global__ void k_hc_norm_f16(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_out,
    __nv_bfloat16* __restrict__ xn_f16_out,
    int embd, int hc, float eps
) {
    const int c = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float4* rp = reinterpret_cast<const float4*>(res_hc + ((size_t)tok * hc + c) * embd);
    const float4* wp = reinterpret_cast<const float4*>(w_norm + (size_t)c * embd);
    float4* xdp = reinterpret_cast<float4*>(xn_out + ((size_t)tok * hc + c) * embd);
    uint2* hdp = reinterpret_cast<uint2*>(xn_f16_out + ((size_t)tok * hc + c) * embd);

    const float4 r0 = rp[tid];
    const float4 r1 = rp[256 + tid];
    float ss = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w
             + r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
    ss = fc_warp_sum(ss);
    __shared__ float s_wsum[8];
    if (lane == 0) s_wsum[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]
                  + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
        s_wsum[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = s_wsum[0];
    const float4 w0 = wp[tid];
    const float4 w1 = wp[256 + tid];
    const float4 x0 = make_float4(r0.x * inv * w0.x, r0.y * inv * w0.y, r0.z * inv * w0.z, r0.w * inv * w0.w);
    const float4 x1 = make_float4(r1.x * inv * w1.x, r1.y * inv * w1.y, r1.z * inv * w1.z, r1.w * inv * w1.w);
    xdp[tid]       = x0;
    xdp[256 + tid] = x1;
    __nv_bfloat162 h00 = __floats2bfloat162_rn(x0.x, x0.y);
    __nv_bfloat162 h01 = __floats2bfloat162_rn(x0.z, x0.w);
    __nv_bfloat162 h10 = __floats2bfloat162_rn(x1.x, x1.y);
    __nv_bfloat162 h11 = __floats2bfloat162_rn(x1.z, x1.w);
    hdp[tid]       = make_uint2(*reinterpret_cast<const uint32_t*>(&h00), *reinterpret_cast<const uint32_t*>(&h01));
    hdp[256 + tid] = make_uint2(*reinterpret_cast<const uint32_t*>(&h10), *reinterpret_cast<const uint32_t*>(&h11));
}

extern "C" {

int fc_tp_init_comm(int dev0, int dev1, int n_sites, int max_n, int max_pf_n, FcTpComm* out) {
    if (!out) return -1;
    out->dev[0] = dev0;
    out->dev[1] = dev1;
    out->n_sites = n_sites;
    out->max_n = max_n;
    out->max_pf_n = max_pf_n;

    int can0 = 0, can1 = 0;
    cudaDeviceCanAccessPeer(&can0, dev0, dev1);
    cudaDeviceCanAccessPeer(&can1, dev1, dev0);
    const int use_p2p = (can0 && can1) ? 1 : 0;
    g_tp_host_comm = use_p2p ? 0 : 1;
    if (!use_p2p) {
        fprintf(stderr, "[TP=2] Direct P2P unsupported between GPU %d and GPU %d -> using zero-copy pinned Host-RAM AllReduce (Static CUDA Graph safe)\n", dev0, dev1);
    }

    const size_t recv_bytes  = (size_t)n_sites * 2 * max_n * sizeof(float);
    const size_t flags_bytes = (size_t)(n_sites + 1) * 8 * sizeof(uint32_t);
    const size_t pf_bytes    = (size_t)max_pf_n * sizeof(float);

    for (int r = 0; r < 2; ++r) {
        cudaError_t e = cudaSetDevice(out->dev[r]);
        if (e != cudaSuccess) return (int)e;
        if (use_p2p) {
            e = cudaDeviceEnablePeerAccess(out->dev[1 - r], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return (int)e;
            if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();

            e = cudaMalloc(&out->recv[r], recv_bytes);
            if (e != cudaSuccess) return (int)e;
            e = cudaMalloc(&out->flags[r], flags_bytes);
            if (e != cudaSuccess) return (int)e;
            e = cudaMalloc(&out->pf_buf[r], pf_bytes);
            if (e != cudaSuccess) return (int)e;
            cudaMemset(out->flags[r], 0, flags_bytes);
        } else {
            e = cudaHostAlloc(&out->recv[r], recv_bytes, cudaHostAllocPortable | cudaHostAllocMapped);
            if (e != cudaSuccess) return (int)e;
            e = cudaHostAlloc(&out->flags[r], flags_bytes, cudaHostAllocPortable | cudaHostAllocMapped);
            if (e != cudaSuccess) return (int)e;
            e = cudaHostAlloc(&out->pf_buf[r], pf_bytes, cudaHostAllocPortable | cudaHostAllocMapped);
            if (e != cudaSuccess) return (int)e;
            memset(out->flags[r], 0, flags_bytes);
        }
        e = cudaMalloc(&out->epoch[r], sizeof(uint32_t));
        if (e != cudaSuccess) return (int)e;
        cudaMemset(out->epoch[r], 0, sizeof(uint32_t));
        if (g_pf_local_done[r]) { cudaFree(g_pf_local_done[r]); g_pf_local_done[r] = nullptr; }
        e = cudaMalloc(&g_pf_local_done[r], sizeof(uint32_t));
        if (e != cudaSuccess) return (int)e;
        cudaMemset(g_pf_local_done[r], 0, sizeof(uint32_t));
        cudaEvent_t ev = nullptr;
        e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        if (e != cudaSuccess) return (int)e;
        out->ev_pf[r] = (void*)ev;
    }
    g_pf_sm_ar_gen = 0;
    int sm0 = 48, sm1 = 48;
    cudaDeviceGetAttribute(&sm0, cudaDevAttrMultiProcessorCount, dev0);
    cudaDeviceGetAttribute(&sm1, cudaDevAttrMultiProcessorCount, dev1);
    int min_sm = sm0 < sm1 ? sm0 : sm1;
    g_pf_sm_ar_blocks = min_sm > 64 ? 64 : (min_sm > 16 ? (min_sm - 6) : min_sm);
    ensure_am_scratch(dev0);
    ensure_am_scratch(dev1);
    return 0;
}

int fc_tp_destroy_comm(FcTpComm* c) {
    if (!c) return 0;
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(c->dev[r]);
        if (g_tp_host_comm) {
            if (c->recv[r]) cudaFreeHost(c->recv[r]);
            if (c->flags[r]) cudaFreeHost(c->flags[r]);
            if (c->pf_buf[r]) cudaFreeHost(c->pf_buf[r]);
        } else {
            if (c->recv[r]) cudaFree(c->recv[r]);
            if (c->flags[r]) cudaFree(c->flags[r]);
            if (c->pf_buf[r]) cudaFree(c->pf_buf[r]);
        }
        if (c->epoch[r]) cudaFree(c->epoch[r]);
        if (g_pf_local_done[r]) { cudaFree(g_pf_local_done[r]); g_pf_local_done[r] = nullptr; }
        if (c->ev_pf[r]) cudaEventDestroy((cudaEvent_t)c->ev_pf[r]);
        c->recv[r] = nullptr;
        c->flags[r] = nullptr;
        c->epoch[r] = nullptr;
        c->pf_buf[r] = nullptr;
        c->ev_pf[r] = nullptr;
    }
    return 0;
}

int fc_tp_inc_epoch(const FcTpComm* c, int rank, void* stream) {
    k_tp_inc_epoch<<<1, 1, 0, (cudaStream_t)stream>>>((uint32_t*)c->epoch[rank]);
    return (int)cudaGetLastError();
}

int fc_tp_allreduce_f32(
    float* local_buf, int rank, int site, int n, int bf16_wire,
    const FcTpComm* c, void* stream
) {
    const int peer = 1 - rank;
    if (bf16_wire) {
        const size_t off = (size_t)site * 2 * (size_t)c->max_n;
        k_tp_allreduce_bf16_wire<<<1, 512, 0, (cudaStream_t)stream>>>(
            local_buf,
            ((uint16_t*)c->recv[peer]) + off,
            ((const uint16_t*)c->recv[rank]) + off,
            ((uint32_t*)c->flags[peer]) + (size_t)site * 8,
            ((const uint32_t*)c->flags[rank]) + (size_t)site * 8,
            (const uint32_t*)c->epoch[rank],
            n, c->max_n
        );
    } else {
        const size_t off = (size_t)site * 2 * (size_t)c->max_n;
        k_tp_allreduce_f32<<<1, 512, 0, (cudaStream_t)stream>>>(
            local_buf,
            ((float*)c->recv[peer]) + off,
            ((const float*)c->recv[rank]) + off,
            ((uint32_t*)c->flags[peer]) + (size_t)site * 8,
            ((const uint32_t*)c->flags[rank]) + (size_t)site * 8,
            (const uint32_t*)c->epoch[rank],
            n, c->max_n
        );
    }
    return (int)cudaGetLastError();
}

static inline bool fc_pf_ar_use_bf16() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = getenv("FERRENCE_PF_AR_F32");
        cached = (e && e[0] == '1') ? 0 : 1;
    }
    return cached != 0;
}

int fc_tp_allreduce_prefill_f32(
    float* buf0, float* buf1, int n,
    const FcTpComm* c, void* stream0, void* stream1
) {
    cudaStream_t s0 = (cudaStream_t)stream0;
    cudaStream_t s1 = (cudaStream_t)stream1;
    cudaEvent_t ev0 = (cudaEvent_t)c->ev_pf[0];
    cudaEvent_t ev1 = (cudaEvent_t)c->ev_pf[1];

    static int use_sm_p2p = -1;
    if (use_sm_p2p < 0) {
        const char* e = getenv("FERRENCE_PF_AR_CE");
        use_sm_p2p = (e && e[0] == '1') ? 0 : 1;
    }
    if (fc_pf_ar_use_bf16() && use_sm_p2p && (n & 3) == 0 && n <= c->max_pf_n) {
        const uint32_t gen = ++g_pf_sm_ar_gen;
        const int slot = (int)(gen & 1u);
        // Keep small messages on the existing single-kernel path. Use the
        // same generation counter across both paths, even on partial batches.
        static const bool pipeline = [] {
            const char* e = getenv("FERRENCE_NO_PF_PIPELINE");
            return !(e && e[0] == '1');
        }();
        if (pipeline && g_tp_host_comm && n >= 256 * 2048 && (c->max_pf_n & 3) == 0) {
            return tp_pf_exchange_host(buf0, buf1, n, c, s0, s1, slot);
        }
        uint16_t* r0 = ((uint16_t*)c->pf_buf[0]) + (size_t)slot * c->max_pf_n;
        uint16_t* r1 = ((uint16_t*)c->pf_buf[1]) + (size_t)slot * c->max_pf_n;
        uint32_t* f0 = ((uint32_t*)c->flags[0]) + (size_t)c->n_sites * 8;
        uint32_t* f1 = ((uint32_t*)c->flags[1]) + (size_t)c->n_sites * 8;
        const int nb = g_pf_sm_ar_blocks;
        cudaSetDevice(c->dev[0]);
        k_tp_pf_allreduce_bf16_sm<<<nb, 256, 0, s0>>>(buf0, r1, r0, g_pf_local_done[0], f1, f0, gen, n, nb);
        cudaSetDevice(c->dev[1]);
        k_tp_pf_allreduce_bf16_sm<<<nb, 256, 0, s1>>>(buf1, r0, r1, g_pf_local_done[1], f0, f1, gen, n, nb);
        return (int)cudaGetLastError();
    }
    if (fc_pf_ar_use_bf16() && (n & 3) == 0 && n <= c->max_pf_n) {
        const size_t bytes_bf16 = (size_t)n * sizeof(uint16_t);
        const int blocks = (n / 4 + 255) / 256;
        uint16_t* send0 = (uint16_t*)c->pf_buf[0];
        uint16_t* recv0 = send0 + c->max_pf_n;
        uint16_t* send1 = (uint16_t*)c->pf_buf[1];
        uint16_t* recv1 = send1 + c->max_pf_n;

        cudaSetDevice(c->dev[0]);
        k_tp_pack_bf16<<<blocks, 256, 0, s0>>>(buf0, send0, n);
        cudaEventRecord(ev0, s0);

        cudaSetDevice(c->dev[1]);
        k_tp_pack_bf16<<<blocks, 256, 0, s1>>>(buf1, send1, n);
        cudaEventRecord(ev1, s1);

        cudaSetDevice(c->dev[0]);
        cudaStreamWaitEvent(s0, ev1, 0);
        cudaMemcpyPeerAsync(recv0, c->dev[0], send1, c->dev[1], bytes_bf16, s0);

        cudaSetDevice(c->dev[1]);
        cudaStreamWaitEvent(s1, ev0, 0);
        cudaMemcpyPeerAsync(recv1, c->dev[1], send0, c->dev[0], bytes_bf16, s1);

        // Guard send buffers before next AllReduce and run exact-commutative BF16 sum
        cudaSetDevice(c->dev[0]);
        cudaEventRecord(ev0, s0);
        cudaSetDevice(c->dev[1]);
        cudaEventRecord(ev1, s1);

        cudaSetDevice(c->dev[0]);
        cudaStreamWaitEvent(s0, ev1, 0);
        k_tp_add_bf16_comm<<<blocks, 256, 0, s0>>>(buf0, recv0, n);

        cudaSetDevice(c->dev[1]);
        cudaStreamWaitEvent(s1, ev0, 0);
        k_tp_add_bf16_comm<<<blocks, 256, 0, s1>>>(buf1, recv1, n);
        return (int)cudaGetLastError();
    }

    const size_t bytes = (size_t)n * sizeof(float);
    cudaSetDevice(c->dev[0]);
    cudaEventRecord(ev0, s0);
    cudaSetDevice(c->dev[1]);
    cudaEventRecord(ev1, s1);

    cudaSetDevice(c->dev[0]);
    cudaStreamWaitEvent(s0, ev1, 0);
    cudaMemcpyPeerAsync(c->pf_buf[0], c->dev[0], buf1, c->dev[1], bytes, s0);

    cudaSetDevice(c->dev[1]);
    cudaStreamWaitEvent(s1, ev0, 0);
    cudaMemcpyPeerAsync(c->pf_buf[1], c->dev[1], buf0, c->dev[0], bytes, s1);

    cudaSetDevice(c->dev[0]);
    cudaEventRecord(ev0, s0);
    cudaSetDevice(c->dev[1]);
    cudaEventRecord(ev1, s1);

    cudaSetDevice(c->dev[0]);
    cudaStreamWaitEvent(s0, ev1, 0);
    k_tp_add_f32<<<(n / 4 + 255) / 256, 256, 0, s0>>>(buf0, (const float*)c->pf_buf[0], n);

    cudaSetDevice(c->dev[1]);
    cudaStreamWaitEvent(s1, ev0, 0);
    k_tp_add_f32<<<(n / 4 + 255) / 256, 256, 0, s1>>>(buf1, (const float*)c->pf_buf[1], n);
    return (int)cudaGetLastError();
}

int fc_argmax_val_batch_f32(
    const float* logits, float* out_vals, int32_t* out_ids,
    int M, int n_vocab, int id_offset, void* stream
) {
    int dev = 0; cudaGetDevice(&dev);
    if (M <= 8 && n_vocab >= 4096 && dev >= 0 && dev < 8 && g_am_val[dev] != nullptr) {
        cudaStream_t s = (cudaStream_t)stream;
        k_argmax_val_split_p1<<<dim3(AM_SPLITS, M), 256, 0, s>>>(logits, g_am_val[dev], g_am_idx[dev], n_vocab, id_offset);
        k_argmax_val_split_p2<<<M, 32, 0, s>>>(g_am_val[dev], g_am_idx[dev], out_vals, out_ids);
        return (int)cudaGetLastError();
    }
    k_argmax_val_batch_f32<<<M, 256, 0, (cudaStream_t)stream>>>(logits, out_vals, out_ids, n_vocab, id_offset);
    return (int)cudaGetLastError();
}


int fc_tp_allreduce_hc_combine_norm_f16(
    const float* local_block_out,
    float* res_hc,
    const float* inject,
    const float* next_hc_norm,
    float* xn_out,
    void* xn_f16_out,
    float* tap_out,
    int n_taps, int tap_idx,
    int rank, int site, int M, int embd, int hc, float eps, int bf16_wire,
    const FcTpComm* c, void* stream
) {
    (void)embd; (void)hc;
    const int peer = 1 - rank;
    const size_t off = (size_t)site * 2 * (size_t)c->max_n;
    uint32_t* pflag = ((uint32_t*)c->flags[peer]) + (size_t)site * 8;
    const uint32_t* mflag = ((const uint32_t*)c->flags[rank]) + (size_t)site * 8;
    if (bf16_wire) {
        k_tp_allreduce_hc_combine_norm_f16<true><<<M, 512, 0, (cudaStream_t)stream>>>(
            local_block_out, res_hc, inject, next_hc_norm, xn_out, (__nv_bfloat16*)xn_f16_out,
            tap_out, n_taps, tap_idx,
            ((uint16_t*)c->recv[peer]) + off, ((const uint16_t*)c->recv[rank]) + off,
            pflag, mflag, (const uint32_t*)c->epoch[rank], c->max_n, eps
        );
    } else {
        k_tp_allreduce_hc_combine_norm_f16<false><<<M, 512, 0, (cudaStream_t)stream>>>(
            local_block_out, res_hc, inject, next_hc_norm, xn_out, (__nv_bfloat16*)xn_f16_out,
            tap_out, n_taps, tap_idx,
            ((float*)c->recv[peer]) + off, ((const float*)c->recv[rank]) + off,
            pflag, mflag, (const uint32_t*)c->epoch[rank], c->max_n, eps
        );
    }
    return (int)cudaGetLastError();
}

int fc_hc_norm_f16(
    const float* res_hc, const float* w_norm, float* xn_out, void* xn_f16_out,
    int M, int embd, int hc, float eps, void* stream
) {
    dim3 grid(hc, M);
    k_hc_norm_f16<<<grid, 256, 0, (cudaStream_t)stream>>>(res_hc, w_norm, xn_out, (__nv_bfloat16*)xn_f16_out, embd, hc, eps);
    return (int)cudaGetLastError();
}

} // extern "C"

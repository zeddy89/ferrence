#pragma once
#include <cfloat>
#include <cstdint>

// Shared CUDA + HIP GPU strided top-K candidate extractor for lossless
// temperature/top-p/top-k speculative rejection sampling (Leviathan et al.).
//
// Partitioning: 32 blocks x 256 threads (8 warps of 32 lanes).
// Each warp loads coalesced 32-float (128B) tiles interleaved across the 32 blocks:
//   idx = (wid * 32 + blk) * 32 + lane + iter * 8192
// This covers [0, n_vocab) bijectively with 100% coalesced loads AND splits
// the high-frequency low-ID BPE zone [0..1024) evenly across all 32 blocks
// (32 tokens per block). Each block extracts its exact top-16 with strict
// deterministic tie-breaking (higher value wins; on equal value, lower token ID wins).
//
// Host exactness theorem:
//   Let floor = max_{blk=0..31} out_vals[blk * 16 + 15].
//   Every token in [0, n_vocab) with logit > floor is guaranteed present in the 512
//   returned candidates. If the k-th largest candidate has logit > floor, the top-k
//   set is 100% mathematically identical to scanning the full vocabulary.

static constexpr int FC_TOPK_BLOCKS  = 32;
static constexpr int FC_TOPK_PER_BLK = 16;
static constexpr int FC_TOPK_TOTAL   = FC_TOPK_BLOCKS * FC_TOPK_PER_BLK; // 512

// Grid: (32, M), Block: (256)
__global__ void k_topk16_strided_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int n_vocab
) {
    const int blk  = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const float* row_l = logits + (size_t)row * n_vocab;
    const int start_idx = (wid * FC_TOPK_BLOCKS + blk) * 32 + lane;
    constexpr int STRIDE = 8 * FC_TOPK_BLOCKS * 32; // 8192

    float bv = -FLT_MAX;
    int   bi = -1;
    for (int idx = start_idx; idx < n_vocab; idx += STRIDE) {
        const float v = row_l[idx];
        if (v > bv || (v == bv && (bi < 0 || idx < bi))) {
            bv = v;
            bi = idx;
        }
    }

    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    __shared__ int   s_t[8];
    __shared__ int   s_win_tid;
    __shared__ float s_prev_v;
    __shared__ int   s_prev_i;

    for (int k = 0; k < FC_TOPK_PER_BLK; ++k) {
        float wv = bv;
        int   wi = bi;
        int   wt = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, wv, off);
            const int   oi = __shfl_xor_sync(0xffffffff, wi, off);
            const int   ot = __shfl_xor_sync(0xffffffff, wt, off);
            if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                wv = ov; wi = oi; wt = ot;
            }
        }
        if (lane == 0) {
            s_v[wid] = wv;
            s_i[wid] = wi;
            s_t[wid] = wt;
        }
        __syncthreads();

        if (tid == 0) {
            float gv = s_v[0];
            int   gi = s_i[0];
            int   gt = s_t[0];
            for (int w = 1; w < 8; ++w) {
                if (s_v[w] > gv || (s_v[w] == gv && s_i[w] >= 0 && (gi < 0 || s_i[w] < gi))) {
                    gv = s_v[w]; gi = s_i[w]; gt = s_t[w];
                }
            }
            const size_t dst = ((size_t)row * FC_TOPK_BLOCKS + blk) * FC_TOPK_PER_BLK + k;
            out_vals[dst] = gv;
            out_ids[dst]  = gi;
            s_win_tid = gt;
            s_prev_v  = gv;
            s_prev_i  = gi;
        }
        __syncthreads();

        if (k + 1 < FC_TOPK_PER_BLK && tid == s_win_tid) {
            const float pv = s_prev_v;
            const int   pi = s_prev_i;
            float nbv = -FLT_MAX;
            int   nbi = -1;
            for (int idx = start_idx; idx < n_vocab; idx += STRIDE) {
                const float v = row_l[idx];
                if (v < pv || (v == pv && idx > pi)) {
                    if (v > nbv || (v == nbv && (nbi < 0 || idx < nbi))) {
                        nbv = v;
                        nbi = idx;
                    }
                }
            }
            bv = nbv;
            bi = nbi;
        }
        __syncthreads();
    }
}

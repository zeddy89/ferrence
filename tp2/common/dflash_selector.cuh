#pragma once

// Portable DFlash2 kernels. Include after the backend-specific TopK stages
// and greedy selector. HIP supplies runtime aliases via hip_compat.h.
// 1b. Copy layer block input `s.cur` ([M, embd] = hc_mix output, matching Basalt `v_.mixed_`)
// into packed DFlash2 target features `[M, n_taps, embd]` at slot `tap_idx`.
__global__ void k_copy_tap_f32_v4(
    const float4* __restrict__ src_cur,
    float4* __restrict__ feat_out,
    int embd4, int n_taps, int tap_idx
) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (idx4 >= embd4) return;
    feat_out[((size_t)tok * n_taps + tap_idx) * embd4 + idx4] = src_cur[(size_t)tok * embd4 + idx4];
}

__global__ void k_copy_tap_f32(
    const float* __restrict__ src_cur,
    float* __restrict__ feat_out,
    int embd, int n_taps, int tap_idx
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= embd) return;
    feat_out[((size_t)tok * n_taps + tap_idx) * embd + d] = src_cur[(size_t)tok * embd + d];
}

// GPU-side dynamic prompt context row updater for DFlash2 shortlist head (zero H2D weight transfers!)
// Grid: (n_updates), Block: (256)
__global__ void k_df_update_ctx_rows(
    uint8_t* __restrict__ dst_head,
    const uint8_t* __restrict__ src_head,
    int32_t* __restrict__ dst_remap,
    const int32_t* __restrict__ dst_slots,
    const int32_t* __restrict__ src_ids,
    int n_updates, int row_bytes
) {
    const int u = blockIdx.x;
    if (u >= n_updates) return;
    const int32_t dslot = dst_slots[u];
    const int32_t sid = src_ids[u];
    const int tid = threadIdx.x;
    if (tid == 0) {
        dst_remap[dslot] = sid;
    }
    uint8_t* dst = dst_head + (size_t)dslot * (size_t)row_bytes;
    const uint8_t* src = src_head + (size_t)sid * (size_t)row_bytes;
    // row_bytes for ROW_I8 is 2064 = 129 * 16 bytes -> 16-byte aligned uint4 copy!
    const int n16 = row_bytes >> 4;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    for (int i = tid; i < n16; i += blockDim.x) {
        d4[i] = s4[i];
    }
    for (int i = (n16 << 4) + tid; i < row_bytes; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void k_dflash2_selector_walk_dmeta(
    const uint8_t* __restrict__ sel_prev_q8,
    const uint8_t* __restrict__ sel_next_q8,
    const float* __restrict__ gate,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const int32_t* __restrict__ d_meta,
    int32_t* __restrict__ draft_out,
    int n_draft, int top_k, int rank
) {
    const int k = threadIdx.y;
    const int lane = threadIdx.x;
    const size_t rb = (size_t)(rank / 32) * 34;
    __shared__ float s_prev_row[256];
    __shared__ float s_scores[16];
    __shared__ int32_t s_prev;
    if (k == 0 && lane == 0) s_prev = d_meta[2];
    __syncthreads();
    for (int step = 0; step < n_draft; ++step) {
        const uint8_t* prow = sel_prev_q8 + (size_t)s_prev * rb;
        const float* g_row = gate + (size_t)step * rank;
        if (k < 8) {
            const uint8_t* blk = prow + k * 34;
            const float sc = fc_load_f16_unaligned(blk);
            s_prev_row[k * 32 + lane] = sc * (float)((int8_t)blk[2 + lane]) * g_row[k * 32 + lane];
        }
        __syncthreads();
        if (k < top_k) {
            const int32_t cid = cand_ids[step * top_k + k];
            const uint8_t* nrow = sel_next_q8 + (size_t)cid * rb;
            float acc = 0.0f;
            for (int b = 0; b < 8; ++b) {
                const uint8_t* blk = nrow + b * 34;
                const float sc = fc_load_f16_unaligned(blk);
                acc += sc * (float)((int8_t)blk[2 + lane]) * s_prev_row[b * 32 + lane];
            }
            const float dot = fc_warp_sum(acc);
            if (lane == 0) s_scores[k] = cand_vals[step * top_k + k] + dot;
        }
        __syncthreads();
        if (k == 0 && lane == 0) {
            const float temp = __int_as_float(d_meta[3]);
            const float top_p = __int_as_float(d_meta[4]);
            const uint64_t seed = (uint64_t)(uint32_t)d_meta[5] | ((uint64_t)(uint32_t)d_meta[6] << 32);
            s_prev = fc_df_select_step(s_scores, cand_ids + step * top_k, draft_out, step, n_draft, top_k, temp, top_p, seed);
        }
        __syncthreads();
    }
}

// OPT-E2b: Native BF16 selector codebook walk (for embedded .basalt dflash2!)
template <bool USE_DMETA>
__global__ void k_dflash2_selector_walk_bf16(
    const uint16_t* __restrict__ sel_prev_bf16,
    const uint16_t* __restrict__ sel_next_bf16,
    const float* __restrict__ gate,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_unary,
    int32_t anchor_imm,
    const int32_t* __restrict__ d_meta,
    int32_t* __restrict__ draft_out,
    int n_draft, int top_k, int rank
) {
    const int lane = threadIdx.x;
    const int k = threadIdx.y;
    __shared__ float s_cond[256];
    __shared__ float s_scores[16];
    __shared__ int32_t s_prev;

    if (k == 0 && lane == 0) s_prev = USE_DMETA ? d_meta[2] : anchor_imm;
    __syncthreads();

    for (int step = 0; step < n_draft; ++step) {
        const int32_t prev_id = s_prev;
        if (k < (rank >> 5)) {
            const int idx = (k << 5) + lane;
            const uint16_t b = sel_prev_bf16[(size_t)prev_id * rank + idx];
            const float v = __uint_as_float(((uint32_t)b) << 16);
            s_cond[idx] = v * gate[(size_t)step * rank + idx];
        }
        __syncthreads();

        if (k < top_k) {
            const int32_t cid = cand_ids[step * top_k + k];
            const uint16_t* row = sel_next_bf16 + (size_t)cid * rank;
            const uint4 w8 = *(const uint4*)(row + lane * 8);
            const float4 x0 = *(const float4*)(s_cond + lane * 8 + 0);
            const float4 x1 = *(const float4*)(s_cond + lane * 8 + 4);
            float acc = __uint_as_float((w8.x & 0xFFFFu) << 16) * x0.x
                      + __uint_as_float(w8.x & 0xFFFF0000u)     * x0.y
                      + __uint_as_float((w8.y & 0xFFFFu) << 16) * x0.z
                      + __uint_as_float(w8.y & 0xFFFF0000u)     * x0.w
                      + __uint_as_float((w8.z & 0xFFFFu) << 16) * x1.x
                      + __uint_as_float(w8.z & 0xFFFF0000u)     * x1.y
                      + __uint_as_float((w8.w & 0xFFFFu) << 16) * x1.z
                      + __uint_as_float(w8.w & 0xFFFF0000u)     * x1.w;
            const float pair = fc_warp_sum(acc);
            if (lane == 0) s_scores[k] = cand_unary[step * top_k + k] + pair;
        }
        __syncthreads();

        if (k == 0 && lane == 0) {
            float temp = 0.0f;
            float top_p = 1.0f;
            uint64_t seed = 0ULL;
            if constexpr (USE_DMETA) {
                temp = __int_as_float(d_meta[3]);
                top_p = __int_as_float(d_meta[4]);
                seed = (uint64_t)(uint32_t)d_meta[5] | ((uint64_t)(uint32_t)d_meta[6] << 32);
            }
            s_prev = fc_df_select_step(s_scores, cand_ids + step * top_k, draft_out, step, n_draft, top_k, temp, top_p, seed);
        }
        __syncthreads();
    }
}

extern "C" {
int fc_copy_tap_f32(
    const float* src_cur, float* feat_out,
    int M, int embd, int n_taps, int tap_idx, void* stream
) {
    if (M <= 0) return 0;
    if ((embd & 3) == 0) {
        const int embd4 = embd >> 2;
        dim3 grid((embd4 + 255) / 256, M);
        k_copy_tap_f32_v4<<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const float4*)src_cur, (float4*)feat_out, embd4, n_taps, tap_idx
        );
    } else {
        dim3 grid((embd + 255) / 256, M);
        k_copy_tap_f32<<<grid, 256, 0, (cudaStream_t)stream>>>(
            src_cur, feat_out, embd, n_taps, tap_idx
        );
    }
    return (int)cudaGetLastError();
}

int fc_dflash2_select_draft_ext(
    const float* logits_draft,
    const void* sel_prev, const void* sel_next, int sel_dtype,
    const float* gate,
    int32_t anchor_tok,
    const int32_t* vocab_remap,
    int32_t* part_ids, float* part_vals,
    int32_t* cand_ids, float* cand_vals,
    int32_t* draft_out,
    int n_draft, int n_vocab, int top_k, int rank, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    k_topk16_stage1<<<dim3(32, n_draft), 256, 0, s>>>(logits_draft, part_ids, part_vals, vocab_remap, n_vocab);
    k_topk16_stage2<<<n_draft, 256, 0, s>>>(part_ids, part_vals, cand_ids, cand_vals);
    if (sel_dtype == FC_TYPE_BF16 && rank == 256) {
        k_dflash2_selector_walk_bf16<false><<<1, dim3(32, 16), 0, s>>>(
            (const uint16_t*)sel_prev, (const uint16_t*)sel_next,
            gate, cand_ids, cand_vals, anchor_tok, nullptr, draft_out, n_draft, top_k, rank
        );
    } else {
        k_dflash2_selector_walk<<<1, dim3(32, 16), 0, s>>>(
            (const uint8_t*)sel_prev, (const uint8_t*)sel_next,
            gate, cand_ids, cand_vals, anchor_tok, draft_out, n_draft, top_k, rank
        );
    }
    return (int)cudaGetLastError();
}

int fc_dflash2_select_draft_dmeta_ext(
    const float* logits_draft,
    const void* sel_prev, const void* sel_next, int sel_dtype,
    const float* gate,
    const int32_t* d_meta,
    const int32_t* vocab_remap,
    int32_t* part_ids, float* part_vals,
    int32_t* cand_ids, float* cand_vals,
    int32_t* draft_out,
    int n_draft, int n_vocab, int top_k, int rank, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    k_topk16_stage1<<<dim3(32, n_draft), 256, 0, s>>>(logits_draft, part_ids, part_vals, vocab_remap, n_vocab);
    k_topk16_stage2<<<n_draft, 256, 0, s>>>(part_ids, part_vals, cand_ids, cand_vals);
    if (sel_dtype == FC_TYPE_BF16 && rank == 256) {
        k_dflash2_selector_walk_bf16<true><<<1, dim3(32, 16), 0, s>>>(
            (const uint16_t*)sel_prev, (const uint16_t*)sel_next,
            gate, cand_ids, cand_vals, 0, d_meta, draft_out, n_draft, top_k, rank
        );
    } else {
        k_dflash2_selector_walk_dmeta<<<1, dim3(32, 16), 0, s>>>(
            (const uint8_t*)sel_prev, (const uint8_t*)sel_next,
            gate, cand_ids, cand_vals, d_meta, draft_out, n_draft, top_k, rank
        );
    }
    return (int)cudaGetLastError();
}

int fc_df_update_ctx_rows(
    void* dst_head, const void* src_head, int32_t* dst_remap,
    const int32_t* dst_slots, const int32_t* src_ids,
    int n_updates, int row_bytes, void* stream
) {
    if (n_updates <= 0) return 0;
    k_df_update_ctx_rows<<<n_updates, 256, 0, (cudaStream_t)stream>>>(
        (uint8_t*)dst_head, (const uint8_t*)src_head, dst_remap,
        dst_slots, src_ids, n_updates, row_bytes
    );
    return (int)cudaGetLastError();
}

} // extern "C"

#pragma once
// Native Qwen4 QSA (Query-guided Sparse Attention) Indexer + Top-512 Sparse FlashAttention
// 100% portable across CUDA (sm_89/sm_120) and HIP (gfx1151 Wave32) with zero extra headers.
// Exact bit-for-bit Qwen4 specification:
//   - 4 indexer Q heads x 128 dims (RMSNorm + NeoX partial IMRoPE 64 dims -> BF16)
//   - 1 indexer K head x 128 dims pooled in 4-token blocks (raw mean -> RMSNorm -> NeoX partial IMRoPE at first member pos -> BF16)
//   - Block score = sum_{h=0..3} max(0, dot(idx_q[h], idx_k_cache[b]))
//   - Exact top-K (512 blocks = 2048 tokens) selection, earliest-block tie-break, ascending block order
//   - Sparse GQA attention over selected blocks + (pos + 1) % 4 trailing tokens
//   - Static CUDA/HIP Graph safe (USE_DPOS auto-switches dense <= top_k_blocks vs sparse > top_k_blocks inside kernel)

#include <float.h>
#include <stdint.h>

static constexpr int FC_QSA_RING_SLOTS = 32; // >= 4 + max_verify_m (16) -> zero rollback copy needed!
static constexpr int FC_QSA_Q_TILE = 16;     // minimum number of score rows available in scratch
static constexpr int FC_QSA_DECODE_SPLITS = 32;

static __device__ __forceinline__ float fc_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

#if defined(FC_STRIX_HALO)
#include "../hip/qsa_select.cuh"
#include "../hip/qsa_tiles.cuh"
#endif


static __device__ __forceinline__ uint16_t fc_f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding) >> 16);
}

static __device__ __forceinline__ int fc_qsa_mrope_axis(
    int pair_idx, int t, int y, int x, int sect_h, int sect_w
) {
    if ((pair_idx % 3) == 1 && pair_idx < 3 * sect_h)      return y;
    else if ((pair_idx % 3) == 2 && pair_idx < 3 * sect_w) return x;
    return t;
}

static __device__ __forceinline__ int fc_block256_inclusive_scan(int val, int tid, int* a, int* b) {
    a[tid] = val;
    __syncthreads();
    int* src = a;
    int* dst = b;
#pragma unroll
    for (int off = 1; off < 256; off <<= 1) {
        int x = src[tid];
        if (tid >= off) x += src[tid - off];
        dst[tid] = x;
        __syncthreads();
        int* tmp = src;
        src = dst;
        dst = tmp;
    }
    int res = src[tid];
    __syncthreads();
    return res;
}

// ======================== 1A. INDEXER Q PREP + 4-TOKEN K BLOCK POOLING ========================
// Grid: (idx_n_head + 1, M), Block: (64, 1)
// idx_qk_raw: [M, (idx_n_head + 1) * 128] f32 (concatenated q_proj + k_proj output)
// Only READS ring_raw / ring_pos (zero inter-block race; tail committed by 1B afterward).
template<bool USE_DPOS>
__global__ void k_qsa_prep_q_and_pool_k(
    const float* __restrict__ idx_qk_raw,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ idx_q_out,
    uint16_t* __restrict__ idx_k_cache,
    const float* __restrict__ ring_raw,
    const int32_t* __restrict__ ring_pos,
    int pos_start_imm, int rope_pos_start,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ mrope_tyx,
    int sect_h, int sect_w,
    int idx_n_head, int idx_head_dim,
    int rope_dim, float rope_base, float eps
) {
    const int bidx = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    const int rope_delta = USE_DPOS ? d_pos[1] : 0;
    const int pos = pos_start + tok;
    const int half_rot = rope_dim >> 1;
    const int qk_stride = (idx_n_head + 1) * idx_head_dim;

    __shared__ float s_buf[128];
    __shared__ float s_wsum[2];

    if (bidx < idx_n_head) {
        const int h = bidx;
        const float* src = idx_qk_raw + (size_t)tok * qk_stride + (size_t)h * idx_head_dim;
        uint16_t* dst = idx_q_out + ((size_t)tok * idx_n_head + h) * idx_head_dim;

        float ss = 0.0f;
        for (int i = tid; i < idx_head_dim; i += blockDim.x) {
            float v = src[i];
            s_buf[i] = v;
            ss += v * v;
        }
        ss = fc_warp_sum(ss);
        if ((tid & 31) == 0) s_wsum[tid >> 5] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf((s_wsum[0] + s_wsum[1]) / (float)idx_head_dim + eps);
        for (int i = tid; i < idx_head_dim; i += blockDim.x) {
            s_buf[i] = s_buf[i] * inv_rms * q_norm[i];
        }
        __syncthreads();

        if (tid < half_rot) {
            int rpos;
            if (!USE_DPOS && mrope_tyx != nullptr) {
                const int32_t* p = mrope_tyx + (size_t)tok * 3;
                rpos = fc_qsa_mrope_axis(tid, p[0], p[1], p[2], sect_h, sect_w);
            } else {
                rpos = USE_DPOS ? (pos - rope_delta) : (rope_pos_start + tok);
            }
            const float freq = powf(rope_base, -2.0f * (float)tid / (float)rope_dim);
            float sn, cs;
            sincosf((float)rpos * freq, &sn, &cs);
            const float x0 = s_buf[tid];
            const float x1 = s_buf[tid + half_rot];
            dst[tid]            = fc_f32_to_bf16_rn(x0 * cs - x1 * sn);
            dst[tid + half_rot] = fc_f32_to_bf16_rn(x0 * sn + x1 * cs);
        }
        for (int i = rope_dim + tid; i < idx_head_dim; i += blockDim.x) {
            dst[i] = fc_f32_to_bf16_rn(s_buf[i]);
        }
    } else {
        // Complete a 4-token K block whenever pos % 4 == 3
        if ((pos & 3) != 3) return;
        const int blk = pos >> 2;
        const int logical0 = pos - 3;
        const int k_off = idx_n_head * idx_head_dim;

        float ss = 0.0f;
        for (int i = tid; i < idx_head_dim; i += blockDim.x) {
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int lpos = logical0 + j;
                const float* ksrc = (lpos >= pos_start)
                    ? (idx_qk_raw + (size_t)(lpos - pos_start) * qk_stride + k_off)
                    : (ring_raw + (size_t)(lpos & (FC_QSA_RING_SLOTS - 1)) * idx_head_dim);
                sum += ksrc[i];
            }
            const float avg = 0.25f * sum;
            s_buf[i] = avg;
            ss += avg * avg;
        }
        ss = fc_warp_sum(ss);
        if ((tid & 31) == 0) s_wsum[tid >> 5] = ss;
        __syncthreads();
        const float inv_rms = rsqrtf((s_wsum[0] + s_wsum[1]) / (float)idx_head_dim + eps);
        for (int i = tid; i < idx_head_dim; i += blockDim.x) {
            s_buf[i] = s_buf[i] * inv_rms * k_norm[i];
        }
        __syncthreads();

        uint16_t* kdst = idx_k_cache + (size_t)blk * idx_head_dim;
        if (tid < half_rot) {
            int pt, py, px;
            if (logical0 >= pos_start) {
                const int lt = logical0 - pos_start;
                if (!USE_DPOS && mrope_tyx != nullptr) {
                    const int32_t* p = mrope_tyx + (size_t)lt * 3;
                    pt = p[0]; py = p[1]; px = p[2];
                } else {
                    const int rp = USE_DPOS ? (logical0 - rope_delta) : (rope_pos_start + lt);
                    pt = rp; py = rp; px = rp;
                }
            } else {
                const int32_t* p = ring_pos + (size_t)(logical0 & (FC_QSA_RING_SLOTS - 1)) * 3;
                pt = p[0]; py = p[1]; px = p[2];
            }
            const int rpos = fc_qsa_mrope_axis(tid, pt, py, px, sect_h, sect_w);
            const float freq = powf(rope_base, -2.0f * (float)tid / (float)rope_dim);
            float sn, cs;
            sincosf((float)rpos * freq, &sn, &cs);
            const float x0 = s_buf[tid];
            const float x1 = s_buf[tid + half_rot];
            kdst[tid]            = fc_f32_to_bf16_rn(x0 * cs - x1 * sn);
            kdst[tid + half_rot] = fc_f32_to_bf16_rn(x0 * sn + x1 * cs);
        }
        for (int i = rope_dim + tid; i < idx_head_dim; i += blockDim.x) {
            kdst[i] = fc_f32_to_bf16_rn(s_buf[i]);
        }
    }
}

// ======================== 1B. COMMIT LAST min(M, 16) RAW-K + POS INTO ROLLBACK-SAFE RING ========================
// Grid: (min(M, 16), 1), Block: (128, 1)
template<bool USE_DPOS>
__global__ void k_qsa_commit_raw_tail(
    const float* __restrict__ idx_qk_raw,
    float* __restrict__ ring_raw,
    int32_t* __restrict__ ring_pos,
    int M, int n_tail, int pos_start_imm, int rope_pos_start,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ mrope_tyx,
    int idx_n_head, int idx_head_dim
) {
    const int tid = threadIdx.x;
    const int tok = (M - n_tail) + blockIdx.x;
    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    const int rope_delta = USE_DPOS ? d_pos[1] : 0;
    const int pos = pos_start + tok;
    const int slot = pos & (FC_QSA_RING_SLOTS - 1);
    const int qk_stride = (idx_n_head + 1) * idx_head_dim;

    if (tid < idx_head_dim) {
        ring_raw[(size_t)slot * idx_head_dim + tid] =
            idx_qk_raw[(size_t)tok * qk_stride + (size_t)idx_n_head * idx_head_dim + tid];
    }
    if (tid == 0) {
        int32_t* dst = ring_pos + (size_t)slot * 3;
        if (!USE_DPOS && mrope_tyx != nullptr) {
            const int32_t* p = mrope_tyx + (size_t)tok * 3;
            dst[0] = p[0]; dst[1] = p[1]; dst[2] = p[2];
        } else {
            const int rp = USE_DPOS ? (pos - rope_delta) : (rope_pos_start + tok);
            dst[0] = rp; dst[1] = rp; dst[2] = rp;
        }
    }
}

// ======================== 2. BLOCK SCORER (UP TO 16 QUERIES PER SINGLE K-CACHE PASS) ========================
// Grid: (n_cta, 1), Block: (256, 1) = 8 warps. Each warp scores 1 block b at a time via uint2 coalesced loads.
template<bool USE_DPOS>
__global__ void k_qsa_score_blocks(
    const uint16_t* __restrict__ idx_q_bf16,
    const uint16_t* __restrict__ idx_k_cache,
    float* __restrict__ scores_out,
    int M_total, int q0, int q_cnt,
    int pos_start_imm, const int32_t* __restrict__ d_pos,
    int score_stride, int top_k_blocks
) {
    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    const int batch_max_complete = (pos_start + M_total) >> 2;
    if (batch_max_complete <= top_k_blocks) return;

    const int tile_max_complete = (pos_start + q0 + q_cnt) >> 2;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // Stage up to 16 queries x 4 heads x 128 BF16 dims in 16 KiB shared memory
    __shared__ uint16_t s_q[FC_QSA_Q_TILE][4][128];
    const int total_u2 = q_cnt * 4 * 32; // 32 uint2 = 128 uint16 per head
    const uint2* q_src = (const uint2*)(idx_q_bf16 + (size_t)q0 * 4 * 128);
    uint2* s_dst = (uint2*)&s_q[0][0][0];
    for (int i = tid; i < total_u2; i += 256) {
        s_dst[i] = q_src[i];
    }
    __syncthreads();

    const int step_b = gridDim.x * 8;
    for (int b = blockIdx.x * 8 + wid; b < tile_max_complete; b += step_b) {
        const uint2 kw = ((const uint2*)(idx_k_cache + (size_t)b * 128))[lane];
        const float k0 = fc_bf16_to_f32((uint16_t)(kw.x & 0xFFFFu));
        const float k1 = fc_bf16_to_f32((uint16_t)(kw.x >> 16));
        const float k2 = fc_bf16_to_f32((uint16_t)(kw.y & 0xFFFFu));
        const float k3 = fc_bf16_to_f32((uint16_t)(kw.y >> 16));

        for (int qi = 0; qi < q_cnt; ++qi) {
            const int complete_q = (pos_start + q0 + qi + 1) >> 2;
            if (b >= complete_q) continue;

            const uint2 qw0 = ((const uint2*)s_q[qi][0])[lane];
            float d0 = fc_bf16_to_f32((uint16_t)(qw0.x & 0xFFFFu)) * k0
                     + fc_bf16_to_f32((uint16_t)(qw0.x >> 16))     * k1
                     + fc_bf16_to_f32((uint16_t)(qw0.y & 0xFFFFu)) * k2
                     + fc_bf16_to_f32((uint16_t)(qw0.y >> 16))     * k3;

            const uint2 qw1 = ((const uint2*)s_q[qi][1])[lane];
            float d1 = fc_bf16_to_f32((uint16_t)(qw1.x & 0xFFFFu)) * k0
                     + fc_bf16_to_f32((uint16_t)(qw1.x >> 16))     * k1
                     + fc_bf16_to_f32((uint16_t)(qw1.y & 0xFFFFu)) * k2
                     + fc_bf16_to_f32((uint16_t)(qw1.y >> 16))     * k3;

            const uint2 qw2 = ((const uint2*)s_q[qi][2])[lane];
            float d2 = fc_bf16_to_f32((uint16_t)(qw2.x & 0xFFFFu)) * k0
                     + fc_bf16_to_f32((uint16_t)(qw2.x >> 16))     * k1
                     + fc_bf16_to_f32((uint16_t)(qw2.y & 0xFFFFu)) * k2
                     + fc_bf16_to_f32((uint16_t)(qw2.y >> 16))     * k3;

            const uint2 qw3 = ((const uint2*)s_q[qi][3])[lane];
            float d3 = fc_bf16_to_f32((uint16_t)(qw3.x & 0xFFFFu)) * k0
                     + fc_bf16_to_f32((uint16_t)(qw3.x >> 16))     * k1
                     + fc_bf16_to_f32((uint16_t)(qw3.y & 0xFFFFu)) * k2
                     + fc_bf16_to_f32((uint16_t)(qw3.y >> 16))     * k3;

            d0 = fc_warp_sum(d0);
            d1 = fc_warp_sum(d1);
            d2 = fc_warp_sum(d2);
            d3 = fc_warp_sum(d3);

            if (lane == 0) {
                const float score = fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3);
                scores_out[(size_t)qi * score_stride + b] = score;
            }
        }
    }
}

// ======================== 3. EXACT TOP-K BLOCK SELECTOR (4-PASS RADIX + DETERMINISTIC ASCENDING COMPACT) ========================
// Grid: (q_cnt, 1), Block: (256, 1)
template<bool USE_DPOS>
__global__ void k_qsa_select_top512(
    const float* __restrict__ scores_in,
    int32_t* __restrict__ selected_out,
    int M_total, int q0,
    int pos_start_imm, const int32_t* __restrict__ d_pos,
    int score_stride, int top_k_blocks
) {
    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    const int batch_max_complete = (pos_start + M_total) >> 2;
    if (batch_max_complete <= top_k_blocks) return;

    const int qi    = blockIdx.x;
    const int q_idx = q0 + qi;
    const int tid   = threadIdx.x;
    const int N     = (pos_start + q_idx + 1) >> 2;
    int32_t* dst    = selected_out + (size_t)q_idx * top_k_blocks;

    if (N <= top_k_blocks) {
        for (int s = tid; s < top_k_blocks; s += 256) {
            dst[s] = (s < N) ? s : -1;
        }
        return;
    }

    const float* sc_row = scores_in + (size_t)qi * score_stride;

#if defined(FC_STRIX_HALO)
    if (top_k_blocks == 512 && (USE_DPOS ? M_total <= 8 : batch_max_complete <= (1 << 24))) {
        const int parts = fc_qsa_parts(N, USE_DPOS ? M_total : 0);
        if (parts > 1) {
            const size_t offset = USE_DPOS ? (size_t)M_total * score_stride : batch_max_complete;
            const float* aux = sc_row + offset;
            __shared__ int indices[512];
            fc_qsa_select_wave32(aux, indices, parts * 512, 512);
            __syncthreads();
            for (int j = tid; j < 512; j += 256) dst[j] = (int)aux[parts * 512 + indices[j]];
            return;
        }
    }
    fc_qsa_select_wave32(sc_row, dst, N, top_k_blocks);
#else
    __shared__ uint32_t s_hist[256];
    __shared__ int s_scan[256];
    __shared__ int s_scan2[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need;
    __shared__ int s_eq_so_far;
    __shared__ int s_out_so_far;

    if (tid == 0) {
        s_prefix = 0u;
        s_need = top_k_blocks;
    }
    __syncthreads();

    auto read_key = [sc_row](int b) -> uint32_t {
        float v = sc_row[b];
        if (!(v > 0.0f)) return 0u;
        return __float_as_uint(v);
    };

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix = s_prefix;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));

        s_hist[tid] = 0u;
        __syncthreads();

        for (int b = tid; b < N; b += 256) {
            const uint32_t u = read_key(b);
            if ((u & mask) == prefix) {
                atomicAdd(&s_hist[(u >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            const int need = s_need;
            int acc = 0;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const int c = (int)s_hist[bin];
                if (acc + c >= need) {
                    chosen = (uint32_t)bin;
                    s_need = need - acc;
                    break;
                }
                acc += c;
            }
            s_prefix = prefix | (chosen << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const int eq_limit = s_need;
    if (tid == 0) {
        s_eq_so_far = 0;
        s_out_so_far = 0;
    }
    __syncthreads();

    for (int base = 0; base < N; base += 256) {
        if (s_out_so_far >= top_k_blocks) break;
        const int b = base + tid;
        int is_gt = 0;
        int is_eq = 0;
        if (b < N) {
            const uint32_t u = read_key(b);
            is_gt = (u > thresh) ? 1 : 0;
            is_eq = (u == thresh) ? 1 : 0;
        }

        const int eq_inc = fc_block256_inclusive_scan(is_eq, tid, s_scan, s_scan2);
        const int eq_base = s_eq_so_far;
        const int keep = (is_gt || (is_eq && (eq_base + eq_inc) <= eq_limit)) ? 1 : 0;

        const int keep_inc = fc_block256_inclusive_scan(keep, tid, s_scan, s_scan2);
        const int out_base = s_out_so_far;
        if (keep) {
            const int out_pos = out_base + keep_inc - 1;
            if (out_pos < top_k_blocks) {
                dst[out_pos] = b;
            }
        }
        __syncthreads();
        if (tid == 255) {
            s_eq_so_far = eq_base + eq_inc;
            s_out_so_far = out_base + keep_inc;
        }
        __syncthreads();
    }
#endif
}

// ======================== 4. SPARSE TOP-K SPLIT-K / DIRECT GQA FLASHATTENTION ========================
// Grid: (n_head_kv * g_blocks, n_splits, M), Block: (32, 8)
// Cooperative BK=8 (2 selected 4-token blocks per iter) across 8 GQA query heads!
template<bool USE_DPOS, bool KV_Q8, bool DIRECT_OUT, bool OUT_Q8_1>
__global__ void k_attn_gqa_splitk_qsa_p1(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ selected_blocks,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    void* __restrict__ out_ptr,
    int M, int pos_start_imm, const int32_t* __restrict__ d_pos,
    int n_head, int n_head_kv, int top_k_blocks, int n_splits,
    FcKvSpillArg sp
) {
    const int pos_start = USE_DPOS ? d_pos[0] : pos_start_imm;
    if (USE_DPOS && (((pos_start + M) >> 2) <= top_k_blocks)) return;

    const int gqa      = n_head / n_head_kv;
    const int g_blocks = (gqa + 7) >> 3;
    const int kv_h     = blockIdx.x / g_blocks;
    const int g_blk    = blockIdx.x % g_blocks;
    const int split_id = blockIdx.y;
    const int tok      = blockIdx.z;
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y; // 0..7
    const int q_local  = g_blk * 8 + wid;
    const bool valid_h = (q_local < gqa);
    const int h        = kv_h * gqa + (valid_h ? q_local : 0);

    const int pos        = pos_start + tok;
    const int complete_b = (pos + 1) >> 2;
    const float scale    = 0.0625f; // 1.0 / sqrt(256)

    float q_reg[8];
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    if (valid_h) {
        const float* qp = q + ((size_t)tok * n_head + h) * 256 + lane * 8;
        const float4 q0 = *(const float4*)(qp);
        const float4 q1 = *(const float4*)(qp + 4);
        q_reg[0] = q0.x * scale; q_reg[1] = q0.y * scale;
        q_reg[2] = q0.z * scale; q_reg[3] = q0.w * scale;
        q_reg[4] = q1.x * scale; q_reg[5] = q1.y * scale;
        q_reg[6] = q1.z * scale; q_reg[7] = q1.w * scale;
    }

    __shared__ uint4 s_k_f16[8][32];
    __shared__ uint4 s_v_f16[8][32];
    __shared__ float s_kd[8][8];
    __shared__ float s_vd[8][8];
    __shared__ int   s_tok_valid[8];

    const int kv_vctx = sp.vram_ctx;
    const void* k_spill_raw = sp.k_spill;
    const void* v_spill_raw = sp.v_spill;
    const __half* kc_f16      = (const __half*)k_cache;
    const __half* vc_f16      = (const __half*)v_cache;
    const __half* kc_f16_sp   = (const __half*)k_spill_raw;
    const __half* vc_f16_sp   = (const __half*)v_spill_raw;
    const FcKvRowQ8* kc_q8    = (const FcKvRowQ8*)k_cache;
    const FcKvRowQ8* vc_q8    = (const FcKvRowQ8*)v_cache;
    const FcKvRowQ8* kc_q8_sp = (const FcKvRowQ8*)k_spill_raw;
    const FcKvRowQ8* vc_q8_sp = (const FcKvRowQ8*)v_spill_raw;

    const int32_t* sel = selected_blocks + (size_t)tok * top_k_blocks;
    const int b_per_split = (top_k_blocks + n_splits - 1) / n_splits;
    const int s_start = split_id * b_per_split;
    const int s_end   = (s_start + b_per_split < top_k_blocks) ? (s_start + b_per_split) : top_k_blocks;

    // 1. Selected 4-token blocks (2 blocks = 8 KV rows per cooperative LDS load)
#if defined(FC_STRIX_HALO)
    if constexpr (KV_Q8) {
        fc_strix_qsa_tiles(q_reg, kc_q8, vc_q8, sel, s_start, s_end, pos,
                           n_head_kv, kv_h, sp, valid_h, acc, m_max, l_sum);
    } else
#endif
    for (int sb = s_start; sb < s_end; sb += 2) {
        const int blk_idx = sb + (wid >> 2);
        const int sub_tok = wid & 3;
        const int blk     = (blk_idx < s_end) ? sel[blk_idx] : -1;
        const int kv_pos  = (blk >= 0) ? (blk * 4 + sub_tok) : -1;
        const int ok      = (kv_pos >= 0 && kv_pos <= pos) ? 1 : 0;
        if (lane == 0) s_tok_valid[wid] = ok;
        if (ok) {
            if (!KV_Q8) {
                const uint4* kp = (const uint4*)fc_kv_row_const(kc_f16, kc_f16_sp, kv_vctx, kv_pos, n_head_kv, kv_h, 256);
                const uint4* vp = (const uint4*)fc_kv_row_const(vc_f16, vc_f16_sp, kv_vctx, kv_pos, n_head_kv, kv_h, 256);
                s_k_f16[wid][lane] = kp[lane];
                s_v_f16[wid][lane] = vp[lane];
            } else {
                const FcKvRowQ8* kr = fc_kv_row_const(kc_q8, kc_q8_sp, kv_vctx, kv_pos, n_head_kv, kv_h, 1);
                const FcKvRowQ8* vr = fc_kv_row_const(vc_q8, vc_q8_sp, kv_vctx, kv_pos, n_head_kv, kv_h, 1);
                const uint2 kq = ((const uint2*)kr->q)[lane];
                const uint2 vq = ((const uint2*)vr->q)[lane];
                s_k_f16[wid][lane] = make_uint4(kq.x, kq.y, vq.x, vq.y);
                if (lane < 8) {
                    s_kd[wid][lane] = __half2float(kr->d[lane]);
                    s_vd[wid][lane] = __half2float(vr->d[lane]);
                }
            }
        }
        __syncthreads();

        if (valid_h) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (!s_tok_valid[r]) continue;
                float kf[8], vf[8];
                if (!KV_Q8) {
                    const uint4 k4 = s_k_f16[r][lane];
                    const uint4 v4 = s_v_f16[r][lane];
                    fc_unpack_f16x2(k4.x, kf);     fc_unpack_f16x2(k4.y, kf + 2);
                    fc_unpack_f16x2(k4.z, kf + 4); fc_unpack_f16x2(k4.w, kf + 6);
                    fc_unpack_f16x2(v4.x, vf);     fc_unpack_f16x2(v4.y, vf + 2);
                    fc_unpack_f16x2(v4.z, vf + 4); fc_unpack_f16x2(v4.w, vf + 6);
                } else {
                    const uint4 kv4 = s_k_f16[r][lane];
                    const float kd = s_kd[r][lane >> 2];
                    const float vd = s_vd[r][lane >> 2];
                    fc_unpack_i8x4(kv4.x, kd, kf); fc_unpack_i8x4(kv4.y, kd, kf + 4);
                    fc_unpack_i8x4(kv4.z, vd, vf); fc_unpack_i8x4(kv4.w, vd, vf + 4);
                }
                float dot = q_reg[0] * kf[0] + q_reg[1] * kf[1]
                          + q_reg[2] * kf[2] + q_reg[3] * kf[3]
                          + q_reg[4] * kf[4] + q_reg[5] * kf[5]
                          + q_reg[6] * kf[6] + q_reg[7] * kf[7];
                const float score   = fc_warp_sum(dot);
                const float new_max = fmaxf(m_max, score);
                const float alpha   = (l_sum == 0.0f) ? 0.0f : expf(m_max - new_max);
                const float p_wt    = expf(score - new_max);
                l_sum = l_sum * alpha + p_wt;
                m_max = new_max;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j] = acc[j] * alpha + p_wt * vf[j];
                }
            }
        }
        __syncthreads();
    }

    // 2. Trailing incomplete-block tokens (0..3 tokens at complete_b * 4 .. pos) handled by final split
    const int tail_start = complete_b * 4;
    const int n_tail     = (pos + 1) - tail_start;
    if (split_id == n_splits - 1 && n_tail > 0) {
        if (wid < n_tail) {
            const int kv_pos = tail_start + wid;
            if (!KV_Q8) {
                const uint4* kp = (const uint4*)fc_kv_row_const(kc_f16, kc_f16_sp, kv_vctx, kv_pos, n_head_kv, kv_h, 256);
                const uint4* vp = (const uint4*)fc_kv_row_const(vc_f16, vc_f16_sp, kv_vctx, kv_pos, n_head_kv, kv_h, 256);
                s_k_f16[wid][lane] = kp[lane];
                s_v_f16[wid][lane] = vp[lane];
            } else {
                const FcKvRowQ8* kr = fc_kv_row_const(kc_q8, kc_q8_sp, kv_vctx, kv_pos, n_head_kv, kv_h, 1);
                const FcKvRowQ8* vr = fc_kv_row_const(vc_q8, vc_q8_sp, kv_vctx, kv_pos, n_head_kv, kv_h, 1);
                const uint2 kq = ((const uint2*)kr->q)[lane];
                const uint2 vq = ((const uint2*)vr->q)[lane];
                s_k_f16[wid][lane] = make_uint4(kq.x, kq.y, vq.x, vq.y);
                if (lane < 8) {
                    s_kd[wid][lane] = __half2float(kr->d[lane]);
                    s_vd[wid][lane] = __half2float(vr->d[lane]);
                }
            }
        }
        __syncthreads();

        if (valid_h) {
            for (int r = 0; r < n_tail; ++r) {
                float kf[8], vf[8];
                if (!KV_Q8) {
                    const uint4 k4 = s_k_f16[r][lane];
                    const uint4 v4 = s_v_f16[r][lane];
                    fc_unpack_f16x2(k4.x, kf);     fc_unpack_f16x2(k4.y, kf + 2);
                    fc_unpack_f16x2(k4.z, kf + 4); fc_unpack_f16x2(k4.w, kf + 6);
                    fc_unpack_f16x2(v4.x, vf);     fc_unpack_f16x2(v4.y, vf + 2);
                    fc_unpack_f16x2(v4.z, vf + 4); fc_unpack_f16x2(v4.w, vf + 6);
                } else {
                    const uint4 kv4 = s_k_f16[r][lane];
#if defined(FC_STRIX_HALO)
                    const float kd = 1.f;
#else
                    const float kd = s_kd[r][lane >> 2];
#endif
                    const float vd = s_vd[r][lane >> 2];
                    fc_unpack_i8x4(kv4.x, kd, kf); fc_unpack_i8x4(kv4.y, kd, kf + 4);
                    fc_unpack_i8x4(kv4.z, vd, vf); fc_unpack_i8x4(kv4.w, vd, vf + 4);
                }
                float dot = q_reg[0] * kf[0] + q_reg[1] * kf[1]
                          + q_reg[2] * kf[2] + q_reg[3] * kf[3]
                          + q_reg[4] * kf[4] + q_reg[5] * kf[5]
                          + q_reg[6] * kf[6] + q_reg[7] * kf[7];
#if defined(FC_STRIX_HALO)
                if constexpr (KV_Q8) {
                    dot = fc_strix_tail_dot(q_reg, kf) * s_kd[r][lane >> 2];
                }
#endif
                const float score   = fc_warp_sum(dot);
                const float new_max = fmaxf(m_max, score);
                const float alpha   = (l_sum == 0.0f) ? 0.0f : expf(m_max - new_max);
                const float p_wt    = expf(score - new_max);
                l_sum = l_sum * alpha + p_wt;
                m_max = new_max;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j] = acc[j] * alpha + p_wt * vf[j];
                }
            }
        }
    }

    if (!valid_h) return;

    if (DIRECT_OUT) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const float* gp = gate + ((size_t)tok * n_head + h) * 256 + lane * 8;
        const float4 g0 = *(const float4*)(gp);
        const float4 g1 = *(const float4*)(gp + 4);
        float val[8];
        val[0] = (acc[0] * inv_l) * fc_sigmoid(g0.x);
        val[1] = (acc[1] * inv_l) * fc_sigmoid(g0.y);
        val[2] = (acc[2] * inv_l) * fc_sigmoid(g0.z);
        val[3] = (acc[3] * inv_l) * fc_sigmoid(g0.w);
        val[4] = (acc[4] * inv_l) * fc_sigmoid(g1.x);
        val[5] = (acc[5] * inv_l) * fc_sigmoid(g1.y);
        val[6] = (acc[6] * inv_l) * fc_sigmoid(g1.z);
        val[7] = (acc[7] * inv_l) * fc_sigmoid(g1.w);
        if (!OUT_Q8_1) {
            float* op = (float*)out_ptr + ((size_t)tok * n_head + h) * 256 + lane * 8;
            *(float4*)(op)     = make_float4(val[0], val[1], val[2], val[3]);
            *(float4*)(op + 4) = make_float4(val[4], val[5], val[6], val[7]);
        } else {
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(val[j]));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
            const float dsc = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int8_t qv[8];
            float sf = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int qi = __float2int_rn(val[j] * inv);
                qv[j] = (int8_t)qi;
                sf += (float)qi;
            }
            sf += __shfl_xor_sync(0xffffffff, sf, 1);
            sf += __shfl_xor_sync(0xffffffff, sf, 2);
            const int blk = lane >> 2;
            const int sub = lane & 3;
            FcBlockQ8_1* qd = (FcBlockQ8_1*)out_ptr + ((size_t)tok * n_head + h) * 8 + blk;
#pragma unroll
            for (int j = 0; j < 8; ++j) qd->qs[sub * 8 + j] = qv[j];
            if (sub == 0) qd->ds = __halves2half2(__float2half(dsc), __float2half(dsc * sf));
        }
    } else {
        const size_t slot = ((size_t)split_id * M + tok) * n_head + h;
        if (lane == 0) {
            part_m[slot] = m_max;
            part_l[slot] = l_sum;
        }
        float* po = part_o + slot * 256 + lane * 8;
        *(float4*)(po)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *(float4*)(po + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
}

// ======================== HOST DISPATCH HELPERS ========================
template<bool KV_Q8, bool OUT_Q8_1>
static inline int fc_launch_attn_qsa_dpos(
    const float* q, const float* gate,
    const void* k_cache, const void* v_cache,
    const int32_t* selected_blocks,
    void* out_ptr, int M, const int32_t* d_pos,
    int n_head, int n_head_kv, int top_k_blocks, cudaStream_t stream
) {
    if (M < 1 || (M > 8 && M != 16)) return -1;
    int dev = 0; cudaGetDevice(&dev);
    if (!g_attn_part_m[dev]) fc_init_attn_splitk_scratch_dev(dev);
    const int gqa = n_head / n_head_kv;
    const int g_blocks = (gqa + 7) >> 3;
    dim3 g_dense(n_head_kv * g_blocks, FC_ATTN_NS_MAX);
    dim3 b1(32, 8);
    const FcKvSpillArg sp = fc_kv_lookup_host(k_cache, v_cache);
    // 1. Short-context dense kernel (immediate exit when (d_pos[0] + M) / 4 > top_k_blocks)
    switch (M) {
        case 1: k_attn_gqa_splitk_p1<1, true, KV_Q8><<<g_dense, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], 0, d_pos, n_head, n_head_kv, sp, top_k_blocks); break;
        case 2: k_attn_gqa_splitk_p1<2, true, KV_Q8><<<g_dense, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], 0, d_pos, n_head, n_head_kv, sp, top_k_blocks); break;
        case 3: k_attn_gqa_splitk_p1<3, true, KV_Q8><<<g_dense, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], 0, d_pos, n_head, n_head_kv, sp, top_k_blocks); break;
        case 4: k_attn_gqa_splitk_p1<4, true, KV_Q8><<<g_dense, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], 0, d_pos, n_head, n_head_kv, sp, top_k_blocks); break;
        case 5: k_attn_gqa_splitk_p1<5, true, KV_Q8><<<g_dense, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], 0, d_pos, n_head, n_head_kv, sp, top_k_blocks); break;
        case 6: k_attn_gqa_splitk_p1<6, true, KV_Q8><<<g_dense, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], 0, d_pos, n_head, n_head_kv, sp, top_k_blocks); break;
        case 7: k_attn_gqa_splitk_p1<7, true, KV_Q8><<<g_dense, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], 0, d_pos, n_head, n_head_kv, sp, top_k_blocks); break;
        case 8: k_attn_gqa_splitk_p1<8, true, KV_Q8><<<g_dense, b1, 0, stream>>>(q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], 0, d_pos, n_head, n_head_kv, sp, top_k_blocks); break;
        case 16:
            g_dense.z = 4;
            k_attn_gqa_splitk_p1<4, true, KV_Q8, 16><<<g_dense, b1, 0, stream>>>(
                q, k_cache, v_cache, g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
                0, d_pos, n_head, n_head_kv, sp, top_k_blocks);
            break;
    }
    // 2. Long-context sparse kernel (immediate exit when (d_pos[0] + M) / 4 <= top_k_blocks)
    dim3 g_sparse(n_head_kv * g_blocks, FC_QSA_DECODE_SPLITS, M);
    k_attn_gqa_splitk_qsa_p1<true, KV_Q8, false, false><<<g_sparse, b1, 0, stream>>>(
        q, gate, k_cache, v_cache, selected_blocks,
        g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], nullptr,
        M, 0, d_pos, n_head, n_head_kv, top_k_blocks, FC_QSA_DECODE_SPLITS, sp
    );
    // 3. Unified split-K phase 2 reduction + sigmoid gate (+ optional Q8_1 pack)
    dim3 g2(n_head, M);
    k_attn_gqa_splitk_p2<true, OUT_Q8_1><<<g2, 32, 0, stream>>>(
        g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
        gate, out_ptr, M, 0, d_pos, -(1000 + top_k_blocks), n_head
    );
    return (int)cudaGetLastError();
}

template<bool KV_Q8, bool OUT_Q8_1>
static inline int fc_launch_attn_qsa_host(
    const float* q, const float* gate,
    const void* k_cache, const void* v_cache,
    const int32_t* selected_blocks,
    void* out_ptr, int M, int pos_start,
    int n_head, int n_head_kv, int top_k_blocks, cudaStream_t stream
) {
    if (((pos_start + M) >> 2) <= top_k_blocks) {
        if (M >= 1 && M <= 8) {
            return fc_launch_attn_decode_flash<false, KV_Q8, OUT_Q8_1>(
                q, gate, k_cache, v_cache, out_ptr, M, pos_start, nullptr, n_head, n_head_kv, stream
            );
        }
        return fc_launch_attn_prefill_flash<KV_Q8, OUT_Q8_1>(
            q, gate, k_cache, v_cache, out_ptr, M, pos_start, n_head, n_head_kv, stream
        );
    }

    const FcKvSpillArg sp = fc_kv_lookup_host(k_cache, v_cache);
    const int gqa = n_head / n_head_kv;
    const int g_blocks = (gqa + 7) >> 3;
    dim3 b1(32, 8);
    if (M >= 32) {
        dim3 g1(n_head_kv * g_blocks, 1, M);
        k_attn_gqa_splitk_qsa_p1<false, KV_Q8, true, OUT_Q8_1><<<g1, b1, 0, stream>>>(
            q, gate, k_cache, v_cache, selected_blocks,
            nullptr, nullptr, nullptr, out_ptr,
            M, pos_start, nullptr, n_head, n_head_kv, top_k_blocks, 1, sp
        );
        return (int)cudaGetLastError();
    }

    int dev = 0; cudaGetDevice(&dev);
    if (!g_attn_part_m[dev]) fc_init_attn_splitk_scratch_dev(dev);
    const int n_splits = (M <= 16) ? FC_QSA_DECODE_SPLITS : 16;
    dim3 g1(n_head_kv * g_blocks, n_splits, M);
    k_attn_gqa_splitk_qsa_p1<false, KV_Q8, false, false><<<g1, b1, 0, stream>>>(
        q, gate, k_cache, v_cache, selected_blocks,
        g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev], nullptr,
        M, pos_start, nullptr, n_head, n_head_kv, top_k_blocks, n_splits, sp
    );
    dim3 g2(n_head, M);
    k_attn_gqa_splitk_p2<false, OUT_Q8_1><<<g2, 32, 0, stream>>>(
        g_attn_part_m[dev], g_attn_part_l[dev], g_attn_part_o[dev],
        gate, out_ptr, M, pos_start, nullptr, n_splits, n_head
    );
    return (int)cudaGetLastError();
}

extern "C" {

int fc_qsa_prep_and_pool(
    const float* idx_qk_raw,
    const float* q_norm,
    const float* k_norm,
    uint16_t* idx_q_out,
    uint16_t* idx_k_cache,
    float* ring_raw,
    int32_t* ring_pos,
    int M, int pos_start, int rope_pos_start,
    const int32_t* d_pos,
    const int32_t* mrope_tyx,
    int sect_h, int sect_w,
    int idx_n_head, int idx_head_dim,
    int rope_dim, float rope_base, float eps,
    void* stream
) {
    if (M <= 0 || idx_head_dim != 128) return -1;
    cudaStream_t s = (cudaStream_t)stream;
    dim3 g1(idx_n_head + 1, M);
    const int n_tail = (M < FC_QSA_RING_SLOTS) ? M : FC_QSA_RING_SLOTS;
    if (d_pos != nullptr) {
        k_qsa_prep_q_and_pool_k<true><<<g1, 64, 0, s>>>(
            idx_qk_raw, q_norm, k_norm, idx_q_out, idx_k_cache,
            ring_raw, ring_pos, 0, 0, d_pos, nullptr, sect_h, sect_w,
            idx_n_head, idx_head_dim, rope_dim, rope_base, eps
        );
        k_qsa_commit_raw_tail<true><<<n_tail, 128, 0, s>>>(
            idx_qk_raw, ring_raw, ring_pos, M, n_tail, 0, 0, d_pos, nullptr,
            idx_n_head, idx_head_dim
        );
    } else {
        k_qsa_prep_q_and_pool_k<false><<<g1, 64, 0, s>>>(
            idx_qk_raw, q_norm, k_norm, idx_q_out, idx_k_cache,
            ring_raw, ring_pos, pos_start, rope_pos_start, nullptr, mrope_tyx, sect_h, sect_w,
            idx_n_head, idx_head_dim, rope_dim, rope_base, eps
        );
        k_qsa_commit_raw_tail<false><<<n_tail, 128, 0, s>>>(
            idx_qk_raw, ring_raw, ring_pos, M, n_tail, pos_start, rope_pos_start, nullptr, mrope_tyx,
            idx_n_head, idx_head_dim
        );
    }
    return (int)cudaGetLastError();
}

int fc_qsa_score_and_select(
    const uint16_t* idx_q_bf16,
    const uint16_t* idx_k_cache,
    float* scores_scratch,
    int32_t* selected_out,
    int M, int pos_start,
    const int32_t* d_pos,
    int score_stride,
    int idx_n_head, int idx_head_dim, int top_k_blocks,
    void* stream
) {
    if (M <= 0 || idx_n_head != 4 || idx_head_dim != 128 || top_k_blocks <= 0) return -1;
    cudaStream_t s = (cudaStream_t)stream;
    if (d_pos != nullptr) {
        if (M > FC_QSA_Q_TILE) return -1;
#if defined(FC_STRIX_HALO)
        if (M <= 2) {
            k_strix_qsa_scores<2, 4><<<256, dim3(32, 4), 0, s>>>(
                idx_q_bf16, idx_k_cache, scores_scratch, 0, M, 0, d_pos, score_stride, top_k_blocks);
        } else if (M <= 4) {
            k_strix_qsa_scores<4, 4><<<256, dim3(32, 4), 0, s>>>(
                idx_q_bf16, idx_k_cache, scores_scratch, 0, M, 0, d_pos, score_stride, top_k_blocks);
        } else {
            k_strix_qsa_scores<8, 1><<<dim3(512, (M + 7) / 8), dim3(32, 1), 0, s>>>(
                idx_q_bf16, idx_k_cache, scores_scratch, 0, M, 0, d_pos, score_stride, top_k_blocks);
        }
        if (M <= 8 && top_k_blocks == 512 && score_stride >= 8192) {
            k_strix_qsa_parts<<<dim3(M > 4 ? 16 : 32, M), 256, 0, s>>>(
                scores_scratch, M, d_pos, 0, score_stride, (size_t)M * score_stride);
        }
#else
        k_qsa_score_blocks<true><<<128, 256, 0, s>>>(
            idx_q_bf16, idx_k_cache, scores_scratch,
            M, 0, M, 0, d_pos, score_stride, top_k_blocks
        );
#endif
        k_qsa_select_top512<true><<<M, 256, 0, s>>>(
            scores_scratch, selected_out,
            M, 0, 0, d_pos, score_stride, top_k_blocks
        );
        return (int)cudaGetLastError();
    }

    const int max_complete = (pos_start + M) >> 2;
    if (max_complete <= top_k_blocks) return 0; // short context: dense attention, zero work!

    int group = FC_QSA_Q_TILE;
#if defined(FC_STRIX_HALO)
    // The API provides 16 * score_stride floats. Static positions let us
    // pack rows down to the active context without increasing that bound.
    if (score_stride < max_complete) return -1;
    // After splitting the scan, 40 merges per group on the 8060S
    // beat both a narrower group and filling the scratch with 128 rows.
    // Align the start of each long score row to a 256-byte boundary.
    const int parts = top_k_blocks == 512 ? fc_qsa_parts(max_complete, 0) : 1;
    const int pitch = parts > 1 ? ((max_complete + parts * 1024 + 63) & ~63) : max_complete;
    const size_t rows = (size_t)FC_QSA_Q_TILE * score_stride / pitch;
    const size_t limit = parts > 1 ? 40 : 128;
    group = (int)(rows < limit ? rows : limit) & ~3;
    score_stride = pitch;
#endif
    for (int q0 = 0; q0 < M; q0 += group) {
        const int q_cnt = (q0 + group <= M) ? group : (M - q0);
#if defined(FC_STRIX_HALO)
        // At maximum context the scratch holds fewer query rows.
        // Increase the number of waves scanning keys to compensate.
        const int waves = q_cnt <= 16 ? 512 : (q_cnt <= 32 ? 256 : 128);
        k_strix_qsa_scores<8, 1><<<dim3(waves, (q_cnt + 7) / 8), dim3(32, 1), 0, s>>>(
            idx_q_bf16, idx_k_cache, scores_scratch, q0, q_cnt,
            pos_start, nullptr, score_stride, top_k_blocks);
        if (parts > 1) {
            k_strix_qsa_parts<<<dim3(parts, q_cnt), 256, 0, s>>>(
                scores_scratch, 0, nullptr, pos_start + q0, score_stride, max_complete);
        }
#else
        const int tile_max_c = (pos_start + q0 + q_cnt) >> 2;
        int n_cta = (tile_max_c + 7) >> 3;
        if (n_cta < 1) n_cta = 1;
        if (n_cta > 256) n_cta = 256;
        k_qsa_score_blocks<false><<<n_cta, 256, 0, s>>>(
            idx_q_bf16, idx_k_cache, scores_scratch,
            M, q0, q_cnt, pos_start, nullptr, score_stride, top_k_blocks
        );
#endif
        k_qsa_select_top512<false><<<q_cnt, 256, 0, s>>>(
            scores_scratch, selected_out,
            M, q0, pos_start, nullptr, score_stride, top_k_blocks
        );
    }
    return (int)cudaGetLastError();
}

int fc_attn_gqa_qsa(
    const float* q,
    const float* gate,
    const void* k_cache,
    const void* v_cache,
    const int32_t* selected_blocks,
    void* out_ptr,
    int M, int pos_start,
    const int32_t* d_pos,
    int n_head, int n_head_kv, int head_dim, int top_k_blocks,
    int kv_q8, int out_q8_1,
    void* stream
) {
    (void)head_dim;
    cudaStream_t s = (cudaStream_t)stream;
    if (d_pos != nullptr) {
        if (kv_q8) {
            if (out_q8_1) return fc_launch_attn_qsa_dpos<true, true>(q, gate, k_cache, v_cache, selected_blocks, out_ptr, M, d_pos, n_head, n_head_kv, top_k_blocks, s);
            else          return fc_launch_attn_qsa_dpos<true, false>(q, gate, k_cache, v_cache, selected_blocks, out_ptr, M, d_pos, n_head, n_head_kv, top_k_blocks, s);
        } else {
            if (out_q8_1) return fc_launch_attn_qsa_dpos<false, true>(q, gate, k_cache, v_cache, selected_blocks, out_ptr, M, d_pos, n_head, n_head_kv, top_k_blocks, s);
            else          return fc_launch_attn_qsa_dpos<false, false>(q, gate, k_cache, v_cache, selected_blocks, out_ptr, M, d_pos, n_head, n_head_kv, top_k_blocks, s);
        }
    } else {
        if (kv_q8) {
            if (out_q8_1) return fc_launch_attn_qsa_host<true, true>(q, gate, k_cache, v_cache, selected_blocks, out_ptr, M, pos_start, n_head, n_head_kv, top_k_blocks, s);
            else          return fc_launch_attn_qsa_host<true, false>(q, gate, k_cache, v_cache, selected_blocks, out_ptr, M, pos_start, n_head, n_head_kv, top_k_blocks, s);
        } else {
            if (out_q8_1) return fc_launch_attn_qsa_host<false, true>(q, gate, k_cache, v_cache, selected_blocks, out_ptr, M, pos_start, n_head, n_head_kv, top_k_blocks, s);
            else          return fc_launch_attn_qsa_host<false, false>(q, gate, k_cache, v_cache, selected_blocks, out_ptr, M, pos_start, n_head, n_head_kv, top_k_blocks, s);
        }
    }
}

} // extern "C"

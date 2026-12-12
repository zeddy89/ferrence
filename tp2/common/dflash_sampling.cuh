#pragma once

// Shared by the CUDA and HIP selectors. Keep token IDs, confidence and the
// entire proposal distribution in lockstep with Rust DF_DRAFT_OUT_WORDS.
// SplitMix64 uniform [0, 1) draw for GPU-side temperature-matched DFlash2 sampling
static __device__ __forceinline__ float fc_df_uniform01(uint64_t seed, int step) {
    uint64_t z = seed + (uint64_t)(step + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (float)(z >> 40) * (1.0f / 16777216.0f);
}

// Shared selector finalize step (thread k==0 && lane==0):
// Writes draft_out[step], conf[step], and exact 16-candidate q_ids & q_probs into draft_out!
// Layout of draft_out (int32/float32 union, total = n_draft * 34 words):
//   [0 .. n_draft)                   : i32 chosen draft token IDs
//   [n_draft .. 2*n_draft)           : f32 per-step confidence
//   [2*n_draft .. 2*n_draft+16*n_d)  : i32 q_ids[step * 16 + j]
//   [18*n_draft .. 34*n_draft)       : f32 q_probs[step * 16 + j]
static __device__ __forceinline__ int32_t fc_df_select_step(
    const float* s_scores,
    const int32_t* cand_ids_step,
    int32_t* draft_out,
    int step, int n_draft, int top_k,
    float temp, float top_p, uint64_t rng_seed
) {
    int best_k = 0;
    float best_s = s_scores[0];
    for (int j = 1; j < top_k; ++j) {
        if (s_scores[j] > best_s) { best_s = s_scores[j]; best_k = j; }
    }
    int32_t* q_ids_dst = draft_out + 2 * n_draft + step * 16;
    float* q_p_dst = ((float*)draft_out) + (2 + 16) * n_draft + step * 16;
    for (int j = 0; j < 16; ++j) {
        q_ids_dst[j] = (j < top_k) ? cand_ids_step[j] : -1;
        q_p_dst[j] = 0.0f;
    }

    if (temp <= 1e-5f) {
        const int32_t chosen = cand_ids_step[best_k];
        float denom = 0.0f;
        for (int j = 0; j < top_k; ++j) denom += expf(s_scores[j] - best_s);
        draft_out[step] = chosen;
        ((float*)draft_out)[n_draft + step] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        q_p_dst[best_k] = 1.0f;
        return chosen;
    }

    // Temperature-matched softmax over top_k candidates (+ optional top_p nucleus truncation!)
    const float inv_t = 1.0f / temp;
    float ps[16];
    int ord[16];
    float sum_p = 0.0f;
    for (int j = 0; j < top_k; ++j) {
        ps[j] = expf((s_scores[j] - best_s) * inv_t);
        sum_p += ps[j];
        ord[j] = j;
    }
    const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
    for (int j = 0; j < top_k; ++j) ps[j] *= inv_sum;

    // Insertion sort indices by descending probability (16 elems -> ~15 ns)
    for (int i = 1; i < top_k; ++i) {
        int key = ord[i];
        float kv = ps[key];
        int j = i - 1;
        while (j >= 0 && ps[ord[j]] < kv) {
            ord[j + 1] = ord[j];
            --j;
        }
        ord[j + 1] = key;
    }

    // Apply top_p truncation (matching target sampler nucleus)
    float kept_sum = 0.0f;
    int n_keep = 0;
    const float tp = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    for (int i = 0; i < top_k; ++i) {
        float pv = ps[ord[i]];
        kept_sum += pv;
        n_keep = i + 1;
        if (kept_sum >= tp) break;
    }
    const float renorm = (kept_sum > 0.0f) ? (1.0f / kept_sum) : 0.0f;
    for (int i = 0; i < n_keep; ++i) {
        q_p_dst[ord[i]] = ps[ord[i]] * renorm;
    }

    // Draw sample from normalized q distribution
    const float u = fc_df_uniform01(rng_seed, step);
    float cdf = 0.0f;
    int chosen_k = ord[0];
    for (int i = 0; i < n_keep; ++i) {
        const int idx = ord[i];
        cdf += q_p_dst[idx];
        chosen_k = idx;
        if (u < cdf) break;
    }
    const int32_t chosen = cand_ids_step[chosen_k];
    // For confidence / adaptive M in sampled p/q mode: report unscaled T=1 top-1 prob
    // (host knows sampled mode and applies calibrated survival curve)
    float denom1 = 0.0f;
    for (int j = 0; j < top_k; ++j) denom1 += expf(s_scores[j] - best_s);
    draft_out[step] = chosen;
    ((float*)draft_out)[n_draft + step] = (denom1 > 0.0f) ? (1.0f / denom1) : 0.0f;
    return chosen;
}

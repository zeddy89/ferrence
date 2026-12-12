#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int device_id;
    char name[128];
    int sm_major;
    int sm_minor;
    int multi_processor_count;
    size_t total_mem_bytes;
    size_t free_mem_bytes;
    size_t l2_cache_bytes;
    size_t persisting_l2_max_bytes;
} FerrenceDeviceInfo;

// Runtime wrappers
int fc_device_count(void);
int fc_device_info(int dev, FerrenceDeviceInfo* out);
int fc_set_device(int dev);
int fc_malloc(void** ptr, size_t bytes);
int fc_free(void* ptr);
int fc_malloc_host(void** ptr, size_t bytes);
int fc_free_host(void* ptr);
int fc_memcpy_h2d(void* dst, const void* src, size_t bytes);
int fc_memcpy_d2h(void* dst, const void* src, size_t bytes);
int fc_memcpy_d2d(void* dst, const void* src, size_t bytes);
int fc_memset(void* dst, int val, size_t bytes);
int fc_stream_create(void** stream);
int fc_stream_destroy(void* stream);
int fc_stream_sync(void* stream);
int fc_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream);
int fc_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream);
int fc_memset_async(void* dst, int val, size_t bytes, void* stream);
int fc_device_sync(void);
const char* fc_last_error_string(void);

// Quantized GEMV / small-M GEMM: y[M, N] = x[M, K] @ W[N, K]^T
// ggml_type: 0=F32, 1=F16, 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K, 20=IQ4_NL, 30=BF16
int fc_gemv(
    const void* W, int ggml_type,
    const float* x, float* y,
    int M, int N, int K,
    void* stream
);

// Fused MoE top-K gate + up + SwiGLU:
// h[M, top_k, inter] = silu(W_gate[exp] @ x[t]) * (W_up[exp] @ x[t])
int fc_moe_gate_up_swiglu(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const float* x,
    const int32_t* expert_ids,
    float* h_out,
    int M, int top_k, int inter, int K,
    void* stream
);

// Fused MoE down projection + weighted reduction + shared expert gated add:
// y[M, N] = sum_{k=0..top_k-1} w[t,k] * (W_down[exp_k] @ h[t,k]) + shexp_out[t] * sigmoid(dot(shexp_gate_w, x[t]))
int fc_moe_down_combine(
    const void* W_down, int down_type,
    const float* h_in,
    const int32_t* expert_ids,
    const float* expert_weights,
    const float* shexp_out,
    const float* shexp_gate_w, // F32 [K]
    const float* cur_x,        // F32 [M, K]
    float* y_out,
    int M, int top_k, int N, int inter, int K,
    void* stream
);

// Fused shared-expert SwiGLU: h[M, inter] = silu(W_gate @ x) * (W_up @ x)
int fc_dense_gate_up_swiglu(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const float* x,
    float* h_out,
    int M, int inter, int K,
    void* stream
);

// Token embedding lookup -> replicate across hc streams into res_hc[M, hc, embd]
int fc_embed_lookup_hc(
    const void* tok_embd, int dtype,
    const int32_t* token_ids,
    float* res_hc,
    int M, int embd, int hc,
    void* stream
);

// Hyper-Connections ops
int fc_hc_norm(
    const float* res_hc, // [M, hc, embd]
    const float* w_norm, // [hc, embd]
    float* xn_out,       // [M, hc * embd]
    int M, int embd, int hc, float eps,
    void* stream
);

// Scale lo_inject[M, lr + (has_inject?hc:0)] by 1/hc, split into contiguous lo_out[M, lr] (with SiLU) and inject_out[M, hc]
int fc_hc_scale_silu_split(
    const float* lo_inject,
    float* lo_out,
    float* inject_out, // nullable when has_inject == 0
    int M, int lr, int hc, int has_inject,
    void* stream
);

// mixed[M, embd] = (1/hc) * sum_c xn[M, c, embd] * sigmoid(gate[M, c, embd])

// Fused hc_up GEMV + sigmoid gate + mean over hc streams -> mixed[M, embd]
int fc_hc_up_pre_mix(
    const void* W_up, int up_type,
    const float* lo,     // [M, lr]
    const float* xn,     // [M, hc * embd]
    float* mixed,        // [M, embd]
    int M, int embd, int hc, int lr,
    void* stream
);

int fc_hc_pre_mix(
    const float* xn,
    const float* gate,
    float* mixed,
    int M, int embd, int hc,
    void* stream
);

// res_hc[t, c, d] += block_out[t, d] * (2 * sigmoid(inject[t, c]))
int fc_hc_combine(
    float* res_hc,
    const float* block_out,
    const float* inject, // contiguous [M, hc]
    int M, int embd, int hc,
    void* stream
);
int fc_hc_combine_norm_f32(
    float* res_hc,
    const float* block_out,
    const float* inject,
    const float* w_norm,
    float* xn_out,
    int M, int embd, int hc, float eps,
    void* stream
);
int fc_hc_combine_norm_fp8(
    float* res_hc,
    const float* block_out,
    const float* inject,
    const float* w_norm,
    void* qx_xn_fp8,
    int M, int embd, int hc, float eps,
    void* stream
);
int fc_hc_norm_fp8(
    const float* res_hc,
    const float* w_norm,
    void* qx_xn_fp8,
    int M, int embd, int hc, float eps,
    void* stream
);
int fc_blas_hc_mix_fp8(
    const void* W_down_fp8,
    const void* W_inject_bf16,
    const void* W_up_fp8,
    const void* qx_xn_fp8,
    float* inject_out,
    float* cur_out,
    int M, int embd, int hc, int lr,
    void* stream
);

// PLE Layer 1 ops
// Step 1: grouped RMSNorm on key & res_hc, signed-sqrt gate, gated = val * gate, grouped RMSNorm on gated -> normed
int fc_ple_gate_norm(
    const float* key_in,      // [M, hc, embd]
    const float* val_in,      // [M, embd]
    const float* res_hc,      // [M, hc, embd]
    const float* w_norm_key,  // [hc, embd]
    const float* w_norm_qry,  // [hc, embd]
    const float* w_norm_conv, // [hc, embd]
    float* gated_out,         // [M, hc, embd]
    float* normed_out,        // [M, hc, embd]
    int M, int embd, int hc, float eps,
    void* stream
);

// Step 2: dilated depthwise causal conv (kern=4, dil=3, hist=9) + silu + res_hc += gated + conv_out
int fc_ple_dilated_conv_add(
    float* res_hc,            // [M, hc_dim] in/out
    const float* gated,       // [M, hc_dim]
    const float* normed,      // [M, hc_dim]
    const void* w_conv_f16,   // F16 [hc_dim, 4] (ne0=4, ne1=hc_dim)
    float* ple_conv_state,    // [hc_dim, 9] in/out
    int M, int hc_dim, int kern, int dil,
    void* stream
);

// GDN Linear Attention ops
// Causal depthwise conv1d (k=4) + SiLU + L2 norm on Q (16x128) & K (16x128)
int fc_gdn_conv_silu_l2(
    const float* qkv_z,       // [M, 12288] (first 8192 = qkv)
    const float* conv_w,      // [8192, 4] F32 (ne0=4, ne1=8192)
    float* conv_state,        // [8192, 3] F32 in/out
    float* qkv_out,           // [M, 8192] F32
    int M, int qkv_dim, int total_qkvz_dim,
    int n_k_heads, int head_dim, float eps,
    void* stream
);

// Beta & Alpha activation: beta = sigmoid(ba[0..32]), gate = softplus(ba[32..64] + dt) * ssm_a
int fc_gdn_beta_alpha(
    const float* ba,          // [M, 64]
    const float* ssm_dt,      // [32]
    const float* ssm_a,       // [32]
    float* beta_out,          // [M, 32]
    float* gate_out,          // [M, 32]
    int M, int n_v_heads,
    void* stream
);

// Recurrent Gated Delta Net step (state layout: [n_v_heads, head_dim (col), head_dim (row)])
int fc_gdn_recurrence(
    const float* qkv_conv,    // [M, 8192] (Q: 0..2048, K: 2048..4096, V: 4096..8192)
    const float* gate,        // [M, 32]
    const float* beta,        // [M, 32]
    float* state,             // [32, 128, 128] in/out
    float* out,               // [M, 4096]
    int M, int n_k_heads, int n_v_heads, int head_dim,
    void* stream
);
int fc_gdn_recurrence_split(
    const float* qkv_conv, const float* gate, const float* beta,
    const float* state_in, float* state_out, float* out,
    int M, int n_k_heads, int n_v_heads, int head_dim, void* stream
);

// GDN output gated norm: out[t, h, d] = rms_norm(in[t, h], ssm_norm, eps)[d] * sigmoid(qkv_z[t, 8192 + h*128 + d])
int fc_gdn_norm_sigmoid_gate(
    const float* gdn_out,     // [M, 4096]
    const float* qkv_z,       // [M, 12288]
    const float* ssm_norm,    // [128]
    float* out,               // [M, 4096]
    int M, int n_v_heads, int head_dim, int z_offset, int qkvz_stride, float eps,
    void* stream
);

// Full Attention ops
// Extract interleaved Q/gate from q_full [M, 8192], apply Q/K RMSNorm + partial half-split IMRoPE (rope_dim=64), store K/V to FP16 KV cache
int fc_attn_prep_qk_store_kv(
    const float* q_full,      // [M, n_head * 2 * head_dim]
    const float* k_in,        // [M, n_head_kv * head_dim]
    const float* v_in,        // [M, n_head_kv * head_dim]
    const float* q_norm,      // [head_dim]
    const float* k_norm,      // [head_dim]
    float* q_out,             // [M, n_head * head_dim]
    float* gate_out,          // [M, n_head * head_dim]
    void* k_cache_f16,        // [max_ctx, n_head_kv, head_dim] F16
    void* v_cache_f16,        // [max_ctx, n_head_kv, head_dim] F16
    int M, int pos_start, int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps,
    void* stream
);

// Causal GQA attention + fused sigmoid(gate) output gating
int fc_attn_gqa_causal_gated(
    const float* q,           // [M, n_head, head_dim]
    const float* gate,        // [M, n_head, head_dim]
    const void* k_cache_f16,  // [max_ctx, n_head_kv, head_dim] F16
    const void* v_cache_f16,  // [max_ctx, n_head_kv, head_dim] F16
    float* out,               // [M, n_head, head_dim]
    int M, int pos_start, int n_head, int n_head_kv, int head_dim,
    void* stream
);

// MoE Router: softmax over n_expert, select top_k, renormalize weights
int fc_moe_router_topk(
    const float* logits,      // [M, n_expert]
    int32_t* expert_ids,      // [M, top_k]
    float* expert_weights,    // [M, top_k]
    int M, int n_expert, int top_k,
    void* stream
);

// Fast GPU argmax over n_vocab floats -> writes single int32_t to out_idx (device ptr)
int fc_argmax_f32(
    const float* logits,
    int32_t* out_idx,
    int n_vocab,
    void* stream
);


int fc_event_create(void** ev);
int fc_event_destroy(void* ev);
int fc_event_record(void* ev, void* stream);
int fc_event_sync(void* ev);
float fc_event_elapsed_ms(void* start, void* end);


// CUDA Graphs & Hardware L2 Persistence (V3)
int fc_init_scratch(int dev);
int fc_set_l2_persist(int dev, void* stream, void* base_ptr, size_t num_bytes);
int fc_stream_begin_capture(void* stream);
int fc_stream_end_capture(void* stream, void** graph_exec_out);
int fc_graph_launch(void* graph_exec, void* stream);
int fc_graph_exec_destroy(void* graph_exec);

// Device-resident pos variants for static CUDA Graph capture (M == 1)
int fc_attn_prep_qk_store_kv_dpos(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    float* q_out, float* gate_out,
    void* k_cache_f16, void* v_cache_f16,
    const int32_t* d_pos, int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps,
    void* stream
);

int fc_attn_gqa_causal_gated_dpos(
    const float* q, const float* gate,
    const void* k_cache_f16, const void* v_cache_f16,
    float* out,
    const int32_t* d_pos, int n_head, int n_head_kv, int head_dim,
    void* stream
);

// Graph-safe MoE down combine with caller-provided scalar scratch (no lazy cudaMalloc!)
int fc_moe_down_combine_scratch(
    const void* W_down, int down_type,
    const float* h_in,
    const int32_t* expert_ids,
    const float* expert_weights,
    const float* shexp_out,
    const float* shexp_gate_w,
    const float* cur_x,
    float* shexp_scalar_scratch,
    float* y_out,
    int M, int top_k, int N, int inter, int K,
    void* stream
);


// V4B: Pre-quantized & fused Q8_1 pipelines (eliminates ~360 redundant quantize launches/tok!)
int fc_quantize_q8_1(const float* x, void* qx_out, int M, int K, void* stream);

int fc_gemv_q8_1(
    const void* W, int ggml_type,
    const void* qx, const float* x_fb, float* y,
    int M, int N, int K,
    void* stream
);

int fc_moe_gate_up_swiglu_q8_1(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const void* qx, const float* x_fb,
    const int32_t* expert_ids,
    float* h_out,
    void* qh_out,
    int M, int top_k, int inter, int K,
    void* stream
);

int fc_moe_down_combine_q8_1(
    const void* W_down, int down_type,
    const void* qh_in, const float* h_fb,
    const int32_t* expert_ids,
    const float* expert_weights,
    const float* shexp_out,
    const float* shexp_gate_w,
    const float* cur_x,
    float* shexp_scalar_scratch,
    float* y_out,
    int M, int top_k, int N, int inter, int K,
    void* stream
);

int fc_dense_gate_up_swiglu_q8_1(
    const void* W_gate, int gate_type,
    const void* W_up, int up_type,
    const void* qx, const float* x_fb,
    float* h_out,
    int M, int inter, int K,
    void* stream
);

int fc_hc_norm_q8_1(
    const float* res_hc, const float* w_norm,
    float* xn_out, void* qx_xn_out,
    int M, int embd, int hc, float eps,
    void* stream
);


// V5B: DFlash2 + Rollback Verify ops
int fc_hc_stream_mean_tap(const float* res_hc, float* feat_out, int M, int embd, int hc, int n_taps, int tap_idx, void* stream);
int fc_copy_tap_f32(
    const float* src_cur, float* feat_out,
    int M, int embd, int n_taps, int tap_idx, void* stream
);
int fc_embed_lookup_plain(const void* tok_embd, int dtype, const int32_t* token_ids, float* out, int M, int embd, void* stream);
int fc_rms_norm_f32(const float* x, const float* w, float* y, int M, int D, float eps, void* stream);
int fc_add_inplace_f32(float* dst, const float* src, int n, void* stream);
int fc_dflash2_dyn_conv(const float* x, const float* dyn, const float* base, float* out, int B, int embd, int kern, int group_size, int side, void* stream);
int fc_dflash_inject_kv(const float* k_in, const float* v_in, const float* k_norm, void* k_cache_f16, void* v_cache_f16, int M, int pos_start, int max_ctx, int n_kv, int head_dim, float rope_base, float eps, void* stream);
int fc_dflash_qk_norm_rope(float* q_io, float* k_io, const float* q_norm, const float* k_norm, int B, int pos_start, int n_head, int n_kv, int head_dim, float rope_base, float eps, void* stream);
int fc_dflash_gqa_attn(const float* q, const void* k_cache_f16, const void* v_cache_f16, const float* k_blk, const float* v_blk, float* out, int B, int ctx_len, int max_ctx, int swa_window, int n_head, int n_kv, int causal, void* stream);
int fc_dflash2_select_draft(const float* logits_draft, const void* sel_prev_q8, const void* sel_next_q8, const float* gate, int32_t anchor_tok, int32_t* part_ids, float* part_vals, int32_t* cand_ids, float* cand_vals, int32_t* draft_out, int n_draft, int n_vocab, int top_k, int rank, void* stream);
int fc_argmax_batch_f32(const float* logits, int32_t* out_ids, int M, int n_vocab, void* stream);
int fc_topk_candidates_batch_f32(const float* logits, float* out_vals, int32_t* out_ids, int M, int n_vocab, void* stream);
int fc_conv_state_advance(float* conv_state, const float* saved, int n_commit, int dim, int hist, int stride, void* stream);
int fc_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream);


int fc_attn_prep_qk_store_kv_dpos_m(const float* q_full, const float* k_in, const float* v_in, const float* q_norm, const float* k_norm, float* q_out, float* gate_out, void* k_cache_f16, void* v_cache_f16, const int32_t* d_pos, int M, int n_head, int n_head_kv, int head_dim, int rope_dim, float rope_base, float eps, void* stream);
int fc_attn_gqa_causal_gated_dpos_m(const float* q, const float* gate, const void* k_cache_f16, const void* v_cache_f16, float* out, const int32_t* d_pos, int M, int n_head, int n_head_kv, int head_dim, void* stream);


int fc_dflash_qk_norm_rope_dmeta(
    float* q, float* k, const float* q_norm, const float* k_norm,
    int M, const int32_t* d_meta, int n_head, int n_kv, int head_dim,
    float rope_base, float eps, void* stream
);
int fc_dflash_gqa_attn_dmeta(
    const float* q, const void* k_cache_f16, const void* v_cache_f16,
    const float* k_blk, const float* v_blk, float* out,
    int B, const int32_t* d_meta, int max_ctx, int swa_window,
    int n_head, int n_kv, int causal, void* stream
);
int fc_dflash2_select_draft_dmeta(
    const float* logits_draft, const void* sel_prev_q8, const void* sel_next_q8,
    const float* gate, const int32_t* d_meta,
    int32_t* part_ids, float* part_vals, int32_t* cand_ids, float* cand_vals, int32_t* draft_out,
    int n_draft, int n_vocab, int top_k, int rank, void* stream
);


int fc_attn_prep_qk_store_kv_q8(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    float* q_out, float* gate_out,
    void* k_cache_q8, void* v_cache_q8,
    int M, int pos_start, int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, void* stream
);
int fc_attn_prep_qk_store_kv_dpos_m_q8(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    float* q_out, float* gate_out,
    void* k_cache_q8, void* v_cache_q8,
    const int32_t* d_pos, int M, int n_head, int n_head_kv, int head_dim,
    int rope_dim, float rope_base, float eps, void* stream
);
int fc_attn_gqa_causal_gated_kvq8(
    const float* q, const float* gate,
    const void* k_cache_q8, const void* v_cache_q8,
    float* out, int M, int pos_start, int n_head, int n_head_kv, int head_dim, void* stream
);
int fc_attn_gqa_causal_gated_dpos_m_kvq8(
    const float* q, const float* gate,
    const void* k_cache_q8, const void* v_cache_q8,
    float* out, const int32_t* d_pos, int M, int n_head, int n_head_kv, int head_dim, void* stream
);
int fc_attn_gqa_causal_gated_q8_1_kvq8(
    const float* q, const float* gate, const void* k_cache_q8, const void* v_cache_q8,
    void* qx_out, int M, int pos_start, int n_head, int n_head_kv, int head_dim, void* stream
);
int fc_attn_gqa_causal_gated_dpos_m_q8_1_kvq8(
    const float* q, const float* gate, const void* k_cache_q8, const void* v_cache_q8,
    void* qx_out, const int32_t* d_pos, int M, int n_head, int n_head_kv, int head_dim, void* stream
);

// True TP=2 P2P AllReduce communicator
typedef struct {
    int dev[2];
    int n_sites;
    int max_n;
    int max_pf_n;
    void* recv[2];
    void* flags[2];
    void* epoch[2];
    void* pf_buf[2];
    void* ev_pf[2];
} FcTpComm;

int fc_tp_init_comm(int dev0, int dev1, int n_sites, int max_n, int max_pf_n, FcTpComm* out);
int fc_tp_destroy_comm(FcTpComm* c);
int fc_tp_inc_epoch(const FcTpComm* c, int rank, void* stream);
int fc_tp_allreduce_f32(float* local_buf, int rank, int site, int n, int bf16_wire, const FcTpComm* c, void* stream);
int fc_tp_allreduce_prefill_f32(float* buf0, float* buf1, int n, const FcTpComm* c, void* stream0, void* stream1);
int fc_argmax_val_batch_f32(const float* logits, float* out_vals, int32_t* out_ids, int M, int n_vocab, int id_offset, void* stream);

int fc_tp_allreduce_hc_combine_norm_f16(
    const float* local_block_out, float* res_hc, const float* inject,
    const float* next_hc_norm, float* xn_out, void* xn_f16_out,
    float* tap_out, int n_taps, int tap_idx,
    int rank, int site, int M, int embd, int hc, float eps, int bf16_wire,
    const FcTpComm* c, void* stream
);
int fc_hc_norm_f16(const float* res_hc, const float* w_norm, float* xn_out, void* xn_f16_out, int M, int embd, int hc, float eps, void* stream);
int fc_gemv_row_fp8_f16(const void* W, const void* x_f16, float* y, int M, int N, int K, void* stream);
// M=1..8. Returns SiLU((x_bf16 @ W^T) / hc) for the TP2 low-rank HC projection.
int fc_hc_down_silu_row_fp8_bf16(const void* W, const void* x_bf16, float* lo, int M, int lr, int hc_dim, int hc, void* stream);

int fc_dflash2_select_draft_ext(const float* logits_draft, const void* sel_prev, const void* sel_next, int sel_dtype, const float* gate, int32_t anchor_tok, const int32_t* vocab_remap, int32_t* part_ids, float* part_vals, int32_t* cand_ids, float* cand_vals, int32_t* draft_out, int n_draft, int n_vocab, int top_k, int rank, void* stream);
int fc_dflash2_select_draft_dmeta_ext(const float* logits_draft, const void* sel_prev, const void* sel_next, int sel_dtype, const float* gate, const int32_t* d_meta, const int32_t* vocab_remap, int32_t* part_ids, float* part_vals, int32_t* cand_ids, float* cand_vals, int32_t* draft_out, int n_draft, int n_vocab, int top_k, int rank, void* stream);


int fc_ple_dilated_conv_add_slots(
    float* res_hc, const float* gated, const float* normed, const void* w_conv_f16,
    float* const* state_ptrs, const int32_t* slot_ids, int M, int hc_dim, void* stream
);
int fc_gdn_conv_silu_l2_slots(
    const float* qkv_z, const float* conv_w, float* const* conv_state_ptrs,
    const int32_t* slot_ids, float* qkv_out,
    int M, int qkv_dim, int total_qkvz_dim, int n_k_heads, int head_dim, float eps, void* stream
);
int fc_gdn_recurrence_slots(
    const float* qkv_conv, const float* gate, const float* beta,
    float* const* state_ptrs, const int32_t* slot_ids, float* out,
    int M, int n_k_heads, int n_v_heads, int head_dim, void* stream
);
int fc_attn_prep_qk_store_kv_slots(
    const float* q_full, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm, float* q_out, float* gate_out,
    void* k_cache, void* v_cache, const int32_t* slot_pos, const int32_t* slot_kv_base,
    int M, int n_head, int n_head_kv, int head_dim, int rope_dim, float rope_base, float eps, int kv_q8, void* stream
);
int fc_attn_gqa_decode_slots(
    const float* q, const float* gate, const void* k_cache, const void* v_cache,
    void* out_ptr, const int32_t* slot_pos, const int32_t* slot_kv_base,
    int M, int n_head, int n_head_kv, int kv_q8, int out_q8_1, void* stream
);

int fc_df_update_ctx_rows(
    void* dst_head, const void* src_head, int32_t* dst_remap,
    const int32_t* dst_slots, const int32_t* src_ids,
    int n_updates, int row_bytes, void* stream
);

// Tiered VRAM -> zero-copy Host-RAM KV spill table + host mapped memory helpers
int fc_kv_spill_register(
    int dev,
    const void* const* vram_ptrs,
    void* const* spill_ptrs,
    int count,
    int vram_ctx
);
int fc_host_register_mapped(void* ptr, size_t bytes);
int fc_host_get_device_pointer(void** out_dev, void* host_ptr);
int fc_host_unregister(void* ptr);

#ifdef __cplusplus
}
#endif


#![allow(dead_code)]
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};
use std::ptr::NonNull;

pub const BACKEND: &str = if cfg!(feature = "hip") { "HIP" } else { "CUDA" };

#[repr(C)]
#[derive(Debug, Clone)]
pub struct FerrenceDeviceInfo {
    pub device_id: c_int,
    pub name: [c_char; 128],
    pub sm_major: c_int,
    pub sm_minor: c_int,
    pub multi_processor_count: c_int,
    pub total_mem_bytes: usize,
    pub free_mem_bytes: usize,
    pub l2_cache_bytes: usize,
    pub persisting_l2_max_bytes: usize,
}

impl FerrenceDeviceInfo {
    pub fn name_str(&self) -> String {
        unsafe { CStr::from_ptr(self.name.as_ptr()) }.to_string_lossy().into_owned()
    }
}

// Optional verifier kernels, independent of the linear verifier and the
// collective transport. Do not require these symbols from a HIP library.
#[cfg(ferrence_tp_tree)]
extern "C" {
    pub fn fc_dflash2_tree_scores(
        prev: *const c_void, next: *const c_void, gate: *const f32,
        ids: *const i32, unary: *const f32, meta: *const i32, scores: *mut f32, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_tree_ple(
        res: *mut f32, gated: *const f32, normed: *const f32, weights: *const c_void,
        state: *const f32, meta: *const i32, m: c_int, dim: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_tree_conv(
        x: *const f32, w: *const f32, state: *const f32, out: *mut f32,
        meta: *const i32, m: c_int, dim: c_int, stride: c_int, nk: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_tree_recurrence(
        qkv: *const f32, gate: *const f32, beta: *const f32, state: *const f32,
        out: *mut f32, meta: *const i32, m: c_int, nk: c_int, nv: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_tree_attention(
        q_full: *const f32, k: *const f32, v: *const f32, q_norm: *const f32, k_norm: *const f32,
        q: *mut f32, gate: *mut f32, kc: *mut c_void, vc: *mut c_void, out: *mut c_void,
        meta: *const i32, m: c_int, heads: c_int, kv_heads: c_int,
        rope_dim: c_int, base: f32, eps: f32, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_tree_compact(
        buffers: *const c_void, count: c_int, start: c_int, path: u32, stream: *mut c_void,
    ) -> c_int;
}

#[cfg(ferrence_tp_replay)]
extern "C" {
    pub fn fc_tp_replay(
        table: *const c_void, count: c_int, m: c_int, nk: c_int, nv: c_int,
        stride: c_int, stream: *mut c_void,
    ) -> c_int;
}

extern "C" {
    pub fn fc_device_count() -> c_int;
    pub fn fc_device_info(dev: c_int, out: *mut FerrenceDeviceInfo) -> c_int;
    pub fn fc_set_device(dev: c_int) -> c_int;
    pub fn fc_malloc(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    pub fn fc_free(ptr: *mut c_void) -> c_int;
    pub fn fc_malloc_host(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    pub fn fc_free_host(ptr: *mut c_void) -> c_int;
    pub fn fc_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    pub fn fc_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    pub fn fc_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    pub fn fc_memset(dst: *mut c_void, val: c_int, bytes: usize) -> c_int;
    pub fn fc_stream_create(stream: *mut *mut c_void) -> c_int;
    pub fn fc_stream_destroy(stream: *mut c_void) -> c_int;
    pub fn fc_stream_sync(stream: *mut c_void) -> c_int;
    pub fn fc_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    pub fn fc_memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;
    pub fn fc_memset_async(dst: *mut c_void, val: c_int, bytes: usize, stream: *mut c_void) -> c_int;
    pub fn fc_device_sync() -> c_int;
    pub fn fc_last_error_string() -> *const c_char;

    pub fn fc_gemv(
        w: *const c_void, ggml_type: c_int,
        x: *const f32, y: *mut f32,
        m: c_int, n: c_int, k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_moe_gate_up_swiglu(
        w_gate: *const c_void, gate_type: c_int,
        w_up: *const c_void, up_type: c_int,
        x: *const f32, expert_ids: *const i32,
        h_out: *mut f32,
        m: c_int, top_k: c_int, inter: c_int, k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_moe_down_combine(
        w_down: *const c_void, down_type: c_int,
        h_in: *const f32, expert_ids: *const i32, expert_weights: *const f32,
        shexp_out: *const f32, shexp_gate_w: *const f32, cur_x: *const f32,
        y_out: *mut f32,
        m: c_int, top_k: c_int, n: c_int, inter: c_int, k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_dense_gate_up_swiglu(
        w_gate: *const c_void, gate_type: c_int,
        w_up: *const c_void, up_type: c_int,
        x: *const f32, h_out: *mut f32,
        m: c_int, inter: c_int, k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_embed_lookup_hc(
        tok_embd: *const c_void, dtype: c_int,
        token_ids: *const i32, res_hc: *mut f32,
        m: c_int, embd: c_int, hc: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_hc_norm(
        res_hc: *const f32, w_norm: *const f32, xn_out: *mut f32,
        m: c_int, embd: c_int, hc: c_int, eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_hc_scale_silu_split(
        lo_inject: *const f32, lo_out: *mut f32, inject_out: *mut f32,
        m: c_int, lr: c_int, hc: c_int, has_inject: c_int,
        stream: *mut c_void,
    ) -> c_int;

        pub fn fc_hc_up_pre_mix(
        w_up: *const c_void, up_type: c_int,
        lo: *const f32, xn: *const f32, mixed: *mut f32,
        m: c_int, embd: c_int, hc: c_int, lr: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_hc_pre_mix(
        xn: *const f32, gate: *const f32, mixed: *mut f32,
        m: c_int, embd: c_int, hc: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_hc_combine(
        res_hc: *mut f32, block_out: *const f32, inject: *const f32,
        m: c_int, embd: c_int, hc: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[cfg(ferrence_tp)]
    pub fn fc_hc_combine_norm_f32(
        res_hc: *mut f32, block_out: *const f32, inject: *const f32,
        w_norm: *const f32, xn_out: *mut f32,
        m: c_int, embd: c_int, hc: c_int, eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    #[cfg(ferrence_tp)]
    pub fn fc_hc_combine_norm_fp8(
        res_hc: *mut f32, block_out: *const f32, inject: *const f32,
        w_norm: *const f32, qx_xn_fp8: *mut c_void,
        m: c_int, embd: c_int, hc: c_int, eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    #[cfg(ferrence_tp)]
    pub fn fc_hc_norm_fp8(
        res_hc: *const f32, w_norm: *const f32, qx_xn_fp8: *mut c_void,
        m: c_int, embd: c_int, hc: c_int, eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    #[cfg(ferrence_tp)]
    pub fn fc_blas_hc_mix_fp8(
        w_down_fp8: *const c_void, w_inject_bf16: *const c_void, w_up_fp8: *const c_void,
        qx_xn_fp8: *const c_void, inject_out: *mut f32, cur_out: *mut f32,
        m: c_int, embd: c_int, hc: c_int, lr: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_ple_gate_norm(
        key_in: *const f32, val_in: *const f32, res_hc: *const f32,
        w_norm_key: *const f32, w_norm_qry: *const f32, w_norm_conv: *const f32,
        gated_out: *mut f32, normed_out: *mut f32,
        m: c_int, embd: c_int, hc: c_int, eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_ple_dilated_conv_add(
        res_hc: *mut f32, gated: *const f32, normed: *const f32,
        w_conv_f16: *const c_void, ple_conv_state: *mut f32,
        m: c_int, hc_dim: c_int, kern: c_int, dil: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_gdn_conv_silu_l2(
        qkv_z: *const f32, conv_w: *const f32, conv_state: *mut f32, qkv_out: *mut f32,
        m: c_int, qkv_dim: c_int, total_qkvz_dim: c_int,
        n_k_heads: c_int, head_dim: c_int, eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub fn fc_gdn_conv_silu_l2_split(
        qkv_z: *const f32, conv_w: *const f32, conv_state_in: *const f32, conv_state_out: *mut f32, qkv_out: *mut f32,
        m: c_int, qkv_dim: c_int, total_qkvz_dim: c_int,
        n_k_heads: c_int, head_dim: c_int, eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_gdn_beta_alpha(
        ba: *const f32, ssm_dt: *const f32, ssm_a: *const f32,
        beta_out: *mut f32, gate_out: *mut f32,
        m: c_int, n_v_heads: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_gdn_recurrence(
        qkv_conv: *const f32, gate: *const f32, beta: *const f32,
        state: *mut f32, out: *mut f32,
        m: c_int, n_k_heads: c_int, n_v_heads: c_int, head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
    pub fn fc_gdn_recurrence_split(
        qkv_conv: *const f32, gate: *const f32, beta: *const f32,
        state_in: *const f32, state_out: *mut f32, out: *mut f32,
        m: c_int, n_k_heads: c_int, n_v_heads: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;

    pub fn fc_gdn_norm_sigmoid_gate(
        gdn_out: *const f32, qkv_z: *const f32, ssm_norm: *const f32, out: *mut f32,
        m: c_int, n_v_heads: c_int, head_dim: c_int, z_offset: c_int, qkvz_stride: c_int, eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_attn_prep_qk_store_kv(
        q_full: *const f32, k_in: *const f32, v_in: *const f32,
        q_norm: *const f32, k_norm: *const f32,
        q_out: *mut f32, gate_out: *mut f32,
        k_cache_f16: *mut c_void, v_cache_f16: *mut c_void,
        m: c_int, pos_start: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int,
        rope_dim: c_int, rope_base: f32, eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_attn_gqa_causal_gated(
        q: *const f32, gate: *const f32,
        k_cache_f16: *const c_void, v_cache_f16: *const c_void,
        out: *mut f32,
        m: c_int, pos_start: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    pub fn fc_moe_router_topk(
        logits: *const f32, expert_ids: *mut i32, expert_weights: *mut f32,
        m: c_int, n_expert: c_int, top_k: c_int,
        stream: *mut c_void,
    ) -> c_int;

        pub fn fc_event_create(ev: *mut *mut c_void) -> c_int;
        pub fn fc_enable_peer(dev: c_int, peer: c_int) -> c_int;
    pub fn fc_event_destroy(ev: *mut c_void) -> c_int;
    pub fn fc_event_record(ev: *mut c_void, stream: *mut c_void) -> c_int;
    pub fn fc_stream_wait_event(stream: *mut c_void, ev: *mut c_void) -> c_int;
    pub fn fc_event_sync(ev: *mut c_void) -> c_int;
    pub fn fc_event_elapsed_ms(start: *mut c_void, end: *mut c_void) -> f32;

        pub fn fc_init_scratch(dev: c_int) -> c_int;
    pub fn fc_set_l2_persist(dev: c_int, stream: *mut c_void, base_ptr: *mut c_void, num_bytes: usize) -> c_int;
    pub fn fc_stream_begin_capture(stream: *mut c_void) -> c_int;
    pub fn fc_stream_end_capture(stream: *mut c_void, graph_exec_out: *mut *mut c_void) -> c_int;
    pub fn fc_graph_launch(graph_exec: *mut c_void, stream: *mut c_void) -> c_int;
    pub fn fc_graph_exec_destroy(graph_exec: *mut c_void) -> c_int;
    pub fn fc_attn_prep_qk_store_kv_dpos(
        q_full: *const f32, k_in: *const f32, v_in: *const f32,
        q_norm: *const f32, k_norm: *const f32,
        q_out: *mut f32, gate_out: *mut f32,
        k_cache_f16: *mut c_void, v_cache_f16: *mut c_void,
        d_pos: *const i32, n_head: c_int, n_head_kv: c_int, head_dim: c_int,
        rope_dim: c_int, rope_base: f32, eps: f32, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_attn_gqa_causal_gated_dpos(
        q: *const f32, gate: *const f32,
        k_cache_f16: *const c_void, v_cache_f16: *const c_void,
        out: *mut f32, d_pos: *const i32, n_head: c_int, n_head_kv: c_int, head_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
    pub fn fc_moe_down_combine_scratch(
        w_down: *const c_void, down_type: c_int,
        h_in: *const f32, expert_ids: *const i32, expert_weights: *const f32,
        shexp_out: *const f32, shexp_gate_w: *const f32, cur_x: *const f32,
        shexp_scalar_scratch: *mut f32, y_out: *mut f32,
        m: c_int, top_k: c_int, n: c_int, inter: c_int, k: c_int,
        stream: *mut c_void,
    ) -> c_int;

        pub fn fc_quantize_q8_1(x: *const f32, qx_out: *mut c_void, m: c_int, k: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_gemv_q8_1(
        w: *const c_void, ggml_type: c_int,
        qx: *const c_void, x_fb: *const f32, y: *mut f32,
        m: c_int, n: c_int, k: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_moe_gate_up_swiglu_q8_1(
        w_gate: *const c_void, gate_type: c_int,
        w_up: *const c_void, up_type: c_int,
        qx: *const c_void, x_fb: *const f32, expert_ids: *const i32,
        h_out: *mut f32, qh_out: *mut c_void,
        m: c_int, top_k: c_int, inter: c_int, k: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_moe_down_combine_q8_1(
        w_down: *const c_void, down_type: c_int,
        qh_in: *const c_void, h_fb: *const f32, expert_ids: *const i32, expert_weights: *const f32,
        shexp_out: *const f32, shexp_gate_w: *const f32, cur_x: *const f32,
        shexp_scalar_scratch: *mut f32, y_out: *mut f32,
        m: c_int, top_k: c_int, n: c_int, inter: c_int, k: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_dense_gate_up_swiglu_q8_1(
        w_gate: *const c_void, gate_type: c_int,
        w_up: *const c_void, up_type: c_int,
        qx: *const c_void, x_fb: *const f32, h_out: *mut f32,
        m: c_int, inter: c_int, k: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_hc_norm_q8_1(
        res_hc: *const f32, w_norm: *const f32,
        xn_out: *mut f32, qx_xn_out: *mut c_void,
        m: c_int, embd: c_int, hc: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;

        pub fn fc_hc_stream_mean_tap(res_hc: *const f32, feat_out: *mut f32, m: c_int, embd: c_int, hc: c_int, n_taps: c_int, tap_idx: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_copy_tap_f32(
        src_cur: *const f32, feat_out: *mut f32,
        m: c_int, embd: c_int, n_taps: c_int, tap_idx: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_embed_lookup_plain(tok_embd: *const c_void, dtype: c_int, token_ids: *const i32, out: *mut f32, m: c_int, embd: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_rms_norm_f32(x: *const f32, w: *const f32, y: *mut f32, m: c_int, d: c_int, eps: f32, stream: *mut c_void) -> c_int;
    pub fn fc_add_inplace_f32(dst: *mut f32, src: *const f32, n: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_dflash2_dyn_conv(x: *const f32, dyn_w: *const f32, base: *const f32, out: *mut f32, b: c_int, embd: c_int, kern: c_int, group_size: c_int, side: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_dflash_inject_kv(k_in: *const f32, v_in: *const f32, k_norm: *const f32, k_cache_f16: *mut c_void, v_cache_f16: *mut c_void, m: c_int, pos_start: c_int, max_ctx: c_int, n_kv: c_int, head_dim: c_int, rope_base: f32, eps: f32, stream: *mut c_void) -> c_int;
    pub fn fc_dflash_qk_norm_rope(q_io: *mut f32, k_io: *mut f32, q_norm: *const f32, k_norm: *const f32, b: c_int, pos_start: c_int, n_head: c_int, n_kv: c_int, head_dim: c_int, rope_base: f32, eps: f32, stream: *mut c_void) -> c_int;
    pub fn fc_dflash_gqa_attn(q: *const f32, k_cache_f16: *const c_void, v_cache_f16: *const c_void, k_blk: *const f32, v_blk: *const f32, out: *mut f32, b: c_int, ctx_len: c_int, max_ctx: c_int, swa_window: c_int, n_head: c_int, n_kv: c_int, causal: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_dflash2_select_draft(logits_draft: *const f32, sel_prev_q8: *const c_void, sel_next_q8: *const c_void, gate: *const f32, anchor_tok: i32, part_ids: *mut i32, part_vals: *mut f32, cand_ids: *mut i32, cand_vals: *mut f32, draft_out: *mut i32, n_draft: c_int, n_vocab: c_int, top_k: c_int, rank: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_dflash_qk_norm_rope_dmeta(
        q: *mut f32, k: *mut f32, q_norm: *const f32, k_norm: *const f32,
        m: c_int, d_meta: *const i32, n_head: c_int, n_kv: c_int, head_dim: c_int,
        rope_base: f32, eps: f32, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_dflash_gqa_attn_dmeta(
        q: *const f32, k_cache_f16: *const c_void, v_cache_f16: *const c_void,
        k_blk: *const f32, v_blk: *const f32, out: *mut f32,
        b: c_int, d_meta: *const i32, max_ctx: c_int, swa_window: c_int,
        n_head: c_int, n_kv: c_int, causal: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_dflash2_select_draft_dmeta(
        logits_draft: *const f32, sel_prev_q8: *const c_void, sel_next_q8: *const c_void,
        gate: *const f32, d_meta: *const i32,
        part_ids: *mut i32, part_vals: *mut f32, cand_ids: *mut i32, cand_vals: *mut f32, draft_out: *mut i32,
        n_draft: c_int, n_vocab: c_int, top_k: c_int, rank: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_dflash2_select_draft_ext(
        logits_draft: *const f32, sel_prev: *const c_void, sel_next: *const c_void, sel_dtype: c_int,
        gate: *const f32, anchor_tok: i32, vocab_remap: *const i32,
        part_ids: *mut i32, part_vals: *mut f32, cand_ids: *mut i32, cand_vals: *mut f32, draft_out: *mut i32,
        n_draft: c_int, n_vocab: c_int, top_k: c_int, rank: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_dflash2_select_draft_dmeta_ext(
        logits_draft: *const f32, sel_prev: *const c_void, sel_next: *const c_void, sel_dtype: c_int,
        gate: *const f32, d_meta: *const i32, vocab_remap: *const i32,
        part_ids: *mut i32, part_vals: *mut f32, cand_ids: *mut i32, cand_vals: *mut f32, draft_out: *mut i32,
        n_draft: c_int, n_vocab: c_int, top_k: c_int, rank: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_argmax_batch_f32(logits: *const f32, out_ids: *mut i32, m: c_int, n_vocab: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_topk_candidates_batch_f32(logits: *const f32, out_vals: *mut f32, out_ids: *mut i32, m: c_int, n_vocab: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_conv_state_advance(conv_state: *mut f32, saved: *const f32, n_commit: c_int, dim: c_int, hist: c_int, stride: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> c_int;

        pub fn fc_attn_prep_qk_store_kv_dpos_m(q_full: *const f32, k_in: *const f32, v_in: *const f32, q_norm: *const f32, k_norm: *const f32, q_out: *mut f32, gate_out: *mut f32, k_cache_f16: *mut c_void, v_cache_f16: *mut c_void, d_pos: *const i32, m: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int, rope_dim: c_int, rope_base: f32, eps: f32, stream: *mut c_void) -> c_int;
    pub fn fc_attn_gqa_causal_gated_dpos_m(q: *const f32, gate: *const f32, k_cache_f16: *const c_void, v_cache_f16: *const c_void, out: *mut f32, d_pos: *const i32, m: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int, stream: *mut c_void) -> c_int;

    pub fn fc_hc_combine_norm_q8_1(
        res_hc: *mut f32, block_out: *const f32, inject: *const f32,
        w_norm: *const f32, xn_out: *mut f32, qx_out: *mut c_void,
        m: c_int, embd: c_int, hc: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_hc_scale_silu_split_q8_1(
        lo_inject: *const f32, qlo_out: *mut c_void, inject_out: *mut f32,
        m: c_int, lr: c_int, hc: c_int, has_inject: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_hc_up_pre_mix_qlo(
        w_up: *const c_void, up_type: c_int,
        qlo: *const c_void, xn: *const f32, mixed: *mut f32,
        m: c_int, embd: c_int, hc: c_int, lr: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_moe_down_combine_hc_norm_q8_1(
        w_down: *const c_void, down_type: c_int,
        qh_in: *const c_void, h_fb: *const f32,
        expert_ids: *const i32, expert_weights: *const f32,
        shexp_out: *const f32, shexp_gate_w: *const f32, cur_x: *const f32,
        shexp_scalar_scratch: *mut f32, block_out_fb: *mut f32,
        res_hc: *mut f32, inject: *const f32,
        next_w_norm: *const f32, next_xn: *mut f32, next_qx: *mut c_void,
        m: c_int, top_k: c_int, n: c_int, inter: c_int, k: c_int, hc: c_int, eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub fn fc_gdn_norm_sigmoid_gate_q8_1(
        gdn_out: *const f32, qkv_z: *const f32, ssm_norm: *const f32,
        qx_out: *mut c_void, m: c_int, n_v_heads: c_int, head_dim: c_int,
        z_offset: c_int, qkvz_stride: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_attn_gqa_causal_gated_q8_1(
        q: *const f32, gate: *const f32, k_cache_f16: *const c_void, v_cache_f16: *const c_void,
        qx_out: *mut c_void, m: c_int, pos_start: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_attn_gqa_causal_gated_dpos_m_q8_1(
        q: *const f32, gate: *const f32, k_cache_f16: *const c_void, v_cache_f16: *const c_void,
        qx_out: *mut c_void, d_pos: *const i32, m: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;

    pub fn fc_rms_norm_q8_1_f32(x: *const f32, w: *const f32, y: *mut f32, qx: *mut c_void, m: c_int, d: c_int, eps: f32, stream: *mut c_void) -> c_int;
    pub fn fc_dflash2_dyn_conv_q8_1(x: *const f32, dyn_w: *const f32, base: *const f32, qx_out: *mut c_void, b: c_int, embd: c_int, kern: c_int, group_size: c_int, side: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_dflash2_dyn_conv_add(x: *const f32, dyn_w: *const f32, base: *const f32, inout: *mut f32, b: c_int, embd: c_int, kern: c_int, group_size: c_int, side: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_dflash_gqa_attn_q8_1(q: *const f32, kc: *const c_void, vc: *const c_void, kb: *const f32, vb: *const f32, qx_out: *mut c_void, b: c_int, ctx_len: c_int, max_ctx: c_int, swa: c_int, nh: c_int, nkv: c_int, causal: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_gemv_q8_1_dual(
        w0: *const c_void, dt0: c_int, y0: *mut f32, n0: c_int,
        w1: *const c_void, dt1: c_int, y1: *mut f32, n1: c_int,
        qx: *const c_void, x_fb: *const f32, m: c_int, k: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_gemv_q8_1_triple(
        w0: *const c_void, dt0: c_int, y0: *mut f32, n0: c_int,
        w1: *const c_void, dt1: c_int, y1: *mut f32, n1: c_int,
        w2: *const c_void, dt2: c_int, y2: *mut f32, n2: c_int,
        qx: *const c_void, x_fb: *const f32, m: c_int, k: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_blas_gemm(
        w: *const c_void, ggml_type: c_int, x: *const f32, y: *mut f32,
        m: c_int, n: c_int, k: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_blas_hc_up_pre_mix(
        w_up: *const c_void, up_type: c_int, lo: *const f32, xn: *const f32, mixed: *mut f32,
        m: c_int, embd: c_int, hc: c_int, lr: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_blas_dense_gate_up_swiglu(
        w_gate: *const c_void, gate_type: c_int, w_up: *const c_void, up_type: c_int,
        x: *const f32, h_out: *mut f32, m: c_int, inter: c_int, k: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_moe_prefill_fused(
        w_gate: *const c_void, gate_type: c_int,
        w_up: *const c_void, up_type: c_int,
        w_down: *const c_void, down_type: c_int,
        cur_x: *const f32, expert_ids: *const i32, expert_wts: *const f32,
        shexp_out: *const f32, shexp_gate_w: *const f32,
        block_out_tmp: *mut f32, res_hc: *mut f32, inject: *const f32,
        next_w_norm: *const f32, next_xn: *mut f32,
        m: c_int, top_k: c_int, n: c_int, inter: c_int, k: c_int, hc: c_int, eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    pub fn fc_dflash_gqa_attn_dmeta_q8_1(q: *const f32, kc: *const c_void, vc: *const c_void, kb: *const f32, vb: *const f32, qx_out: *mut c_void, b: c_int, d_meta: *const i32, max_ctx: c_int, swa: c_int, nh: c_int, nkv: c_int, causal: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_attn_prep_qk_store_kv_q8(
        q_full: *const f32, k_in: *const f32, v_in: *const f32,
        q_norm: *const f32, k_norm: *const f32,
        q_out: *mut f32, gate_out: *mut f32,
        k_cache_q8: *mut c_void, v_cache_q8: *mut c_void,
        m: c_int, pos_start: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int,
        rope_dim: c_int, rope_base: f32, eps: f32, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_attn_prep_qk_store_kv_dpos_m_q8(
        q_full: *const f32, k_in: *const f32, v_in: *const f32,
        q_norm: *const f32, k_norm: *const f32,
        q_out: *mut f32, gate_out: *mut f32,
        k_cache_q8: *mut c_void, v_cache_q8: *mut c_void,
        d_pos: *const i32, m: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int,
        rope_dim: c_int, rope_base: f32, eps: f32, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_attn_gqa_causal_gated_kvq8(
        q: *const f32, gate: *const f32,
        k_cache_q8: *const c_void, v_cache_q8: *const c_void,
        out: *mut f32, m: c_int, pos_start: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_attn_gqa_causal_gated_dpos_m_kvq8(
        q: *const f32, gate: *const f32,
        k_cache_q8: *const c_void, v_cache_q8: *const c_void,
        out: *mut f32, d_pos: *const i32, m: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_attn_gqa_causal_gated_q8_1_kvq8(
        q: *const f32, gate: *const f32, k_cache_q8: *const c_void, v_cache_q8: *const c_void,
        qx_out: *mut c_void, m: c_int, pos_start: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_attn_gqa_causal_gated_dpos_m_q8_1_kvq8(
        q: *const f32, gate: *const f32, k_cache_q8: *const c_void, v_cache_q8: *const c_void,
        qx_out: *mut c_void, d_pos: *const i32, m: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;

    pub fn fc_argmax_f32(
        logits: *const f32, out_idx: *mut i32, n_vocab: c_int,
        stream: *mut c_void,
    ) -> c_int;

}

// Only the tensor-parallel backend loads this ABI.
#[cfg(ferrence_tp)]
extern "C" {
    pub fn fc_tp_init_comm(
        dev0: c_int, dev1: c_int, n_sites: c_int, max_n: c_int, max_pf_n: c_int,
        out: *mut FcTpComm,
    ) -> c_int;
    pub fn fc_tp_destroy_comm(c: *mut FcTpComm) -> c_int;
    pub fn fc_tp_inc_epoch(c: *const FcTpComm, rank: c_int, stream: *mut c_void) -> c_int;
    pub fn fc_tp_allreduce_f32(
        local_buf: *mut f32, rank: c_int, site: c_int, n: c_int, bf16_wire: c_int,
        c: *const FcTpComm, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_tp_allreduce_prefill_f32(
        buf0: *mut f32, buf1: *mut f32, n: c_int,
        c: *const FcTpComm, stream0: *mut c_void, stream1: *mut c_void,
    ) -> c_int;
    pub fn fc_argmax_val_batch_f32(
        logits: *const f32, out_vals: *mut f32, out_ids: *mut i32,
        m: c_int, n_vocab: c_int, id_offset: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_tp_allreduce_hc_combine_norm_f16(
        local_block_out: *const f32, res_hc: *mut f32, inject: *const f32,
        next_hc_norm: *const f32, xn_out: *mut f32, xn_f16_out: *mut c_void,
        tap_out: *mut f32, n_taps: c_int, tap_idx: c_int,
        rank: c_int, site: c_int, m: c_int, embd: c_int, hc: c_int, eps: f32, bf16_wire: c_int,
        c: *const FcTpComm, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_hc_norm_f16(
        res_hc: *const f32, w_norm: *const f32, xn_out: *mut f32, xn_f16_out: *mut c_void,
        m: c_int, embd: c_int, hc: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_gemv_row_fp8_f16(
        w: *const c_void, x_f16: *const c_void, y: *mut f32,
        m: c_int, n: c_int, k: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_hc_down_silu_row_fp8_bf16(
        w: *const c_void, x_bf16: *const c_void, lo: *mut f32,
        m: c_int, lr: c_int, hc_dim: c_int, hc: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_kv_spill_register(
        dev: c_int,
        vram_ptrs: *const *const c_void,
        spill_ptrs: *const *mut c_void,
        count: c_int,
        vram_ctx: c_int,
    ) -> c_int;
}

extern "C" {
    pub fn fc_host_register_mapped(ptr: *mut c_void, bytes: usize) -> c_int;
    pub fn fc_host_get_device_pointer(out_dev: *mut *mut c_void, host_ptr: *mut c_void) -> c_int;
    pub fn fc_host_unregister(ptr: *mut c_void) -> c_int;

}

#[cfg(ferrence_tp)]
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FcTpComm {
    pub dev: [c_int; 2],
    pub n_sites: c_int,
    pub max_n: c_int,
    pub max_pf_n: c_int,
    pub recv: [*mut c_void; 2],
    pub flags: [*mut c_void; 2],
    pub epoch: [*mut c_void; 2],
    pub pf_buf: [*mut c_void; 2],
    pub ev_pf: [*mut c_void; 2],
}

#[cfg(ferrence_tp)]
impl Default for FcTpComm {
    fn default() -> Self {
        Self {
            dev: [0, 0], n_sites: 0, max_n: 0, max_pf_n: 0,
            recv: [std::ptr::null_mut(); 2],
            flags: [std::ptr::null_mut(); 2],
            epoch: [std::ptr::null_mut(); 2],
            pf_buf: [std::ptr::null_mut(); 2],
            ev_pf: [std::ptr::null_mut(); 2],
        }
    }
}

pub fn cuda_check(rc: c_int, ctx: &str) {
    if rc != 0 {
        let msg = unsafe { CStr::from_ptr(fc_last_error_string()) }.to_string_lossy();
        panic!("{BACKEND} error in {ctx}: rc={rc} ({msg})");
    }
}

// Native allocators return a status and fill an out-pointer. Check both
// before using the memory, including in release builds.
fn checked_host_ptr(ptr: *mut c_void, alignment: usize) -> NonNull<u8> {
    let ptr = NonNull::new(ptr.cast::<u8>()).expect("host allocation returned null");
    assert_eq!(ptr.as_ptr() as usize % alignment, 0, "misaligned host allocation");
    ptr
}

fn mapped_size(bytes: usize) -> usize {
    bytes.max(1).checked_next_multiple_of(4096)
        .filter(|&size| size <= isize::MAX as usize)
        .expect("mapped host allocation too large")
}

fn alloc_page_aligned(bytes: usize) -> NonNull<u8> {
    extern "C" {
        fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> c_int;
    }
    assert_eq!(mapped_size(bytes), bytes, "expected a positive whole number of pages");
    let mut ptr = std::ptr::null_mut();
    let rc = unsafe { posix_memalign(&mut ptr, 4096, bytes) };
    assert_eq!(rc, 0, "posix_memalign failed");
    checked_host_ptr(ptr, 4096)
}

/// The caller owns the allocation and must release it with free after unmapping.
pub(crate) fn alloc_page_aligned_zeroed(bytes: usize) -> NonNull<u8> {
    let ptr = alloc_page_aligned(bytes);
    // SAFETY: posix_memalign returned a checked, writable block of this size.
    unsafe { ptr.as_ptr().write_bytes(0, bytes) };
    ptr
}

pub struct DevBuf {
    pub dev: c_int,
    pub ptr: *mut c_void,
    pub bytes: usize,
    pub host_mapped: Option<*mut c_void>,
}

impl DevBuf {
    pub fn alloc(dev: c_int, bytes: usize) -> Self {
        cuda_check(unsafe { fc_set_device(dev) }, "set_device");
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let alloc_bytes = bytes.max(16);
        cuda_check(unsafe { fc_malloc(&mut ptr, alloc_bytes) }, "fc_malloc");
        Self { dev, ptr, bytes, host_mapped: None }
    }

    pub fn alloc_host_mapped_zero(dev: c_int, bytes: usize) -> Self {
        let aligned = mapped_size(bytes);
        let host_ptr = alloc_page_aligned_zeroed(aligned).as_ptr().cast();
        cuda_check(unsafe { fc_set_device(dev) }, "host_mapped_zero set_dev");
        cuda_check(unsafe { fc_host_register_mapped(host_ptr, aligned) }, "host_mapped_zero register");
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_host_get_device_pointer(&mut dev_ptr, host_ptr) }, "host_mapped_zero get_dev_ptr");
        assert!(!dev_ptr.is_null(), "null mapped device pointer");
        Self { dev, ptr: dev_ptr, bytes, host_mapped: Some(host_ptr) }
    }

    pub fn alloc_zero(dev: c_int, bytes: usize) -> Self {
        let b = Self::alloc(dev, bytes);
        cuda_check(unsafe { fc_memset(b.ptr, 0, b.bytes.max(16)) }, "fc_memset");
        b
    }

    pub fn upload(dev: c_int, data: &[u8]) -> Self {
        let b = Self::alloc(dev, data.len());
        cuda_check(
            unsafe { fc_memcpy_h2d(b.ptr, data.as_ptr() as *const c_void, data.len()) },
            "fc_memcpy_h2d",
        );
        b
    }

    pub fn as_f32(&self) -> *const f32 { self.ptr as *const f32 }
    pub fn as_f32_mut(&self) -> *mut f32 { self.ptr as *mut f32 }
    pub fn as_i32(&self) -> *const i32 { self.ptr as *const i32 }
    pub fn as_i32_mut(&self) -> *mut i32 { self.ptr as *mut i32 }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if let Some(hp) = self.host_mapped.take() {
            extern "C" { fn free(ptr: *mut c_void); }
            unsafe {
                let _ = fc_set_device(self.dev);
                let _ = fc_host_unregister(hp);
                free(hp);
            }
            return;
        }
        if !self.ptr.is_null() {
            unsafe {
                let _ = fc_set_device(self.dev);
                let _ = fc_free(self.ptr);
            }
        }
    }
}

pub struct PinnedHostBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

impl PinnedHostBuf {
    pub fn alloc(bytes: usize) -> Self {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_malloc_host(&mut ptr, bytes.max(16)) }, "fc_malloc_host");
        let ptr = checked_host_ptr(ptr, std::mem::align_of::<i32>());
        Self { ptr: ptr.as_ptr().cast(), bytes }
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { let _ = fc_free_host(self.ptr); }
        }
    }
}

#[cfg(ferrence_tp)]
extern "C" {
    pub fn fc_ple_dilated_conv_add_slots(
        res_hc: *mut f32, gated: *const f32, normed: *const f32, w_conv_f16: *const c_void,
        state_ptrs: *const *mut f32, slot_ids: *const i32, m: c_int, hc_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_gdn_conv_silu_l2_slots(
        qkv_z: *const f32, conv_w: *const f32, conv_state_ptrs: *const *mut f32,
        slot_ids: *const i32, qkv_out: *mut f32,
        m: c_int, qkv_dim: c_int, total_qkvz_dim: c_int, n_k_heads: c_int, head_dim: c_int, eps: f32, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_gdn_recurrence_slots(
        qkv_conv: *const f32, gate: *const f32, beta: *const f32,
        state_ptrs: *const *mut f32, slot_ids: *const i32, out: *mut f32,
        m: c_int, n_k_heads: c_int, n_v_heads: c_int, head_dim: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_attn_prep_qk_store_kv_slots(
        q_full: *const f32, k_in: *const f32, v_in: *const f32,
        q_norm: *const f32, k_norm: *const f32, q_out: *mut f32, gate_out: *mut f32,
        k_cache: *mut c_void, v_cache: *mut c_void, slot_pos: *const i32, slot_kv_base: *const i32,
        m: c_int, n_head: c_int, n_head_kv: c_int, head_dim: c_int, rope_dim: c_int, rope_base: f32, eps: f32, kv_q8: c_int, stream: *mut c_void,
    ) -> c_int;
    pub fn fc_attn_gqa_decode_slots(
        q: *const f32, gate: *const f32, k_cache: *const c_void, v_cache: *const c_void,
        out_ptr: *mut c_void, slot_pos: *const i32, slot_kv_base: *const i32,
        m: c_int, n_head: c_int, n_head_kv: c_int, kv_q8: c_int, out_q8_1: c_int, stream: *mut c_void,
    ) -> c_int;
}

extern "C" {
    pub fn fc_df_update_ctx_rows(
        dst_head: *mut c_void, src_head: *const c_void, dst_remap: *mut i32,
        dst_slots: *const i32, src_ids: *const i32,
        n_updates: c_int, row_bytes: c_int, stream: *mut c_void,
    ) -> c_int;
}

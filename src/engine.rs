use crate::ffi::*;
use crate::gguf::{GgufModel, Qwen4HParams};
use crate::ple;
use crate::weights::{LayerWeights, MixerWeights, ModelWeights};
use anyhow::Result;
use std::os::raw::{c_int, c_void};


fn dump_dev_stats(label: &str, buf: &DevBuf, stream: *mut c_void, total_elems: usize, last_elems: usize) {
    let mut host = vec![0.0f32; total_elems];
    unsafe {
        cuda_check(fc_stream_sync(stream), "trace sync");
        cuda_check(fc_memcpy_d2h(host.as_mut_ptr() as *mut c_void, buf.ptr, total_elems * 4), "trace d2h");
    }
    let ss_all: f64 = host.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let off = total_elems - last_elems;
    let ss_last: f64 = host[off..].iter().map(|&v| (v as f64) * (v as f64)).sum();
    println!(
        "FC {:<20} L2_all={:9.4} L2_last={:9.4} last[0..4]=[{:.4}, {:.4}, {:.4}, {:.4}]",
        label, ss_all.sqrt(), ss_last.sqrt(),
        host[off], host[off+1], host[off+2], host[off+3]
    );
}

struct StageScratch {
    dev: c_int,
    stream: *mut c_void,
    max_batch: usize,
    res_hc: DevBuf,       // [M, hc * embd]
    xn: DevBuf,           // [M, hc * embd]
    lo_inject: DevBuf,    // [M, hc_lr + hc]
    lo: DevBuf,           // [M, hc_lr]
    inject: DevBuf,       // [M, hc]
    hc_gate: DevBuf,      // [M, hc * embd]
    cur: DevBuf,          // [M, embd]
    block_out: DevBuf,    // [M, embd]
    // GDN scratch
    qkv_z: DevBuf,        // [M, 12288]
    qkv_conv: DevBuf,     // [M, 8192]
    ba: DevBuf,           // [M, 64]
    beta: DevBuf,         // [M, 32]
    gdn_gate: DevBuf,     // [M, 32]
    gdn_out: DevBuf,      // [M, 4096]
    gdn_normed: DevBuf,   // [M, 4096]
    // Full Attn scratch
    q_full: DevBuf,       // [M, 8192]
    k_tmp: DevBuf,        // [M, 512]
    v_tmp: DevBuf,        // [M, 512]
    q_rot: DevBuf,        // [M, 4096]
    attn_gate: DevBuf,    // [M, 4096]
    attn_gated: DevBuf,   // [M, 4096]
    // PLE scratch (only needed on stage0, small enough to keep cleanly)
    ple_emb: DevBuf,      // [M, 2048]
    ple_key: DevBuf,      // [M, 8192]
    ple_val: DevBuf,      // [M, 2048]
    ple_gated: DevBuf,    // [M, 8192]
    ple_normed: DevBuf,   // [M, 8192]
    // MoE scratch
    router_logits: DevBuf,// [M, 256]
    expert_ids: DevBuf,   // [M, 8] i32
    expert_wts: DevBuf,   // [M, 8] f32
    moe_h: DevBuf,        // [M, 8 * 512]
    shexp_h: DevBuf,      // [M, 512]
    shexp_out: DevBuf,    // [M, 2048]
    // Input / Output
    tok_ids: DevBuf,      // [M] i32
    logits: Option<DevBuf>,   // [n_vocab] f32 (stage1 only, last token)
    argmax_out: Option<DevBuf>, // [1] i32 (stage1 only)
}

impl StageScratch {
    fn new(dev: c_int, hp: &Qwen4HParams, max_batch: usize, is_stage1: bool) -> Self {
        cuda_check(unsafe { fc_set_device(dev) }, "set_device");
        let mut stream: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_stream_create(&mut stream) }, "fc_stream_create");
        let f = |n: usize| DevBuf::alloc(dev, n * 4);
        let m = max_batch;
        let hc_dim = hp.hc * hp.n_embd;
        Self {
            dev,
            stream,
            max_batch,
            res_hc: f(m * hc_dim),
            xn: f(m * hc_dim),
            lo_inject: f(m * (hp.hc_low_rank + hp.hc)),
            lo: f(m * hp.hc_low_rank),
            inject: f(m * hp.hc),
            hc_gate: f(m * hc_dim),
            cur: f(m * hp.n_embd),
            block_out: f(m * hp.n_embd),
            qkv_z: f(m * 12288),
            qkv_conv: f(m * 8192),
            ba: f(m * 64),
            beta: f(m * 32),
            gdn_gate: f(m * 32),
            gdn_out: f(m * 4096),
            gdn_normed: f(m * 4096),
            q_full: f(m * hp.n_head * 2 * hp.head_dim),
            k_tmp: f(m * hp.n_head_kv * hp.head_dim),
            v_tmp: f(m * hp.n_head_kv * hp.head_dim),
            q_rot: f(m * hp.n_head * hp.head_dim),
            attn_gate: f(m * hp.n_head * hp.head_dim),
            attn_gated: f(m * hp.n_head * hp.head_dim),
            ple_emb: f(m * hp.n_embd),
            ple_key: f(m * hc_dim),
            ple_val: f(m * hp.n_embd),
            ple_gated: f(m * hc_dim),
            ple_normed: f(m * hc_dim),
            router_logits: f(m * hp.n_expert),
            expert_ids: f(m * hp.n_expert_used),
            expert_wts: f(m * hp.n_expert_used),
            moe_h: f(m * hp.n_expert_used * hp.n_ff_exp),
            shexp_h: f(m * hp.n_ff_shexp),
            shexp_out: f(m * hp.n_embd),
            tok_ids: f(m),
            logits: if is_stage1 { Some(f(hp.n_vocab)) } else { None },
            argmax_out: if is_stage1 { Some(f(1)) } else { None },
        }
    }
}

impl Drop for StageScratch {
    fn drop(&mut self) {
        unsafe {
            let _ = fc_set_device(self.dev);
            let _ = fc_stream_destroy(self.stream);
        }
    }
}

enum LayerState {
    Gdn {
        conv_state: DevBuf, // [8192, 3] f32
        ssm_state: DevBuf,  // [32, 128, 128] f32
    },
    FullAttn {
        k_cache: DevBuf,    // [max_ctx, 2, 256] f16
        v_cache: DevBuf,    // [max_ctx, 2, 256] f16
    },
}

pub struct Qwen4Engine<'a> {
    pub gguf: &'a GgufModel,
    pub hp: Qwen4HParams,
    pub weights: ModelWeights,
    s0: StageScratch,
    s1: StageScratch,
    layer_states: Vec<LayerState>,
    ple_conv_state: Option<DevBuf>, // [8192, 9] f32 on layer 1's device
    hop_buf: PinnedHostBuf,         // pinned host bounce buffer for res_hc stage0 -> stage1
    ple_host_buf: PinnedHostBuf,    // pinned host buffer for PLE gathered embeddings
    tok_host_buf: PinnedHostBuf,    // pinned host buffer for token IDs
    pub history_tokens: Vec<i32>,
    pub pos: usize,
    pub max_ctx: usize,
}

impl<'a> Qwen4Engine<'a> {
    pub fn new(
        gguf: &'a GgufModel,
        hp: Qwen4HParams,
        split_layer: usize,
        max_ctx: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let weights = ModelWeights::load(gguf, &hp, split_layer)?;
        let s0 = StageScratch::new(weights.stage0_dev, &hp, max_batch, false);
        let s1 = StageScratch::new(weights.stage1_dev, &hp, max_batch, true);

        let mut layer_states = Vec::with_capacity(hp.n_layer);
        let mut ple_conv_state = None;
        for il in 0..hp.n_layer {
            let dev = weights.layers[il].dev;
            if hp.ple_layer == Some(il) {
                let hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size; // 9
                ple_conv_state = Some(DevBuf::alloc_zero(dev, hp.hc * hp.n_embd * hist * 4));
            }
            if hp.is_recr[il] {
                let qkv_dim = (2 * hp.ssm_n_group + hp.ssm_dt_rank) * hp.ssm_d_state; // 8192
                let conv_state = DevBuf::alloc_zero(dev, qkv_dim * (hp.ssm_d_conv - 1) * 4);
                let ssm_state = DevBuf::alloc_zero(
                    dev,
                    hp.ssm_dt_rank * hp.ssm_d_state * hp.ssm_d_state * 4,
                );
                layer_states.push(LayerState::Gdn { conv_state, ssm_state });
            } else {
                let kv_bytes = max_ctx * hp.n_head_kv * hp.head_dim * 2; // FP16
                let k_cache = DevBuf::alloc_zero(dev, kv_bytes);
                let v_cache = DevBuf::alloc_zero(dev, kv_bytes);
                layer_states.push(LayerState::FullAttn { k_cache, v_cache });
            }
        }

        let hop_buf = PinnedHostBuf::alloc(max_batch * hp.hc * hp.n_embd * 4);
        let ple_host_buf = PinnedHostBuf::alloc(max_batch * hp.n_embd * 4);
        let tok_host_buf = PinnedHostBuf::alloc(max_batch * 4);

        Ok(Self {
            gguf,
            hp,
            weights,
            s0,
            s1,
            layer_states,
            ple_conv_state,
            hop_buf,
            ple_host_buf,
            tok_host_buf,
            history_tokens: Vec::with_capacity(max_ctx),
            pos: 0,
            max_ctx,
        })
    }

    pub fn reset(&mut self) {
        self.history_tokens.clear();
        self.pos = 0;
        if let Some(ref b) = self.ple_conv_state {
            cuda_check(unsafe { fc_set_device(b.dev) }, "set_device");
            cuda_check(unsafe { fc_memset(b.ptr, 0, b.bytes) }, "reset ple");
        }
        for st in &self.layer_states {
            match st {
                LayerState::Gdn { conv_state, ssm_state } => {
                    cuda_check(unsafe { fc_set_device(conv_state.dev) }, "set_device");
                    cuda_check(unsafe { fc_memset(conv_state.ptr, 0, conv_state.bytes) }, "reset conv");
                    cuda_check(unsafe { fc_memset(ssm_state.ptr, 0, ssm_state.bytes) }, "reset ssm");
                }
                LayerState::FullAttn { .. } => {}
            }
        }
    }

    fn run_hc_mix(
        s: &StageScratch,
        hp: &Qwen4HParams,
        w_norm: &crate::weights::GpuTensor,
        w_down_inject: &crate::weights::GpuTensor,
        w_up: &crate::weights::GpuTensor,
        has_inject: bool,
        res_hc_ptr: *const f32,
        m: c_int,
    ) {
        let embd = hp.n_embd as c_int;
        let hc = hp.hc as c_int;
        let hc_dim = embd * hc;
        let lr = hp.hc_low_rank as c_int;
        let down_n = if has_inject { lr + hc } else { lr };

        unsafe {
            cuda_check(fc_hc_norm(res_hc_ptr, w_norm.f32_ptr(), s.xn.as_f32_mut(), m, embd, hc, hp.rms_eps, s.stream), "hc_norm");
            cuda_check(fc_gemv(w_down_inject.ptr(), w_down_inject.dt(), s.xn.as_f32(), s.lo_inject.as_f32_mut(), m, down_n, hc_dim, s.stream), "hc_down");
            cuda_check(fc_hc_scale_silu_split(
                s.lo_inject.as_f32(),
                s.lo.as_f32_mut(),
                if has_inject { s.inject.as_f32_mut() } else { std::ptr::null_mut() },
                m, lr, hc, if has_inject { 1 } else { 0 }, s.stream,
            ), "hc_scale_silu");
            cuda_check(fc_gemv(w_up.ptr(), w_up.dt(), s.lo.as_f32(), s.hc_gate.as_f32_mut(), m, hc_dim, lr, s.stream), "hc_up");
            cuda_check(fc_hc_pre_mix(s.xn.as_f32(), s.hc_gate.as_f32(), s.cur.as_f32_mut(), m, embd, hc, s.stream), "hc_pre_mix");
        }
    }

    fn run_layer(
        s: &StageScratch,
        hp: &Qwen4HParams,
        lw: &LayerWeights,
        st: &LayerState,
        ple_conv_state: Option<&DevBuf>,
        m: c_int,
        pos_start: c_int,
    ) {
        let embd = hp.n_embd as c_int;
        let hc = hp.hc as c_int;
        let hc_dim = embd * hc;

        // 1. Optional PLE (Layer 1)
        if let Some(ref pw) = lw.ple {
            let pst = ple_conv_state.expect("ple_conv_state missing");
            unsafe {
                cuda_check(fc_gemv(pw.ple_key.ptr(), pw.ple_key.dt(), s.ple_emb.as_f32(), s.ple_key.as_f32_mut(), m, hc_dim, embd, s.stream), "ple_key");
                cuda_check(fc_gemv(pw.ple_value.ptr(), pw.ple_value.dt(), s.ple_emb.as_f32(), s.ple_val.as_f32_mut(), m, embd, embd, s.stream), "ple_val");
                cuda_check(fc_ple_gate_norm(
                    s.ple_key.as_f32(), s.ple_val.as_f32(), s.res_hc.as_f32(),
                    pw.ple_norm_key.f32_ptr(), pw.ple_norm_query.f32_ptr(), pw.ple_norm_conv.f32_ptr(),
                    s.ple_gated.as_f32_mut(), s.ple_normed.as_f32_mut(),
                    m, embd, hc, hp.rms_eps, s.stream,
                ), "ple_gate_norm");
                cuda_check(fc_ple_dilated_conv_add(
                    s.res_hc.as_f32_mut(), s.ple_gated.as_f32(), s.ple_normed.as_f32(),
                    pw.ple_conv1d.ptr(), pst.as_f32_mut(),
                    m, hc_dim, hp.ple_conv_kernel as c_int, hp.ple_ngram_size as c_int, s.stream,
                ), "ple_conv_add");
            }
        }

        // 2. Attention HC mix
        Self::run_hc_mix(s, hp, &lw.hc_attn_norm, &lw.hc_attn_down_inject, &lw.hc_attn_up, true, s.res_hc.as_f32(), m);

        let trace0 = std::env::var("FERRENCE_TRACE0").is_ok() && pos_start == 0 && lw.ple.is_none() && m == 5;
        if trace0 {
            dump_dev_stats("hc_mixed_attn", &s.cur, s.stream, (m as usize) * hp.n_embd, hp.n_embd);
        }
        // 3. Token mixer (GDN or Full Attention)
        match (&lw.mixer, st) {
            (MixerWeights::Gdn(gw), LayerState::Gdn { conv_state, ssm_state }) => {
                let qkv_dim = ((2 * hp.ssm_n_group + hp.ssm_dt_rank) * hp.ssm_d_state) as c_int; // 8192
                let d_inner = hp.ssm_d_inner as c_int; // 4096
                let total_qkvz = qkv_dim + d_inner; // 12288
                let n_k = hp.ssm_n_group as c_int;
                let n_v = hp.ssm_dt_rank as c_int;
                let hd = hp.ssm_d_state as c_int;
                unsafe {
                    cuda_check(fc_gemv(gw.attn_qkv_gate.ptr(), gw.attn_qkv_gate.dt(), s.cur.as_f32(), s.qkv_z.as_f32_mut(), m, total_qkvz, embd, s.stream), "gdn_qkvz");
                    cuda_check(fc_gemv(gw.ssm_beta_alpha.ptr(), gw.ssm_beta_alpha.dt(), s.cur.as_f32(), s.ba.as_f32_mut(), m, 2 * n_v, embd, s.stream), "gdn_ba");
                    cuda_check(fc_gdn_conv_silu_l2(s.qkv_z.as_f32(), gw.ssm_conv1d.f32_ptr(), conv_state.as_f32_mut(), s.qkv_conv.as_f32_mut(), m, qkv_dim, total_qkvz, n_k, hd, hp.rms_eps, s.stream), "gdn_conv");
                    cuda_check(fc_gdn_beta_alpha(s.ba.as_f32(), gw.ssm_dt.f32_ptr(), gw.ssm_a.f32_ptr(), s.beta.as_f32_mut(), s.gdn_gate.as_f32_mut(), m, n_v, s.stream), "gdn_beta_alpha");
                    cuda_check(fc_gdn_recurrence(s.qkv_conv.as_f32(), s.gdn_gate.as_f32(), s.beta.as_f32(), ssm_state.as_f32_mut(), s.gdn_out.as_f32_mut(), m, n_k, n_v, hd, s.stream), "gdn_recr");
                    cuda_check(fc_gdn_norm_sigmoid_gate(s.gdn_out.as_f32(), s.qkv_z.as_f32(), gw.ssm_norm.f32_ptr(), s.gdn_normed.as_f32_mut(), m, n_v, hd, qkv_dim, total_qkvz, hp.rms_eps, s.stream), "gdn_norm_gate");
                    cuda_check(fc_gemv(gw.ssm_out.ptr(), gw.ssm_out.dt(), s.gdn_normed.as_f32(), s.block_out.as_f32_mut(), m, embd, d_inner, s.stream), "gdn_out");
                }
            }
            (MixerWeights::FullAttn(aw), LayerState::FullAttn { k_cache, v_cache }) => {
                let nh = hp.n_head as c_int;
                let nkv = hp.n_head_kv as c_int;
                let hd = hp.head_dim as c_int;
                unsafe {
                    cuda_check(fc_gemv(aw.attn_q.ptr(), aw.attn_q.dt(), s.cur.as_f32(), s.q_full.as_f32_mut(), m, nh * 2 * hd, embd, s.stream), "attn_q");
                    cuda_check(fc_gemv(aw.attn_k.ptr(), aw.attn_k.dt(), s.cur.as_f32(), s.k_tmp.as_f32_mut(), m, nkv * hd, embd, s.stream), "attn_k");
                    cuda_check(fc_gemv(aw.attn_v.ptr(), aw.attn_v.dt(), s.cur.as_f32(), s.v_tmp.as_f32_mut(), m, nkv * hd, embd, s.stream), "attn_v");
                    cuda_check(fc_attn_prep_qk_store_kv(
                        s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                        aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                        s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                        k_cache.ptr, v_cache.ptr,
                        m, pos_start, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                    ), "attn_prep");
                    cuda_check(fc_attn_gqa_causal_gated(
                        s.q_rot.as_f32(), s.attn_gate.as_f32(),
                        k_cache.ptr, v_cache.ptr,
                        s.attn_gated.as_f32_mut(),
                        m, pos_start, nh, nkv, hd, s.stream,
                    ), "attn_gqa");
                    cuda_check(fc_gemv(aw.attn_output.ptr(), aw.attn_output.dt(), s.attn_gated.as_f32(), s.block_out.as_f32_mut(), m, embd, nh * hd, s.stream), "attn_out");
                }
            }
            _ => unreachable!(),
        }

        if trace0 {
            dump_dev_stats("mixer_out", &s.block_out, s.stream, (m as usize) * hp.n_embd, hp.n_embd);
        }
        // 4. Attention HC combine
        unsafe {
            cuda_check(fc_hc_combine(s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(), m, embd, hc, s.stream), "hc_combine_attn");
        }

        // 5. FFN HC mix
        Self::run_hc_mix(s, hp, &lw.hc_ffn_norm, &lw.hc_ffn_down_inject, &lw.hc_ffn_up, true, s.res_hc.as_f32(), m);

        // 6. MoE Router + Top-8 Experts + Shared Expert
        let n_exp = hp.n_expert as c_int;
        let top_k = hp.n_expert_used as c_int;
        let inter = hp.n_ff_exp as c_int;
        let shexp_inter = hp.n_ff_shexp as c_int;
        unsafe {
            cuda_check(fc_gemv(lw.ffn_gate_inp.ptr(), lw.ffn_gate_inp.dt(), s.cur.as_f32(), s.router_logits.as_f32_mut(), m, n_exp, embd, s.stream), "moe_router_mm");
            cuda_check(fc_moe_router_topk(s.router_logits.as_f32(), s.expert_ids.as_i32_mut(), s.expert_wts.as_f32_mut(), m, n_exp, top_k, s.stream), "moe_router_topk");
            cuda_check(fc_moe_gate_up_swiglu(
                lw.ffn_gate_exps.ptr(), lw.ffn_gate_exps.dt(),
                lw.ffn_up_exps.ptr(), lw.ffn_up_exps.dt(),
                s.cur.as_f32(), s.expert_ids.as_i32(), s.moe_h.as_f32_mut(),
                m, top_k, inter, embd, s.stream,
            ), "moe_gate_up");
            // Shared expert
            cuda_check(fc_dense_gate_up_swiglu(
                lw.ffn_gate_shexp.ptr(), lw.ffn_gate_shexp.dt(),
                lw.ffn_up_shexp.ptr(), lw.ffn_up_shexp.dt(),
                s.cur.as_f32(), s.shexp_h.as_f32_mut(),
                m, shexp_inter, embd, s.stream,
            ), "shexp_gate_up");
            cuda_check(fc_gemv(lw.ffn_down_shexp.ptr(), lw.ffn_down_shexp.dt(), s.shexp_h.as_f32(), s.shexp_out.as_f32_mut(), m, embd, shexp_inter, s.stream), "shexp_down");
            // MoE down + weighted reduce + gated shared expert combine
            cuda_check(fc_moe_down_combine(
                lw.ffn_down_exps.ptr(), lw.ffn_down_exps.dt(),
                s.moe_h.as_f32(), s.expert_ids.as_i32(), s.expert_wts.as_f32(),
                s.shexp_out.as_f32(), lw.ffn_gate_inp_shexp.f32_ptr(), s.cur.as_f32(),
                s.block_out.as_f32_mut(),
                m, top_k, embd, inter, embd, s.stream,
            ), "moe_down_combine");
        }

        if trace0 {
            dump_dev_stats("ffn_out", &s.block_out, s.stream, (m as usize) * hp.n_embd, hp.n_embd);
            
        }
        // 7. FFN HC combine
        unsafe {
            cuda_check(fc_hc_combine(s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(), m, embd, hc, s.stream), "hc_combine_ffn");
        }
    }

    /// Process a chunk of tokens (<= max_batch), returning the greedy next token ID
    /// and optionally downloading the full [n_vocab] logits for the last token.
    pub fn forward(&mut self, tokens: &[i32], return_logits: bool) -> Result<(i32, Option<Vec<f32>>)> {
        assert!(!tokens.is_empty());
        assert!(tokens.len() <= self.s0.max_batch, "chunk {} exceeds max_batch {}", tokens.len(), self.s0.max_batch);
        assert!(self.pos + tokens.len() <= self.max_ctx, "context overflow");

        let batch_start = self.history_tokens.len();
        self.history_tokens.extend_from_slice(tokens);
        let m = tokens.len();
        let m_i = m as c_int;
        let pos_start = self.pos as c_int;

        // Gather PLE embeddings on CPU (O(1) 16-row gather per token)
        if self.hp.ple_layer.is_some() {
            let ple_slice = unsafe {
                std::slice::from_raw_parts_mut(self.ple_host_buf.ptr as *mut f32, m * self.hp.n_embd)
            };
            ple::gather_ple_embeddings(self.gguf, &self.hp, &self.history_tokens, batch_start, ple_slice)?;
        }

        // Copy tokens into pinned host buffer
        unsafe {
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), self.tok_host_buf.ptr as *mut i32, m);
        }

        // === STAGE 0 (RTX 5080, layers 0..split_layer) ===
        cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "set_device s0");
        unsafe {
            cuda_check(fc_memcpy_h2d_async(self.s0.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, self.s0.stream), "h2d tok_ids");
            if self.hp.ple_layer.is_some() {
                cuda_check(fc_memcpy_h2d_async(self.s0.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, self.s0.stream), "h2d ple_emb");
            }
            cuda_check(fc_embed_lookup_hc(
                self.weights.tok_embd.ptr(), self.weights.tok_embd.dt(),
                self.s0.tok_ids.as_i32(), self.s0.res_hc.as_f32_mut(),
                m_i, self.hp.n_embd as c_int, self.hp.hc as c_int, self.s0.stream,
            ), "embed_lookup");
        }

        let trace = std::env::var("FERRENCE_TRACE").is_ok() && self.pos == 0;
        if trace {
            dump_dev_stats("ple_embd", &self.s0.ple_emb, self.s0.stream, m * self.hp.n_embd, self.hp.n_embd);
            dump_dev_stats("res_hc_init", &self.s0.res_hc, self.s0.stream, m * self.hp.hc * self.hp.n_embd, self.hp.hc * self.hp.n_embd);
        }
        for il in 0..self.weights.split_layer {
            Self::run_layer(
                &self.s0, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                self.ple_conv_state.as_ref(), m_i, pos_start,
            );
            if trace && (il <= 3 || il == 22) {
                dump_dev_stats(&format!("l_last-{il}"), &self.s0.res_hc, self.s0.stream, m * self.hp.hc * self.hp.n_embd, self.hp.hc * self.hp.n_embd);
            }
        }

        // Transfer res_hc [M, 8192] from Stage 0 -> Stage 1 via pinned host bounce buffer
        let hop_bytes = m * self.hp.hc * self.hp.n_embd * 4;
        if self.weights.stage0_dev != self.weights.stage1_dev {
            unsafe {
                cuda_check(fc_memcpy_d2h_async(self.hop_buf.ptr, self.s0.res_hc.ptr, hop_bytes, self.s0.stream), "hop d2h");
                cuda_check(fc_stream_sync(self.s0.stream), "sync s0");
                cuda_check(fc_set_device(self.weights.stage1_dev), "set_device s1");
                cuda_check(fc_memcpy_h2d_async(self.s1.res_hc.ptr, self.hop_buf.ptr, hop_bytes, self.s1.stream), "hop h2d");
            }
        } else {
            unsafe {
                cuda_check(fc_stream_sync(self.s0.stream), "sync s0 same");
                cuda_check(fc_memcpy_d2d(self.s1.res_hc.ptr, self.s0.res_hc.ptr, hop_bytes), "hop d2d");
            }
        }

        // === STAGE 1 (RTX 4080, layers split_layer..n_layer + output HC + LM head) ===
        for il in self.weights.split_layer..self.hp.n_layer {
            Self::run_layer(
                &self.s1, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                None, m_i, pos_start,
            );
            if trace && il == 39 {
                dump_dev_stats("l_last-39", &self.s1.res_hc, self.s1.stream, m * self.hp.hc * self.hp.n_embd, self.hp.hc * self.hp.n_embd);
            }
        }

        // Only compute final output_hc + LM head for the LAST token (offset (m-1) * hc * embd)
        let last_res_ptr = unsafe {
            self.s1.res_hc.as_f32().add((m - 1) * self.hp.hc * self.hp.n_embd)
        };
        Self::run_hc_mix(
            &self.s1, &self.hp,
            &self.weights.output_hc_norm, &self.weights.output_hc_down, &self.weights.output_hc_up,
            false, last_res_ptr, 1,
        );

        if trace {
            dump_dev_stats("result_norm", &self.s1.cur, self.s1.stream, self.hp.n_embd, self.hp.n_embd);
        }
        let logits_buf = self.s1.logits.as_ref().unwrap();
        let argmax_buf = self.s1.argmax_out.as_ref().unwrap();
        unsafe {
            cuda_check(fc_gemv(
                self.weights.output.ptr(), self.weights.output.dt(),
                self.s1.cur.as_f32(), logits_buf.as_f32_mut(),
                1, self.hp.n_vocab as c_int, self.hp.n_embd as c_int, self.s1.stream,
            ), "lm_head");
            cuda_check(fc_argmax_f32(logits_buf.as_f32(), argmax_buf.as_i32_mut(), self.hp.n_vocab as c_int, self.s1.stream), "argmax");
        }

        let mut next_tok: i32 = 0;
        let out_logits = if return_logits {
            let mut v = vec![0.0f32; self.hp.n_vocab];
            unsafe {
                cuda_check(fc_memcpy_d2h_async(v.as_mut_ptr() as *mut c_void, logits_buf.ptr, self.hp.n_vocab * 4, self.s1.stream), "d2h logits");
                cuda_check(fc_memcpy_d2h_async(&mut next_tok as *mut i32 as *mut c_void, argmax_buf.ptr, 4, self.s1.stream), "d2h argmax");
                cuda_check(fc_stream_sync(self.s1.stream), "sync s1");
            }
            Some(v)
        } else {
            unsafe {
                cuda_check(fc_memcpy_d2h_async(&mut next_tok as *mut i32 as *mut c_void, argmax_buf.ptr, 4, self.s1.stream), "d2h argmax");
                cuda_check(fc_stream_sync(self.s1.stream), "sync s1");
            }
            None
        };

        self.pos += m;
        Ok((next_tok, out_logits))
    }

    pub fn prefill(&mut self, tokens: &[i32], return_logits: bool) -> Result<(i32, Option<Vec<f32>>)> {
        let mb = self.s0.max_batch;
        let mut offset = 0;
        while offset + mb < tokens.len() {
            let _ = self.forward(&tokens[offset..offset + mb], false)?;
            offset += mb;
        }
        self.forward(&tokens[offset..], return_logits)
    }

    pub fn profile_decode_step(&mut self, token: i32) -> Result<()> {
        let mut t_s0_hc = 0.0f64;
        let mut t_s0_gdn = 0.0f64;
        let mut t_s0_attn = 0.0f64;
        let mut t_s0_moe = 0.0f64;
        let mut t_s0_ple = 0.0f64;
        let mut t_s1_hc = 0.0f64;
        let mut t_s1_gdn = 0.0f64;
        let mut t_s1_attn = 0.0f64;
        let mut t_s1_moe = 0.0f64;
        let mut t_lm_head = 0.0f64;
        let mut t_hop = 0.0f64;

        let batch_start = self.history_tokens.len();
        self.history_tokens.push(token);
        let pos_start = self.pos as c_int;
        let m_i: c_int = 1;

        let t_ple_cpu = std::time::Instant::now();
        if self.hp.ple_layer.is_some() {
            let ple_slice = unsafe {
                std::slice::from_raw_parts_mut(self.ple_host_buf.ptr as *mut f32, self.hp.n_embd)
            };
            ple::gather_ple_embeddings(self.gguf, &self.hp, &self.history_tokens, batch_start, ple_slice)?;
        }
        let ple_cpu_ms = t_ple_cpu.elapsed().as_secs_f64() * 1000.0;
        unsafe { *(self.tok_host_buf.ptr as *mut i32) = token; }

        let time_gpu = |dev: c_int, stream: *mut c_void, f: &mut dyn FnMut()| -> f64 {
            cuda_check(unsafe { fc_set_device(dev) }, "set_dev");
            let mut e0: *mut c_void = std::ptr::null_mut();
            let mut e1: *mut c_void = std::ptr::null_mut();
            unsafe {
                fc_event_create(&mut e0);
                fc_event_create(&mut e1);
                fc_event_record(e0, stream);
            }
            f();
            let ms = unsafe {
                fc_event_record(e1, stream);
                fc_event_sync(e1);
                let dt = fc_event_elapsed_ms(e0, e1) as f64;
                fc_event_destroy(e0);
                fc_event_destroy(e1);
                dt
            };
            ms
        };

        let embd = self.hp.n_embd as c_int;
        let hc = self.hp.hc as c_int;
        let hc_dim = embd * hc;

        cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "set_dev");
        let t_emb = time_gpu(self.weights.stage0_dev, self.s0.stream, &mut || unsafe {
            fc_memcpy_h2d_async(self.s0.tok_ids.ptr, self.tok_host_buf.ptr, 4, self.s0.stream);
            if self.hp.ple_layer.is_some() {
                fc_memcpy_h2d_async(self.s0.ple_emb.ptr, self.ple_host_buf.ptr, self.hp.n_embd * 4, self.s0.stream);
            }
            fc_embed_lookup_hc(self.weights.tok_embd.ptr(), self.weights.tok_embd.dt(), self.s0.tok_ids.as_i32(), self.s0.res_hc.as_f32_mut(), 1, embd, hc, self.s0.stream);
        });

        for il in 0..self.hp.n_layer {
            let is_s0 = il < self.weights.split_layer;
            if il == self.weights.split_layer {
                let hop_bytes = self.hp.hc * self.hp.n_embd * 4;
                let t0 = std::time::Instant::now();
                unsafe {
                    fc_set_device(self.weights.stage0_dev);
                    fc_memcpy_d2h_async(self.hop_buf.ptr, self.s0.res_hc.ptr, hop_bytes, self.s0.stream);
                    fc_stream_sync(self.s0.stream);
                    fc_set_device(self.weights.stage1_dev);
                    fc_memcpy_h2d_async(self.s1.res_hc.ptr, self.hop_buf.ptr, hop_bytes, self.s1.stream);
                    fc_stream_sync(self.s1.stream);
                }
                t_hop = t0.elapsed().as_secs_f64() * 1000.0;
            }
            let s = if is_s0 { &self.s0 } else { &self.s1 };
            let lw = &self.weights.layers[il];
            let st = &self.layer_states[il];
            let dev = lw.dev;

            if let Some(ref pw) = lw.ple {
                let pst = self.ple_conv_state.as_ref().unwrap();
                t_s0_ple += time_gpu(dev, s.stream, &mut || unsafe {
                    fc_gemv(pw.ple_key.ptr(), pw.ple_key.dt(), s.ple_emb.as_f32(), s.ple_key.as_f32_mut(), 1, hc_dim, embd, s.stream);
                    fc_gemv(pw.ple_value.ptr(), pw.ple_value.dt(), s.ple_emb.as_f32(), s.ple_val.as_f32_mut(), 1, embd, embd, s.stream);
                    fc_ple_gate_norm(s.ple_key.as_f32(), s.ple_val.as_f32(), s.res_hc.as_f32(), pw.ple_norm_key.f32_ptr(), pw.ple_norm_query.f32_ptr(), pw.ple_norm_conv.f32_ptr(), s.ple_gated.as_f32_mut(), s.ple_normed.as_f32_mut(), 1, embd, hc, self.hp.rms_eps, s.stream);
                    fc_ple_dilated_conv_add(s.res_hc.as_f32_mut(), s.ple_gated.as_f32(), s.ple_normed.as_f32(), pw.ple_conv1d.ptr(), pst.as_f32_mut(), 1, hc_dim, self.hp.ple_conv_kernel as c_int, self.hp.ple_ngram_size as c_int, s.stream);
                });
            }

            let dt_hc1 = time_gpu(dev, s.stream, &mut || {
                Self::run_hc_mix(s, &self.hp, &lw.hc_attn_norm, &lw.hc_attn_down_inject, &lw.hc_attn_up, true, s.res_hc.as_f32(), 1);
            });
            if is_s0 { t_s0_hc += dt_hc1; } else { t_s1_hc += dt_hc1; }

            let dt_mix = time_gpu(dev, s.stream, &mut || match (&lw.mixer, st) {
                (MixerWeights::Gdn(gw), LayerState::Gdn { conv_state, ssm_state }) => unsafe {
                    let qkv_dim = ((2 * self.hp.ssm_n_group + self.hp.ssm_dt_rank) * self.hp.ssm_d_state) as c_int;
                    let d_inner = self.hp.ssm_d_inner as c_int;
                    let total_qkvz = qkv_dim + d_inner;
                    let n_k = self.hp.ssm_n_group as c_int;
                    let n_v = self.hp.ssm_dt_rank as c_int;
                    let hd = self.hp.ssm_d_state as c_int;
                    fc_gemv(gw.attn_qkv_gate.ptr(), gw.attn_qkv_gate.dt(), s.cur.as_f32(), s.qkv_z.as_f32_mut(), m_i, total_qkvz, embd, s.stream);
                    fc_gemv(gw.ssm_beta_alpha.ptr(), gw.ssm_beta_alpha.dt(), s.cur.as_f32(), s.ba.as_f32_mut(), m_i, 2 * n_v, embd, s.stream);
                    fc_gdn_conv_silu_l2(s.qkv_z.as_f32(), gw.ssm_conv1d.f32_ptr(), conv_state.as_f32_mut(), s.qkv_conv.as_f32_mut(), m_i, qkv_dim, total_qkvz, n_k, hd, self.hp.rms_eps, s.stream);
                    fc_gdn_beta_alpha(s.ba.as_f32(), gw.ssm_dt.f32_ptr(), gw.ssm_a.f32_ptr(), s.beta.as_f32_mut(), s.gdn_gate.as_f32_mut(), m_i, n_v, s.stream);
                    fc_gdn_recurrence(s.qkv_conv.as_f32(), s.gdn_gate.as_f32(), s.beta.as_f32(), ssm_state.as_f32_mut(), s.gdn_out.as_f32_mut(), m_i, n_k, n_v, hd, s.stream);
                    fc_gdn_norm_sigmoid_gate(s.gdn_out.as_f32(), s.qkv_z.as_f32(), gw.ssm_norm.f32_ptr(), s.gdn_normed.as_f32_mut(), m_i, n_v, hd, qkv_dim, total_qkvz, self.hp.rms_eps, s.stream);
                    fc_gemv(gw.ssm_out.ptr(), gw.ssm_out.dt(), s.gdn_normed.as_f32(), s.block_out.as_f32_mut(), m_i, embd, d_inner, s.stream);
                },
                (MixerWeights::FullAttn(aw), LayerState::FullAttn { k_cache, v_cache }) => unsafe {
                    let nh = self.hp.n_head as c_int;
                    let nkv = self.hp.n_head_kv as c_int;
                    let hd = self.hp.head_dim as c_int;
                    fc_gemv(aw.attn_q.ptr(), aw.attn_q.dt(), s.cur.as_f32(), s.q_full.as_f32_mut(), m_i, nh * 2 * hd, embd, s.stream);
                    fc_gemv(aw.attn_k.ptr(), aw.attn_k.dt(), s.cur.as_f32(), s.k_tmp.as_f32_mut(), m_i, nkv * hd, embd, s.stream);
                    fc_gemv(aw.attn_v.ptr(), aw.attn_v.dt(), s.cur.as_f32(), s.v_tmp.as_f32_mut(), m_i, nkv * hd, embd, s.stream);
                    fc_attn_prep_qk_store_kv(s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(), aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(), s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(), k_cache.ptr, v_cache.ptr, m_i, pos_start, nh, nkv, hd, self.hp.rope_dim as c_int, self.hp.rope_freq_base, self.hp.rms_eps, s.stream);
                    fc_attn_gqa_causal_gated(s.q_rot.as_f32(), s.attn_gate.as_f32(), k_cache.ptr, v_cache.ptr, s.attn_gated.as_f32_mut(), m_i, pos_start, nh, nkv, hd, s.stream);
                    fc_gemv(aw.attn_output.ptr(), aw.attn_output.dt(), s.attn_gated.as_f32(), s.block_out.as_f32_mut(), m_i, embd, nh * hd, s.stream);
                },
                _ => unreachable!(),
            });
            match (&lw.mixer, is_s0) {
                (MixerWeights::Gdn(_), true) => t_s0_gdn += dt_mix,
                (MixerWeights::Gdn(_), false) => t_s1_gdn += dt_mix,
                (MixerWeights::FullAttn(_), true) => t_s0_attn += dt_mix,
                (MixerWeights::FullAttn(_), false) => t_s1_attn += dt_mix,
            }

            let dt_hc2 = time_gpu(dev, s.stream, &mut || {
                unsafe { fc_hc_combine(s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(), 1, embd, hc, s.stream); }
                Self::run_hc_mix(s, &self.hp, &lw.hc_ffn_norm, &lw.hc_ffn_down_inject, &lw.hc_ffn_up, true, s.res_hc.as_f32(), 1);
            });
            if is_s0 { t_s0_hc += dt_hc2; } else { t_s1_hc += dt_hc2; }

            let dt_moe = time_gpu(dev, s.stream, &mut || unsafe {
                let n_exp = self.hp.n_expert as c_int;
                let top_k = self.hp.n_expert_used as c_int;
                let inter = self.hp.n_ff_exp as c_int;
                let shexp_inter = self.hp.n_ff_shexp as c_int;
                fc_gemv(lw.ffn_gate_inp.ptr(), lw.ffn_gate_inp.dt(), s.cur.as_f32(), s.router_logits.as_f32_mut(), 1, n_exp, embd, s.stream);
                fc_moe_router_topk(s.router_logits.as_f32(), s.expert_ids.as_i32_mut(), s.expert_wts.as_f32_mut(), 1, n_exp, top_k, s.stream);
                fc_moe_gate_up_swiglu(lw.ffn_gate_exps.ptr(), lw.ffn_gate_exps.dt(), lw.ffn_up_exps.ptr(), lw.ffn_up_exps.dt(), s.cur.as_f32(), s.expert_ids.as_i32(), s.moe_h.as_f32_mut(), 1, top_k, inter, embd, s.stream);
                fc_dense_gate_up_swiglu(lw.ffn_gate_shexp.ptr(), lw.ffn_gate_shexp.dt(), lw.ffn_up_shexp.ptr(), lw.ffn_up_shexp.dt(), s.cur.as_f32(), s.shexp_h.as_f32_mut(), 1, shexp_inter, embd, s.stream);
                fc_gemv(lw.ffn_down_shexp.ptr(), lw.ffn_down_shexp.dt(), s.shexp_h.as_f32(), s.shexp_out.as_f32_mut(), 1, embd, shexp_inter, s.stream);
                fc_moe_down_combine(lw.ffn_down_exps.ptr(), lw.ffn_down_exps.dt(), s.moe_h.as_f32(), s.expert_ids.as_i32(), s.expert_wts.as_f32(), s.shexp_out.as_f32(), lw.ffn_gate_inp_shexp.f32_ptr(), s.cur.as_f32(), s.block_out.as_f32_mut(), 1, top_k, embd, inter, embd, s.stream);
                fc_hc_combine(s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(), 1, embd, hc, s.stream);
            });
            if is_s0 { t_s0_moe += dt_moe; } else { t_s1_moe += dt_moe; }
        }

        let logits_buf = self.s1.logits.as_ref().unwrap();
        let argmax_buf = self.s1.argmax_out.as_ref().unwrap();
        t_lm_head = time_gpu(self.weights.stage1_dev, self.s1.stream, &mut || {
            Self::run_hc_mix(&self.s1, &self.hp, &self.weights.output_hc_norm, &self.weights.output_hc_down, &self.weights.output_hc_up, false, self.s1.res_hc.as_f32(), 1);
            unsafe {
                fc_gemv(self.weights.output.ptr(), self.weights.output.dt(), self.s1.cur.as_f32(), logits_buf.as_f32_mut(), 1, self.hp.n_vocab as c_int, embd, self.s1.stream);
                fc_argmax_f32(logits_buf.as_f32(), argmax_buf.as_i32_mut(), self.hp.n_vocab as c_int, self.s1.stream);
            }
        });
        self.pos += 1;

        let s0_tot = t_emb + t_s0_ple + t_s0_hc + t_s0_gdn + t_s0_attn + t_s0_moe;
        let s1_tot = t_s1_hc + t_s1_gdn + t_s1_attn + t_s1_moe + t_lm_head;
        let gpu_tot = s0_tot + t_hop + s1_tot;
        println!("=== SINGLE-TOKEN GPU PROFILE (M=1, pos={}) ===", self.pos);
        println!("  CPU PLE gather : {:6.3} ms", ple_cpu_ms);
        println!("  Stage 0 (RTX 5080, 0..{}): {:6.3} ms  [emb={:.3}, ple={:.3}, hc={:.3}, gdn={:.3}, attn={:.3}, moe={:.3}]",
            self.weights.split_layer, s0_tot, t_emb, t_s0_ple, t_s0_hc, t_s0_gdn, t_s0_attn, t_s0_moe);
        println!("  PCIe Hop (32KB): {:6.3} ms", t_hop);
        println!("  Stage 1 (RTX 4080, {}..40): {:6.3} ms  [hc={:.3}, gdn={:.3}, attn={:.3}, moe={:.3}, lm_head={:.3}]",
            self.weights.split_layer, s1_tot, t_s1_hc, t_s1_gdn, t_s1_attn, t_s1_moe, t_lm_head);
        println!("  Sum GPU Events : {:6.3} ms ({:.1} tok/s ceiling if zero host overhead)", gpu_tot, 1000.0 / gpu_tot);
        Ok(())
    }

}

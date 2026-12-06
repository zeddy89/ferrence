use crate::ffi::*;
use crate::gguf::{GgufModel, Qwen4HParams};
use crate::ple;
use crate::weights::{LayerWeights, MixerWeights, ModelWeights};
use anyhow::Result;
use std::os::raw::{c_int, c_void};

struct StageScratch {
    dev: c_int,
    stream: *mut c_void,
    max_batch: usize,
    res_hc: DevBuf,
    xn: DevBuf,
    lo_inject: DevBuf,
    lo: DevBuf,
    inject: DevBuf,
    cur: DevBuf,
    block_out: DevBuf,
    // GDN scratch
    qkv_z: DevBuf,
    qkv_conv: DevBuf,
    ba: DevBuf,
    beta: DevBuf,
    gdn_gate: DevBuf,
    gdn_out: DevBuf,
    gdn_normed: DevBuf,
    // Full Attn scratch
    q_full: DevBuf,
    k_tmp: DevBuf,
    v_tmp: DevBuf,
    q_rot: DevBuf,
    attn_gate: DevBuf,
    attn_gated: DevBuf,
    // PLE scratch
    ple_emb: DevBuf,
    ple_key: DevBuf,
    ple_val: DevBuf,
    ple_gated: DevBuf,
    ple_normed: DevBuf,
    // MoE scratch
    router_logits: DevBuf,
    expert_ids: DevBuf,
    expert_wts: DevBuf,
    moe_h: DevBuf,
    shexp_h: DevBuf,
    shexp_out: DevBuf,
    shexp_scalar: DevBuf,
    qx_xn: DevBuf,
    qx_cur: DevBuf,
    qh_moe: DevBuf,
    // Input / Output
    tok_ids: DevBuf,
    d_pos: DevBuf,
    logits: Option<DevBuf>,
    argmax_out: Option<DevBuf>,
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
            shexp_scalar: f(m),
            qx_xn: DevBuf::alloc(dev, m * (hc_dim / 32) * 36),
            qx_cur: DevBuf::alloc(dev, m * (hp.n_embd / 32) * 36),
            qh_moe: DevBuf::alloc(dev, m * hp.n_expert_used * (hp.n_ff_exp / 32) * 36),
            tok_ids: f(m),
            d_pos: f(1),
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
        ssm_ptr: *mut f32,  // points into contiguous L2-persisting gdn_pool_s0 / s1!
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
    gdn_pool_s0: DevBuf,
    gdn_pool_s1: DevBuf,
    layer_states: Vec<LayerState>,
    ple_conv_state: Option<DevBuf>,
    hop_buf: PinnedHostBuf,
    ple_host_buf: PinnedHostBuf,
    tok_host_buf: PinnedHostBuf,
    pos_host_buf: PinnedHostBuf,
    next_tok_host_buf: PinnedHostBuf,
    graph_s0: *mut c_void,
    graph_s1: *mut c_void,
    pub use_graphs: bool,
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
        use_graphs: bool,
        use_l2_persist: bool,
        reverse_stages: bool,
    ) -> Result<Self> {
        let weights = ModelWeights::load(gguf, &hp, split_layer, reverse_stages)?;
        cuda_check(unsafe { fc_init_scratch(weights.stage0_dev) }, "init_scratch s0");
        cuda_check(unsafe { fc_init_scratch(weights.stage1_dev) }, "init_scratch s1");
        let s0 = StageScratch::new(weights.stage0_dev, &hp, max_batch, false);
        let s1 = StageScratch::new(weights.stage1_dev, &hp, max_batch, true);

        // Count GDN layers on each stage to allocate ONE contiguous L2-persisting pool per GPU!
        let gdn_bytes_per_layer = hp.ssm_dt_rank * hp.ssm_d_state * hp.ssm_d_state * 4; // 2 MiB
        let n_gdn_s0 = (0..split_layer).filter(|&il| hp.is_recr[il]).count();
        let n_gdn_s1 = (split_layer..hp.n_layer).filter(|&il| hp.is_recr[il]).count();

        let gdn_pool_s0 = DevBuf::alloc_zero(weights.stage0_dev, (n_gdn_s0 * gdn_bytes_per_layer).max(16));
        let gdn_pool_s1 = DevBuf::alloc_zero(weights.stage1_dev, (n_gdn_s1 * gdn_bytes_per_layer).max(16));

        if use_l2_persist {
            if n_gdn_s0 > 0 {
                cuda_check(
                    unsafe { fc_set_l2_persist(weights.stage0_dev, s0.stream, gdn_pool_s0.ptr, gdn_pool_s0.bytes) },
                    "l2_persist_s0",
                );
            }
            if n_gdn_s1 > 0 && weights.stage1_dev != weights.stage0_dev {
                cuda_check(
                    unsafe { fc_set_l2_persist(weights.stage1_dev, s1.stream, gdn_pool_s1.ptr, gdn_pool_s1.bytes) },
                    "l2_persist_s1",
                );
            }
            println!(
                "Hardware L2 Persistence ON: Stage0 pinned {:.1} MiB ({} GDN layers) | Stage1 pinned {:.1} MiB ({} GDN layers)",
                gdn_pool_s0.bytes as f64 / 1048576.0, n_gdn_s0,
                gdn_pool_s1.bytes as f64 / 1048576.0, n_gdn_s1,
            );
        }

        let mut layer_states = Vec::with_capacity(hp.n_layer);
        let mut ple_conv_state = None;
        let mut idx_s0 = 0usize;
        let mut idx_s1 = 0usize;

        for il in 0..hp.n_layer {
            let dev = weights.layers[il].dev;
            if hp.ple_layer == Some(il) {
                let hist = (hp.ple_conv_kernel - 1) * hp.ple_ngram_size;
                ple_conv_state = Some(DevBuf::alloc_zero(dev, hp.hc * hp.n_embd * hist * 4));
            }
            if hp.is_recr[il] {
                let qkv_dim = (2 * hp.ssm_n_group + hp.ssm_dt_rank) * hp.ssm_d_state;
                let conv_state = DevBuf::alloc_zero(dev, qkv_dim * (hp.ssm_d_conv - 1) * 4);
                let ssm_ptr = if il < split_layer {
                    let p = unsafe { (gdn_pool_s0.ptr as *mut u8).add(idx_s0 * gdn_bytes_per_layer) as *mut f32 };
                    idx_s0 += 1;
                    p
                } else {
                    let p = unsafe { (gdn_pool_s1.ptr as *mut u8).add(idx_s1 * gdn_bytes_per_layer) as *mut f32 };
                    idx_s1 += 1;
                    p
                };
                layer_states.push(LayerState::Gdn { conv_state, ssm_ptr });
            } else {
                let kv_bytes = max_ctx * hp.n_head_kv * hp.head_dim * 2;
                let k_cache = DevBuf::alloc_zero(dev, kv_bytes);
                let v_cache = DevBuf::alloc_zero(dev, kv_bytes);
                layer_states.push(LayerState::FullAttn { k_cache, v_cache });
            }
        }

        let hop_buf = PinnedHostBuf::alloc(max_batch * hp.hc * hp.n_embd * 4);
        let ple_host_buf = PinnedHostBuf::alloc(max_batch * hp.n_embd * 4);
        let tok_host_buf = PinnedHostBuf::alloc(max_batch * 4);
        let pos_host_buf = PinnedHostBuf::alloc(16);
        let next_tok_host_buf = PinnedHostBuf::alloc(16);

        let mut eng = Self {
            gguf,
            hp,
            weights,
            s0,
            s1,
            gdn_pool_s0,
            gdn_pool_s1,
            layer_states,
            ple_conv_state,
            hop_buf,
            ple_host_buf,
            tok_host_buf,
            pos_host_buf,
            next_tok_host_buf,
            graph_s0: std::ptr::null_mut(),
            graph_s1: std::ptr::null_mut(),
            use_graphs,
            history_tokens: Vec::with_capacity(max_ctx),
            pos: 0,
            max_ctx,
        };

        if use_graphs {
            eng.capture_decode_graphs();
        }
        Ok(eng)
    }

    fn capture_decode_graphs(&mut self) {
        let t0 = std::time::Instant::now();
        let embd = self.hp.n_embd as c_int;
        let hc = self.hp.hc as c_int;
        let hop_bytes = self.hp.hc * self.hp.n_embd * 4;

        // === Capture Stage 0 Graph (H2D tok/pos/ple -> embed -> layers 0..split -> D2H hop) ===
        cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "set_dev s0");
        cuda_check(unsafe { fc_stream_sync(self.s0.stream) }, "sync before cap s0");
        cuda_check(unsafe { fc_stream_begin_capture(self.s0.stream) }, "begin_cap s0");
        unsafe {
            cuda_check(fc_memcpy_h2d_async(self.s0.tok_ids.ptr, self.tok_host_buf.ptr, 4, self.s0.stream), "cap h2d tok");
            cuda_check(fc_memcpy_h2d_async(self.s0.d_pos.ptr, self.pos_host_buf.ptr, 4, self.s0.stream), "cap h2d pos0");
            if self.hp.ple_layer.is_some() {
                cuda_check(fc_memcpy_h2d_async(self.s0.ple_emb.ptr, self.ple_host_buf.ptr, self.hp.n_embd * 4, self.s0.stream), "cap h2d ple");
            }
            cuda_check(fc_embed_lookup_hc(
                self.weights.tok_embd.ptr(), self.weights.tok_embd.dt(),
                self.s0.tok_ids.as_i32(), self.s0.res_hc.as_f32_mut(),
                1, embd, hc, self.s0.stream,
            ), "cap embed");
        }
        for il in 0..self.weights.split_layer {
            Self::run_layer_inner(
                &self.s0, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                self.ple_conv_state.as_ref(), 1, 0, true,
            );
        }
        unsafe {
            cuda_check(fc_memcpy_d2h_async(self.hop_buf.ptr, self.s0.res_hc.ptr, hop_bytes, self.s0.stream), "cap hop d2h");
        }
        cuda_check(unsafe { fc_stream_end_capture(self.s0.stream, &mut self.graph_s0) }, "end_cap s0");

        // === Capture Stage 1 Graph (H2D hop/pos -> layers split..40 -> output HC -> LM head -> argmax -> D2H next_tok) ===
        cuda_check(unsafe { fc_set_device(self.weights.stage1_dev) }, "set_dev s1");
        cuda_check(unsafe { fc_stream_sync(self.s1.stream) }, "sync before cap s1");
        cuda_check(unsafe { fc_stream_begin_capture(self.s1.stream) }, "begin_cap s1");
        unsafe {
            cuda_check(fc_memcpy_h2d_async(self.s1.res_hc.ptr, self.hop_buf.ptr, hop_bytes, self.s1.stream), "cap hop h2d");
            cuda_check(fc_memcpy_h2d_async(self.s1.d_pos.ptr, self.pos_host_buf.ptr, 4, self.s1.stream), "cap h2d pos1");
        }
        for il in self.weights.split_layer..self.hp.n_layer {
            Self::run_layer_inner(
                &self.s1, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                None, 1, 0, true,
            );
        }
        Self::run_hc_mix(
            &self.s1, &self.hp,
            &self.weights.output_hc_norm, &self.weights.output_hc_down, &self.weights.output_hc_up,
            false, self.s1.res_hc.as_f32(), 1,
        );
        let logits_buf = self.s1.logits.as_ref().unwrap();
        let argmax_buf = self.s1.argmax_out.as_ref().unwrap();
        unsafe {
            cuda_check(fc_gemv(
                self.weights.output.ptr(), self.weights.output.dt(),
                self.s1.cur.as_f32(), logits_buf.as_f32_mut(),
                1, self.hp.n_vocab as c_int, embd, self.s1.stream,
            ), "cap lm_head");
            cuda_check(fc_argmax_f32(logits_buf.as_f32(), argmax_buf.as_i32_mut(), self.hp.n_vocab as c_int, self.s1.stream), "cap argmax");
            cuda_check(fc_memcpy_d2h_async(self.next_tok_host_buf.ptr, argmax_buf.ptr, 4, self.s1.stream), "cap d2h next_tok");
        }
        cuda_check(unsafe { fc_stream_end_capture(self.s1.stream, &mut self.graph_s1) }, "end_cap s1");

        println!("Captured 2 static CUDA Graphs (Stage0 + Stage1) in {:.2} ms", t0.elapsed().as_secs_f64() * 1000.0);
    }

    pub fn reset(&mut self) {
        self.history_tokens.clear();
        self.pos = 0;
        cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "set_dev s0");
        cuda_check(unsafe { fc_memset(self.gdn_pool_s0.ptr, 0, self.gdn_pool_s0.bytes) }, "reset gdn_pool_s0");
        cuda_check(unsafe { fc_set_device(self.weights.stage1_dev) }, "set_dev s1");
        cuda_check(unsafe { fc_memset(self.gdn_pool_s1.ptr, 0, self.gdn_pool_s1.bytes) }, "reset gdn_pool_s1");
        if let Some(ref b) = self.ple_conv_state {
            cuda_check(unsafe { fc_set_device(b.dev) }, "set_dev ple");
            cuda_check(unsafe { fc_memset(b.ptr, 0, b.bytes) }, "reset ple");
        }
        for st in &self.layer_states {
            if let LayerState::Gdn { conv_state, .. } = st {
                cuda_check(unsafe { fc_set_device(conv_state.dev) }, "set_dev conv");
                cuda_check(unsafe { fc_memset(conv_state.ptr, 0, conv_state.bytes) }, "reset conv");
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
            cuda_check(fc_hc_norm_q8_1(res_hc_ptr, w_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr, m, embd, hc, hp.rms_eps, s.stream), "hc_norm_q8_1");
            cuda_check(fc_gemv_q8_1(w_down_inject.ptr(), w_down_inject.dt(), s.qx_xn.ptr, s.xn.as_f32(), s.lo_inject.as_f32_mut(), m, down_n, hc_dim, s.stream), "hc_down");
            cuda_check(fc_hc_scale_silu_split(
                s.lo_inject.as_f32(),
                s.lo.as_f32_mut(),
                if has_inject { s.inject.as_f32_mut() } else { std::ptr::null_mut() },
                m, lr, hc, if has_inject { 1 } else { 0 }, s.stream,
            ), "hc_scale_silu");
            cuda_check(fc_hc_up_pre_mix(w_up.ptr(), w_up.dt(), s.lo.as_f32(), s.xn.as_f32(), s.cur.as_f32_mut(), m, embd, hc, lr, s.stream), "hc_up_pre_mix");
        }
    }

    fn run_layer_inner(
        s: &StageScratch,
        hp: &Qwen4HParams,
        lw: &LayerWeights,
        st: &LayerState,
        ple_conv_state: Option<&DevBuf>,
        m: c_int,
        pos_start: c_int,
        use_dpos: bool,
    ) {
        let embd = hp.n_embd as c_int;
        let hc = hp.hc as c_int;
        let hc_dim = embd * hc;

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

        Self::run_hc_mix(s, hp, &lw.hc_attn_norm, &lw.hc_attn_down_inject, &lw.hc_attn_up, true, s.res_hc.as_f32(), m);

        match (&lw.mixer, st) {
            (MixerWeights::Gdn(gw), LayerState::Gdn { conv_state, ssm_ptr }) => {
                let qkv_dim = ((2 * hp.ssm_n_group + hp.ssm_dt_rank) * hp.ssm_d_state) as c_int;
                let d_inner = hp.ssm_d_inner as c_int;
                let total_qkvz = qkv_dim + d_inner;
                let n_k = hp.ssm_n_group as c_int;
                let n_v = hp.ssm_dt_rank as c_int;
                let hd = hp.ssm_d_state as c_int;
                unsafe {
                    cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "q_cur_gdn");
                    cuda_check(fc_gemv_q8_1(gw.attn_qkv_gate.ptr(), gw.attn_qkv_gate.dt(), s.qx_cur.ptr, s.cur.as_f32(), s.qkv_z.as_f32_mut(), m, total_qkvz, embd, s.stream), "gdn_qkvz");
                    cuda_check(fc_gemv_q8_1(gw.ssm_beta_alpha.ptr(), gw.ssm_beta_alpha.dt(), s.qx_cur.ptr, s.cur.as_f32(), s.ba.as_f32_mut(), m, 2 * n_v, embd, s.stream), "gdn_ba");
                    cuda_check(fc_gdn_conv_silu_l2(s.qkv_z.as_f32(), gw.ssm_conv1d.f32_ptr(), conv_state.as_f32_mut(), s.qkv_conv.as_f32_mut(), m, qkv_dim, total_qkvz, n_k, hd, hp.rms_eps, s.stream), "gdn_conv");
                    cuda_check(fc_gdn_beta_alpha(s.ba.as_f32(), gw.ssm_dt.f32_ptr(), gw.ssm_a.f32_ptr(), s.beta.as_f32_mut(), s.gdn_gate.as_f32_mut(), m, n_v, s.stream), "gdn_beta_alpha");
                    cuda_check(fc_gdn_recurrence(s.qkv_conv.as_f32(), s.gdn_gate.as_f32(), s.beta.as_f32(), *ssm_ptr, s.gdn_out.as_f32_mut(), m, n_k, n_v, hd, s.stream), "gdn_recr");
                    cuda_check(fc_gdn_norm_sigmoid_gate(s.gdn_out.as_f32(), s.qkv_z.as_f32(), gw.ssm_norm.f32_ptr(), s.gdn_normed.as_f32_mut(), m, n_v, hd, qkv_dim, total_qkvz, hp.rms_eps, s.stream), "gdn_norm_gate");
                    cuda_check(fc_gemv(gw.ssm_out.ptr(), gw.ssm_out.dt(), s.gdn_normed.as_f32(), s.block_out.as_f32_mut(), m, embd, d_inner, s.stream), "gdn_out");
                }
            }
            (MixerWeights::FullAttn(aw), LayerState::FullAttn { k_cache, v_cache }) => {
                let nh = hp.n_head as c_int;
                let nkv = hp.n_head_kv as c_int;
                let hd = hp.head_dim as c_int;
                unsafe {
                    cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "q_cur_attn");
                    cuda_check(fc_gemv_q8_1(aw.attn_q.ptr(), aw.attn_q.dt(), s.qx_cur.ptr, s.cur.as_f32(), s.q_full.as_f32_mut(), m, nh * 2 * hd, embd, s.stream), "attn_q");
                    cuda_check(fc_gemv_q8_1(aw.attn_k.ptr(), aw.attn_k.dt(), s.qx_cur.ptr, s.cur.as_f32(), s.k_tmp.as_f32_mut(), m, nkv * hd, embd, s.stream), "attn_k");
                    cuda_check(fc_gemv_q8_1(aw.attn_v.ptr(), aw.attn_v.dt(), s.qx_cur.ptr, s.cur.as_f32(), s.v_tmp.as_f32_mut(), m, nkv * hd, embd, s.stream), "attn_v");
                    if use_dpos {
                        cuda_check(fc_attn_prep_qk_store_kv_dpos(
                            s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                            aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                            s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                            k_cache.ptr, v_cache.ptr,
                            s.d_pos.as_i32(), nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                        ), "attn_prep_dpos");
                        cuda_check(fc_attn_gqa_causal_gated_dpos(
                            s.q_rot.as_f32(), s.attn_gate.as_f32(),
                            k_cache.ptr, v_cache.ptr,
                            s.attn_gated.as_f32_mut(),
                            s.d_pos.as_i32(), nh, nkv, hd, s.stream,
                        ), "attn_gqa_dpos");
                    } else {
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
                    }
                    cuda_check(fc_gemv(aw.attn_output.ptr(), aw.attn_output.dt(), s.attn_gated.as_f32(), s.block_out.as_f32_mut(), m, embd, nh * hd, s.stream), "attn_out");
                }
            }
            _ => unreachable!(),
        }

        unsafe {
            cuda_check(fc_hc_combine(s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(), m, embd, hc, s.stream), "hc_combine_attn");
        }

        Self::run_hc_mix(s, hp, &lw.hc_ffn_norm, &lw.hc_ffn_down_inject, &lw.hc_ffn_up, true, s.res_hc.as_f32(), m);

        let n_exp = hp.n_expert as c_int;
        let top_k = hp.n_expert_used as c_int;
        let inter = hp.n_ff_exp as c_int;
        let shexp_inter = hp.n_ff_shexp as c_int;
        unsafe {
            cuda_check(fc_gemv(lw.ffn_gate_inp.ptr(), lw.ffn_gate_inp.dt(), s.cur.as_f32(), s.router_logits.as_f32_mut(), m, n_exp, embd, s.stream), "moe_router_mm");
            cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "q_cur_moe");
            cuda_check(fc_moe_router_topk(s.router_logits.as_f32(), s.expert_ids.as_i32_mut(), s.expert_wts.as_f32_mut(), m, n_exp, top_k, s.stream), "moe_router_topk");
            cuda_check(fc_moe_gate_up_swiglu_q8_1(
                lw.ffn_gate_exps.ptr(), lw.ffn_gate_exps.dt(),
                lw.ffn_up_exps.ptr(), lw.ffn_up_exps.dt(),
                s.qx_cur.ptr, s.cur.as_f32(), s.expert_ids.as_i32(), s.moe_h.as_f32_mut(), s.qh_moe.ptr,
                m, top_k, inter, embd, s.stream,
            ), "moe_gate_up");
            cuda_check(fc_dense_gate_up_swiglu_q8_1(
                lw.ffn_gate_shexp.ptr(), lw.ffn_gate_shexp.dt(),
                lw.ffn_up_shexp.ptr(), lw.ffn_up_shexp.dt(),
                s.qx_cur.ptr, s.cur.as_f32(), s.shexp_h.as_f32_mut(),
                m, shexp_inter, embd, s.stream,
            ), "shexp_gate_up");
            cuda_check(fc_gemv(lw.ffn_down_shexp.ptr(), lw.ffn_down_shexp.dt(), s.shexp_h.as_f32(), s.shexp_out.as_f32_mut(), m, embd, shexp_inter, s.stream), "shexp_down");
            cuda_check(fc_moe_down_combine_q8_1(
                lw.ffn_down_exps.ptr(), lw.ffn_down_exps.dt(),
                s.qh_moe.ptr, s.moe_h.as_f32(), s.expert_ids.as_i32(), s.expert_wts.as_f32(),
                s.shexp_out.as_f32(), lw.ffn_gate_inp_shexp.f32_ptr(), s.cur.as_f32(),
                s.shexp_scalar.as_f32_mut(), s.block_out.as_f32_mut(),
                m, top_k, embd, inter, embd, s.stream,
            ), "moe_down_combine");
            cuda_check(fc_hc_combine(s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(), m, embd, hc, s.stream), "hc_combine_ffn");
        }
    }

    pub fn forward(&mut self, tokens: &[i32], return_logits: bool) -> Result<(i32, Option<Vec<f32>>)> {
        assert!(!tokens.is_empty());
        assert!(tokens.len() <= self.s0.max_batch);
        assert!(self.pos + tokens.len() <= self.max_ctx);

        let batch_start = self.history_tokens.len();
        self.history_tokens.extend_from_slice(tokens);
        let m = tokens.len();

        if self.hp.ple_layer.is_some() {
            let ple_slice = unsafe {
                std::slice::from_raw_parts_mut(self.ple_host_buf.ptr as *mut f32, m * self.hp.n_embd)
            };
            ple::gather_ple_embeddings(self.gguf, &self.hp, &self.history_tokens, batch_start, ple_slice)?;
        }

        // Fast path: M == 1 static CUDA Graph replay (2 launches total!)
        if m == 1 && self.use_graphs && !return_logits && !self.graph_s0.is_null() {
            unsafe {
                *(self.tok_host_buf.ptr as *mut i32) = tokens[0];
                *(self.pos_host_buf.ptr as *mut i32) = self.pos as i32;
                cuda_check(fc_set_device(self.weights.stage0_dev), "g set s0");
                cuda_check(fc_graph_launch(self.graph_s0, self.s0.stream), "launch s0");
                cuda_check(fc_stream_sync(self.s0.stream), "sync s0");
                cuda_check(fc_set_device(self.weights.stage1_dev), "g set s1");
                cuda_check(fc_graph_launch(self.graph_s1, self.s1.stream), "launch s1");
                cuda_check(fc_stream_sync(self.s1.stream), "sync s1");
            }
            let next_tok = unsafe { *(self.next_tok_host_buf.ptr as *const i32) };
            self.pos += 1;
            return Ok((next_tok, None));
        }

        // Eager path (prefill M > 1, or return_logits, or --no-graphs)
        let m_i = m as c_int;
        let pos_start = self.pos as c_int;
        unsafe {
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), self.tok_host_buf.ptr as *mut i32, m);
        }

        cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "set_dev s0");
        unsafe {
            cuda_check(fc_memcpy_h2d_async(self.s0.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, self.s0.stream), "h2d tok");
            if self.hp.ple_layer.is_some() {
                cuda_check(fc_memcpy_h2d_async(self.s0.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, self.s0.stream), "h2d ple");
            }
            cuda_check(fc_embed_lookup_hc(
                self.weights.tok_embd.ptr(), self.weights.tok_embd.dt(),
                self.s0.tok_ids.as_i32(), self.s0.res_hc.as_f32_mut(),
                m_i, self.hp.n_embd as c_int, self.hp.hc as c_int, self.s0.stream,
            ), "embed");
        }
        for il in 0..self.weights.split_layer {
            Self::run_layer_inner(
                &self.s0, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                self.ple_conv_state.as_ref(), m_i, pos_start, false,
            );
        }

        let hop_bytes = m * self.hp.hc * self.hp.n_embd * 4;
        unsafe {
            cuda_check(fc_memcpy_d2h_async(self.hop_buf.ptr, self.s0.res_hc.ptr, hop_bytes, self.s0.stream), "hop d2h");
            cuda_check(fc_stream_sync(self.s0.stream), "sync s0");
            cuda_check(fc_set_device(self.weights.stage1_dev), "set_dev s1");
            cuda_check(fc_memcpy_h2d_async(self.s1.res_hc.ptr, self.hop_buf.ptr, hop_bytes, self.s1.stream), "hop h2d");
        }

        for il in self.weights.split_layer..self.hp.n_layer {
            Self::run_layer_inner(
                &self.s1, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                None, m_i, pos_start, false,
            );
        }

        let last_res_ptr = unsafe { self.s1.res_hc.as_f32().add((m - 1) * self.hp.hc * self.hp.n_embd) };
        Self::run_hc_mix(
            &self.s1, &self.hp,
            &self.weights.output_hc_norm, &self.weights.output_hc_down, &self.weights.output_hc_up,
            false, last_res_ptr, 1,
        );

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
}

impl<'a> Drop for Qwen4Engine<'a> {
    fn drop(&mut self) {
        unsafe {
            if !self.graph_s0.is_null() {
                let _ = fc_set_device(self.weights.stage0_dev);
                let _ = fc_graph_exec_destroy(self.graph_s0);
            }
            if !self.graph_s1.is_null() {
                let _ = fc_set_device(self.weights.stage1_dev);
                let _ = fc_graph_exec_destroy(self.graph_s1);
            }
        }
    }
}

use crate::ffi::*;
use crate::gguf::{GgmlType, GgufModel};
use anyhow::{anyhow, Result};
use std::os::raw::{c_int, c_void};
use std::path::Path;
use std::time::Instant;

// Both graph and eager paths copy exactly seven IDs and seven confidences
// from the output allocated for block_size - 1 proposals.
fn check_draft_block(block: usize) -> Result<()> {
    anyhow::ensure!(block == 8, "DFlash2 expects block size 8, got {block}");
    Ok(())
}

// The captured selector reads eight Q8_0 blocks per candidate.
#[cfg(strix_halo)]
fn check_strix_selector(
    block: usize,
    candidates: usize,
    rank: usize,
    max_batch: usize,
    vocab: usize,
    shortlist: usize,
) -> Result<()> {
    anyhow::ensure!(
        (candidates, rank) == (16, 256),
        "Strix DFlash2 expects top-k 16 and rank 256, got {candidates}/{rank}"
    );
    anyhow::ensure!(max_batch >= block, "DFlash2 needs --max-batch >= {block}");
    anyhow::ensure!(
        vocab >= candidates && (shortlist == 0 || shortlist >= candidates),
        "DFlash2 needs at least {candidates} entries in both the vocabulary and shortlist"
    );
    Ok(())
}

struct DfTensor {
    buf: DevBuf,
    dtype: GgmlType,
}
impl DfTensor {
    fn load(g: &GgufModel, name: &str, dev: c_int) -> Result<Self> {
        let (info, slice) = g.tensor_bytes(name)?;
        Ok(Self { buf: DevBuf::upload(dev, slice), dtype: info.dtype })
    }
    fn ptr(&self) -> *const c_void { self.buf.ptr }
    fn f32_ptr(&self) -> *const f32 { self.buf.as_f32() }
    fn dt(&self) -> c_int { self.dtype as c_int }
}

struct DfLayer {
    attn_norm: DfTensor,
    attn_conv_base: DfTensor,
    attn_conv_proj: DfTensor,
    wq: DfTensor,
    wk: DfTensor,
    wv: DfTensor,
    wo: DfTensor,
    q_norm: DfTensor,
    k_norm: DfTensor,
    ffn_norm: DfTensor,
    ffn_conv_base: DfTensor,
    ffn_conv_proj: DfTensor,
    ffn_gate: DfTensor,
    ffn_up: DfTensor,
    ffn_down: DfTensor,
    k_cache: DevBuf, // [max_ctx, 2, 128] f16
    v_cache: DevBuf, // [max_ctx, 2, 128] f16
}

pub struct DfKvSnapshot {
    pub pos: usize,
    pub k_layers: Vec<Vec<u8>>,
    pub v_layers: Vec<Vec<u8>>,
}

impl DfKvSnapshot {
    pub fn byte_size(&self) -> usize {
        self.k_layers.iter().map(|v| v.len()).sum::<usize>()
            + self.v_layers.iter().map(|v| v.len()).sum::<usize>()
    }
}

#[allow(dead_code)]
pub struct DFlash2Drafter {
    pub dev: c_int,
    pub target_layers: Vec<usize>,
    pub block_size: usize, // 8
    pub mask_token_id: i32,
    pub n_layer: usize,    // 5
    pub embd: usize,       // 2048
    pub n_ff: usize,       // 6144
    pub n_head: usize,     // 16
    pub n_kv: usize,       // 2
    pub head_dim: usize,   // 128
    pub rope_base: f32,    // 1e7
    pub rms_eps: f32,      // 1e-6
    pub conv_kern: usize,  // 2
    pub conv_group: usize, // 16
    pub sel_rank: usize,   // 256
    pub sel_top_k: usize,  // 16
    pub swa_window: usize, // 2048
    pub causal: bool,
    pub max_ctx: usize,
    pub kv_cap: usize,
    pub n_vocab: usize,
    pub draft_vocab: usize,
    // Weights (all on Stage 1 = RTX 5080!)
    _tok_embd_owned: Option<DevBuf>,
    tok_embd_ptr: *const c_void,
    tok_embd_dtype: GgmlType,
    fc_w: DfTensor,
    enc_norm: DfTensor,
    output_norm: DfTensor,
    sel_hidden: DfTensor,
    sel_prev: DfTensor,
    sel_next: DfTensor,
    layers: Vec<DfLayer>,
    // Scratch on Stage 1
    inp_g: DevBuf,        // [max_batch, 2048]
    inp_g_norm: DevBuf,   // [max_batch, 2048]
    inj_k: DevBuf,        // [max_batch, 256]
    inj_v: DevBuf,        // [max_batch, 256]
    blk_toks: DevBuf,     // [8] i32
    blk_toks_host: PinnedHostBuf,
    draft_out: DevBuf,    // [7] i32
    draft_out_host: PinnedHostBuf,
    inp_l: DevBuf,        // [8, 2048]
    h_norm: DevBuf,       // [8, 2048]
    h_conv: DevBuf,       // [8, 2048]
    dyn_buf: DevBuf,      // [8, 512]
    q_buf: DevBuf,        // [8, 2048]
    k_buf: DevBuf,        // [8, 256]
    v_buf: DevBuf,        // [8, 256]
    attn_ctx: DevBuf,     // [8, 2048]
    attn_out: DevBuf,     // [8, 2048]
    ffn_h: DevBuf,        // [8, 6144]
    ffn_out: DevBuf,      // [8, 2048]
    embd_out: DevBuf,     // [8, 2048]
    qx_tmp: DevBuf,       // [8, 6144/32] Q8_1
    logits_7: DevBuf,     // [7, n_vocab]
    sel_gate: DevBuf,     // [7, 256]
    part_ids: DevBuf,     // [7 * 512] i32
    part_vals: DevBuf,    // [7 * 512] f32
    cand_ids: DevBuf,     // [7 * 16] i32
    cand_vals: DevBuf,    // [7 * 16] f32
    d_meta: DevBuf,       // [3] i32 = {pos_start, ctx_len, anchor_tok}
    meta_host: PinnedHostBuf,
    graph_draft: *mut c_void,
    pub ctx_len: usize,
    slot1_kv: Option<Vec<(DevBuf, DevBuf)>>,
    pub slot1_ctx_len: usize,
    graph_draft_slot1: *mut c_void,
}

// Until the next draft or checkpoint, a full ring of newer rows can
// overwrite an earlier chunk without anyone observing its keys or values.
// Retain a whole intersecting batch to preserve the projection's arithmetic.
fn needs_draft_rows(remaining: usize, capacity: usize) -> bool {
    remaining < capacity
}

impl DFlash2Drafter {
    pub fn needs_prefill_taps(&self, remaining_to_checkpoint: usize) -> bool {
        !cfg!(strix_halo) || needs_draft_rows(remaining_to_checkpoint, self.kv_cap)
    }

    pub fn load(
        dflash_path: &Path,
        target_gguf: &GgufModel,
        dev: c_int,
        max_ctx: usize,
        max_batch: usize,
        n_vocab: usize,
        draft_vocab: usize,
        shared_tok_embd: Option<(*const c_void, GgmlType)>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let g = GgufModel::open(dflash_path, None)?;

        let n_layer = g.kv_u32("dflash.block_count")? as usize;
        let embd = g.kv_u32("dflash.embedding_length")? as usize;
        let n_ff = g.kv_u32("dflash.feed_forward_length")? as usize;
        let n_head = g.kv_u32("dflash.attention.head_count")? as usize;
        let n_kv = g.kv_u32("dflash.attention.head_count_kv")? as usize;
        let head_dim = g.kv_u32("dflash.attention.key_length")? as usize;
        let rope_base = g.kv_f32("dflash.rope.freq_base")?;
        let rms_eps = g.kv_f32("dflash.attention.layer_norm_rms_epsilon")?;
        let block_size = g.kv_u32("dflash.block_size")? as usize;
        check_draft_block(block_size)?;
        let conv_kern = g.kv_u32("dflash.conv_kernel_size")? as usize;
        let conv_group = g.kv_u32("dflash.conv_group_size")? as usize;
        let sel_rank = g.kv_u32("dflash.selector_rank")? as usize;
        let sel_top_k = g.kv_u32("dflash.selector_top_k")? as usize;
        #[cfg(strix_halo)]
        check_strix_selector(
            block_size,
            sel_top_k,
            sel_rank,
            max_batch,
            n_vocab,
            draft_vocab,
        )?;
        let swa_window = g.kv_u32("dflash.attention.sliding_window").unwrap_or(2048) as usize;
        let causal = match g.kv.get("dflash.attention.causal") {
            Some(crate::gguf::GgufValue::Bool(b)) => *b,
            _ => true,
        };
        let mask_token_id = g.kv_u32("tokenizer.ggml.mask_token_id").unwrap_or(248077) as i32;
        let target_layers: Vec<usize> = g
            .kv
            .get("dflash.target_layers")
            .ok_or_else(|| anyhow!("missing dflash.target_layers"))?
            .as_u32_vec()?
            .into_iter()
            .map(|x| x as usize)
            .collect();

        #[cfg(strix_halo)]
        {
            let hp = crate::gguf::Qwen4HParams::from_gguf(target_gguf)?;
            let projection = g.tensor_bytes("fc.weight")?.0;
            // Tap offsets use the draft stride. Each feature must be written
            // by a distinct layer before we take a suffix of the taps.
            anyhow::ensure!(
                embd == hp.n_embd
                    && !target_layers.is_empty()
                    && projection.dims == [target_layers.len() * embd, embd]
                    && target_layers.iter().enumerate().all(|(i, &layer)| {
                        layer < hp.n_layer && !target_layers[..i].contains(&layer)
                    }),
                "DFlash2 taps {target_layers:?} do not match the target and feature projection"
            );
        }

        // Borrow target's token_embd.weight when on same GPU (saves 286 MiB VRAM!), else copy to Stage 1 GPU
        let (_tok_embd_owned, tok_embd_ptr, tok_embd_dtype) = if let Some((ptr, dt)) = shared_tok_embd {
            (None, ptr, dt)
        } else {
            let (emb_info, emb_bytes) = target_gguf.tensor_bytes("token_embd.weight")?;
            let buf = DevBuf::upload(dev, emb_bytes);
            let ptr = buf.ptr as *const c_void;
            (Some(buf), ptr, emb_info.dtype)
        };

        let fc_w = DfTensor::load(&g, "fc.weight", dev)?;
        let enc_norm = DfTensor::load(&g, "enc.output_norm.weight", dev)?;
        let output_norm = DfTensor::load(&g, "output_norm.weight", dev)?;
        let sel_hidden = DfTensor::load(&g, "selector_hidden.weight", dev)?;
        let sel_prev = DfTensor::load(&g, "selector_predecessor.weight", dev)?;
        let sel_next = DfTensor::load(&g, "selector_successor.weight", dev)?;

        let mut layers = Vec::with_capacity(n_layer);
        let kv_cap = max_ctx.min(swa_window.max(2048) + 64);
        let kv_bytes = kv_cap * n_kv * head_dim * 2;
        #[cfg(strix_halo)]
        let max_batch = max_batch.min(kv_cap);
        for il in 0..n_layer {
            let p = format!("blk.{il}");
            layers.push(DfLayer {
                attn_norm: DfTensor::load(&g, &format!("{p}.attn_norm.weight"), dev)?,
                attn_conv_base: DfTensor::load(&g, &format!("{p}.attn_conv_base"), dev)?,
                attn_conv_proj: DfTensor::load(&g, &format!("{p}.attn_conv_proj.weight"), dev)?,
                wq: DfTensor::load(&g, &format!("{p}.attn_q.weight"), dev)?,
                wk: DfTensor::load(&g, &format!("{p}.attn_k.weight"), dev)?,
                wv: DfTensor::load(&g, &format!("{p}.attn_v.weight"), dev)?,
                wo: DfTensor::load(&g, &format!("{p}.attn_output.weight"), dev)?,
                q_norm: DfTensor::load(&g, &format!("{p}.attn_q_norm.weight"), dev)?,
                k_norm: DfTensor::load(&g, &format!("{p}.attn_k_norm.weight"), dev)?,
                ffn_norm: DfTensor::load(&g, &format!("{p}.ffn_norm.weight"), dev)?,
                ffn_conv_base: DfTensor::load(&g, &format!("{p}.ffn_conv_base"), dev)?,
                ffn_conv_proj: DfTensor::load(&g, &format!("{p}.ffn_conv_proj.weight"), dev)?,
                ffn_gate: DfTensor::load(&g, &format!("{p}.ffn_gate.weight"), dev)?,
                ffn_up: DfTensor::load(&g, &format!("{p}.ffn_up.weight"), dev)?,
                ffn_down: DfTensor::load(&g, &format!("{p}.ffn_down.weight"), dev)?,
                k_cache: DevBuf::alloc_zero(dev, kv_bytes),
                v_cache: DevBuf::alloc_zero(dev, kv_bytes),
            });
        }

        let f = |n: usize| DevBuf::alloc(dev, n * 4);
        let n_draft = block_size - 1;
        let qx_cols = n_ff.max(5 * embd);
        #[cfg(strix_halo)]
        let qx_cols = qx_cols.max(target_layers.len() * embd);
        println!(
            "Loaded DFlash2 drafter on GPU {} in {:.2}s: {} layers, B={}, mask={}, taps={:?}, top_k={}, rank={}",
            dev, t0.elapsed().as_secs_f64(), n_layer, block_size, mask_token_id, target_layers, sel_top_k, sel_rank
        );

        Ok(Self {
            dev, target_layers, block_size, mask_token_id,
            n_layer, embd, n_ff, n_head, n_kv, head_dim, rope_base, rms_eps,
            conv_kern, conv_group, sel_rank, sel_top_k, swa_window, causal, max_ctx, kv_cap, n_vocab,
            draft_vocab: if draft_vocab > 0 && draft_vocab < n_vocab { draft_vocab } else { n_vocab },
            _tok_embd_owned, tok_embd_ptr, tok_embd_dtype, fc_w, enc_norm, output_norm, sel_hidden, sel_prev, sel_next, layers,
            inp_g: f(max_batch * embd),
            inp_g_norm: f(max_batch * embd),
            inj_k: f(max_batch * n_kv * head_dim),
            inj_v: f(max_batch * n_kv * head_dim),
            blk_toks: f(block_size),
            blk_toks_host: PinnedHostBuf::alloc(block_size * 4),
            draft_out: f(n_draft * 2),
            draft_out_host: PinnedHostBuf::alloc(n_draft * 8),
            inp_l: f(block_size * embd),
            h_norm: f(block_size * embd),
            h_conv: f(block_size * embd),
            dyn_buf: f(block_size * 2 * conv_kern * (embd / conv_group)),
            q_buf: f(block_size * n_head * head_dim),
            k_buf: f(block_size * n_kv * head_dim),
            v_buf: f(block_size * n_kv * head_dim),
            attn_ctx: f(block_size * n_head * head_dim),
            attn_out: f(block_size * embd),
            ffn_h: f(block_size * n_ff),
            ffn_out: f(block_size * embd),
            embd_out: f(block_size * embd),
            qx_tmp: DevBuf::alloc(dev, max_batch.max(block_size) * (qx_cols / 32) * 36),
            logits_7: f(n_draft * n_vocab),
            sel_gate: f(n_draft * sel_rank),
            part_ids: f(n_draft * 512),
            part_vals: f(n_draft * 512),
            cand_ids: f(n_draft * sel_top_k),
            cand_vals: f(n_draft * sel_top_k),
            d_meta: DevBuf::alloc_zero(dev, 3 * 4),
            meta_host: PinnedHostBuf::alloc(3 * 4),
            graph_draft: std::ptr::null_mut(),
            ctx_len: 0,
            slot1_kv: None,
            slot1_ctx_len: 0,
            graph_draft_slot1: std::ptr::null_mut(),
        })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    pub fn reset_slot(&mut self, slot: usize) {
        if slot == 0 {
            self.ctx_len = 0;
        } else {
            self.slot1_ctx_len = 0;
        }
    }

    /// Lazily allocate a second DFlash2 KV cache (~10.3 MiB) and Draft CUDA Graph for C2 concurrent decode.
    pub fn ensure_c2_slot1(
        &mut self,
        target_lm_head_ptr: *const c_void,
        target_lm_head_dt: c_int,
        stream: *mut c_void,
    ) {
        if self.slot1_kv.is_some() {
            return;
        }
        let kv_bytes = self.kv_cap * self.n_kv * self.head_dim * 2;
        let mut s1 = Vec::with_capacity(self.n_layer);
        for _ in 0..self.n_layer {
            s1.push((
                DevBuf::alloc_zero(self.dev, kv_bytes),
                DevBuf::alloc_zero(self.dev, kv_bytes),
            ));
        }
        self.slot1_kv = Some(s1);
        self.slot1_ctx_len = 0;
        if !self.graph_draft.is_null() {
            self.capture_draft_graph_for_slot(1, target_lm_head_ptr, target_lm_head_dt, stream);
        }
    }

    pub fn snapshot_kv(&self, stream: *mut c_void) -> DfKvSnapshot {
        let pos = self.ctx_len.min(self.max_ctx);
        let n_slots = pos.min(self.kv_cap);
        let bytes_per_layer = n_slots * self.n_kv * self.head_dim * 2;
        let mut k_layers = Vec::with_capacity(self.layers.len());
        let mut v_layers = Vec::with_capacity(self.layers.len());
        unsafe {
            cuda_check(fc_set_device(self.dev), "df snap dev");
            cuda_check(fc_stream_sync(stream), "df snap sync");
            for lw in &self.layers {
                let mut kb = vec![0u8; bytes_per_layer];
                let mut vb = vec![0u8; bytes_per_layer];
                if bytes_per_layer > 0 {
                    cuda_check(fc_memcpy_d2h(kb.as_mut_ptr() as *mut c_void, lw.k_cache.ptr, bytes_per_layer), "df snap k");
                    cuda_check(fc_memcpy_d2h(vb.as_mut_ptr() as *mut c_void, lw.v_cache.ptr, bytes_per_layer), "df snap v");
                }
                k_layers.push(kb);
                v_layers.push(vb);
            }
        }
        DfKvSnapshot { pos, k_layers, v_layers }
    }

    pub fn restore_kv(&mut self, snap: &DfKvSnapshot, restore_buffers: bool, stream: *mut c_void) {
        self.ctx_len = snap.pos;
        if !restore_buffers || snap.pos == 0 {
            return;
        }
        unsafe {
            cuda_check(fc_set_device(self.dev), "df rest dev");
            cuda_check(fc_stream_sync(stream), "df rest sync");
            for (lw, (kb, vb)) in self.layers.iter().zip(snap.k_layers.iter().zip(snap.v_layers.iter())) {
                if !kb.is_empty() {
                    cuda_check(fc_memcpy_h2d(lw.k_cache.ptr, kb.as_ptr() as *const c_void, kb.len()), "df rest k");
                    cuda_check(fc_memcpy_h2d(lw.v_cache.ptr, vb.as_ptr() as *const c_void, vb.len()), "df rest v");
                }
            }
        }
    }

    /// Inject `m` target feature rows `[m, 10240]` (already resident on Stage 1 GPU!) into DFlash2's 5-layer KV cache!
    pub fn inject_context(&mut self, features_dev: *const f32, m: usize, pos_start: usize, stream: *mut c_void) {
        self.inject_context_slot(0, features_dev, m, pos_start, stream);
    }

    pub fn inject_context_slot(&mut self, slot: usize, features_dev: *const f32, m: usize, pos_start: usize, stream: *mut c_void) {
        if m == 0 { return; }
        // Injection is row-local. If a prefill exceeds the ring, only its
        // suffix survives. A single launch writing two rows to the same
        // modulo slot would race. Retain the absolute position for RoPE.
        #[cfg(strix_halo)]
        let (features_dev, m, pos_start) = {
            let skip = m.saturating_sub(self.kv_cap);
            let stride = self.target_layers.len() * self.embd;
            (features_dev.wrapping_add(skip * stride), m - skip, pos_start + skip)
        };
        let m_i = m as c_int;
        let embd = self.embd as c_int;
        let feat_dim = (self.target_layers.len() * self.embd) as c_int; // 10240
        let kv_dim = (self.n_kv * self.head_dim) as c_int; // 256
        unsafe {
            cuda_check(fc_set_device(self.dev), "df set_dev");
            // fc.weight [10240, 2048] @ features -> inp_g [m, 2048]
            if m >= 16 {
                cuda_check(fc_blas_gemm(self.fc_w.ptr(), self.fc_w.dt(), features_dev, self.inp_g.as_f32_mut(), m_i, embd, feat_dim, stream), "df blas fc");
                cuda_check(fc_rms_norm_f32(self.inp_g.as_f32(), self.enc_norm.f32_ptr(), self.inp_g_norm.as_f32_mut(), m_i, embd, self.rms_eps, stream), "df enc_norm");
            } else {
                cuda_check(fc_quantize_q8_1(features_dev, self.qx_tmp.ptr, m_i, feat_dim, stream), "df q_feat");
                cuda_check(fc_gemv_q8_1(self.fc_w.ptr(), self.fc_w.dt(), self.qx_tmp.ptr, features_dev, self.inp_g.as_f32_mut(), m_i, embd, feat_dim, stream), "df fc");
                cuda_check(fc_rms_norm_q8_1_f32(self.inp_g.as_f32(), self.enc_norm.f32_ptr(), self.inp_g_norm.as_f32_mut(), self.qx_tmp.ptr, m_i, embd, self.rms_eps, stream), "df enc_norm_q8");
            }

            for (il, lw) in self.layers.iter().enumerate() {
                let (k_ptr, v_ptr) = if slot == 0 {
                    (lw.k_cache.ptr, lw.v_cache.ptr)
                } else {
                    let s1 = &self.slot1_kv.as_ref().expect("call ensure_c2_slot1 first")[il];
                    (s1.0.ptr, s1.1.ptr)
                };
                if m >= 16 {
                    cuda_check(fc_blas_gemm(lw.wk.ptr(), lw.wk.dt(), self.inp_g_norm.as_f32(), self.inj_k.as_f32_mut(), m_i, kv_dim, embd, stream), "df blas inj_k");
                    cuda_check(fc_blas_gemm(lw.wv.ptr(), lw.wv.dt(), self.inp_g_norm.as_f32(), self.inj_v.as_f32_mut(), m_i, kv_dim, embd, stream), "df blas inj_v");
                } else {
                    cuda_check(fc_gemv_q8_1(lw.wk.ptr(), lw.wk.dt(), self.qx_tmp.ptr, self.inp_g_norm.as_f32(), self.inj_k.as_f32_mut(), m_i, kv_dim, embd, stream), "df inj_k");
                    cuda_check(fc_gemv_q8_1(lw.wv.ptr(), lw.wv.dt(), self.qx_tmp.ptr, self.inp_g_norm.as_f32(), self.inj_v.as_f32_mut(), m_i, kv_dim, embd, stream), "df inj_v");
                }
                cuda_check(fc_dflash_inject_kv(
                    self.inj_k.as_f32(), self.inj_v.as_f32(), lw.k_norm.f32_ptr(),
                    k_ptr, v_ptr,
                    m_i, pos_start as c_int, self.kv_cap as c_int, self.n_kv as c_int, self.head_dim as c_int,
                    self.rope_base, self.rms_eps, stream,
                ), "df store_kv");
            }
        }
        if slot == 0 {
            self.ctx_len = pos_start + m;
        } else {
            self.slot1_ctx_len = pos_start + m;
        }
    }

    pub fn capture_draft_graph(
        &mut self,
        target_lm_head_ptr: *const c_void,
        target_lm_head_dt: c_int,
        stream: *mut c_void,
    ) {
        self.capture_draft_graph_for_slot(0, target_lm_head_ptr, target_lm_head_dt, stream);
    }

    // Keep graph capture and native Strix eager execution on the same
    // fused normalization, quantization and selector path. Even a small
    // confidence change can alter verification width and the next reply.
    fn enqueue_draft_for_slot(
        &self,
        slot: usize,
        target_lm_head_ptr: *const c_void,
        target_lm_head_dt: c_int,
        stream: *mut c_void,
    ) {
        let b = self.block_size as c_int;
        let n_draft = (self.block_size - 1) as c_int;
        let embd = self.embd as c_int;
        let n_ff = self.n_ff as c_int;
        let q_dim = (self.n_head * self.head_dim) as c_int;
        let kv_dim = (self.n_kv * self.head_dim) as c_int;
        let dyn_dim = (2 * self.conv_kern * (self.embd / self.conv_group)) as c_int;
        let dv = self.draft_vocab as c_int;

        unsafe {
            cuda_check(fc_memcpy_h2d_async(self.blk_toks.ptr, self.blk_toks_host.ptr, self.block_size * 4, stream), "df cap h2d toks");
            cuda_check(fc_memcpy_h2d_async(self.d_meta.ptr, self.meta_host.ptr, 3 * 4, stream), "df cap h2d meta");
            cuda_check(fc_embed_lookup_plain(
                self.tok_embd_ptr, self.tok_embd_dtype as c_int,
                self.blk_toks.as_i32(), self.inp_l.as_f32_mut(), b, embd, stream,
            ), "df cap embd");

            for (il, lw) in self.layers.iter().enumerate() {
                let (k_cache_ptr, v_cache_ptr) = if slot == 0 {
                    (lw.k_cache.ptr, lw.v_cache.ptr)
                } else {
                    let s1 = &self.slot1_kv.as_ref().unwrap()[il];
                    (s1.0.ptr, s1.1.ptr)
                };
                cuda_check(fc_rms_norm_q8_1_f32(self.inp_l.as_f32(), lw.attn_norm.f32_ptr(), self.h_norm.as_f32_mut(), self.qx_tmp.ptr, b, embd, self.rms_eps, stream), "df cap anorm_q8");
                cuda_check(fc_gemv_q8_1(lw.attn_conv_proj.ptr(), lw.attn_conv_proj.dt(), self.qx_tmp.ptr, self.h_norm.as_f32(), self.dyn_buf.as_f32_mut(), b, dyn_dim, embd, stream), "df cap aconv_p");
                cuda_check(fc_dflash2_dyn_conv_q8_1(
                    self.h_norm.as_f32(), self.dyn_buf.as_f32(), lw.attn_conv_base.f32_ptr(), self.qx_tmp.ptr,
                    b, embd, self.conv_kern as c_int, self.conv_group as c_int, 0, stream,
                ), "df cap aconv0_q8");

                cuda_check(fc_gemv_q8_1(lw.wq.ptr(), lw.wq.dt(), self.qx_tmp.ptr, self.h_conv.as_f32(), self.q_buf.as_f32_mut(), b, q_dim, embd, stream), "df cap wq");
                cuda_check(fc_gemv_q8_1(lw.wk.ptr(), lw.wk.dt(), self.qx_tmp.ptr, self.h_conv.as_f32(), self.k_buf.as_f32_mut(), b, kv_dim, embd, stream), "df cap wk");
                cuda_check(fc_gemv_q8_1(lw.wv.ptr(), lw.wv.dt(), self.qx_tmp.ptr, self.h_conv.as_f32(), self.v_buf.as_f32_mut(), b, kv_dim, embd, stream), "df cap wv");

                cuda_check(fc_dflash_qk_norm_rope_dmeta(
                    self.q_buf.as_f32_mut(), self.k_buf.as_f32_mut(), lw.q_norm.f32_ptr(), lw.k_norm.f32_ptr(),
                    b, self.d_meta.as_i32(), self.n_head as c_int, self.n_kv as c_int, self.head_dim as c_int,
                    self.rope_base, self.rms_eps, stream,
                ), "df cap qk_rope");
                cuda_check(fc_dflash_gqa_attn_dmeta_q8_1(
                    self.q_buf.as_f32(), k_cache_ptr, v_cache_ptr,
                    self.k_buf.as_f32(), self.v_buf.as_f32(), self.attn_ctx.ptr,
                    b, self.d_meta.as_i32(), self.kv_cap as c_int, self.swa_window as c_int,
                    self.n_head as c_int, self.n_kv as c_int, if self.causal { 1 } else { 0 }, stream,
                ), "df cap attn_q8");
                cuda_check(fc_gemv_q8_1(lw.wo.ptr(), lw.wo.dt(), self.attn_ctx.ptr, self.attn_ctx.as_f32(), self.attn_out.as_f32_mut(), b, embd, q_dim, stream), "df cap wo");
                cuda_check(fc_dflash2_dyn_conv_add(
                    self.attn_out.as_f32(), self.dyn_buf.as_f32(), lw.attn_conv_base.f32_ptr(), self.inp_l.as_f32_mut(),
                    b, embd, self.conv_kern as c_int, self.conv_group as c_int, 1, stream,
                ), "df cap aconv1_add");

                cuda_check(fc_rms_norm_q8_1_f32(self.inp_l.as_f32(), lw.ffn_norm.f32_ptr(), self.h_norm.as_f32_mut(), self.qx_tmp.ptr, b, embd, self.rms_eps, stream), "df cap fnorm_q8");
                cuda_check(fc_gemv_q8_1(lw.ffn_conv_proj.ptr(), lw.ffn_conv_proj.dt(), self.qx_tmp.ptr, self.h_norm.as_f32(), self.dyn_buf.as_f32_mut(), b, dyn_dim, embd, stream), "df cap fconv_p");
                if lw.ffn_gate.dt() == 8 && lw.ffn_up.dt() == 8 {
                    cuda_check(fc_dflash2_dyn_conv_q8_1(
                        self.h_norm.as_f32(), self.dyn_buf.as_f32(), lw.ffn_conv_base.f32_ptr(), self.qx_tmp.ptr,
                        b, embd, self.conv_kern as c_int, self.conv_group as c_int, 0, stream,
                    ), "df cap fconv0_q8");
                    cuda_check(fc_dense_gate_up_swiglu_q8_1(
                        lw.ffn_gate.ptr(), lw.ffn_gate.dt(), lw.ffn_up.ptr(), lw.ffn_up.dt(),
                        self.qx_tmp.ptr, self.h_conv.as_f32(), self.ffn_h.as_f32_mut(), b, n_ff, embd, stream,
                    ), "df cap ffn_gu_q8");
                } else {
                    cuda_check(fc_dflash2_dyn_conv(
                        self.h_norm.as_f32(), self.dyn_buf.as_f32(), lw.ffn_conv_base.f32_ptr(), self.h_conv.as_f32_mut(),
                        b, embd, self.conv_kern as c_int, self.conv_group as c_int, 0, stream,
                    ), "df cap fconv0");
                    cuda_check(fc_dense_gate_up_swiglu(
                        lw.ffn_gate.ptr(), lw.ffn_gate.dt(), lw.ffn_up.ptr(), lw.ffn_up.dt(),
                        self.h_conv.as_f32(), self.ffn_h.as_f32_mut(), b, n_ff, embd, stream,
                    ), "df cap ffn_gu");
                }
                cuda_check(fc_gemv(lw.ffn_down.ptr(), lw.ffn_down.dt(), self.ffn_h.as_f32(), self.ffn_out.as_f32_mut(), b, embd, n_ff, stream), "df cap ffn_d");
                cuda_check(fc_dflash2_dyn_conv_add(
                    self.ffn_out.as_f32(), self.dyn_buf.as_f32(), lw.ffn_conv_base.f32_ptr(), self.inp_l.as_f32_mut(),
                    b, embd, self.conv_kern as c_int, self.conv_group as c_int, 1, stream,
                ), "df cap fconv1_add");
            }

            let inp_pos1 = self.inp_l.as_f32().add(self.embd);
            let embd_pos1 = self.embd_out.as_f32_mut();
            cuda_check(fc_rms_norm_f32(inp_pos1, self.output_norm.f32_ptr(), embd_pos1, n_draft, embd, self.rms_eps, stream), "df cap out_norm");
            cuda_check(fc_gemv(target_lm_head_ptr, target_lm_head_dt, embd_pos1, self.logits_7.as_f32_mut(), n_draft, dv, embd, stream), "df cap lm_head");
            cuda_check(fc_gemv(self.sel_hidden.ptr(), self.sel_hidden.dt(), embd_pos1, self.sel_gate.as_f32_mut(), n_draft, self.sel_rank as c_int, embd, stream), "df cap sel_hid");
            cuda_check(fc_dflash2_select_draft_dmeta(
                self.logits_7.as_f32(), self.sel_prev.ptr(), self.sel_next.ptr(), self.sel_gate.as_f32(),
                self.d_meta.as_i32(),
                self.part_ids.as_i32_mut(), self.part_vals.as_f32_mut(),
                self.cand_ids.as_i32_mut(), self.cand_vals.as_f32_mut(),
                self.draft_out.as_i32_mut(),
                n_draft, dv, self.sel_top_k as c_int, self.sel_rank as c_int, stream,
            ), "df cap select");
            cuda_check(fc_memcpy_d2h_async(self.draft_out_host.ptr, self.draft_out.ptr, (n_draft as usize) * 8, stream), "df cap d2h");
        }
    }

    fn capture_draft_graph_for_slot(
        &mut self,
        slot: usize,
        target_lm_head_ptr: *const c_void,
        target_lm_head_dt: c_int,
        stream: *mut c_void,
    ) {
        let t0 = Instant::now();
        let mut g: *mut c_void = std::ptr::null_mut();
        unsafe {
            cuda_check(fc_set_device(self.dev), "df cap set_dev");
            cuda_check(fc_stream_sync(stream), "df cap sync");
            cuda_check(fc_stream_begin_capture(stream), "df cap beg");
            self.enqueue_draft_for_slot(slot, target_lm_head_ptr, target_lm_head_dt, stream);
            cuda_check(fc_stream_end_capture(stream, &mut g), "df cap end");
        }
        if slot == 0 {
            self.graph_draft = g;
            println!("Captured static DFlash2 Draft CUDA Graph (draft_vocab={}) in {:.2} ms", self.draft_vocab, t0.elapsed().as_secs_f64() * 1000.0);
        } else {
            self.graph_draft_slot1 = g;
            println!("Captured static DFlash2 Slot-1 Draft CUDA Graph in {:.2} ms", t0.elapsed().as_secs_f64() * 1000.0);
        }
    }

    /// Run 5-layer DFlash2 denoising on `[anchor, MASK x 7]` + shared `output.weight` + GPU selector walk -> returns 7 draft tokens!
    #[allow(dead_code)]
    pub fn draft_block(
        &mut self,
        anchor_tok: i32,
        pos_start: usize,
        target_lm_head_ptr: *const c_void,
        target_lm_head_dt: c_int,
        stream: *mut c_void,
    ) -> [i32; 7] {
        self.draft_block_with_conf(anchor_tok, pos_start, target_lm_head_ptr, target_lm_head_dt, stream).0
    }

    pub fn draft_block_with_conf(
        &mut self,
        anchor_tok: i32,
        pos_start: usize,
        target_lm_head_ptr: *const c_void,
        target_lm_head_dt: c_int,
        stream: *mut c_void,
    ) -> ([i32; 7], [f32; 7]) {
        self.draft_block_with_conf_slot(0, anchor_tok, pos_start, target_lm_head_ptr, target_lm_head_dt, stream)
    }

    /// Non-blocking launch of the captured static DFlash2 draft graph on `stream`.
    /// Returns true if launched asynchronously (caller must later call `finish_draft_block_async`),
    /// or false if no static graph is captured yet (caller falls back to synchronous draft).
    pub fn launch_draft_block_async(
        &mut self,
        slot: usize,
        anchor_tok: i32,
        pos_start: usize,
        stream: *mut c_void,
    ) -> bool {
        let cur_ctx_len = if slot == 0 { self.ctx_len } else { self.slot1_ctx_len };
        let g = if slot == 0 { self.graph_draft } else { self.graph_draft_slot1 };
        if g.is_null() {
            return false;
        }
        unsafe {
            let hp = self.blk_toks_host.ptr as *mut i32;
            *hp = anchor_tok;
            for i in 1..self.block_size { *hp.add(i) = self.mask_token_id; }
            let mp = self.meta_host.ptr as *mut i32;
            *mp.add(0) = pos_start as i32;
            *mp.add(1) = cur_ctx_len as i32;
            *mp.add(2) = anchor_tok;
            cuda_check(fc_set_device(self.dev), "df async set_dev");
            cuda_check(fc_graph_launch(g, stream), "df async launch");
        }
        true
    }

    /// Synchronize an in-flight async DFlash2 draft graph and read the 7 drafted tokens + confidences.
    pub fn finish_draft_block_async(&self, stream: *mut c_void) -> ([i32; 7], [f32; 7]) {
        unsafe {
            cuda_check(fc_stream_sync(stream), "df async sync");
            let mut res = [0i32; 7];
            let mut conf = [0.0f32; 7];
            std::ptr::copy_nonoverlapping(self.draft_out_host.ptr as *const i32, res.as_mut_ptr(), 7);
            std::ptr::copy_nonoverlapping((self.draft_out_host.ptr as *const f32).add(7), conf.as_mut_ptr(), 7);
            (res, conf)
        }
    }

    pub fn draft_block_with_conf_slot(
        &mut self,
        slot: usize,
        anchor_tok: i32,
        pos_start: usize,
        target_lm_head_ptr: *const c_void,
        target_lm_head_dt: c_int,
        stream: *mut c_void,
    ) -> ([i32; 7], [f32; 7]) {
        let cur_ctx_len = if slot == 0 { self.ctx_len } else { self.slot1_ctx_len };
        let g = if slot == 0 { self.graph_draft } else { self.graph_draft_slot1 };
        if cfg!(strix_halo) || !g.is_null() {
            unsafe {
                let hp = self.blk_toks_host.ptr as *mut i32;
                *hp = anchor_tok;
                for i in 1..self.block_size { *hp.add(i) = self.mask_token_id; }
                let mp = self.meta_host.ptr as *mut i32;
                *mp.add(0) = pos_start as i32;
                *mp.add(1) = cur_ctx_len as i32;
                *mp.add(2) = anchor_tok;
                cuda_check(fc_set_device(self.dev), "df gl set_dev");
                if g.is_null() {
                    self.enqueue_draft_for_slot(slot, target_lm_head_ptr, target_lm_head_dt, stream);
                } else {
                    cuda_check(fc_graph_launch(g, stream), "df gl launch");
                }
            }
            return self.finish_draft_block_async(stream);
        }
        let b = self.block_size as c_int; // 8
        let n_draft = (self.block_size - 1) as c_int; // 7
        let embd = self.embd as c_int;
        let n_ff = self.n_ff as c_int;
        let q_dim = (self.n_head * self.head_dim) as c_int; // 2048
        let kv_dim = (self.n_kv * self.head_dim) as c_int;  // 256
        let dyn_dim = (2 * self.conv_kern * (self.embd / self.conv_group)) as c_int; // 512

        unsafe {
            let hp = self.blk_toks_host.ptr as *mut i32;
            *hp = anchor_tok;
            for i in 1..self.block_size {
                *hp.add(i) = self.mask_token_id;
            }
            cuda_check(fc_set_device(self.dev), "df set_dev draft");
            cuda_check(fc_memcpy_h2d_async(self.blk_toks.ptr, self.blk_toks_host.ptr, self.block_size * 4, stream), "df h2d toks");
            cuda_check(fc_embed_lookup_plain(
                self.tok_embd_ptr, self.tok_embd_dtype as c_int,
                self.blk_toks.as_i32(), self.inp_l.as_f32_mut(), b, embd, stream,
            ), "df embd");

            for (il, lw) in self.layers.iter().enumerate() {
                let (k_cache_ptr, v_cache_ptr) = if slot == 0 {
                    (lw.k_cache.ptr, lw.v_cache.ptr)
                } else {
                    let s1 = &self.slot1_kv.as_ref().unwrap()[il];
                    (s1.0.ptr, s1.1.ptr)
                };
                // Attention sublayer
                cuda_check(fc_rms_norm_f32(self.inp_l.as_f32(), lw.attn_norm.f32_ptr(), self.h_norm.as_f32_mut(), b, embd, self.rms_eps, stream), "df anorm");
                cuda_check(fc_gemv(lw.attn_conv_proj.ptr(), lw.attn_conv_proj.dt(), self.h_norm.as_f32(), self.dyn_buf.as_f32_mut(), b, dyn_dim, embd, stream), "df aconv_p");
                cuda_check(fc_dflash2_dyn_conv(
                    self.h_norm.as_f32(), self.dyn_buf.as_f32(), lw.attn_conv_base.f32_ptr(), self.h_conv.as_f32_mut(),
                    b, embd, self.conv_kern as c_int, self.conv_group as c_int, 0, stream,
                ), "df aconv0");

                cuda_check(fc_quantize_q8_1(self.h_conv.as_f32(), self.qx_tmp.ptr, b, embd, stream), "df q_hc");
                cuda_check(fc_gemv_q8_1(lw.wq.ptr(), lw.wq.dt(), self.qx_tmp.ptr, self.h_conv.as_f32(), self.q_buf.as_f32_mut(), b, q_dim, embd, stream), "df wq");
                cuda_check(fc_gemv_q8_1(lw.wk.ptr(), lw.wk.dt(), self.qx_tmp.ptr, self.h_conv.as_f32(), self.k_buf.as_f32_mut(), b, kv_dim, embd, stream), "df wk");
                cuda_check(fc_gemv_q8_1(lw.wv.ptr(), lw.wv.dt(), self.qx_tmp.ptr, self.h_conv.as_f32(), self.v_buf.as_f32_mut(), b, kv_dim, embd, stream), "df wv");

                cuda_check(fc_dflash_qk_norm_rope(
                    self.q_buf.as_f32_mut(), self.k_buf.as_f32_mut(), lw.q_norm.f32_ptr(), lw.k_norm.f32_ptr(),
                    b, pos_start as c_int, self.n_head as c_int, self.n_kv as c_int, self.head_dim as c_int,
                    self.rope_base, self.rms_eps, stream,
                ), "df qk_rope");
                cuda_check(fc_dflash_gqa_attn(
                    self.q_buf.as_f32(), k_cache_ptr, v_cache_ptr,
                    self.k_buf.as_f32(), self.v_buf.as_f32(), self.attn_ctx.as_f32_mut(),
                    b, cur_ctx_len as c_int, self.kv_cap as c_int, self.swa_window as c_int,
                    self.n_head as c_int, self.n_kv as c_int, if self.causal { 1 } else { 0 }, stream,
                ), "df attn");
                cuda_check(fc_gemv(lw.wo.ptr(), lw.wo.dt(), self.attn_ctx.as_f32(), self.attn_out.as_f32_mut(), b, embd, q_dim, stream), "df wo");
                cuda_check(fc_dflash2_dyn_conv(
                    self.attn_out.as_f32(), self.dyn_buf.as_f32(), lw.attn_conv_base.f32_ptr(), self.h_conv.as_f32_mut(),
                    b, embd, self.conv_kern as c_int, self.conv_group as c_int, 1, stream,
                ), "df aconv1");
                cuda_check(fc_add_inplace_f32(self.inp_l.as_f32_mut(), self.h_conv.as_f32(), b * embd, stream), "df add1");

                // FFN sublayer
                cuda_check(fc_rms_norm_f32(self.inp_l.as_f32(), lw.ffn_norm.f32_ptr(), self.h_norm.as_f32_mut(), b, embd, self.rms_eps, stream), "df fnorm");
                cuda_check(fc_gemv(lw.ffn_conv_proj.ptr(), lw.ffn_conv_proj.dt(), self.h_norm.as_f32(), self.dyn_buf.as_f32_mut(), b, dyn_dim, embd, stream), "df fconv_p");
                cuda_check(fc_dflash2_dyn_conv(
                    self.h_norm.as_f32(), self.dyn_buf.as_f32(), lw.ffn_conv_base.f32_ptr(), self.h_conv.as_f32_mut(),
                    b, embd, self.conv_kern as c_int, self.conv_group as c_int, 0, stream,
                ), "df fconv0");
                cuda_check(fc_dense_gate_up_swiglu(
                    lw.ffn_gate.ptr(), lw.ffn_gate.dt(), lw.ffn_up.ptr(), lw.ffn_up.dt(),
                    self.h_conv.as_f32(), self.ffn_h.as_f32_mut(), b, n_ff, embd, stream,
                ), "df ffn_gu");
                cuda_check(fc_gemv(lw.ffn_down.ptr(), lw.ffn_down.dt(), self.ffn_h.as_f32(), self.ffn_out.as_f32_mut(), b, embd, n_ff, stream), "df ffn_d");
                cuda_check(fc_dflash2_dyn_conv(
                    self.ffn_out.as_f32(), self.dyn_buf.as_f32(), lw.ffn_conv_base.f32_ptr(), self.h_conv.as_f32_mut(),
                    b, embd, self.conv_kern as c_int, self.conv_group as c_int, 1, stream,
                ), "df fconv1");
                cuda_check(fc_add_inplace_f32(self.inp_l.as_f32_mut(), self.h_conv.as_f32(), b * embd, stream), "df add2");
            }

            // Output norm for positions 1..7 only!
            let inp_pos1 = self.inp_l.as_f32().add(self.embd);
            let embd_pos1 = self.embd_out.as_f32_mut();
            cuda_check(fc_rms_norm_f32(inp_pos1, self.output_norm.f32_ptr(), embd_pos1, n_draft, embd, self.rms_eps, stream), "df out_norm");

            // Shared target LM head on 7 positions (single-weight-read Q6_K tile!)
            cuda_check(fc_gemv(target_lm_head_ptr, target_lm_head_dt, embd_pos1, self.logits_7.as_f32_mut(), n_draft, self.draft_vocab as c_int, embd, stream), "df lm_head");
            // Selector hidden gate [7, 256]
            cuda_check(fc_gemv(self.sel_hidden.ptr(), self.sel_hidden.dt(), embd_pos1, self.sel_gate.as_f32_mut(), n_draft, self.sel_rank as c_int, embd, stream), "df sel_hid");
            // Exact top-16 + 7-step bigram lattice walk on GPU -> 7 int32 draft IDs!
            cuda_check(fc_dflash2_select_draft(
                self.logits_7.as_f32(), self.sel_prev.ptr(), self.sel_next.ptr(), self.sel_gate.as_f32(),
                anchor_tok,
                self.part_ids.as_i32_mut(), self.part_vals.as_f32_mut(),
                self.cand_ids.as_i32_mut(), self.cand_vals.as_f32_mut(),
                self.draft_out.as_i32_mut(),
                n_draft, self.draft_vocab as c_int, self.sel_top_k as c_int, self.sel_rank as c_int, stream,
            ), "df select");

            cuda_check(fc_memcpy_d2h_async(self.draft_out_host.ptr, self.draft_out.ptr, (n_draft as usize) * 8, stream), "df d2h draft");
            cuda_check(fc_stream_sync(stream), "df sync");
            let mut res = [0i32; 7];
            let mut conf = [0.0f32; 7];
            std::ptr::copy_nonoverlapping(self.draft_out_host.ptr as *const i32, res.as_mut_ptr(), 7);
            std::ptr::copy_nonoverlapping((self.draft_out_host.ptr as *const f32).add(7), conf.as_mut_ptr(), 7);
            (res, conf)
        }
    }
}

impl Drop for DFlash2Drafter {
    fn drop(&mut self) {
        unsafe {
            if !self.graph_draft.is_null() || !self.graph_draft_slot1.is_null() {
                let _ = fc_set_device(self.dev);
                if !self.graph_draft.is_null() { let _ = fc_graph_exec_destroy(self.graph_draft); }
                if !self.graph_draft_slot1.is_null() { let _ = fc_graph_exec_destroy(self.graph_draft_slot1); }
            }
        }
    }
}

// On Strix the draft block lives in separate buffers. Only the
// accepted prefix is injected. A two-row verifier can therefore use
// the last few context positions even when the draft has eight rows.
pub const SINGLE_VERIFY_ROOM: usize = if cfg!(strix_halo) { 2 } else { 8 };

/// Confidence-gated adaptive verify block size M in {2..=8} maximizing E[accepted_tokens(M)] / T(M).
/// T(M) = measured Strix Halo (gfx1151) draft + verify_M round latency (ms) at draft_vocab=65536.
pub fn default_verify_t_ms() -> [f64; 9] {
    #[cfg(feature = "hybrid_runtime")]
    {
        [0.0, 0.0, 12.0, 12.7, 13.6, 14.4, 15.2, 16.0, 16.8]
    }
    #[cfg(not(feature = "hybrid_runtime"))]
    {
        [0.0, 0.0, 24.1, 26.1, 28.1, 29.7, 31.4, 33.1, 34.7]
    }
}

pub fn choose_verify_m_with_table(
    mode: &str,
    gamma: f32,
    confs: &[f32; 7],
    rem: usize,
    t_ms_table: &[f64; 9],
) -> usize {
    if mode != "auto" {
        return mode.parse::<usize>().unwrap_or(8).clamp(2, 8);
    }
    let mut surv = [0.0f64; 8];
    surv[0] = 1.0;
    let g = gamma as f64;
    for k in 1..8 {
        let pk = (confs[k - 1].clamp(0.0, 1.0) as f64).powf(g);
        surv[k] = surv[k - 1] * pk;
    }
    let mut best_m = 2usize;
    let mut best_rate = -1.0f64;
    let mut e_acc = surv[0];
    let mut prev_k = 1usize;
    for mc in 2..=8usize {
        let cap = mc.min(rem.max(1));
        while prev_k < cap {
            e_acc += surv[prev_k];
            prev_k += 1;
        }
        let t_ms = t_ms_table[mc].max(0.5);
        let rate = e_acc / t_ms;
        if rate > best_rate {
            best_rate = rate;
            best_m = mc;
        }
    }
    best_m
}

pub fn choose_verify_m(mode: &str, gamma: f32, confs: &[f32; 7], rem: usize) -> usize {
    choose_verify_m_with_table(mode, gamma, confs, rem, &default_verify_t_ms())
}

/// Only rows through the first stop inside the response budget can
/// advance the target, drafter and reusable prefix.
pub fn committed_prefix(tokens: &[i32], remaining: usize, stops: &[i32]) -> usize {
    let budget = remaining.min(tokens.len());
    tokens[..budget]
        .iter()
        .position(|t| stops.contains(t))
        .map_or(budget, |i| i + 1)
}

/// Lossless suffix/copy drafter over prompt + generated token history (0 GPU time!).
/// Scans backwards over the last 16K tokens for the longest suffix match (>= 5 tokens)
/// that has at least 2 continuation tokens, preferring the most recent longest match.
/// Returns `Some((drafts, confs, k))` where `k` is the number of valid continuation tokens (2..=7).
pub fn copy_draft_suffix(history: &[i32], max_draft: usize) -> Option<([i32; 7], [f32; 7], usize)> {
    const MIN_MATCH: usize = 5;
    const MAX_MATCH: usize = 12;
    const MAX_WINDOW: usize = 16384;

    let n = history.len();
    let max_k = max_draft.min(7);
    if n < MIN_MATCH + 2 || max_k < 2 {
        return None;
    }

    let last0 = history[n - 1];
    let last1 = history[n - 2];
    let win_start = n.saturating_sub(MAX_WINDOW);
    // Candidate match end index `end_pos` (exclusive) must satisfy:
    //   end_pos >= MIN_MATCH  and  end_pos + 2 <= n  (at least 2 continuation tokens before current tail)
    let mut best_len = 0usize;
    let mut best_end = 0usize;

    let mut end_pos = n - 2;
    while end_pos >= win_start + MIN_MATCH {
        if history[end_pos - 1] == last0 && history[end_pos - 2] == last1 {
            let max_check = MAX_MATCH.min(end_pos - win_start).min(n - 2);
            let mut mlen = 2usize;
            while mlen < max_check && history[end_pos - 1 - mlen] == history[n - 1 - mlen] {
                mlen += 1;
            }
            if mlen >= MIN_MATCH && mlen > best_len {
                best_len = mlen;
                best_end = end_pos;
                if best_len == MAX_MATCH {
                    break;
                }
            }
        }
        end_pos -= 1;
    }

    if best_len < MIN_MATCH {
        return None;
    }
    let avail = (n - best_end).min(max_k);
    if avail < 2 {
        return None;
    }
    let mut drafts = [0i32; 7];
    let mut confs = [0.0f32; 7];
    for i in 0..avail {
        drafts[i] = history[best_end + i];
        confs[i] = 0.96;
    }
    Some((drafts, confs, avail))
}

/// Result of a lossless suffix/copy draft lookup over the full token history.
#[derive(Clone, Debug)]
pub struct CopyDraft {
    pub drafts: Vec<i32>,       // 2..=15 draft tokens
    pub confs: Vec<f32>,        // per-token confidence derived from measured acceptance EMA + match length
    pub k: usize,               // number of draft tokens (drafts.len())
    pub match_len: usize,       // matching history tokens (5..=24)
    pub widened_m16: bool,      // true when widened to 15 drafts (M=16) after a full copy accept
}

impl CopyDraft {
    /// Copy proposals may end before a fixed verify width, particularly
    /// near a request's token limit. Never verify padding as a proposal.
    pub fn verify_width(&self, mode: &str, gamma: f32, rem: usize, times: &[f64; 9]) -> usize {
        let k = self.k.min(7);
        let mut conf = [0.0; 7];
        conf[..k].copy_from_slice(&self.confs[..k]);
        let cap = rem.min(k + 1);
        debug_assert!(cap >= 2);
        choose_verify_m_with_table(mode, gamma, &conf, cap, times).min(cap)
    }
}

/// Full-context O(1) bigram suffix drafter with measured acceptance calibration
/// and dynamic M=16 widening after full copy accepts (0 ms GPU time, 100% lossless).
pub struct CopyDrafter {
    tokens: Vec<i32>,
    #[cfg(strix_halo)]
    prompt_len: usize,
    /// Maps bigram `(tok[i-1], tok[i])` -> up to last 16 end positions (`i + 1`) across full 256K history.
    index: std::collections::HashMap<u64, Vec<u32>>,
    /// Smoothed empirical per-token acceptance rate across recent copy rounds.
    accept_ema: f32,
    /// True if the immediately preceding copy round accepted all drafted tokens.
    prev_full_accept: bool,
    /// Number of copy rounds recorded so far.
    rounds: u64,
}

impl CopyDrafter {
    const MIN_MATCH: usize = 5;
    const MAX_MATCH: usize = 24;
    const MAX_POS_PER_BIGRAM: usize = 16;

    #[inline]
    fn bigram_key(a: i32, b: i32) -> u64 {
        ((a as u32 as u64) << 32) | (b as u32 as u64)
    }

    pub fn new(initial: &[i32]) -> Self {
        let mut d = Self {
            tokens: Vec::with_capacity(initial.len() + 1024),
            #[cfg(strix_halo)]
            prompt_len: initial.len(),
            index: std::collections::HashMap::with_capacity(initial.len().min(65536)),
            accept_ema: 0.86,
            prev_full_accept: false,
            rounds: 0,
        };
        d.push_slice(initial);
        d
    }

    pub fn push_slice(&mut self, toks: &[i32]) {
        for &t in toks {
            self.tokens.push(t);
            let n = self.tokens.len();
            if n >= 2 {
                let key = Self::bigram_key(self.tokens[n - 2], t);
                let bucket = self.index.entry(key).or_default();
                if bucket.len() >= Self::MAX_POS_PER_BIGRAM {
                    bucket.remove(0);
                }
                bucket.push(n as u32);
            }
        }
    }

    pub fn accept_ema(&self) -> f32 {
        self.accept_ema
    }

    /// Update empirical acceptance EMA and full-accept streak after verifying a copy draft.
    /// `drafted` = `m_use - 1` tokens drafted; `accepted_drafts` = `n_commit - 1` drafts accepted.
    pub fn record_outcome(&mut self, drafted: usize, accepted_drafts: usize) {
        if drafted == 0 {
            self.prev_full_accept = false;
            return;
        }
        let obs = (accepted_drafts as f32 / drafted as f32).clamp(0.05, 0.99);
        let alpha = if self.rounds < 4 { 0.35 } else { 0.22 };
        self.accept_ema = (1.0 - alpha) * self.accept_ema + alpha * obs;
        self.prev_full_accept = drafted >= 4 && accepted_drafts >= drafted;
        self.rounds += 1;
    }

    /// Reset full-accept streak when a non-copy (DFlash2) round runs.
    pub fn note_dflash_round(&mut self) {
        self.prev_full_accept = false;
    }

    /// During an edit, a changed token can break the exact suffix match even
    /// when the surrounding prompt is a good predictor. Only use committed
    /// tokens as evidence. The target still verifies every proposed token.
    #[cfg(strix_halo)]
    fn aligned_prompt(&self, rem: usize, allow_m16: bool) -> Option<CopyDraft> {
        let n = self.tokens.len();
        let width = (n - self.prompt_len).min(24);
        if width < 12 || rem < 3 {
            return None;
        }
        let prompt = &self.tokens[..self.prompt_len];
        let tail = &self.tokens[n - width..];
        let mut best = 0;
        let mut end = 0;
        // Six bigrams at most. The index bounds each bucket to 16 positions,
        // so work per round is independent of the prompt length.
        'search: for back in (0..width - 1).step_by(4) {
            let key = Self::bigram_key(self.tokens[n - back - 2], self.tokens[n - back - 1]);
            let Some(bucket) = self.index.get(&key) else {
                continue;
            };
            for &pos in bucket.iter().rev() {
                let at = pos as usize + back;
                if at == end || at < width || at + 2 > prompt.len() {
                    continue;
                }
                let score = prompt[at - width..at]
                    .iter()
                    .zip(tail)
                    .filter(|(a, b)| a == b)
                    .count();
                if score > best {
                    best = score;
                    end = at;
                    if score == width {
                        break 'search;
                    }
                }
            }
        }
        if 100 * best < 85 * width {
            return None;
        }
        let available = (rem - 1).min(prompt.len() - end);
        // Pay for the wider verifier only when the previous copy was
        // fully accepted and the alignment covers more than a short anchor.
        let widened_m16 = allow_m16 && self.prev_full_accept && best >= 12 && available >= 15;
        let k = if widened_m16 { 15 } else { 7.min(available) };
        let mut drafts = prompt[end..end + k].to_vec();
        // Reuse a one-token replacement only after observing it at least
        // twice in the aligned output with no conflicting examples.
        if best < width {
            let span = 48.min(end).min(n - self.prompt_len);
            let aligned = prompt[end - span..end].iter().zip(&self.tokens[n - span..]);
            for token in &mut drafts {
                let mut examples = aligned
                    .clone()
                    .filter_map(|(&from, &to)| (from == *token).then_some(to));
                if let (Some(a), Some(b)) = (examples.next(), examples.next()) {
                    if a == b && a != *token && examples.all(|v| v == a) {
                        *token = a;
                    }
                }
            }
        }
        Some(CopyDraft {
            drafts,
            confs: vec![0.97; k],
            k,
            match_len: best,
            widened_m16,
        })
    }

    /// Look up the longest recent suffix match across the ENTIRE context (no 16K cutoff).
    /// - `rem`: remaining tokens allowed by `max_tokens` (so max drafts <= `rem - 1`).
    /// - `allow_m16`: true when the engine supports graphed M=16 verify (all-hot single GPU).
    pub fn draft(&self, rem: usize, allow_m16: bool) -> Option<CopyDraft> {
        let n = self.tokens.len();
        if n < Self::MIN_MATCH + 2 || rem < 3 {
            return None;
        }
        #[cfg(strix_halo)]
        if let Some(draft) = self.aligned_prompt(rem, allow_m16) {
            return Some(draft);
        }
        // If empirical acceptance on this prompt collapsed (e.g., boilerplate false positives),
        // require a longer 7-token anchor before firing.
        let min_match = if self.rounds >= 3 && self.accept_ema < 0.45 {
            7
        } else {
            Self::MIN_MATCH
        };

        let key = Self::bigram_key(self.tokens[n - 2], self.tokens[n - 1]);
        let candidates = self.index.get(&key)?;

        let mut best_len = 0usize;
        let mut best_end = 0usize;
        // Scan candidates newest -> oldest so ties prefer the most recent occurrence.
        for &end_u32 in candidates.iter().rev() {
            let end_pos = end_u32 as usize;
            // Must have >= min_match prefix and >= 2 continuation tokens before current tail `n`.
            if end_pos < min_match || end_pos + 2 > n {
                continue;
            }
            let max_check = Self::MAX_MATCH.min(end_pos).min(n - 2);
            let mut mlen = 2usize;
            while mlen < max_check
                && self.tokens[end_pos - 1 - mlen] == self.tokens[n - 1 - mlen]
            {
                mlen += 1;
            }
            let better_len = mlen > best_len;
            let better_span = mlen == best_len && allow_m16 && self.prev_full_accept
                && (n - end_pos) >= 15 && (n - best_end) < 15;
            if mlen >= min_match && (better_len || better_span) {
                best_len = mlen;
                best_end = end_pos;
                if best_len == Self::MAX_MATCH {
                    break;
                }
            }
        }

        if best_len < min_match {
            return None;
        }
        let avail_full = n - best_end;
        if avail_full < 2 {
            return None;
        }

        // Dynamic M=16 widening: only after a fully accepted copy round when 15+ continuation
        // tokens exist and engine supports graphed M=16 verify!
        let widened_m16 = allow_m16 && self.prev_full_accept && avail_full >= 15 && rem >= 16;
        #[cfg(strix_halo)]
        let widened_m16 = widened_m16 && best_len >= 12 && best_end + 15 <= self.prompt_len;
        let max_k = if widened_m16 { 15 } else { (rem - 1).min(7) };
        let k = avail_full.min(max_k);
        if k < 2 {
            return None;
        }

        // Match-length-aware confidence calibrated by measured acceptance EMA (replaces fixed 0.96).
        let len_factor = if best_len >= 9 || self.prev_full_accept {
            1.04
        } else if best_len >= 7 {
            0.97
        } else {
            0.86
        };
        let base_p = (self.accept_ema * len_factor).clamp(0.30, 0.98);
        let mut drafts = Vec::with_capacity(k);
        let mut confs = Vec::with_capacity(k);
        for i in 0..k {
            drafts.push(self.tokens[best_end + i]);
            let decay = if self.prev_full_accept { 0.995f32 } else { 0.975f32 };
            confs.push((base_p * decay.powi(i as i32)).clamp(0.25, 0.98));
        }

        Some(CopyDraft {
            drafts,
            confs,
            k,
            match_len: best_len,
            widened_m16,
        })
    }
}

#[cfg(test)]
mod copy_draft_tests {
    use super::copy_draft_suffix;

    #[test]
    fn commit_limits_apply_together() {
        let stops = [7, 9];
        for len in 1..=16 {
            for budget in 1..=16 {
                for pos in 0..=len {
                    let mut tokens = vec![0; len];
                    if pos < len {
                        tokens[pos] = stops[pos % 2];
                    }
                    assert_eq!(
                        super::committed_prefix(&tokens, budget, &stops),
                        len.min(budget).min(pos + 1)
                    );
                }
            }
        }
    }

    #[test]
    fn test_copy_draft_suffix_longest_and_recent() {
        // Older match of len 5 -> [100, 101, 102]; newer match of len 6 -> [200, 201, 202, 203]
        let mut h = vec![1, 2, 3, 4, 5, 100, 101, 102, 99, 0, 1, 2, 3, 4, 5, 200, 201, 202, 203, 77];
        // Current suffix matches [0, 1, 2, 3, 4, 5] (len 6)
        h.extend_from_slice(&[0, 1, 2, 3, 4, 5]);
        let (d, c, k) = copy_draft_suffix(&h, 7).expect("should match len 6");
        assert_eq!(k, 7); // copies [200, 201, 202, 203, 77, 0, 1]
        assert_eq!(&d[..4], &[200, 201, 202, 203]);
        assert!(c[0] > 0.9);

        // Short history (< MIN_MATCH) returns None
        let short = vec![1, 2, 3, 4, 9, 1, 2, 3, 4];
        assert!(copy_draft_suffix(&short, 7).is_none());
    }

    #[cfg(strix_halo)]
    #[test]
    fn prompt_alignment_uses_only_consistent_committed_edits() {
        let mut prompt: Vec<i32> = (100..132).collect();
        for i in [3, 13, 23, 28] {
            prompt[i] = 9;
        }
        let mut history = super::CopyDrafter::new(&prompt);
        assert!(history.aligned_prompt(64, false).is_none());
        let mut edited = prompt[..24].to_vec();
        for i in [3, 13, 23] {
            edited[i] = 42;
        }
        history.push_slice(&edited);
        let copy = history.draft(64, false).unwrap();
        assert_eq!(copy.drafts, [124, 125, 126, 127, 42, 129, 130]);
        assert_eq!(history.draft(3, false).unwrap().drafts, [124, 125]);
        assert!(history.draft(2, false).is_none());
        assert_eq!(history.draft(64, true).unwrap().drafts, copy.drafts);

        let mut conflict = super::CopyDrafter::new(&prompt);
        edited[13] = 71;
        conflict.push_slice(&edited);
        assert_eq!(conflict.aligned_prompt(64, false).unwrap().drafts[4], 9);
        conflict.push_slice(&[44, 45, 46, 47]);
        assert!(conflict.aligned_prompt(64, false).is_none());
    }

    #[cfg(strix_halo)]
    #[test]
    fn wide_copy_needs_a_committed_anchor_and_a_full_prompt_span() {
        let mut prompt: Vec<i32> = (100..144).collect();
        for i in [3, 13, 23, 28, 36] {
            prompt[i] = 9;
        }
        let mut history = super::CopyDrafter::new(&prompt);
        let mut edited = prompt[..24].to_vec();
        for i in [3, 13, 23] {
            edited[i] = 42;
        }
        history.push_slice(&edited);
        assert_eq!(history.draft(64, true).unwrap().k, 7);
        history.record_outcome(7, 7);
        assert_eq!(history.draft(15, true).unwrap().k, 7);
        assert_eq!(history.draft(64, false).unwrap().k, 7);
        let wide = history.draft(16, true).unwrap();
        assert!(wide.widened_m16);
        assert_eq!(wide.k, 15);
        assert_eq!(wide.drafts[4], 42);
        assert_eq!(wide.drafts[12], 42);
        history.note_dflash_round();
        assert_eq!(history.draft(64, true).unwrap().k, 7);
        history.push_slice(&wide.drafts[..7]);
        history.record_outcome(7, 7);
        // Only 13 more tokens are left in the prompt.
        assert_eq!(history.draft(64, true).unwrap().k, 7);
    }

    #[test]
    fn short_copy_never_verifies_zero_padding() {
        let times = super::default_verify_t_ms();
        let history = [14, 12, 14, 12, 14, 12, 14, 12];
        let copy = super::CopyDrafter::new(&history).draft(80, false).unwrap();
        assert_eq!(copy.k, 2);
        assert_eq!(copy.verify_width("8", 1.15, 80, &times), 3);
        assert_eq!(copy.verify_width("2", 1.15, 80, &times), 2);
        assert!(copy.verify_width("auto", 1.15, 80, &times) <= 3);
        assert_eq!(copy.verify_width("8", 1.15, 2, &times), 2);
    }

    #[test]
    fn test_copy_drafter_full_context_ema_and_m16_widening() {
        use super::CopyDrafter;
        // Build a 24,000-token history where the matching file snippet sits at offset 100
        // (well past the legacy 16,384-token window!).
        let mut hist = Vec::with_capacity(24_100);
        for i in 0..100 {
            hist.push(5000 + i);
        }
        let anchor = [901, 902, 903, 904, 905, 906];
        let cont: Vec<i32> = (7000..7020).collect();
        hist.extend_from_slice(&anchor);
        hist.extend_from_slice(&cont);
        for i in 0..23_900 {
            hist.push(10_000 + (i % 4000));
        }
        hist.extend_from_slice(&anchor);

        let mut cd = CopyDrafter::new(&hist);
        // 1. Finds match >23K tokens back (capped at k=7 before full-accept streak)
        let d1 = cd.draft(64, true).expect("must match beyond 16K window");
        assert_eq!(d1.k, 7);
        assert!(!d1.widened_m16);
        assert_eq!(&d1.drafts[..7], &cont[..7]);

        // 2. After a full accept of cont[..7], pushing cont[..7] widens seamlessly to k=15 (M=16) for cont[7..20]!
        cd.record_outcome(7, 7);
        cd.push_slice(&cont[..7]);
        let d2 = cd.draft(64, true).expect("must widen after full accept");
        assert!(d2.widened_m16);
        assert_eq!(d2.k, 15);
        assert_eq!(&d2.drafts[..13], &cont[7..20]);

        // 3. Repeated boilerplate misses lower accept_ema and tighten anchor threshold
        for _ in 0..5 {
            cd.record_outcome(6, 0);
        }
        assert!(cd.accept_ema() < 0.45);
        assert!(!cd.prev_full_accept);
    }

}

#[cfg(all(test, strix_halo))]
#[path = "strix_coverage.rs"]
mod coverage;

#[cfg(test)]
mod draft_layout_tests {
    use super::needs_draft_rows;

    #[test]
    fn draft_block_matches_the_fixed_host_output() {
        assert!(super::check_draft_block(8).is_ok());
        for block in [0, 1, 7, 9, usize::MAX] {
            assert!(super::check_draft_block(block).is_err());
        }
    }

    #[cfg(strix_halo)]
    #[test]
    fn selector_fits_the_captured_kernel_and_verify_buffers() {
        use super::check_strix_selector as check;
        assert!(check(8, 16, 256, 8, 248320, 0).is_ok());
        assert!(check(8, 16, 256, 512, 248320, 98304).is_ok());
        for (block, k, rank, batch, vocab, shortlist) in [
            (8, 32, 256, 8, 32, 16),
            (8, 16, 128, 8, 32, 16),
            (8, 16, 256, 7, 32, 16),
            (8, 16, 256, 8, 15, 16),
            (8, 16, 256, 8, 32, 15),
        ] {
            assert!(check(block, k, rank, batch, vocab, shortlist).is_err());
        }
    }

    #[test]
    fn retained_rows_cover_every_slot_at_each_checkpoint() {
        for capacity in [7_usize, 32, 2112] {
            for batch in [1, 13, 256, 512, 2048, 2112, 4096] {
                let mut all = vec![None; capacity];
                let mut kept = all.clone();
                let mut pos = 0;
                for end in [3, 14, 2112, 4224, 8511, 15487] {
                    while pos < end {
                        let next = (pos + batch).min(end);
                        for i in pos..next {
                            all[i % capacity] = Some(i);
                        }
                        if needs_draft_rows(end - next, capacity) {
                            let first = pos.max(next.saturating_sub(capacity));
                            for i in first..next {
                                kept[i % capacity] = Some(i);
                            }
                        }
                        pos = next;
                    }
                    assert_eq!(kept, all, "capacity={capacity}, batch={batch}, end={end}");
                }
            }
        }
    }
}

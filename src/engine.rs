use crate::ffi::*;
use crate::gguf::{GgufModel, Qwen4HParams};
use crate::ple;
use crate::weights::{LayerWeights, MixerWeights, ModelWeights};
use anyhow::Result;
use std::os::raw::{c_int, c_void};
use std::sync::Arc;

#[cfg(strix_halo)]
mod strix;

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
    // QSA sparse attention scratch (allocated only when stage has QSA FullAttn layers)
    qsa_qk_raw: Option<DevBuf>,
    qsa_q_bf16: Option<DevBuf>,
    qsa_scores: Option<DevBuf>,
    qsa_selected: Option<DevBuf>,
    qsa_score_stride: usize,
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
    mrope_tyx: DevBuf,
    logits: Option<DevBuf>,
    argmax_out: Option<DevBuf>,
}

impl StageScratch {
    fn new(dev: c_int, hp: &Qwen4HParams, max_ctx: usize, max_batch: usize, is_stage1: bool, alloc_qsa: bool) -> Self {
        cuda_check(unsafe { fc_set_device(dev) }, "set_device");
        let mut stream: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_stream_create(&mut stream) }, "fc_stream_create");
        let f = |n: usize| DevBuf::alloc(dev, n * 4);
        let m = max_batch;
        let qsa_score_stride = (max_ctx / 4).max(1);
        // The API allocates 16 rows. Repack them for up to 128 short
        // queries or 40 long ones plus 12 partitions of score/ID pairs.
        // At 1M context this takes 41.875 MiB per stage with a full batch.
        #[cfg(strix_halo)]
        let qsa_score_stride = {
            let keys = qsa_score_stride;
            let tiles = m.div_ceil(16).clamp(1, 8);
            let compact = (keys * tiles).min(262_144);
            let long = if keys > 65_536 {
                let pitch = keys.min(262_144).next_multiple_of(64) + 12 * 1024;
                (m.min(40) * pitch).div_ceil(16)
            } else {
                0
            };
            keys.max(compact).max(long)
        };
        let hc_dim = hp.hc * hp.n_embd;
        let qkv_dim = (2 * hp.ssm_n_group + hp.ssm_dt_rank) * hp.ssm_d_state;
        let d_inner = hp.ssm_d_inner;
        let total_qkvz = qkv_dim + d_inner;
        let n_v = hp.ssm_dt_rank;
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
            qkv_z: f(m * total_qkvz),
            qkv_conv: f(m * qkv_dim),
            ba: f(m * 2 * n_v),
            beta: f(m * n_v),
            gdn_gate: f(m * n_v),
            gdn_out: f(m * d_inner),
            gdn_normed: f(m * d_inner),
            q_full: f(m * hp.n_head * 2 * hp.head_dim),
            k_tmp: f(m * hp.n_head_kv * hp.head_dim),
            v_tmp: f(m * hp.n_head_kv * hp.head_dim),
            q_rot: f(m * hp.n_head * hp.head_dim),
            attn_gate: f(m * hp.n_head * hp.head_dim),
            attn_gated: f(m * hp.n_head * hp.head_dim),
            qsa_qk_raw: if alloc_qsa { Some(f(m * (hp.indexer_n_head + 1) * hp.indexer_head_dim)) } else { None },
            qsa_q_bf16: if alloc_qsa { Some(DevBuf::alloc(dev, m * hp.indexer_n_head * hp.indexer_head_dim * 2)) } else { None },
            qsa_scores: if alloc_qsa { Some(f(16 * qsa_score_stride)) } else { None },
            qsa_selected: if alloc_qsa { Some(DevBuf::alloc(dev, m * hp.qsa_top_k_blocks().max(1) * 4)) } else { None },
            qsa_score_stride,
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
            d_pos: f(2),
            mrope_tyx: f(m * 3),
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
        k_cache: DevBuf,                // [vram_ctx, 2, 256] f16 (512 B/row) or Q8_0 (272 B/row) in VRAM
        v_cache: DevBuf,                // [vram_ctx, 2, 256] f16 (512 B/row) or Q8_0 (272 B/row) in VRAM
        k_spill: Option<DevBuf>,        // [max_ctx - vram_ctx, 2, 256] zero-copy Host RAM Tier-1 spill
        v_spill: Option<DevBuf>,        // [max_ctx - vram_ctx, 2, 256] zero-copy Host RAM Tier-1 spill
        kv_q8: bool,
        idx_k_cache: Option<DevBuf>,    // [max_ctx / 4, 128] bf16 pooled indexer keys (stays in VRAM)
        idx_k_raw_ring: Option<DevBuf>, // [2, 32, 128] f32 rollback-safe raw K ring (slot 0 + slot 1)
        idx_pos_ring: Option<DevBuf>,   // [2, 32, 3] i32 rollback-safe IMRoPE pos ring (slot 0 + slot 1)
    },
}


pub const MAX_VERIFY_M: usize = 16;

#[cfg(feature = "hybrid_runtime")]
struct HybridVerifyGraphSet {
    start_s0: *mut c_void,
    step_s0: Vec<[*mut c_void; 2]>,
    end_s0: [*mut c_void; 2],
    start_s1: *mut c_void,
    step_s1: Vec<[*mut c_void; 2]>,
    tail_s1: [*mut c_void; 2],
}

#[cfg(feature = "hybrid_runtime")]
impl Drop for HybridVerifyGraphSet {
    fn drop(&mut self) {
        unsafe {
            let destroy = |g: *mut c_void| {
                if !g.is_null() {
                    let _ = fc_graph_exec_destroy(g);
                }
            };
            destroy(self.start_s0);
            for pair in &self.step_s0 {
                destroy(pair[0]);
                destroy(pair[1]);
            }
            destroy(self.end_s0[0]);
            destroy(self.end_s0[1]);
            destroy(self.start_s1);
            for pair in &self.step_s1 {
                destroy(pair[0]);
                destroy(pair[1]);
            }
            destroy(self.tail_s1[0]);
            destroy(self.tail_s1[1]);
        }
    }
}

pub struct VerifyRollbackBufs {
    #[cfg(strix_halo)]
    recovery: Option<strix::Recovery>,
    gdn_snap_s0: DevBuf,
    gdn_snap_s1: DevBuf,
    spec_ssm_ptrs: Vec<Option<*mut f32>>,
    conv_snaps: Vec<Option<DevBuf>>,     // per layer [8192, 3]
    saved_qkv_raw: Vec<Option<DevBuf>>,  // per layer [MAX_VERIFY_M, 8192]
    saved_qkv_conv: Vec<Option<DevBuf>>, // per layer [MAX_VERIFY_M, 8192]
    saved_gate: Vec<Option<DevBuf>>,     // per layer [MAX_VERIFY_M, 32]
    saved_beta: Vec<Option<DevBuf>>,     // per layer [MAX_VERIFY_M, 32]
    ple_snap: Option<DevBuf>,            // [8192, 9]
    ple_saved_normed: Option<DevBuf>,    // [MAX_VERIFY_M, 8192]
    verify_logits: DevBuf,               // [MAX_VERIFY_M, n_vocab] on stage1
    verify_argmax: DevBuf,               // [MAX_VERIFY_M] i32 on stage1
    verify_argmax_host: PinnedHostBuf,   // [MAX_VERIFY_M] i32
    pub target_features: DevBuf,         // [max_batch, 5 * embd] on stage1
    tap_layers: Vec<usize>,
    #[cfg(strix_halo)]
    wide_generation: [u64; 2],
    graphs_s0: [*mut c_void; MAX_VERIFY_M + 1],
    graphs_s1: [*mut c_void; MAX_VERIFY_M + 1],
    #[cfg(feature = "hybrid_runtime")]
    hyb_graphs: Vec<Option<HybridVerifyGraphSet>>, // len 9 (indices 2..=8)
}

impl VerifyRollbackBufs {
    // The native single-user replay reconstructs even a fully accepted
    // block. A null output suppresses writing a throwaway SSM snapshot.
    // C2 uses its separate two-slot rollback and always keeps snapshots.
    fn single_spec_state(&self, layer: usize) -> *mut f32 {
        #[cfg(strix_halo)]
        if self.recovery.is_some() {
            return std::ptr::null_mut();
        }
        self.spec_ssm_ptrs[layer].unwrap()
    }
}

impl Drop for VerifyRollbackBufs {
    fn drop(&mut self) {
        unsafe {
            for g in self.graphs_s0.iter().chain(self.graphs_s1.iter()) {
                if !g.is_null() {
                    let _ = fc_graph_exec_destroy(*g);
                }
            }
        }
    }
}

pub struct EnginePrefixState {
    pub tokens: Vec<i32>,
    pub cache_keys: Vec<u64>,
    pub rope_delta: i32,
    pub has_multimodal: bool,
    pub gdn_pool_s0: Vec<u8>,
    pub gdn_pool_s1: Vec<u8>,
    pub gdn_convs: Vec<(usize, Vec<u8>)>,
    pub ple_conv: Option<Vec<u8>>,
    pub attn_kv: Vec<(usize, Vec<u8>, Vec<u8>)>,
    pub attn_qsa: Vec<(usize, Vec<u8>, Vec<u8>, Vec<u8>)>,
}

impl EnginePrefixState {
    pub fn byte_size(&self) -> usize {
        self.tokens.len() * 4
            + self.cache_keys.len() * 8
            + self.gdn_pool_s0.len()
            + self.gdn_pool_s1.len()
            + self.gdn_convs.iter().map(|(_, v)| v.len()).sum::<usize>()
            + self.ple_conv.as_ref().map_or(0, |v| v.len())
            + self.attn_kv.iter().map(|(_, k, v)| k.len() + v.len()).sum::<usize>()
            + self.attn_qsa.iter().map(|(_, k, r, p)| k.len() + r.len() + p.len()).sum::<usize>()
    }
}

struct C2SlotState {
    gdn_pool_s0: DevBuf,
    gdn_pool_s1: DevBuf,
    conv_states: Vec<Option<DevBuf>>,
    ssm_ptrs: Vec<Option<*mut f32>>,
    ple_conv_state: Option<DevBuf>,
    ple_snap: Option<DevBuf>,
    pos: usize,
    history_tokens: Vec<i32>,
}

#[derive(Clone, Copy)]
struct C2Split {
    m0: c_int,
    m1: c_int,
    pos1: c_int,
    kv_half_bytes: usize,
    idx_k_half_bytes: usize,
    s1_conv_state: *mut f32,
    s1_ssm_ptr: *mut f32,
    s1_ple_conv_state: *mut f32,
}

pub const TOPK_BLOCKS: usize = 32;
pub const TOPK_PER_BLK: usize = 16;
pub const TOPK_CANDIDATES: usize = TOPK_BLOCKS * TOPK_PER_BLK; // 512

pub struct Qwen4Engine {
    pub gguf: Arc<GgufModel>,
    pub hp: Qwen4HParams,
    pub weights: ModelWeights,
    s0: StageScratch,
    s1: StageScratch,
    gdn_pool_s0: DevBuf,
    gdn_pool_s1: DevBuf,
    layer_states: Vec<LayerState>,
    ple_conv_state: Option<DevBuf>,
    hop_buf: PinnedHostBuf,
    hop_ev: *mut c_void,
    ple_host_buf: PinnedHostBuf,
    tok_host_buf: PinnedHostBuf,
    pos_host_buf: PinnedHostBuf,
    next_tok_host_buf: PinnedHostBuf,
    topk_vals_dev: DevBuf,
    topk_ids_dev: DevBuf,
    topk_vals_host: PinnedHostBuf,
    topk_ids_host: PinnedHostBuf,
    graph_s0: *mut c_void,
    graph_s1: *mut c_void,
    pub use_graphs: bool,
    pub history_tokens: Vec<i32>,
    pub cache_keys: Vec<u64>,
    pub pos: usize,
    pub rope_delta: i32,
    pub has_multimodal: bool,
    pub max_ctx: usize,
    pub vram_ctx: usize,
    pub kv_q8: bool,
    pub verify: Option<VerifyRollbackBufs>,
    c2_slot: Option<C2SlotState>,
    #[cfg(feature = "hybrid_runtime")]
    pub hybrid: Option<crate::hybrid::HybridBridge>,
}

impl Drop for Qwen4Engine {
    fn drop(&mut self) {
        unsafe {
            let _ = fc_set_device(self.s0.dev);
            let _ = fc_stream_sync(self.s0.stream);
            let _ = fc_set_l2_persist(self.s0.dev, self.s0.stream, std::ptr::null_mut(), 0);
            let _ = fc_kv_spill_register(self.s0.dev, std::ptr::null(), std::ptr::null(), 0, 0);
            let _ = fc_set_device(self.s1.dev);
            let _ = fc_stream_sync(self.s1.stream);
            let _ = fc_set_l2_persist(self.s1.dev, self.s1.stream, std::ptr::null_mut(), 0);
            if self.s1.dev != self.s0.dev {
                let _ = fc_kv_spill_register(self.s1.dev, std::ptr::null(), std::ptr::null(), 0, 0);
            }
            #[cfg(feature = "hybrid_runtime")]
            {
                let _ = crate::hybrid::fhc_sync();
            }
            if !self.graph_s0.is_null() { let _ = fc_graph_exec_destroy(self.graph_s0); }
            if !self.graph_s1.is_null() { let _ = fc_graph_exec_destroy(self.graph_s1); }
            if !self.hop_ev.is_null() { let _ = fc_event_destroy(self.hop_ev); }
        }
    }
}

#[derive(Clone, Copy)]
struct GdnVerifyRec {
    qkv_z: *mut f32,
    qkv_conv: *mut f32,
    gdn_gate: *mut f32,
    beta: *mut f32,
    spec_ssm_out: *mut f32,
    spec_conv_out: *mut f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LayerEnd {
    Full,
    StateOnly,
    #[cfg(feature = "hybrid_runtime")]
    BeforeCold,
}

impl LayerEnd {
    fn for_prefill(last_layer: bool, needs_output: bool, m: usize) -> Self {
        // The next prompt batch starts from embeddings. Its only inputs from
        // the last layer are KV, QSA and recurrent state. Taps precede the mixer.
        if cfg!(strix_halo) && last_layer && !needs_output && m >= 16 {
            Self::StateOnly
        } else {
            Self::Full
        }
    }
}

impl Qwen4Engine {
    pub fn new(
        gguf: Arc<GgufModel>,
        hp: Qwen4HParams,
        split_layer: usize,
        max_ctx: usize,
        max_batch: usize,
        use_graphs: bool,
        use_l2_persist: bool,
        reverse_stages: bool,
        kv_q8: bool,
    ) -> Result<Self> {
        let load = || ModelWeights::load(&gguf, &hp, split_layer, reverse_stages);
        #[cfg(all(strix_halo, target_os = "linux"))]
        let weights = ple::warm_while_loading(&gguf, load)?;
        #[cfg(not(all(strix_halo, target_os = "linux")))]
        let weights = load()?;
        Self::new_with_weights(
            gguf, hp, weights, split_layer, max_ctx, max_batch, use_graphs, use_l2_persist, kv_q8,
            #[cfg(feature = "hybrid_runtime")]
            None,
        )
    }

    #[cfg(feature = "hybrid_runtime")]
    pub fn new_hybrid(
        gguf: Arc<GgufModel>,
        hp: Qwen4HParams,
        split_layer: usize,
        max_ctx: usize,
        max_batch: usize,
        use_l2_persist: bool,
        kv_q8: bool,
        hot_experts: usize,
        profile_path: Option<&std::path::Path>,
        enable_profile: bool,
    ) -> Result<Self> {
        let weights = ModelWeights::load_hybrid(
            &gguf, &hp, split_layer, max_ctx, max_batch, kv_q8, hot_experts, profile_path, enable_profile,
        )?;
        let all_hot = weights.layers.iter().all(|l| l.hybrid_cold.is_none());
        let (use_graphs, bridge) = if all_hot {
            println!(
                "[Hybrid] 100% experts ({}/{}) fit in hot GPU VRAM -> bypassing cross-GPU bridge and enabling GPU Graphs!",
                hp.n_expert, hp.n_expert
            );
            (true, None)
        } else {
            let mut br = crate::hybrid::HybridBridge::new(
                weights.stage0_dev, max_batch, hp.n_embd, hp.n_ff_exp, hp.n_expert_used,
            );
            br.n_layers = hp.n_layer;
            if let Some(pp) = profile_path {
                br.live_profile_path = Some(crate::hybrid::live_profile_path_for(pp));
            }
            (false, Some(br))
        };
        Self::new_with_weights(
            gguf, hp, weights, split_layer, max_ctx, max_batch, use_graphs, use_l2_persist, kv_q8, bridge,
        )
    }

    fn new_with_weights(
        gguf: Arc<GgufModel>,
        hp: Qwen4HParams,
        weights: ModelWeights,
        split_layer: usize,
        max_ctx: usize,
        max_batch: usize,
        use_graphs: bool,
        use_l2_persist: bool,
        kv_q8: bool,
        #[cfg(feature = "hybrid_runtime")]
        hybrid: Option<crate::hybrid::HybridBridge>,
    ) -> Result<Self> {
        cuda_check(unsafe { fc_init_scratch(weights.stage0_dev) }, "init_scratch s0");
        cuda_check(unsafe { fc_init_scratch(weights.stage1_dev) }, "init_scratch s1");
        let has_qsa_s0 = (0..split_layer).any(|il| {
            matches!(&weights.layers[il].mixer, MixerWeights::FullAttn(aw) if aw.qsa.is_some())
        });
        let has_qsa_s1 = (split_layer..hp.n_layer).any(|il| {
            matches!(&weights.layers[il].mixer, MixerWeights::FullAttn(aw) if aw.qsa.is_some())
        });
        let s0 = StageScratch::new(weights.stage0_dev, &hp, max_ctx, max_batch, false, has_qsa_s0);
        let s1 = StageScratch::new(weights.stage1_dev, &hp, max_ctx, max_batch, true, has_qsa_s1);

        // Count GDN layers on each stage to allocate ONE contiguous L2-persisting pool per GPU!
        let gdn_bytes_per_layer = hp.ssm_dt_rank * hp.ssm_d_state * hp.ssm_d_state * 4; // 2 MiB
        let n_gdn_s0 = (0..split_layer).filter(|&il| hp.is_recr[il]).count();
        let n_gdn_s1 = (split_layer..hp.n_layer).filter(|&il| hp.is_recr[il]).count();

        let gdn_pool_s0 = DevBuf::alloc_zero(weights.stage0_dev, (n_gdn_s0 * gdn_bytes_per_layer).max(16));
        let gdn_pool_s1 = DevBuf::alloc_zero(weights.stage1_dev, (n_gdn_s1 * gdn_bytes_per_layer).max(16));

        if use_l2_persist {
            if weights.stage1_dev != weights.stage0_dev {
                if n_gdn_s0 > 0 {
                    cuda_check(
                        unsafe { fc_set_l2_persist(weights.stage0_dev, s0.stream, gdn_pool_s0.ptr, gdn_pool_s0.bytes) },
                        "l2_persist_s0",
                    );
                }
                if n_gdn_s1 > 0 {
                    cuda_check(
                        unsafe { fc_set_l2_persist(weights.stage1_dev, s1.stream, gdn_pool_s1.ptr, gdn_pool_s1.bytes) },
                        "l2_persist_s1",
                    );
                }
            } else if n_gdn_s1 > n_gdn_s0 {
                cuda_check(
                    unsafe { fc_set_l2_persist(weights.stage1_dev, s1.stream, gdn_pool_s1.ptr, gdn_pool_s1.bytes) },
                    "l2_persist_s1_single",
                );
            } else if n_gdn_s0 > 0 {
                cuda_check(
                    unsafe { fc_set_l2_persist(weights.stage0_dev, s0.stream, gdn_pool_s0.ptr, gdn_pool_s0.bytes) },
                    "l2_persist_s0_single",
                );
            }
            println!(
                "Hardware L2 Persistence ON: Stage0 pool {:.1} MiB ({} GDN layers) | Stage1 pool {:.1} MiB ({} GDN layers)",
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
                let vram_ctx = crate::weights::compute_kv_vram_ctx(max_ctx);
                let spill_ctx = max_ctx.saturating_sub(vram_ctx);
                let kv_row_bytes = if kv_q8 { 272 } else { hp.head_dim * 2 };
                let vram_bytes = vram_ctx * hp.n_head_kv * kv_row_bytes;
                let k_cache = DevBuf::alloc_zero(dev, vram_bytes);
                let v_cache = DevBuf::alloc_zero(dev, vram_bytes);
                let (k_spill, v_spill) = if spill_ctx > 0 {
                    let spill_bytes = spill_ctx * hp.n_head_kv * kv_row_bytes;
                    (
                        Some(DevBuf::alloc_host_mapped_zero(dev, spill_bytes)),
                        Some(DevBuf::alloc_host_mapped_zero(dev, spill_bytes)),
                    )
                } else {
                    (None, None)
                };
                let has_qsa = matches!(&weights.layers[il].mixer, MixerWeights::FullAttn(aw) if aw.qsa.is_some());
                let (idx_k_cache, idx_k_raw_ring, idx_pos_ring) = if has_qsa {
                    let idx_bytes = (max_ctx / 4).max(1) * hp.indexer_head_dim * 2;
                    let ring_raw = DevBuf::alloc_zero(dev, 2 * 32 * hp.indexer_head_dim * 4);
                    let ring_pos = DevBuf::alloc_zero(dev, 2 * 32 * 3 * 4);
                    (Some(DevBuf::alloc_zero(dev, idx_bytes)), Some(ring_raw), Some(ring_pos))
                } else {
                    (None, None, None)
                };
                layer_states.push(LayerState::FullAttn { k_cache, v_cache, k_spill, v_spill, kv_q8, idx_k_cache, idx_k_raw_ring, idx_pos_ring });
            }
        }

        let vram_ctx = crate::weights::compute_kv_vram_ctx(max_ctx);
        // Register (or clear) tiered VRAM -> zero-copy Host-RAM KV spill table per device before graph capture.
        {
            let mut devs = vec![weights.stage0_dev];
            if weights.stage1_dev != weights.stage0_dev {
                devs.push(weights.stage1_dev);
            }
            let mut total_vram_kv_bytes = 0usize;
            let mut total_spill_kv_bytes = 0usize;
            for &d in &devs {
                let mut vram_ptrs: Vec<*const c_void> = Vec::new();
                let mut spill_ptrs: Vec<*mut c_void> = Vec::new();
                for st in &layer_states {
                    if let LayerState::FullAttn { k_cache, v_cache, k_spill, v_spill, .. } = st {
                        if k_cache.dev == d {
                            total_vram_kv_bytes += k_cache.bytes + v_cache.bytes;
                            if let (Some(ks), Some(vs)) = (k_spill, v_spill) {
                                total_spill_kv_bytes += ks.bytes + vs.bytes;
                                vram_ptrs.push(k_cache.ptr as *const c_void);
                                spill_ptrs.push(ks.ptr);
                                vram_ptrs.push(v_cache.ptr as *const c_void);
                                spill_ptrs.push(vs.ptr);
                            }
                        }
                    }
                }
                let cnt = vram_ptrs.len();
                let vp = if cnt > 0 { vram_ptrs.as_ptr() } else { std::ptr::null() };
                let sp = if cnt > 0 { spill_ptrs.as_ptr() } else { std::ptr::null() };
                cuda_check(
                    unsafe { fc_kv_spill_register(d, vp, sp, cnt as c_int, vram_ctx as c_int) },
                    "fc_kv_spill_register",
                );
            }
            if max_ctx > vram_ctx {
                println!(
                    "[KV Tier] Tiered {}k KV active: 0..{} in VRAM ({:.2} GiB) + {}..{} in zero-copy host RAM ({:.2} GiB) | C2 cap={}k/slot",
                    max_ctx / 1024,
                    vram_ctx,
                    total_vram_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    vram_ctx,
                    max_ctx,
                    total_spill_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    (vram_ctx / 2) / 1024,
                );
            }
        }

        let hop_buf = PinnedHostBuf::alloc(max_batch * hp.hc * hp.n_embd * 4);
        let mut hop_ev: *mut c_void = std::ptr::null_mut();
        if weights.stage0_dev == weights.stage1_dev {
            cuda_check(unsafe { fc_set_device(weights.stage0_dev) }, "ev set dev");
            cuda_check(unsafe { fc_event_create(&mut hop_ev) }, "ev create hop");
        }
        let ple_host_buf = PinnedHostBuf::alloc(max_batch * hp.n_embd * 4);
        let tok_host_buf = PinnedHostBuf::alloc(max_batch * 4);
        let pos_host_buf = PinnedHostBuf::alloc(16);
        unsafe { std::ptr::write_bytes(pos_host_buf.ptr, 0, 16); }
        let next_tok_host_buf = PinnedHostBuf::alloc(16);
        let topk_bytes = MAX_VERIFY_M * TOPK_CANDIDATES * 4;
        let topk_vals_dev = DevBuf::alloc(weights.stage1_dev, topk_bytes);
        let topk_ids_dev = DevBuf::alloc(weights.stage1_dev, topk_bytes);
        let topk_vals_host = PinnedHostBuf::alloc(topk_bytes);
        let topk_ids_host = PinnedHostBuf::alloc(topk_bytes);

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
            hop_ev,
            ple_host_buf,
            tok_host_buf,
            pos_host_buf,
            next_tok_host_buf,
            topk_vals_dev,
            topk_ids_dev,
            topk_vals_host,
            topk_ids_host,
            graph_s0: std::ptr::null_mut(),
            graph_s1: std::ptr::null_mut(),
            use_graphs,
            history_tokens: Vec::with_capacity(max_ctx),
            cache_keys: Vec::with_capacity(max_ctx),
            pos: 0,
            rope_delta: 0,
            has_multimodal: false,
            max_ctx,
            vram_ctx,
            kv_q8,
            verify: None,
            c2_slot: None,
            #[cfg(feature = "hybrid_runtime")]
            hybrid,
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
            cuda_check(fc_memcpy_h2d_async(self.s0.d_pos.ptr, self.pos_host_buf.ptr, 8, self.s0.stream), "cap h2d pos0");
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
            let skip_in = il > 0 && self.hp.ple_layer != Some(il);
            let next_w = if il + 1 < self.weights.split_layer && self.hp.ple_layer != Some(il + 1) {
                Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
            } else { None };
            Self::run_layer_inner(
                &self.s0, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                self.ple_conv_state.as_ref(), 1, 0, true, None, skip_in, next_w,
                #[cfg(feature = "hybrid_runtime")] None,
            );
        }
        let same_dev = self.weights.stage0_dev == self.weights.stage1_dev;
        if !same_dev {
            unsafe {
                cuda_check(fc_memcpy_d2h_async(self.hop_buf.ptr, self.s0.res_hc.ptr, hop_bytes, self.s0.stream), "cap hop d2h");
            }
        }
        cuda_check(unsafe { fc_stream_end_capture(self.s0.stream, &mut self.graph_s0) }, "end_cap s0");

        // === Capture Stage 1 Graph (hop/pos -> layers split..40 -> output HC -> LM head -> argmax -> D2H next_tok) ===
        cuda_check(unsafe { fc_set_device(self.weights.stage1_dev) }, "set_dev s1");
        cuda_check(unsafe { fc_stream_sync(self.s1.stream) }, "sync before cap s1");
        cuda_check(unsafe { fc_stream_begin_capture(self.s1.stream) }, "begin_cap s1");
        unsafe {
            if same_dev {
                cuda_check(fc_memcpy_d2d_async(self.s1.res_hc.ptr, self.s0.res_hc.ptr, hop_bytes, self.s1.stream), "cap hop d2d");
            } else {
                cuda_check(fc_memcpy_h2d_async(self.s1.res_hc.ptr, self.hop_buf.ptr, hop_bytes, self.s1.stream), "cap hop h2d");
            }
            cuda_check(fc_memcpy_h2d_async(self.s1.d_pos.ptr, self.pos_host_buf.ptr, 8, self.s1.stream), "cap h2d pos1");
        }
        for il in self.weights.split_layer..self.hp.n_layer {
            let skip_in = il > self.weights.split_layer;
            let next_w = if il + 1 < self.hp.n_layer {
                Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
            } else {
                Some(self.weights.output_hc_norm.f32_ptr())
            };
            Self::run_layer_inner(
                &self.s1, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                None, 1, 0, true, None, skip_in, next_w,
                #[cfg(feature = "hybrid_runtime")] None,
            );
        }
        Self::run_hc_mix(
            &self.s1, &self.hp,
            &self.weights.output_hc_norm, &self.weights.output_hc_down, None, &self.weights.output_hc_up,
            false, self.s1.res_hc.as_f32(), 1, true, std::ptr::null_mut());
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
        // Sync non-blocking s0/s1 streams so any trailing async rollback finishes before cudaMemset!
        unsafe {
            cuda_check(fc_set_device(self.weights.stage0_dev), "rst dev0");
            cuda_check(fc_stream_sync(self.s0.stream), "rst sync0");
            cuda_check(fc_set_device(self.weights.stage1_dev), "rst dev1");
            cuda_check(fc_stream_sync(self.s1.stream), "rst sync1");
        }
        self.history_tokens.clear();
        self.cache_keys.clear();
        self.pos = 0;
        self.rope_delta = 0;
        self.has_multimodal = false;
        cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "set_dev s0");
        cuda_check(unsafe { fc_memset(self.gdn_pool_s0.ptr, 0, self.gdn_pool_s0.bytes) }, "reset gdn_pool_s0");
        cuda_check(unsafe { fc_set_device(self.weights.stage1_dev) }, "set_dev s1");
        cuda_check(unsafe { fc_memset(self.gdn_pool_s1.ptr, 0, self.gdn_pool_s1.bytes) }, "reset gdn_pool_s1");
        if let Some(ref b) = self.ple_conv_state {
            cuda_check(unsafe { fc_set_device(b.dev) }, "set_dev ple");
            cuda_check(unsafe { fc_memset(b.ptr, 0, b.bytes) }, "reset ple");
        }
        for st in &self.layer_states {
            match st {
                LayerState::Gdn { conv_state, .. } => {
                    cuda_check(unsafe { fc_set_device(conv_state.dev) }, "set_dev conv");
                    cuda_check(unsafe { fc_memset(conv_state.ptr, 0, conv_state.bytes) }, "reset conv");
                }
                LayerState::FullAttn { idx_k_raw_ring: Some(rr), idx_pos_ring: Some(rp), .. } => {
                    cuda_check(unsafe { fc_set_device(rr.dev) }, "set_dev qsa ring");
                    cuda_check(unsafe { fc_memset(rr.ptr, 0, rr.bytes / 2) }, "reset qsa raw ring0");
                    cuda_check(unsafe { fc_memset(rp.ptr, 0, rp.bytes / 2) }, "reset qsa pos ring0");
                }
                _ => {}
            }
        }
        #[cfg(strix_halo)]
        strix::finish_reset(&self.weights);
    }

    /// Fast byte-size estimate of `snapshot_prefix()` without touching GPU or host memory.
    pub fn estimated_snapshot_bytes(&self) -> usize {
        let pos = self.pos;
        let kv_row_bytes = if self.kv_q8 { 272 } else { self.hp.head_dim * 2 };
        let kv_bytes = pos * self.hp.n_head_kv * kv_row_bytes;
        let idx_k_bytes = (pos / 4) * self.hp.indexer_head_dim * 2;
        let mut total = self.gdn_pool_s0.bytes + self.gdn_pool_s1.bytes + pos * 12;
        if let Some(ref p) = self.ple_conv_state { total += p.bytes; }
        for st in &self.layer_states {
            match st {
                LayerState::Gdn { conv_state, .. } => total += conv_state.bytes,
                LayerState::FullAttn { idx_k_cache, idx_k_raw_ring, idx_pos_ring, .. } => {
                    total += kv_bytes * 2;
                    if idx_k_cache.is_some() {
                        total += idx_k_bytes
                            + idx_k_raw_ring.as_ref().map_or(0, |b| b.bytes / 2)
                            + idx_pos_ring.as_ref().map_or(0, |b| b.bytes / 2);
                    }
                }
            }
        }
        total
    }

    pub fn snapshot_prefix(&self) -> EnginePrefixState {
        unsafe {
            cuda_check(fc_set_device(self.weights.stage0_dev), "snap dev0");
            cuda_check(fc_stream_sync(self.s0.stream), "snap sync0");
            cuda_check(fc_set_device(self.weights.stage1_dev), "snap dev1");
            cuda_check(fc_stream_sync(self.s1.stream), "snap sync1");
        }
        let pos = self.pos;
        let tokens = self.history_tokens[..pos].to_vec();
        let cache_keys = self.cache_keys[..pos].to_vec();
        let mut gdn_pool_s0 = vec![0u8; self.gdn_pool_s0.bytes];
        let mut gdn_pool_s1 = vec![0u8; self.gdn_pool_s1.bytes];
        unsafe {
            cuda_check(fc_set_device(self.weights.stage0_dev), "snap s0");
            cuda_check(fc_memcpy_d2h(gdn_pool_s0.as_mut_ptr() as *mut c_void, self.gdn_pool_s0.ptr, gdn_pool_s0.len()), "snap gdn0");
            cuda_check(fc_set_device(self.weights.stage1_dev), "snap s1");
            cuda_check(fc_memcpy_d2h(gdn_pool_s1.as_mut_ptr() as *mut c_void, self.gdn_pool_s1.ptr, gdn_pool_s1.len()), "snap gdn1");
        }
        let ple_conv = self.ple_conv_state.as_ref().map(|b| {
            let mut v = vec![0u8; b.bytes];
            unsafe {
                cuda_check(fc_set_device(b.dev), "snap ple dev");
                cuda_check(fc_memcpy_d2h(v.as_mut_ptr() as *mut c_void, b.ptr, b.bytes), "snap ple");
            }
            v
        });
        let kv_row_bytes = if self.kv_q8 { 272 } else { self.hp.head_dim * 2 };
        let kv_bytes = pos * self.hp.n_head_kv * kv_row_bytes;
        let mut gdn_convs = Vec::new();
        let mut attn_kv = Vec::new();
        let mut attn_qsa = Vec::new();
        let idx_k_bytes = (pos / 4) * self.hp.indexer_head_dim * 2;
        for (il, st) in self.layer_states.iter().enumerate() {
            match st {
                LayerState::Gdn { conv_state, .. } => {
                    let mut cv = vec![0u8; conv_state.bytes];
                    unsafe {
                        cuda_check(fc_set_device(conv_state.dev), "snap conv dev");
                        cuda_check(fc_memcpy_d2h(cv.as_mut_ptr() as *mut c_void, conv_state.ptr, conv_state.bytes), "snap conv");
                    }
                    gdn_convs.push((il, cv));
                }
                LayerState::FullAttn { k_cache, v_cache, k_spill, v_spill, idx_k_cache, idx_k_raw_ring, idx_pos_ring, .. } => {
                    let mut kb = vec![0u8; kv_bytes];
                    let mut vb = vec![0u8; kv_bytes];
                    if kv_bytes > 0 {
                        let vram_bytes = kv_bytes.min(k_cache.bytes);
                        let spill_bytes = kv_bytes.saturating_sub(vram_bytes);
                        unsafe {
                            cuda_check(fc_set_device(k_cache.dev), "snap kv dev");
                            cuda_check(fc_memcpy_d2h(kb.as_mut_ptr() as *mut c_void, k_cache.ptr, vram_bytes), "snap k");
                            cuda_check(fc_memcpy_d2h(vb.as_mut_ptr() as *mut c_void, v_cache.ptr, vram_bytes), "snap v");
                            if spill_bytes > 0 {
                                let ks = k_spill.as_ref().expect("missing k_spill");
                                let vs = v_spill.as_ref().expect("missing v_spill");
                                if let (Some(khp), Some(vhp)) = (ks.host_mapped, vs.host_mapped) {
                                    std::ptr::copy_nonoverlapping(khp as *const u8, kb.as_mut_ptr().add(vram_bytes), spill_bytes);
                                    std::ptr::copy_nonoverlapping(vhp as *const u8, vb.as_mut_ptr().add(vram_bytes), spill_bytes);
                                } else {
                                    cuda_check(fc_memcpy_d2h(kb.as_mut_ptr().add(vram_bytes) as *mut c_void, ks.ptr, spill_bytes), "snap k spill");
                                    cuda_check(fc_memcpy_d2h(vb.as_mut_ptr().add(vram_bytes) as *mut c_void, vs.ptr, spill_bytes), "snap v spill");
                                }
                            }
                        }
                    }
                    attn_kv.push((il, kb, vb));
                    if let (Some(ik), Some(rr), Some(rp)) = (idx_k_cache, idx_k_raw_ring, idx_pos_ring) {
                        let mut ikb = vec![0u8; idx_k_bytes];
                        let mut rrb = vec![0u8; rr.bytes / 2];
                        let mut rpb = vec![0u8; rp.bytes / 2];
                        unsafe {
                            cuda_check(fc_set_device(ik.dev), "snap qsa dev");
                            if idx_k_bytes > 0 {
                                cuda_check(fc_memcpy_d2h(ikb.as_mut_ptr() as *mut c_void, ik.ptr, idx_k_bytes), "snap idx_k");
                            }
                            cuda_check(fc_memcpy_d2h(rrb.as_mut_ptr() as *mut c_void, rr.ptr, rrb.len()), "snap qsa rr");
                            cuda_check(fc_memcpy_d2h(rpb.as_mut_ptr() as *mut c_void, rp.ptr, rpb.len()), "snap qsa rp");
                        }
                        attn_qsa.push((il, ikb, rrb, rpb));
                    }
                }
            }
        }
        EnginePrefixState {
            tokens,
            cache_keys,
            rope_delta: self.rope_delta,
            has_multimodal: self.has_multimodal,
            gdn_pool_s0,
            gdn_pool_s1,
            gdn_convs,
            ple_conv,
            attn_kv,
            attn_qsa,
        }
    }

    pub fn restore_prefix(&mut self, st: &EnginePrefixState, restore_kv: bool) {
        unsafe {
            cuda_check(fc_set_device(self.weights.stage0_dev), "rest dev0");
            cuda_check(fc_stream_sync(self.s0.stream), "rest sync0");
            cuda_check(fc_set_device(self.weights.stage1_dev), "rest dev1");
            cuda_check(fc_stream_sync(self.s1.stream), "rest sync1");
        }
        unsafe {
            cuda_check(fc_set_device(self.weights.stage0_dev), "rest s0");
            cuda_check(fc_memcpy_h2d(self.gdn_pool_s0.ptr, st.gdn_pool_s0.as_ptr() as *const c_void, st.gdn_pool_s0.len()), "rest gdn0");
            cuda_check(fc_set_device(self.weights.stage1_dev), "rest s1");
            cuda_check(fc_memcpy_h2d(self.gdn_pool_s1.ptr, st.gdn_pool_s1.as_ptr() as *const c_void, st.gdn_pool_s1.len()), "rest gdn1");
        }
        if let (Some(ref dst), Some(ref src)) = (&self.ple_conv_state, &st.ple_conv) {
            unsafe {
                cuda_check(fc_set_device(dst.dev), "rest ple dev");
                cuda_check(fc_memcpy_h2d(dst.ptr, src.as_ptr() as *const c_void, src.len()), "rest ple");
            }
        }
        for (il, cv) in &st.gdn_convs {
            if let LayerState::Gdn { conv_state, .. } = &self.layer_states[*il] {
                unsafe {
                    cuda_check(fc_set_device(conv_state.dev), "rest conv dev");
                    cuda_check(fc_memcpy_h2d(conv_state.ptr, cv.as_ptr() as *const c_void, cv.len()), "rest conv");
                }
            }
        }
        if restore_kv {
            for (il, kb, vb) in &st.attn_kv {
                if kb.is_empty() { continue; }
                if let LayerState::FullAttn { k_cache, v_cache, k_spill, v_spill, .. } = &self.layer_states[*il] {
                    let vram_bytes = kb.len().min(k_cache.bytes);
                    let spill_bytes = kb.len().saturating_sub(vram_bytes);
                    unsafe {
                        cuda_check(fc_set_device(k_cache.dev), "rest kv dev");
                        cuda_check(fc_memcpy_h2d(k_cache.ptr, kb.as_ptr() as *const c_void, vram_bytes), "rest k");
                        cuda_check(fc_memcpy_h2d(v_cache.ptr, vb.as_ptr() as *const c_void, vram_bytes), "rest v");
                        if spill_bytes > 0 {
                            let ks = k_spill.as_ref().expect("missing k_spill");
                            let vs = v_spill.as_ref().expect("missing v_spill");
                            if let (Some(khp), Some(vhp)) = (ks.host_mapped, vs.host_mapped) {
                                std::ptr::copy_nonoverlapping(kb.as_ptr().add(vram_bytes), khp as *mut u8, spill_bytes);
                                std::ptr::copy_nonoverlapping(vb.as_ptr().add(vram_bytes), vhp as *mut u8, spill_bytes);
                            } else {
                                cuda_check(fc_memcpy_h2d(ks.ptr, kb.as_ptr().add(vram_bytes) as *const c_void, spill_bytes), "rest k spill");
                                cuda_check(fc_memcpy_h2d(vs.ptr, vb.as_ptr().add(vram_bytes) as *const c_void, spill_bytes), "rest v spill");
                            }
                        }
                    }
                }
            }
        }
        for (il, ikb, rrb, rpb) in &st.attn_qsa {
            if let LayerState::FullAttn { idx_k_cache: Some(ik), idx_k_raw_ring: Some(rr), idx_pos_ring: Some(rp), .. } = &self.layer_states[*il] {
                unsafe {
                    cuda_check(fc_set_device(ik.dev), "rest qsa dev");
                    if restore_kv && !ikb.is_empty() {
                        cuda_check(fc_memcpy_h2d(ik.ptr, ikb.as_ptr() as *const c_void, ikb.len()), "rest idx_k");
                    }
                    cuda_check(fc_memcpy_h2d(rr.ptr, rrb.as_ptr() as *const c_void, rrb.len()), "rest qsa rr");
                    cuda_check(fc_memcpy_h2d(rp.ptr, rpb.as_ptr() as *const c_void, rpb.len()), "rest qsa rp");
                }
            }
        }
        unsafe {
            cuda_check(fc_set_device(self.weights.stage0_dev), "rest sync dev0");
            cuda_check(fc_device_sync(), "rest dev sync0");
            if self.weights.stage1_dev != self.weights.stage0_dev {
                cuda_check(fc_set_device(self.weights.stage1_dev), "rest sync dev1");
                cuda_check(fc_device_sync(), "rest dev sync1");
            }
        }
        self.pos = st.tokens.len();
        self.rope_delta = st.rope_delta;
        self.has_multimodal = st.has_multimodal;
        self.history_tokens.clear();
        self.history_tokens.extend_from_slice(&st.tokens);
        self.cache_keys.clear();
        self.cache_keys.extend_from_slice(&st.cache_keys);
    }


    fn run_hc_mix(
        s: &StageScratch,
        hp: &Qwen4HParams,
        w_norm: &crate::weights::GpuTensor,
        w_down_inject: &crate::weights::GpuTensor,
        w_inject_opt: Option<&crate::weights::GpuTensor>,
        w_up: &crate::weights::GpuTensor,
        has_inject: bool,
        res_hc_ptr: *const f32,
        m: c_int,
        skip_norm: bool,
        qx_cur_out: *mut c_void,
    ) -> bool {
        let embd = hp.n_embd as c_int;
        let hc = hp.hc as c_int;
        let hc_dim = embd * hc;
        let lr = hp.hc_low_rank as c_int;
        let merged_inject = has_inject && w_inject_opt.is_none();
        let down_n = if merged_inject { lr + hc } else { lr };

        unsafe {
            if m >= 16 {
                if !skip_norm {
                    cuda_check(fc_hc_norm(res_hc_ptr, w_norm.f32_ptr(), s.xn.as_f32_mut(), m, embd, hc, hp.rms_eps, s.stream), "hc_norm");
                }
                cuda_check(fc_blas_gemm(w_down_inject.ptr(), w_down_inject.dt(), s.xn.as_f32(), s.lo_inject.as_f32_mut(), m, down_n, hc_dim, s.stream), "blas_hc_down");
                cuda_check(fc_hc_scale_silu_split(
                    s.lo_inject.as_f32(),
                    s.lo.as_f32_mut(),
                    if merged_inject { s.inject.as_f32_mut() } else { std::ptr::null_mut() },
                    m, lr, hc, if merged_inject { 1 } else { 0 }, s.stream,
                ), "hc_scale_silu");
                cuda_check(fc_blas_hc_up_pre_mix(w_up.ptr(), w_up.dt(), s.lo.as_f32(), s.xn.as_f32(), s.cur.as_f32_mut(), m, embd, hc, lr, s.stream), "blas_hc_up");
                if has_inject {
                    if let Some(w_inj) = w_inject_opt {
                        cuda_check(fc_blas_gemm(w_inj.ptr(), w_inj.dt(), s.xn.as_f32(), s.inject.as_f32_mut(), m, hc, hc_dim, s.stream), "blas_hc_inj");
                    }
                }
            } else {
                if !skip_norm {
                    cuda_check(fc_hc_norm_q8_1(res_hc_ptr, w_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr, m, embd, hc, hp.rms_eps, s.stream), "hc_norm_q8_1");
                }
                cuda_check(fc_gemv_q8_1(w_down_inject.ptr(), w_down_inject.dt(), s.qx_xn.ptr, s.xn.as_f32(), s.lo_inject.as_f32_mut(), m, down_n, hc_dim, s.stream), "hc_down");
                let mut cur_quantized = false;
                #[cfg(feature = "hip")]
                let use_fused_hc = w_up.dt() == 8 && (lr == 256 || lr == 320) && hc == 4 && (embd % 32) == 0 && (1..=8).contains(&m);
                #[cfg(not(feature = "hip"))]
                let use_fused_hc = false;
                if use_fused_hc {
                    #[cfg(feature = "hip")]
                    {
                        cuda_check(fc_hc_mix_fused_q8_1(
                            w_up.ptr(), w_up.dt(),
                            s.lo_inject.as_f32(), s.xn.as_f32(),
                            if merged_inject { s.inject.as_f32_mut() } else { std::ptr::null_mut() },
                            s.cur.as_f32_mut(), qx_cur_out,
                            m, embd, hc, lr, if merged_inject { 1 } else { 0 }, s.stream,
                        ), "hc_mix_fused_q8_1");
                        cur_quantized = !qx_cur_out.is_null();
                    }
                } else if w_up.dt() == 8 && (lr % 32) == 0 {
                    cuda_check(fc_hc_scale_silu_split_q8_1(
                        s.lo_inject.as_f32(),
                        s.lo.ptr,
                        if merged_inject { s.inject.as_f32_mut() } else { std::ptr::null_mut() },
                        m, lr, hc, if merged_inject { 1 } else { 0 }, s.stream,
                    ), "hc_scale_silu_q8");
                    cuda_check(fc_hc_up_pre_mix_qlo(w_up.ptr(), w_up.dt(), s.lo.ptr, s.xn.as_f32(), s.cur.as_f32_mut(), m, embd, hc, lr, s.stream), "hc_up_pre_mix_qlo");
                } else {
                    cuda_check(fc_hc_scale_silu_split(
                        s.lo_inject.as_f32(),
                        s.lo.as_f32_mut(),
                        if merged_inject { s.inject.as_f32_mut() } else { std::ptr::null_mut() },
                        m, lr, hc, if merged_inject { 1 } else { 0 }, s.stream,
                    ), "hc_scale_silu");
                    cuda_check(fc_hc_up_pre_mix(w_up.ptr(), w_up.dt(), s.lo.as_f32(), s.xn.as_f32(), s.cur.as_f32_mut(), m, embd, hc, lr, s.stream), "hc_up_pre_mix");
                }
                if has_inject {
                    if let Some(w_inj) = w_inject_opt {
                        cuda_check(fc_gemv(w_inj.ptr(), w_inj.dt(), s.xn.as_f32(), s.inject.as_f32_mut(), m, hc, hc_dim, s.stream), "hc_inj");
                    }
                }
                return cur_quantized;
            }
        }
        false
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
        gdn_rec: Option<GdnVerifyRec>,
        skip_attn_norm: bool,
        next_hc_norm: Option<*const f32>,
        #[cfg(feature = "hybrid_runtime")]
        hybrid: Option<&crate::hybrid::HybridBridge>,
    ) {
        Self::run_layer_inner_c2(
            s, hp, lw, st, ple_conv_state, m, pos_start, use_dpos, gdn_rec, skip_attn_norm, next_hc_norm, None, None,
            #[cfg(feature = "hybrid_runtime")]
            hybrid,
        );
    }

    fn run_layer_inner_rope(
        s: &StageScratch,
        hp: &Qwen4HParams,
        lw: &LayerWeights,
        st: &LayerState,
        ple_conv_state: Option<&DevBuf>,
        m: c_int,
        pos_start: c_int,
        use_dpos: bool,
        gdn_rec: Option<GdnVerifyRec>,
        skip_attn_norm: bool,
        next_hc_norm: Option<*const f32>,
        rope_override: Option<(c_int, *const i32)>,
        end: LayerEnd,
        #[cfg(feature = "hybrid_runtime")]
        hybrid: Option<&crate::hybrid::HybridBridge>,
    ) {
        Self::run_layer_inner_impl(
            s, hp, lw, st, ple_conv_state, m, pos_start, use_dpos, gdn_rec, skip_attn_norm, next_hc_norm, None, rope_override,
            #[cfg(feature = "hybrid_runtime")]
            hybrid,
            end,
        );
    }

    fn run_layer_inner_c2(
        s: &StageScratch,
        hp: &Qwen4HParams,
        lw: &LayerWeights,
        st: &LayerState,
        ple_conv_state: Option<&DevBuf>,
        m: c_int,
        pos_start: c_int,
        use_dpos: bool,
        gdn_rec: Option<GdnVerifyRec>,
        skip_attn_norm: bool,
        next_hc_norm: Option<*const f32>,
        c2_split: Option<C2Split>,
        rope_override: Option<(c_int, *const i32)>,
        #[cfg(feature = "hybrid_runtime")]
        hybrid: Option<&crate::hybrid::HybridBridge>,
    ) {
        Self::run_layer_inner_impl(
            s, hp, lw, st, ple_conv_state, m, pos_start, use_dpos, gdn_rec, skip_attn_norm, next_hc_norm, c2_split, rope_override,
            #[cfg(feature = "hybrid_runtime")]
            hybrid,
            LayerEnd::Full,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_inner_impl(
        s: &StageScratch,
        hp: &Qwen4HParams,
        lw: &LayerWeights,
        st: &LayerState,
        ple_conv_state: Option<&DevBuf>,
        m: c_int,
        pos_start: c_int,
        use_dpos: bool,
        gdn_rec: Option<GdnVerifyRec>,
        skip_attn_norm: bool,
        next_hc_norm: Option<*const f32>,
        c2_split: Option<C2Split>,
        rope_override: Option<(c_int, *const i32)>,
        #[cfg(feature = "hybrid_runtime")]
        hybrid: Option<&crate::hybrid::HybridBridge>,
        end: LayerEnd,
    ) {
        let state_only = end == LayerEnd::StateOnly;
        #[cfg(feature = "hybrid_runtime")]
        let hybrid_pre_cold_only = end == LayerEnd::BeforeCold;
        let embd = hp.n_embd as c_int;
        let hc = hp.hc as c_int;
        let hc_dim = embd * hc;

        if let Some(ref pw) = lw.ple {
            let pst = ple_conv_state.expect("ple_conv_state missing");
            unsafe {
                if m >= 16 {
                    cuda_check(fc_blas_gemm(pw.ple_key.ptr(), pw.ple_key.dt(), s.ple_emb.as_f32(), s.ple_key.as_f32_mut(), m, hc_dim, embd, s.stream), "blas_ple_key");
                    cuda_check(fc_blas_gemm(pw.ple_value.ptr(), pw.ple_value.dt(), s.ple_emb.as_f32(), s.ple_val.as_f32_mut(), m, embd, embd, s.stream), "blas_ple_val");
                } else {
                    cuda_check(fc_gemv(pw.ple_key.ptr(), pw.ple_key.dt(), s.ple_emb.as_f32(), s.ple_key.as_f32_mut(), m, hc_dim, embd, s.stream), "ple_key");
                    cuda_check(fc_gemv(pw.ple_value.ptr(), pw.ple_value.dt(), s.ple_emb.as_f32(), s.ple_val.as_f32_mut(), m, embd, embd, s.stream), "ple_val");
                }
                cuda_check(fc_ple_gate_norm(
                    s.ple_key.as_f32(), s.ple_val.as_f32(), s.res_hc.as_f32(),
                    pw.ple_norm_key.f32_ptr(), pw.ple_norm_query.f32_ptr(), pw.ple_norm_conv.f32_ptr(),
                    s.ple_gated.as_f32_mut(), s.ple_normed.as_f32_mut(),
                    m, embd, hc, hp.rms_eps, s.stream,
                ), "ple_gate_norm");
                if let Some(sp) = c2_split {
                    if sp.m0 > 0 {
                        cuda_check(fc_ple_dilated_conv_add(
                            s.res_hc.as_f32_mut(), s.ple_gated.as_f32(), s.ple_normed.as_f32(),
                            pw.ple_conv1d.ptr(), pw.ple_conv1d.dt(), pst.as_f32_mut(),
                            sp.m0, hc_dim, hp.ple_conv_kernel as c_int, hp.ple_ngram_size as c_int, s.stream,
                        ), "c2_ple_conv_add0");
                    }
                    if sp.m1 > 0 {
                        let off = (sp.m0 as usize) * (hc_dim as usize);
                        cuda_check(fc_ple_dilated_conv_add(
                            s.res_hc.as_f32_mut().add(off), s.ple_gated.as_f32().add(off), s.ple_normed.as_f32().add(off),
                            pw.ple_conv1d.ptr(), pw.ple_conv1d.dt(), sp.s1_ple_conv_state,
                            sp.m1, hc_dim, hp.ple_conv_kernel as c_int, hp.ple_ngram_size as c_int, s.stream,
                        ), "c2_ple_conv_add1");
                    }
                } else {
                    cuda_check(fc_ple_dilated_conv_add(
                        s.res_hc.as_f32_mut(), s.ple_gated.as_f32(), s.ple_normed.as_f32(),
                        pw.ple_conv1d.ptr(), pw.ple_conv1d.dt(), pst.as_f32_mut(),
                        m, hc_dim, hp.ple_conv_kernel as c_int, hp.ple_ngram_size as c_int, s.stream,
                    ), "ple_conv_add");
                }
            }
        }

        let cur_q_attn = Self::run_hc_mix(s, hp, &lw.hc_attn_norm, &lw.hc_attn_down_inject, lw.hc_attn_inject.as_ref(), &lw.hc_attn_up, true, s.res_hc.as_f32(), m, skip_attn_norm, s.qx_cur.ptr);

        match (&lw.mixer, st) {
            (MixerWeights::Gdn(gw), LayerState::Gdn { conv_state, ssm_ptr }) => {
                let qkv_dim = ((2 * hp.ssm_n_group + hp.ssm_dt_rank) * hp.ssm_d_state) as c_int;
                let d_inner = hp.ssm_d_inner as c_int;
                let total_qkvz = qkv_dim + d_inner;
                let n_k = hp.ssm_n_group as c_int;
                let n_v = hp.ssm_dt_rank as c_int;
                let hd = hp.ssm_d_state as c_int;
                unsafe {
                    let (qkv_z_p, qkv_c_p, gate_p, beta_p) = if let Some(vr) = gdn_rec {
                        (vr.qkv_z, vr.qkv_conv, vr.gdn_gate, vr.beta)
                    } else {
                        (s.qkv_z.as_f32_mut(), s.qkv_conv.as_f32_mut(), s.gdn_gate.as_f32_mut(), s.beta.as_f32_mut())
                    };
                    if m >= 16 {
                        cuda_check(fc_blas_gemm(gw.attn_qkv_gate.ptr(), gw.attn_qkv_gate.dt(), s.cur.as_f32(), qkv_z_p, m, total_qkvz, embd, s.stream), "blas_gdn_qkvz");
                        cuda_check(fc_blas_gemm(gw.ssm_beta_alpha.ptr(), gw.ssm_beta_alpha.dt(), s.cur.as_f32(), s.ba.as_f32_mut(), m, 2 * n_v, embd, s.stream), "blas_gdn_ba");
                    } else {
                        if !cur_q_attn { cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "q_cur_gdn"); }
                        cuda_check(fc_gemv_q8_1_dual(
                            gw.attn_qkv_gate.ptr(), gw.attn_qkv_gate.dt(), qkv_z_p, total_qkvz,
                            gw.ssm_beta_alpha.ptr(), gw.ssm_beta_alpha.dt(), s.ba.as_f32_mut(), 2 * n_v,
                            s.qx_cur.ptr, s.cur.as_f32(), m, embd, s.stream,
                        ), "gdn_qkvz_ba");
                    }
                    cuda_check(fc_gdn_beta_alpha(s.ba.as_f32(), gw.ssm_dt.f32_ptr(), gw.ssm_a.f32_ptr(), beta_p, gate_p, m, n_v, s.stream), "gdn_beta_alpha");
                    if let Some(sp) = c2_split {
                        if sp.m0 > 0 {
                            if let Some(vr) = gdn_rec {
                                cuda_check(fc_gdn_conv_silu_l2_split(qkv_z_p, gw.ssm_conv1d.f32_ptr(), conv_state.as_f32(), vr.spec_conv_out, qkv_c_p, sp.m0, qkv_dim, total_qkvz, n_k, hd, hp.rms_eps, s.stream), "c2_gdn_conv0_split");
                                cuda_check(fc_gdn_recurrence_split(qkv_c_p, gate_p, beta_p, *ssm_ptr, vr.spec_ssm_out, s.gdn_out.as_f32_mut(), sp.m0, n_k, n_v, hd, s.stream), "c2_gdn_recr0_split");
                            } else {
                                cuda_check(fc_gdn_conv_silu_l2(qkv_z_p, gw.ssm_conv1d.f32_ptr(), conv_state.as_f32_mut(), qkv_c_p, sp.m0, qkv_dim, total_qkvz, n_k, hd, hp.rms_eps, s.stream), "c2_gdn_conv0");
                                cuda_check(fc_gdn_recurrence(qkv_c_p, gate_p, beta_p, *ssm_ptr, s.gdn_out.as_f32_mut(), sp.m0, n_k, n_v, hd, s.stream), "c2_gdn_recr0");
                            }
                        }
                        if sp.m1 > 0 {
                            let off0 = sp.m0 as usize;
                            let qkv_z1 = qkv_z_p.add(off0 * total_qkvz as usize);
                            let qkv_c1 = qkv_c_p.add(off0 * qkv_dim as usize);
                            let gate1 = gate_p.add(off0 * n_v as usize);
                            let beta1 = beta_p.add(off0 * n_v as usize);
                            let gout1 = s.gdn_out.as_f32_mut().add(off0 * d_inner as usize);
                            if let Some(vr) = gdn_rec {
                                cuda_check(fc_gdn_conv_silu_l2_split(qkv_z1, gw.ssm_conv1d.f32_ptr(), sp.s1_conv_state as *const f32, vr.spec_conv_out, qkv_c1, sp.m1, qkv_dim, total_qkvz, n_k, hd, hp.rms_eps, s.stream), "c2_gdn_conv1_split");
                                cuda_check(fc_gdn_recurrence_split(qkv_c1, gate1, beta1, sp.s1_ssm_ptr, vr.spec_ssm_out, gout1, sp.m1, n_k, n_v, hd, s.stream), "c2_gdn_recr1_split");
                            } else {
                                cuda_check(fc_gdn_conv_silu_l2(qkv_z1, gw.ssm_conv1d.f32_ptr(), sp.s1_conv_state, qkv_c1, sp.m1, qkv_dim, total_qkvz, n_k, hd, hp.rms_eps, s.stream), "c2_gdn_conv1");
                                cuda_check(fc_gdn_recurrence(qkv_c1, gate1, beta1, sp.s1_ssm_ptr, gout1, sp.m1, n_k, n_v, hd, s.stream), "c2_gdn_recr1");
                            }
                        }
                    } else {
                        if let Some(vr) = gdn_rec {
                            cuda_check(fc_gdn_conv_silu_l2_split(qkv_z_p, gw.ssm_conv1d.f32_ptr(), conv_state.as_f32(), vr.spec_conv_out, qkv_c_p, m, qkv_dim, total_qkvz, n_k, hd, hp.rms_eps, s.stream), "gdn_conv_split");
                            cuda_check(fc_gdn_recurrence_split(qkv_c_p, gate_p, beta_p, *ssm_ptr, vr.spec_ssm_out, s.gdn_out.as_f32_mut(), m, n_k, n_v, hd, s.stream), "gdn_recr_split");
                        } else if cfg!(strix_halo) && m >= 16 && hd == 128 {
                            #[cfg(strix_halo)]
                            cuda_check(
                                strix::fc_strix_gdn_prefill(
                                    qkv_z_p, gw.ssm_conv1d.f32_ptr(), conv_state.as_f32_mut(),
                                    qkv_c_p, gate_p, beta_p, *ssm_ptr, s.gdn_out.as_f32_mut(),
                                    m, n_k, n_v, total_qkvz, hp.rms_eps, s.stream,
                                ),
                                "Strix GDN prefill",
                            );
                        } else {
                            cuda_check(fc_gdn_conv_silu_l2(qkv_z_p, gw.ssm_conv1d.f32_ptr(), conv_state.as_f32_mut(), qkv_c_p, m, qkv_dim, total_qkvz, n_k, hd, hp.rms_eps, s.stream), "gdn_conv");
                            cuda_check(fc_gdn_recurrence(qkv_c_p, gate_p, beta_p, *ssm_ptr, s.gdn_out.as_f32_mut(), m, n_k, n_v, hd, s.stream), "gdn_recr");
                        }
                    }
                    if state_only {
                        return;
                    }
                    if m >= 16 {
                        cuda_check(fc_gdn_norm_sigmoid_gate(s.gdn_out.as_f32(), qkv_z_p, gw.ssm_norm.f32_ptr(), s.gdn_normed.as_f32_mut(), m, n_v, hd, qkv_dim, total_qkvz, hp.rms_eps, s.stream), "gdn_norm_gate");
                        cuda_check(fc_blas_gemm(gw.ssm_out.ptr(), gw.ssm_out.dt(), s.gdn_normed.as_f32(), s.block_out.as_f32_mut(), m, embd, d_inner, s.stream), "blas_gdn_out");
                    } else if gw.ssm_out.dt() == 8 {
                        cuda_check(fc_gdn_norm_sigmoid_gate_q8_1(s.gdn_out.as_f32(), qkv_z_p, gw.ssm_norm.f32_ptr(), s.gdn_normed.ptr, m, n_v, hd, qkv_dim, total_qkvz, hp.rms_eps, s.stream), "gdn_norm_gate_q8");
                        cuda_check(fc_gemv_q8_1(gw.ssm_out.ptr(), gw.ssm_out.dt(), s.gdn_normed.ptr, s.gdn_normed.as_f32(), s.block_out.as_f32_mut(), m, embd, d_inner, s.stream), "gdn_out_q8");
                    } else {
                        cuda_check(fc_gdn_norm_sigmoid_gate(s.gdn_out.as_f32(), qkv_z_p, gw.ssm_norm.f32_ptr(), s.gdn_normed.as_f32_mut(), m, n_v, hd, qkv_dim, total_qkvz, hp.rms_eps, s.stream), "gdn_norm_gate");
                        cuda_check(fc_gemv(gw.ssm_out.ptr(), gw.ssm_out.dt(), s.gdn_normed.as_f32(), s.block_out.as_f32_mut(), m, embd, d_inner, s.stream), "gdn_out");
                    }
                }
            }
            (MixerWeights::FullAttn(aw), LayerState::FullAttn { k_cache, v_cache, kv_q8, idx_k_cache, idx_k_raw_ring, idx_pos_ring, .. }) => {
                let nh = hp.n_head as c_int;
                let nkv = hp.n_head_kv as c_int;
                let hd = hp.head_dim as c_int;
                let use_kv_q8 = *kv_q8;
                let qsa_ctx = match (&aw.qsa, idx_k_cache, idx_k_raw_ring, idx_pos_ring, &s.qsa_qk_raw, &s.qsa_q_bf16, &s.qsa_scores, &s.qsa_selected) {
                    (Some(qw), Some(ik), Some(rr), Some(rp), Some(qk_raw), Some(q_bf16), Some(sc), Some(sel)) => {
                        Some((qw, ik, rr, rp, qk_raw, q_bf16, sc, sel))
                    }
                    _ => None,
                };
                unsafe {
                    if m >= 16 {
                        cuda_check(fc_blas_gemm(aw.attn_q.ptr(), aw.attn_q.dt(), s.cur.as_f32(), s.q_full.as_f32_mut(), m, nh * 2 * hd, embd, s.stream), "blas_attn_q");
                        cuda_check(fc_blas_gemm(aw.attn_k.ptr(), aw.attn_k.dt(), s.cur.as_f32(), s.k_tmp.as_f32_mut(), m, nkv * hd, embd, s.stream), "blas_attn_k");
                        cuda_check(fc_blas_gemm(aw.attn_v.ptr(), aw.attn_v.dt(), s.cur.as_f32(), s.v_tmp.as_f32_mut(), m, nkv * hd, embd, s.stream), "blas_attn_v");
                    } else {
                        if !cur_q_attn { cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "q_cur_attn"); }
                        cuda_check(fc_gemv_q8_1_triple(
                            aw.attn_q.ptr(), aw.attn_q.dt(), s.q_full.as_f32_mut(), nh * 2 * hd,
                            aw.attn_k.ptr(), aw.attn_k.dt(), s.k_tmp.as_f32_mut(), nkv * hd,
                            aw.attn_v.ptr(), aw.attn_v.dt(), s.v_tmp.as_f32_mut(), nkv * hd,
                            s.qx_cur.ptr, s.cur.as_f32(), m, embd, s.stream,
                        ), "attn_qkv");
                    }
                    if let Some((qw, _, _, _, qk_raw, _, _, _)) = qsa_ctx {
                        let qk_n = ((hp.indexer_n_head + 1) * hp.indexer_head_dim) as c_int;
                        if m >= 16 {
                            cuda_check(fc_blas_gemm(qw.qk_proj.ptr(), qw.qk_proj.dt(), s.cur.as_f32(), qk_raw.as_f32_mut(), m, qk_n, embd, s.stream), "blas_qsa_qk");
                        } else {
                            cuda_check(fc_gemv(qw.qk_proj.ptr(), qw.qk_proj.dt(), s.cur.as_f32(), qk_raw.as_f32_mut(), m, qk_n, embd, s.stream), "gemv_qsa_qk");
                        }
                    }
                    let out_q8 = aw.attn_output.dt() == 8 && m < 16;
                    let idx_nh = hp.indexer_n_head as c_int;
                    let idx_hd = hp.indexer_head_dim as c_int;
                    let top_k_blocks = hp.qsa_top_k_blocks() as c_int;
                    if use_dpos {
                        if use_kv_q8 {
                            cuda_check(fc_attn_prep_qk_store_kv_dpos_m_q8(
                                s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                                aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                                k_cache.ptr, v_cache.ptr,
                                s.d_pos.as_i32(), m, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                            ), "attn_prep_dpos_m_q8");
                        } else {
                            cuda_check(fc_attn_prep_qk_store_kv_dpos_m(
                                s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                                aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                                k_cache.ptr, v_cache.ptr,
                                s.d_pos.as_i32(), m, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                            ), "attn_prep_dpos_m");
                        }
                        if let Some((qw, ik, rr, rp, qk_raw, q_bf16, sc, sel)) = qsa_ctx {
                            cuda_check(fc_qsa_prep_and_pool(
                                qk_raw.as_f32(), qw.q_norm.f32_ptr(), qw.k_norm.f32_ptr(),
                                q_bf16.ptr as *mut u16, ik.ptr as *mut u16,
                                rr.as_f32_mut(), rp.as_i32_mut(),
                                m, 0, 0, s.d_pos.as_i32(), std::ptr::null(),
                                hp.rope_sections[1] as c_int, hp.rope_sections[2] as c_int,
                                idx_nh, idx_hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                            ), "qsa_prep_dpos");
                            cuda_check(fc_qsa_score_and_select(
                                q_bf16.ptr as *const u16, ik.ptr as *const u16,
                                sc.as_f32_mut(), sel.as_i32_mut(),
                                m, 0, s.d_pos.as_i32(),
                                s.qsa_score_stride as c_int, idx_nh, idx_hd, top_k_blocks, s.stream,
                            ), "qsa_sel_dpos");
                            cuda_check(fc_attn_gqa_qsa(
                                s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                k_cache.ptr, v_cache.ptr, sel.as_i32(), s.attn_gated.ptr,
                                m, 0, s.d_pos.as_i32(), nh, nkv, hd, top_k_blocks,
                                if use_kv_q8 { 1 } else { 0 }, if out_q8 { 1 } else { 0 }, s.stream,
                            ), "attn_qsa_dpos");
                        } else if use_kv_q8 {
                            if out_q8 {
                                cuda_check(fc_attn_gqa_causal_gated_dpos_m_q8_1_kvq8(
                                    s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                    k_cache.ptr, v_cache.ptr,
                                    s.attn_gated.ptr,
                                    s.d_pos.as_i32(), m, nh, nkv, hd, s.stream,
                                ), "attn_gqa_dpos_m_q8_kvq8");
                            } else {
                                cuda_check(fc_attn_gqa_causal_gated_dpos_m_kvq8(
                                    s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                    k_cache.ptr, v_cache.ptr,
                                    s.attn_gated.as_f32_mut(),
                                    s.d_pos.as_i32(), m, nh, nkv, hd, s.stream,
                                ), "attn_gqa_dpos_m_kvq8");
                            }
                        } else if out_q8 {
                            cuda_check(fc_attn_gqa_causal_gated_dpos_m_q8_1(
                                s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                k_cache.ptr, v_cache.ptr,
                                s.attn_gated.ptr,
                                s.d_pos.as_i32(), m, nh, nkv, hd, s.stream,
                            ), "attn_gqa_dpos_m_q8");
                        } else {
                            cuda_check(fc_attn_gqa_causal_gated_dpos_m(
                                s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                k_cache.ptr, v_cache.ptr,
                                s.attn_gated.as_f32_mut(),
                                s.d_pos.as_i32(), m, nh, nkv, hd, s.stream,
                            ), "attn_gqa_dpos_m");
                        }
                    } else if let Some(sp) = c2_split {
                        let out_tok_bytes = if out_q8 {
                            ((nh * hd) as usize / 32) * 36
                        } else {
                            (nh * hd) as usize * 4
                        };
                        let runs: [(usize, usize, c_int, c_int, *mut c_void, *mut c_void); 2] = [
                            (0usize, 0usize, sp.m0, pos_start, k_cache.ptr, v_cache.ptr),
                            (
                                1usize,
                                sp.m0 as usize,
                                sp.m1,
                                sp.pos1,
                                (k_cache.ptr as *mut u8).add(sp.kv_half_bytes) as *mut c_void,
                                (v_cache.ptr as *mut u8).add(sp.kv_half_bytes) as *mut c_void,
                            ),
                        ];
                        for (slot_i, off, sub_m, sub_pos, kc, vc) in runs {
                            if sub_m <= 0 { continue; }
                            let qf_p = s.q_full.as_f32().add(off * (nh * 2 * hd) as usize);
                            let kt_p = s.k_tmp.as_f32().add(off * (nkv * hd) as usize);
                            let vt_p = s.v_tmp.as_f32().add(off * (nkv * hd) as usize);
                            let qr_p = s.q_rot.as_f32_mut().add(off * (nh * hd) as usize);
                            let ag_p = s.attn_gate.as_f32_mut().add(off * (nh * hd) as usize);
                            let ao_p = (s.attn_gated.ptr as *mut u8).add(off * out_tok_bytes) as *mut c_void;
                            if use_kv_q8 {
                                cuda_check(fc_attn_prep_qk_store_kv_q8(
                                    qf_p, kt_p, vt_p,
                                    aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                    qr_p, ag_p, kc, vc,
                                    sub_m, sub_pos, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                                ), "c2_attn_prep_q8");
                            } else {
                                cuda_check(fc_attn_prep_qk_store_kv(
                                    qf_p, kt_p, vt_p,
                                    aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                    qr_p, ag_p, kc, vc,
                                    sub_m, sub_pos, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                                ), "c2_attn_prep");
                            }
                            if let Some((qw, ik, rr, rp, qk_raw, q_bf16, sc, sel)) = qsa_ctx {
                                let qk_stride = (hp.indexer_n_head + 1) * hp.indexer_head_dim;
                                let q_stride = hp.indexer_n_head * hp.indexer_head_dim;
                                let ik_p = (ik.ptr as *mut u8).add(slot_i * sp.idx_k_half_bytes) as *mut u16;
                                let rr_p = (rr.ptr as *mut u8).add(slot_i * (rr.bytes / 2)) as *mut f32;
                                let rp_p = (rp.ptr as *mut u8).add(slot_i * (rp.bytes / 2)) as *mut i32;
                                let qk_p = qk_raw.as_f32().add(off * qk_stride);
                                let qb_p = (q_bf16.ptr as *mut u16).add(off * q_stride);
                                let sel_p = sel.as_i32_mut().add(off * hp.qsa_top_k_blocks());
                                cuda_check(fc_qsa_prep_and_pool(
                                    qk_p, qw.q_norm.f32_ptr(), qw.k_norm.f32_ptr(),
                                    qb_p, ik_p, rr_p, rp_p,
                                    sub_m, sub_pos, sub_pos, std::ptr::null(), std::ptr::null(),
                                    hp.rope_sections[1] as c_int, hp.rope_sections[2] as c_int,
                                    idx_nh, idx_hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                                ), "c2_qsa_prep");
                                cuda_check(fc_qsa_score_and_select(
                                    qb_p, ik_p, sc.as_f32_mut(), sel_p,
                                    sub_m, sub_pos, std::ptr::null(),
                                    s.qsa_score_stride as c_int, idx_nh, idx_hd, top_k_blocks, s.stream,
                                ), "c2_qsa_sel");
                                cuda_check(fc_attn_gqa_qsa(
                                    qr_p, ag_p, kc, vc, sel_p, ao_p,
                                    sub_m, sub_pos, std::ptr::null(), nh, nkv, hd, top_k_blocks,
                                    if use_kv_q8 { 1 } else { 0 }, if out_q8 { 1 } else { 0 }, s.stream,
                                ), "c2_attn_qsa");
                            } else if use_kv_q8 {
                                if out_q8 {
                                    cuda_check(fc_attn_gqa_causal_gated_q8_1_kvq8(
                                        qr_p, ag_p, kc, vc, ao_p,
                                        sub_m, sub_pos, nh, nkv, hd, s.stream,
                                    ), "c2_attn_gqa_q8_kvq8");
                                } else {
                                    cuda_check(fc_attn_gqa_causal_gated_kvq8(
                                        qr_p, ag_p, kc, vc, ao_p as *mut f32,
                                        sub_m, sub_pos, nh, nkv, hd, s.stream,
                                    ), "c2_attn_gqa_kvq8");
                                }
                            } else if out_q8 {
                                cuda_check(fc_attn_gqa_causal_gated_q8_1(
                                    qr_p, ag_p, kc, vc, ao_p,
                                    sub_m, sub_pos, nh, nkv, hd, s.stream,
                                ), "c2_attn_gqa_q8");
                            } else {
                                cuda_check(fc_attn_gqa_causal_gated(
                                    qr_p, ag_p, kc, vc, ao_p as *mut f32,
                                    sub_m, sub_pos, nh, nkv, hd, s.stream,
                                ), "c2_attn_gqa");
                            }
                        }
                    } else {
                        if use_kv_q8 {
                            if let Some((rope_pos_start, mrope_tyx)) = rope_override {
                                cuda_check(fc_attn_prep_qk_store_kv_mrope_q8(
                                    s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                                    aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                    s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                                    k_cache.ptr, v_cache.ptr,
                                    m, pos_start, rope_pos_start, mrope_tyx,
                                    hp.rope_sections[1] as c_int, hp.rope_sections[2] as c_int,
                                    nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                                ), "attn_prep_mrope_q8");
                            } else {
                                cuda_check(fc_attn_prep_qk_store_kv_q8(
                                    s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                                    aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                    s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                                    k_cache.ptr, v_cache.ptr,
                                    m, pos_start, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                                ), "attn_prep_q8");
                            }
                        } else if let Some((rope_pos_start, mrope_tyx)) = rope_override {
                            cuda_check(fc_attn_prep_qk_store_kv_mrope(
                                s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                                aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                                k_cache.ptr, v_cache.ptr,
                                m, pos_start, rope_pos_start, mrope_tyx,
                                hp.rope_sections[1] as c_int, hp.rope_sections[2] as c_int,
                                nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                            ), "attn_prep_mrope");
                        } else {
                            cuda_check(fc_attn_prep_qk_store_kv(
                                s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                                aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                                k_cache.ptr, v_cache.ptr,
                                m, pos_start, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                            ), "attn_prep");
                        }
                        if state_only && qsa_ctx.is_none() {
                            return;
                        }
                        if let Some((qw, ik, rr, rp, qk_raw, q_bf16, sc, sel)) = qsa_ctx {
                            let (r_pos_start, m_tyx) = rope_override.unwrap_or((pos_start, std::ptr::null()));
                            cuda_check(fc_qsa_prep_and_pool(
                                qk_raw.as_f32(), qw.q_norm.f32_ptr(), qw.k_norm.f32_ptr(),
                                q_bf16.ptr as *mut u16, ik.ptr as *mut u16,
                                rr.as_f32_mut(), rp.as_i32_mut(),
                                m, pos_start, r_pos_start, std::ptr::null(), m_tyx,
                                hp.rope_sections[1] as c_int, hp.rope_sections[2] as c_int,
                                idx_nh, idx_hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                            ), "qsa_prep");
                            if state_only {
                                return;
                            }
                            cuda_check(fc_qsa_score_and_select(
                                q_bf16.ptr as *const u16, ik.ptr as *const u16,
                                sc.as_f32_mut(), sel.as_i32_mut(),
                                m, pos_start, std::ptr::null(),
                                s.qsa_score_stride as c_int, idx_nh, idx_hd, top_k_blocks, s.stream,
                            ), "qsa_sel");
                            cuda_check(fc_attn_gqa_qsa(
                                s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                k_cache.ptr, v_cache.ptr, sel.as_i32(), s.attn_gated.ptr,
                                m, pos_start, std::ptr::null(), nh, nkv, hd, top_k_blocks,
                                if use_kv_q8 { 1 } else { 0 }, if out_q8 { 1 } else { 0 }, s.stream,
                            ), "attn_qsa");
                        } else if use_kv_q8 {
                            if out_q8 {
                                cuda_check(fc_attn_gqa_causal_gated_q8_1_kvq8(
                                    s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                    k_cache.ptr, v_cache.ptr,
                                    s.attn_gated.ptr,
                                    m, pos_start, nh, nkv, hd, s.stream,
                                ), "attn_gqa_q8_kvq8");
                            } else {
                                cuda_check(fc_attn_gqa_causal_gated_kvq8(
                                    s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                    k_cache.ptr, v_cache.ptr,
                                    s.attn_gated.as_f32_mut(),
                                    m, pos_start, nh, nkv, hd, s.stream,
                                ), "attn_gqa_kvq8");
                            }
                        } else if out_q8 {
                            cuda_check(fc_attn_gqa_causal_gated_q8_1(
                                s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                k_cache.ptr, v_cache.ptr,
                                s.attn_gated.ptr,
                                m, pos_start, nh, nkv, hd, s.stream,
                            ), "attn_gqa_q8");
                        } else {
                            cuda_check(fc_attn_gqa_causal_gated(
                                s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                k_cache.ptr, v_cache.ptr,
                                s.attn_gated.as_f32_mut(),
                                m, pos_start, nh, nkv, hd, s.stream,
                            ), "attn_gqa");
                        }
                    }
                    if m >= 16 {
                        cuda_check(fc_blas_gemm(aw.attn_output.ptr(), aw.attn_output.dt(), s.attn_gated.as_f32(), s.block_out.as_f32_mut(), m, embd, nh * hd, s.stream), "blas_attn_out");
                    } else if aw.attn_output.dt() == 8 {
                        cuda_check(fc_gemv_q8_1(aw.attn_output.ptr(), aw.attn_output.dt(), s.attn_gated.ptr, s.attn_gated.as_f32(), s.block_out.as_f32_mut(), m, embd, nh * hd, s.stream), "attn_out_q8");
                    } else {
                        cuda_check(fc_gemv(aw.attn_output.ptr(), aw.attn_output.dt(), s.attn_gated.as_f32(), s.block_out.as_f32_mut(), m, embd, nh * hd, s.stream), "attn_out");
                    }
                }
            }
            _ => unreachable!(),
        }

        unsafe {
            cuda_check(fc_hc_combine_norm_q8_1(
                s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(),
                lw.hc_ffn_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr,
                m, embd, hc, hp.rms_eps, s.stream,
            ), "hc_combine_norm_ffn");
        }

        let cur_q_ffn = Self::run_hc_mix(s, hp, &lw.hc_ffn_norm, &lw.hc_ffn_down_inject, lw.hc_ffn_inject.as_ref(), &lw.hc_ffn_up, true, s.res_hc.as_f32(), m, true, s.qx_cur.ptr);

        let n_exp = hp.n_expert as c_int;
        let top_k = hp.n_expert_used as c_int;
        let inter = hp.n_ff_exp as c_int;
        let shexp_inter = hp.n_ff_shexp as c_int;
        let g_dt = lw.ffn_gate_exps.dt();
        let u_dt = lw.ffn_up_exps.dt();
        let d_dt = lw.ffn_down_exps.dt();
        let hip_bf16_pf = cfg!(feature = "hip") && g_dt == 30 && u_dt == 30 && d_dt == 30 && embd == 2048 && inter == 512;
        let can_pf_moe = m >= 16
            && g_dt == u_dt
            && (((g_dt == 8 || g_dt == 12 || g_dt == 13) && (d_dt == 7 || d_dt == 8 || d_dt == 13 || d_dt == 14)) || hip_bf16_pf)
            && (n_exp == 256 || n_exp == 512)
            && (top_k == 8 || top_k == 10)
            && (inter == 512 || inter == 640);
        unsafe {
            let nxt_w = next_hc_norm.unwrap_or(std::ptr::null());
            #[cfg(feature = "hybrid_runtime")]
            if let (Some(ref hc_cold), Some(br)) = (&lw.hybrid_cold, hybrid) {
                use std::sync::atomic::Ordering;
                let hist_ptr = hc_cold.expert_hist_cuda.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr as *mut u32);
                if can_pf_moe {
                    cuda_check(fc_blas_gemm(lw.ffn_gate_inp.ptr(), lw.ffn_gate_inp.dt(), s.cur.as_f32(), s.router_logits.as_f32_mut(), m, n_exp, embd, s.stream), "hyb_pf_router");
                    cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "hyb_pf_q_cur");
                    cuda_check(fc_moe_router_topk(s.router_logits.as_f32(), s.expert_ids.as_i32_mut(), s.expert_wts.as_f32_mut(), m, n_exp, top_k, s.stream), "hyb_pf_topk");
                } else {
                    cuda_check(fc_gemv(lw.ffn_gate_inp.ptr(), lw.ffn_gate_inp.dt(), s.cur.as_f32(), s.router_logits.as_f32_mut(), m, n_exp, embd, s.stream), "hyb_router");
                    if !cur_q_ffn { cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "hyb_q_cur"); }
                    cuda_check(fc_moe_router_topk(s.router_logits.as_f32(), s.expert_ids.as_i32_mut(), s.expert_wts.as_f32_mut(), m, n_exp, top_k, s.stream), "hyb_topk");
                }
                let use_zc = m <= 8;
                let tx_seq_val = if use_zc {
                    let sv = if hybrid_pre_cold_only {
                        0
                    } else {
                        br.tx_seq.fetch_add(1, Ordering::Relaxed) + 1
                    };
                    cuda_check(crate::hybrid::fc_moe_split_pack_tx_zc(
                        s.expert_ids.as_i32(), s.expert_wts.as_f32(),
                        hc_cold.expert_map_cuda.as_i32(), s.qx_cur.ptr,
                        br.hot_ids_dev.as_i32_mut(), br.tx_cuda_dev,
                        hist_ptr, m, top_k, embd / 32, br.tx_seq_dev.ptr as *mut u64, s.stream,
                    ), "hyb_split_pack_tx_zc");
                    if !hybrid_pre_cold_only {
                        cuda_check(crate::hybrid::fc_stream_query(s.stream), "hyb_stream_kick_early");
                    }
                    sv
                } else {
                    cuda_check(crate::hybrid::fc_moe_split_pack_tx(
                        s.expert_ids.as_i32(), s.expert_wts.as_f32(),
                        hc_cold.expert_map_cuda.as_i32(), s.qx_cur.ptr,
                        br.hot_ids_dev.as_i32_mut(), br.tx_dev.ptr, br.tx_host,
                        hist_ptr, m, top_k, embd / 32, br.ev_tx, s.stream,
                    ), "hyb_split_pack_tx");
                    0
                };

                let t_enq0 = std::time::Instant::now();
                // Enqueue RTX 4080 hot experts + shared experts immediately so 4080 has ZERO bubble!
                if can_pf_moe {
                    cuda_check(fc_blas_dense_gate_up_swiglu(
                        lw.ffn_gate_shexp.ptr(), lw.ffn_gate_shexp.dt(),
                        lw.ffn_up_shexp.ptr(), lw.ffn_up_shexp.dt(),
                        s.cur.as_f32(), s.shexp_h.as_f32_mut(),
                        m, shexp_inter, embd, s.stream,
                    ), "hyb_pf_shexp_gu");
                    cuda_check(fc_blas_gemm(lw.ffn_down_shexp.ptr(), lw.ffn_down_shexp.dt(), s.shexp_h.as_f32(), s.shexp_out.as_f32_mut(), m, embd, shexp_inter, s.stream), "hyb_pf_shexp_dn");
                    cuda_check(crate::hybrid::fc_moe_prefill_hot_only(
                        lw.ffn_gate_exps.ptr(), g_dt,
                        lw.ffn_up_exps.ptr(), u_dt,
                        lw.ffn_down_exps.ptr(), d_dt,
                        s.cur.as_f32(), s.qx_cur.ptr, br.hot_ids_dev.as_i32(), s.expert_wts.as_f32(),
                        s.block_out.as_f32_mut(), m, top_k, embd, inter, embd, s.stream,
                    ), "hyb_pf_hot");
                } else {
                    let hyb_qh_dst = if cfg!(feature = "hip") && m <= 8 && top_k == 8 && inter == 512 && embd == 2048 && (d_dt == 8 || d_dt == 30) {
                        std::ptr::null_mut()
                    } else {
                        s.qh_moe.ptr
                    };
                    cuda_check(fc_moe_gate_up_swiglu_q8_1(
                        lw.ffn_gate_exps.ptr(), g_dt,
                        lw.ffn_up_exps.ptr(), u_dt,
                        s.qx_cur.ptr, s.cur.as_f32(), br.hot_ids_dev.as_i32(), s.moe_h.as_f32_mut(), hyb_qh_dst,
                        m, top_k, inter, embd, s.stream,
                    ), "hyb_hot_gu");
                    cuda_check(fc_dense_gate_up_swiglu_q8_1(
                        lw.ffn_gate_shexp.ptr(), lw.ffn_gate_shexp.dt(),
                        lw.ffn_up_shexp.ptr(), lw.ffn_up_shexp.dt(),
                        s.qx_cur.ptr, s.cur.as_f32(), s.shexp_h.as_f32_mut(),
                        m, shexp_inter, embd, s.stream,
                    ), "hyb_shexp_gu");
                    cuda_check(fc_gemv(lw.ffn_down_shexp.ptr(), lw.ffn_down_shexp.dt(), s.shexp_h.as_f32(), s.shexp_out.as_f32_mut(), m, embd, shexp_inter, s.stream), "hyb_shexp_dn");
                    cuda_check(fc_moe_down_hot_only_q8_1(
                        lw.ffn_down_exps.ptr(), d_dt,
                        s.qh_moe.ptr, s.moe_h.as_f32(), br.hot_ids_dev.as_i32(), s.expert_wts.as_f32(),
                        s.shexp_out.as_f32(), lw.ffn_gate_inp_shexp.f32_ptr(), s.cur.as_f32(),
                        s.shexp_scalar.as_f32_mut(), s.block_out.as_f32_mut(),
                        m, top_k, embd, inter, embd, s.stream,
                    ), "hyb_hot_dn");
                }

                if hybrid_pre_cold_only {
                    return;
                }
                br.ns_cuda_enq.fetch_add(t_enq0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                // Wait for TB5 TX arrival while 4080 is already executing hot experts, then fire 8060S cold experts in parallel!
                let t_ev0 = std::time::Instant::now();
                let n_cold = if use_zc {
                    cuda_check(crate::hybrid::fc_stream_query(s.stream), "hyb_stream_kick");
                    let packed = loop {
                        let v = std::ptr::read_volatile(br.tx_host as *const u64);
                        if (v >> 32) == tx_seq_val { break v; }
                        std::hint::spin_loop();
                    };
                    (packed & 0xFFFF_FFFF) as usize
                } else {
                    cuda_check(crate::hybrid::fc_event_sync(br.ev_tx), "hyb_ev_tx");
                    std::ptr::read_volatile(br.tx_host as *const i32) as usize
                };
                br.ns_ev_tx.fetch_add(t_ev0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let total_slots = (m as usize) * (top_k as usize);
                let l_idx = (br.total_layers.load(Ordering::Relaxed) as usize) % br.n_layers.max(1); br.record_layer_hits(l_idx, total_slots.saturating_sub(n_cold), n_cold);

                let cold_ptr = if n_cold > 0 {
                    let t_h0 = std::time::Instant::now();
                    let (off_cids, off_cwts, off_qx) = crate::hybrid::HybridBridge::tx_offsets(m as usize, top_k as usize);
                    let base = br.tx_hip_dev as *const u8;
                    if m <= 8 && br.rx_use_spin {
                        let rsv = br.rx_seq.fetch_add(1, Ordering::Relaxed) + 1;
                        crate::hybrid::hip_check(crate::hybrid::fhc_moe_cold_run_async_seq(
                            hc_cold.gate_exps.ptr, g_dt,
                            hc_cold.up_exps.ptr, u_dt,
                            hc_cold.down_exps.ptr, d_dt,
                            base.add(off_qx) as *const c_void,
                            base.add(off_cids) as *const i32,
                            base.add(off_cwts) as *const f32,
                            br.rx_hip_dev as *mut f32,
                            br.rx_seq_hip,
                            m, top_k, n_cold as c_int, embd, inter, embd,
                        ), "fhc_moe_cold_run_async_seq");
                        while std::ptr::read_volatile(br.rx_seq_host) < rsv {
                            std::hint::spin_loop();
                        }
                    } else {
                        crate::hybrid::hip_check(crate::hybrid::fhc_moe_cold_run_async(
                            hc_cold.gate_exps.ptr, g_dt,
                            hc_cold.up_exps.ptr, u_dt,
                            hc_cold.down_exps.ptr, d_dt,
                            base.add(off_qx) as *const c_void,
                            base.add(off_cids) as *const i32,
                            base.add(off_cwts) as *const f32,
                            br.rx_hip_dev as *mut f32,
                            m, top_k, n_cold as c_int, embd, inter, embd,
                        ), "fhc_moe_cold_run_async");
                        crate::hybrid::hip_check(crate::hybrid::fhc_sync(), "fhc_sync");
                    }
                    br.ns_hip_cold.fetch_add(t_h0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    if use_zc && !br.rx_use_dma {
                        br.rx_cuda_dev as *const f32
                    } else {
                        br.copy_cold_out_h2d(m as usize, hp.n_embd, s.stream);
                        br.cold_out_dev.as_f32()
                    }
                } else {
                    br.zero_cold_layers.fetch_add(1, Ordering::Relaxed);
                    std::ptr::null()
                };

                if can_pf_moe {
                    cuda_check(crate::hybrid::fc_pf_add_cold_shexp_hc_combine_norm(
                        s.block_out.as_f32_mut(), cold_ptr,
                        s.shexp_out.as_f32(), lw.ffn_gate_inp_shexp.f32_ptr(), s.cur.as_f32(),
                        s.res_hc.as_f32_mut(), s.inject.as_f32(),
                        nxt_w, s.xn.as_f32_mut(),
                        m, embd, hc, hp.rms_eps, s.stream,
                    ), "hyb_pf_combine");
                } else {
                    cuda_check(crate::hybrid::fc_add_cold_and_hc_combine_norm_q8_1(
                        s.block_out.as_f32_mut(), cold_ptr,
                        s.res_hc.as_f32_mut(), s.inject.as_f32(),
                        nxt_w, s.xn.as_f32_mut(), s.qx_xn.ptr,
                        m, embd, hc, hp.rms_eps, s.stream,
                    ), "hyb_combine");
                }
                return;
            }
            if can_pf_moe {
                cuda_check(fc_blas_gemm(lw.ffn_gate_inp.ptr(), lw.ffn_gate_inp.dt(), s.cur.as_f32(), s.router_logits.as_f32_mut(), m, n_exp, embd, s.stream), "blas_moe_router");
                cuda_check(fc_moe_router_topk(s.router_logits.as_f32(), s.expert_ids.as_i32_mut(), s.expert_wts.as_f32_mut(), m, n_exp, top_k, s.stream), "moe_router_topk");
                cuda_check(fc_blas_dense_gate_up_swiglu(
                    lw.ffn_gate_shexp.ptr(), lw.ffn_gate_shexp.dt(),
                    lw.ffn_up_shexp.ptr(), lw.ffn_up_shexp.dt(),
                    s.cur.as_f32(), s.shexp_h.as_f32_mut(),
                    m, shexp_inter, embd, s.stream,
                ), "blas_shexp_gu");
                cuda_check(fc_blas_gemm(lw.ffn_down_shexp.ptr(), lw.ffn_down_shexp.dt(), s.shexp_h.as_f32(), s.shexp_out.as_f32_mut(), m, embd, shexp_inter, s.stream), "blas_shexp_dn");
                cuda_check(fc_moe_prefill_fused(
                    lw.ffn_gate_exps.ptr(), g_dt,
                    lw.ffn_up_exps.ptr(), u_dt,
                    lw.ffn_down_exps.ptr(), d_dt,
                    s.cur.as_f32(), s.expert_ids.as_i32(), s.expert_wts.as_f32(),
                    s.shexp_out.as_f32(), lw.ffn_gate_inp_shexp.f32_ptr(),
                    s.block_out.as_f32_mut(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                    nxt_w, s.xn.as_f32_mut(),
                    m, top_k, embd, inter, embd, hc, hp.rms_eps, s.stream,
                ), "moe_prefill_fused");
            } else {
                cuda_check(fc_gemv(lw.ffn_gate_inp.ptr(), lw.ffn_gate_inp.dt(), s.cur.as_f32(), s.router_logits.as_f32_mut(), m, n_exp, embd, s.stream), "moe_router_mm");
                if !cur_q_ffn { cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "q_cur_moe"); }
                cuda_check(fc_moe_router_topk(s.router_logits.as_f32(), s.expert_ids.as_i32_mut(), s.expert_wts.as_f32_mut(), m, n_exp, top_k, s.stream), "moe_router_topk");
                let qh_dst = if cfg!(feature = "hip") && m <= 8 && top_k == 8 && inter == 512 && embd == 2048 && (d_dt == 8 || d_dt == 30) {
                    std::ptr::null_mut()
                } else {
                    s.qh_moe.ptr
                };
                cuda_check(fc_moe_gate_up_swiglu_q8_1(
                    lw.ffn_gate_exps.ptr(), g_dt,
                    lw.ffn_up_exps.ptr(), u_dt,
                    s.qx_cur.ptr, s.cur.as_f32(), s.expert_ids.as_i32(), s.moe_h.as_f32_mut(), qh_dst,
                    m, top_k, inter, embd, s.stream,
                ), "moe_gate_up");
                cuda_check(fc_dense_gate_up_swiglu_q8_1(
                    lw.ffn_gate_shexp.ptr(), lw.ffn_gate_shexp.dt(),
                    lw.ffn_up_shexp.ptr(), lw.ffn_up_shexp.dt(),
                    s.qx_cur.ptr, s.cur.as_f32(), s.shexp_h.as_f32_mut(),
                    m, shexp_inter, embd, s.stream,
                ), "shexp_gate_up");
                cuda_check(fc_gemv(lw.ffn_down_shexp.ptr(), lw.ffn_down_shexp.dt(), s.shexp_h.as_f32(), s.shexp_out.as_f32_mut(), m, embd, shexp_inter, s.stream), "shexp_down");
                cuda_check(fc_moe_down_combine_hc_norm_q8_1(
                    lw.ffn_down_exps.ptr(), d_dt,
                    s.qh_moe.ptr, s.moe_h.as_f32(), s.expert_ids.as_i32(), s.expert_wts.as_f32(),
                    s.shexp_out.as_f32(), lw.ffn_gate_inp_shexp.f32_ptr(), s.cur.as_f32(),
                    s.shexp_scalar.as_f32_mut(), s.block_out.as_f32_mut(),
                    s.res_hc.as_f32_mut(), s.inject.as_f32(),
                    nxt_w, s.xn.as_f32_mut(), s.qx_xn.ptr,
                    m, top_k, embd, inter, embd, hc, hp.rms_eps, s.stream,
                ), "moe_down_combine_hc_norm");
            }
        }
    }

    pub fn max_batch(&self) -> usize { self.s0.max_batch }

    pub fn forward(&mut self, tokens: &[i32], return_logits: bool) -> Result<(i32, Option<Vec<f32>>)> {
        self.forward_inner(tokens, return_logits, true)
    }

    pub fn forward_prefill_only(&mut self, tokens: &[i32]) -> Result<()> {
        let _ = self.forward_inner(tokens, false, false)?;
        Ok(())
    }

    fn forward_inner(&mut self, tokens: &[i32], return_logits: bool, compute_logit: bool) -> Result<(i32, Option<Vec<f32>>)> {
        assert!(!tokens.is_empty());
        assert!(tokens.len() <= self.s0.max_batch);
        assert!(self.pos + tokens.len() <= self.max_ctx);

        let batch_start = self.history_tokens.len();
        self.history_tokens.extend_from_slice(tokens);
        self.cache_keys.extend(tokens.iter().map(|&t| (t as u32) as u64));
        let m = tokens.len();

        if self.hp.ple_layer.is_some() {
            let ple_slice = unsafe {
                std::slice::from_raw_parts_mut(self.ple_host_buf.ptr as *mut f32, m * self.hp.n_embd)
            };
            ple::gather_ple_embeddings(&self.gguf, &self.hp, &self.history_tokens, batch_start, ple_slice)?;
        }

        // Fast path: M == 1 static CUDA Graph replay (2 launches total!)
        if m == 1 && self.use_graphs && !return_logits && !self.graph_s0.is_null() {
            unsafe {
                *(self.tok_host_buf.ptr as *mut i32) = tokens[0];
                *(self.pos_host_buf.ptr as *mut i32) = self.pos as i32;
                *(self.pos_host_buf.ptr as *mut i32).add(1) = self.rope_delta;
                cuda_check(fc_set_device(self.weights.stage0_dev), "g set s0");
                if !self.hop_ev.is_null() {
                    cuda_check(fc_event_record(self.hop_ev, self.s1.stream), "g ev rec s1->s0");
                    cuda_check(fc_stream_wait_event(self.s0.stream, self.hop_ev), "g ev wait s1->s0");
                }
                cuda_check(fc_graph_launch(self.graph_s0, self.s0.stream), "launch s0");
                if !self.hop_ev.is_null() {
                    cuda_check(fc_event_record(self.hop_ev, self.s0.stream), "ev rec s0");
                    cuda_check(fc_stream_wait_event(self.s1.stream, self.hop_ev), "ev wait s1");
                } else {
                    cuda_check(fc_stream_sync(self.s0.stream), "sync s0");
                    cuda_check(fc_set_device(self.weights.stage1_dev), "g set s1");
                }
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
            if !self.hop_ev.is_null() {
                cuda_check(fc_event_record(self.hop_ev, self.s1.stream), "ev rec s1->s0");
                cuda_check(fc_stream_wait_event(self.s0.stream, self.hop_ev), "ev wait s1->s0");
            }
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
            let skip_in = il > 0 && self.hp.ple_layer != Some(il);
            let next_w = if il + 1 < self.weights.split_layer && self.hp.ple_layer != Some(il + 1) {
                Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
            } else { None };
            let rope_ov = if self.rope_delta != 0 { Some((pos_start - self.rope_delta, std::ptr::null())) } else { None };
            Self::run_layer_inner_rope(
                &self.s0, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                self.ple_conv_state.as_ref(), m_i, pos_start, false, None, skip_in, next_w, rope_ov,
                LayerEnd::Full,
                #[cfg(feature = "hybrid_runtime")] self.hybrid.as_ref(),
            );
        }

        let hop_bytes = m * self.hp.hc * self.hp.n_embd * 4;
        unsafe {
            if !self.hop_ev.is_null() {
                cuda_check(fc_event_record(self.hop_ev, self.s0.stream), "ev rec hop");
                cuda_check(fc_stream_wait_event(self.s1.stream, self.hop_ev), "ev wait hop");
                cuda_check(fc_memcpy_d2d_async(self.s1.res_hc.ptr, self.s0.res_hc.ptr, hop_bytes, self.s1.stream), "hop d2d");
            } else {
                cuda_check(fc_memcpy_d2h_async(self.hop_buf.ptr, self.s0.res_hc.ptr, hop_bytes, self.s0.stream), "hop d2h");
                cuda_check(fc_stream_sync(self.s0.stream), "sync s0");
                cuda_check(fc_set_device(self.weights.stage1_dev), "set_dev s1");
                cuda_check(fc_memcpy_h2d_async(self.s1.res_hc.ptr, self.hop_buf.ptr, hop_bytes, self.s1.stream), "hop h2d");
            }
        }

        for il in self.weights.split_layer..self.hp.n_layer {
            let skip_in = il > self.weights.split_layer;
            let next_w = if il + 1 < self.hp.n_layer {
                Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
            } else if m == 1 {
                Some(self.weights.output_hc_norm.f32_ptr())
            } else { None };
            let rope_ov = if self.rope_delta != 0 { Some((pos_start - self.rope_delta, std::ptr::null())) } else { None };
            Self::run_layer_inner_rope(
                &self.s1, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                None, m_i, pos_start, false, None, skip_in, next_w, rope_ov,
                LayerEnd::for_prefill(il + 1 == self.hp.n_layer, compute_logit, m),
                #[cfg(feature = "hybrid_runtime")] self.hybrid.as_ref(),
            );
        }

        if !compute_logit {
            unsafe {
                cuda_check(fc_stream_sync(self.s1.stream), "sync s1 pf");
            }
            self.pos += m;
            return Ok((0, None));
        }

        let last_res_ptr = unsafe { self.s1.res_hc.as_f32().add((m - 1) * self.hp.hc * self.hp.n_embd) };
        Self::run_hc_mix(
            &self.s1, &self.hp,
            &self.weights.output_hc_norm, &self.weights.output_hc_down, None, &self.weights.output_hc_up,
            false, last_res_ptr, 1, m == 1, std::ptr::null_mut());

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
            self.forward_prefill_only(&tokens[offset..offset + mb])?;
            offset += mb;
        }
        self.forward(&tokens[offset..], return_logits)
    }

    pub fn stage1_stream(&self) -> *mut c_void { self.s1.stream }
    pub fn lm_head_info(&self) -> (*const c_void, c_int) { (self.weights.output.ptr(), self.weights.output.dt()) }
    pub fn target_features_ptr(&self) -> *const f32 { self.verify.as_ref().unwrap().target_features.as_f32() }

    pub fn enable_dflash_verify(&mut self, tap_layers: Vec<usize>) {
        // Verify all tap layers live on Stage 1 (split_layer <= min(tap_layers))!
        for &tl in &tap_layers {
            assert!(tl >= self.weights.split_layer, "DFlash tap layer {tl} must be >= split_layer {}", self.weights.split_layer);
        }
        let gdn_snap_s0 = DevBuf::alloc(self.weights.stage0_dev, self.gdn_pool_s0.bytes);
        let gdn_snap_s1 = DevBuf::alloc(self.weights.stage1_dev, self.gdn_pool_s1.bytes);
        let gdn_bytes_per_layer = self.hp.ssm_dt_rank * self.hp.ssm_d_state * self.hp.ssm_d_state * 4;
        let mut spec_ssm_ptrs = Vec::with_capacity(self.hp.n_layer);
        let mut idx_s0 = 0usize;
        let mut idx_s1 = 0usize;
        let mut conv_snaps = Vec::with_capacity(self.hp.n_layer);
        let mut saved_qkv_raw = Vec::with_capacity(self.hp.n_layer);
        let mut saved_qkv_conv = Vec::with_capacity(self.hp.n_layer);
        let mut saved_gate = Vec::with_capacity(self.hp.n_layer);
        let mut saved_beta = Vec::with_capacity(self.hp.n_layer);
        let mut ple_snap = None;
        let mut ple_saved_normed = None;

        for il in 0..self.hp.n_layer {
            let dev = self.weights.layers[il].dev;
            if self.hp.ple_layer == Some(il) {
                let hist = (self.hp.ple_conv_kernel - 1) * self.hp.ple_ngram_size;
                ple_snap = Some(DevBuf::alloc(dev, self.hp.hc * self.hp.n_embd * hist * 4));
                ple_saved_normed = Some(DevBuf::alloc(dev, MAX_VERIFY_M * self.hp.hc * self.hp.n_embd * 4));
            }
            if self.hp.is_recr[il] {
                let sp = if il < self.weights.split_layer {
                    let p = unsafe { (gdn_snap_s0.ptr as *mut u8).add(idx_s0 * gdn_bytes_per_layer) as *mut f32 };
                    idx_s0 += 1; p
                } else {
                    let p = unsafe { (gdn_snap_s1.ptr as *mut u8).add(idx_s1 * gdn_bytes_per_layer) as *mut f32 };
                    idx_s1 += 1; p
                };
                let qkv_dim = (2 * self.hp.ssm_n_group + self.hp.ssm_dt_rank) * self.hp.ssm_d_state;
                let total_qkvz = qkv_dim + self.hp.ssm_d_inner;
                let conv_hist = self.hp.ssm_d_conv - 1;
                let n_v = self.hp.ssm_dt_rank;
                spec_ssm_ptrs.push(Some(sp));
                conv_snaps.push(Some(DevBuf::alloc(dev, qkv_dim * conv_hist * 4)));
                saved_qkv_raw.push(Some(DevBuf::alloc(dev, MAX_VERIFY_M * total_qkvz * 4)));
                saved_qkv_conv.push(Some(DevBuf::alloc(dev, MAX_VERIFY_M * qkv_dim * 4)));
                saved_gate.push(Some(DevBuf::alloc(dev, MAX_VERIFY_M * n_v * 4)));
                saved_beta.push(Some(DevBuf::alloc(dev, MAX_VERIFY_M * n_v * 4)));
            } else {
                spec_ssm_ptrs.push(None);
                conv_snaps.push(None);
                saved_qkv_raw.push(None);
                saved_qkv_conv.push(None);
                saved_gate.push(None);
                saved_beta.push(None);
            }
        }

        let s1d = self.weights.stage1_dev;
        let verify_logits = DevBuf::alloc(s1d, MAX_VERIFY_M * self.hp.n_vocab * 4);
        let verify_argmax = DevBuf::alloc(s1d, MAX_VERIFY_M * 4);
        let verify_argmax_host = PinnedHostBuf::alloc(MAX_VERIFY_M * 4);
        let target_features = DevBuf::alloc(s1d, self.s0.max_batch * tap_layers.len() * self.hp.n_embd * 4);

        self.verify = Some(VerifyRollbackBufs {
            #[cfg(strix_halo)]
            recovery: None,
            gdn_snap_s0, gdn_snap_s1, spec_ssm_ptrs, conv_snaps, saved_qkv_raw, saved_qkv_conv, saved_gate, saved_beta,
            ple_snap, ple_saved_normed, verify_logits, verify_argmax, verify_argmax_host, target_features, tap_layers,
            #[cfg(strix_halo)]
            wide_generation: [0; 2],
            graphs_s0: [std::ptr::null_mut(); MAX_VERIFY_M + 1],
            graphs_s1: [std::ptr::null_mut(); MAX_VERIFY_M + 1],
            #[cfg(feature = "hybrid_runtime")]
            hyb_graphs: (0..9).map(|_| None).collect(),
        });
        #[cfg(strix_halo)]
        {
            let recovery = strix::Recovery::new(self, self.verify.as_ref().unwrap());
            self.verify.as_mut().unwrap().recovery = recovery;
        }
        if self.use_graphs {
            self.capture_verify8_graphs();
        }
        #[cfg(feature = "hybrid_runtime")]
        if self.hybrid.is_some()
            && self.weights.split_layer > 0
            && self.weights.split_layer < self.hp.n_layer
            && std::env::var("FERRENCE_HYBRID_GRAPHS").map_or(true, |v| v != "0")
            && self.weights.layers.iter().all(|l| l.hybrid_cold.is_some())
        {
            self.capture_hybrid_verify_graphs();
        }
    }


    fn capture_verify8_graphs(&mut self) {
        let t0 = std::time::Instant::now();
        for m in [2usize, 3, 4, 5, 6, 7, 8] {
            self.capture_verify_graph_m(m);
        }
        println!("Captured static M=2..8 Verify Graphs in {:.2} ms", t0.elapsed().as_secs_f64() * 1000.0);
    }

    fn capture_verify_graph_m(&mut self, m: usize) {
        let m_i: c_int = m as c_int;
        let embd = self.hp.n_embd as c_int;
        let hc = self.hp.hc as c_int;
        let hop_bytes = m * self.hp.hc * self.hp.n_embd * 4;

        let mut g_s0: *mut c_void = std::ptr::null_mut();
        let mut g_s1: *mut c_void = std::ptr::null_mut();
        {
            let vb = self.verify.as_ref().unwrap();
            let same_dev = self.weights.stage0_dev == self.weights.stage1_dev;
            // For a single APU the regular verifier can use s1's scratch
            // throughout. A joined capture leaves graphs_s0[m] null. Keep
            // both streams for M=16, which also uses prefill workspaces.
            let joined = cfg!(strix_halo) && same_dev && m <= 8
                && (self.s0.qsa_scores.is_none() || self.s1.qsa_scores.is_some());
            let s0 = if joined { &self.s1 } else { &self.s0 };
            // Stage 0 verify layers
            cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "v8 set s0");
            cuda_check(unsafe { fc_stream_sync(s0.stream) }, "v8 sync s0");
            cuda_check(unsafe { fc_stream_begin_capture(s0.stream) }, "v8 beg s0");
            unsafe {
                // Record GDN inputs for speculative recovery.
                if let (Some(ref ps), Some(ref pcs)) = (&vb.ple_snap, &self.ple_conv_state) {
                    cuda_check(fc_memcpy_d2d_async(ps.ptr, pcs.ptr, pcs.bytes, s0.stream), "v8 snap ple");
                }
                // V5D zero-copy: split conv_silu writes speculative conv_state directly to conv_snaps!
                cuda_check(fc_memcpy_h2d_async(s0.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, s0.stream), "v8 h2d tok");
                cuda_check(fc_memcpy_h2d_async(s0.d_pos.ptr, self.pos_host_buf.ptr, 8, s0.stream), "v8 h2d pos0");
                if self.hp.ple_layer.is_some() {
                    cuda_check(fc_memcpy_h2d_async(s0.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, s0.stream), "v8 h2d ple");
                }
                cuda_check(fc_embed_lookup_hc(
                    self.weights.tok_embd.ptr(), self.weights.tok_embd.dt(),
                    s0.tok_ids.as_i32(), s0.res_hc.as_f32_mut(),
                    m_i, embd, hc, s0.stream,
                ), "v8 emb");
            }
            for il in 0..self.weights.split_layer {
                let rec = if self.hp.is_recr[il] {
                    Some(GdnVerifyRec {
                        qkv_z: vb.saved_qkv_raw[il].as_ref().unwrap().as_f32_mut(),
                        qkv_conv: vb.saved_qkv_conv[il].as_ref().unwrap().as_f32_mut(),
                        gdn_gate: vb.saved_gate[il].as_ref().unwrap().as_f32_mut(),
                        beta: vb.saved_beta[il].as_ref().unwrap().as_f32_mut(),
                        spec_ssm_out: vb.single_spec_state(il),
                        spec_conv_out: vb.conv_snaps[il].as_ref().unwrap().as_f32_mut(),
                    })
                } else { None };
                let skip_in = il > 0 && self.hp.ple_layer != Some(il);
                let next_w = if il + 1 < self.weights.split_layer && self.hp.ple_layer != Some(il + 1) {
                    Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
                } else { None };
                Self::run_layer_inner(
                    s0, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                    self.ple_conv_state.as_ref(), m_i, 0, true, rec, skip_in, next_w,
                    #[cfg(feature = "hybrid_runtime")] None,
                );
                if self.hp.ple_layer == Some(il) {
                    if let Some(ref psv) = vb.ple_saved_normed {
                        unsafe {
                            cuda_check(fc_memcpy_d2d_async(psv.ptr, s0.ple_normed.ptr, m * self.hp.hc * self.hp.n_embd * 4, s0.stream), "v8 sv ple");
                        }
                    }
                }
            }
            if !joined {
                if !same_dev {
                    unsafe {
                        cuda_check(fc_memcpy_d2h_async(self.hop_buf.ptr, self.s0.res_hc.ptr, hop_bytes, self.s0.stream), "v8 hop d2h");
                    }
                }
                cuda_check(unsafe { fc_stream_end_capture(self.s0.stream, &mut g_s0) }, "v8 end s0");

                // Stage 1 verify graph
                cuda_check(unsafe { fc_set_device(self.weights.stage1_dev) }, "v8 set s1");
                cuda_check(unsafe { fc_stream_sync(self.s1.stream) }, "v8 sync s1");
                cuda_check(unsafe { fc_stream_begin_capture(self.s1.stream) }, "v8 beg s1");
                unsafe {
                    // V2C+V5D zero-copy: split GDN & split conv_silu write speculative state directly to snapshots!
                    if same_dev {
                        cuda_check(fc_memcpy_d2d_async(self.s1.res_hc.ptr, self.s0.res_hc.ptr, hop_bytes, self.s1.stream), "v8 hop d2d");
                    } else {
                        cuda_check(fc_memcpy_h2d_async(self.s1.res_hc.ptr, self.hop_buf.ptr, hop_bytes, self.s1.stream), "v8 hop h2d");
                    }
                    cuda_check(fc_memcpy_h2d_async(self.s1.d_pos.ptr, self.pos_host_buf.ptr, 8, self.s1.stream), "v8 h2d pos1");
                }
            }
            let n_taps = vb.tap_layers.len() as c_int;
            for il in self.weights.split_layer..self.hp.n_layer {
                if let Some(tap_idx) = vb.tap_layers.iter().position(|&x| x == il) {
                    unsafe {
                        cuda_check(fc_hc_stream_mean_tap(
                            self.s1.res_hc.as_f32(), vb.target_features.as_f32_mut(),
                            m_i, embd, hc, n_taps, tap_idx as c_int, self.s1.stream,
                        ), "v8 tap");
                    }
                }
                let rec = if self.hp.is_recr[il] {
                    Some(GdnVerifyRec {
                        qkv_z: vb.saved_qkv_raw[il].as_ref().unwrap().as_f32_mut(),
                        qkv_conv: vb.saved_qkv_conv[il].as_ref().unwrap().as_f32_mut(),
                        gdn_gate: vb.saved_gate[il].as_ref().unwrap().as_f32_mut(),
                        beta: vb.saved_beta[il].as_ref().unwrap().as_f32_mut(),
                        spec_ssm_out: vb.single_spec_state(il),
                        spec_conv_out: vb.conv_snaps[il].as_ref().unwrap().as_f32_mut(),
                    })
                } else { None };
                let skip_in = il > self.weights.split_layer;
                let next_w = if il + 1 < self.hp.n_layer {
                    Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
                } else {
                    Some(self.weights.output_hc_norm.f32_ptr())
                };
                Self::run_layer_inner(
                    &self.s1, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                    None, m_i, 0, true, rec, skip_in, next_w,
                    #[cfg(feature = "hybrid_runtime")] None,
                );
            }
            Self::run_hc_mix(
                &self.s1, &self.hp,
                &self.weights.output_hc_norm, &self.weights.output_hc_down, None, &self.weights.output_hc_up,
                false, self.s1.res_hc.as_f32(), m_i, true, std::ptr::null_mut());
            unsafe {
                cuda_check(fc_gemv(
                    self.weights.output.ptr(), self.weights.output.dt(),
                    self.s1.cur.as_f32(), vb.verify_logits.as_f32_mut(),
                    m_i, self.hp.n_vocab as c_int, embd, self.s1.stream,
                ), "v8 lm_head");
                cuda_check(fc_argmax_batch_f32(vb.verify_logits.as_f32(), vb.verify_argmax.as_i32_mut(), m_i, self.hp.n_vocab as c_int, self.s1.stream), "v8 argmax");
                cuda_check(fc_memcpy_d2h_async(vb.verify_argmax_host.ptr, vb.verify_argmax.ptr, m * 4, self.s1.stream), "v8 d2h");
            }
            cuda_check(unsafe { fc_stream_end_capture(self.s1.stream, &mut g_s1) }, "v8 end s1");
        }
        let vb = self.verify.as_mut().unwrap();
        #[cfg(strix_halo)]
        if m == 16 {
            vb.wide_generation = strix::scratch_generations(&self.weights);
        }
        vb.graphs_s0[m] = g_s0;
        vb.graphs_s1[m] = g_s1;
    }

    pub fn can_verify_m16(&self) -> bool {
        if self.verify.is_none() || self.s0.max_batch < 16 {
            return false;
        }
        // The native Strix device-position M=16 kernel is a QSA path.
        // Leave dense-only models on their usual M=2..8 verifier.
        #[cfg(strix_halo)]
        if self.layer_states.iter().any(|st| matches!(
            st, LayerState::FullAttn { idx_k_cache: None, .. }
        )) {
            return false;
        }
        #[cfg(feature = "hybrid_runtime")]
        if self.hybrid.is_some() {
            return false;
        }
        true
    }

    #[cfg(feature = "hybrid_runtime")]
    fn capture_hybrid_verify_graphs(&mut self) {
        let t0 = std::time::Instant::now();
        for m in [2usize, 3, 4, 5, 6, 7, 8] {
            let gs = self.capture_hybrid_verify_graph_m(m);
            self.verify.as_mut().unwrap().hyb_graphs[m] = Some(gs);
        }
        println!(
            "Captured Dual-HIP Per-Layer M=2..8 Verify Graphs in {:.2} ms",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }

    #[cfg(feature = "hybrid_runtime")]
    fn capture_hybrid_verify_graph_m(&self, m: usize) -> HybridVerifyGraphSet {
        let vb = self.verify.as_ref().unwrap();
        let br = self.hybrid.as_ref().unwrap();
        let m_i = m as c_int;
        let embd = self.hp.n_embd as c_int;
        let hc = self.hp.hc as c_int;
        let hop_bytes = m * self.hp.hc * self.hp.n_embd * 4;
        let same_dev = self.weights.stage0_dev == self.weights.stage1_dev;
        let cold_active_ptr: *const f32 = if !br.rx_use_dma {
            br.rx_cuda_dev as *const f32
        } else {
            br.cold_out_dev.as_f32()
        };

        let make_rec = |il: usize| -> Option<GdnVerifyRec> {
            if self.hp.is_recr[il] {
                Some(GdnVerifyRec {
                    qkv_z: vb.saved_qkv_raw[il].as_ref().unwrap().as_f32_mut(),
                    qkv_conv: vb.saved_qkv_conv[il].as_ref().unwrap().as_f32_mut(),
                    gdn_gate: vb.saved_gate[il].as_ref().unwrap().as_f32_mut(),
                    beta: vb.saved_beta[il].as_ref().unwrap().as_f32_mut(),
                    spec_ssm_out: vb.single_spec_state(il),
                    spec_conv_out: vb.conv_snaps[il].as_ref().unwrap().as_f32_mut(),
                })
            } else {
                None
            }
        };

        let emit_post_cold = |s: &StageScratch, has_cold: bool, next_w: Option<*const f32>| unsafe {
            let cptr = if has_cold { cold_active_ptr } else { std::ptr::null() };
            let nxt = next_w.unwrap_or(std::ptr::null());
            cuda_check(crate::hybrid::fc_add_cold_and_hc_combine_norm_q8_1(
                s.block_out.as_f32_mut(), cptr,
                s.res_hc.as_f32_mut(), s.inject.as_f32(),
                nxt, s.xn.as_f32_mut(), s.qx_xn.ptr,
                m_i, embd, hc, self.hp.rms_eps, s.stream,
            ), "hyb_cap_combine");
        };

        // --- Stage 0 ---
        cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "hybg set s0");
        cuda_check(unsafe { fc_stream_sync(self.s0.stream) }, "hybg sync s0");

        let mut start_s0: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_stream_begin_capture(self.s0.stream) }, "hybg beg start_s0");
        unsafe {
            if let (Some(ref ps), Some(ref pcs)) = (&vb.ple_snap, &self.ple_conv_state) {
                cuda_check(fc_memcpy_d2d_async(ps.ptr, pcs.ptr, pcs.bytes, self.s0.stream), "hybg snap ple");
            }
            cuda_check(fc_memcpy_h2d_async(self.s0.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, self.s0.stream), "hybg h2d tok");
            cuda_check(fc_memcpy_h2d_async(self.s0.d_pos.ptr, self.pos_host_buf.ptr, 8, self.s0.stream), "hybg h2d pos0");
            if self.hp.ple_layer.is_some() {
                cuda_check(fc_memcpy_h2d_async(self.s0.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, self.s0.stream), "hybg h2d ple");
            }
            cuda_check(fc_embed_lookup_hc(
                self.weights.tok_embd.ptr(), self.weights.tok_embd.dt(),
                self.s0.tok_ids.as_i32(), self.s0.res_hc.as_f32_mut(),
                m_i, embd, hc, self.s0.stream,
            ), "hybg emb");
        }
        if self.weights.split_layer > 0 {
            Self::run_layer_inner_impl(
                &self.s0, &self.hp, &self.weights.layers[0], &self.layer_states[0],
                self.ple_conv_state.as_ref(), m_i, 0, true, make_rec(0), false, None, None, None,
                Some(br), LayerEnd::BeforeCold,
            );
            if self.hp.ple_layer == Some(0) {
                if let Some(ref psv) = vb.ple_saved_normed {
                    unsafe {
                        cuda_check(fc_memcpy_d2d_async(psv.ptr, self.s0.ple_normed.ptr, m * self.hp.hc * self.hp.n_embd * 4, self.s0.stream), "hybg sv ple0");
                    }
                }
            }
        }
        cuda_check(unsafe { fc_stream_end_capture(self.s0.stream, &mut start_s0) }, "hybg end start_s0");

        let mut step_s0 = Vec::with_capacity(self.weights.split_layer.saturating_sub(1));
        for il in 1..self.weights.split_layer {
            let mut pair = [std::ptr::null_mut(); 2];
            let prev_next_w = if self.hp.ple_layer != Some(il) {
                Some(self.weights.layers[il].hc_attn_norm.f32_ptr())
            } else {
                None
            };
            let skip_in = self.hp.ple_layer != Some(il);
            for c_idx in 0..2usize {
                cuda_check(unsafe { fc_stream_begin_capture(self.s0.stream) }, "hybg beg step_s0");
                emit_post_cold(&self.s0, c_idx == 1, prev_next_w);
                Self::run_layer_inner_impl(
                    &self.s0, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                    self.ple_conv_state.as_ref(), m_i, 0, true, make_rec(il), skip_in, None, None, None,
                    Some(br), LayerEnd::BeforeCold,
                );
                if self.hp.ple_layer == Some(il) {
                    if let Some(ref psv) = vb.ple_saved_normed {
                        unsafe {
                            cuda_check(fc_memcpy_d2d_async(psv.ptr, self.s0.ple_normed.ptr, m * self.hp.hc * self.hp.n_embd * 4, self.s0.stream), "hybg sv ple");
                        }
                    }
                }
                cuda_check(unsafe { fc_stream_end_capture(self.s0.stream, &mut pair[c_idx]) }, "hybg end step_s0");
            }
            step_s0.push(pair);
        }

        let mut end_s0 = [std::ptr::null_mut(); 2];
        for c_idx in 0..2usize {
            cuda_check(unsafe { fc_stream_begin_capture(self.s0.stream) }, "hybg beg end_s0");
            if self.weights.split_layer > 0 {
                emit_post_cold(&self.s0, c_idx == 1, None);
            }
            if !same_dev {
                unsafe {
                    cuda_check(fc_memcpy_d2h_async(self.hop_buf.ptr, self.s0.res_hc.ptr, hop_bytes, self.s0.stream), "hybg hop d2h");
                }
            }
            cuda_check(unsafe { fc_stream_end_capture(self.s0.stream, &mut end_s0[c_idx]) }, "hybg end end_s0");
        }

        // --- Stage 1 ---
        cuda_check(unsafe { fc_set_device(self.weights.stage1_dev) }, "hybg set s1");
        cuda_check(unsafe { fc_stream_sync(self.s1.stream) }, "hybg sync s1");
        let n_taps = vb.tap_layers.len() as c_int;
        let sl = self.weights.split_layer;

        let mut start_s1: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_stream_begin_capture(self.s1.stream) }, "hybg beg start_s1");
        unsafe {
            if same_dev {
                cuda_check(fc_memcpy_d2d_async(self.s1.res_hc.ptr, self.s0.res_hc.ptr, hop_bytes, self.s1.stream), "hybg hop d2d");
            } else {
                cuda_check(fc_memcpy_h2d_async(self.s1.res_hc.ptr, self.hop_buf.ptr, hop_bytes, self.s1.stream), "hybg hop h2d");
            }
            cuda_check(fc_memcpy_h2d_async(self.s1.d_pos.ptr, self.pos_host_buf.ptr, 8, self.s1.stream), "hybg h2d pos1");
            if let Some(tap_idx) = vb.tap_layers.iter().position(|&x| x == sl) {
                cuda_check(fc_hc_stream_mean_tap(
                    self.s1.res_hc.as_f32(), vb.target_features.as_f32_mut(),
                    m_i, embd, hc, n_taps, tap_idx as c_int, self.s1.stream,
                ), "hybg tap_s1");
            }
        }
        Self::run_layer_inner_impl(
            &self.s1, &self.hp, &self.weights.layers[sl], &self.layer_states[sl],
            None, m_i, 0, true, make_rec(sl), false, None, None, None,
            Some(br), LayerEnd::BeforeCold,
        );
        cuda_check(unsafe { fc_stream_end_capture(self.s1.stream, &mut start_s1) }, "hybg end start_s1");

        let mut step_s1 = Vec::with_capacity(self.hp.n_layer.saturating_sub(sl + 1));
        for il in (sl + 1)..self.hp.n_layer {
            let mut pair = [std::ptr::null_mut(); 2];
            let prev_next_w = Some(self.weights.layers[il].hc_attn_norm.f32_ptr());
            let tap_opt = vb.tap_layers.iter().position(|&x| x == il);
            for c_idx in 0..2usize {
                cuda_check(unsafe { fc_stream_begin_capture(self.s1.stream) }, "hybg beg step_s1");
                emit_post_cold(&self.s1, c_idx == 1, prev_next_w);
                if let Some(tap_idx) = tap_opt {
                    unsafe {
                        cuda_check(fc_hc_stream_mean_tap(
                            self.s1.res_hc.as_f32(), vb.target_features.as_f32_mut(),
                            m_i, embd, hc, n_taps, tap_idx as c_int, self.s1.stream,
                        ), "hybg tap");
                    }
                }
                Self::run_layer_inner_impl(
                    &self.s1, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                    None, m_i, 0, true, make_rec(il), true, None, None, None,
                    Some(br), LayerEnd::BeforeCold,
                );
                cuda_check(unsafe { fc_stream_end_capture(self.s1.stream, &mut pair[c_idx]) }, "hybg end step_s1");
            }
            step_s1.push(pair);
        }

        let mut tail_s1 = [std::ptr::null_mut(); 2];
        let out_norm_w = Some(self.weights.output_hc_norm.f32_ptr());
        for c_idx in 0..2usize {
            cuda_check(unsafe { fc_stream_begin_capture(self.s1.stream) }, "hybg beg tail_s1");
            emit_post_cold(&self.s1, c_idx == 1, out_norm_w);
            Self::run_hc_mix(
                &self.s1, &self.hp,
                &self.weights.output_hc_norm, &self.weights.output_hc_down, None, &self.weights.output_hc_up,
                false, self.s1.res_hc.as_f32(), m_i, true, std::ptr::null_mut(),
            );
            unsafe {
                cuda_check(fc_gemv(
                    self.weights.output.ptr(), self.weights.output.dt(),
                    self.s1.cur.as_f32(), vb.verify_logits.as_f32_mut(),
                    m_i, self.hp.n_vocab as c_int, embd, self.s1.stream,
                ), "hybg lm_head");
                cuda_check(fc_argmax_batch_f32(vb.verify_logits.as_f32(), vb.verify_argmax.as_i32_mut(), m_i, self.hp.n_vocab as c_int, self.s1.stream), "hybg argmax");
                cuda_check(fc_memcpy_d2h_async(vb.verify_argmax_host.ptr, vb.verify_argmax.ptr, m * 4, self.s1.stream), "hybg d2h");
            }
            cuda_check(unsafe { fc_stream_end_capture(self.s1.stream, &mut tail_s1[c_idx]) }, "hybg end tail_s1");
        }

        HybridVerifyGraphSet { start_s0, step_s0, end_s0, start_s1, step_s1, tail_s1 }
    }

    #[cfg(feature = "hybrid_runtime")]
    fn run_hybrid_verify_graphed(&mut self, m: usize, pos_start: c_int) -> Vec<i32> {
        use std::sync::atomic::Ordering;
        let vb = self.verify.as_ref().unwrap();
        let gs = vb.hyb_graphs[m].as_ref().unwrap();
        let br = self.hybrid.as_ref().unwrap();
        let m_i = m as c_int;
        let top_k = self.hp.n_expert_used as c_int;
        let embd = self.hp.n_embd as c_int;
        let inter = self.hp.n_ff_exp as c_int;
        let total_slots = m * (top_k as usize);
        let sl = self.weights.split_layer;

        let bridge_layer = |il: usize, stream: *mut c_void| -> usize {
            let lw = &self.weights.layers[il];
            let hc_cold = lw.hybrid_cold.as_ref().unwrap();
            let sv = br.tx_seq.fetch_add(1, Ordering::Relaxed) + 1;
            let t_ev0 = std::time::Instant::now();
            let n_cold = unsafe {
                cuda_check(crate::hybrid::fc_stream_query(stream), "hybg_kick");
                let packed = loop {
                    let v = std::ptr::read_volatile(br.tx_host as *const u64);
                    if (v >> 32) == sv {
                        break v;
                    }
                    std::hint::spin_loop();
                };
                (packed & 0xFFFF_FFFF) as usize
            };
            br.ns_ev_tx.fetch_add(t_ev0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            br.record_layer_hits(il, total_slots.saturating_sub(n_cold), n_cold);
            if n_cold > 0 {
                let t_h0 = std::time::Instant::now();
                let (off_cids, off_cwts, off_qx) = crate::hybrid::HybridBridge::tx_offsets(m, top_k as usize);
                let base = br.tx_hip_dev as *const u8;
                unsafe {
                    if br.rx_use_spin {
                        let rsv = br.rx_seq.fetch_add(1, Ordering::Relaxed) + 1;
                        crate::hybrid::hip_check(crate::hybrid::fhc_moe_cold_run_async_seq(
                            hc_cold.gate_exps.ptr, lw.ffn_gate_exps.dt(),
                            hc_cold.up_exps.ptr, lw.ffn_up_exps.dt(),
                            hc_cold.down_exps.ptr, lw.ffn_down_exps.dt(),
                            base.add(off_qx) as *const c_void,
                            base.add(off_cids) as *const i32,
                            base.add(off_cwts) as *const f32,
                            br.rx_hip_dev as *mut f32,
                            br.rx_seq_hip,
                            m_i, top_k, n_cold as c_int, embd, inter, embd,
                        ), "hybg_cold_run_seq");
                        while std::ptr::read_volatile(br.rx_seq_host) < rsv {
                            std::hint::spin_loop();
                        }
                    } else {
                        crate::hybrid::hip_check(crate::hybrid::fhc_moe_cold_run_async(
                            hc_cold.gate_exps.ptr, lw.ffn_gate_exps.dt(),
                            hc_cold.up_exps.ptr, lw.ffn_up_exps.dt(),
                            hc_cold.down_exps.ptr, lw.ffn_down_exps.dt(),
                            base.add(off_qx) as *const c_void,
                            base.add(off_cids) as *const i32,
                            base.add(off_cwts) as *const f32,
                            br.rx_hip_dev as *mut f32,
                            m_i, top_k, n_cold as c_int, embd, inter, embd,
                        ), "hybg_cold_run");
                        crate::hybrid::hip_check(crate::hybrid::fhc_sync(), "hybg_cold_sync");
                    }
                }
                br.ns_hip_cold.fetch_add(t_h0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                if br.rx_use_dma {
                    br.copy_cold_out_h2d(m, self.hp.n_embd, stream);
                }
                1
            } else {
                br.zero_cold_layers.fetch_add(1, Ordering::Relaxed);
                0
            }
        };

        unsafe {
            *(self.pos_host_buf.ptr as *mut i32) = pos_start;
            *(self.pos_host_buf.ptr as *mut i32).add(1) = self.rope_delta;
            cuda_check(fc_set_device(self.weights.stage0_dev), "hybg run set s0");
            if !self.hop_ev.is_null() {
                cuda_check(fc_event_record(self.hop_ev, self.s1.stream), "hybg ev rec s1->s0");
                cuda_check(fc_stream_wait_event(self.s0.stream, self.hop_ev), "hybg ev wait s1->s0");
            }
            cuda_check(fc_graph_launch(gs.start_s0, self.s0.stream), "hybg launch start_s0");
            let mut prev_cold = if sl > 0 { bridge_layer(0, self.s0.stream) } else { 0 };
            for il in 1..sl {
                cuda_check(fc_graph_launch(gs.step_s0[il - 1][prev_cold], self.s0.stream), "hybg launch step_s0");
                prev_cold = bridge_layer(il, self.s0.stream);
            }
            cuda_check(fc_graph_launch(gs.end_s0[prev_cold], self.s0.stream), "hybg launch end_s0");
            if !self.hop_ev.is_null() {
                cuda_check(fc_event_record(self.hop_ev, self.s0.stream), "hybg ev rec s0->s1");
                cuda_check(fc_stream_wait_event(self.s1.stream, self.hop_ev), "hybg ev wait s0->s1");
            } else {
                cuda_check(fc_stream_sync(self.s0.stream), "hybg sync s0");
                cuda_check(fc_set_device(self.weights.stage1_dev), "hybg run set s1");
            }

            cuda_check(fc_graph_launch(gs.start_s1, self.s1.stream), "hybg launch start_s1");
            prev_cold = bridge_layer(sl, self.s1.stream);
            for il in (sl + 1)..self.hp.n_layer {
                cuda_check(fc_graph_launch(gs.step_s1[il - sl - 1][prev_cold], self.s1.stream), "hybg launch step_s1");
                prev_cold = bridge_layer(il, self.s1.stream);
            }
            cuda_check(fc_graph_launch(gs.tail_s1[prev_cold], self.s1.stream), "hybg launch tail_s1");
            cuda_check(fc_stream_sync(self.s1.stream), "hybg sync s1");

            let mut out_ids = vec![0i32; m];
            std::ptr::copy_nonoverlapping(vb.verify_argmax_host.ptr as *const i32, out_ids.as_mut_ptr(), m);
            self.pos += m;
            out_ids
        }
    }

    /// Run a chunk with feature tapping + optional rollback snapshot/recording + optional all-M argmax!
    /// Prefill a chunk of `m <= max_batch` multimodal visual embeddings `[m, n_embd]`
    /// with exact 3D IMRoPE coordinates `abs_tyx [m * 3]` and PLE image token IDs.
    pub fn forward_image_chunk(
        &mut self,
        embd_f32: &[f32],
        abs_tyx: &[i32],
        chunk_cache_keys: &[u64],
        tap_dflash: bool,
    ) -> Result<()> {
        let m = abs_tyx.len() / 3;
        assert!(m >= 1 && m <= self.s0.max_batch);
        assert_eq!(embd_f32.len(), m * self.hp.n_embd);
        assert_eq!(abs_tyx.len(), m * 3);
        assert_eq!(chunk_cache_keys.len(), m);
        assert!(self.pos + m <= self.max_ctx);

        let m_i = m as c_int;
        let pos_start = self.pos as c_int;
        let batch_start = self.history_tokens.len();
        let ple_img_tok = self.hp.ple_image_token_id;
        self.history_tokens.resize(batch_start + m, ple_img_tok);
        self.cache_keys.extend_from_slice(chunk_cache_keys);
        self.has_multimodal = true;

        if self.hp.ple_layer.is_some() {
            let ple_slice = unsafe {
                std::slice::from_raw_parts_mut(self.ple_host_buf.ptr as *mut f32, m * self.hp.n_embd)
            };
            ple::gather_ple_embeddings(&self.gguf, &self.hp, &self.history_tokens, batch_start, ple_slice)?;
        }

        // === Stage 0 ===
        cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "img s0");
        unsafe {
            if !self.hop_ev.is_null() {
                cuda_check(fc_event_record(self.hop_ev, self.s1.stream), "img ev rec s1->s0");
                cuda_check(fc_stream_wait_event(self.s0.stream, self.hop_ev), "img ev wait s1->s0");
            }
            if self.hp.ple_layer.is_some() {
                cuda_check(fc_memcpy_h2d_async(self.s0.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, self.s0.stream), "img h2d ple");
            }
            // Reuse s0.block_out [m, n_embd] as zero-extra-VRAM staging for visual embeddings!
            cuda_check(fc_memcpy_h2d(self.s0.block_out.ptr, embd_f32.as_ptr() as *const c_void, m * self.hp.n_embd * 4), "img h2d embd");
            cuda_check(fc_memcpy_h2d(self.s0.mrope_tyx.ptr, abs_tyx.as_ptr() as *const c_void, m * 3 * 4), "img h2d tyx0");
            cuda_check(fc_embed_from_f32_hc(
                self.s0.block_out.as_f32(),
                self.s0.res_hc.as_f32_mut(),
                m_i,
                self.hp.n_embd as c_int,
                self.hp.hc as c_int,
                self.s0.stream,
            ), "img emb hc");
        }
        let s0_tyx = self.s0.mrope_tyx.as_i32();
        for il in 0..self.weights.split_layer {
            let skip_in = il > 0 && self.hp.ple_layer != Some(il);
            let next_w = if il + 1 < self.weights.split_layer && self.hp.ple_layer != Some(il + 1) {
                Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
            } else { None };
            Self::run_layer_inner_rope(
                &self.s0, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                self.ple_conv_state.as_ref(), m_i, pos_start, false, None, skip_in, next_w,
                Some((0, s0_tyx)),
                LayerEnd::Full,
                #[cfg(feature = "hybrid_runtime")] self.hybrid.as_ref(),
            );
        }

        // Hop Stage 0 -> Stage 1
        let hop_bytes = m * self.hp.hc * self.hp.n_embd * 4;
        unsafe {
            if !self.hop_ev.is_null() {
                cuda_check(fc_event_record(self.hop_ev, self.s0.stream), "img ev rec");
                cuda_check(fc_stream_wait_event(self.s1.stream, self.hop_ev), "img ev wait");
                cuda_check(fc_memcpy_d2d_async(self.s1.res_hc.ptr, self.s0.res_hc.ptr, hop_bytes, self.s1.stream), "img hop d2d");
                cuda_check(fc_memcpy_d2d_async(self.s1.mrope_tyx.ptr, self.s0.mrope_tyx.ptr, m * 3 * 4, self.s1.stream), "img tyx d2d");
            } else {
                cuda_check(fc_memcpy_d2h_async(self.hop_buf.ptr, self.s0.res_hc.ptr, hop_bytes, self.s0.stream), "img hop d2h");
                cuda_check(fc_stream_sync(self.s0.stream), "img sync s0");
                cuda_check(fc_set_device(self.weights.stage1_dev), "img set s1");
                cuda_check(fc_memcpy_h2d_async(self.s1.res_hc.ptr, self.hop_buf.ptr, hop_bytes, self.s1.stream), "img hop h2d");
                cuda_check(fc_memcpy_h2d(self.s1.mrope_tyx.ptr, abs_tyx.as_ptr() as *const c_void, m * 3 * 4), "img h2d tyx1");
            }
        }

        // === Stage 1 ===
        let s1_tyx = self.s1.mrope_tyx.as_i32();
        for il in self.weights.split_layer..self.hp.n_layer {
            if tap_dflash {
                if let Some(ref vb) = self.verify {
                    let n_taps = vb.tap_layers.len() as c_int;
                    if let Some(tap_idx) = vb.tap_layers.iter().position(|&x| x == il) {
                        unsafe {
                            cuda_check(fc_hc_stream_mean_tap(
                                self.s1.res_hc.as_f32(), vb.target_features.as_f32_mut(),
                                m_i, self.hp.n_embd as c_int, self.hp.hc as c_int, n_taps, tap_idx as c_int, self.s1.stream,
                            ), "img df tap");
                        }
                    }
                }
            }
            let skip_in = il > self.weights.split_layer;
            let next_w = if il + 1 < self.hp.n_layer {
                Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
            } else { None };
            Self::run_layer_inner_rope(
                &self.s1, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                None, m_i, pos_start, false, None, skip_in, next_w,
                Some((0, s1_tyx)),
                LayerEnd::Full,
                #[cfg(feature = "hybrid_runtime")] self.hybrid.as_ref(),
            );
        }
        unsafe {
            cuda_check(fc_stream_sync(self.s1.stream), "img prefill sync");
        }
        self.pos += m;
        Ok(())
    }

    pub fn forward_dflash_prefill_only(&mut self, tokens: &[i32]) -> Result<()> {
        let _ = self.forward_dflash_inner(tokens, false, false, false)?;
        Ok(())
    }

    pub fn forward_dflash_step(
        &mut self,
        tokens: &[i32],
        snapshot_and_record: bool,
        all_logits_argmax: bool,
    ) -> Result<Vec<i32>> {
        self.forward_dflash_inner(tokens, snapshot_and_record, all_logits_argmax, true)
    }

    fn forward_dflash_inner(
        &mut self,
        tokens: &[i32],
        snapshot_and_record: bool,
        all_logits_argmax: bool,
        compute_logit: bool,
    ) -> Result<Vec<i32>> {
        let m = tokens.len();
        assert!(m >= 1 && m <= self.s0.max_batch);
        assert!(self.pos + m <= self.max_ctx);
        let m_i = m as c_int;
        let pos_start = self.pos as c_int;

        let batch_start = self.history_tokens.len();
        self.history_tokens.extend_from_slice(tokens);
        self.cache_keys.extend(tokens.iter().map(|&t| (t as u32) as u64));

        if self.hp.ple_layer.is_some() {
            let ple_slice = unsafe {
                std::slice::from_raw_parts_mut(self.ple_host_buf.ptr as *mut f32, m * self.hp.n_embd)
            };
            ple::gather_ple_embeddings(&self.gguf, &self.hp, &self.history_tokens, batch_start, ple_slice)?;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), self.tok_host_buf.ptr as *mut i32, m);
        }

        // A larger request can replace the prefill scratch used by M=16.
        // Run the normal eager step and recapture once after a resize.
        #[cfg(strix_halo)]
        if m == 16 && snapshot_and_record && all_logits_argmax {
            self.verify.as_mut().unwrap().invalidate_stale_wide_graphs(&self.weights);
        }
        let vb = self.verify.as_ref().expect("call enable_dflash_verify first");

        // Fast path A: Dual-HIP Per-Layer Captured Verify Graphs (M=2..8, ~41 launches vs ~870 eager!)
        #[cfg(feature = "hybrid_runtime")]
        if m >= 2 && m <= 8 && snapshot_and_record && all_logits_argmax && vb.hyb_graphs[m].is_some() {
            return Ok(self.run_hybrid_verify_graphed(m, pos_start));
        }

        // Fast path B. All-hot verification takes one joined graph or two stage graphs.
        if m <= MAX_VERIFY_M && snapshot_and_record && all_logits_argmax && !vb.graphs_s1[m].is_null() {
            unsafe {
                *(self.pos_host_buf.ptr as *mut i32) = pos_start;
                *(self.pos_host_buf.ptr as *mut i32).add(1) = self.rope_delta;
                cuda_check(fc_set_device(self.weights.stage0_dev), "vml set s0");
                if cfg!(strix_halo) && vb.graphs_s0[m].is_null() {
                    // Stage 0 recovery may still be in flight on its own stream.
                    cuda_check(fc_event_record(self.hop_ev, self.s0.stream), "join verify record");
                    cuda_check(fc_stream_wait_event(self.s1.stream, self.hop_ev), "join verify wait");
                } else {
                    if !self.hop_ev.is_null() {
                        cuda_check(fc_event_record(self.hop_ev, self.s1.stream), "vml ev rec s1->s0");
                        cuda_check(fc_stream_wait_event(self.s0.stream, self.hop_ev), "vml ev wait s1->s0");
                    }
                    cuda_check(fc_graph_launch(vb.graphs_s0[m], self.s0.stream), "vml s0");
                    if !self.hop_ev.is_null() {
                        cuda_check(fc_event_record(self.hop_ev, self.s0.stream), "vml ev rec");
                        cuda_check(fc_stream_wait_event(self.s1.stream, self.hop_ev), "vml ev wait");
                    } else {
                        cuda_check(fc_stream_sync(self.s0.stream), "vml sync s0");
                        cuda_check(fc_set_device(self.weights.stage1_dev), "vml set s1");
                    }
                }
                cuda_check(fc_graph_launch(vb.graphs_s1[m], self.s1.stream), "vml s1");
                cuda_check(fc_stream_sync(self.s1.stream), "vml sync s1");
                let mut out_ids = vec![0i32; m];
                std::ptr::copy_nonoverlapping(vb.verify_argmax_host.ptr as *const i32, out_ids.as_mut_ptr(), m);
                self.pos += m;
                return Ok(out_ids);
            }
        }

        // Snapshot Stage 0 & Stage 1 states before running verify block!
        if snapshot_and_record {
            unsafe {
                cuda_check(fc_set_device(self.weights.stage0_dev), "snap s0");
                // Record GDN inputs for speculative recovery.
                if let (Some(ref ps), Some(ref pcs)) = (&vb.ple_snap, &self.ple_conv_state) {
                    cuda_check(fc_memcpy_d2d_async(ps.ptr, pcs.ptr, pcs.bytes, self.s0.stream), "snap ple");
                }
                // V5D zero-copy: split conv_silu writes speculative conv_state directly to conv_snaps
            }
        }

        // Use the same attention reduction on the eager M=16 step as on
        // every graph replay. Host-position M=16 selects prefill instead.
        let wide_pos = cfg!(strix_halo) && m == 16 && snapshot_and_record
            && all_logits_argmax && self.can_verify_m16();

        // === Stage 0 ===
        cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "df s0");
        unsafe {
            if !self.hop_ev.is_null() {
                cuda_check(fc_event_record(self.hop_ev, self.s1.stream), "df ev rec s1->s0");
                cuda_check(fc_stream_wait_event(self.s0.stream, self.hop_ev), "df ev wait s1->s0");
            }
            if wide_pos {
                *(self.pos_host_buf.ptr as *mut i32) = pos_start;
                *(self.pos_host_buf.ptr as *mut i32).add(1) = self.rope_delta;
                cuda_check(fc_memcpy_h2d_async(self.s0.d_pos.ptr, self.pos_host_buf.ptr, 8, self.s0.stream), "M=16 position 0");
            }
            cuda_check(fc_memcpy_h2d_async(self.s0.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, self.s0.stream), "df h2d tok");
            if self.hp.ple_layer.is_some() {
                cuda_check(fc_memcpy_h2d_async(self.s0.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, self.s0.stream), "df h2d ple");
            }
            cuda_check(fc_embed_lookup_hc(
                self.weights.tok_embd.ptr(), self.weights.tok_embd.dt(),
                self.s0.tok_ids.as_i32(), self.s0.res_hc.as_f32_mut(),
                m_i, self.hp.n_embd as c_int, self.hp.hc as c_int, self.s0.stream,
            ), "df emb");
        }
        for il in 0..self.weights.split_layer {
            let rec = if snapshot_and_record && self.hp.is_recr[il] {
                Some(GdnVerifyRec {
                    qkv_z: vb.saved_qkv_raw[il].as_ref().unwrap().as_f32_mut(),
                    qkv_conv: vb.saved_qkv_conv[il].as_ref().unwrap().as_f32_mut(),
                    gdn_gate: vb.saved_gate[il].as_ref().unwrap().as_f32_mut(),
                    beta: vb.saved_beta[il].as_ref().unwrap().as_f32_mut(),
                    spec_ssm_out: vb.single_spec_state(il),
                    spec_conv_out: vb.conv_snaps[il].as_ref().unwrap().as_f32_mut(),
                })
            } else { None };
            let skip_in = il > 0 && self.hp.ple_layer != Some(il);
            let next_w = if il + 1 < self.weights.split_layer && self.hp.ple_layer != Some(il + 1) {
                Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
            } else { None };
            let rope_ov = if self.rope_delta != 0 { Some((pos_start - self.rope_delta, std::ptr::null())) } else { None };
            Self::run_layer_inner_rope(
                &self.s0, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                self.ple_conv_state.as_ref(), m_i, pos_start, wide_pos, rec, skip_in, next_w, rope_ov,
                LayerEnd::Full,
                #[cfg(feature = "hybrid_runtime")] self.hybrid.as_ref(),
            );
            if snapshot_and_record && self.hp.ple_layer == Some(il) {
                if let Some(ref psv) = vb.ple_saved_normed {
                    unsafe {
                        cuda_check(fc_memcpy_d2d_async(psv.ptr, self.s0.ple_normed.ptr, m * self.hp.hc * self.hp.n_embd * 4, self.s0.stream), "save ple_n");
                    }
                }
            }
        }

        let hop_bytes = m * self.hp.hc * self.hp.n_embd * 4;
        unsafe {
            if !self.hop_ev.is_null() {
                cuda_check(fc_event_record(self.hop_ev, self.s0.stream), "df ev rec");
                cuda_check(fc_stream_wait_event(self.s1.stream, self.hop_ev), "df ev wait");
                cuda_check(fc_memcpy_d2d_async(self.s1.res_hc.ptr, self.s0.res_hc.ptr, hop_bytes, self.s1.stream), "df hop d2d");
            } else {
                cuda_check(fc_memcpy_d2h_async(self.hop_buf.ptr, self.s0.res_hc.ptr, hop_bytes, self.s0.stream), "df hop d2h");
                cuda_check(fc_stream_sync(self.s0.stream), "df sync s0");
                cuda_check(fc_set_device(self.weights.stage1_dev), "df set s1");
                cuda_check(fc_memcpy_h2d_async(self.s1.res_hc.ptr, self.hop_buf.ptr, hop_bytes, self.s1.stream), "df hop h2d");
            }
            if wide_pos {
                cuda_check(fc_memcpy_h2d_async(self.s1.d_pos.ptr, self.pos_host_buf.ptr, 8, self.s1.stream), "M=16 position 1");
            }
        }

        // === Stage 1 (with target feature tapping at tap_layers BEFORE each tapped layer!) ===
        let n_taps = vb.tap_layers.len() as c_int;
        for il in self.weights.split_layer..self.hp.n_layer {
            if let Some(tap_idx) = vb.tap_layers.iter().position(|&x| x == il) {
                unsafe {
                    cuda_check(fc_hc_stream_mean_tap(
                        self.s1.res_hc.as_f32(), vb.target_features.as_f32_mut(),
                        m_i, self.hp.n_embd as c_int, self.hp.hc as c_int, n_taps, tap_idx as c_int, self.s1.stream,
                    ), "df tap");
                }
            }
            let rec = if snapshot_and_record && self.hp.is_recr[il] {
                Some(GdnVerifyRec {
                    qkv_z: vb.saved_qkv_raw[il].as_ref().unwrap().as_f32_mut(),
                    qkv_conv: vb.saved_qkv_conv[il].as_ref().unwrap().as_f32_mut(),
                    gdn_gate: vb.saved_gate[il].as_ref().unwrap().as_f32_mut(),
                    beta: vb.saved_beta[il].as_ref().unwrap().as_f32_mut(),
                    spec_ssm_out: vb.single_spec_state(il),
                    spec_conv_out: vb.conv_snaps[il].as_ref().unwrap().as_f32_mut(),
                })
            } else { None };
            let skip_in = il > self.weights.split_layer;
            let next_w = if il + 1 < self.hp.n_layer {
                Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
            } else if all_logits_argmax || m == 1 {
                Some(self.weights.output_hc_norm.f32_ptr())
            } else { None };
            let rope_ov = if self.rope_delta != 0 { Some((pos_start - self.rope_delta, std::ptr::null())) } else { None };
            Self::run_layer_inner_rope(
                &self.s1, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                None, m_i, pos_start, wide_pos, rec, skip_in, next_w, rope_ov,
                LayerEnd::for_prefill(il + 1 == self.hp.n_layer, compute_logit || all_logits_argmax || snapshot_and_record, m),
                #[cfg(feature = "hybrid_runtime")] self.hybrid.as_ref(),
            );
        }

        // Final output_hc + LM head + argmax (either all M tokens for verify, or last token only for prefill!)
        let mut out_ids = if all_logits_argmax { vec![0i32; m] } else { vec![0i32; 1] };
        if all_logits_argmax {
            Self::run_hc_mix(
                &self.s1, &self.hp,
                &self.weights.output_hc_norm, &self.weights.output_hc_down, None, &self.weights.output_hc_up,
                false, self.s1.res_hc.as_f32(), m_i, true, std::ptr::null_mut());
            unsafe {
                cuda_check(fc_gemv(
                    self.weights.output.ptr(), self.weights.output.dt(),
                    self.s1.cur.as_f32(), vb.verify_logits.as_f32_mut(),
                    m_i, self.hp.n_vocab as c_int, self.hp.n_embd as c_int, self.s1.stream,
                ), "verify lm_head");
                cuda_check(fc_argmax_batch_f32(vb.verify_logits.as_f32(), vb.verify_argmax.as_i32_mut(), m_i, self.hp.n_vocab as c_int, self.s1.stream), "verify argmax");
                cuda_check(fc_memcpy_d2h_async(vb.verify_argmax_host.ptr, vb.verify_argmax.ptr, m * 4, self.s1.stream), "verify d2h");
                cuda_check(fc_stream_sync(self.s1.stream), "verify sync");
                std::ptr::copy_nonoverlapping(vb.verify_argmax_host.ptr as *const i32, out_ids.as_mut_ptr(), m);
            }
        } else if !compute_logit {
            unsafe {
                cuda_check(fc_stream_sync(self.s1.stream), "df prefill sync");
            }
        } else {
            let last_res_ptr = unsafe { self.s1.res_hc.as_f32().add((m - 1) * self.hp.hc * self.hp.n_embd) };
            Self::run_hc_mix(
                &self.s1, &self.hp,
                &self.weights.output_hc_norm, &self.weights.output_hc_down, None, &self.weights.output_hc_up,
                false, last_res_ptr, 1, m == 1, std::ptr::null_mut());
            let logits_buf = self.s1.logits.as_ref().unwrap();
            let argmax_buf = self.s1.argmax_out.as_ref().unwrap();
            unsafe {
                cuda_check(fc_gemv(
                    self.weights.output.ptr(), self.weights.output.dt(),
                    self.s1.cur.as_f32(), logits_buf.as_f32_mut(),
                    1, self.hp.n_vocab as c_int, self.hp.n_embd as c_int, self.s1.stream,
                ), "prefill lm_head");
                cuda_check(fc_argmax_f32(logits_buf.as_f32(), argmax_buf.as_i32_mut(), self.hp.n_vocab as c_int, self.s1.stream), "prefill argmax");
                cuda_check(fc_memcpy_d2h_async(self.next_tok_host_buf.ptr, argmax_buf.ptr, 4, self.s1.stream), "prefill d2h");
                cuda_check(fc_stream_sync(self.s1.stream), "prefill sync");
                out_ids[0] = *(self.next_tok_host_buf.ptr as *const i32);
            }
        }

        self.pos += m;
        if m == 16 && self.use_graphs && snapshot_and_record && all_logits_argmax && self.can_verify_m16() {
            let needs_cap = self.verify.as_ref().map_or(false, |v| v.graphs_s0[16].is_null());
            if needs_cap {
                self.capture_verify_graph_m(16);
            }
        }
        Ok(out_ids)
    }

    /// Extract strided GPU top-512 candidates from `self.s1.logits` (after prefill last-token step).
    pub fn extract_prefill_topk(&self) -> (Vec<f32>, Vec<i32>) {
        let logits_buf = self.s1.logits.as_ref().expect("stage1 logits buffer missing");
        let n = TOPK_CANDIDATES;
        let mut vals = vec![0.0f32; n];
        let mut ids = vec![-1i32; n];
        unsafe {
            cuda_check(fc_set_device(self.weights.stage1_dev), "topk prefill set_dev");
            cuda_check(
                fc_topk_candidates_batch_f32(
                    logits_buf.as_f32(),
                    self.topk_vals_dev.as_f32_mut(),
                    self.topk_ids_dev.as_i32_mut(),
                    1,
                    self.hp.n_vocab as c_int,
                    self.s1.stream,
                ),
                "topk prefill kernel",
            );
            cuda_check(fc_memcpy_d2h_async(self.topk_vals_host.ptr, self.topk_vals_dev.ptr, n * 4, self.s1.stream), "topk prefill d2h vals");
            cuda_check(fc_memcpy_d2h_async(self.topk_ids_host.ptr, self.topk_ids_dev.ptr, n * 4, self.s1.stream), "topk prefill d2h ids");
            cuda_check(fc_stream_sync(self.s1.stream), "topk prefill sync");
            std::ptr::copy_nonoverlapping(self.topk_vals_host.ptr as *const f32, vals.as_mut_ptr(), n);
            std::ptr::copy_nonoverlapping(self.topk_ids_host.ptr as *const i32, ids.as_mut_ptr(), n);
        }
        (vals, ids)
    }

    /// Extract strided GPU top-512 candidates per row from `vb.verify_logits` (`m` in 1..=16).
    pub fn extract_verify_topk(&self, m: usize) -> (Vec<f32>, Vec<i32>) {
        assert!(m >= 1 && m <= MAX_VERIFY_M);
        let vb = self.verify.as_ref().expect("call enable_dflash_verify first");
        let n = m * TOPK_CANDIDATES;
        let mut vals = vec![0.0f32; n];
        let mut ids = vec![-1i32; n];
        unsafe {
            cuda_check(fc_set_device(self.weights.stage1_dev), "topk verify set_dev");
            cuda_check(
                fc_topk_candidates_batch_f32(
                    vb.verify_logits.as_f32(),
                    self.topk_vals_dev.as_f32_mut(),
                    self.topk_ids_dev.as_i32_mut(),
                    m as c_int,
                    self.hp.n_vocab as c_int,
                    self.s1.stream,
                ),
                "topk verify kernel",
            );
            cuda_check(fc_memcpy_d2h_async(self.topk_vals_host.ptr, self.topk_vals_dev.ptr, n * 4, self.s1.stream), "topk verify d2h vals");
            cuda_check(fc_memcpy_d2h_async(self.topk_ids_host.ptr, self.topk_ids_dev.ptr, n * 4, self.s1.stream), "topk verify d2h ids");
            cuda_check(fc_stream_sync(self.s1.stream), "topk verify sync");
            std::ptr::copy_nonoverlapping(self.topk_vals_host.ptr as *const f32, vals.as_mut_ptr(), n);
            std::ptr::copy_nonoverlapping(self.topk_ids_host.ptr as *const i32, ids.as_mut_ptr(), n);
        }
        (vals, ids)
    }

    /// Rare exact fallback: read full FP32 logits `[n_vocab]` from `self.s1.logits`.
    pub fn read_prefill_logits(&self) -> Vec<f32> {
        let logits_buf = self.s1.logits.as_ref().expect("stage1 logits buffer missing");
        let mut out = vec![0.0f32; self.hp.n_vocab];
        unsafe {
            cuda_check(fc_set_device(self.weights.stage1_dev), "read prefill logits dev");
            cuda_check(fc_memcpy_d2h(out.as_mut_ptr() as *mut c_void, logits_buf.ptr, self.hp.n_vocab * 4), "read prefill logits d2h");
        }
        out
    }

    /// Rare exact fallback: read one full FP32 row `[n_vocab]` from `vb.verify_logits`.
    pub fn read_verify_logits_row(&self, row: usize) -> Vec<f32> {
        assert!(row < MAX_VERIFY_M);
        let vb = self.verify.as_ref().expect("call enable_dflash_verify first");
        let mut out = vec![0.0f32; self.hp.n_vocab];
        unsafe {
            cuda_check(fc_set_device(self.weights.stage1_dev), "read verify row dev");
            let src = vb.verify_logits.as_f32().add(row * self.hp.n_vocab) as *const c_void;
            cuda_check(fc_memcpy_d2h(out.as_mut_ptr() as *mut c_void, src, self.hp.n_vocab * 4), "read verify row d2h");
        }
        out
    }

    /// Keep one verified prefix and discard any uncommitted rows.
    pub fn rollback_verify(&mut self, block_len: usize, n_commit: usize) {
        assert!((1..=block_len).contains(&n_commit));
        let vb = self.verify.as_ref().unwrap();
        if n_commit == block_len {
            #[cfg(strix_halo)]
            if let Some(ref recovery) = vb.recovery {
                recovery.apply(self, n_commit);
                return;
            }
            // All accepted: commit speculative GDN + conv states into main states async!
            unsafe {
                cuda_check(fc_set_device(self.weights.stage0_dev), "cm s0");
                cuda_check(fc_memcpy_d2d_async(self.gdn_pool_s0.ptr, vb.gdn_snap_s0.ptr, self.gdn_pool_s0.bytes, self.s0.stream), "cm gdn0");
                for il in 0..self.weights.split_layer {
                    if let (LayerState::Gdn { conv_state, .. }, Some(ref csnap)) = (&self.layer_states[il], &vb.conv_snaps[il]) {
                        cuda_check(fc_memcpy_d2d_async(conv_state.ptr, csnap.ptr, conv_state.bytes, self.s0.stream), "cm conv0");
                    }
                }
                cuda_check(fc_set_device(self.weights.stage1_dev), "cm s1");
                cuda_check(fc_memcpy_d2d_async(self.gdn_pool_s1.ptr, vb.gdn_snap_s1.ptr, self.gdn_pool_s1.bytes, self.s1.stream), "cm gdn1");
                for il in self.weights.split_layer..self.hp.n_layer {
                    if let (LayerState::Gdn { conv_state, .. }, Some(ref csnap)) = (&self.layer_states[il], &vb.conv_snaps[il]) {
                        cuda_check(fc_memcpy_d2d_async(conv_state.ptr, csnap.ptr, conv_state.bytes, self.s1.stream), "cm conv1");
                    }
                }
            }
            return;
        }
        let drop_n = block_len - n_commit;
        self.pos -= drop_n;
        self.history_tokens.truncate(self.history_tokens.len() - drop_n);
        self.cache_keys.truncate(self.cache_keys.len() - drop_n);

        let nc = n_commit as c_int;
        let n_k = self.hp.ssm_n_group as c_int;
        let n_v = self.hp.ssm_dt_rank as c_int;
        let hd = self.hp.ssm_d_state as c_int;
        let hc_dim = (self.hp.hc * self.hp.n_embd) as c_int;
        let ple_hist = ((self.hp.ple_conv_kernel.saturating_sub(1)) * self.hp.ple_ngram_size) as c_int;
        let qkv_dim = ((2 * self.hp.ssm_n_group + self.hp.ssm_dt_rank) * self.hp.ssm_d_state) as c_int;
        let conv_hist = (self.hp.ssm_d_conv.saturating_sub(1)) as c_int;
        let total_qkvz = qkv_dim + (self.hp.ssm_d_inner as c_int);

        unsafe {
            // Stage 0 replay n_commit steps (ZERO 30MB gdn_pool restore copy!)
            cuda_check(fc_set_device(self.weights.stage0_dev), "rb s0");
            if let (Some(ref ps), Some(ref pcs), Some(ref psv)) = (&vb.ple_snap, &self.ple_conv_state, &vb.ple_saved_normed) {
                cuda_check(fc_memcpy_d2d_async(pcs.ptr, ps.ptr, pcs.bytes, self.s0.stream), "rb ple");
                cuda_check(fc_conv_state_advance(pcs.as_f32_mut(), psv.as_f32(), nc, hc_dim, ple_hist, hc_dim, self.s0.stream), "rb ple adv");
            }
            #[cfg(strix_halo)]
            if let Some(ref recovery) = vb.recovery {
                recovery.apply(self, n_commit);
                return;
            }
            for il in 0..self.weights.split_layer {
                if let LayerState::Gdn { conv_state, ssm_ptr } = &self.layer_states[il] {
                    // V5D zero-copy: conv_state was untouched during verify!
                    cuda_check(fc_conv_state_advance(conv_state.as_f32_mut(), vb.saved_qkv_raw[il].as_ref().unwrap().as_f32(), nc, qkv_dim, conv_hist, total_qkvz, self.s0.stream), "rb cadv0");
                    cuda_check(fc_gdn_recurrence(
                        vb.saved_qkv_conv[il].as_ref().unwrap().as_f32(),
                        vb.saved_gate[il].as_ref().unwrap().as_f32(),
                        vb.saved_beta[il].as_ref().unwrap().as_f32(),
                        *ssm_ptr, self.s0.gdn_out.as_f32_mut(), nc, n_k, n_v, hd, self.s0.stream,
                    ), "rb gdn_rep0");
                }
            }

            // Stage 1 restore + replay n_commit steps (runs concurrently with Stage 0!)
            cuda_check(fc_set_device(self.weights.stage1_dev), "rb s1");
            // ZERO 30MB gdn_pool_s1 restore copy!
            for il in self.weights.split_layer..self.hp.n_layer {
                if let LayerState::Gdn { conv_state, ssm_ptr } = &self.layer_states[il] {
                    // V5D zero-copy: conv_state was untouched during verify!
                    cuda_check(fc_conv_state_advance(conv_state.as_f32_mut(), vb.saved_qkv_raw[il].as_ref().unwrap().as_f32(), nc, qkv_dim, conv_hist, total_qkvz, self.s1.stream), "rb cadv1");
                    cuda_check(fc_gdn_recurrence(
                        vb.saved_qkv_conv[il].as_ref().unwrap().as_f32(),
                        vb.saved_gate[il].as_ref().unwrap().as_f32(),
                        vb.saved_beta[il].as_ref().unwrap().as_f32(),
                        *ssm_ptr, self.s1.gdn_out.as_f32_mut(), nc, n_k, n_v, hd, self.s1.stream,
                    ), "rb gdn_rep1");
                }
            }
            // V7E: Zero-sync async rollback! Stage0 runs in parallel with Stage1 rb + inject_context + draft_block!
            // Both s0.stream and s1.stream are strict FIFO streams, so subsequent launches wait automatically on GPU.
        }
    }

    pub fn target_features_ptr_at(&self, tok_offset: usize) -> *const f32 {
        let vb = self.verify.as_ref().expect("call enable_dflash_verify first");
        unsafe { vb.target_features.as_f32().add(tok_offset * vb.tap_layers.len() * self.hp.n_embd) }
    }

    pub fn c2_max_ctx(&self) -> usize {
        self.vram_ctx / 2
    }

    pub fn slot1_pos(&self) -> usize {
        self.c2_slot.as_ref().map_or(0, |c| c.pos)
    }

    /// Lazily allocate Slot-1 GDN/conv state (0 extra Attention KV VRAM: shares [max_ctx/2..max_ctx)!).
    pub fn ensure_c2_slot(&mut self) -> bool {
        if self.c2_slot.is_some() {
            return true;
        }
        if self.vram_ctx < 64 {
            return false;
        }
        let gdn_bytes_per_layer = self.hp.ssm_dt_rank * self.hp.ssm_d_state * self.hp.ssm_d_state * 4;
        let qkv_dim = (2 * self.hp.ssm_n_group + self.hp.ssm_dt_rank) * self.hp.ssm_d_state;
        let conv_bytes = qkv_dim * self.hp.ssm_d_conv.saturating_sub(1) * 4;
        let n_gdn_s0 = (0..self.weights.split_layer).filter(|&il| self.hp.is_recr[il]).count();
        let n_gdn_s1 = (self.weights.split_layer..self.hp.n_layer).filter(|&il| self.hp.is_recr[il]).count();
        let needed_s0 = n_gdn_s0 * (gdn_bytes_per_layer + conv_bytes);
        let needed_s1 = n_gdn_s1 * (gdn_bytes_per_layer + conv_bytes);

        #[cfg(feature = "hybrid_runtime")]
        {
            let mut free_b: usize = 0;
            let mut total_b: usize = 0;
            if unsafe { crate::hybrid::fc_mem_info(self.weights.stage0_dev, &mut free_b, &mut total_b) } == 0 {
                // Keep >= 160 MiB safety margin (including 10.3 MiB DFlash2 slot1 KV)
                let total_need = needed_s0 + needed_s1 + 16 * 1024 * 1024;
                if free_b < total_need + 160 * 1024 * 1024 {
                    eprintln!(
                        "[C2] Skipping lazy Slot-1 alloc: free VRAM {:.1} MiB < need {:.1} + 160 MiB margin",
                        free_b as f64 / 1048576.0, total_need as f64 / 1048576.0
                    );
                    return false;
                }
            }
        }

        let gdn_pool_s0 = DevBuf::alloc_zero(self.weights.stage0_dev, (n_gdn_s0 * gdn_bytes_per_layer).max(16));
        let gdn_pool_s1 = DevBuf::alloc_zero(self.weights.stage1_dev, (n_gdn_s1 * gdn_bytes_per_layer).max(16));
        let mut conv_states = Vec::with_capacity(self.hp.n_layer);
        let mut ssm_ptrs = Vec::with_capacity(self.hp.n_layer);
        let mut idx_s0 = 0usize;
        let mut idx_s1 = 0usize;
        for il in 0..self.hp.n_layer {
            if self.hp.is_recr[il] {
                let dev = self.weights.layers[il].dev;
                conv_states.push(Some(DevBuf::alloc_zero(dev, conv_bytes)));
                let p = if il < self.weights.split_layer {
                    let ptr = unsafe { (gdn_pool_s0.ptr as *mut u8).add(idx_s0 * gdn_bytes_per_layer) as *mut f32 };
                    idx_s0 += 1;
                    ptr
                } else {
                    let ptr = unsafe { (gdn_pool_s1.ptr as *mut u8).add(idx_s1 * gdn_bytes_per_layer) as *mut f32 };
                    idx_s1 += 1;
                    ptr
                };
                ssm_ptrs.push(Some(p));
            } else {
                conv_states.push(None);
                ssm_ptrs.push(None);
            }
        }
        println!(
            "[C2] Allocated Slot-1 GDN/conv state ({:.1} MiB total, 0 extra KV VRAM — split 128K+128K)",
            (needed_s0 + needed_s1) as f64 / 1048576.0
        );
        let (ple_conv_state, ple_snap) = if let Some(pl) = self.hp.ple_layer {
            let pdev = self.weights.layers[pl].dev;
            let hist = (self.hp.ple_conv_kernel - 1) * self.hp.ple_ngram_size;
            let pbytes = self.hp.hc * self.hp.n_embd * hist * 4;
            (Some(DevBuf::alloc_zero(pdev, pbytes)), Some(DevBuf::alloc_zero(pdev, pbytes)))
        } else {
            (None, None)
        };
        self.c2_slot = Some(C2SlotState {
            gdn_pool_s0,
            gdn_pool_s1,
            conv_states,
            ssm_ptrs,
            ple_conv_state,
            ple_snap,
            pos: 0,
            history_tokens: Vec::new(),
        });
        true
    }

    pub fn reset_slot1(&mut self) {
        let Some(ref mut c2) = self.c2_slot else { return; };
        unsafe {
            cuda_check(fc_set_device(self.weights.stage0_dev), "c2 rst s0");
            cuda_check(fc_stream_sync(self.s0.stream), "c2 rst sync s0");
            cuda_check(fc_memset(c2.gdn_pool_s0.ptr, 0, c2.gdn_pool_s0.bytes), "c2 rst gdn0");
            if let Some(ref pcs) = c2.ple_conv_state {
                cuda_check(fc_memset(pcs.ptr, 0, pcs.bytes), "c2 rst ple");
            }
            for il in 0..self.weights.split_layer {
                if let Some(ref cs) = c2.conv_states[il] {
                    cuda_check(fc_memset(cs.ptr, 0, cs.bytes), "c2 rst conv0");
                }
            }
            cuda_check(fc_set_device(self.weights.stage1_dev), "c2 rst s1");
            cuda_check(fc_stream_sync(self.s1.stream), "c2 rst sync s1");
            cuda_check(fc_memset(c2.gdn_pool_s1.ptr, 0, c2.gdn_pool_s1.bytes), "c2 rst gdn1");
            for il in self.weights.split_layer..self.hp.n_layer {
                if let Some(ref cs) = c2.conv_states[il] {
                    cuda_check(fc_memset(cs.ptr, 0, cs.bytes), "c2 rst conv1");
                }
            }
            for st in &self.layer_states {
                if let LayerState::FullAttn { idx_k_raw_ring: Some(rr), idx_pos_ring: Some(rp), .. } = st {
                    let rr_half = rr.bytes / 2;
                    let rp_half = rp.bytes / 2;
                    cuda_check(fc_set_device(rr.dev), "c2 rst qsa dev");
                    cuda_check(fc_memset((rr.ptr as *mut u8).add(rr_half) as *mut c_void, 0, rr_half), "c2 rst qsa rr1");
                    cuda_check(fc_memset((rp.ptr as *mut u8).add(rp_half) as *mut c_void, 0, rp_half), "c2 rst qsa rp1");
                }
            }
        }
        #[cfg(strix_halo)]
        strix::finish_reset(&self.weights);
        c2.pos = 0;
        c2.history_tokens.clear();
    }

    fn kv_half_bytes(&self) -> usize {
        let kv_row_bytes = if self.kv_q8 { 272 } else { self.hp.head_dim * 2 };
        (self.vram_ctx / 2) * self.hp.n_head_kv * kv_row_bytes
    }

    fn idx_k_half_bytes(&self) -> usize {
        (self.vram_ctx / 8) * self.hp.indexer_head_dim * 2
    }

    pub fn forward_slot1_dflash_prefill_only(&mut self, tokens: &[i32]) -> Result<()> {
        let _ = self.forward_dflash_c2_inner(&[], tokens, false, false, false)?;
        Ok(())
    }

    pub fn forward_slot1_dflash_step(
        &mut self,
        tokens: &[i32],
        snapshot_and_record: bool,
        all_logits_argmax: bool,
    ) -> Result<Vec<i32>> {
        self.forward_dflash_c2_inner(&[], tokens, snapshot_and_record, all_logits_argmax, true)
    }

    pub fn forward_c2_dflash_step(
        &mut self,
        toks0: &[i32],
        toks1: &[i32],
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let m0 = toks0.len();
        let all = self.forward_dflash_c2_inner(toks0, toks1, true, true, true)?;
        let out0 = all[..m0].to_vec();
        let out1 = all[m0..].to_vec();
        Ok((out0, out1))
    }

    fn forward_dflash_c2_inner(
        &mut self,
        toks0: &[i32],
        toks1: &[i32],
        snapshot_and_record: bool,
        all_logits_argmax: bool,
        compute_logit: bool,
    ) -> Result<Vec<i32>> {
        let m0 = toks0.len();
        let m1 = toks1.len();
        let m = m0 + m1;
        let half_ctx = self.c2_max_ctx();
        assert!(m >= 1 && m <= self.s0.max_batch);
        assert!(m1 >= 1, "forward_dflash_c2_inner requires m1 >= 1");
        let kv_half_bytes = self.kv_half_bytes();
        let idx_k_half_bytes = self.idx_k_half_bytes();
        let pos0 = self.pos;
        let batch_start0 = self.history_tokens.len();
        if m0 > 0 {
            self.history_tokens.extend_from_slice(toks0);
            self.cache_keys.extend(toks0.iter().map(|&t| (t as u32) as u64));
        }
        let (pos1, batch_start1) = {
            let c2 = self.c2_slot.as_mut().expect("call ensure_c2_slot first");
            assert!(pos0 + m0 <= half_ctx, "slot0 exceeded half_ctx");
            assert!(c2.pos + m1 <= half_ctx, "slot1 exceeded half_ctx");
            let p1 = c2.pos;
            let bs1 = c2.history_tokens.len();
            c2.history_tokens.extend_from_slice(toks1);
            (p1, bs1)
        };
        if self.hp.ple_layer.is_some() {
            let ple_slice = unsafe {
                std::slice::from_raw_parts_mut(self.ple_host_buf.ptr as *mut f32, m * self.hp.n_embd)
            };
            if m0 > 0 {
                ple::gather_ple_embeddings(
                    &self.gguf, &self.hp, &self.history_tokens, batch_start0,
                    &mut ple_slice[..m0 * self.hp.n_embd],
                )?;
            }
            let c2_ref = self.c2_slot.as_ref().unwrap();
            ple::gather_ple_embeddings(
                &self.gguf, &self.hp, &c2_ref.history_tokens, batch_start1,
                &mut ple_slice[m0 * self.hp.n_embd..m * self.hp.n_embd],
            )?;
        }

        let m_i = m as c_int;
        let pos0_i = pos0 as c_int;
        let pos1_i = pos1 as c_int;
        unsafe {
            let dst = self.tok_host_buf.ptr as *mut i32;
            if m0 > 0 {
                std::ptr::copy_nonoverlapping(toks0.as_ptr(), dst, m0);
            }
            std::ptr::copy_nonoverlapping(toks1.as_ptr(), dst.add(m0), m1);
        }

        let vb = self.verify.as_ref().expect("call enable_dflash_verify first");
        let c2 = self.c2_slot.as_ref().expect("call ensure_c2_slot first");

        cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "c2 set s0");
        unsafe {
            if !self.hop_ev.is_null() {
                cuda_check(fc_event_record(self.hop_ev, self.s1.stream), "c2 ev rec s1->s0");
                cuda_check(fc_stream_wait_event(self.s0.stream, self.hop_ev), "c2 ev wait s1->s0");
            }
            if snapshot_and_record {
                if m0 > 0 {
                    if let (Some(ref ps), Some(ref pcs)) = (&vb.ple_snap, &self.ple_conv_state) {
                        cuda_check(fc_memcpy_d2d_async(ps.ptr, pcs.ptr, pcs.bytes, self.s0.stream), "c2 snap ple0");
                    }
                }
                if m1 > 0 {
                    if let (Some(ref ps), Some(ref pcs)) = (&c2.ple_snap, &c2.ple_conv_state) {
                        cuda_check(fc_memcpy_d2d_async(ps.ptr, pcs.ptr, pcs.bytes, self.s0.stream), "c2 snap ple1");
                    }
                }
            }
            cuda_check(fc_memcpy_h2d_async(self.s0.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, self.s0.stream), "c2 h2d tok");
            if self.hp.ple_layer.is_some() {
                cuda_check(fc_memcpy_h2d_async(self.s0.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, self.s0.stream), "c2 h2d ple");
            }
            cuda_check(fc_embed_lookup_hc(
                self.weights.tok_embd.ptr(), self.weights.tok_embd.dt(),
                self.s0.tok_ids.as_i32(), self.s0.res_hc.as_f32_mut(),
                m_i, self.hp.n_embd as c_int, self.hp.hc as c_int, self.s0.stream,
            ), "c2 emb");
        }
        for il in 0..self.weights.split_layer {
            let rec = if snapshot_and_record && self.hp.is_recr[il] {
                Some(GdnVerifyRec {
                    qkv_z: vb.saved_qkv_raw[il].as_ref().unwrap().as_f32_mut(),
                    qkv_conv: vb.saved_qkv_conv[il].as_ref().unwrap().as_f32_mut(),
                    gdn_gate: vb.saved_gate[il].as_ref().unwrap().as_f32_mut(),
                    beta: vb.saved_beta[il].as_ref().unwrap().as_f32_mut(),
                    spec_ssm_out: vb.spec_ssm_ptrs[il].unwrap(),
                    spec_conv_out: vb.conv_snaps[il].as_ref().unwrap().as_f32_mut(),
                })
            } else { None };
            let skip_in = il > 0 && self.hp.ple_layer != Some(il);
            let next_w = if il + 1 < self.weights.split_layer && self.hp.ple_layer != Some(il + 1) {
                Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
            } else { None };
            let sp = C2Split {
                m0: m0 as c_int,
                m1: m1 as c_int,
                pos1: pos1_i,
                kv_half_bytes,
                idx_k_half_bytes,
                s1_conv_state: c2.conv_states[il].as_ref().map_or(std::ptr::null_mut(), |b| b.as_f32_mut()),
                s1_ssm_ptr: c2.ssm_ptrs[il].unwrap_or(std::ptr::null_mut()),
                s1_ple_conv_state: c2.ple_conv_state.as_ref().map_or(std::ptr::null_mut(), |b| b.as_f32_mut()),
            };
            Self::run_layer_inner_c2(
                &self.s0, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                self.ple_conv_state.as_ref(), m_i, pos0_i, false, rec, skip_in, next_w, Some(sp), None,
                #[cfg(feature = "hybrid_runtime")] self.hybrid.as_ref(),
            );
            if snapshot_and_record && self.hp.ple_layer == Some(il) {
                if let Some(ref psv) = vb.ple_saved_normed {
                    unsafe {
                        cuda_check(fc_memcpy_d2d_async(psv.ptr, self.s0.ple_normed.ptr, m * self.hp.hc * self.hp.n_embd * 4, self.s0.stream), "c2 sv ple_n");
                    }
                }
            }
        }

        let hop_bytes = m * self.hp.hc * self.hp.n_embd * 4;
        unsafe {
            if !self.hop_ev.is_null() {
                cuda_check(fc_event_record(self.hop_ev, self.s0.stream), "c2 ev rec");
                cuda_check(fc_stream_wait_event(self.s1.stream, self.hop_ev), "c2 ev wait");
                cuda_check(fc_memcpy_d2d_async(self.s1.res_hc.ptr, self.s0.res_hc.ptr, hop_bytes, self.s1.stream), "c2 hop d2d");
            } else {
                cuda_check(fc_memcpy_d2h_async(self.hop_buf.ptr, self.s0.res_hc.ptr, hop_bytes, self.s0.stream), "c2 hop d2h");
                cuda_check(fc_stream_sync(self.s0.stream), "c2 sync s0");
                cuda_check(fc_set_device(self.weights.stage1_dev), "c2 set s1");
                cuda_check(fc_memcpy_h2d_async(self.s1.res_hc.ptr, self.hop_buf.ptr, hop_bytes, self.s1.stream), "c2 hop h2d");
            }
        }

        let n_taps = vb.tap_layers.len() as c_int;
        for il in self.weights.split_layer..self.hp.n_layer {
            if let Some(tap_idx) = vb.tap_layers.iter().position(|&x| x == il) {
                unsafe {
                    cuda_check(fc_hc_stream_mean_tap(
                        self.s1.res_hc.as_f32(), vb.target_features.as_f32_mut(),
                        m_i, self.hp.n_embd as c_int, self.hp.hc as c_int, n_taps, tap_idx as c_int, self.s1.stream,
                    ), "c2 tap");
                }
            }
            let rec = if snapshot_and_record && self.hp.is_recr[il] {
                Some(GdnVerifyRec {
                    qkv_z: vb.saved_qkv_raw[il].as_ref().unwrap().as_f32_mut(),
                    qkv_conv: vb.saved_qkv_conv[il].as_ref().unwrap().as_f32_mut(),
                    gdn_gate: vb.saved_gate[il].as_ref().unwrap().as_f32_mut(),
                    beta: vb.saved_beta[il].as_ref().unwrap().as_f32_mut(),
                    spec_ssm_out: vb.spec_ssm_ptrs[il].unwrap(),
                    spec_conv_out: vb.conv_snaps[il].as_ref().unwrap().as_f32_mut(),
                })
            } else { None };
            let skip_in = il > self.weights.split_layer;
            let next_w = if il + 1 < self.hp.n_layer {
                Some(self.weights.layers[il + 1].hc_attn_norm.f32_ptr())
            } else if all_logits_argmax || m == 1 {
                Some(self.weights.output_hc_norm.f32_ptr())
            } else { None };
            let sp = C2Split {
                m0: m0 as c_int,
                m1: m1 as c_int,
                pos1: pos1_i,
                kv_half_bytes,
                idx_k_half_bytes,
                s1_conv_state: c2.conv_states[il].as_ref().map_or(std::ptr::null_mut(), |b| b.as_f32_mut()),
                s1_ssm_ptr: c2.ssm_ptrs[il].unwrap_or(std::ptr::null_mut()),
                s1_ple_conv_state: c2.ple_conv_state.as_ref().map_or(std::ptr::null_mut(), |b| b.as_f32_mut()),
            };
            Self::run_layer_inner_c2(
                &self.s1, &self.hp, &self.weights.layers[il], &self.layer_states[il],
                None, m_i, pos0_i, false, rec, skip_in, next_w, Some(sp), None,
                #[cfg(feature = "hybrid_runtime")] self.hybrid.as_ref(),
            );
        }

        let mut out_ids = if all_logits_argmax { vec![0i32; m] } else { vec![0i32; 1] };
        if all_logits_argmax {
            Self::run_hc_mix(
                &self.s1, &self.hp,
                &self.weights.output_hc_norm, &self.weights.output_hc_down, None, &self.weights.output_hc_up,
                false, self.s1.res_hc.as_f32(), m_i, true, std::ptr::null_mut());
            unsafe {
                cuda_check(fc_gemv(
                    self.weights.output.ptr(), self.weights.output.dt(),
                    self.s1.cur.as_f32(), vb.verify_logits.as_f32_mut(),
                    m_i, self.hp.n_vocab as c_int, self.hp.n_embd as c_int, self.s1.stream,
                ), "c2 lm_head");
                cuda_check(fc_argmax_batch_f32(vb.verify_logits.as_f32(), vb.verify_argmax.as_i32_mut(), m_i, self.hp.n_vocab as c_int, self.s1.stream), "c2 argmax");
                cuda_check(fc_memcpy_d2h_async(vb.verify_argmax_host.ptr, vb.verify_argmax.ptr, m * 4, self.s1.stream), "c2 d2h");
                cuda_check(fc_stream_sync(self.s1.stream), "c2 sync");
                std::ptr::copy_nonoverlapping(vb.verify_argmax_host.ptr as *const i32, out_ids.as_mut_ptr(), m);
            }
        } else if !compute_logit {
            unsafe {
                cuda_check(fc_stream_sync(self.s1.stream), "c2 prefill sync");
            }
        } else {
            let last_res_ptr = unsafe { self.s1.res_hc.as_f32().add((m - 1) * self.hp.hc * self.hp.n_embd) };
            Self::run_hc_mix(
                &self.s1, &self.hp,
                &self.weights.output_hc_norm, &self.weights.output_hc_down, None, &self.weights.output_hc_up,
                false, last_res_ptr, 1, m == 1, std::ptr::null_mut());
            let logits_buf = self.s1.logits.as_ref().unwrap();
            let argmax_buf = self.s1.argmax_out.as_ref().unwrap();
            unsafe {
                cuda_check(fc_gemv(
                    self.weights.output.ptr(), self.weights.output.dt(),
                    self.s1.cur.as_f32(), logits_buf.as_f32_mut(),
                    1, self.hp.n_vocab as c_int, self.hp.n_embd as c_int, self.s1.stream,
                ), "c2 pf lm_head");
                cuda_check(fc_argmax_f32(logits_buf.as_f32(), argmax_buf.as_i32_mut(), self.hp.n_vocab as c_int, self.s1.stream), "c2 pf argmax");
                cuda_check(fc_memcpy_d2h_async(self.next_tok_host_buf.ptr, argmax_buf.ptr, 4, self.s1.stream), "c2 pf d2h");
                cuda_check(fc_stream_sync(self.s1.stream), "c2 pf sync");
                out_ids[0] = *(self.next_tok_host_buf.ptr as *const i32);
            }
        }

        if m0 > 0 {
            self.pos += m0;
        }
        self.c2_slot.as_mut().unwrap().pos += m1;
        Ok(out_ids)
    }

    /// Commit exact accepted prefix `n_commit0` (in 1..=m0) for Slot 0 and `n_commit1` (in 1..=m1) for Slot 1!
    pub fn rollback_verify_c2(&mut self, m0: usize, n_commit0: usize, m1: usize, n_commit1: usize) {
        let vb = self.verify.as_ref().unwrap();
        let c2 = self.c2_slot.as_mut().unwrap();
        if m0 > 0 {
            let drop0 = m0 - n_commit0;
            self.pos -= drop0;
            self.history_tokens.truncate(self.history_tokens.len() - drop0);
            self.cache_keys.truncate(self.cache_keys.len() - drop0);
        }
        if m1 > 0 {
            let drop1 = m1 - n_commit1;
            c2.pos -= drop1;
            c2.history_tokens.truncate(c2.history_tokens.len() - drop1);
        }

        let nc0 = n_commit0 as c_int;
        let nc1 = n_commit1 as c_int;
        let n_k = self.hp.ssm_n_group as c_int;
        let n_v = self.hp.ssm_dt_rank as c_int;
        let hd = self.hp.ssm_d_state as c_int;
        let qkv_dim = ((2 * self.hp.ssm_n_group + self.hp.ssm_dt_rank) * self.hp.ssm_d_state) as c_int;
        let conv_hist = (self.hp.ssm_d_conv.saturating_sub(1)) as c_int;
        let total_qkvz = qkv_dim + (self.hp.ssm_d_inner as c_int);

        let hc_dim = (self.hp.hc * self.hp.n_embd) as c_int;
        let ple_hist = ((self.hp.ple_conv_kernel.saturating_sub(1)) * self.hp.ple_ngram_size) as c_int;
        unsafe {
            cuda_check(fc_set_device(self.weights.stage0_dev), "c2 rb s0");
            if let Some(ref psv) = vb.ple_saved_normed {
                if m0 > 0 && nc0 > 0 {
                    if let (Some(ref ps), Some(ref pcs)) = (&vb.ple_snap, &self.ple_conv_state) {
                        cuda_check(fc_memcpy_d2d_async(pcs.ptr, ps.ptr, pcs.bytes, self.s0.stream), "c2 rb ple0");
                        cuda_check(fc_conv_state_advance(pcs.as_f32_mut(), psv.as_f32(), nc0, hc_dim, ple_hist, hc_dim, self.s0.stream), "c2 rb ple0 adv");
                    }
                }
                if m1 > 0 && nc1 > 0 {
                    if let (Some(ref ps), Some(ref pcs)) = (&c2.ple_snap, &c2.ple_conv_state) {
                        cuda_check(fc_memcpy_d2d_async(pcs.ptr, ps.ptr, pcs.bytes, self.s0.stream), "c2 rb ple1");
                        cuda_check(fc_conv_state_advance(pcs.as_f32_mut(), psv.as_f32().add(m0 * hc_dim as usize), nc1, hc_dim, ple_hist, hc_dim, self.s0.stream), "c2 rb ple1 adv");
                    }
                }
            }
            for il in 0..self.weights.split_layer {
                if let LayerState::Gdn { conv_state, ssm_ptr } = &self.layer_states[il] {
                    let raw = vb.saved_qkv_raw[il].as_ref().unwrap().as_f32();
                    let conv = vb.saved_qkv_conv[il].as_ref().unwrap().as_f32();
                    let gate = vb.saved_gate[il].as_ref().unwrap().as_f32();
                    let beta = vb.saved_beta[il].as_ref().unwrap().as_f32();
                    if m0 > 0 && nc0 > 0 {
                        cuda_check(fc_conv_state_advance(conv_state.as_f32_mut(), raw, nc0, qkv_dim, conv_hist, total_qkvz, self.s0.stream), "c2 rb0 cadv0");
                        cuda_check(fc_gdn_recurrence(conv, gate, beta, *ssm_ptr, self.s0.gdn_out.as_f32_mut(), nc0, n_k, n_v, hd, self.s0.stream), "c2 rb0 gdn0");
                    }
                    if m1 > 0 && nc1 > 0 {
                        let cs1 = c2.conv_states[il].as_ref().unwrap().as_f32_mut();
                        let ssm1 = c2.ssm_ptrs[il].unwrap();
                        cuda_check(fc_conv_state_advance(cs1, raw.add(m0 * total_qkvz as usize), nc1, qkv_dim, conv_hist, total_qkvz, self.s0.stream), "c2 rb1 cadv0");
                        cuda_check(fc_gdn_recurrence(
                            conv.add(m0 * qkv_dim as usize), gate.add(m0 * n_v as usize), beta.add(m0 * n_v as usize),
                            ssm1, self.s0.gdn_out.as_f32_mut(), nc1, n_k, n_v, hd, self.s0.stream,
                        ), "c2 rb1 gdn0");
                    }
                }
            }

            cuda_check(fc_set_device(self.weights.stage1_dev), "c2 rb s1");
            for il in self.weights.split_layer..self.hp.n_layer {
                if let LayerState::Gdn { conv_state, ssm_ptr } = &self.layer_states[il] {
                    let raw = vb.saved_qkv_raw[il].as_ref().unwrap().as_f32();
                    let conv = vb.saved_qkv_conv[il].as_ref().unwrap().as_f32();
                    let gate = vb.saved_gate[il].as_ref().unwrap().as_f32();
                    let beta = vb.saved_beta[il].as_ref().unwrap().as_f32();
                    if m0 > 0 && nc0 > 0 {
                        cuda_check(fc_conv_state_advance(conv_state.as_f32_mut(), raw, nc0, qkv_dim, conv_hist, total_qkvz, self.s1.stream), "c2 rb0 cadv1");
                        cuda_check(fc_gdn_recurrence(conv, gate, beta, *ssm_ptr, self.s1.gdn_out.as_f32_mut(), nc0, n_k, n_v, hd, self.s1.stream), "c2 rb0 gdn1");
                    }
                    if m1 > 0 && nc1 > 0 {
                        let cs1 = c2.conv_states[il].as_ref().unwrap().as_f32_mut();
                        let ssm1 = c2.ssm_ptrs[il].unwrap();
                        cuda_check(fc_conv_state_advance(cs1, raw.add(m0 * total_qkvz as usize), nc1, qkv_dim, conv_hist, total_qkvz, self.s1.stream), "c2 rb1 cadv1");
                        cuda_check(fc_gdn_recurrence(
                            conv.add(m0 * qkv_dim as usize), gate.add(m0 * n_v as usize), beta.add(m0 * n_v as usize),
                            ssm1, self.s1.gdn_out.as_f32_mut(), nc1, n_k, n_v, hd, self.s1.stream,
                        ), "c2 rb1 gdn1");
                    }
                }
            }
        }
    }

    #[cfg(feature = "hybrid_runtime")]
    pub fn rebalance_hybrid_experts(&mut self, max_swaps_per_layer: usize) -> (usize, f64) {
        if let Some(ref mut br) = self.hybrid {
            cuda_check(unsafe { fc_set_device(self.weights.stage0_dev) }, "rebal set s0");
            cuda_check(unsafe { fc_stream_sync(self.s0.stream) }, "rebal sync s0");
            cuda_check(unsafe { fc_set_device(self.weights.stage1_dev) }, "rebal set s1");
            cuda_check(unsafe { fc_stream_sync(self.s1.stream) }, "rebal sync s1");
            br.rebalance_experts(&mut self.weights.layers, self.s0.stream, max_swaps_per_layer)
        } else {
            (0, 0.0)
        }
    }

    #[cfg(feature = "hybrid_runtime")]
    pub fn save_hybrid_live_profile(&self) -> anyhow::Result<Option<std::path::PathBuf>> {
        if let Some(ref br) = self.hybrid {
            br.save_live_profile(&self.weights.layers)
        } else {
            Ok(None)
        }
    }

}


#[cfg(test)]
mod qsa_tests {
    use super::*;

    fn upload_f32(dev: c_int, data: &[f32]) -> DevBuf {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        DevBuf::upload(dev, bytes)
    }

    fn f32_to_bf16_rn(f: f32) -> u16 {
        let u = f.to_bits();
        if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((u >> 16) | 0x0040) as u16;
        }
        let rounding = 0x7FFFu32 + ((u >> 16) & 1);
        ((u.wrapping_add(rounding)) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = ((*state >> 33) as u32) as f32 / (u32::MAX as f32);
        (x - 0.5) * 2.0
    }

    fn cpu_norm_rope_bf16(v: &[f32], norm: &[f32], rpos: i32, rope_dim: usize, rope_base: f32, eps: f32) -> Vec<u16> {
        let hd = v.len();
        let ss: f32 = v.iter().map(|&x| x * x).sum();
        let inv = 1.0f32 / (ss / (hd as f32) + eps).sqrt();
        let mut buf: Vec<f32> = v.iter().zip(norm.iter()).map(|(&x, &w)| x * inv * w).collect();
        let half = rope_dim / 2;
        for p in 0..half {
            let freq = rope_base.powf(-2.0f32 * (p as f32) / (rope_dim as f32));
            let theta = (rpos as f32) * freq;
            let (sn, cs) = theta.sin_cos();
            let x0 = buf[p];
            let x1 = buf[p + half];
            buf[p] = x0 * cs - x1 * sn;
            buf[p + half] = x0 * sn + x1 * cs;
        }
        buf.into_iter().map(f32_to_bf16_rn).collect()
    }

    fn cpu_norm_rope_f32(v: &[f32], norm: &[f32], rpos: i32, rope_dim: usize, rope_base: f32, eps: f32) -> Vec<f32> {
        let hd = v.len();
        let ss: f32 = v.iter().map(|&x| x * x).sum();
        let inv = 1.0f32 / (ss / (hd as f32) + eps).sqrt();
        let mut buf: Vec<f32> = v.iter().zip(norm.iter()).map(|(&x, &w)| x * inv * w).collect();
        let half = rope_dim / 2;
        for p in 0..half {
            let freq = rope_base.powf(-2.0f32 * (p as f32) / (rope_dim as f32));
            let theta = (rpos as f32) * freq;
            let (sn, cs) = theta.sin_cos();
            let x0 = buf[p];
            let x1 = buf[p + half];
            buf[p] = x0 * cs - x1 * sn;
            buf[p + half] = x0 * sn + x1 * cs;
        }
        buf
    }

    fn cpu_qsa_top_k(q_bf16: &[u16], k_cache_bf16: &[u16], complete_b: usize, top_k_blocks: usize) -> Vec<i32> {
        if complete_b <= top_k_blocks {
            let mut out = vec![-1i32; top_k_blocks];
            for b in 0..complete_b {
                out[b] = b as i32;
            }
            return out;
        }
        let mut scored: Vec<(u32, usize)> = Vec::with_capacity(complete_b);
        for b in 0..complete_b {
            let kb = &k_cache_bf16[b * 128..(b + 1) * 128];
            let mut total = 0.0f32;
            for h in 0..4 {
                let qh = &q_bf16[h * 128..(h + 1) * 128];
                let mut dot = 0.0f32;
                for d in 0..128 {
                    dot += bf16_to_f32(qh[d]) * bf16_to_f32(kb[d]);
                }
                if dot > 0.0 {
                    total += dot;
                }
            }
            let key = if total > 0.0 { total.to_bits() } else { 0u32 };
            scored.push((key, b));
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut picked: Vec<i32> = scored[..top_k_blocks].iter().map(|&(_, b)| b as i32).collect();
        picked.sort_unstable();
        picked
    }

    fn cpu_sparse_gqa_tok(
        q_rot: &[f32],
        gate: &[f32],
        k_all: &[Vec<f32>],
        v_all: &[Vec<f32>],
        sel_blocks: &[i32],
        pos: usize,
        nh: usize,
        nkv: usize,
    ) -> Vec<f32> {
        let gqa = nh / nkv;
        let scale = 1.0f32 / (256.0f32).sqrt();
        let complete_b = (pos + 1) / 4;
        let mut positions: Vec<usize> = Vec::with_capacity(sel_blocks.len() * 4 + 4);
        for &b in sel_blocks {
            if b >= 0 {
                let base = (b as usize) * 4;
                for j in 0..4 {
                    if base + j <= pos {
                        positions.push(base + j);
                    }
                }
            }
        }
        for t in (complete_b * 4)..=pos {
            positions.push(t);
        }

        let mut out = vec![0.0f32; nh * 256];
        for h in 0..nh {
            let kh = h / gqa;
            let qh = &q_rot[h * 256..(h + 1) * 256];
            let gh = &gate[h * 256..(h + 1) * 256];
            let mut scores = Vec::with_capacity(positions.len());
            let mut m = f32::NEG_INFINITY;
            for &t in &positions {
                let kt = &k_all[t][kh * 256..(kh + 1) * 256];
                let mut dot = 0.0f32;
                for d in 0..256 {
                    dot += qh[d] * kt[d];
                }
                let sc = dot * scale;
                if sc > m { m = sc; }
                scores.push(sc);
            }
            let mut l = 0.0f32;
            let mut acc = vec![0.0f32; 256];
            for (idx, &t) in positions.iter().enumerate() {
                let w = (scores[idx] - m).exp();
                l += w;
                let vt = &v_all[t][kh * 256..(kh + 1) * 256];
                for d in 0..256 {
                    acc[d] += w * vt[d];
                }
            }
            let inv_l = 1.0f32 / l;
            for d in 0..256 {
                let sig = 1.0f32 / (1.0f32 + (-gh[d]).exp());
                out[h * 256 + d] = (acc[d] * inv_l) * sig;
            }
        }
        out
    }

    #[test]
    fn test_qsa_indexer_and_sparse_attn_e2e() {
        let dev: c_int = 0;
        cuda_check(unsafe { fc_set_device(dev) }, "qsa test set_dev");
        cuda_check(unsafe { fc_init_scratch(dev) }, "qsa test init_scratch");
        let mut stream: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_stream_create(&mut stream) }, "qsa test stream");

        let nh = 16usize;
        let nkv = 2usize;
        let hd = 256usize;
        let idx_nh = 4usize;
        let idx_hd = 128usize;
        let top_k_blocks = 512usize;
        let rope_dim = 64usize;
        let rope_base = 10_000_000.0f32;
        let eps = 1e-6f32;
        let total_toks = 2450usize; // 612 complete blocks (> 512) + 2 tail tokens
        let max_ctx = 4096usize;
        let score_stride = max_ctx / 4;

        let mut rng = 0x51A0_CAFE_1234_5678u64;
        let idx_q_norm: Vec<f32> = (0..idx_hd).map(|_| 0.8 + 0.4 * lcg(&mut rng)).collect();
        let idx_k_norm: Vec<f32> = (0..idx_hd).map(|_| 0.8 + 0.4 * lcg(&mut rng)).collect();
        let attn_q_norm: Vec<f32> = (0..hd).map(|_| 0.8 + 0.4 * lcg(&mut rng)).collect();
        let attn_k_norm: Vec<f32> = (0..hd).map(|_| 0.8 + 0.4 * lcg(&mut rng)).collect();

        let qk_stride = (idx_nh + 1) * idx_hd;
        let all_idx_qk: Vec<f32> = (0..total_toks * qk_stride).map(|_| lcg(&mut rng)).collect();
        let all_q_full: Vec<f32> = (0..total_toks * nh * 2 * hd).map(|_| 0.5 * lcg(&mut rng)).collect();
        let all_k_raw: Vec<f32> = (0..total_toks * nkv * hd).map(|_| 0.5 * lcg(&mut rng)).collect();
        let all_v_raw: Vec<f32> = (0..total_toks * nkv * hd).map(|_| 0.5 * lcg(&mut rng)).collect();

        let n_complete = total_toks / 4;
        let mut ref_idx_k_cache = vec![0u16; n_complete * idx_hd];
        for b in 0..n_complete {
            let mut avg = vec![0.0f32; idx_hd];
            for j in 0..4 {
                let t = b * 4 + j;
                let src = &all_idx_qk[t * qk_stride + idx_nh * idx_hd..t * qk_stride + qk_stride];
                for d in 0..idx_hd {
                    avg[d] += 0.25 * src[d];
                }
            }
            let enc = cpu_norm_rope_bf16(&avg, &idx_k_norm, (b * 4) as i32, rope_dim, rope_base, eps);
            ref_idx_k_cache[b * idx_hd..(b + 1) * idx_hd].copy_from_slice(&enc);
        }

        let d_iq_norm = upload_f32(dev, &idx_q_norm);
        let d_ik_norm = upload_f32(dev, &idx_k_norm);
        let d_aq_norm = upload_f32(dev, &attn_q_norm);
        let d_ak_norm = upload_f32(dev, &attn_k_norm);
        let d_idx_k_cache = DevBuf::alloc_zero(dev, (max_ctx / 4) * idx_hd * 2);
        let d_ring_raw = DevBuf::alloc_zero(dev, 32 * idx_hd * 4);
        let d_ring_pos = DevBuf::alloc_zero(dev, 32 * 3 * 4);
        let d_scores = DevBuf::alloc_zero(dev, 16 * score_stride * 4);
        let d_selected = DevBuf::alloc_zero(dev, 256 * top_k_blocks * 4);
        let d_k_f16 = DevBuf::alloc_zero(dev, max_ctx * nkv * hd * 2);
        let d_v_f16 = DevBuf::alloc_zero(dev, max_ctx * nkv * hd * 2);
        let d_k_q8 = DevBuf::alloc_zero(dev, max_ctx * nkv * 272);
        let d_v_q8 = DevBuf::alloc_zero(dev, max_ctx * nkv * 272);
        let d_qk_in = DevBuf::alloc(dev, 256 * qk_stride * 4);
        let d_iq_out = DevBuf::alloc(dev, 256 * idx_nh * idx_hd * 2);
        let d_qf_in = DevBuf::alloc(dev, 256 * nh * 2 * hd * 4);
        let d_kt_in = DevBuf::alloc(dev, 256 * nkv * hd * 4);
        let d_vt_in = DevBuf::alloc(dev, 256 * nkv * hd * 4);
        let d_q_rot = DevBuf::alloc(dev, 256 * nh * hd * 4);
        let d_gate = DevBuf::alloc(dev, 256 * nh * hd * 4);
        let d_out_f16 = DevBuf::alloc(dev, 256 * nh * hd * 4);
        let d_out_q8 = DevBuf::alloc(dev, 256 * nh * hd * 4);
        let d_pos = DevBuf::alloc_zero(dev, 8);
        cuda_check(unsafe { fc_device_sync() }, "sync uploads");

        let mut chunks: Vec<(usize, usize)> = Vec::new();
        let mut cur = 0usize;
        for &sz in &[256usize, 256, 256, 256, 256, 256, 256, 256, 256, 95, 1, 1, 1] {
            chunks.push((cur, sz));
            cur += sz;
        }
        assert_eq!(cur, 2402);

        let feed_chunk = |pos0: usize, m: usize, custom_idx_qk: Option<&[f32]>| {
            let iq_slice = custom_idx_qk.unwrap_or(&all_idx_qk[pos0 * qk_stride..(pos0 + m) * qk_stride]);
            unsafe {
                cuda_check(fc_memcpy_h2d_async(d_qk_in.ptr, iq_slice.as_ptr() as *const c_void, iq_slice.len() * 4, stream), "h2d qk");
                cuda_check(fc_memcpy_h2d_async(d_qf_in.ptr, all_q_full[pos0 * nh * 2 * hd..].as_ptr() as *const c_void, m * nh * 2 * hd * 4, stream), "h2d qf");
                cuda_check(fc_memcpy_h2d_async(d_kt_in.ptr, all_k_raw[pos0 * nkv * hd..].as_ptr() as *const c_void, m * nkv * hd * 4, stream), "h2d kt");
                cuda_check(fc_memcpy_h2d_async(d_vt_in.ptr, all_v_raw[pos0 * nkv * hd..].as_ptr() as *const c_void, m * nkv * hd * 4, stream), "h2d vt");
                cuda_check(fc_qsa_prep_and_pool(
                    d_qk_in.as_f32(), d_iq_norm.as_f32(), d_ik_norm.as_f32(),
                    d_iq_out.ptr as *mut u16, d_idx_k_cache.ptr as *mut u16,
                    d_ring_raw.as_f32_mut(), d_ring_pos.as_i32_mut(),
                    m as c_int, pos0 as c_int, pos0 as c_int, std::ptr::null(), std::ptr::null(),
                    11, 11, idx_nh as c_int, idx_hd as c_int, rope_dim as c_int, rope_base, eps, stream,
                ), "test qsa prep");
                cuda_check(fc_attn_prep_qk_store_kv(
                    d_qf_in.as_f32(), d_kt_in.as_f32(), d_vt_in.as_f32(),
                    d_aq_norm.as_f32(), d_ak_norm.as_f32(),
                    d_q_rot.as_f32_mut(), d_gate.as_f32_mut(),
                    d_k_f16.ptr, d_v_f16.ptr,
                    m as c_int, pos0 as c_int, nh as c_int, nkv as c_int, hd as c_int,
                    rope_dim as c_int, rope_base, eps, stream,
                ), "test attn prep f16");
                cuda_check(fc_attn_prep_qk_store_kv_q8(
                    d_qf_in.as_f32(), d_kt_in.as_f32(), d_vt_in.as_f32(),
                    d_aq_norm.as_f32(), d_ak_norm.as_f32(),
                    d_q_rot.as_f32_mut(), d_gate.as_f32_mut(),
                    d_k_q8.ptr, d_v_q8.ptr,
                    m as c_int, pos0 as c_int, nh as c_int, nkv as c_int, hd as c_int,
                    rope_dim as c_int, rope_base, eps, stream,
                ), "test attn prep q8");
            }
        };

        for (pos0, m) in chunks {
            feed_chunk(pos0, m, None);
        }

        // Speculative M=8 step at pos=2402 with garbage rejected tokens at 2404..2409, then rollback to 2404!
        let mut spec_qk = all_idx_qk[2402 * qk_stride..2410 * qk_stride].to_vec();
        for x in &mut spec_qk[2 * qk_stride..] {
            *x = 99.0;
        }
        feed_chunk(2402, 8, Some(&spec_qk));
        feed_chunk(2404, 6, None);
        feed_chunk(2410, 40, None);
        cuda_check(unsafe { fc_stream_sync(stream) }, "sync after feed");

        let mut gpu_idx_k = vec![0u16; n_complete * idx_hd];
        unsafe {
            cuda_check(fc_memcpy_d2h(gpu_idx_k.as_mut_ptr() as *mut c_void, d_idx_k_cache.ptr, gpu_idx_k.len() * 2), "d2h idx_k");
        }
        let mut max_bf16_diff = 0.0f32;
        let mut exact_matches = 0usize;
        let mut one_ulp_matches = 0usize;
        for i in 0..gpu_idx_k.len() {
            let g = bf16_to_f32(gpu_idx_k[i]);
            let r = bf16_to_f32(ref_idx_k_cache[i]);
            let diff = (g - r).abs();
            max_bf16_diff = max_bf16_diff.max(diff);
            if gpu_idx_k[i] == ref_idx_k_cache[i] {
                exact_matches += 1;
            }
            // Allow <= 1 BF16 ULP (~1/128 relative) + 1e-4 near-zero tolerance for sincosf/rsqrtf rounding
            let tol = (0.016 * g.abs().max(r.abs())).max(5e-4);
            assert!(diff <= tol, "idx_k_cache mismatch at idx={i} (blk={}, dim={}): gpu={g} ({:#06x}) vs ref={r} ({:#06x}) diff={diff}", i / idx_hd, i % idx_hd, gpu_idx_k[i], ref_idx_k_cache[i]);
            if (g.to_bits() >> 31) == (r.to_bits() >> 31) && (gpu_idx_k[i] as i32 - ref_idx_k_cache[i] as i32).abs() <= 1 {
                one_ulp_matches += 1;
            }
        }
        eprintln!(
            "[QSA test] idx_k_cache ({} vals): exact={:.2}%, <=1ulp={:.2}%, max_diff={:.6}",
            gpu_idx_k.len(),
            100.0 * exact_matches as f64 / gpu_idx_k.len() as f64,
            100.0 * one_ulp_matches as f64 / gpu_idx_k.len() as f64,
            max_bf16_diff
        );
        assert!(max_bf16_diff < 1e-2, "idx_k_cache max_diff too large: {max_bf16_diff}");

        // 2) M=40 tiled scoring + top-512 selection + DIRECT_OUT sparse GQA attention (FP16 & Q8_0)
        let pos0 = 2410usize;
        let m_pre = 40usize;
        unsafe {
            cuda_check(fc_qsa_score_and_select(
                d_iq_out.ptr as *const u16, d_idx_k_cache.ptr as *const u16,
                d_scores.as_f32_mut(), d_selected.as_i32_mut(),
                m_pre as c_int, pos0 as c_int, std::ptr::null(),
                score_stride as c_int, idx_nh as c_int, idx_hd as c_int, top_k_blocks as c_int, stream,
            ), "test score_sel m40");
            cuda_check(fc_attn_gqa_qsa(
                d_q_rot.as_f32(), d_gate.as_f32(), d_k_f16.ptr, d_v_f16.ptr,
                d_selected.as_i32(), d_out_f16.ptr,
                m_pre as c_int, pos0 as c_int, std::ptr::null(),
                nh as c_int, nkv as c_int, hd as c_int, top_k_blocks as c_int, 0, 0, stream,
            ), "test attn_qsa m40 f16");
            cuda_check(fc_attn_gqa_qsa(
                d_q_rot.as_f32(), d_gate.as_f32(), d_k_q8.ptr, d_v_q8.ptr,
                d_selected.as_i32(), d_out_q8.ptr,
                m_pre as c_int, pos0 as c_int, std::ptr::null(),
                nh as c_int, nkv as c_int, hd as c_int, top_k_blocks as c_int, 1, 0, stream,
            ), "test attn_qsa m40 q8");
            cuda_check(fc_stream_sync(stream), "sync m40");
        }

        let mut gpu_sel = vec![0i32; m_pre * top_k_blocks];
        let mut gpu_iq = vec![0u16; m_pre * idx_nh * idx_hd];
        let mut gpu_out_f16 = vec![0.0f32; m_pre * nh * hd];
        let mut gpu_out_q8 = vec![0.0f32; m_pre * nh * hd];
        unsafe {
            cuda_check(fc_memcpy_d2h(gpu_sel.as_mut_ptr() as *mut c_void, d_selected.ptr, gpu_sel.len() * 4), "d2h sel");
            cuda_check(fc_memcpy_d2h(gpu_iq.as_mut_ptr() as *mut c_void, d_iq_out.ptr, gpu_iq.len() * 2), "d2h iq");
            cuda_check(fc_memcpy_d2h(gpu_out_f16.as_mut_ptr() as *mut c_void, d_out_f16.ptr, gpu_out_f16.len() * 4), "d2h out_f16");
            cuda_check(fc_memcpy_d2h(gpu_out_q8.as_mut_ptr() as *mut c_void, d_out_q8.ptr, gpu_out_q8.len() * 4), "d2h out_q8");
        }

        for tok in 0..m_pre {
            let pos = pos0 + tok;
            let comp = (pos + 1) / 4;
            let q_tok = &gpu_iq[tok * idx_nh * idx_hd..(tok + 1) * idx_nh * idx_hd];
            let cpu_sel = cpu_qsa_top_k(q_tok, &gpu_idx_k, comp, top_k_blocks);
            let g_sel = &gpu_sel[tok * top_k_blocks..(tok + 1) * top_k_blocks];
            for i in 1..top_k_blocks {
                assert!(g_sel[i] > g_sel[i - 1], "tok={tok}: selected blocks not strictly ascending at {i}");
            }
            assert_eq!(g_sel, cpu_sel.as_slice(), "tok={tok} (pos={pos}): GPU top-512 differs from CPU exact reference!");
        }

        let mut cpu_k_all: Vec<Vec<f32>> = Vec::with_capacity(total_toks);
        let mut cpu_v_all: Vec<Vec<f32>> = Vec::with_capacity(total_toks);
        for t in 0..total_toks {
            let mut kt = vec![0.0f32; nkv * hd];
            for kh in 0..nkv {
                let raw = &all_k_raw[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd];
                let rot = cpu_norm_rope_f32(raw, &attn_k_norm, t as i32, rope_dim, rope_base, eps);
                kt[kh * hd..(kh + 1) * hd].copy_from_slice(&rot);
            }
            cpu_k_all.push(kt);
            cpu_v_all.push(all_v_raw[t * nkv * hd..(t + 1) * nkv * hd].to_vec());
        }

        for &tok in &[0usize, 15, 39] {
            let pos = pos0 + tok;
            let mut q_rot = vec![0.0f32; nh * hd];
            let mut gate = vec![0.0f32; nh * hd];
            for h in 0..nh {
                let q_src = &all_q_full[(pos * nh + h) * 2 * hd..(pos * nh + h) * 2 * hd + hd];
                let g_src = &all_q_full[(pos * nh + h) * 2 * hd + hd..(pos * nh + h + 1) * 2 * hd];
                let rot = cpu_norm_rope_f32(q_src, &attn_q_norm, pos as i32, rope_dim, rope_base, eps);
                q_rot[h * hd..(h + 1) * hd].copy_from_slice(&rot);
                gate[h * hd..(h + 1) * hd].copy_from_slice(g_src);
            }
            let g_sel = &gpu_sel[tok * top_k_blocks..(tok + 1) * top_k_blocks];
            let ref_out = cpu_sparse_gqa_tok(&q_rot, &gate, &cpu_k_all, &cpu_v_all, g_sel, pos, nh, nkv);
            let mut err_f16 = 0.0f32;
            let mut err_q8 = 0.0f32;
            for i in 0..nh * hd {
                err_f16 = err_f16.max((gpu_out_f16[tok * nh * hd + i] - ref_out[i]).abs());
                err_q8 = err_q8.max((gpu_out_q8[tok * nh * hd + i] - ref_out[i]).abs());
            }
            eprintln!("[QSA test] M=40 DIRECT_OUT tok={tok} (pos={pos}): err_f16={err_f16:.6}, err_q8={err_q8:.6}");
            assert!(err_f16 < 6e-3, "M=40 DIRECT_OUT FP16 err={err_f16} at tok={tok}");
            assert!(err_q8 < 3e-2, "M=40 DIRECT_OUT Q8_0 err={err_q8} at tok={tok}");
        }

        // 3) USE_DPOS=true static graph path for M=4 at BOTH long (sparse 32-split) AND short (dense fallback)
        for &(test_pos, is_sparse) in &[(2446usize, true), (100usize, false)] {
            let m_dpos = 4usize;
            let dpos_host = [test_pos as i32, 0i32];
            unsafe {
                cuda_check(fc_memcpy_h2d_async(d_pos.ptr, dpos_host.as_ptr() as *const c_void, 8, stream), "h2d dpos");
                cuda_check(fc_memcpy_h2d_async(d_qk_in.ptr, all_idx_qk[test_pos * qk_stride..].as_ptr() as *const c_void, m_dpos * qk_stride * 4, stream), "h2d qk dpos");
                cuda_check(fc_memcpy_h2d_async(d_qf_in.ptr, all_q_full[test_pos * nh * 2 * hd..].as_ptr() as *const c_void, m_dpos * nh * 2 * hd * 4, stream), "h2d qf dpos");
                cuda_check(fc_memcpy_h2d_async(d_kt_in.ptr, all_k_raw[test_pos * nkv * hd..].as_ptr() as *const c_void, m_dpos * nkv * hd * 4, stream), "h2d kt dpos");
                cuda_check(fc_memcpy_h2d_async(d_vt_in.ptr, all_v_raw[test_pos * nkv * hd..].as_ptr() as *const c_void, m_dpos * nkv * hd * 4, stream), "h2d vt dpos");
                cuda_check(fc_attn_prep_qk_store_kv_dpos_m(
                    d_qf_in.as_f32(), d_kt_in.as_f32(), d_vt_in.as_f32(),
                    d_aq_norm.as_f32(), d_ak_norm.as_f32(),
                    d_q_rot.as_f32_mut(), d_gate.as_f32_mut(),
                    d_k_f16.ptr, d_v_f16.ptr,
                    d_pos.as_i32(), m_dpos as c_int, nh as c_int, nkv as c_int, hd as c_int,
                    rope_dim as c_int, rope_base, eps, stream,
                ), "dpos attn prep");
                cuda_check(fc_qsa_prep_and_pool(
                    d_qk_in.as_f32(), d_iq_norm.as_f32(), d_ik_norm.as_f32(),
                    d_iq_out.ptr as *mut u16, d_idx_k_cache.ptr as *mut u16,
                    d_ring_raw.as_f32_mut(), d_ring_pos.as_i32_mut(),
                    m_dpos as c_int, 0, 0, d_pos.as_i32(), std::ptr::null(),
                    11, 11, idx_nh as c_int, idx_hd as c_int, rope_dim as c_int, rope_base, eps, stream,
                ), "dpos qsa prep");
                cuda_check(fc_qsa_score_and_select(
                    d_iq_out.ptr as *const u16, d_idx_k_cache.ptr as *const u16,
                    d_scores.as_f32_mut(), d_selected.as_i32_mut(),
                    m_dpos as c_int, 0, d_pos.as_i32(),
                    score_stride as c_int, idx_nh as c_int, idx_hd as c_int, top_k_blocks as c_int, stream,
                ), "dpos qsa sel");
                cuda_check(fc_attn_gqa_qsa(
                    d_q_rot.as_f32(), d_gate.as_f32(), d_k_f16.ptr, d_v_f16.ptr,
                    d_selected.as_i32(), d_out_f16.ptr,
                    m_dpos as c_int, 0, d_pos.as_i32(),
                    nh as c_int, nkv as c_int, hd as c_int, top_k_blocks as c_int, 0, 0, stream,
                ), "dpos attn qsa");
                cuda_check(fc_stream_sync(stream), "sync dpos");
            }
            let mut out_h = vec![0.0f32; m_dpos * nh * hd];
            let mut sel_h = vec![0i32; m_dpos * top_k_blocks];
            unsafe {
                cuda_check(fc_memcpy_d2h(out_h.as_mut_ptr() as *mut c_void, d_out_f16.ptr, out_h.len() * 4), "d2h dpos out");
                cuda_check(fc_memcpy_d2h(sel_h.as_mut_ptr() as *mut c_void, d_selected.ptr, sel_h.len() * 4), "d2h dpos sel");
            }
            for tok in 0..m_dpos {
                let pos = test_pos + tok;
                let mut q_rot = vec![0.0f32; nh * hd];
                let mut gate = vec![0.0f32; nh * hd];
                for h in 0..nh {
                    let q_src = &all_q_full[(pos * nh + h) * 2 * hd..(pos * nh + h) * 2 * hd + hd];
                    let g_src = &all_q_full[(pos * nh + h) * 2 * hd + hd..(pos * nh + h + 1) * 2 * hd];
                    let rot = cpu_norm_rope_f32(q_src, &attn_q_norm, pos as i32, rope_dim, rope_base, eps);
                    q_rot[h * hd..(h + 1) * hd].copy_from_slice(&rot);
                    gate[h * hd..(h + 1) * hd].copy_from_slice(g_src);
                }
                let sel_slice: Vec<i32> = if is_sparse {
                    sel_h[tok * top_k_blocks..(tok + 1) * top_k_blocks].to_vec()
                } else {
                    (0..((pos + 1) / 4) as i32).collect()
                };
                let ref_out = cpu_sparse_gqa_tok(&q_rot, &gate, &cpu_k_all, &cpu_v_all, &sel_slice, pos, nh, nkv);
                let mut max_err = 0.0f32;
                for i in 0..nh * hd {
                    max_err = max_err.max((out_h[tok * nh * hd + i] - ref_out[i]).abs());
                }
                if tok == 0 || tok == m_dpos - 1 { eprintln!("[QSA test] USE_DPOS is_sparse={is_sparse} pos={pos}: max_err={max_err:.6}"); }
                assert!(max_err < 6e-3, "USE_DPOS is_sparse={is_sparse} pos={pos} max_err={max_err}");
            }
        }

        // 4) Tie-breaking stress test: all-zero K blocks -> ties across all 600 blocks must pick 0..512!
        let zero_k = vec![0u16; n_complete * idx_hd];
        unsafe {
            cuda_check(fc_memcpy_h2d_async(d_idx_k_cache.ptr, zero_k.as_ptr() as *const c_void, zero_k.len() * 2, stream), "h2d zero k");
            cuda_check(fc_qsa_score_and_select(
                d_iq_out.ptr as *const u16, d_idx_k_cache.ptr as *const u16,
                d_scores.as_f32_mut(), d_selected.as_i32_mut(),
                1, 2400, std::ptr::null(),
                score_stride as c_int, idx_nh as c_int, idx_hd as c_int, top_k_blocks as c_int, stream,
            ), "tie break");
            cuda_check(fc_stream_sync(stream), "sync tie");
            let mut tie_sel = vec![-1i32; top_k_blocks];
            cuda_check(fc_memcpy_d2h(tie_sel.as_mut_ptr() as *mut c_void, d_selected.ptr, tie_sel.len() * 4), "d2h tie");
            let expected: Vec<i32> = (0..top_k_blocks as i32).collect();
            assert_eq!(tie_sel, expected, "all-tied scores must deterministically select earliest blocks 0..512");
            let _ = fc_stream_destroy(stream);
        }
    }
}

#[cfg(all(test, feature = "hip"))]
mod hip_moe_tests {
    use super::*;

    fn f32_to_f16(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let frac = (bits & 0x7FFFFF) >> 13;
        if exp <= 0 { sign } else if exp >= 31 { sign | 0x7C00 } else { sign | ((exp as u16) << 10) | (frac as u16) }
    }

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h as u32) & 0x8000) << 16;
        let exp = ((h >> 10) & 0x1F) as i32;
        let frac = (h & 0x3FF) as u32;
        if exp == 0 {
            if frac == 0 { return f32::from_bits(sign); }
            let v = (frac as f32) * 2.0f32.powi(-24);
            return if sign != 0 { -v } else { v };
        }
        f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
    }

    fn f32_to_bf16(x: f32) -> u16 {
        let u = x.to_bits();
        ((u.wrapping_add(0x7FFFu32 + ((u >> 16) & 1))) >> 16) as u16
    }

    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn lcg(st: &mut u64) -> f32 {
        *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((*st >> 33) as u32) as f32 / (u32::MAX as f32) - 0.5) * 0.5
    }

    fn pack_q8_0(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
        assert_eq!(vals.len() % 32, 0);
        let nb = vals.len() / 32;
        let mut raw = Vec::with_capacity(nb * 34);
        let mut deq = Vec::with_capacity(vals.len());
        for b in 0..nb {
            let sl = &vals[b * 32..(b + 1) * 32];
            let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let d_h = f32_to_f16(amax / 127.0);
            let d = f16_to_f32(d_h);
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            raw.extend_from_slice(&d_h.to_le_bytes());
            for &v in sl {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                raw.push(q as u8);
                deq.push(d * (q as f32));
            }
        }
        (raw, deq)
    }

    fn pack_bf16(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        let mut deq = Vec::with_capacity(vals.len());
        for &v in vals {
            let b = f32_to_bf16(v);
            raw.extend_from_slice(&b.to_le_bytes());
            deq.push(bf16_to_f32(b));
        }
        (raw, deq)
    }

    fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }
    fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

    #[test]
    fn test_hip_moe_q8_0_and_bf16_e2e() {
        let dev: c_int = 0;
        cuda_check(unsafe { fc_set_device(dev) }, "hip moe set_dev");
        cuda_check(unsafe { fc_init_scratch(dev) }, "hip moe init_scratch");
        let mut stream: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_stream_create(&mut stream) }, "hip moe stream");

        let n_exp = 16usize;
        let embd = 2048usize;
        let inter = 512usize;
        let top_k = 8usize;
        let hc = 4usize;
        let eps = 1e-6f32;
        let mut rng = 0xBEEF_1234_ABCD_9876u64;

        let wg_f: Vec<f32> = (0..n_exp * inter * embd).map(|_| lcg(&mut rng) * 0.1).collect();
        let wu_f: Vec<f32> = (0..n_exp * inter * embd).map(|_| lcg(&mut rng) * 0.1).collect();
        let wd_f: Vec<f32> = (0..n_exp * embd * inter).map(|_| lcg(&mut rng) * 0.1).collect();

        let (wg_q8, wg_q8_d) = pack_q8_0(&wg_f);
        let (wu_q8, wu_q8_d) = pack_q8_0(&wu_f);
        let (wd_q8, wd_q8_d) = pack_q8_0(&wd_f);
        let (wg_bf, wg_bf_d) = pack_bf16(&wg_f);
        let (wu_bf, wu_bf_d) = pack_bf16(&wu_f);
        let (wd_bf, wd_bf_d) = pack_bf16(&wd_f);

        for &(dt, name, wg_b, wu_b, wd_b, wg_ref, wu_ref, wd_ref, tol_dec, tol_pf) in &[
            (8i32, "Q8_0", &wg_q8, &wu_q8, &wd_q8, &wg_q8_d, &wu_q8_d, &wd_q8_d, 2.5e-2f32, 3.0e-2f32),
            (30i32, "BF16", &wg_bf, &wu_bf, &wd_bf, &wg_bf_d, &wu_bf_d, &wd_bf_d, 2.0e-3f32, 3.0e-3f32),
        ] {
            let d_wg = DevBuf::upload(dev, wg_b);
            let d_wu = DevBuf::upload(dev, wu_b);
            let d_wd = DevBuf::upload(dev, wd_b);

            for &m in &[1usize, 8usize] {
                let x_h: Vec<f32> = (0..m * embd).map(|_| lcg(&mut rng)).collect();
                let shexp_h: Vec<f32> = (0..m * embd).map(|_| lcg(&mut rng) * 0.2).collect();
                let sgw_h: Vec<f32> = (0..embd).map(|_| lcg(&mut rng) * 0.05).collect();
                let res_h: Vec<f32> = (0..m * hc * embd).map(|_| lcg(&mut rng)).collect();
                let inj_h: Vec<f32> = (0..m * hc).map(|_| lcg(&mut rng)).collect();
                let wnorm_h: Vec<f32> = (0..hc * embd).map(|_| 0.8 + lcg(&mut rng)).collect();
                let mut eids = vec![0i32; m * top_k];
                let mut ewts = vec![0.0f32; m * top_k];
                for t in 0..m {
                    for s_i in 0..top_k {
                        eids[t * top_k + s_i] = ((t * 3 + s_i) % n_exp) as i32;
                        ewts[t * top_k + s_i] = 0.05 + 0.02 * (s_i as f32);
                    }
                }

                let d_x = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) });
                let d_qx = DevBuf::alloc(dev, m * (embd / 32) * 36);
                let d_eids = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(eids.as_ptr() as *const u8, eids.len() * 4) });
                let d_ewts = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(ewts.as_ptr() as *const u8, ewts.len() * 4) });
                let d_h = DevBuf::alloc_zero(dev, m * top_k * inter * 4);
                let d_sh = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(shexp_h.as_ptr() as *const u8, shexp_h.len() * 4) });
                let d_sgw = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(sgw_h.as_ptr() as *const u8, sgw_h.len() * 4) });
                let d_ss = DevBuf::alloc_zero(dev, m * 4);
                let d_bo = DevBuf::alloc_zero(dev, m * embd * 4);
                let d_res = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(res_h.as_ptr() as *const u8, res_h.len() * 4) });
                let d_inj = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(inj_h.as_ptr() as *const u8, inj_h.len() * 4) });
                let d_wn = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(wnorm_h.as_ptr() as *const u8, wnorm_h.len() * 4) });
                let d_xn = DevBuf::alloc_zero(dev, m * hc * embd * 4);
                let d_qxn = DevBuf::alloc_zero(dev, m * (hc * embd / 32) * 36);

                unsafe {
                    cuda_check(fc_device_sync(), "sync up");
                    cuda_check(fc_quantize_q8_1(d_x.as_f32(), d_qx.ptr, m as c_int, embd as c_int, stream), "q_x");
                    cuda_check(fc_moe_gate_up_swiglu_q8_1(
                        d_wg.ptr, dt, d_wu.ptr, dt,
                        d_qx.ptr, d_x.as_f32(), d_eids.as_i32(), d_h.as_f32_mut(), std::ptr::null_mut(),
                        m as c_int, top_k as c_int, inter as c_int, embd as c_int, stream,
                    ), "test hip gu");
                    cuda_check(fc_moe_down_combine_hc_norm_q8_1(
                        d_wd.ptr, dt, std::ptr::null(), d_h.as_f32(),
                        d_eids.as_i32(), d_ewts.as_f32(),
                        d_sh.as_f32(), d_sgw.as_f32(), d_x.as_f32(),
                        d_ss.as_f32_mut(), d_bo.as_f32_mut(),
                        d_res.as_f32_mut(), d_inj.as_f32(),
                        d_wn.as_f32(), d_xn.as_f32_mut(), d_qxn.ptr,
                        m as c_int, top_k as c_int, embd as c_int, inter as c_int, embd as c_int, hc as c_int, eps, stream,
                    ), "test hip dn hc");
                    cuda_check(fc_stream_sync(stream), "sync dec");
                }
                let mut gpu_res = vec![0.0f32; m * hc * embd];
                let mut gpu_xn = vec![0.0f32; m * hc * embd];
                unsafe {
                    cuda_check(fc_memcpy_d2h(gpu_res.as_mut_ptr() as *mut c_void, d_res.ptr, gpu_res.len() * 4), "d2h res");
                    cuda_check(fc_memcpy_d2h(gpu_xn.as_mut_ptr() as *mut c_void, d_xn.ptr, gpu_xn.len() * 4), "d2h xn");
                }

                let mut max_res_err = 0.0f32;
                let mut max_xn_err = 0.0f32;
                for t in 0..m {
                    let xt = &x_h[t * embd..(t + 1) * embd];
                    let sg: f32 = sgw_h.iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                    let sh_sc = sigmoid(sg);
                    let mut bo = vec![0.0f32; embd];
                    for d in 0..embd { bo[d] = shexp_h[t * embd + d] * sh_sc; }
                    for s_i in 0..top_k {
                        let e = eids[t * top_k + s_i] as usize;
                        let wt = ewts[t * top_k + s_i];
                        let mut hv = vec![0.0f32; inter];
                        for j in 0..inter {
                            let rg = &wg_ref[(e * inter + j) * embd..(e * inter + j + 1) * embd];
                            let ru = &wu_ref[(e * inter + j) * embd..(e * inter + j + 1) * embd];
                            let g: f32 = rg.iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                            let u: f32 = ru.iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                            hv[j] = silu(g) * u;
                        }
                        for d in 0..embd {
                            let rd = &wd_ref[(e * embd + d) * inter..(e * embd + d + 1) * inter];
                            let v: f32 = rd.iter().zip(hv.iter()).map(|(a, b)| a * b).sum();
                            bo[d] += wt * v;
                        }
                    }
                    for c in 0..hc {
                        let w_inj = 2.0 * sigmoid(inj_h[t * hc + c]);
                        let mut row = vec![0.0f32; embd];
                        let mut ss = 0.0f32;
                        for d in 0..embd {
                            let v = res_h[(t * hc + c) * embd + d] + bo[d] * w_inj;
                            row[d] = v;
                            ss += v * v;
                            max_res_err = max_res_err.max((gpu_res[(t * hc + c) * embd + d] - v).abs());
                        }
                        let inv_rms = 1.0 / (ss / (embd as f32) + eps).sqrt();
                        for d in 0..embd {
                            let xn_ref = row[d] * inv_rms * wnorm_h[c * embd + d];
                            max_xn_err = max_xn_err.max((gpu_xn[(t * hc + c) * embd + d] - xn_ref).abs());
                        }
                    }
                }
                eprintln!("[HIP MoE test] {name} decode M={m}: max_res_err={max_res_err:.6}, max_xn_err={max_xn_err:.6}");
                assert!(max_res_err < tol_dec, "{name} M={m} res err={max_res_err}");
                assert!(max_xn_err < tol_dec, "{name} M={m} xn err={max_xn_err}");
            }

            let m_pf = 40usize;
            let x_h: Vec<f32> = (0..m_pf * embd).map(|_| lcg(&mut rng)).collect();
            let shexp_h: Vec<f32> = (0..m_pf * embd).map(|_| lcg(&mut rng) * 0.2).collect();
            let sgw_h: Vec<f32> = (0..embd).map(|_| lcg(&mut rng) * 0.05).collect();
            let res_h: Vec<f32> = (0..m_pf * hc * embd).map(|_| lcg(&mut rng)).collect();
            let inj_h: Vec<f32> = (0..m_pf * hc).map(|_| lcg(&mut rng)).collect();
            let wnorm_h: Vec<f32> = (0..hc * embd).map(|_| 0.8 + lcg(&mut rng)).collect();
            let mut eids = vec![0i32; m_pf * top_k];
            let mut ewts = vec![0.0f32; m_pf * top_k];
            for t in 0..m_pf {
                for s_i in 0..top_k {
                    eids[t * top_k + s_i] = if s_i == 0 && t < 25 { 0 } else { ((t + s_i * 2 + 1) % n_exp) as i32 };
                    ewts[t * top_k + s_i] = 0.04 + 0.015 * (s_i as f32);
                }
            }
            let d_x = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) });
            let d_eids = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(eids.as_ptr() as *const u8, eids.len() * 4) });
            let d_ewts = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(ewts.as_ptr() as *const u8, ewts.len() * 4) });
            let d_sh = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(shexp_h.as_ptr() as *const u8, shexp_h.len() * 4) });
            let d_sgw = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(sgw_h.as_ptr() as *const u8, sgw_h.len() * 4) });
            let d_bo = DevBuf::alloc_zero(dev, m_pf * embd * 4);
            let d_res = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(res_h.as_ptr() as *const u8, res_h.len() * 4) });
            let d_inj = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(inj_h.as_ptr() as *const u8, inj_h.len() * 4) });
            let d_wn = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(wnorm_h.as_ptr() as *const u8, wnorm_h.len() * 4) });
            let d_xn = DevBuf::alloc_zero(dev, m_pf * hc * embd * 4);

            unsafe {
                cuda_check(fc_device_sync(), "sync pf up");
                cuda_check(fc_moe_prefill_fused(
                    d_wg.ptr, dt, d_wu.ptr, dt, d_wd.ptr, dt,
                    d_x.as_f32(), d_eids.as_i32(), d_ewts.as_f32(),
                    d_sh.as_f32(), d_sgw.as_f32(),
                    d_bo.as_f32_mut(), d_res.as_f32_mut(), d_inj.as_f32(),
                    d_wn.as_f32(), d_xn.as_f32_mut(),
                    m_pf as c_int, top_k as c_int, embd as c_int, inter as c_int, embd as c_int, hc as c_int, eps, stream,
                ), "test hip pf fused");
                cuda_check(fc_stream_sync(stream), "sync pf");
            }
            let mut gpu_res = vec![0.0f32; m_pf * hc * embd];
            unsafe {
                cuda_check(fc_memcpy_d2h(gpu_res.as_mut_ptr() as *mut c_void, d_res.ptr, gpu_res.len() * 4), "d2h pf res");
            }
            let mut max_pf_err = 0.0f32;
            for &t in &[0usize, 15, 24, 39] {
                let xt = &x_h[t * embd..(t + 1) * embd];
                let sg: f32 = sgw_h.iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                let sh_sc = sigmoid(sg);
                let mut bo = vec![0.0f32; embd];
                for d in 0..embd { bo[d] = shexp_h[t * embd + d] * sh_sc; }
                for s_i in 0..top_k {
                    let e = eids[t * top_k + s_i] as usize;
                    let wt = ewts[t * top_k + s_i];
                    let mut hv = vec![0.0f32; inter];
                    for j in 0..inter {
                        let rg = &wg_ref[(e * inter + j) * embd..(e * inter + j + 1) * embd];
                        let ru = &wu_ref[(e * inter + j) * embd..(e * inter + j + 1) * embd];
                        let g: f32 = rg.iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                        let u: f32 = ru.iter().zip(xt.iter()).map(|(a, b)| a * b).sum();
                        hv[j] = silu(g) * u;
                    }
                    for d in 0..embd {
                        let rd = &wd_ref[(e * embd + d) * inter..(e * embd + d + 1) * inter];
                        let v: f32 = rd.iter().zip(hv.iter()).map(|(a, b)| a * b).sum();
                        bo[d] += wt * v;
                    }
                }
                for c in 0..hc {
                    let w_inj = 2.0 * sigmoid(inj_h[t * hc + c]);
                    for d in 0..embd {
                        let v = res_h[(t * hc + c) * embd + d] + bo[d] * w_inj;
                        max_pf_err = max_pf_err.max((gpu_res[(t * hc + c) * embd + d] - v).abs());
                    }
                }
            }
            eprintln!("[HIP MoE test] {name} prefill M={m_pf} (cnt_e0=25 > 16): max_res_err={max_pf_err:.6}");
            assert!(max_pf_err < tol_pf, "{name} prefill err={max_pf_err}");
        }
        // Test BF16 hc_down_inject (fc_gemv_q8_1 Split-K=4 vec8, N=260, K=8192) and hc_up_pre_mix (BF16 8-warp swizzled, [8192, 256]) at M=1, 2, 8!
        {
            let mut seed: u64 = 0x517cc1b727220a95u64;
            let rand_f32 = |st: &mut u64, scale: f32| -> f32 {
                *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((*st >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
                u * scale
            };
            let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
            let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };
            let hc_k = 8192usize;
            let hc_n = 260usize;
            let hc_lr = 256usize;
            let mut w_dn_bf = vec![0u16; hc_n * hc_k];
            for v in &mut w_dn_bf { *v = f32_to_bf16(rand_f32(&mut seed, 0.25)); }
            let mut w_up_bf = vec![0u16; hc_k * hc_lr];
            for v in &mut w_up_bf { *v = f32_to_bf16(rand_f32(&mut seed, 0.25)); }
            let d_wdn = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(w_dn_bf.as_ptr() as *const u8, w_dn_bf.len() * 2) });
            let d_wup = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(w_up_bf.as_ptr() as *const u8, w_up_bf.len() * 2) });
            for &m in &[1usize, 2, 8] {
                let mut x_h = vec![0f32; m * hc_k];
                for v in &mut x_h { *v = rand_f32(&mut seed, 0.5); }
                let mut lo_h = vec![0f32; m * hc_lr];
                for v in &mut lo_h { *v = rand_f32(&mut seed, 0.5); }
                let d_x = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) });
                let d_lo = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(lo_h.as_ptr() as *const u8, lo_h.len() * 4) });
                let d_y = DevBuf::alloc_zero(dev, m * hc_n * 4);
                let d_mix = DevBuf::alloc_zero(dev, m * 2048 * 4);
                unsafe {
                    cuda_check(fc_gemv_q8_1(d_wdn.ptr, 30, std::ptr::null(), d_x.as_f32(), d_y.as_f32_mut(), m as c_int, hc_n as c_int, hc_k as c_int, stream), "t_bf16_hcd");
                    cuda_check(fc_hc_up_pre_mix(d_wup.ptr, 30, d_lo.as_f32(), d_x.as_f32(), d_mix.as_f32_mut(), m as c_int, 2048, 4, hc_lr as c_int, stream), "t_bf16_hcu");
                    cuda_check(fc_stream_sync(stream), "t_bf16_hc_sync");
                }
                let mut y_g = vec![0f32; m * hc_n];
                let mut mix_g = vec![0f32; m * 2048];
                unsafe { cuda_check(fc_memcpy_d2h(y_g.as_mut_ptr() as *mut c_void, d_y.ptr, y_g.len() * 4), "d2h_y"); }
                unsafe { cuda_check(fc_memcpy_d2h(mix_g.as_mut_ptr() as *mut c_void, d_mix.ptr, mix_g.len() * 4), "d2h_mix"); }
                let mut max_err_dn = 0.0f32;
                for t in 0..m {
                    for r in 0..hc_n {
                        let mut acc = 0.0f64;
                        for k in 0..hc_k { acc += bf16_to_f32(w_dn_bf[r * hc_k + k]) as f64 * x_h[t * hc_k + k] as f64; }
                        max_err_dn = max_err_dn.max((y_g[t * hc_n + r] - acc as f32).abs());
                    }
                }
                let mut max_err_up = 0.0f32;
                for t in 0..m {
                    for d in 0..2048usize {
                        let mut acc_m = 0.0f64;
                        for c in 0..4usize {
                            let row = c * 2048 + d;
                            let mut dot = 0.0f64;
                            for k in 0..hc_lr { dot += bf16_to_f32(w_up_bf[row * hc_lr + k]) as f64 * lo_h[t * hc_lr + k] as f64; }
                            let g = 1.0 / (1.0 + (-dot).exp());
                            acc_m += x_h[t * hc_k + row] as f64 * g;
                        }
                        max_err_up = max_err_up.max((mix_g[t * 2048 + d] - (acc_m * 0.25) as f32).abs());
                    }
                }
                eprintln!("[HIP HC BF16 test] M={m}: hc_down_err={max_err_dn:.6}, hc_up_err={max_err_up:.6}");
                assert!(max_err_dn < 1e-3, "BF16 hc_down M={m} err={max_err_dn}");
                assert!(max_err_up < 1e-4, "BF16 hc_up M={m} err={max_err_up}");
            }
        }

        // Test native RDNA 3.5 BF16 WMMA dense prefill (smalln [M=40, N=260, K=512] + largeN [M=70, N=1024, K=256])
        // AND Q8_0 WMMA dense prefill (2-block K=64 largeN [M=70, N=1024, K=512] + smalln [M=40, N=256, K=512])!
        {
            let mut seed: u64 = 0x9e3779b97f4a7c15u64;
            let rand_f32 = |st: &mut u64, scale: f32| -> f32 {
                *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((*st >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
                u * scale
            };
            let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
            let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };

            for &(m, n, k, label) in &[(40usize, 260usize, 512usize, "BF16_smalln"), (70, 1024, 256, "BF16_largeN")] {
                let mut w_bf = vec![0u16; n * k];
                for v in &mut w_bf { *v = f32_to_bf16(rand_f32(&mut seed, 0.25)); }
                let mut x_h = vec![0f32; m * k];
                for v in &mut x_h { *v = rand_f32(&mut seed, 0.5); }
                let d_w = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(w_bf.as_ptr() as *const u8, w_bf.len() * 2) });
                let d_x = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) });
                let d_y = DevBuf::alloc_zero(dev, m * n * 4);
                unsafe {
                    cuda_check(fc_blas_gemm(d_w.ptr, 30, d_x.as_f32(), d_y.as_f32_mut(), m as c_int, n as c_int, k as c_int, stream), "t_wmma_bf16");
                    cuda_check(fc_stream_sync(stream), "t_wmma_bf16_sync");
                }
                let mut y_g = vec![0f32; m * n];
                unsafe { cuda_check(fc_memcpy_d2h(y_g.as_mut_ptr() as *mut c_void, d_y.ptr, y_g.len() * 4), "d2h_bf16_wmma"); }
                let mut max_err = 0.0f32;
                for t in 0..m {
                    for r in 0..n {
                        let mut acc = 0.0f64;
                        for kk in 0..k { acc += bf16_to_f32(w_bf[r * k + kk]) as f64 * x_h[t * k + kk] as f64; }
                        max_err = max_err.max((y_g[t * n + r] - acc as f32).abs());
                    }
                }
                eprintln!("[HIP WMMA test] {label} ({m}x{n}x{k}): max_err={max_err:.6}");
                assert!(max_err < 0.03, "{label} err={max_err}");
            }

            // FP16 64x64 dense WMMA (used by Q6_K/Q5_K/Q4_K/F16 prefill projections!)
            for &(m, n, k, label) in &[(70usize, 130usize, 256usize, "F16_64x64_tail"), (128, 512, 512, "F16_64x64_full")] {
                let mut w_f = vec![0f32; n * k];
                let mut w_h = vec![0u16; n * k];
                let mut w_ref = vec![0f32; n * k];
                for i in 0..w_f.len() {
                    let v = rand_f32(&mut seed, 0.25);
                    let h = half::f16::from_f32(v);
                    w_h[i] = h.to_bits();
                    w_ref[i] = h.to_f32();
                }
                let mut x_h = vec![0f32; m * k];
                let mut x_ref = vec![0f32; m * k];
                for i in 0..x_h.len() {
                    let v = rand_f32(&mut seed, 0.5);
                    x_h[i] = v;
                    x_ref[i] = half::f16::from_f32(v).to_f32();
                }
                let d_w = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(w_h.as_ptr() as *const u8, w_h.len() * 2) });
                let d_x = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) });
                let d_y = DevBuf::alloc_zero(dev, m * n * 4);
                unsafe {
                    cuda_check(fc_blas_gemm(d_w.ptr, 1, d_x.as_f32(), d_y.as_f32_mut(), m as c_int, n as c_int, k as c_int, stream), "t_wmma_f16_64x64");
                    cuda_check(fc_stream_sync(stream), "t_wmma_f16_64x64_sync");
                }
                let mut y_g = vec![0f32; m * n];
                unsafe { cuda_check(fc_memcpy_d2h(y_g.as_mut_ptr() as *mut c_void, d_y.ptr, y_g.len() * 4), "d2h_f16_wmma"); }
                let mut max_err = 0.0f32;
                for t in 0..m {
                    for r in 0..n {
                        let mut acc = 0.0f64;
                        for kk in 0..k { acc += w_ref[r * k + kk] as f64 * x_ref[t * k + kk] as f64; }
                        max_err = max_err.max((y_g[t * n + r] - acc as f32).abs());
                    }
                }
                eprintln!("[HIP WMMA test] {label} ({m}x{n}x{k}): max_err={max_err:.6}");
                assert!(max_err < 5e-3, "{label} err={max_err}");
            }

            // Q8_0 dense WMMA (2-block K=64 largeN & 128-bit smalln)
            for &(m, n, k, label) in &[(40usize, 256usize, 512usize, "Q8_0_smalln"), (70, 1024, 512, "Q8_0_largeN")] {
                let mut w_f = vec![0f32; n * k];
                for v in &mut w_f { *v = rand_f32(&mut seed, 0.25); }
                let mut w_q8 = Vec::with_capacity(n * (k / 32) * 34);
                let mut w_ref = vec![0f32; n * k];
                for r in 0..n {
                    for b in 0..(k / 32) {
                        let sl = &w_f[r * k + b * 32..r * k + b * 32 + 32];
                        let amax = sl.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                        let d16 = half::f16::from_f32(d);
                        let d_f32 = d16.to_f32();
                        w_q8.extend_from_slice(&d16.to_le_bytes());
                        for i in 0..32 {
                            let q = if d_f32 > 0.0 { (sl[i] / d_f32).round().clamp(-127.0, 127.0) as i8 } else { 0i8 };
                            w_q8.push(q as u8);
                            w_ref[r * k + b * 32 + i] = d_f32 * (q as f32);
                        }
                    }
                }
                let mut x_h = vec![0f32; m * k];
                for v in &mut x_h { *v = rand_f32(&mut seed, 0.5); }
                let d_w = DevBuf::upload(dev, &w_q8);
                let d_x = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) });
                let d_y = DevBuf::alloc_zero(dev, m * n * 4);
                unsafe {
                    cuda_check(fc_blas_gemm(d_w.ptr, 8, d_x.as_f32(), d_y.as_f32_mut(), m as c_int, n as c_int, k as c_int, stream), "t_wmma_q8");
                    cuda_check(fc_stream_sync(stream), "t_wmma_q8_sync");
                }
                let mut y_g = vec![0f32; m * n];
                unsafe { cuda_check(fc_memcpy_d2h(y_g.as_mut_ptr() as *mut c_void, d_y.ptr, y_g.len() * 4), "d2h_q8_wmma"); }
                let mut max_err = 0.0f32;
                for t in 0..m {
                    for r in 0..n {
                        let mut acc = 0.0f64;
                        for kk in 0..k { acc += w_ref[r * k + kk] as f64 * x_h[t * k + kk] as f64; }
                        max_err = max_err.max((y_g[t * n + r] - acc as f32).abs());
                    }
                }
                eprintln!("[HIP WMMA test] {label} ({m}x{n}x{k}): max_err={max_err:.6}");
                assert!(max_err < 0.05, "{label} err={max_err}");
            }
        }
        unsafe { let _ = fc_stream_destroy(stream); }
    }

    #[test]
    fn test_hip_177b_kernels_parity_e2e() {
        let n_dev = unsafe { fc_device_count() }.max(1);
        for dev in 0..n_dev {
            cuda_check(unsafe { fc_set_device(dev) }, "177b set_dev");
            cuda_check(unsafe { fc_init_scratch(dev) }, "177b init_scratch");
            let mut stream: *mut c_void = std::ptr::null_mut();
            cuda_check(unsafe { fc_stream_create(&mut stream) }, "177b stream");

            let embd = 2560usize;
            let hc = 4usize;
            let lr = 320usize;
            let inter = 640usize;
            let top_k = 10usize;
            let n_exp = 16usize;
            let eps = 1e-6f32;
            let mut rng = 0x177B_CAFE_9001_55AAu64;

            // 1. Test k_hc_norm_q8_1_v5a (DO_COMBINE=false & true) for embd=2560
            for &m in &[1usize, 8usize] {
                let res_h: Vec<f32> = (0..m * hc * embd).map(|_| lcg(&mut rng)).collect();
                let bo_h: Vec<f32> = (0..m * embd).map(|_| lcg(&mut rng) * 0.5).collect();
                let inj_h: Vec<f32> = (0..m * hc).map(|_| lcg(&mut rng)).collect();
                let wnorm_h: Vec<f32> = (0..hc * embd).map(|_| 0.7 + lcg(&mut rng)).collect();

                let d_res = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(res_h.as_ptr() as *const u8, res_h.len() * 4) });
                let d_bo = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(bo_h.as_ptr() as *const u8, bo_h.len() * 4) });
                let d_inj = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(inj_h.as_ptr() as *const u8, inj_h.len() * 4) });
                let d_wn = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(wnorm_h.as_ptr() as *const u8, wnorm_h.len() * 4) });
                let d_xn = DevBuf::alloc_zero(dev, m * hc * embd * 4);
                let d_qx = DevBuf::alloc_zero(dev, m * hc * (embd / 32) * 36);

                unsafe {
                    cuda_check(fc_hc_combine_norm_q8_1(
                        d_res.as_f32_mut(), d_bo.as_f32(), d_inj.as_f32(), d_wn.as_f32(),
                        d_xn.as_f32_mut(), d_qx.ptr, m as c_int, embd as c_int, hc as c_int, eps, stream
                    ), "177b hc_combine_norm");
                    cuda_check(fc_stream_sync(stream), "177b sync norm");
                }
                let mut g_res = vec![0.0f32; m * hc * embd];
                let mut g_xn = vec![0.0f32; m * hc * embd];
                unsafe {
                    cuda_check(fc_memcpy_d2h(g_res.as_mut_ptr() as *mut c_void, d_res.ptr, g_res.len() * 4), "d2h res");
                    cuda_check(fc_memcpy_d2h(g_xn.as_mut_ptr() as *mut c_void, d_xn.ptr, g_xn.len() * 4), "d2h xn");
                }
                let mut max_err = 0.0f32;
                for t in 0..m {
                    for c in 0..hc {
                        let w_inj = 2.0 * sigmoid(inj_h[t * hc + c]);
                        let mut ss = 0.0f32;
                        let mut row = vec![0.0f32; embd];
                        for d in 0..embd {
                            let v = res_h[(t * hc + c) * embd + d] + bo_h[t * embd + d] * w_inj;
                            row[d] = v;
                            ss += v * v;
                            max_err = max_err.max((g_res[(t * hc + c) * embd + d] - v).abs());
                        }
                        let inv = 1.0 / (ss / (embd as f32) + eps).sqrt();
                        for d in 0..embd {
                            let exp = row[d] * inv * wnorm_h[c * embd + d];
                            max_err = max_err.max((g_xn[(t * hc + c) * embd + d] - exp).abs());
                        }
                    }
                }
                eprintln!("[177B test dev={dev}] hc_combine_norm embd=2560 M={m}: max_err={max_err:.7}");
                assert!(max_err < 1e-4, "hc_combine_norm dev={dev} M={m} err={max_err}");
            }

            // 2. Test k_hc_mix_fused_q8_1_lr320 vs reference (unfused qlo path + CPU f32)
            let wup_f: Vec<f32> = (0..(hc * embd) * lr).map(|_| lcg(&mut rng) * 0.15).collect();
            let (wup_q8, wup_ref) = pack_q8_0(&wup_f);
            let d_wup = DevBuf::upload(dev, &wup_q8);
            for &m in &[1usize, 5usize, 8usize] {
                for &has_inj in &[0i32, 1i32] {
                    let stride = if has_inj != 0 { lr + hc } else { lr };
                    let lo_inj: Vec<f32> = (0..m * stride).map(|_| lcg(&mut rng)).collect();
                    let xn_h: Vec<f32> = (0..m * hc * embd).map(|_| lcg(&mut rng)).collect();
                    let d_lo_inj = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(lo_inj.as_ptr() as *const u8, lo_inj.len() * 4) });
                    let d_xn = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(xn_h.as_ptr() as *const u8, xn_h.len() * 4) });
                    let d_inj_f = DevBuf::alloc_zero(dev, m * hc * 4);
                    let d_cur_f = DevBuf::alloc_zero(dev, m * embd * 4);
                    let d_qcur_f = DevBuf::alloc_zero(dev, m * (embd / 32) * 36);

                    let d_qlo_u = DevBuf::alloc_zero(dev, m * (lr / 32) * 36);
                    let d_inj_u = DevBuf::alloc_zero(dev, m * hc * 4);
                    let d_cur_u = DevBuf::alloc_zero(dev, m * embd * 4);
                    let d_qcur_u = DevBuf::alloc_zero(dev, m * (embd / 32) * 36);

                    unsafe {
                        cuda_check(fc_hc_mix_fused_q8_1(
                            d_wup.ptr, 8, d_lo_inj.as_f32(), d_xn.as_f32(),
                            if has_inj != 0 { d_inj_f.as_f32_mut() } else { std::ptr::null_mut() },
                            d_cur_f.as_f32_mut(), d_qcur_f.ptr,
                            m as c_int, embd as c_int, hc as c_int, lr as c_int, has_inj, stream
                        ), "177b hc_mix_fused");
                        cuda_check(fc_hc_scale_silu_split_q8_1(
                            d_lo_inj.as_f32(), d_qlo_u.ptr,
                            if has_inj != 0 { d_inj_u.as_f32_mut() } else { std::ptr::null_mut() },
                            m as c_int, lr as c_int, hc as c_int, has_inj, stream
                        ), "177b hc_split_ref");
                        cuda_check(fc_hc_up_pre_mix_qlo(
                            d_wup.ptr, 8, d_qlo_u.ptr, d_xn.as_f32(), d_cur_u.as_f32_mut(),
                            m as c_int, embd as c_int, hc as c_int, lr as c_int, stream
                        ), "177b hc_up_ref");
                        cuda_check(fc_quantize_q8_1(d_cur_u.as_f32(), d_qcur_u.ptr, m as c_int, embd as c_int, stream), "177b qcur_ref");
                        cuda_check(fc_stream_sync(stream), "177b sync hc_mix");
                    }
                    let mut cur_f = vec![0.0f32; m * embd];
                    let mut cur_u = vec![0.0f32; m * embd];
                    let mut inj_f = vec![0.0f32; m * hc];
                    let mut inj_u = vec![0.0f32; m * hc];
                    unsafe {
                        cuda_check(fc_memcpy_d2h(cur_f.as_mut_ptr() as *mut c_void, d_cur_f.ptr, cur_f.len() * 4), "d2h cur_f");
                        cuda_check(fc_memcpy_d2h(cur_u.as_mut_ptr() as *mut c_void, d_cur_u.ptr, cur_u.len() * 4), "d2h cur_u");
                        if has_inj != 0 {
                            cuda_check(fc_memcpy_d2h(inj_f.as_mut_ptr() as *mut c_void, d_inj_f.ptr, inj_f.len() * 4), "d2h inj_f");
                            cuda_check(fc_memcpy_d2h(inj_u.as_mut_ptr() as *mut c_void, d_inj_u.ptr, inj_u.len() * 4), "d2h inj_u");
                        }
                    }
                    let mut qcur_f = vec![0u8; m * (embd / 32) * 36];
                    let mut qcur_u = vec![0u8; m * (embd / 32) * 36];
                    unsafe {
                        cuda_check(fc_memcpy_d2h(qcur_f.as_mut_ptr() as *mut c_void, d_qcur_f.ptr, qcur_f.len()), "d2h qcur_f");
                        cuda_check(fc_memcpy_d2h(qcur_u.as_mut_ptr() as *mut c_void, d_qcur_u.ptr, qcur_u.len()), "d2h qcur_u");
                    }
                    assert_eq!(qcur_f, qcur_u, "hc_mix_lr320 qx_cur_out byte mismatch M={m} inj={has_inj}");
                    let diff_vs_unfused = cur_f.iter().zip(cur_u.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let inj_diff = inj_f.iter().zip(inj_u.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    // Also check against exact FP32 CPU reference
                    let mut cpu_err = 0.0f32;
                    for t in 0..m {
                        let lo_s: Vec<f32> = (0..lr).map(|k| silu(lo_inj[t * stride + k] * 0.25)).collect();
                        for d in 0..embd {
                            let mut sum = 0.0f32;
                            for c in 0..hc {
                                let row = &wup_ref[(c * embd + d) * lr..(c * embd + d + 1) * lr];
                                let g: f32 = row.iter().zip(lo_s.iter()).map(|(a, b)| a * b).sum();
                                sum += xn_h[(t * hc + c) * embd + d] * sigmoid(g);
                            }
                            cpu_err = cpu_err.max((cur_f[t * embd + d] - sum * 0.25).abs());
                        }
                    }
                    eprintln!("[177B test dev={dev}] hc_mix_lr320 M={m} inj={has_inj}: vs_unfused={diff_vs_unfused:.7}, inj_diff={inj_diff:.7}, vs_cpu={cpu_err:.6}");
                    assert!(diff_vs_unfused < 1e-4, "hc_mix_lr320 vs_unfused={diff_vs_unfused}");
                    assert!(inj_diff < 1e-6, "hc_mix_lr320 inj_diff={inj_diff}");
                    assert!(cpu_err < 1e-2, "hc_mix_lr320 cpu_err={cpu_err}");
                }
            }

            // 3. Test k_moe_down_grouped_q5_1_pipe2 & k_moe_down_grouped_q8_0_pipe2 (inter=640, top_k=10, N=2560, masked -1 hot_ids)
            let wd_f: Vec<f32> = (0..n_exp * embd * inter).map(|_| lcg(&mut rng) * 0.1).collect();
            let (wd_q8, wd_q8_ref) = pack_q8_0(&wd_f);
            // Pack Q5_1 manually: 24 bytes per 32 floats (f16 d, f16 m, u32 qh, 16 bytes qs)
            let mut wd_q51 = Vec::with_capacity((wd_f.len() / 32) * 24);
            let mut wd_q51_ref = vec![0.0f32; wd_f.len()];
            for blk in 0..(wd_f.len() / 32) {
                let sl = &wd_f[blk * 32..blk * 32 + 32];
                let mn = sl.iter().cloned().fold(f32::INFINITY, f32::min);
                let mx = sl.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let d = (mx - mn) / 31.0;
                let d16 = half::f16::from_f32(d);
                let m16 = half::f16::from_f32(mn);
                let df = d16.to_f32();
                let mf = m16.to_f32();
                wd_q51.extend_from_slice(&d16.to_le_bytes());
                wd_q51.extend_from_slice(&m16.to_le_bytes());
                let mut qh = 0u32;
                let mut qs = [0u8; 16];
                for i in 0..16 {
                    let q0 = if df > 0.0 { ((sl[i] - mf) / df).round().clamp(0.0, 31.0) as u8 } else { 0 };
                    let q1 = if df > 0.0 { ((sl[i + 16] - mf) / df).round().clamp(0.0, 31.0) as u8 } else { 0 };
                    qs[i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                    if (q0 & 0x10) != 0 { qh |= 1u32 << i; }
                    if (q1 & 0x10) != 0 { qh |= 1u32 << (i + 16); }
                    wd_q51_ref[blk * 32 + i] = mf + df * (q0 as f32);
                    wd_q51_ref[blk * 32 + i + 16] = mf + df * (q1 as f32);
                }
                wd_q51.extend_from_slice(&qh.to_le_bytes());
                wd_q51.extend_from_slice(&qs);
            }

            for &(dt, name, wd_bytes, wd_ref) in &[(7i32, "Q5_1", &wd_q51, &wd_q51_ref), (8i32, "Q8_0", &wd_q8, &wd_q8_ref)] {
                let d_wd = DevBuf::upload(dev, wd_bytes);
                for &m in &[1usize, 8usize] {
                    let h_in: Vec<f32> = (0..m * top_k * inter).map(|_| lcg(&mut rng)).collect();
                    let cur_x: Vec<f32> = (0..m * embd).map(|_| lcg(&mut rng)).collect();
                    let shexp_h: Vec<f32> = (0..m * embd).map(|_| lcg(&mut rng) * 0.2).collect();
                    let sgw_h: Vec<f32> = (0..embd).map(|_| lcg(&mut rng) * 0.05).collect();
                    let mut hot_ids = vec![0i32; m * top_k];
                    let mut ewts = vec![0.0f32; m * top_k];
                    for t in 0..m {
                        for k in 0..top_k {
                            // Mix hot slots with -1 cold masks and shared experts across tokens!
                            hot_ids[t * top_k + k] = if (t + k) % 3 == 0 { -1 } else { ((t * 2 + k) % n_exp) as i32 };
                            ewts[t * top_k + k] = 0.05 + 0.01 * (k as f32);
                        }
                    }
                    let d_h = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(h_in.as_ptr() as *const u8, h_in.len() * 4) });
                    let d_qh = DevBuf::alloc_zero(dev, m * top_k * (inter / 32) * 36);
                    let d_cur = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(cur_x.as_ptr() as *const u8, cur_x.len() * 4) });
                    let d_sh = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(shexp_h.as_ptr() as *const u8, shexp_h.len() * 4) });
                    let d_sgw = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(sgw_h.as_ptr() as *const u8, sgw_h.len() * 4) });
                    let d_ids = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(hot_ids.as_ptr() as *const u8, hot_ids.len() * 4) });
                    let d_wts = DevBuf::upload(dev, unsafe { std::slice::from_raw_parts(ewts.as_ptr() as *const u8, ewts.len() * 4) });
                    let d_sc = DevBuf::alloc_zero(dev, m * 4);
                    let d_out = DevBuf::alloc_zero(dev, m * embd * 4);
                    unsafe {
                        cuda_check(fc_quantize_q8_1(d_h.as_f32(), d_qh.ptr, (m * top_k) as c_int, inter as c_int, stream), "177b qh");
                        cuda_check(fc_moe_down_hot_only_q8_1(
                            d_wd.ptr, dt, d_qh.ptr, d_h.as_f32(),
                            d_ids.as_i32(), d_wts.as_f32(),
                            d_sh.as_f32(), d_sgw.as_f32(), d_cur.as_f32(),
                            d_sc.as_f32_mut(), d_out.as_f32_mut(),
                            m as c_int, top_k as c_int, embd as c_int, inter as c_int, embd as c_int, stream
                        ), "177b moe_down_hot");
                        cuda_check(fc_stream_sync(stream), "177b sync moe_down");
                    }
                    let mut g_out = vec![0.0f32; m * embd];
                    unsafe { cuda_check(fc_memcpy_d2h(g_out.as_mut_ptr() as *mut c_void, d_out.ptr, g_out.len() * 4), "d2h out"); }
                    let mut max_err = 0.0f32;
                    for t in 0..m {
                        let sg: f32 = sgw_h.iter().zip(&cur_x[t * embd..(t + 1) * embd]).map(|(a, b)| a * b).sum();
                        let sh_sc = sigmoid(sg);
                        for j in 0..embd {
                            let mut exp = shexp_h[t * embd + j] * sh_sc;
                            for k in 0..top_k {
                                let eid = hot_ids[t * top_k + k];
                                if eid >= 0 {
                                    let hv = &h_in[(t * top_k + k) * inter..(t * top_k + k + 1) * inter];
                                    let rd = &wd_ref[((eid as usize) * embd + j) * inter..((eid as usize) * embd + j + 1) * inter];
                                    let dot: f32 = rd.iter().zip(hv.iter()).map(|(a, b)| a * b).sum();
                                    exp += ewts[t * top_k + k] * dot;
                                }
                            }
                            max_err = max_err.max((g_out[t * embd + j] - exp).abs());
                        }
                    }
                    eprintln!("[177B test dev={dev}] moe_down_hot {name} inter=640 topk=10 N=2560 M={m}: max_err={max_err:.6}");
                    assert!(max_err < 3e-2, "moe_down_hot {name} dev={dev} M={m} err={max_err}");
                }
            }
            unsafe { let _ = fc_stream_destroy(stream); }
        }
    }

    #[test]
    fn test_tiered_kv_spill_boundary_e2e() {
        // Direct GPU end-to-end verification of Tier-0 VRAM (0..64) + Tier-1 zero-copy Host RAM (64..256)
        // across BOTH Q8_0 and F16 KV caches:
        //   1. Prefill inside VRAM (0..48), straddling boundary (48..144), and inside Host RAM (144..200)
        //   2. Static-Graph d_pos decode (M=1 and M=8 at pos=200) attending over VRAM + Host RAM
        //   3. QSA sparse attention (top_k_blocks=32, selecting blocks from BOTH VRAM <64 and Host RAM >=64)
        //   4. Bit-exact byte equality of Host-RAM spill region vs flat-VRAM reference [64..208)
        let n_dev = unsafe { fc_device_count() };
        assert!(n_dev >= 1);
        for dev in 0..n_dev {
        cuda_check(unsafe { fc_set_device(dev) }, "tier set_dev");
        let mut stream: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_stream_create(&mut stream) }, "tier stream");

        let nh = 16usize;
        let nkv = 2usize;
        let hd = 256usize;
        let rope_dim = 64usize;
        let rope_base = 10_000_000.0f32;
        let eps = 1e-6f32;
        let vram_ctx = 64usize;
        let max_ctx = 256usize;
        let total_toks = 208usize; // 0..48, 48..144, 144..200, then d_pos M=8 at 200..208

        let mut rng = 0x71E2_ABCD_9876_5432u64;
        let lcg = |st: &mut u64| -> f32 {
            *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((*st >> 33) as i32) as f32) / (i32::MAX as f32) * 0.5
        };
        let upload_f32 = |data: &[f32]| -> DevBuf {
            DevBuf::upload(dev, unsafe {
                std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
            })
        };

        let q_norm: Vec<f32> = (0..hd).map(|_| 0.8 + 0.4 * lcg(&mut rng)).collect();
        let k_norm: Vec<f32> = (0..hd).map(|_| 0.8 + 0.4 * lcg(&mut rng)).collect();
        let q_full_all: Vec<f32> = (0..total_toks * nh * 2 * hd).map(|_| lcg(&mut rng)).collect();
        let k_in_all: Vec<f32> = (0..total_toks * nkv * hd).map(|_| lcg(&mut rng)).collect();
        let v_in_all: Vec<f32> = (0..total_toks * nkv * hd).map(|_| lcg(&mut rng)).collect();

        // Selected blocks for QSA at M=8, pos=200 (50 complete blocks 0..50; pick 32 spanning VRAM 0..15 & Host 16..49)
        let top_k_blocks = 32usize;
        let mut sel_blocks = vec![0i32; 8 * top_k_blocks];
        for qi in 0..8usize {
            for s in 0..top_k_blocks {
                // Interleave early VRAM blocks (0..15) and later Host-RAM spill blocks (16..49)
                let blk = if s < 12 { s } else { 16 + (s - 12) + (qi % 4) };
                sel_blocks[qi * top_k_blocks + s] = blk as i32;
            }
        }
        let d_sel = DevBuf::upload(dev, unsafe {
            std::slice::from_raw_parts(sel_blocks.as_ptr() as *const u8, sel_blocks.len() * 4)
        });

        let d_qn = upload_f32(&q_norm);
        let d_kn = upload_f32(&k_norm);
        let d_q_rot = DevBuf::alloc_zero(dev, 128 * nh * hd * 4);
        let d_gate = DevBuf::alloc_zero(dev, 128 * nh * hd * 4);
        let d_out = DevBuf::alloc_zero(dev, 128 * nh * hd * 4);
        let d_pos = DevBuf::alloc_zero(dev, 16);

        for &kv_q8 in &[true, false] {
            let row_b = if kv_q8 { 272usize } else { hd * 2 };
            let full_bytes = max_ctx * nkv * row_b;
            let vram_bytes = vram_ctx * nkv * row_b;
            let spill_bytes = (max_ctx - vram_ctx) * nkv * row_b;

            // Flat VRAM reference buffers
            let flat_k = DevBuf::alloc_zero(dev, full_bytes);
            let flat_v = DevBuf::alloc_zero(dev, full_bytes);
            // Tiered VRAM + zero-copy Host-RAM buffers
            let tier_k_vram = DevBuf::alloc_zero(dev, vram_bytes);
            let tier_v_vram = DevBuf::alloc_zero(dev, vram_bytes);
            let tier_k_spill = DevBuf::alloc_host_mapped_zero(dev, spill_bytes);
            let tier_v_spill = DevBuf::alloc_host_mapped_zero(dev, spill_bytes);

            let run_pass = |use_tiered: bool| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
                let (kc, vc) = if use_tiered {
                    let vp = [tier_k_vram.ptr as *const c_void, tier_v_vram.ptr as *const c_void];
                    let sp = [tier_k_spill.ptr, tier_v_spill.ptr];
                    cuda_check(
                        unsafe { fc_kv_spill_register(dev, vp.as_ptr(), sp.as_ptr(), 2, vram_ctx as c_int) },
                        "tier reg",
                    );
                    (tier_k_vram.ptr, tier_v_vram.ptr)
                } else {
                    cuda_check(
                        unsafe { fc_kv_spill_register(dev, std::ptr::null(), std::ptr::null(), 0, 0) },
                        "flat clear",
                    );
                    (flat_k.ptr, flat_v.ptr)
                };

                let mut out_straddle = Vec::new();
                let mut out_m1 = Vec::new();
                let mut out_m8 = Vec::new();

                // 3 prefill chunks: [0..48] (VRAM), [48..144] (straddles 64!), [144..200] (Host RAM)
                for &(p0, m) in &[(0usize, 48usize), (48, 96), (144, 56)] {
                    let dq = upload_f32(&q_full_all[p0 * nh * 2 * hd..(p0 + m) * nh * 2 * hd]);
                    let dk = upload_f32(&k_in_all[p0 * nkv * hd..(p0 + m) * nkv * hd]);
                    let dv = upload_f32(&v_in_all[p0 * nkv * hd..(p0 + m) * nkv * hd]);
                    unsafe {
                        if kv_q8 {
                            cuda_check(fc_attn_prep_qk_store_kv_q8(
                                dq.as_f32(), dk.as_f32(), dv.as_f32(), d_qn.as_f32(), d_kn.as_f32(),
                                d_q_rot.as_f32_mut(), d_gate.as_f32_mut(), kc, vc,
                                m as c_int, p0 as c_int, nh as c_int, nkv as c_int, hd as c_int,
                                rope_dim as c_int, rope_base, eps, stream,
                            ), "prep q8");
                            cuda_check(fc_attn_gqa_causal_gated_kvq8(
                                d_q_rot.as_f32(), d_gate.as_f32(), kc, vc, d_out.as_f32_mut(),
                                m as c_int, p0 as c_int, nh as c_int, nkv as c_int, hd as c_int, stream,
                            ), "prefill q8");
                        } else {
                            cuda_check(fc_attn_prep_qk_store_kv(
                                dq.as_f32(), dk.as_f32(), dv.as_f32(), d_qn.as_f32(), d_kn.as_f32(),
                                d_q_rot.as_f32_mut(), d_gate.as_f32_mut(), kc, vc,
                                m as c_int, p0 as c_int, nh as c_int, nkv as c_int, hd as c_int,
                                rope_dim as c_int, rope_base, eps, stream,
                            ), "prep f16");
                            cuda_check(fc_attn_gqa_causal_gated(
                                d_q_rot.as_f32(), d_gate.as_f32(), kc, vc, d_out.as_f32_mut(),
                                m as c_int, p0 as c_int, nh as c_int, nkv as c_int, hd as c_int, stream,
                            ), "prefill f16");
                        }
                        cuda_check(fc_stream_sync(stream), "sync prefill");
                    }
                    if p0 == 48 {
                        out_straddle = vec![0.0f32; m * nh * hd];
                        unsafe {
                            cuda_check(fc_memcpy_d2h(out_straddle.as_mut_ptr() as *mut c_void, d_out.ptr, out_straddle.len() * 4), "d2h straddle");
                        }
                    }
                }

                // d_pos M=1 at pos=200 (writes into Host RAM spill, reads VRAM + Host RAM)
                let pos_i = [200i32, 0i32];
                unsafe {
                    cuda_check(fc_memcpy_h2d_async(d_pos.ptr, pos_i.as_ptr() as *const c_void, 8, stream), "h2d dpos");
                }
                for &m in &[1usize, 8usize] {
                    let p0 = 200usize;
                    let dq = upload_f32(&q_full_all[p0 * nh * 2 * hd..(p0 + m) * nh * 2 * hd]);
                    let dk = upload_f32(&k_in_all[p0 * nkv * hd..(p0 + m) * nkv * hd]);
                    let dv = upload_f32(&v_in_all[p0 * nkv * hd..(p0 + m) * nkv * hd]);
                    unsafe {
                        if kv_q8 {
                            cuda_check(fc_attn_prep_qk_store_kv_dpos_m_q8(
                                dq.as_f32(), dk.as_f32(), dv.as_f32(), d_qn.as_f32(), d_kn.as_f32(),
                                d_q_rot.as_f32_mut(), d_gate.as_f32_mut(), kc, vc,
                                d_pos.as_i32(), m as c_int, nh as c_int, nkv as c_int, hd as c_int,
                                rope_dim as c_int, rope_base, eps, stream,
                            ), "prep dpos q8");
                            cuda_check(fc_attn_gqa_causal_gated_dpos_m_kvq8(
                                d_q_rot.as_f32(), d_gate.as_f32(), kc, vc, d_out.as_f32_mut(),
                                d_pos.as_i32(), m as c_int, nh as c_int, nkv as c_int, hd as c_int, stream,
                            ), "dec dpos q8");
                        } else {
                            cuda_check(fc_attn_prep_qk_store_kv_dpos_m(
                                dq.as_f32(), dk.as_f32(), dv.as_f32(), d_qn.as_f32(), d_kn.as_f32(),
                                d_q_rot.as_f32_mut(), d_gate.as_f32_mut(), kc, vc,
                                d_pos.as_i32(), m as c_int, nh as c_int, nkv as c_int, hd as c_int,
                                rope_dim as c_int, rope_base, eps, stream,
                            ), "prep dpos f16");
                            cuda_check(fc_attn_gqa_causal_gated_dpos_m(
                                d_q_rot.as_f32(), d_gate.as_f32(), kc, vc, d_out.as_f32_mut(),
                                d_pos.as_i32(), m as c_int, nh as c_int, nkv as c_int, hd as c_int, stream,
                            ), "dec dpos f16");
                        }
                        cuda_check(fc_stream_sync(stream), "sync dpos");
                    }
                    let mut buf = vec![0.0f32; m * nh * hd];
                    unsafe {
                        cuda_check(fc_memcpy_d2h(buf.as_mut_ptr() as *mut c_void, d_out.ptr, buf.len() * 4), "d2h dpos");
                    }
                    if m == 1 { out_m1 = buf; } else { out_m8 = buf; }
                }

                // QSA sparse d_pos M=8 at pos=200 attending to selected VRAM + Host-RAM spill blocks + Host-RAM tail!
                unsafe {
                    cuda_check(fc_attn_gqa_qsa(
                        d_q_rot.as_f32(), d_gate.as_f32(), kc, vc,
                        d_sel.as_i32(), d_out.ptr,
                        8, 0, d_pos.as_i32(), nh as c_int, nkv as c_int, hd as c_int,
                        top_k_blocks as c_int, if kv_q8 { 1 } else { 0 }, 0, stream,
                    ), "qsa dpos");
                    cuda_check(fc_stream_sync(stream), "sync qsa");
                }
                let mut out_qsa = vec![0.0f32; 8 * nh * hd];
                unsafe {
                    cuda_check(fc_memcpy_d2h(out_qsa.as_mut_ptr() as *mut c_void, d_out.ptr, out_qsa.len() * 4), "d2h qsa");
                }

                (out_straddle, out_m1, out_m8, out_qsa)
            };

            let (ref_straddle, ref_m1, ref_m8, ref_qsa) = run_pass(false);
            let (got_straddle, got_m1, got_m8, got_qsa) = run_pass(true);

            // Clear spill table before assertions
            cuda_check(
                unsafe { fc_kv_spill_register(dev, std::ptr::null(), std::ptr::null(), 0, 0) },
                "cleanup clear",
            );

            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
            };
            let e_straddle = max_diff(&ref_straddle, &got_straddle);
            let e_m1 = max_diff(&ref_m1, &got_m1);
            let e_m8 = max_diff(&ref_m8, &got_m8);
            let e_qsa = max_diff(&ref_qsa, &got_qsa);

            // Verify zero-copy Host RAM spill bytes [0..(208-64)) match flat VRAM [64..208) BIT-FOR-BIT!
            let check_bytes = (total_toks - vram_ctx) * nkv * row_b;
            let mut flat_k_host = vec![0u8; full_bytes];
            let mut flat_v_host = vec![0u8; full_bytes];
            unsafe {
                cuda_check(fc_memcpy_d2h(flat_k_host.as_mut_ptr() as *mut c_void, flat_k.ptr, full_bytes), "d2h flat_k");
                cuda_check(fc_memcpy_d2h(flat_v_host.as_mut_ptr() as *mut c_void, flat_v.ptr, full_bytes), "d2h flat_v");
            }
            let spill_k_slice = unsafe {
                std::slice::from_raw_parts(tier_k_spill.host_mapped.expect("host_mapped k") as *const u8, check_bytes)
            };
            let spill_v_slice = unsafe {
                std::slice::from_raw_parts(tier_v_spill.host_mapped.expect("host_mapped v") as *const u8, check_bytes)
            };
            assert!(spill_k_slice.iter().any(|&b| b != 0), "k_spill host RAM was all zeros!");
            assert!(spill_v_slice.iter().any(|&b| b != 0), "v_spill host RAM was all zeros!");
            assert_eq!(spill_k_slice, &flat_k_host[vram_bytes..vram_bytes + check_bytes], "k_spill bytes diverged from flat VRAM!");
            assert_eq!(spill_v_slice, &flat_v_host[vram_bytes..vram_bytes + check_bytes], "v_spill bytes diverged from flat VRAM!");

            let label = if kv_q8 { "Q8_0" } else { "F16" };
            eprintln!(
                "[Tiered KV test dev={dev} {label}] straddle_err={e_straddle:.2e} m1_err={e_m1:.2e} m8_err={e_m8:.2e} qsa_err={e_qsa:.2e} | host_spill={check_bytes} B bit-exact!"
            );
            assert!(e_straddle < 1e-5, "{label} straddle err {e_straddle}");
            assert!(e_m1 < 1e-5, "{label} m1 err {e_m1}");
            assert!(e_m8 < 1e-5, "{label} m8 err {e_m8}");
            assert!(e_qsa < 1e-5, "{label} qsa err {e_qsa}");
        }

        unsafe { let _ = fc_stream_destroy(stream); }
        }
    }
}

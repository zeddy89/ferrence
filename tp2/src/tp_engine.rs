#![allow(dead_code)]
use crate::basalt_file::ModelSource;
use crate::engine::{EnginePrefixState, Qwen4Engine, TOPK_BLOCKS, TOPK_CANDIDATES, TOPK_PER_BLK};
use crate::ffi::*;
use crate::gguf::Qwen4HParams;
use crate::ple;
use crate::kv_snapshot::{split_range, LiveKv};
use crate::weights::{GpuTensor, LayerWeights, MixerWeights, Tp2Weights};
use crate::draft_tree::{DraftTree, META_WORDS};
use anyhow::{bail, Result};
use std::os::raw::{c_int, c_void};
use std::rc::Rc;

struct RankScratch {
    dev: c_int,
    stream: *mut c_void,
    max_batch: usize,
    res_hc: DevBuf,
    xn: Rc<DevBuf>,
    lo_inject: DevBuf,
    lo: DevBuf,
    inject: DevBuf,
    cur: Rc<DevBuf>,
    block_out: DevBuf,
    // GDN scratch (half-width)
    qkv_z: Rc<DevBuf>,
    qkv_conv: Rc<DevBuf>,
    ba: DevBuf,
    beta: DevBuf,
    gdn_gate: DevBuf,
    gdn_out: Rc<DevBuf>,
    gdn_normed: Rc<DevBuf>,
    // FullAttn scratch (half-width)
    q_full: Rc<DevBuf>,
    k_tmp: DevBuf,
    v_tmp: DevBuf,
    q_rot: Rc<DevBuf>,
    attn_gate: Rc<DevBuf>,
    attn_gated: Rc<DevBuf>,
    // PLE scratch (replicated; ple_key aliases s.xn since Layer 1 PLE runs before hc_attn_norm!)
    ple_emb: DevBuf,
    ple_val: Rc<DevBuf>,
    ple_gated: Rc<DevBuf>,
    ple_normed: DevBuf,
    // MoE scratch (half-width inter)
    router_logits: DevBuf,
    expert_ids: DevBuf,
    expert_wts: DevBuf,
    moe_h: Rc<DevBuf>,
    shexp_h: DevBuf,
    shexp_out: Rc<DevBuf>,
    shexp_scalar: DevBuf,
    qx_xn: Rc<DevBuf>,
    qx_cur: DevBuf,
    qh_moe: DevBuf,
    // Input / Output (vocab half)
    tok_ids: DevBuf,
    d_pos: DevBuf,
    logits_half: DevBuf,       // [vocab_half] for M=1 / prefill last token
    argmax_val: DevBuf,        // [8] f32
    argmax_idx: DevBuf,        // [8] i32
    argmax_val_host: PinnedHostBuf, // [8] f32
    argmax_idx_host: PinnedHostBuf, // [8] i32
    topk_vals_dev: DevBuf,
    topk_ids_dev: DevBuf,
    topk_vals_host: PinnedHostBuf,
    topk_ids_host: PinnedHostBuf,
}

impl RankScratch {
    fn new(dev: c_int, hp: &Qwen4HParams, hp_loc: &Qwen4HParams, vocab_half: usize, max_batch: usize) -> Self {
        cuda_check(unsafe { fc_set_device(dev) }, "tp set_device");
        let mut stream: *mut c_void = std::ptr::null_mut();
        cuda_check(unsafe { fc_stream_create(&mut stream) }, "tp stream_create");
        let f = |n: usize| DevBuf::alloc(dev, n * 4);
        let m = max_batch;
        let hc_dim = hp.hc * hp.n_embd;
        let qkv_dim = (2 * hp_loc.ssm_n_group + hp_loc.ssm_dt_rank) * hp_loc.ssm_d_state; // 4096
        let total_qkvz = qkv_dim + hp_loc.ssm_d_inner; // 6144
        // Each rank enqueues these stages in order on a single stream.
        // Three allocations back views with disjoint lifetimes, including
        // captured graphs. Per-layer rollback data, tap outputs, PLE input,
        // PLE snapshots and the residual stream have separate storage.
        // A: PLE gate -> HC quant -> mixer projection -> gated attention
        //    -> HC quant -> expert intermediates
        // B: HC norm -> conv or rotated Q -> normalized GDN -> shared expert
        // C: PLE value -> mixed input -> GDN output or attention gate -> FFN input
        let attn_dim = hp_loc.n_head * hp_loc.head_dim;
        let a = Rc::new(f(m * hc_dim.max(total_qkvz).max(2 * attn_dim)
            .max(hp.n_expert_used * hp_loc.n_ff_exp)));
        let b = Rc::new(f(m * hc_dim.max(qkv_dim).max(attn_dim)
            .max(hp_loc.ssm_d_inner).max(hp.n_embd)));
        let c = Rc::new(f(m * hp.n_embd.max(hp_loc.ssm_d_inner).max(attn_dim)));
        // The m>=16 projections and MoE dispatch use GEMM without Q8 scratch.
        let short = m.min(15);
        Self {
            dev,
            stream,
            max_batch,
            res_hc: f(m * hc_dim),
            xn: b.clone(),
            lo_inject: f(m * (hp.hc_low_rank + hp.hc)),
            lo: f(m * hp.hc_low_rank),
            inject: f(m * hp.hc),
            cur: c.clone(),
            block_out: f(m * hp.n_embd),
            qkv_z: a.clone(),
            qkv_conv: b.clone(),
            ba: f(m * 2 * hp_loc.ssm_dt_rank),
            beta: f(m * hp_loc.ssm_dt_rank),
            gdn_gate: f(m * hp_loc.ssm_dt_rank),
            gdn_out: c.clone(),
            gdn_normed: b.clone(),
            q_full: a.clone(),
            k_tmp: f(m * hp_loc.n_head_kv * hp_loc.head_dim),
            v_tmp: f(m * hp_loc.n_head_kv * hp_loc.head_dim),
            q_rot: b.clone(),
            attn_gate: c.clone(),
            attn_gated: a.clone(),
            ple_emb: f(m * hp.n_embd),
            ple_val: c.clone(),
            ple_gated: a.clone(),
            ple_normed: f(m * hc_dim),
            router_logits: f(m * hp.n_expert),
            expert_ids: f(m * hp.n_expert_used),
            expert_wts: f(m * hp.n_expert_used),
            moe_h: a.clone(),
            shexp_h: f(m * hp_loc.n_ff_shexp),
            shexp_out: b.clone(),
            shexp_scalar: f(m),
            qx_xn: a.clone(),
            qx_cur: DevBuf::alloc(dev, short * (hp.n_embd / 32) * 36),
            qh_moe: DevBuf::alloc(dev, short * hp.n_expert_used * (hp_loc.n_ff_exp / 32) * 36),
            tok_ids: f(m),
            d_pos: f(META_WORDS),
            logits_half: f(vocab_half),
            argmax_val: f(8),
            argmax_idx: f(8),
            argmax_val_host: PinnedHostBuf::alloc(8 * 4),
            argmax_idx_host: PinnedHostBuf::alloc(8 * 4),
            topk_vals_dev: DevBuf::alloc(dev, 8 * TOPK_CANDIDATES * 4),
            topk_ids_dev: DevBuf::alloc(dev, 8 * TOPK_CANDIDATES * 4),
            topk_vals_host: PinnedHostBuf::alloc(8 * TOPK_CANDIDATES * 4),
            topk_ids_host: PinnedHostBuf::alloc(8 * TOPK_CANDIDATES * 4),
        }
    }
}

impl Drop for RankScratch {
    fn drop(&mut self) {
        unsafe {
            let _ = fc_set_device(self.dev);
            let _ = fc_stream_destroy(self.stream);
        }
    }
}

enum TpLayerState {
    Gdn {
        conv_state: DevBuf, // [4096, 3] f32
        ssm_ptr: *mut f32,  // into L2-persisting gdn_pool[rank]
    },
    FullAttn {
        k_cache: DevBuf,         // [vram_ctx, 1, 256] f16 or q8 (VRAM Tier 0)
        v_cache: DevBuf,
        k_spill: Option<DevBuf>, // [max_ctx - vram_ctx, 1, 256] host-mapped (Host RAM Tier 1)
        v_spill: Option<DevBuf>,
        kv_q8: bool,
    },
}

#[derive(Clone, Copy)]
enum LayerStatePtrs {
    Gdn {
        conv_state: *mut f32,
        ssm_ptr: *mut f32,
    },
    FullAttn {
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        kv_q8: bool,
    },
}

impl TpLayerState {
    fn as_ptrs(&self) -> LayerStatePtrs {
        match self {
            TpLayerState::Gdn { conv_state, ssm_ptr } => LayerStatePtrs::Gdn {
                conv_state: conv_state.as_f32_mut(),
                ssm_ptr: *ssm_ptr,
            },
            TpLayerState::FullAttn { k_cache, v_cache, kv_q8, .. } => LayerStatePtrs::FullAttn {
                k_cache: k_cache.ptr,
                v_cache: v_cache.ptr,
                kv_q8: *kv_q8,
            },
        }
    }
}

struct MultiSlotRankBufs {
    extra_gdn_pool: DevBuf,         // [(max_slots - 1) * n_gdn * gdn_layer_bytes]
    extra_conv_pool: DevBuf,        // [(max_slots - 1) * n_gdn * conv_layer_bytes]
    extra_ple_pool: Option<DevBuf>, // [(max_slots - 1) * ple_bytes]
    gdn_slot_bytes: usize,
    conv_slot_bytes: usize,
    ple_slot_bytes: usize,
    d_ple_ptrs: Option<DevBuf>,
    d_gdn_conv_ptrs: Vec<Option<DevBuf>>,
    d_gdn_ssm_ptrs: Vec<Option<DevBuf>>,
    ple_ptrs: Vec<*mut f32>,
    gdn_conv_ptrs: Vec<Vec<*mut f32>>,
    gdn_ssm_ptrs: Vec<Vec<*mut f32>>,
    d_slot_ids: DevBuf,
    d_slot_pos: DevBuf,
    d_slot_kv_base: DevBuf,
    batched_logits_half: Option<DevBuf>,
    graphs: [*mut c_void; 9],
}

impl Drop for MultiSlotRankBufs {
    fn drop(&mut self) {
        for &g in &self.graphs {
            if !g.is_null() {
                unsafe { let _ = fc_graph_exec_destroy(g); }
            }
        }
    }
}

struct MultiSlotState {
    max_slots: usize,
    slot_ctx_cap: usize,
    ranks: [MultiSlotRankBufs; 2],
    slot_ids_host: PinnedHostBuf,
    slot_pos_host: PinnedHostBuf,
    slot_kv_base_host: PinnedHostBuf,
    slot_pos: Vec<usize>,
    slot_history: Vec<Vec<i32>>,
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

// ABI shared with FcTreeRows in tree_verify.cuh.
#[repr(C)]
struct TreeRows {
    data: *mut c_void,
    spill: *mut c_void,
    words: i32,
    vram_ctx: i32,
}

// Borrowed device addresses, one record per recurrent layer. The buffers
// belong to this engine and remain at stable addresses for graph replay.
#[repr(C)]
struct ReplayLayer {
    state: *mut f32,
    conv: *mut f32,
    conv_snapshot: *const f32,
    raw: *const f32,
    qkv: *const f32,
    gate: *const f32,
    beta: *const f32,
}

struct TpVerifyRankBufs {
    replay_layers: Option<DevBuf>,
    tree_graphs: [*mut c_void; 9],
    tree_rows: Option<DevBuf>,
    gdn_snap: DevBuf,
    spec_ssm_ptrs: Vec<Option<*mut f32>>,
    conv_snaps: Vec<Option<DevBuf>>,
    saved_qkv_raw: Vec<Option<DevBuf>>,
    saved_qkv_conv: Vec<Option<DevBuf>>,
    saved_gate: Vec<Option<DevBuf>>,
    saved_beta: Vec<Option<DevBuf>>,
    ple_snap: Option<DevBuf>,
    ple_saved_normed: Option<DevBuf>,
    verify_logits_half: DevBuf, // [8, vocab_half]
    graphs: [*mut c_void; 9],
    // 0 commits the entire snapshot. 1..=7 replay that many accepted rows.
    rollback_graphs: [*mut c_void; 8],
}

impl Drop for TpVerifyRankBufs {
    fn drop(&mut self) {
        for &g in self.graphs.iter().chain(&self.tree_graphs).chain(&self.rollback_graphs) {
            if !g.is_null() {
                unsafe { let _ = fc_graph_exec_destroy(g); }
            }
        }
    }
}

pub struct TpVerifyBufs {
    ranks: [TpVerifyRankBufs; 2],
    pub target_features: DevBuf, // [max_batch, 5 * embd] on rank 0 (RTX 5080)
    tap_layers: Vec<usize>,
}

pub struct Tp2Engine<'a> {
    pub model: &'a ModelSource,
    pub hp: Qwen4HParams,
    pub hp_loc: Qwen4HParams,
    pub weights: Tp2Weights,
    comm: FcTpComm,
    bf16_wire: bool,
    ranks: [RankScratch; 2],
    gdn_pools: [DevBuf; 2],
    layer_states: [Vec<TpLayerState>; 2],
    ple_conv_states: [Option<DevBuf>; 2],
    ple_host_buf: PinnedHostBuf,
    tok_host_buf: PinnedHostBuf,
    pos_host_buf: PinnedHostBuf,
    topk_vals_dev: [DevBuf; 2],
    topk_ids_dev: [DevBuf; 2],
    graph_m1: [*mut c_void; 2],
    pub use_graphs: bool,
    pub history_tokens: Vec<i32>,
    live_kv: LiveKv,
    pub pos: usize,
    pub max_ctx: usize,
    pub vram_ctx: usize,
    pub kv_q8: bool,
    pub verify: Option<TpVerifyBufs>,
    multi_slot: Option<MultiSlotState>,
}

impl<'a> Drop for Tp2Engine<'a> {
    fn drop(&mut self) {
        for &g in &self.graph_m1 {
            if !g.is_null() {
                unsafe { let _ = fc_graph_exec_destroy(g); }
            }
        }
        for rank in 0..2 {
            unsafe {
                let _ = fc_kv_spill_register(
                    self.weights.devs[rank],
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    0,
                );
            }
        }
        unsafe { let _ = fc_tp_destroy_comm(&mut self.comm); }
    }
}

impl<'a> Tp2Engine<'a> {
    pub fn new(
        model: &'a ModelSource,
        hp: Qwen4HParams,
        max_ctx: usize,
        max_batch: usize,
        use_graphs: bool,
        use_l2_persist: bool,
        kv_q8: bool,
        bf16_wire: bool,
        max_slots: usize,
    ) -> Result<Self> {
        anyhow::ensure!(max_batch >= max_slots.clamp(1, 8),
            "--max-batch must cover all active TP2 slots");
        let basalt = match model {
            ModelSource::Basalt(b) => b,
            ModelSource::Gguf(_) => bail!("--tp 2 currently requires a .basalt NVFP4 model file"),
        };
        let weights = Tp2Weights::load_basalt(basalt, &hp)?;

        let mut hp_loc = hp.clone();
        hp_loc.n_head = hp.n_head / 2;
        hp_loc.n_head_kv = hp.n_head_kv / 2;
        hp_loc.ssm_n_group = hp.ssm_n_group / 2;
        hp_loc.ssm_dt_rank = hp.ssm_dt_rank / 2;
        hp_loc.ssm_d_inner = hp.ssm_d_inner / 2;
        hp_loc.n_ff_exp = hp.n_ff_exp / 2;
        hp_loc.n_ff_shexp = hp.n_ff_shexp / 2;

        let vocab_half = weights.vocab_split;
        assert_eq!(vocab_half * 2, hp.n_vocab, "n_vocab must be even for TP=2");

        // Init P2P communicator (80 AllReduce sites, max M=8 -> 16384 floats/site, prefill max_batch*2048)
        let mut comm = FcTpComm::default();
        let n_sites = (hp.n_layer * 2) as c_int;
        let max_n = (8 * hp.n_embd) as c_int;
        let max_pf_n = (max_batch * hp.n_embd) as c_int;
        cuda_check(
            unsafe { fc_tp_init_comm(weights.devs[0], weights.devs[1], n_sites, max_n, max_pf_n, &mut comm) },
            "fc_tp_init_comm",
        );
        println!(
            "TP=2 P2P AllReduce initialized: GPU {} <-> GPU {} ({} sites, wire={})",
            weights.devs[0], weights.devs[1], n_sites, if bf16_wire { "BF16" } else { "FP32" }
        );

        let r0 = RankScratch::new(weights.devs[0], &hp, &hp_loc, vocab_half, max_batch);
        let r1 = RankScratch::new(weights.devs[1], &hp, &hp_loc, vocab_half, max_batch);
        let ranks = [r0, r1];
        for r in 0..2 {
            cuda_check(unsafe { fc_init_scratch(weights.devs[r]) }, "tp init_scratch");
        }

        let gdn_layer_bytes = hp_loc.ssm_dt_rank * hp_loc.ssm_d_state * hp_loc.ssm_d_state * 4; // 16*128*128*4 = 1 MiB!
        let n_gdn = hp.is_recr.iter().filter(|&&b| b).count(); // 30 -> 30 MiB per GPU!
        let qkv_dim_loc = (2 * hp_loc.ssm_n_group + hp_loc.ssm_dt_rank) * hp_loc.ssm_d_state; // 4096
        let kv_row_bytes = if kv_q8 { 272usize } else { hp_loc.head_dim * 2 };
        let vram_ctx = crate::weights::compute_kv_vram_ctx(max_ctx);
        let spill_ctx = max_ctx.saturating_sub(vram_ctx);
        let n_attn = hp.is_recr.iter().filter(|&&b| !b).count();

        let mut gdn_pools_vec = Vec::with_capacity(2);
        let mut layer_states_vec = Vec::with_capacity(2);
        let mut ple_states_vec = Vec::with_capacity(2);

        for rank in 0..2 {
            let dev = weights.devs[rank];
            let pool = DevBuf::alloc_zero(dev, (n_gdn * gdn_layer_bytes).max(16));
            let mut lstates = Vec::with_capacity(hp.n_layer);
            let mut spill_vram_ptrs: Vec<*const c_void> = Vec::new();
            let mut spill_host_ptrs: Vec<*mut c_void> = Vec::new();
            let mut g_idx = 0usize;
            for il in 0..hp.n_layer {
                if hp.is_recr[il] {
                    let ssm_ptr = unsafe { (pool.ptr as *mut u8).add(g_idx * gdn_layer_bytes) as *mut f32 };
                    g_idx += 1;
                    lstates.push(TpLayerState::Gdn {
                        conv_state: DevBuf::alloc_zero(dev, qkv_dim_loc * (hp.ssm_d_conv - 1) * 4),
                        ssm_ptr,
                    });
                } else {
                    let kv_vram_bytes = vram_ctx * hp_loc.n_head_kv * kv_row_bytes;
                    let k_cache = DevBuf::alloc_zero(dev, kv_vram_bytes);
                    let v_cache = DevBuf::alloc_zero(dev, kv_vram_bytes);
                    let (k_spill, v_spill) = if spill_ctx > 0 {
                        let kv_spill_bytes = spill_ctx * hp_loc.n_head_kv * kv_row_bytes;
                        let ks = DevBuf::alloc_host_mapped_zero(dev, kv_spill_bytes);
                        let vs = DevBuf::alloc_host_mapped_zero(dev, kv_spill_bytes);
                        spill_vram_ptrs.push(k_cache.ptr as *const c_void);
                        spill_host_ptrs.push(ks.ptr);
                        spill_vram_ptrs.push(v_cache.ptr as *const c_void);
                        spill_host_ptrs.push(vs.ptr);
                        (Some(ks), Some(vs))
                    } else {
                        (None, None)
                    };
                    lstates.push(TpLayerState::FullAttn {
                        k_cache,
                        v_cache,
                        k_spill,
                        v_spill,
                        kv_q8,
                    });
                }
            }
            if !spill_vram_ptrs.is_empty() {
                cuda_check(unsafe {
                    fc_kv_spill_register(
                        dev,
                        spill_vram_ptrs.as_ptr(),
                        spill_host_ptrs.as_ptr(),
                        spill_vram_ptrs.len() as c_int,
                        vram_ctx as c_int,
                    )
                }, "tp kv_spill_register");
            } else {
                cuda_check(unsafe {
                    fc_kv_spill_register(dev, std::ptr::null(), std::ptr::null(), 0, 0)
                }, "tp kv_spill_clear");
            }
            let ple_st = if hp.ple_layer.is_some() {
                Some(DevBuf::alloc_zero(dev, hp.hc * hp.n_embd * (hp.ple_conv_kernel - 1) * hp.ple_ngram_size * 4))
            } else {
                None
            };
            gdn_pools_vec.push(pool);
            layer_states_vec.push(lstates);
            ple_states_vec.push(ple_st);
        }
        if spill_ctx > 0 {
            let vram_gib = (2 * n_attn * vram_ctx * hp_loc.n_head_kv * kv_row_bytes * 2) as f64 / (1024.0 * 1024.0 * 1024.0);
            let spill_gib = (2 * n_attn * spill_ctx * hp_loc.n_head_kv * kv_row_bytes * 2) as f64 / (1024.0 * 1024.0 * 1024.0);
            println!(
                "  [KV Tier] TP=2 Tiered {}k KV active: 0..{} in VRAM ({:.2} GiB total, {:.2} GiB/GPU) + {}..{} in zero-copy host RAM ({:.2} GiB total)",
                max_ctx / 1024, vram_ctx, vram_gib, vram_gib / 2.0, vram_ctx, max_ctx, spill_gib
            );
        }
        let [pool0, pool1]: [DevBuf; 2] = gdn_pools_vec.try_into().ok().unwrap();
        let [ls0, ls1]: [Vec<TpLayerState>; 2] = layer_states_vec.try_into().ok().unwrap();
        let [ple0, ple1]: [Option<DevBuf>; 2] = ple_states_vec.try_into().ok().unwrap();

        if use_l2_persist {
            let pools = [&pool0, &pool1];
            for rank in 0..2 {
                let mut info = FerrenceDeviceInfo {
                    device_id: 0, name: [0; 128], sm_major: 0, sm_minor: 0,
                    multi_processor_count: 0, total_mem_bytes: 0, free_mem_bytes: 0,
                    l2_cache_bytes: 0, persisting_l2_max_bytes: 0,
                };
                cuda_check(unsafe { fc_device_info(weights.devs[rank], &mut info) }, "tp l2 info");
                let pin = pools[rank].bytes.min(info.persisting_l2_max_bytes);
                if pin > 0 && info.l2_cache_bytes >= pin + 16 * 1024 * 1024 {
                    cuda_check(unsafe { fc_set_l2_persist(weights.devs[rank], ranks[rank].stream, pools[rank].ptr, pin) }, "tp l2 persist");
                    println!("  Rank{} (GPU {}) L2 Persistence: ON ({:.1} MiB / {:.1} MiB, {} half-GDN layers)",
                        rank, weights.devs[rank], pin as f64 / 1048576.0, info.l2_cache_bytes as f64 / 1048576.0, n_gdn);
                }
            }
        }

        let topk_vals_dev = [
            DevBuf::alloc(weights.devs[0], 8 * crate::engine::TOPK_CANDIDATES * 4),
            DevBuf::alloc(weights.devs[1], 8 * crate::engine::TOPK_CANDIDATES * 4),
        ];
        let topk_ids_dev = [
            DevBuf::alloc(weights.devs[0], 8 * crate::engine::TOPK_CANDIDATES * 4),
            DevBuf::alloc(weights.devs[1], 8 * crate::engine::TOPK_CANDIDATES * 4),
        ];

        let mut eng = Self {
            model,
            hp: hp.clone(),
            hp_loc,
            weights,
            comm,
            bf16_wire,
            ranks,
            gdn_pools: [pool0, pool1],
            layer_states: [ls0, ls1],
            ple_conv_states: [ple0, ple1],
            ple_host_buf: PinnedHostBuf::alloc(max_batch * hp.n_embd * 4),
            tok_host_buf: PinnedHostBuf::alloc(max_batch * 4),
            pos_host_buf: PinnedHostBuf::alloc(META_WORDS * 4),
            topk_vals_dev,
            topk_ids_dev,
            graph_m1: [std::ptr::null_mut(); 2],
            use_graphs,
            history_tokens: Vec::with_capacity(max_ctx),
            live_kv: LiveKv::default(),
            pos: 0,
            max_ctx,
            vram_ctx,
            kv_q8,
            verify: None,
            multi_slot: None,
        };
        let clamped_slots = max_slots.clamp(1, 8);
        if clamped_slots > 1 {
            eng.init_multi_slot(clamped_slots);
        }
        if use_graphs {
            eng.capture_decode_graphs();
        }
        Ok(eng)
    }

    pub fn max_batch(&self) -> usize { self.ranks[0].max_batch }
    pub fn stage1_dev(&self) -> c_int { self.weights.devs[0] }
    pub fn stage1_stream(&self) -> *mut c_void { self.ranks[0].stream }
    pub fn lm_head_info(&self) -> (*const c_void, c_int) {
        (self.weights.output_r0_full.ptr(), self.weights.output_r0_full.dt())
    }
    pub fn target_features_ptr(&self) -> *const f32 {
        self.verify.as_ref().unwrap().target_features.as_f32()
    }

    pub fn reset(&mut self) {
        for rank in 0..2 {
            cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp reset sdev");
            cuda_check(unsafe { fc_stream_sync(self.ranks[rank].stream) }, "tp reset sync");
        }
        self.pos = 0;
        self.live_kv.reset();
        self.history_tokens.clear();
        for rank in 0..2 {
            cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp reset dev");
            cuda_check(unsafe { fc_memset_async(self.gdn_pools[rank].ptr, 0, self.gdn_pools[rank].bytes, self.ranks[rank].stream) }, "tp reset gdn");
            for st in &self.layer_states[rank] {
                if let TpLayerState::Gdn { conv_state, .. } = st {
                    cuda_check(unsafe { fc_memset_async(conv_state.ptr, 0, conv_state.bytes, self.ranks[rank].stream) }, "tp reset conv");
                }
            }
            if let Some(ref p) = self.ple_conv_states[rank] {
                cuda_check(unsafe { fc_memset_async(p.ptr, 0, p.bytes, self.ranks[rank].stream) }, "tp reset ple");
            }
            cuda_check(unsafe { fc_stream_sync(self.ranks[rank].stream) }, "tp reset sync");
        }
    }

    #[inline]
    fn fast_fp8_hc_enabled() -> bool {
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHE.get_or_init(|| std::env::var("FERRENCE_DISABLE_FAST_DENSE").as_deref() != Ok("1"))
    }

    #[inline]
    fn can_fp8_hc_mix(hp: &Qwen4HParams, w_down: &GpuTensor, w_inject: Option<&GpuTensor>, w_up: &GpuTensor, m: c_int) -> bool {
        m >= 16
            && Self::fast_fp8_hc_enabled()
            && hp.n_embd == 2048
            && hp.hc == 4
            && hp.hc_low_rank == 256
            && w_down.dt() == 42
            && w_up.dt() == 42
            && w_inject.map(|t| t.dt() == 30).unwrap_or(true)
    }

    fn run_hc_mix(
        s: &RankScratch,
        hp: &Qwen4HParams,
        w_norm: &GpuTensor,
        w_down: &GpuTensor,
        w_inject: Option<&GpuTensor>,
        w_up: &GpuTensor,
        has_inject: bool,
        res_hc_ptr: *const f32,
        m: c_int,
        skip_norm: bool,
    ) {
        let embd = hp.n_embd as c_int;
        let hc = hp.hc as c_int;
        let hc_dim = embd * hc;
        let lr = hp.hc_low_rank as c_int;
        unsafe {
            if m >= 16 {
                if Self::can_fp8_hc_mix(hp, w_down, w_inject, w_up, m) {
                    if !skip_norm {
                        cuda_check(fc_hc_norm_fp8(res_hc_ptr, w_norm.f32_ptr(), s.qx_xn.ptr, m, embd, hc, hp.rms_eps, s.stream), "tp hc_norm_fp8");
                    }
                    let wi_ptr = if has_inject { w_inject.map(|t| t.ptr()).unwrap_or(std::ptr::null()) } else { std::ptr::null() };
                    let inj_out = if has_inject && !wi_ptr.is_null() { s.inject.as_f32_mut() } else { std::ptr::null_mut() };
                    cuda_check(fc_blas_hc_mix_fp8(
                        w_down.ptr(), wi_ptr, w_up.ptr(),
                        s.qx_xn.ptr, inj_out, s.cur.as_f32_mut(),
                        m, embd, hc, lr, s.stream,
                    ), "tp blas_hc_mix_fp8");
                } else {
                    if !skip_norm {
                        cuda_check(fc_hc_norm(res_hc_ptr, w_norm.f32_ptr(), s.xn.as_f32_mut(), m, embd, hc, hp.rms_eps, s.stream), "tp hc_norm");
                    }
                    cuda_check(fc_blas_gemm(w_down.ptr(), w_down.dt(), s.xn.as_f32(), s.lo_inject.as_f32_mut(), m, lr, hc_dim, s.stream), "tp blas_hc_down");
                    if let Some(wi) = w_inject {
                        if has_inject {
                            cuda_check(fc_blas_gemm(wi.ptr(), wi.dt(), s.xn.as_f32(), s.inject.as_f32_mut(), m, hc, hc_dim, s.stream), "tp blas_hc_inj");
                        }
                    }
                    cuda_check(fc_hc_scale_silu_split(s.lo_inject.as_f32(), s.lo.as_f32_mut(), std::ptr::null_mut(), m, lr, hc, 0, s.stream), "tp hc_silu");
                    cuda_check(fc_blas_hc_up_pre_mix(w_up.ptr(), w_up.dt(), s.lo.as_f32(), s.xn.as_f32(), s.cur.as_f32_mut(), m, embd, hc, lr, s.stream), "tp blas_hc_up");
                }
            } else {
                if m <= 8 && w_down.dt() == 42 {
                    if !skip_norm {
                        cuda_check(fc_hc_norm_f16(res_hc_ptr, w_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr, m, embd, hc, hp.rms_eps, s.stream), "tp hc_norm_f16");
                    }
                    cuda_check(fc_hc_down_silu_row_fp8_bf16(
                        w_down.ptr(), s.qx_xn.ptr, s.lo.as_f32_mut(), m, lr, hc_dim, hc, s.stream,
                    ), "tp hc_down_silu_bf16");
                } else {
                    if !skip_norm {
                        cuda_check(fc_hc_norm_q8_1(res_hc_ptr, w_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr, m, embd, hc, hp.rms_eps, s.stream), "tp hc_norm_q8");
                    }
                    cuda_check(fc_gemv_q8_1(w_down.ptr(), w_down.dt(), s.qx_xn.ptr, s.xn.as_f32(), s.lo_inject.as_f32_mut(), m, lr, hc_dim, s.stream), "tp hc_down");
                    cuda_check(fc_hc_scale_silu_split(s.lo_inject.as_f32(), s.lo.as_f32_mut(), std::ptr::null_mut(), m, lr, hc, 0, s.stream), "tp hc_silu");
                }
                if let Some(wi) = w_inject {
                    if has_inject {
                        cuda_check(fc_gemv(wi.ptr(), wi.dt(), s.xn.as_f32(), s.inject.as_f32_mut(), m, hc, hc_dim, s.stream), "tp hc_inj");
                    }
                }
                cuda_check(fc_hc_up_pre_mix(w_up.ptr(), w_up.dt(), s.lo.as_f32(), s.xn.as_f32(), s.cur.as_f32_mut(), m, embd, hc, lr, s.stream), "tp hc_up");
            }
        }
    }

    /// Run part 1 of layer `il` on `rank`: PLE (if layer 1) -> hc_attn -> half-width Mixer -> partial `block_out`.
    fn run_layer_mixer(
        s: &RankScratch,
        hp: &Qwen4HParams,
        hp_loc: &Qwen4HParams,
        lw: &LayerWeights,
        st: LayerStatePtrs,
        ple_conv_ptr: Option<*mut f32>,
        m: c_int,
        pos_start: c_int,
        use_dpos: bool,
        gdn_rec: Option<GdnVerifyRec>,
        skip_attn_norm: bool,
        tap_out: Option<(*mut f32, c_int, c_int)>,
        state_only: bool,
        tree: bool,
    ) {
        debug_assert!(!state_only || (m >= 16 && !use_dpos && gdn_rec.is_none()));
        let embd = hp.n_embd as c_int;
        let hc = hp.hc as c_int;
        let hc_dim = embd * hc;

        if let Some(ref pw) = lw.ple {
            let pst = ple_conv_ptr.expect("ple_conv_ptr missing");
            unsafe {
                // ple_key aliases s.xn (skip_attn_norm is always false on PLE layer!)
                if m >= 16 {
                    cuda_check(fc_blas_gemm(pw.ple_key.ptr(), pw.ple_key.dt(), s.ple_emb.as_f32(), s.xn.as_f32_mut(), m, hc_dim, embd, s.stream), "tp blas_ple_key");
                    cuda_check(fc_blas_gemm(pw.ple_value.ptr(), pw.ple_value.dt(), s.ple_emb.as_f32(), s.ple_val.as_f32_mut(), m, embd, embd, s.stream), "tp blas_ple_val");
                } else {
                    cuda_check(fc_gemv(pw.ple_key.ptr(), pw.ple_key.dt(), s.ple_emb.as_f32(), s.xn.as_f32_mut(), m, hc_dim, embd, s.stream), "tp ple_key");
                    cuda_check(fc_gemv(pw.ple_value.ptr(), pw.ple_value.dt(), s.ple_emb.as_f32(), s.ple_val.as_f32_mut(), m, embd, embd, s.stream), "tp ple_val");
                }
                cuda_check(fc_ple_gate_norm(
                    s.xn.as_f32(), s.ple_val.as_f32(), s.res_hc.as_f32(),
                    pw.ple_norm_key.f32_ptr(), pw.ple_norm_query.f32_ptr(), pw.ple_norm_conv.f32_ptr(),
                    s.ple_gated.as_f32_mut(), s.ple_normed.as_f32_mut(),
                    m, embd, hc, hp.rms_eps, s.stream,
                ), "tp ple_gate");
                if tree {
                    cuda_check(fc_tree_ple(
                        s.res_hc.as_f32_mut(), s.ple_gated.as_f32(), s.ple_normed.as_f32(),
                        pw.ple_conv1d.ptr(), pst, s.d_pos.as_i32(), m, hc_dim, s.stream,
                    ), "tp tree ple");
                } else {
                    cuda_check(fc_ple_dilated_conv_add(
                        s.res_hc.as_f32_mut(), s.ple_gated.as_f32(), s.ple_normed.as_f32(),
                        pw.ple_conv1d.ptr(), pst,
                        m, hc_dim, hp.ple_conv_kernel as c_int, hp.ple_ngram_size as c_int, s.stream,
                    ), "tp ple_conv");
                }
            }
        }

        Self::run_hc_mix(
            s, hp, &lw.hc_attn_norm, &lw.hc_attn_down_inject, lw.hc_attn_inject.as_ref(),
            &lw.hc_attn_up, true, s.res_hc.as_f32(), m, skip_attn_norm,
        );
        if let Some((tp, n_taps, tap_idx)) = tap_out {
            unsafe {
                cuda_check(fc_copy_tap_f32(s.cur.as_f32(), tp, m, embd, n_taps, tap_idx, s.stream), "tp df tap cur");
            }
        }

        match (&lw.mixer, st) {
            (MixerWeights::Gdn(gw), LayerStatePtrs::Gdn { conv_state, ssm_ptr }) => {
                let qkv_dim = ((2 * hp_loc.ssm_n_group + hp_loc.ssm_dt_rank) * hp_loc.ssm_d_state) as c_int; // 4096
                let d_inner = hp_loc.ssm_d_inner as c_int; // 2048
                let total_qkvz = qkv_dim + d_inner; // 6144
                let n_k = hp_loc.ssm_n_group as c_int; // 8
                let n_v = hp_loc.ssm_dt_rank as c_int; // 16
                let hd = hp_loc.ssm_d_state as c_int; // 128
                unsafe {
                    let (qkv_z_p, qkv_c_p, gate_p, beta_p) = if let Some(vr) = gdn_rec {
                        (vr.qkv_z, vr.qkv_conv, vr.gdn_gate, vr.beta)
                    } else {
                        (s.qkv_z.as_f32_mut(), s.qkv_conv.as_f32_mut(), s.gdn_gate.as_f32_mut(), s.beta.as_f32_mut())
                    };
                    if m >= 16 {
                        cuda_check(fc_blas_gemm(gw.attn_qkv_gate.ptr(), gw.attn_qkv_gate.dt(), s.cur.as_f32(), qkv_z_p, m, total_qkvz, embd, s.stream), "tp blas_gdn_qkvz");
                        cuda_check(fc_blas_gemm(gw.ssm_beta_alpha.ptr(), gw.ssm_beta_alpha.dt(), s.cur.as_f32(), s.ba.as_f32_mut(), m, 2 * n_v, embd, s.stream), "tp blas_gdn_ba");
                    } else {
                        cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "tp q_cur_gdn");
                        cuda_check(fc_gemv_q8_1_dual(
                            gw.attn_qkv_gate.ptr(), gw.attn_qkv_gate.dt(), qkv_z_p, total_qkvz,
                            gw.ssm_beta_alpha.ptr(), gw.ssm_beta_alpha.dt(), s.ba.as_f32_mut(), 2 * n_v,
                            s.qx_cur.ptr, s.cur.as_f32(), m, embd, s.stream,
                        ), "tp gdn_qkvz_ba");
                    }
                    if tree {
                        cuda_check(fc_tree_conv(
                            qkv_z_p, gw.ssm_conv1d.f32_ptr(), conv_state, qkv_c_p, s.d_pos.as_i32(),
                            m, qkv_dim, total_qkvz, n_k, hp.rms_eps, s.stream,
                        ), "tp tree conv");
                    } else if let Some(vr) = gdn_rec {
                        cuda_check(fc_gdn_conv_silu_l2_split(qkv_z_p, gw.ssm_conv1d.f32_ptr(), conv_state as *const f32, vr.spec_conv_out, qkv_c_p, m, qkv_dim, total_qkvz, n_k, hd, hp.rms_eps, s.stream), "tp gdn_conv_split");
                    } else {
                        cuda_check(fc_gdn_conv_silu_l2(qkv_z_p, gw.ssm_conv1d.f32_ptr(), conv_state, qkv_c_p, m, qkv_dim, total_qkvz, n_k, hd, hp.rms_eps, s.stream), "tp gdn_conv");
                    }
                    cuda_check(fc_gdn_beta_alpha(s.ba.as_f32(), gw.ssm_dt.f32_ptr(), gw.ssm_a.f32_ptr(), beta_p, gate_p, m, n_v, s.stream), "tp gdn_ba");
                    if tree {
                        cuda_check(fc_tree_recurrence(
                            qkv_c_p, gate_p, beta_p, ssm_ptr, s.gdn_out.as_f32_mut(),
                            s.d_pos.as_i32(), m, n_k, n_v, s.stream,
                        ), "tp tree recurrence");
                    } else if let Some(vr) = gdn_rec {
                        cuda_check(fc_gdn_recurrence_split(qkv_c_p, gate_p, beta_p, ssm_ptr, vr.spec_ssm_out, s.gdn_out.as_f32_mut(), m, n_k, n_v, hd, s.stream), "tp gdn_recr_split");
                    } else {
                        cuda_check(fc_gdn_recurrence(qkv_c_p, gate_p, beta_p, ssm_ptr, s.gdn_out.as_f32_mut(), m, n_k, n_v, hd, s.stream), "tp gdn_recr");
                    }
                    if state_only { return; }
                    if m >= 16 {
                        cuda_check(fc_gdn_norm_sigmoid_gate(s.gdn_out.as_f32(), qkv_z_p, gw.ssm_norm.f32_ptr(), s.gdn_normed.as_f32_mut(), m, n_v, hd, qkv_dim, total_qkvz, hp.rms_eps, s.stream), "tp gdn_norm");
                        cuda_check(fc_blas_gemm(gw.ssm_out.ptr(), gw.ssm_out.dt(), s.gdn_normed.as_f32(), s.block_out.as_f32_mut(), m, embd, d_inner, s.stream), "tp blas_gdn_out");
                    } else {
                        cuda_check(fc_gdn_norm_sigmoid_gate_q8_1(s.gdn_out.as_f32(), qkv_z_p, gw.ssm_norm.f32_ptr(), s.gdn_normed.ptr, m, n_v, hd, qkv_dim, total_qkvz, hp.rms_eps, s.stream), "tp gdn_norm_q8");
                        cuda_check(fc_gemv_q8_1(gw.ssm_out.ptr(), gw.ssm_out.dt(), s.gdn_normed.ptr, s.gdn_normed.as_f32(), s.block_out.as_f32_mut(), m, embd, d_inner, s.stream), "tp gdn_out");
                    }
                }
            }
            (MixerWeights::FullAttn(aw), LayerStatePtrs::FullAttn { k_cache, v_cache, kv_q8 }) => {
                let nh = hp_loc.n_head as c_int; // 8
                let nkv = hp_loc.n_head_kv as c_int; // 1
                let hd = hp_loc.head_dim as c_int; // 256
                let use_kv_q8 = kv_q8;
                unsafe {
                    if m >= 16 {
                        cuda_check(fc_blas_gemm(aw.attn_q.ptr(), aw.attn_q.dt(), s.cur.as_f32(), s.q_full.as_f32_mut(), m, nh * 2 * hd, embd, s.stream), "tp blas_q");
                        cuda_check(fc_blas_gemm(aw.attn_k.ptr(), aw.attn_k.dt(), s.cur.as_f32(), s.k_tmp.as_f32_mut(), m, nkv * hd, embd, s.stream), "tp blas_k");
                        cuda_check(fc_blas_gemm(aw.attn_v.ptr(), aw.attn_v.dt(), s.cur.as_f32(), s.v_tmp.as_f32_mut(), m, nkv * hd, embd, s.stream), "tp blas_v");
                    } else {
                        cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "tp q_cur_attn");
                        cuda_check(fc_gemv_q8_1_triple(
                            aw.attn_q.ptr(), aw.attn_q.dt(), s.q_full.as_f32_mut(), nh * 2 * hd,
                            aw.attn_k.ptr(), aw.attn_k.dt(), s.k_tmp.as_f32_mut(), nkv * hd,
                            aw.attn_v.ptr(), aw.attn_v.dt(), s.v_tmp.as_f32_mut(), nkv * hd,
                            s.qx_cur.ptr, s.cur.as_f32(), m, embd, s.stream,
                        ), "tp attn_qkv");
                    }
                    if tree {
                        cuda_check(fc_tree_attention(
                            s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                            aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                            s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(), k_cache, v_cache, s.attn_gated.ptr,
                            s.d_pos.as_i32(), m, nh, nkv, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                        ), "tp tree attention");
                    } else if use_dpos {
                        if use_kv_q8 {
                            cuda_check(fc_attn_prep_qk_store_kv_dpos_m_q8(
                                s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                                aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                                k_cache, v_cache,
                                s.d_pos.as_i32(), m, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                            ), "tp attn_prep_dpos_q8");
                            cuda_check(fc_attn_gqa_causal_gated_dpos_m_q8_1_kvq8(
                                s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                k_cache, v_cache, s.attn_gated.ptr,
                                s.d_pos.as_i32(), m, nh, nkv, hd, s.stream,
                            ), "tp attn_gqa_dpos_q8");
                        } else {
                            cuda_check(fc_attn_prep_qk_store_kv_dpos_m(
                                s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                                aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                                k_cache, v_cache,
                                s.d_pos.as_i32(), m, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                            ), "tp attn_prep_dpos");
                            cuda_check(fc_attn_gqa_causal_gated_dpos_m_q8_1(
                                s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                k_cache, v_cache, s.attn_gated.ptr,
                                s.d_pos.as_i32(), m, nh, nkv, hd, s.stream,
                            ), "tp attn_gqa_dpos_q8");
                        }
                    } else {
                        if use_kv_q8 {
                            cuda_check(fc_attn_prep_qk_store_kv_q8(
                                s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                                aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                                k_cache, v_cache,
                                m, pos_start, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                            ), "tp attn_prep_q8");
                            if state_only { return; }
                            if m < 16 {
                                cuda_check(fc_attn_gqa_causal_gated_q8_1_kvq8(
                                    s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                    k_cache, v_cache, s.attn_gated.ptr,
                                    m, pos_start, nh, nkv, hd, s.stream,
                                ), "tp attn_gqa_q8");
                            } else {
                                cuda_check(fc_attn_gqa_causal_gated_kvq8(
                                    s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                    k_cache, v_cache, s.attn_gated.as_f32_mut(),
                                    m, pos_start, nh, nkv, hd, s.stream,
                                ), "tp attn_gqa_pf_q8");
                            }
                        } else {
                            cuda_check(fc_attn_prep_qk_store_kv(
                                s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                                aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                                s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                                k_cache, v_cache,
                                m, pos_start, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, s.stream,
                            ), "tp attn_prep");
                            if state_only { return; }
                            if m < 16 {
                                cuda_check(fc_attn_gqa_causal_gated_q8_1(
                                    s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                    k_cache, v_cache, s.attn_gated.ptr,
                                    m, pos_start, nh, nkv, hd, s.stream,
                                ), "tp attn_gqa_f16_q8");
                            } else {
                                cuda_check(fc_attn_gqa_causal_gated(
                                    s.q_rot.as_f32(), s.attn_gate.as_f32(),
                                    k_cache, v_cache, s.attn_gated.as_f32_mut(),
                                    m, pos_start, nh, nkv, hd, s.stream,
                                ), "tp attn_gqa_pf");
                            }
                        }
                    }
                    if m >= 16 {
                        cuda_check(fc_blas_gemm(aw.attn_output.ptr(), aw.attn_output.dt(), s.attn_gated.as_f32(), s.block_out.as_f32_mut(), m, embd, nh * hd, s.stream), "tp blas_attn_out");
                    } else {
                        cuda_check(fc_gemv_q8_1(aw.attn_output.ptr(), aw.attn_output.dt(), s.attn_gated.ptr, s.attn_gated.as_f32(), s.block_out.as_f32_mut(), m, embd, nh * hd, s.stream), "tp attn_out_q8");
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    /// Run part 2 of layer `il` on `rank`: (after mixer AllReduce) hc_combine_norm_ffn -> hc_ffn -> half-width MoE -> partial `block_out`.
    fn run_layer_moe(
        s: &RankScratch,
        hp: &Qwen4HParams,
        hp_loc: &Qwen4HParams,
        lw: &LayerWeights,
        m: c_int,
        skip_pre_combine: bool,
    ) {
        let embd = hp.n_embd as c_int;
        let hc = hp.hc as c_int;
        let n_exp = hp.n_expert as c_int;
        let top_k = hp.n_expert_used as c_int;
        let inter = hp_loc.n_ff_exp as c_int; // 256
        let shexp_inter = hp_loc.n_ff_shexp as c_int; // 256

        if !skip_pre_combine {
            unsafe {
                if m >= 16 {
                    if Self::can_fp8_hc_mix(hp, &lw.hc_ffn_down_inject, lw.hc_ffn_inject.as_ref(), &lw.hc_ffn_up, m) {
                        cuda_check(fc_hc_combine_norm_fp8(
                            s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(),
                            lw.hc_ffn_norm.f32_ptr(), s.qx_xn.ptr,
                            m, embd, hc, hp.rms_eps, s.stream,
                        ), "tp hc_comb_ffn_fp8");
                    } else {
                        cuda_check(fc_hc_combine_norm_f32(
                            s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(),
                            lw.hc_ffn_norm.f32_ptr(), s.xn.as_f32_mut(),
                            m, embd, hc, hp.rms_eps, s.stream,
                        ), "tp hc_comb_ffn_f32");
                    }
                } else {
                    cuda_check(fc_hc_combine_norm_q8_1(
                        s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(),
                        lw.hc_ffn_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr,
                        m, embd, hc, hp.rms_eps, s.stream,
                    ), "tp hc_comb_ffn");
                }
            }
        }

        Self::run_hc_mix(
            s, hp, &lw.hc_ffn_norm, &lw.hc_ffn_down_inject, lw.hc_ffn_inject.as_ref(),
            &lw.hc_ffn_up, true, s.res_hc.as_f32(), m, true,
        );

        unsafe {
            if m >= 16 {
                cuda_check(fc_blas_gemm(lw.ffn_gate_inp.ptr(), lw.ffn_gate_inp.dt(), s.cur.as_f32(), s.router_logits.as_f32_mut(), m, n_exp, embd, s.stream), "tp blas_router");
                cuda_check(fc_moe_router_topk(s.router_logits.as_f32(), s.expert_ids.as_i32_mut(), s.expert_wts.as_f32_mut(), m, n_exp, top_k, s.stream), "tp router_topk");
                cuda_check(fc_blas_dense_gate_up_swiglu(
                    lw.ffn_gate_shexp.ptr(), lw.ffn_gate_shexp.dt(),
                    lw.ffn_up_shexp.ptr(), lw.ffn_up_shexp.dt(),
                    s.cur.as_f32(), s.shexp_h.as_f32_mut(),
                    m, shexp_inter, embd, s.stream,
                ), "tp blas_shexp_gu");
                cuda_check(fc_blas_gemm(lw.ffn_down_shexp.ptr(), lw.ffn_down_shexp.dt(), s.shexp_h.as_f32(), s.shexp_out.as_f32_mut(), m, embd, shexp_inter, s.stream), "tp blas_shexp_dn");
                cuda_check(fc_moe_gate_up_swiglu_q8_1(
                    lw.ffn_gate_exps.ptr(), lw.ffn_gate_exps.dt(),
                    lw.ffn_up_exps.ptr(), lw.ffn_up_exps.dt(),
                    std::ptr::null(), s.cur.as_f32(), s.expert_ids.as_i32(), s.moe_h.as_f32_mut(), std::ptr::null_mut(),
                    m, top_k, inter, embd, s.stream,
                ), "tp pf_moe_gu");
                cuda_check(fc_moe_down_combine_q8_1(
                    lw.ffn_down_exps.ptr(), lw.ffn_down_exps.dt(),
                    std::ptr::null(), s.moe_h.as_f32(), s.expert_ids.as_i32(), s.expert_wts.as_f32(),
                    s.shexp_out.as_f32(), lw.ffn_gate_inp_shexp.f32_ptr(), s.cur.as_f32(),
                    s.shexp_scalar.as_f32_mut(), s.block_out.as_f32_mut(),
                    m, top_k, embd, inter, embd, s.stream,
                ), "tp pf_moe_dn");
            } else {
                cuda_check(fc_gemv(lw.ffn_gate_inp.ptr(), lw.ffn_gate_inp.dt(), s.cur.as_f32(), s.router_logits.as_f32_mut(), m, n_exp, embd, s.stream), "tp router");
                cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "tp q_cur_moe");
                cuda_check(fc_moe_router_topk(s.router_logits.as_f32(), s.expert_ids.as_i32_mut(), s.expert_wts.as_f32_mut(), m, n_exp, top_k, s.stream), "tp router_topk");
                cuda_check(fc_moe_gate_up_swiglu_q8_1(
                    lw.ffn_gate_exps.ptr(), lw.ffn_gate_exps.dt(),
                    lw.ffn_up_exps.ptr(), lw.ffn_up_exps.dt(),
                    s.qx_cur.ptr, s.cur.as_f32(), s.expert_ids.as_i32(), s.moe_h.as_f32_mut(), s.qh_moe.ptr,
                    m, top_k, inter, embd, s.stream,
                ), "tp moe_gu");
                cuda_check(fc_dense_gate_up_swiglu_q8_1(
                    lw.ffn_gate_shexp.ptr(), lw.ffn_gate_shexp.dt(),
                    lw.ffn_up_shexp.ptr(), lw.ffn_up_shexp.dt(),
                    s.qx_cur.ptr, s.cur.as_f32(), s.shexp_h.as_f32_mut(),
                    m, shexp_inter, embd, s.stream,
                ), "tp shexp_gu");
                cuda_check(fc_gemv(lw.ffn_down_shexp.ptr(), lw.ffn_down_shexp.dt(), s.shexp_h.as_f32(), s.shexp_out.as_f32_mut(), m, embd, shexp_inter, s.stream), "tp shexp_dn");
                cuda_check(fc_moe_down_combine_q8_1(
                    lw.ffn_down_exps.ptr(), lw.ffn_down_exps.dt(),
                    s.qh_moe.ptr, s.moe_h.as_f32(), s.expert_ids.as_i32(), s.expert_wts.as_f32(),
                    s.shexp_out.as_f32(), lw.ffn_gate_inp_shexp.f32_ptr(), s.cur.as_f32(),
                    s.shexp_scalar.as_f32_mut(), s.block_out.as_f32_mut(),
                    m, top_k, embd, inter, embd, s.stream,
                ), "tp moe_dn");
            }
        }
    }

    fn run_layer_post_moe(
        s: &RankScratch,
        hp: &Qwen4HParams,
        m: c_int,
        next_hc_norm: Option<*const f32>,
        next_fp8: bool,
    ) {
        let embd = hp.n_embd as c_int;
        let hc = hp.hc as c_int;
        unsafe {
            if let Some(nw) = next_hc_norm {
                if m >= 16 {
                    if next_fp8 {
                        cuda_check(fc_hc_combine_norm_fp8(
                            s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(),
                            nw, s.qx_xn.ptr,
                            m, embd, hc, hp.rms_eps, s.stream,
                        ), "tp post_moe_norm_fp8");
                    } else {
                        cuda_check(fc_hc_combine_norm_f32(
                            s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(),
                            nw, s.xn.as_f32_mut(),
                            m, embd, hc, hp.rms_eps, s.stream,
                        ), "tp post_moe_norm_f32");
                    }
                    return;
                } else {
                    cuda_check(fc_hc_combine_norm_q8_1(
                        s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(),
                        nw, s.xn.as_f32_mut(), s.qx_xn.ptr,
                        m, embd, hc, hp.rms_eps, s.stream,
                    ), "tp post_moe_norm");
                    return;
                }
            }
            cuda_check(fc_hc_combine(s.res_hc.as_f32_mut(), s.block_out.as_f32(), s.inject.as_f32(), m, embd, hc, s.stream), "tp post_moe_comb");
        }
    }

    fn capture_decode_graphs(&mut self) {
        let t0 = std::time::Instant::now();
        let embd = self.hp.n_embd as c_int;
        let hc = self.hp.hc as c_int;
        let v_half = self.weights.vocab_split as c_int;
        let bf16_w: c_int = if self.bf16_wire { 1 } else { 0 };

        for rank in 0..2 {
            let dev = self.weights.devs[rank];
            let s = &self.ranks[rank];
            cuda_check(unsafe { fc_set_device(dev) }, "tp cap m1 dev");
            cuda_check(unsafe { fc_stream_sync(s.stream) }, "tp cap m1 sync");
            cuda_check(unsafe { fc_stream_begin_capture(s.stream) }, "tp cap m1 beg");
            unsafe {
                cuda_check(fc_tp_inc_epoch(&self.comm, rank as c_int, s.stream), "tp inc_ep");
                cuda_check(fc_memcpy_h2d_async(s.tok_ids.ptr, self.tok_host_buf.ptr, 4, s.stream), "tp h2d tok");
                cuda_check(fc_memcpy_h2d_async(s.d_pos.ptr, self.pos_host_buf.ptr, 4, s.stream), "tp h2d pos");
                if self.hp.ple_layer.is_some() {
                    cuda_check(fc_memcpy_h2d_async(s.ple_emb.ptr, self.ple_host_buf.ptr, self.hp.n_embd * 4, s.stream), "tp h2d ple");
                }
                cuda_check(fc_embed_lookup_hc(
                    self.weights.tok_embd[rank].ptr(), self.weights.tok_embd[rank].dt(),
                    s.tok_ids.as_i32(), s.res_hc.as_f32_mut(), 1, embd, hc, s.stream,
                ), "tp emb");
            }
            for il in 0..self.hp.n_layer {
                let skip_in = il > 0 && self.hp.ple_layer != Some(il);
                Self::run_layer_mixer(
                    s, &self.hp, &self.hp_loc, &self.weights.layers[rank][il], self.layer_states[rank][il].as_ptrs(),
                    self.ple_conv_states[rank].as_ref().map(|b| b.as_f32_mut()), 1, 0, true, None, skip_in, None, false, false,
                );
                unsafe {
                    cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                        s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                        self.weights.layers[rank][il].hc_ffn_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr,
                        std::ptr::null_mut(), 0, 0,
                        rank as c_int, (2 * il) as c_int, 1, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                    ), "tp far mix");
                }
                Self::run_layer_moe(s, &self.hp, &self.hp_loc, &self.weights.layers[rank][il], 1, true);
                let next_w = if il + 1 < self.hp.n_layer && self.hp.ple_layer != Some(il + 1) {
                    self.weights.layers[rank][il + 1].hc_attn_norm.f32_ptr()
                } else if il + 1 == self.hp.n_layer {
                    self.weights.output_hc_norm[rank].f32_ptr()
                } else {
                    std::ptr::null()
                };
                unsafe {
                    cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                        s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                        next_w, s.xn.as_f32_mut(), s.qx_xn.ptr,
                        std::ptr::null_mut(), 0, 0,
                        rank as c_int, (2 * il + 1) as c_int, 1, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                    ), "tp far moe");
                }
            }
            Self::run_hc_mix(
                s, &self.hp,
                &self.weights.output_hc_norm[rank], &self.weights.output_hc_down[rank], None, &self.weights.output_hc_up[rank],
                false, s.res_hc.as_f32(), 1, true,
            );
            let out_w = if rank == 0 { &self.weights.output_r0_full } else { &self.weights.output_r1_half };
            let id_off = (rank * self.weights.vocab_split) as c_int;
            unsafe {
                cuda_check(fc_gemv(out_w.ptr(), out_w.dt(), s.cur.as_f32(), s.logits_half.as_f32_mut(), 1, v_half, embd, s.stream), "tp lm_head");
                cuda_check(fc_argmax_val_batch_f32(s.logits_half.as_f32(), s.argmax_val.as_f32_mut(), s.argmax_idx.as_i32_mut(), 1, v_half, id_off, s.stream), "tp argmax");
                cuda_check(fc_memcpy_d2h_async(s.argmax_val_host.ptr, s.argmax_val.ptr, 4, s.stream), "tp d2h v");
                cuda_check(fc_memcpy_d2h_async(s.argmax_idx_host.ptr, s.argmax_idx.ptr, 4, s.stream), "tp d2h i");
            }
            let mut g: *mut c_void = std::ptr::null_mut();
            cuda_check(unsafe { fc_stream_end_capture(s.stream, &mut g) }, "tp cap m1 end");
            self.graph_m1[rank] = g;
        }
        println!("Captured 2 symmetric TP=2 M=1 CUDA Graphs in {:.2} ms", t0.elapsed().as_secs_f64() * 1000.0);
    }

    fn merge_argmax_host(&self, m: usize) -> Vec<i32> {
        let mut out = Vec::with_capacity(m);
        unsafe {
            let v0 = std::slice::from_raw_parts(self.ranks[0].argmax_val_host.ptr as *const f32, m);
            let i0 = std::slice::from_raw_parts(self.ranks[0].argmax_idx_host.ptr as *const i32, m);
            let v1 = std::slice::from_raw_parts(self.ranks[1].argmax_val_host.ptr as *const f32, m);
            let i1 = std::slice::from_raw_parts(self.ranks[1].argmax_idx_host.ptr as *const i32, m);
            for t in 0..m {
                if v1[t] > v0[t] { out.push(i1[t]); } else { out.push(i0[t]); }
            }
        }
        out
    }

    pub fn forward(&mut self, tokens: &[i32], return_logits: bool) -> Result<(i32, Option<Vec<f32>>)> {
        self.forward_inner(tokens, return_logits, true)
    }

    pub fn forward_prefill_only(&mut self, tokens: &[i32]) -> Result<()> {
        let _ = self.forward_inner(tokens, false, false)?;
        Ok(())
    }

    pub fn prefill(&mut self, tokens: &[i32], return_logits: bool) -> Result<(i32, Option<Vec<f32>>)> {
        let mb = self.max_batch();
        let mut off = 0usize;
        while off + mb < tokens.len() {
            self.forward_prefill_only(&tokens[off..off + mb])?;
            off += mb;
        }
        self.forward(&tokens[off..], return_logits)
    }

    fn forward_inner(&mut self, tokens: &[i32], return_logits: bool, compute_logit: bool) -> Result<(i32, Option<Vec<f32>>)> {
        let m = tokens.len();
        assert!(m >= 1 && m <= self.ranks[0].max_batch);
        assert!(self.pos + m <= self.max_ctx, "context exceeded max_ctx");

        let batch_start = self.history_tokens.len();
        self.history_tokens.extend_from_slice(tokens);
        let pos_start = self.pos as c_int;
        let m_i = m as c_int;
        let embd = self.hp.n_embd as c_int;
        let hc = self.hp.hc as c_int;
        let v_half = self.weights.vocab_split as c_int;
        let bf16_w: c_int = if self.bf16_wire { 1 } else { 0 };

        if self.hp.ple_layer.is_some() {
            let ple_slice = unsafe { std::slice::from_raw_parts_mut(self.ple_host_buf.ptr as *mut f32, m * self.hp.n_embd) };
            ple::gather_ple_embeddings(self.model, &self.hp, &self.history_tokens, batch_start, ple_slice)?;
        }

        // Fast M=1 captured TP=2 CUDA Graph path!
        if m == 1 && !return_logits && compute_logit && !self.graph_m1[0].is_null() {
            unsafe {
                *(self.tok_host_buf.ptr as *mut i32) = tokens[0];
                *(self.pos_host_buf.ptr as *mut i32) = pos_start;
                cuda_check(fc_set_device(self.weights.devs[0]), "tp g0 dev");
                cuda_check(fc_graph_launch(self.graph_m1[0], self.ranks[0].stream), "tp g0 launch");
                cuda_check(fc_set_device(self.weights.devs[1]), "tp g1 dev");
                cuda_check(fc_graph_launch(self.graph_m1[1], self.ranks[1].stream), "tp g1 launch");
                cuda_check(fc_set_device(self.weights.devs[0]), "tp g0 sync dev");
                cuda_check(fc_stream_sync(self.ranks[0].stream), "tp g0 sync");
                cuda_check(fc_set_device(self.weights.devs[1]), "tp g1 sync dev");
                cuda_check(fc_stream_sync(self.ranks[1].stream), "tp g1 sync");
            }
            self.pos += 1;
            let best = self.merge_argmax_host(1)[0];
            return Ok((best, None));
        }

        // Eager TP=2 path (supports M=1..256, return_logits, --no-graphs, --bench-m8!)
        let use_p2p_kernel = m <= 8;
        unsafe {
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), self.tok_host_buf.ptr as *mut i32, m);
            for rank in 0..2 {
                cuda_check(fc_set_device(self.weights.devs[rank]), "tp eig dev");
                let s = &self.ranks[rank];
                if use_p2p_kernel {
                    cuda_check(fc_tp_inc_epoch(&self.comm, rank as c_int, s.stream), "tp eig ep");
                }
                cuda_check(fc_memcpy_h2d_async(s.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, s.stream), "tp eig tok");
                if self.hp.ple_layer.is_some() {
                    cuda_check(fc_memcpy_h2d_async(s.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, s.stream), "tp eig ple");
                }
                cuda_check(fc_embed_lookup_hc(
                    self.weights.tok_embd[rank].ptr(), self.weights.tok_embd[rank].dt(),
                    s.tok_ids.as_i32(), s.res_hc.as_f32_mut(), m_i, embd, hc, s.stream,
                ), "tp eig emb");
            }
        }

        for il in 0..self.hp.n_layer {
            let skip_in = il > 0 && self.hp.ple_layer != Some(il) && (use_p2p_kernel || m_i >= 16);
            // Intermediate chunks only need the last layer's KV or recurrent state.
            let state_only = !compute_logit && m >= 16 && il + 1 == self.hp.n_layer;
            for rank in 0..2 {
                cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp lmix dev");
                let s = &self.ranks[rank];
                Self::run_layer_mixer(
                    s, &self.hp, &self.hp_loc,
                    &self.weights.layers[rank][il], self.layer_states[rank][il].as_ptrs(),
                    self.ple_conv_states[rank].as_ref().map(|b| b.as_f32_mut()), m_i, pos_start, false, None, skip_in, None, state_only, false,
                );
                if use_p2p_kernel {
                    unsafe {
                        cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                            s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                            self.weights.layers[rank][il].hc_ffn_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr,
                            std::ptr::null_mut(), 0, 0,
                            rank as c_int, (2 * il) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                        ), "tp eig far mix");
                    }
                }
            }
            if state_only { break; }
            if !use_p2p_kernel {
                unsafe {
                    cuda_check(fc_tp_allreduce_prefill_f32(
                        self.ranks[0].block_out.as_f32_mut(), self.ranks[1].block_out.as_f32_mut(),
                        m_i * embd, &self.comm, self.ranks[0].stream, self.ranks[1].stream,
                    ), "tp pf ar mix");
                }
            }
            let next_w0 = if il + 1 < self.hp.n_layer && self.hp.ple_layer != Some(il + 1) {
                self.weights.layers[0][il + 1].hc_attn_norm.f32_ptr()
            } else { std::ptr::null() };
            let next_w1 = if il + 1 < self.hp.n_layer && self.hp.ple_layer != Some(il + 1) {
                self.weights.layers[1][il + 1].hc_attn_norm.f32_ptr()
            } else { std::ptr::null() };
            let next_ws = [next_w0, next_w1];

            for rank in 0..2 {
                cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp lmoe dev");
                let s = &self.ranks[rank];
                Self::run_layer_moe(s, &self.hp, &self.hp_loc, &self.weights.layers[rank][il], m_i, use_p2p_kernel);
                if use_p2p_kernel {
                    unsafe {
                        cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                            s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                            next_ws[rank], s.xn.as_f32_mut(), s.qx_xn.ptr,
                            std::ptr::null_mut(), 0, 0,
                            rank as c_int, (2 * il + 1) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                        ), "tp eig far moe");
                    }
                }
            }
            if !use_p2p_kernel {
                unsafe {
                    cuda_check(fc_tp_allreduce_prefill_f32(
                        self.ranks[0].block_out.as_f32_mut(), self.ranks[1].block_out.as_f32_mut(),
                        m_i * embd, &self.comm, self.ranks[0].stream, self.ranks[1].stream,
                    ), "tp pf ar moe");
                }
                for rank in 0..2 {
                    cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp pf post dev");
                    let nw = if m_i >= 16 && !next_ws[rank].is_null() { Some(next_ws[rank]) } else { None };
                    let next_fp8 = nw.is_some() && Self::can_fp8_hc_mix(
                        &self.hp,
                        &self.weights.layers[rank][il + 1].hc_attn_down_inject,
                        self.weights.layers[rank][il + 1].hc_attn_inject.as_ref(),
                        &self.weights.layers[rank][il + 1].hc_attn_up,
                        m_i,
                    );
                    Self::run_layer_post_moe(&self.ranks[rank], &self.hp, m_i, nw, next_fp8);
                }
            }
        }

        self.pos += m;
        if !compute_logit {
            for rank in 0..2 {
                cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp pf sync dev");
                cuda_check(unsafe { fc_stream_sync(self.ranks[rank].stream) }, "tp pf sync");
            }
            return Ok((0, None));
        }

        for rank in 0..2 {
            cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp out dev");
            let s = &self.ranks[rank];
            let last_res = unsafe { s.res_hc.as_f32().add((m - 1) * self.hp.hc * self.hp.n_embd) };
            Self::run_hc_mix(
                s, &self.hp,
                &self.weights.output_hc_norm[rank], &self.weights.output_hc_down[rank], None, &self.weights.output_hc_up[rank],
                false, last_res, 1, false,
            );
            let out_w = if rank == 0 { &self.weights.output_r0_full } else { &self.weights.output_r1_half };
            let id_off = (rank * self.weights.vocab_split) as c_int;
            unsafe {
                cuda_check(fc_gemv(out_w.ptr(), out_w.dt(), s.cur.as_f32(), s.logits_half.as_f32_mut(), 1, v_half, embd, s.stream), "tp out lm_head");
                cuda_check(fc_argmax_val_batch_f32(s.logits_half.as_f32(), s.argmax_val.as_f32_mut(), s.argmax_idx.as_i32_mut(), 1, v_half, id_off, s.stream), "tp out argmax");
                cuda_check(fc_memcpy_d2h_async(s.argmax_val_host.ptr, s.argmax_val.ptr, 4, s.stream), "tp out d2h v");
                cuda_check(fc_memcpy_d2h_async(s.argmax_idx_host.ptr, s.argmax_idx.ptr, 4, s.stream), "tp out d2h i");
            }
        }
        for rank in 0..2 {
            cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp out sync dev");
            cuda_check(unsafe { fc_stream_sync(self.ranks[rank].stream) }, "tp out sync");
        }

        let best = self.merge_argmax_host(1)[0];
        let logits_opt = if return_logits {
            Some(self.read_prefill_logits())
        } else {
            None
        };
        Ok((best, logits_opt))
    }

    // ======================== DFLASH2 VERIFY + GRAPH CAPTURE ON TP=2 ========================

    pub fn enable_dflash_verify(&mut self, tap_layers: Vec<usize>) {
        if self.verify.is_some() { return; }
        let gdn_layer_bytes = self.hp_loc.ssm_dt_rank * self.hp_loc.ssm_d_state * self.hp_loc.ssm_d_state * 4;
        let qkv_dim_loc = (2 * self.hp_loc.ssm_n_group + self.hp_loc.ssm_dt_rank) * self.hp_loc.ssm_d_state;
        let total_qkvz_loc = qkv_dim_loc + self.hp_loc.ssm_d_inner;
        let v_half = self.weights.vocab_split;

        let mut rbufs = Vec::with_capacity(2);
        for rank in 0..2 {
            let dev = self.weights.devs[rank];
            let gdn_snap = DevBuf::alloc(dev, self.gdn_pools[rank].bytes.max(16));
            let mut spec_ssm_ptrs = Vec::with_capacity(self.hp.n_layer);
            let mut conv_snaps = Vec::with_capacity(self.hp.n_layer);
            let mut saved_qkv_raw = Vec::with_capacity(self.hp.n_layer);
            let mut saved_qkv_conv = Vec::with_capacity(self.hp.n_layer);
            let mut saved_gate = Vec::with_capacity(self.hp.n_layer);
            let mut saved_beta = Vec::with_capacity(self.hp.n_layer);
            let mut g_idx = 0usize;
            for il in 0..self.hp.n_layer {
                if self.hp.is_recr[il] {
                    let sp = unsafe { (gdn_snap.ptr as *mut u8).add(g_idx * gdn_layer_bytes) as *mut f32 };
                    g_idx += 1;
                    spec_ssm_ptrs.push(Some(sp));
                    conv_snaps.push(Some(DevBuf::alloc(dev, qkv_dim_loc * (self.hp.ssm_d_conv - 1) * 4)));
                    saved_qkv_raw.push(Some(DevBuf::alloc(dev, 8 * total_qkvz_loc * 4)));
                    saved_qkv_conv.push(Some(DevBuf::alloc(dev, 8 * qkv_dim_loc * 4)));
                    saved_gate.push(Some(DevBuf::alloc(dev, 8 * self.hp_loc.ssm_dt_rank * 4)));
                    saved_beta.push(Some(DevBuf::alloc(dev, 8 * self.hp_loc.ssm_dt_rank * 4)));
                } else {
                    spec_ssm_ptrs.push(None);
                    conv_snaps.push(None);
                    saved_qkv_raw.push(None);
                    saved_qkv_conv.push(None);
                    saved_gate.push(None);
                    saved_beta.push(None);
                }
            }
            let ple_snap = self.ple_conv_states[rank].as_ref().map(|p| DevBuf::alloc(dev, p.bytes));
            let ple_saved_normed = if self.hp.ple_layer.is_some() {
                Some(DevBuf::alloc(dev, 8 * self.hp.hc * self.hp.n_embd * 4))
            } else { None };
            let verify_logits_half = DevBuf::alloc(dev, 8 * v_half * 4);
            let replay_layers = if self.hp_loc.ssm_d_state == 128 && self.hp.ssm_d_conv == 4 && g_idx > 0 {
                let mut rows = Vec::with_capacity(g_idx);
                for (il, state) in self.layer_states[rank].iter().enumerate() {
                    if let TpLayerState::Gdn { conv_state, ssm_ptr } = state {
                        rows.push(ReplayLayer {
                            state: *ssm_ptr,
                            conv: conv_state.as_f32_mut(),
                            conv_snapshot: conv_snaps[il].as_ref().unwrap().as_f32(),
                            raw: saved_qkv_raw[il].as_ref().unwrap().as_f32(),
                            qkv: saved_qkv_conv[il].as_ref().unwrap().as_f32(),
                            gate: saved_gate[il].as_ref().unwrap().as_f32(),
                            beta: saved_beta[il].as_ref().unwrap().as_f32(),
                        });
                    }
                }
                assert_eq!(rows.len(), g_idx);
                let bytes = unsafe {
                    std::slice::from_raw_parts(rows.as_ptr().cast(), rows.len() * std::mem::size_of::<ReplayLayer>())
                };
                Some(DevBuf::upload(dev, bytes))
            } else { None };
            rbufs.push(TpVerifyRankBufs {
                replay_layers,
                tree_graphs: [std::ptr::null_mut(); 9], tree_rows: None,
                gdn_snap, spec_ssm_ptrs, conv_snaps, saved_qkv_raw, saved_qkv_conv, saved_gate, saved_beta,
                ple_snap, ple_saved_normed, verify_logits_half,
                graphs: [std::ptr::null_mut(); 9],
                rollback_graphs: [std::ptr::null_mut(); 8],
            });
        }
        let [vr0, vr1]: [TpVerifyRankBufs; 2] = rbufs.try_into().ok().unwrap();
        let target_features = DevBuf::alloc(
            self.weights.devs[0],
            self.ranks[0].max_batch * tap_layers.len() * self.hp.n_embd * 4,
        );
        self.verify = Some(TpVerifyBufs { ranks: [vr0, vr1], target_features, tap_layers });
        if self.use_graphs {
            self.capture_verify_graphs();
            if std::env::var("FERRENCE_NO_ROLLBACK_GRAPHS").as_deref() != Ok("1") {
                self.capture_rollback_graphs();
            }
        }
    }

    fn capture_verify_graphs(&mut self) {
        let t0 = std::time::Instant::now();
        for m in 2usize..=8 {
            self.capture_verify_graph_m(m, false);
        }
        println!("Captured 14 symmetric TP=2 M=2..8 Verify Graphs in {:.2} ms", t0.elapsed().as_secs_f64() * 1000.0);
    }

    pub fn can_verify_tree(&self) -> bool {
        self.use_graphs && self.kv_q8 && self.model.is_basalt() && self.verify.is_some()
            && self.ranks[0].max_batch >= 8 && self.hp_loc.ssm_d_state == 128
            && self.hp.ssm_d_conv == 4 && self.hp_loc.head_dim == 256
            && self.hp_loc.n_head == self.hp_loc.n_head_kv * 8
            && (self.hp.ple_layer.is_none() || (self.hp.ple_conv_kernel == 4 && self.hp.ple_ngram_size == 3))
    }

    pub fn enable_tree_verify(&mut self) {
        assert!(self.can_verify_tree());
        for rank in 0..2 {
            let vb = self.verify.as_mut().unwrap();
            let vr = &mut vb.ranks[rank];
            let mut rows = Vec::new();
            let mut scratch = |b: &DevBuf, words: usize| {
                assert!(b.bytes >= 8 * words * 4);
                rows.push(TreeRows {
                    data: b.ptr, spill: std::ptr::null_mut(), words: words as i32, vram_ctx: 0,
                });
            };
            if rank == 0 {
                scratch(&vb.target_features, vb.tap_layers.len() * self.hp.n_embd);
            }
            if let Some(b) = &vr.ple_saved_normed { scratch(b, b.bytes / 32); }
            for buffers in [&vr.saved_qkv_raw, &vr.saved_qkv_conv, &vr.saved_gate, &vr.saved_beta] {
                for b in buffers.iter().flatten() { scratch(b, b.bytes / 32); }
            }
            for state in &self.layer_states[rank] {
                if let TpLayerState::FullAttn { k_cache, v_cache, k_spill, v_spill, .. } = state {
                    for (dev, host) in [(k_cache, k_spill), (v_cache, v_spill)] {
                        rows.push(TreeRows {
                            data: dev.ptr,
                            spill: host.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr),
                            words: (self.hp_loc.n_head_kv * 272 / 4) as i32,
                            vram_ctx: self.vram_ctx as i32,
                        });
                    }
                }
            }
            let bytes = unsafe {
                std::slice::from_raw_parts(rows.as_ptr().cast(), rows.len() * std::mem::size_of::<TreeRows>())
            };
            vr.tree_rows = Some(DevBuf::upload(self.weights.devs[rank], bytes));
        }
        for m in 4..=8 {
            self.capture_verify_graph_m(m, true);
        }
        println!("Enabled TP2 DFlash2 tree verification (4..=8 rows)");
    }

    fn capture_verify_graph_m(&mut self, m: usize, tree: bool) {
        let m_i = m as c_int;
        let embd = self.hp.n_embd as c_int;
        let hc = self.hp.hc as c_int;
        let v_half = self.weights.vocab_split as c_int;
        let bf16_w: c_int = if self.bf16_wire { 1 } else { 0 };

        let mut gs = [std::ptr::null_mut(); 2];
        {
            let vb = self.verify.as_ref().unwrap();
            let n_taps = vb.tap_layers.len() as c_int;
            for rank in 0..2 {
                let dev = self.weights.devs[rank];
                let s = &self.ranks[rank];
                let vr = &vb.ranks[rank];
                cuda_check(unsafe { fc_set_device(dev) }, "tp vcap dev");
                cuda_check(unsafe { fc_stream_sync(s.stream) }, "tp vcap sync");
                cuda_check(unsafe { fc_stream_begin_capture(s.stream) }, "tp vcap beg");
                unsafe {
                    cuda_check(fc_tp_inc_epoch(&self.comm, rank as c_int, s.stream), "tp vcap ep");
                    if let (Some(ref ps), Some(ref pcs)) = (&vr.ple_snap, &self.ple_conv_states[rank]) {
                        cuda_check(fc_memcpy_d2d_async(ps.ptr, pcs.ptr, pcs.bytes, s.stream), "tp vcap snap ple");
                    }
                    cuda_check(fc_memcpy_h2d_async(s.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, s.stream), "tp vcap tok");
                    let bytes = if tree { META_WORDS * 4 } else { 4 };
                    cuda_check(fc_memcpy_h2d_async(s.d_pos.ptr, self.pos_host_buf.ptr, bytes, s.stream), "tp vcap pos");
                    if self.hp.ple_layer.is_some() {
                        cuda_check(fc_memcpy_h2d_async(s.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, s.stream), "tp vcap ple");
                    }
                    cuda_check(fc_embed_lookup_hc(
                        self.weights.tok_embd[rank].ptr(), self.weights.tok_embd[rank].dt(),
                        s.tok_ids.as_i32(), s.res_hc.as_f32_mut(), m_i, embd, hc, s.stream,
                    ), "tp vcap emb");
                }
                for il in 0..self.hp.n_layer {
                    let rec = if self.hp.is_recr[il] {
                        Some(GdnVerifyRec {
                            qkv_z: vr.saved_qkv_raw[il].as_ref().unwrap().as_f32_mut(),
                            qkv_conv: vr.saved_qkv_conv[il].as_ref().unwrap().as_f32_mut(),
                            gdn_gate: vr.saved_gate[il].as_ref().unwrap().as_f32_mut(),
                            beta: vr.saved_beta[il].as_ref().unwrap().as_f32_mut(),
                            spec_ssm_out: vr.spec_ssm_ptrs[il].unwrap(),
                            spec_conv_out: vr.conv_snaps[il].as_ref().unwrap().as_f32_mut(),
                        })
                    } else { None };
                    let skip_in = il > 0 && self.hp.ple_layer != Some(il);
                    let tap_out = if rank == 0 {
                        vb.tap_layers.iter().position(|&x| x == il)
                            .map(|ti| (vb.target_features.as_f32_mut(), n_taps, ti as c_int))
                    } else { None };
                    Self::run_layer_mixer(
                        s, &self.hp, &self.hp_loc, &self.weights.layers[rank][il], self.layer_states[rank][il].as_ptrs(),
                        self.ple_conv_states[rank].as_ref().map(|b| b.as_f32_mut()), m_i, 0, true, rec, skip_in, tap_out, false, tree,
                    );
                    if self.hp.ple_layer == Some(il) {
                        if let Some(ref psv) = vr.ple_saved_normed {
                            unsafe {
                                cuda_check(fc_memcpy_d2d_async(psv.ptr, s.ple_normed.ptr, m * self.hp.hc * self.hp.n_embd * 4, s.stream), "tp vcap sv ple");
                            }
                        }
                    }
                    unsafe {
                        cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                            s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                            self.weights.layers[rank][il].hc_ffn_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr,
                            std::ptr::null_mut(), 0, 0,
                            rank as c_int, (2 * il) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                        ), "tp vcap far mix");
                    }
                    Self::run_layer_moe(s, &self.hp, &self.hp_loc, &self.weights.layers[rank][il], m_i, true);
                    let next_w = if il + 1 < self.hp.n_layer && self.hp.ple_layer != Some(il + 1) {
                        self.weights.layers[rank][il + 1].hc_attn_norm.f32_ptr()
                    } else if il + 1 == self.hp.n_layer {
                        self.weights.output_hc_norm[rank].f32_ptr()
                    } else {
                        std::ptr::null()
                    };
                    unsafe {
                        cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                            s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                            next_w, s.xn.as_f32_mut(), s.qx_xn.ptr,
                            std::ptr::null_mut(), 0, 0,
                            rank as c_int, (2 * il + 1) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                        ), "tp vcap far moe");
                    }
                }
                Self::run_hc_mix(
                    s, &self.hp,
                    &self.weights.output_hc_norm[rank], &self.weights.output_hc_down[rank], None, &self.weights.output_hc_up[rank],
                    false, s.res_hc.as_f32(), m_i, true,
                );
                let out_w = if rank == 0 { &self.weights.output_r0_full } else { &self.weights.output_r1_half };
                unsafe {
                    cuda_check(fc_gemv(out_w.ptr(), out_w.dt(), s.cur.as_f32(), vr.verify_logits_half.as_f32_mut(), m_i, v_half, embd, s.stream), "tp vcap lm_head");
                }
                cuda_check(unsafe { fc_stream_end_capture(s.stream, &mut gs[rank]) }, "tp vcap end");
            }
        }
        let vb = self.verify.as_mut().unwrap();
        for (vr, graph) in vb.ranks.iter_mut().zip(gs) {
            if tree { vr.tree_graphs[m] = graph; } else { vr.graphs[m] = graph; }
        }
    }

    pub fn forward_dflash_prefill_only(&mut self, tokens: &[i32]) -> Result<()> {
        let _ = self.forward_dflash_inner(tokens, false, false, false, None, false)?;
        Ok(())
    }

    pub fn forward_dflash_step(
        &mut self,
        tokens: &[i32],
        snapshot_for_rollback: bool,
        all_logits_argmax: bool,
    ) -> Result<Vec<i32>> {
        self.forward_dflash_inner(tokens, snapshot_for_rollback, all_logits_argmax, true, None, false)
    }

    pub fn forward_tree(&mut self, tree: &DraftTree) -> Result<Vec<i32>> {
        assert!((4..=8).contains(&tree.len) && !tree.is_chain());
        self.forward_dflash_inner(&tree.tokens[..tree.len], true, true, true, Some(tree), false)
    }

    fn forward_dflash_inner(
        &mut self,
        tokens: &[i32],
        snapshot_for_rollback: bool,
        all_logits_argmax: bool,
        compute_logit: bool,
        tree: Option<&DraftTree>,
        read_topk: bool,
    ) -> Result<Vec<i32>> {
        debug_assert!(!read_topk || (all_logits_argmax && compute_logit));
        let m = tokens.len();
        assert!(m >= 1 && m <= self.ranks[0].max_batch);
        assert!(self.pos + m <= self.max_ctx);
        let batch_start = self.history_tokens.len();
        self.history_tokens.extend_from_slice(tokens);
        let pos_start = self.pos as c_int;
        let m_i = m as c_int;
        let embd = self.hp.n_embd as c_int;
        let hc = self.hp.hc as c_int;
        let v_half = self.weights.vocab_split as c_int;
        let bf16_w: c_int = if self.bf16_wire { 1 } else { 0 };

        if self.hp.ple_layer.is_some() {
            let ple_slice = unsafe { std::slice::from_raw_parts_mut(self.ple_host_buf.ptr as *mut f32, m * self.hp.n_embd) };
            if let Some(tree) = tree {
                // PLE uses the last n-gram on each path, never its siblings.
                let tail = &self.history_tokens[batch_start.saturating_sub(self.hp.ple_ngram_size - 1)..batch_start];
                let mut ids = Vec::with_capacity(tail.len() + m);
                for (i, out) in ple_slice.chunks_exact_mut(self.hp.n_embd).enumerate() {
                    ids.clear();
                    ids.extend_from_slice(tail);
                    for j in 0..=i {
                        if tree.paths[i] & (1 << j) != 0 { ids.push(tree.tokens[j]); }
                    }
                    ple::gather_ple_embeddings(self.model, &self.hp, &ids, ids.len() - 1, out)?;
                }
            } else {
                ple::gather_ple_embeddings(self.model, &self.hp, &self.history_tokens, batch_start, ple_slice)?;
            }
        }

        // Fast TP=2 static CUDA Graph path for M=2..8 verify!
        if snapshot_for_rollback && all_logits_argmax && compute_logit && (2..=8).contains(&m) {
            let [g0, g1] = [0, 1].map(|rank| {
                let vr = &self.verify.as_ref().unwrap().ranks[rank];
                if tree.is_some() { vr.tree_graphs[m] } else { vr.graphs[m] }
            });
            if let Some(tree) = tree {
                assert!(!g0.is_null() && !g1.is_null());
                unsafe {
                    let meta = tree.metadata(self.pos);
                    std::ptr::copy_nonoverlapping(meta.as_ptr(), self.pos_host_buf.ptr.cast(), meta.len());
                }
            }
            if !g0.is_null() && !g1.is_null() {
                unsafe {
                    std::ptr::copy_nonoverlapping(tokens.as_ptr(), self.tok_host_buf.ptr as *mut i32, m);
                    *(self.pos_host_buf.ptr as *mut i32) = pos_start;
                    cuda_check(fc_set_device(self.weights.devs[0]), "tp vml0 dev");
                    cuda_check(fc_graph_launch(g0, self.ranks[0].stream), "tp vml0");
                    cuda_check(fc_set_device(self.weights.devs[1]), "tp vml1 dev");
                    cuda_check(fc_graph_launch(g1, self.ranks[1].stream), "tp vml1");
                    // Launch both peer graphs before appending readout work.
                    // Both results are ready after one pair of stream waits.
                    self.enqueue_verify_readout(1, m, read_topk);
                    cuda_check(fc_set_device(self.weights.devs[0]), "tp vml0 sdev");
                    self.enqueue_verify_readout(0, m, read_topk);
                    cuda_check(fc_stream_sync(self.ranks[0].stream), "tp vml0 sync");
                    cuda_check(fc_set_device(self.weights.devs[1]), "tp vml1 sdev");
                    cuda_check(fc_stream_sync(self.ranks[1].stream), "tp vml1 sync");
                }
                self.pos += m;
                return Ok(if read_topk { Vec::new() } else { self.merge_argmax_host(m) });
            }
        }

        // Eager DFlash2 prefill / fallback verify
        let use_p2p_kernel = m <= 8;
        let vb = self.verify.as_ref().expect("call enable_dflash_verify first");
        let n_taps = vb.tap_layers.len() as c_int;

        unsafe {
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), self.tok_host_buf.ptr as *mut i32, m);
            for rank in 0..2 {
                cuda_check(fc_set_device(self.weights.devs[rank]), "tp df dev");
                let s = &self.ranks[rank];
                let vr = &vb.ranks[rank];
                if use_p2p_kernel {
                    cuda_check(fc_tp_inc_epoch(&self.comm, rank as c_int, s.stream), "tp df ep");
                }
                if snapshot_for_rollback {
                    if let (Some(ref ps), Some(ref pcs)) = (&vr.ple_snap, &self.ple_conv_states[rank]) {
                        cuda_check(fc_memcpy_d2d_async(ps.ptr, pcs.ptr, pcs.bytes, s.stream), "tp df snap ple");
                    }
                }
                cuda_check(fc_memcpy_h2d_async(s.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, s.stream), "tp df tok");
                if self.hp.ple_layer.is_some() {
                    cuda_check(fc_memcpy_h2d_async(s.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, s.stream), "tp df ple");
                }
                cuda_check(fc_embed_lookup_hc(
                    self.weights.tok_embd[rank].ptr(), self.weights.tok_embd[rank].dt(),
                    s.tok_ids.as_i32(), s.res_hc.as_f32_mut(), m_i, embd, hc, s.stream,
                ), "tp df emb");
            }
        }

        for il in 0..self.hp.n_layer {
            let skip_in = il > 0 && self.hp.ple_layer != Some(il) && (use_p2p_kernel || m_i >= 16);
            // DFlash taps read the mixed input before the state update in run_layer_mixer.
            let state_only = !compute_logit && !snapshot_for_rollback && m >= 16 && il + 1 == self.hp.n_layer;
            for rank in 0..2 {
                cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp df ldev");
                let s = &self.ranks[rank];
                let vr = &vb.ranks[rank];
                let tap_out = if rank == 0 {
                    vb.tap_layers.iter().position(|&x| x == il)
                        .map(|ti| (vb.target_features.as_f32_mut(), n_taps, ti as c_int))
                } else { None };
                let rec = if snapshot_for_rollback && self.hp.is_recr[il] {
                    Some(GdnVerifyRec {
                        qkv_z: vr.saved_qkv_raw[il].as_ref().unwrap().as_f32_mut(),
                        qkv_conv: vr.saved_qkv_conv[il].as_ref().unwrap().as_f32_mut(),
                        gdn_gate: vr.saved_gate[il].as_ref().unwrap().as_f32_mut(),
                        beta: vr.saved_beta[il].as_ref().unwrap().as_f32_mut(),
                        spec_ssm_out: vr.spec_ssm_ptrs[il].unwrap(),
                        spec_conv_out: vr.conv_snaps[il].as_ref().unwrap().as_f32_mut(),
                    })
                } else { None };
                Self::run_layer_mixer(
                    s, &self.hp, &self.hp_loc, &self.weights.layers[rank][il], self.layer_states[rank][il].as_ptrs(),
                    self.ple_conv_states[rank].as_ref().map(|b| b.as_f32_mut()), m_i, pos_start, false, rec, skip_in, tap_out, state_only, false,
                );
                if snapshot_for_rollback && self.hp.ple_layer == Some(il) {
                    if let Some(ref psv) = vr.ple_saved_normed {
                        unsafe {
                            cuda_check(fc_memcpy_d2d_async(psv.ptr, s.ple_normed.ptr, m * self.hp.hc * self.hp.n_embd * 4, s.stream), "tp df sv ple");
                        }
                    }
                }
                if use_p2p_kernel {
                    unsafe {
                        cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                            s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                            self.weights.layers[rank][il].hc_ffn_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr,
                            std::ptr::null_mut(), 0, 0,
                            rank as c_int, (2 * il) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                        ), "tp df far mix");
                    }
                }
            }
            if state_only { break; }
            if !use_p2p_kernel {
                unsafe {
                    cuda_check(fc_tp_allreduce_prefill_f32(
                        self.ranks[0].block_out.as_f32_mut(), self.ranks[1].block_out.as_f32_mut(),
                        m_i * embd, &self.comm, self.ranks[0].stream, self.ranks[1].stream,
                    ), "tp df pf ar mix");
                }
            }
            let next_w0 = if il + 1 < self.hp.n_layer && self.hp.ple_layer != Some(il + 1) { self.weights.layers[0][il + 1].hc_attn_norm.f32_ptr() } else { std::ptr::null() };
            let next_w1 = if il + 1 < self.hp.n_layer && self.hp.ple_layer != Some(il + 1) { self.weights.layers[1][il + 1].hc_attn_norm.f32_ptr() } else { std::ptr::null() };
            let next_ws = [next_w0, next_w1];
            for rank in 0..2 {
                cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp df mdev");
                let s = &self.ranks[rank];
                Self::run_layer_moe(s, &self.hp, &self.hp_loc, &self.weights.layers[rank][il], m_i, use_p2p_kernel);
                if use_p2p_kernel {
                    unsafe {
                        cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                            s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                            next_ws[rank], s.xn.as_f32_mut(), s.qx_xn.ptr,
                            std::ptr::null_mut(), 0, 0,
                            rank as c_int, (2 * il + 1) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                        ), "tp df far moe");
                    }
                }
            }
            if !use_p2p_kernel {
                unsafe {
                    cuda_check(fc_tp_allreduce_prefill_f32(
                        self.ranks[0].block_out.as_f32_mut(), self.ranks[1].block_out.as_f32_mut(),
                        m_i * embd, &self.comm, self.ranks[0].stream, self.ranks[1].stream,
                    ), "tp df pf ar moe");
                }
                for rank in 0..2 {
                    cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp df pf post");
                    let nw = if m_i >= 16 && !next_ws[rank].is_null() { Some(next_ws[rank]) } else { None };
                    let next_fp8 = nw.is_some() && Self::can_fp8_hc_mix(
                        &self.hp,
                        &self.weights.layers[rank][il + 1].hc_attn_down_inject,
                        self.weights.layers[rank][il + 1].hc_attn_inject.as_ref(),
                        &self.weights.layers[rank][il + 1].hc_attn_up,
                        m_i,
                    );
                    Self::run_layer_post_moe(&self.ranks[rank], &self.hp, m_i, nw, next_fp8);
                }
            }
        }

        self.pos += m;
        if !compute_logit {
            for rank in 0..2 {
                cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp df pfsync dev");
                cuda_check(unsafe { fc_stream_sync(self.ranks[rank].stream) }, "tp df pfsync");
            }
            return Ok(vec![]);
        }

        let n_out = if all_logits_argmax { m } else { 1 };
        let vb = self.verify.as_ref().unwrap();
        for rank in 0..2 {
            cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp df out dev");
            let s = &self.ranks[rank];
            let vr = &vb.ranks[rank];
            let out_w = if rank == 0 { &self.weights.output_r0_full } else { &self.weights.output_r1_half };
            let id_off = (rank * self.weights.vocab_split) as c_int;
            if all_logits_argmax {
                Self::run_hc_mix(
                    s, &self.hp, &self.weights.output_hc_norm[rank], &self.weights.output_hc_down[rank], None, &self.weights.output_hc_up[rank],
                    false, s.res_hc.as_f32(), m_i, false,
                );
                unsafe {
                    cuda_check(fc_gemv(out_w.ptr(), out_w.dt(), s.cur.as_f32(), vr.verify_logits_half.as_f32_mut(), m_i, v_half, embd, s.stream), "tp df vhead");
                    self.enqueue_verify_readout(rank, m, read_topk);
                }
            } else {
                let last_res = unsafe { s.res_hc.as_f32().add((m - 1) * self.hp.hc * self.hp.n_embd) };
                Self::run_hc_mix(
                    s, &self.hp, &self.weights.output_hc_norm[rank], &self.weights.output_hc_down[rank], None, &self.weights.output_hc_up[rank],
                    false, last_res, 1, false,
                );
                unsafe {
                    cuda_check(fc_gemv(out_w.ptr(), out_w.dt(), s.cur.as_f32(), s.logits_half.as_f32_mut(), 1, v_half, embd, s.stream), "tp df phead");
                    cuda_check(fc_argmax_val_batch_f32(s.logits_half.as_f32(), s.argmax_val.as_f32_mut(), s.argmax_idx.as_i32_mut(), 1, v_half, id_off, s.stream), "tp df parg");
                    cuda_check(fc_memcpy_d2h_async(s.argmax_val_host.ptr, s.argmax_val.ptr, 4, s.stream), "tp df pd2h v");
                    cuda_check(fc_memcpy_d2h_async(s.argmax_idx_host.ptr, s.argmax_idx.ptr, 4, s.stream), "tp df pd2h i");
                }
            }
        }
        for rank in 0..2 {
            cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp df sync dev");
            cuda_check(unsafe { fc_stream_sync(self.ranks[rank].stream) }, "tp df sync");
        }
        Ok(if read_topk { Vec::new() } else { self.merge_argmax_host(n_out) })
    }

    fn capture_rollback_graphs(&mut self) {
        // Each rank has private, stable state and scratch buffers. Replay uses
        // the same stream as verify, so these graphs need no extra barriers.
        for rank in 0..2 {
            let stream = self.ranks[rank].stream;
            let mut graphs = [std::ptr::null_mut(); 8];
            cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp rb cap dev");
            cuda_check(unsafe { fc_stream_sync(stream) }, "tp rb cap sync");
            for (replay_rows, graph) in graphs.iter_mut().enumerate() {
                cuda_check(unsafe { fc_stream_begin_capture(stream) }, "tp rb cap begin");
                self.enqueue_rollback(rank, replay_rows);
                cuda_check(unsafe { fc_stream_end_capture(stream, graph) }, "tp rb cap end");
            }
            self.verify.as_mut().unwrap().ranks[rank].rollback_graphs = graphs;
        }
    }

    pub fn commit_tree(&mut self, tree: &DraftTree, visited: &[usize]) {
        // 'visited' contains the anchor and the rows that produced the output.
        // The last emitted token is pending, just as it is on the linear path.
        let n = visited.len();
        assert!(n > 0 && n < tree.len);
        let path = tree.paths[visited[n - 1]] as u32;
        assert_eq!(path.count_ones() as usize, n);
        if path != (1 << n) - 1 {
            let start = self.history_tokens.len() - tree.len;
            for (i, &row) in visited.iter().enumerate() {
                self.history_tokens[start + i] = tree.tokens[row];
            }
            for rank in 0..2 {
                let dev = self.verify.as_ref().unwrap().ranks[rank].tree_rows.as_ref().unwrap();
                let count = dev.bytes / std::mem::size_of::<TreeRows>();
                unsafe {
                    cuda_check(fc_set_device(self.weights.devs[rank]), "tree compact dev");
                    cuda_check(fc_tree_compact(
                        dev.ptr, count as c_int, (self.pos - tree.len) as c_int, path, self.ranks[rank].stream,
                    ), "tree compact");
                }
            }
        }
        self.rollback_verify(tree.len, n);
    }

    pub fn rollback_verify(&mut self, block_len: usize, n_commit: usize) {
        // A verify block always commits at least its anchor token. Only the
        // CPU history depends on how many speculative rows were discarded.
        assert!(n_commit > 0 && n_commit <= block_len && block_len <= 8);
        let replay_rows = if n_commit == block_len {
            0
        } else {
            let drop_n = block_len - n_commit;
            self.pos -= drop_n;
            self.history_tokens.truncate(self.history_tokens.len() - drop_n);
            n_commit
        };
        let vb = self.verify.as_ref().unwrap();
        for rank in 0..2 {
            cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "tp rb dev");
            let graph = vb.ranks[rank].rollback_graphs[replay_rows];
            if graph.is_null() {
                self.enqueue_rollback(rank, replay_rows);
            } else {
                cuda_check(unsafe { fc_graph_launch(graph, self.ranks[rank].stream) }, "tp rb launch");
            }
        }
    }

    fn enqueue_rollback(&self, rank: usize, replay_rows: usize) {
        let s = &self.ranks[rank];
        let vr = &self.verify.as_ref().unwrap().ranks[rank];
        let nc = replay_rows as c_int;
        let n_k = self.hp_loc.ssm_n_group as c_int; // 8
        let n_v = self.hp_loc.ssm_dt_rank as c_int; // 16
        let hd = self.hp_loc.ssm_d_state as c_int; // 128
        let qkv_dim_loc = ((2 * self.hp_loc.ssm_n_group + self.hp_loc.ssm_dt_rank) * self.hp_loc.ssm_d_state) as c_int; // 4096
        let total_qkvz_loc = qkv_dim_loc + self.hp_loc.ssm_d_inner as c_int; // 6144

        unsafe {
            if replay_rows == 0 {
                cuda_check(fc_memcpy_d2d_async(self.gdn_pools[rank].ptr, vr.gdn_snap.ptr, self.gdn_pools[rank].bytes, s.stream), "tp cm gdn");
            } else if let (Some(ref ps), Some(ref pcs), Some(ref psv)) = (&vr.ple_snap, &self.ple_conv_states[rank], &vr.ple_saved_normed) {
                cuda_check(fc_memcpy_d2d_async(pcs.ptr, ps.ptr, pcs.bytes, s.stream), "tp rb ple");
                cuda_check(fc_conv_state_advance(pcs.as_f32_mut(), psv.as_f32(), nc, 8192, 9, 8192, s.stream), "tp rb ple adv");
            }
            if let Some(table) = &vr.replay_layers {
                let count = table.bytes / std::mem::size_of::<ReplayLayer>();
                cuda_check(fc_tp_replay(
                    table.ptr, count as c_int, nc, n_k, n_v, total_qkvz_loc, s.stream,
                ), "tp replay layers");
                return;
            }
            if replay_rows == 0 {
                for il in 0..self.hp.n_layer {
                    if let (TpLayerState::Gdn { conv_state, .. }, Some(ref csnap)) = (&self.layer_states[rank][il], &vr.conv_snaps[il]) {
                        cuda_check(fc_memcpy_d2d_async(conv_state.ptr, csnap.ptr, conv_state.bytes, s.stream), "tp cm conv");
                    }
                }
                return;
            }
            for il in 0..self.hp.n_layer {
                if let TpLayerState::Gdn { conv_state, ssm_ptr } = &self.layer_states[rank][il] {
                    cuda_check(fc_conv_state_advance(conv_state.as_f32_mut(), vr.saved_qkv_raw[il].as_ref().unwrap().as_f32(), nc, qkv_dim_loc, 3, total_qkvz_loc, s.stream), "tp rb cadv");
                    cuda_check(fc_gdn_recurrence(
                        vr.saved_qkv_conv[il].as_ref().unwrap().as_f32(),
                        vr.saved_gate[il].as_ref().unwrap().as_f32(),
                        vr.saved_beta[il].as_ref().unwrap().as_f32(),
                        *ssm_ptr, s.gdn_out.as_f32_mut(), nc, n_k, n_v, hd, s.stream,
                    ), "tp rb gdn");
                }
            }
        }
    }

    pub fn read_prefill_logits(&self) -> Vec<f32> {
        let v_half = self.weights.vocab_split;
        let mut out = vec![0.0f32; self.hp.n_vocab];
        unsafe {
            cuda_check(fc_set_device(self.weights.devs[0]), "tp read0");
            cuda_check(fc_memcpy_d2h(out.as_mut_ptr() as *mut c_void, self.ranks[0].logits_half.ptr, v_half * 4), "tp d2h0");
            cuda_check(fc_set_device(self.weights.devs[1]), "tp read1");
            cuda_check(fc_memcpy_d2h(out.as_mut_ptr().add(v_half) as *mut c_void, self.ranks[1].logits_half.ptr, v_half * 4), "tp d2h1");
        }
        out
    }

    pub fn read_verify_logits_row(&self, row: usize) -> Vec<f32> {
        let vb = self.verify.as_ref().unwrap();
        let v_half = self.weights.vocab_split;
        let mut out = vec![0.0f32; self.hp.n_vocab];
        unsafe {
            for rank in 0..2 {
                cuda_check(fc_set_device(self.weights.devs[rank]), "tp vrow dev");
                let src = vb.ranks[rank].verify_logits_half.as_f32().add(row * v_half) as *const c_void;
                let dst = out.as_mut_ptr().add(rank * v_half) as *mut c_void;
                cuda_check(fc_memcpy_d2h(dst, src, v_half * 4), "tp vrow d2h");
            }
        }
        out
    }

    pub fn kv_q8(&self) -> bool { self.kv_q8 }
    pub fn history_tokens(&self) -> &[i32] { &self.history_tokens }

    fn merge_rank_topk(&self, m: usize) -> (Vec<f32>, Vec<i32>) {
        let n = m * TOPK_CANDIDATES;
        let v_half = self.weights.vocab_split as i32;
        let mut out_vals = vec![f32::NEG_INFINITY; n];
        let mut out_ids = vec![-1i32; n];
        unsafe {
            let v0 = std::slice::from_raw_parts(self.ranks[0].topk_vals_host.ptr as *const f32, n);
            let i0 = std::slice::from_raw_parts(self.ranks[0].topk_ids_host.ptr as *const i32, n);
            let v1 = std::slice::from_raw_parts(self.ranks[1].topk_vals_host.ptr as *const f32, n);
            let i1 = std::slice::from_raw_parts(self.ranks[1].topk_ids_host.ptr as *const i32, n);
            for row in 0..m {
                for blk in 0..TOPK_BLOCKS {
                    let base = row * TOPK_CANDIDATES + blk * TOPK_PER_BLK;
                    let mut p0 = 0usize;
                    let mut p1 = 0usize;
                    for k in 0..TOPK_PER_BLK {
                        let a_v = if p0 < TOPK_PER_BLK && i0[base + p0] >= 0 { v0[base + p0] } else { f32::NEG_INFINITY };
                        let b_v = if p1 < TOPK_PER_BLK && i1[base + p1] >= 0 { v1[base + p1] } else { f32::NEG_INFINITY };
                        if a_v >= b_v && p0 < TOPK_PER_BLK && i0[base + p0] >= 0 {
                            out_vals[base + k] = a_v;
                            out_ids[base + k] = i0[base + p0];
                            p0 += 1;
                        } else if p1 < TOPK_PER_BLK && i1[base + p1] >= 0 {
                            out_vals[base + k] = b_v;
                            out_ids[base + k] = i1[base + p1] + v_half;
                            p1 += 1;
                        }
                    }
                }
            }
        }
        (out_vals, out_ids)
    }

    pub fn extract_prefill_topk(&self) -> (Vec<f32>, Vec<i32>) {
        let v_half = self.weights.vocab_split as c_int;
        let bytes = TOPK_CANDIDATES * 4;
        unsafe {
            for rank in 0..2 {
                let s = &self.ranks[rank];
                cuda_check(fc_set_device(self.weights.devs[rank]), "tp topk pf dev");
                cuda_check(fc_topk_candidates_batch_f32(
                    s.logits_half.as_f32(), s.topk_vals_dev.as_f32_mut(), s.topk_ids_dev.as_i32_mut(),
                    1, v_half, s.stream,
                ), "tp topk pf k");
                cuda_check(fc_memcpy_d2h_async(s.topk_vals_host.ptr, s.topk_vals_dev.ptr, bytes, s.stream), "tp topk pf v");
                cuda_check(fc_memcpy_d2h_async(s.topk_ids_host.ptr, s.topk_ids_dev.ptr, bytes, s.stream), "tp topk pf i");
            }
            for rank in 0..2 {
                cuda_check(fc_set_device(self.weights.devs[rank]), "tp topk pf sdev");
                cuda_check(fc_stream_sync(self.ranks[rank].stream), "tp topk pf sync");
            }
        }
        self.merge_rank_topk(1)
    }

    // The caller selects this rank's device and keeps the pinned buffers
    // alive until the verification streams have both completed.
    fn enqueue_verify_readout(&self, rank: usize, m: usize, topk: bool) {
        let s = &self.ranks[rank];
        let vr = &self.verify.as_ref().unwrap().ranks[rank];
        let logits = vr.verify_logits_half.as_f32();
        let v_half = self.weights.vocab_split as c_int;
        unsafe {
            if topk {
                let bytes = m * TOPK_CANDIDATES * 4;
                cuda_check(fc_topk_candidates_batch_f32(
                    logits, s.topk_vals_dev.as_f32_mut(), s.topk_ids_dev.as_i32_mut(),
                    m as c_int, v_half, s.stream,
                ), "tp topk v k");
                cuda_check(fc_memcpy_d2h_async(s.topk_vals_host.ptr, s.topk_vals_dev.ptr, bytes, s.stream), "tp topk v v");
                cuda_check(fc_memcpy_d2h_async(s.topk_ids_host.ptr, s.topk_ids_dev.ptr, bytes, s.stream), "tp topk v i");
            } else {
                let offset = rank as c_int * v_half;
                cuda_check(fc_argmax_val_batch_f32(logits, s.argmax_val.as_f32_mut(), s.argmax_idx.as_i32_mut(), m as c_int, v_half, offset, s.stream), "tp verify argmax");
                cuda_check(fc_memcpy_d2h_async(s.argmax_val_host.ptr, s.argmax_val.ptr, m * 4, s.stream), "tp verify d2h v");
                cuda_check(fc_memcpy_d2h_async(s.argmax_idx_host.ptr, s.argmax_idx.ptr, m * 4, s.stream), "tp verify d2h i");
            }
        }
    }

    pub fn extract_verify_topk(&self, m: usize) -> (Vec<f32>, Vec<i32>) {
        assert!((1..=8).contains(&m));
        unsafe {
            for rank in 0..2 {
                cuda_check(fc_set_device(self.weights.devs[rank]), "tp topk v dev");
                self.enqueue_verify_readout(rank, m, true);
            }
            for rank in 0..2 {
                cuda_check(fc_set_device(self.weights.devs[rank]), "tp topk v sdev");
                cuda_check(fc_stream_sync(self.ranks[rank].stream), "tp topk v sync");
            }
        }
        self.merge_rank_topk(m)
    }

    pub fn estimated_snapshot_bytes(&self) -> usize {
        let pos = self.pos;
        let kv_row_bytes = if self.kv_q8 { 272 } else { self.hp_loc.head_dim * 2 };
        let kv_bytes = pos * self.hp_loc.n_head_kv * kv_row_bytes;
        let mut total = self.gdn_pools[0].bytes + self.gdn_pools[1].bytes + pos * 4;
        if let Some(ref p) = self.ple_conv_states[0] { total += p.bytes; }
        for rank in 0..2 {
            for st in &self.layer_states[rank] {
                match st {
                    TpLayerState::Gdn { conv_state, .. } => total += conv_state.bytes,
                    TpLayerState::FullAttn { .. } => total += kv_bytes * 2,
                }
            }
        }
        total
    }

    pub fn snapshot_prefix(&mut self) -> EnginePrefixState {
        for rank in 0..2 {
            unsafe {
                cuda_check(fc_set_device(self.weights.devs[rank]), "tp snap sdev");
                cuda_check(fc_stream_sync(self.ranks[rank].stream), "tp snap sync");
            }
        }
        let pos = self.pos;
        let tokens = self.history_tokens[..pos].to_vec();
        let mut gdn_pool_s0 = vec![0u8; self.gdn_pools[0].bytes];
        let mut gdn_pool_s1 = vec![0u8; self.gdn_pools[1].bytes];
        unsafe {
            cuda_check(fc_set_device(self.weights.devs[0]), "tp snap r0");
            cuda_check(fc_memcpy_d2h(gdn_pool_s0.as_mut_ptr() as *mut c_void, self.gdn_pools[0].ptr, gdn_pool_s0.len()), "tp snap gdn0");
            cuda_check(fc_set_device(self.weights.devs[1]), "tp snap r1");
            cuda_check(fc_memcpy_d2h(gdn_pool_s1.as_mut_ptr() as *mut c_void, self.gdn_pools[1].ptr, gdn_pool_s1.len()), "tp snap gdn1");
        }
        let ple_conv = self.ple_conv_states[0].as_ref().map(|b| {
            let mut v = vec![0u8; b.bytes];
            unsafe {
                cuda_check(fc_set_device(b.dev), "tp snap ple dev");
                cuda_check(fc_memcpy_d2h(v.as_mut_ptr() as *mut c_void, b.ptr, b.bytes), "tp snap ple");
            }
            v
        });
        let kv_row_bytes = if self.kv_q8 { 272 } else { self.hp_loc.head_dim * 2 };
        let kv_bytes = pos * self.hp_loc.n_head_kv * kv_row_bytes;
        let mut gdn_convs = Vec::new();
        let cap = self.vram_ctx * self.hp_loc.n_head_kv * kv_row_bytes;
        // Recurrent state changes on every step, but committed attention rows are immutable.
        for rank in 0..2 {
            unsafe { cuda_check(fc_set_device(self.weights.devs[rank]), "tp snap ldev"); }
            for (il, st) in self.layer_states[rank].iter().enumerate() {
                if let TpLayerState::Gdn { conv_state, .. } = st {
                    let mut cv = vec![0u8; conv_state.bytes];
                    unsafe {
                        cuda_check(fc_memcpy_d2h(cv.as_mut_ptr().cast(), conv_state.ptr, cv.len()), "tp snap conv");
                    }
                    gdn_convs.push((il * 2 + rank, cv));
                }
            }
        }
        let attn_kv = self.live_kv.extend(kv_bytes, |start| {
            let (gpu_len, spill_start) = split_range(start, kv_bytes, cap);
            let len = kv_bytes - start;
            let read = |cache: &DevBuf, spill: &Option<DevBuf>| {
                let mut out = vec![0u8; len];
                unsafe {
                    if gpu_len > 0 {
                        assert!(start + gpu_len <= cache.bytes);
                        cuda_check(fc_memcpy_d2h(out.as_mut_ptr().cast(), cache.ptr.byte_add(start), gpu_len), "tp snap kv");
                    }
                    if gpu_len < len {
                        let spill = spill.as_ref().expect("missing KV spill");
                        assert!(spill_start + len - gpu_len <= spill.bytes);
                        let src = spill.host_mapped.expect("unmapped KV spill") as *const u8;
                        std::ptr::copy_nonoverlapping(src.add(spill_start), out.as_mut_ptr().add(gpu_len), len - gpu_len);
                    }
                }
                out
            };
            let mut layers = Vec::new();
            for rank in 0..2 {
                unsafe { cuda_check(fc_set_device(self.weights.devs[rank]), "tp snap kv dev"); }
                for (il, st) in self.layer_states[rank].iter().enumerate() {
                    if let TpLayerState::FullAttn { k_cache, v_cache, k_spill, v_spill, .. } = st {
                        layers.push((il * 2 + rank, read(k_cache, k_spill), read(v_cache, v_spill)));
                    }
                }
            }
            layers
        });
        EnginePrefixState { tokens, gdn_pool_s0, gdn_pool_s1, gdn_convs, ple_conv, attn_kv }
    }

    pub fn restore_prefix(&mut self, st: &EnginePrefixState, restore_kv: bool) {
        for rank in 0..2 {
            unsafe {
                cuda_check(fc_set_device(self.weights.devs[rank]), "tp rest sdev");
                cuda_check(fc_stream_sync(self.ranks[rank].stream), "tp rest sync");
            }
        }
        unsafe {
            cuda_check(fc_set_device(self.weights.devs[0]), "tp rest r0");
            cuda_check(fc_memcpy_h2d(self.gdn_pools[0].ptr, st.gdn_pool_s0.as_ptr() as *const c_void, st.gdn_pool_s0.len()), "tp rest gdn0");
            cuda_check(fc_set_device(self.weights.devs[1]), "tp rest r1");
            cuda_check(fc_memcpy_h2d(self.gdn_pools[1].ptr, st.gdn_pool_s1.as_ptr() as *const c_void, st.gdn_pool_s1.len()), "tp rest gdn1");
        }
        if let Some(ref src) = st.ple_conv {
            for rank in 0..2 {
                if let Some(ref dst) = self.ple_conv_states[rank] {
                    unsafe {
                        cuda_check(fc_set_device(dst.dev), "tp rest ple dev");
                        cuda_check(fc_memcpy_h2d(dst.ptr, src.as_ptr() as *const c_void, src.len()), "tp rest ple");
                    }
                }
            }
        }
        for (key, cv) in &st.gdn_convs {
            let il = key / 2;
            let rank = key % 2;
            if let TpLayerState::Gdn { conv_state, .. } = &self.layer_states[rank][il] {
                unsafe {
                    cuda_check(fc_set_device(conv_state.dev), "tp rest conv dev");
                    cuda_check(fc_memcpy_h2d(conv_state.ptr, cv.as_ptr() as *const c_void, cv.len()), "tp rest conv");
                }
            }
        }
        if restore_kv {
            let kv_row_bytes = if self.kv_q8 { 272 } else { self.hp_loc.head_dim * 2 };
            let vram_max_bytes = self.vram_ctx * self.hp_loc.n_head_kv * kv_row_bytes;
            for part in &st.attn_kv.parts {
                let start = part.start;
                let write = |cache: &DevBuf, spill: &Option<DevBuf>, src: &[u8]| {
                    let (gpu_len, spill_start) = split_range(start, start + src.len(), vram_max_bytes);
                    unsafe {
                        if gpu_len > 0 {
                            assert!(start + gpu_len <= cache.bytes);
                            cuda_check(fc_memcpy_h2d(cache.ptr.byte_add(start), src.as_ptr().cast(), gpu_len), "tp rest kv");
                        }
                        if gpu_len < src.len() {
                            let spill = spill.as_ref().expect("missing KV spill");
                            assert!(spill_start + src.len() - gpu_len <= spill.bytes);
                            let dst = spill.host_mapped.expect("unmapped KV spill") as *mut u8;
                            std::ptr::copy_nonoverlapping(src.as_ptr().add(gpu_len), dst.add(spill_start), src.len() - gpu_len);
                        }
                    }
                };
                for (key, kb, vb) in &part.layers {
                    if let TpLayerState::FullAttn { k_cache, v_cache, k_spill, v_spill, .. } = &self.layer_states[key % 2][key / 2] {
                        unsafe { cuda_check(fc_set_device(k_cache.dev), "tp rest kv dev"); }
                        write(k_cache, k_spill, kb);
                        write(v_cache, v_spill, vb);
                    }
                }
            }
        }
        self.live_kv.restore(&st.attn_kv, restore_kv);
        self.pos = st.tokens.len();
        self.history_tokens.clear();
        self.history_tokens.extend_from_slice(&st.tokens);
    }

    // ======================== MULTI-SLOT CONTINUOUS BATCHING (M = 1..=8) ========================

    fn init_multi_slot(&mut self, max_slots: usize) {
        let extra = max_slots - 1;
        let slot_ctx_cap = self.vram_ctx / max_slots;
        let gdn_layer_bytes = self.hp_loc.ssm_dt_rank * self.hp_loc.ssm_d_state * self.hp_loc.ssm_d_state * 4;
        let n_gdn = self.hp.is_recr.iter().filter(|&&b| b).count();
        let qkv_dim_loc = (2 * self.hp_loc.ssm_n_group + self.hp_loc.ssm_dt_rank) * self.hp_loc.ssm_d_state;
        let conv_layer_bytes = qkv_dim_loc * (self.hp.ssm_d_conv - 1) * 4;
        let ple_slot_bytes = if self.hp.ple_layer.is_some() {
            self.hp.hc * self.hp.n_embd * (self.hp.ple_conv_kernel - 1) * self.hp.ple_ngram_size * 4
        } else {
            0
        };
        let gdn_slot_bytes = n_gdn * gdn_layer_bytes;
        let conv_slot_bytes = n_gdn * conv_layer_bytes;

        let mut rbufs = Vec::with_capacity(2);
        for rank in 0..2 {
            let dev = self.weights.devs[rank];
            let extra_gdn_pool = DevBuf::alloc_zero(dev, (extra * gdn_slot_bytes).max(16));
            let extra_conv_pool = DevBuf::alloc_zero(dev, (extra * conv_slot_bytes).max(16));
            let extra_ple_pool = if ple_slot_bytes > 0 {
                Some(DevBuf::alloc_zero(dev, extra * ple_slot_bytes))
            } else {
                None
            };

            let mut ple_ptrs = Vec::new();
            let d_ple_ptrs = if let (Some(ref p0), Some(ref pext)) = (&self.ple_conv_states[rank], &extra_ple_pool) {
                ple_ptrs.push(p0.as_f32_mut());
                for sl in 1..max_slots {
                    let ptr = unsafe { (pext.ptr as *mut u8).add((sl - 1) * ple_slot_bytes) as *mut f32 };
                    ple_ptrs.push(ptr);
                }
                let db = DevBuf::alloc(dev, max_slots * std::mem::size_of::<*mut f32>());
                cuda_check(unsafe { fc_set_device(dev) }, "ms ple ptrs dev");
                cuda_check(
                    unsafe { fc_memcpy_h2d(db.ptr, ple_ptrs.as_ptr() as *const c_void, max_slots * std::mem::size_of::<*mut f32>()) },
                    "ms ple ptrs h2d",
                );
                Some(db)
            } else {
                None
            };

            let mut d_gdn_conv_ptrs = Vec::with_capacity(self.hp.n_layer);
            let mut d_gdn_ssm_ptrs = Vec::with_capacity(self.hp.n_layer);
            let mut gdn_conv_ptrs = Vec::with_capacity(self.hp.n_layer);
            let mut gdn_ssm_ptrs = Vec::with_capacity(self.hp.n_layer);
            let mut g_idx = 0usize;
            for il in 0..self.hp.n_layer {
                if let TpLayerState::Gdn { ref conv_state, ssm_ptr } = self.layer_states[rank][il] {
                    let mut c_vec = Vec::with_capacity(max_slots);
                    let mut s_vec = Vec::with_capacity(max_slots);
                    c_vec.push(conv_state.as_f32_mut());
                    s_vec.push(ssm_ptr);
                    for sl in 1..max_slots {
                        let c_ptr = unsafe {
                            (extra_conv_pool.ptr as *mut u8)
                                .add((sl - 1) * conv_slot_bytes + g_idx * conv_layer_bytes) as *mut f32
                        };
                        let s_ptr = unsafe {
                            (extra_gdn_pool.ptr as *mut u8)
                                .add((sl - 1) * gdn_slot_bytes + g_idx * gdn_layer_bytes) as *mut f32
                        };
                        c_vec.push(c_ptr);
                        s_vec.push(s_ptr);
                    }
                    g_idx += 1;
                    let ptr_bytes = max_slots * std::mem::size_of::<*mut f32>();
                    let dc = DevBuf::alloc(dev, ptr_bytes);
                    let ds = DevBuf::alloc(dev, ptr_bytes);
                    cuda_check(unsafe { fc_set_device(dev) }, "ms gdn ptrs dev");
                    cuda_check(unsafe { fc_memcpy_h2d(dc.ptr, c_vec.as_ptr() as *const c_void, ptr_bytes) }, "ms c ptrs h2d");
                    cuda_check(unsafe { fc_memcpy_h2d(ds.ptr, s_vec.as_ptr() as *const c_void, ptr_bytes) }, "ms s ptrs h2d");
                    d_gdn_conv_ptrs.push(Some(dc));
                    d_gdn_ssm_ptrs.push(Some(ds));
                    gdn_conv_ptrs.push(c_vec);
                    gdn_ssm_ptrs.push(s_vec);
                } else {
                    d_gdn_conv_ptrs.push(None);
                    d_gdn_ssm_ptrs.push(None);
                    gdn_conv_ptrs.push(Vec::new());
                    gdn_ssm_ptrs.push(Vec::new());
                }
            }

            rbufs.push(MultiSlotRankBufs {
                extra_gdn_pool,
                extra_conv_pool,
                extra_ple_pool,
                gdn_slot_bytes,
                conv_slot_bytes,
                ple_slot_bytes,
                d_ple_ptrs,
                d_gdn_conv_ptrs,
                d_gdn_ssm_ptrs,
                ple_ptrs,
                gdn_conv_ptrs,
                gdn_ssm_ptrs,
                d_slot_ids: DevBuf::alloc(dev, 8 * 4),
                d_slot_pos: DevBuf::alloc(dev, 8 * 4),
                d_slot_kv_base: DevBuf::alloc(dev, 8 * 4),
                batched_logits_half: None,
                graphs: [std::ptr::null_mut(); 9],
            });
        }
        let [rb0, rb1]: [MultiSlotRankBufs; 2] = rbufs.try_into().ok().unwrap();
        let extra_mb = (extra * (gdn_slot_bytes + conv_slot_bytes + ple_slot_bytes)) as f64 / 1048576.0;
        println!(
            "TP=2 Multi-Slot Continuous Batching: max_slots={} ({} tok/slot, Slot 0 solo = {} tok, +{:.1} MiB/GPU)",
            max_slots, slot_ctx_cap, self.max_ctx, extra_mb
        );
        self.multi_slot = Some(MultiSlotState {
            max_slots,
            slot_ctx_cap,
            ranks: [rb0, rb1],
            slot_ids_host: PinnedHostBuf::alloc(8 * 4),
            slot_pos_host: PinnedHostBuf::alloc(8 * 4),
            slot_kv_base_host: PinnedHostBuf::alloc(8 * 4),
            slot_pos: vec![0; max_slots],
            slot_history: vec![Vec::new(); max_slots],
        });
    }

    pub fn max_slots(&self) -> usize {
        self.multi_slot.as_ref().map_or(1, |m| m.max_slots)
    }

    pub fn slot_ctx_cap(&self) -> usize {
        self.multi_slot.as_ref().map_or(self.max_ctx, |m| m.slot_ctx_cap)
    }

    pub fn slot_pos(&self, slot: usize) -> usize {
        if slot == 0 {
            self.multi_slot.as_ref().map_or(self.pos, |m| m.slot_pos[0])
        } else {
            self.multi_slot.as_ref().map_or(0, |m| m.slot_pos[slot])
        }
    }

    pub fn sync_slot0_from_single(&mut self) {
        if let Some(ref mut ms) = self.multi_slot {
            ms.slot_pos[0] = self.pos;
            ms.slot_history[0].clear();
            ms.slot_history[0].extend_from_slice(&self.history_tokens);
        }
    }

    pub fn reset_slot(&mut self, slot: usize) {
        if slot == 0 {
            self.reset();
            if let Some(ref mut ms) = self.multi_slot {
                ms.slot_pos[0] = 0;
                ms.slot_history[0].clear();
            }
            return;
        }
        let ms = self.multi_slot.as_mut().expect("multi_slot not enabled");
        assert!(slot < ms.max_slots);
        ms.slot_pos[slot] = 0;
        ms.slot_history[slot].clear();
        let idx = slot - 1;
        for rank in 0..2 {
            let dev = self.weights.devs[rank];
            let stream = self.ranks[rank].stream;
            let rb = &ms.ranks[rank];
            unsafe {
                cuda_check(fc_set_device(dev), "ms reset dev");
                let gdn_p = (rb.extra_gdn_pool.ptr as *mut u8).add(idx * rb.gdn_slot_bytes) as *mut c_void;
                let conv_p = (rb.extra_conv_pool.ptr as *mut u8).add(idx * rb.conv_slot_bytes) as *mut c_void;
                cuda_check(fc_memset_async(gdn_p, 0, rb.gdn_slot_bytes, stream), "ms reset gdn");
                cuda_check(fc_memset_async(conv_p, 0, rb.conv_slot_bytes, stream), "ms reset conv");
                if let Some(ref pext) = rb.extra_ple_pool {
                    let ple_p = (pext.ptr as *mut u8).add(idx * rb.ple_slot_bytes) as *mut c_void;
                    cuda_check(fc_memset_async(ple_p, 0, rb.ple_slot_bytes, stream), "ms reset ple");
                }
            }
        }
        for rank in 0..2 {
            unsafe {
                cuda_check(fc_set_device(self.weights.devs[rank]), "ms reset sdev");
                cuda_check(fc_stream_sync(self.ranks[rank].stream), "ms reset sync");
            }
        }
    }

    fn slot_layer_ptrs(&self, rank: usize, il: usize, slot: usize) -> LayerStatePtrs {
        let ms = self.multi_slot.as_ref().expect("multi_slot not enabled");
        match &self.layer_states[rank][il] {
            TpLayerState::Gdn { .. } => LayerStatePtrs::Gdn {
                conv_state: ms.ranks[rank].gdn_conv_ptrs[il][slot],
                ssm_ptr: ms.ranks[rank].gdn_ssm_ptrs[il][slot],
            },
            TpLayerState::FullAttn { k_cache, v_cache, kv_q8, .. } => {
                let kv_row_bytes = if *kv_q8 { 272usize } else { self.hp_loc.head_dim * 2 };
                let kv_byte_off = (slot * ms.slot_ctx_cap) * self.hp_loc.n_head_kv * kv_row_bytes;
                LayerStatePtrs::FullAttn {
                    k_cache: unsafe { (k_cache.ptr as *mut u8).add(kv_byte_off) as *mut c_void },
                    v_cache: unsafe { (v_cache.ptr as *mut u8).add(kv_byte_off) as *mut c_void },
                    kv_q8: *kv_q8,
                }
            }
        }
    }

    fn run_layer_mixer_slots(
        s: &RankScratch,
        hp: &Qwen4HParams,
        hp_loc: &Qwen4HParams,
        lw: &LayerWeights,
        st: &TpLayerState,
        rb: &MultiSlotRankBufs,
        il: usize,
        m: c_int,
        skip_attn_norm: bool,
    ) {
        let embd = hp.n_embd as c_int;
        let hc = hp.hc as c_int;
        let hc_dim = embd * hc;

        if let Some(ref pw) = lw.ple {
            let d_ple = rb.d_ple_ptrs.as_ref().expect("d_ple_ptrs missing");
            unsafe {
                cuda_check(fc_gemv(pw.ple_key.ptr(), pw.ple_key.dt(), s.ple_emb.as_f32(), s.xn.as_f32_mut(), m, hc_dim, embd, s.stream), "ms ple_key");
                cuda_check(fc_gemv(pw.ple_value.ptr(), pw.ple_value.dt(), s.ple_emb.as_f32(), s.ple_val.as_f32_mut(), m, embd, embd, s.stream), "ms ple_val");
                cuda_check(fc_ple_gate_norm(
                    s.xn.as_f32(), s.ple_val.as_f32(), s.res_hc.as_f32(),
                    pw.ple_norm_key.f32_ptr(), pw.ple_norm_query.f32_ptr(), pw.ple_norm_conv.f32_ptr(),
                    s.ple_gated.as_f32_mut(), s.ple_normed.as_f32_mut(),
                    m, embd, hc, hp.rms_eps, s.stream,
                ), "ms ple_gate");
                cuda_check(fc_ple_dilated_conv_add_slots(
                    s.res_hc.as_f32_mut(), s.ple_gated.as_f32(), s.ple_normed.as_f32(),
                    pw.ple_conv1d.ptr(), d_ple.ptr as *const *mut f32, rb.d_slot_ids.as_i32(),
                    m, hc_dim, s.stream,
                ), "ms ple_conv_slots");
            }
        }

        Self::run_hc_mix(
            s, hp, &lw.hc_attn_norm, &lw.hc_attn_down_inject, lw.hc_attn_inject.as_ref(),
            &lw.hc_attn_up, true, s.res_hc.as_f32(), m, skip_attn_norm,
        );

        match (&lw.mixer, st) {
            (MixerWeights::Gdn(gw), TpLayerState::Gdn { .. }) => {
                let qkv_dim = ((2 * hp_loc.ssm_n_group + hp_loc.ssm_dt_rank) * hp_loc.ssm_d_state) as c_int;
                let d_inner = hp_loc.ssm_d_inner as c_int;
                let total_qkvz = qkv_dim + d_inner;
                let n_k = hp_loc.ssm_n_group as c_int;
                let n_v = hp_loc.ssm_dt_rank as c_int;
                let hd = hp_loc.ssm_d_state as c_int;
                let d_conv = rb.d_gdn_conv_ptrs[il].as_ref().expect("d_gdn_conv_ptrs missing");
                let d_ssm = rb.d_gdn_ssm_ptrs[il].as_ref().expect("d_gdn_ssm_ptrs missing");
                unsafe {
                    cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "ms q_cur_gdn");
                    cuda_check(fc_gemv_q8_1_dual(
                        gw.attn_qkv_gate.ptr(), gw.attn_qkv_gate.dt(), s.qkv_z.as_f32_mut(), total_qkvz,
                        gw.ssm_beta_alpha.ptr(), gw.ssm_beta_alpha.dt(), s.ba.as_f32_mut(), 2 * n_v,
                        s.qx_cur.ptr, s.cur.as_f32(), m, embd, s.stream,
                    ), "ms gdn_qkvz_ba");
                    cuda_check(fc_gdn_conv_silu_l2_slots(
                        s.qkv_z.as_f32(), gw.ssm_conv1d.f32_ptr(), d_conv.ptr as *const *mut f32,
                        rb.d_slot_ids.as_i32(), s.qkv_conv.as_f32_mut(),
                        m, qkv_dim, total_qkvz, n_k, hd, hp.rms_eps, s.stream,
                    ), "ms gdn_conv_slots");
                    cuda_check(fc_gdn_beta_alpha(s.ba.as_f32(), gw.ssm_dt.f32_ptr(), gw.ssm_a.f32_ptr(), s.beta.as_f32_mut(), s.gdn_gate.as_f32_mut(), m, n_v, s.stream), "ms gdn_ba");
                    cuda_check(fc_gdn_recurrence_slots(
                        s.qkv_conv.as_f32(), s.gdn_gate.as_f32(), s.beta.as_f32(),
                        d_ssm.ptr as *const *mut f32, rb.d_slot_ids.as_i32(), s.gdn_out.as_f32_mut(),
                        m, n_k, n_v, hd, s.stream,
                    ), "ms gdn_recr_slots");
                    cuda_check(fc_gdn_norm_sigmoid_gate_q8_1(s.gdn_out.as_f32(), s.qkv_z.as_f32(), gw.ssm_norm.f32_ptr(), s.gdn_normed.ptr, m, n_v, hd, qkv_dim, total_qkvz, hp.rms_eps, s.stream), "ms gdn_norm_q8");
                    cuda_check(fc_gemv_q8_1(gw.ssm_out.ptr(), gw.ssm_out.dt(), s.gdn_normed.ptr, s.gdn_normed.as_f32(), s.block_out.as_f32_mut(), m, embd, d_inner, s.stream), "ms gdn_out");
                }
            }
            (MixerWeights::FullAttn(aw), TpLayerState::FullAttn { k_cache, v_cache, kv_q8, .. }) => {
                let nh = hp_loc.n_head as c_int;
                let nkv = hp_loc.n_head_kv as c_int;
                let hd = hp_loc.head_dim as c_int;
                let kv_q8_i: c_int = if *kv_q8 { 1 } else { 0 };
                unsafe {
                    cuda_check(fc_quantize_q8_1(s.cur.as_f32(), s.qx_cur.ptr, m, embd, s.stream), "ms q_cur_attn");
                    cuda_check(fc_gemv_q8_1_triple(
                        aw.attn_q.ptr(), aw.attn_q.dt(), s.q_full.as_f32_mut(), nh * 2 * hd,
                        aw.attn_k.ptr(), aw.attn_k.dt(), s.k_tmp.as_f32_mut(), nkv * hd,
                        aw.attn_v.ptr(), aw.attn_v.dt(), s.v_tmp.as_f32_mut(), nkv * hd,
                        s.qx_cur.ptr, s.cur.as_f32(), m, embd, s.stream,
                    ), "ms attn_qkv");
                    cuda_check(fc_attn_prep_qk_store_kv_slots(
                        s.q_full.as_f32(), s.k_tmp.as_f32(), s.v_tmp.as_f32(),
                        aw.attn_q_norm.f32_ptr(), aw.attn_k_norm.f32_ptr(),
                        s.q_rot.as_f32_mut(), s.attn_gate.as_f32_mut(),
                        k_cache.ptr, v_cache.ptr, rb.d_slot_pos.as_i32(), rb.d_slot_kv_base.as_i32(),
                        m, nh, nkv, hd, hp.rope_dim as c_int, hp.rope_freq_base, hp.rms_eps, kv_q8_i, s.stream,
                    ), "ms attn_prep_slots");
                    cuda_check(fc_attn_gqa_decode_slots(
                        s.q_rot.as_f32(), s.attn_gate.as_f32(),
                        k_cache.ptr, v_cache.ptr, s.attn_gated.ptr,
                        rb.d_slot_pos.as_i32(), rb.d_slot_kv_base.as_i32(),
                        m, nh, nkv, kv_q8_i, 1, s.stream,
                    ), "ms attn_gqa_slots");
                    cuda_check(fc_gemv_q8_1(aw.attn_output.ptr(), aw.attn_output.dt(), s.attn_gated.ptr, s.attn_gated.as_f32(), s.block_out.as_f32_mut(), m, embd, nh * hd, s.stream), "ms attn_out");
                }
            }
            _ => unreachable!(),
        }
    }

    pub fn prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        need_topk: bool,
    ) -> Result<(i32, Option<(Vec<f32>, Vec<i32>)>)> {
        let (max_slots, slot_ctx_cap) = {
            let ms = self.multi_slot.as_ref().expect("multi_slot not enabled");
            (ms.max_slots, ms.slot_ctx_cap)
        };
        assert!(slot < max_slots && !tokens.is_empty());
        let cur_pos = self.multi_slot.as_ref().unwrap().slot_pos[slot];
        if cur_pos + tokens.len() > slot_ctx_cap {
            bail!("slot {} context {} + {} exceeds slot_ctx_cap {}", slot, cur_pos, tokens.len(), slot_ctx_cap);
        }

        let mb = self.max_batch();
        let embd = self.hp.n_embd as c_int;
        let hc = self.hp.hc as c_int;
        let v_half = self.weights.vocab_split as c_int;
        let bf16_w: c_int = if self.bf16_wire { 1 } else { 0 };
        let mut off = 0usize;

        while off < tokens.len() {
            let end = (off + mb).min(tokens.len());
            let chunk = &tokens[off..end];
            let is_last = end == tokens.len();
            let m = chunk.len();
            let m_i = m as c_int;

            let pos_start = {
                let ms = self.multi_slot.as_mut().unwrap();
                let p0 = ms.slot_pos[slot];
                let bs = ms.slot_history[slot].len();
                ms.slot_history[slot].extend_from_slice(chunk);
                if self.hp.ple_layer.is_some() {
                    let ple_slice = unsafe { std::slice::from_raw_parts_mut(self.ple_host_buf.ptr as *mut f32, m * self.hp.n_embd) };
                    ple::gather_ple_embeddings(self.model, &self.hp, &ms.slot_history[slot], bs, ple_slice)?;
                }
                p0 as c_int
            };

            let use_p2p_kernel = m <= 8;
            unsafe {
                std::ptr::copy_nonoverlapping(chunk.as_ptr(), self.tok_host_buf.ptr as *mut i32, m);
                for rank in 0..2 {
                    cuda_check(fc_set_device(self.weights.devs[rank]), "ms pf dev");
                    let s = &self.ranks[rank];
                    if use_p2p_kernel {
                        cuda_check(fc_tp_inc_epoch(&self.comm, rank as c_int, s.stream), "ms pf ep");
                    }
                    cuda_check(fc_memcpy_h2d_async(s.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, s.stream), "ms pf tok");
                    if self.hp.ple_layer.is_some() {
                        cuda_check(fc_memcpy_h2d_async(s.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, s.stream), "ms pf ple");
                    }
                    cuda_check(fc_embed_lookup_hc(
                        self.weights.tok_embd[rank].ptr(), self.weights.tok_embd[rank].dt(),
                        s.tok_ids.as_i32(), s.res_hc.as_f32_mut(), m_i, embd, hc, s.stream,
                    ), "ms pf emb");
                }
            }

            let ple_ptrs_pair = [
                self.multi_slot.as_ref().unwrap().ranks[0].ple_ptrs.get(slot).copied(),
                self.multi_slot.as_ref().unwrap().ranks[1].ple_ptrs.get(slot).copied(),
            ];

            for il in 0..self.hp.n_layer {
                let skip_in = il > 0 && self.hp.ple_layer != Some(il) && (use_p2p_kernel || m_i >= 16);
                for rank in 0..2 {
                    cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "ms pf lmix dev");
                    let s = &self.ranks[rank];
                    let st_ptrs = self.slot_layer_ptrs(rank, il, slot);
                    Self::run_layer_mixer(
                        s, &self.hp, &self.hp_loc,
                        &self.weights.layers[rank][il], st_ptrs,
                        ple_ptrs_pair[rank], m_i, pos_start, false, None, skip_in, None, false, false,
                    );
                    if use_p2p_kernel {
                        unsafe {
                            cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                                s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                                self.weights.layers[rank][il].hc_ffn_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr,
                                std::ptr::null_mut(), 0, 0,
                                rank as c_int, (2 * il) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                            ), "ms pf far mix");
                        }
                    }
                }
                if !use_p2p_kernel {
                    unsafe {
                        cuda_check(fc_tp_allreduce_prefill_f32(
                            self.ranks[0].block_out.as_f32_mut(), self.ranks[1].block_out.as_f32_mut(),
                            m_i * embd, &self.comm, self.ranks[0].stream, self.ranks[1].stream,
                        ), "ms pf ar mix");
                    }
                }
                let next_ws: [*const f32; 2] = if il + 1 < self.hp.n_layer && self.hp.ple_layer != Some(il + 1) {
                    [self.weights.layers[0][il + 1].hc_attn_norm.f32_ptr(), self.weights.layers[1][il + 1].hc_attn_norm.f32_ptr()]
                } else {
                    [std::ptr::null(), std::ptr::null()]
                };
                for rank in 0..2 {
                    cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "ms pf lmoe dev");
                    let s = &self.ranks[rank];
                    Self::run_layer_moe(s, &self.hp, &self.hp_loc, &self.weights.layers[rank][il], m_i, use_p2p_kernel);
                    if use_p2p_kernel {
                        unsafe {
                            cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                                s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                                next_ws[rank], s.xn.as_f32_mut(), s.qx_xn.ptr,
                                std::ptr::null_mut(), 0, 0,
                                rank as c_int, (2 * il + 1) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                            ), "ms pf far moe");
                        }
                    }
                }
                if !use_p2p_kernel {
                    unsafe {
                        cuda_check(fc_tp_allreduce_prefill_f32(
                            self.ranks[0].block_out.as_f32_mut(), self.ranks[1].block_out.as_f32_mut(),
                            m_i * embd, &self.comm, self.ranks[0].stream, self.ranks[1].stream,
                        ), "ms pf ar moe");
                    }
                    for rank in 0..2 {
                        cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "ms pf post dev");
                        let nw = if m_i >= 16 && !next_ws[rank].is_null() { Some(next_ws[rank]) } else { None };
                        let next_fp8 = nw.is_some() && Self::can_fp8_hc_mix(
                            &self.hp,
                            &self.weights.layers[rank][il + 1].hc_attn_down_inject,
                            self.weights.layers[rank][il + 1].hc_attn_inject.as_ref(),
                            &self.weights.layers[rank][il + 1].hc_attn_up,
                            m_i,
                        );
                        Self::run_layer_post_moe(&self.ranks[rank], &self.hp, m_i, nw, next_fp8);
                    }
                }
            }

            {
                let ms = self.multi_slot.as_mut().unwrap();
                ms.slot_pos[slot] += m;
                if slot == 0 {
                    self.pos = ms.slot_pos[0];
                    self.history_tokens.extend_from_slice(chunk);
                }
            }

            if is_last {
                let topk_bytes = TOPK_CANDIDATES * 4;
                for rank in 0..2 {
                    cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "ms pf out dev");
                    let s = &self.ranks[rank];
                    let last_res = unsafe { s.res_hc.as_f32().add((m - 1) * self.hp.hc * self.hp.n_embd) };
                    Self::run_hc_mix(
                        s, &self.hp,
                        &self.weights.output_hc_norm[rank], &self.weights.output_hc_down[rank], None, &self.weights.output_hc_up[rank],
                        false, last_res, 1, false,
                    );
                    let out_w = if rank == 0 { &self.weights.output_r0_full } else { &self.weights.output_r1_half };
                    let id_off = (rank * self.weights.vocab_split) as c_int;
                    unsafe {
                        cuda_check(fc_gemv(out_w.ptr(), out_w.dt(), s.cur.as_f32(), s.logits_half.as_f32_mut(), 1, v_half, embd, s.stream), "ms pf lm_head");
                        cuda_check(fc_argmax_val_batch_f32(s.logits_half.as_f32(), s.argmax_val.as_f32_mut(), s.argmax_idx.as_i32_mut(), 1, v_half, id_off, s.stream), "ms pf argmax");
                        cuda_check(fc_memcpy_d2h_async(s.argmax_val_host.ptr, s.argmax_val.ptr, 4, s.stream), "ms pf d2h v");
                        cuda_check(fc_memcpy_d2h_async(s.argmax_idx_host.ptr, s.argmax_idx.ptr, 4, s.stream), "ms pf d2h i");
                        if need_topk {
                            cuda_check(fc_topk_candidates_batch_f32(
                                s.logits_half.as_f32(), s.topk_vals_dev.as_f32_mut(), s.topk_ids_dev.as_i32_mut(),
                                1, v_half, s.stream,
                            ), "ms pf topk");
                            cuda_check(fc_memcpy_d2h_async(s.topk_vals_host.ptr, s.topk_vals_dev.ptr, topk_bytes, s.stream), "ms pf topk v");
                            cuda_check(fc_memcpy_d2h_async(s.topk_ids_host.ptr, s.topk_ids_dev.ptr, topk_bytes, s.stream), "ms pf topk i");
                        }
                    }
                }
            }

            for rank in 0..2 {
                cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "ms pf sync dev");
                cuda_check(unsafe { fc_stream_sync(self.ranks[rank].stream) }, "ms pf sync");
            }
            off = end;
        }

        let best = self.merge_argmax_host(1)[0];
        let topk_opt = if need_topk { Some(self.merge_rank_topk(1)) } else { None };
        Ok((best, topk_opt))
    }

    fn ensure_batched_logits_ptrs(&mut self) -> [*mut f32; 2] {
        if let Some(ref vb) = self.verify {
            return [vb.ranks[0].verify_logits_half.as_f32_mut(), vb.ranks[1].verify_logits_half.as_f32_mut()];
        }
        let v_half = self.weights.vocab_split;
        let devs = self.weights.devs;
        let ms = self.multi_slot.as_mut().expect("multi_slot not enabled");
        for rank in 0..2 {
            if ms.ranks[rank].batched_logits_half.is_none() {
                ms.ranks[rank].batched_logits_half = Some(DevBuf::alloc(devs[rank], 8 * v_half * 4));
            }
        }
        [
            ms.ranks[0].batched_logits_half.as_ref().unwrap().as_f32_mut(),
            ms.ranks[1].batched_logits_half.as_ref().unwrap().as_f32_mut(),
        ]
    }

    pub fn read_batched_logits_row(&self, row: usize) -> Vec<f32> {
        assert!(row < 8);
        let ptrs: [*const f32; 2] = if let Some(ref vb) = self.verify {
            [vb.ranks[0].verify_logits_half.as_f32(), vb.ranks[1].verify_logits_half.as_f32()]
        } else {
            let ms = self.multi_slot.as_ref().expect("multi_slot not enabled");
            [
                ms.ranks[0].batched_logits_half.as_ref().expect("batched_logits_half").as_f32(),
                ms.ranks[1].batched_logits_half.as_ref().expect("batched_logits_half").as_f32(),
            ]
        };
        let v_half = self.weights.vocab_split;
        let mut out = vec![0.0f32; self.hp.n_vocab];
        unsafe {
            cuda_check(fc_set_device(self.weights.devs[0]), "ms rl0 dev");
            cuda_check(fc_memcpy_d2h(out.as_mut_ptr() as *mut c_void, ptrs[0].add(row * v_half) as *const c_void, v_half * 4), "ms rl0");
            cuda_check(fc_set_device(self.weights.devs[1]), "ms rl1 dev");
            cuda_check(fc_memcpy_d2h(out.as_mut_ptr().add(v_half) as *mut c_void, ptrs[1].add(row * v_half) as *const c_void, v_half * 4), "ms rl1");
        }
        out
    }

    fn capture_slot_graph_m(&mut self, m: usize, logits_ptrs: [*mut f32; 2]) {
        let m_i = m as c_int;
        let embd = self.hp.n_embd as c_int;
        let hc = self.hp.hc as c_int;
        let v_half = self.weights.vocab_split as c_int;
        let bf16_w: c_int = if self.bf16_wire { 1 } else { 0 };

        let mut execs = [std::ptr::null_mut(); 2];
        for rank in 0..2 {
            let dev = self.weights.devs[rank];
            let s = &self.ranks[rank];
            let ms = self.multi_slot.as_ref().unwrap();
            let rb = &ms.ranks[rank];
            cuda_check(unsafe { fc_set_device(dev) }, "ms cap dev");
            cuda_check(unsafe { fc_stream_sync(s.stream) }, "ms cap presync");
            cuda_check(unsafe { fc_stream_begin_capture(s.stream) }, "ms cap begin");
            unsafe {
                cuda_check(fc_tp_inc_epoch(&self.comm, rank as c_int, s.stream), "ms cap ep");
                cuda_check(fc_memcpy_h2d_async(s.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, s.stream), "ms cap tok");
                cuda_check(fc_memcpy_h2d_async(rb.d_slot_ids.ptr, ms.slot_ids_host.ptr, m * 4, s.stream), "ms cap sids");
                cuda_check(fc_memcpy_h2d_async(rb.d_slot_pos.ptr, ms.slot_pos_host.ptr, m * 4, s.stream), "ms cap spos");
                cuda_check(fc_memcpy_h2d_async(rb.d_slot_kv_base.ptr, ms.slot_kv_base_host.ptr, m * 4, s.stream), "ms cap skvb");
                if self.hp.ple_layer.is_some() {
                    cuda_check(fc_memcpy_h2d_async(s.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, s.stream), "ms cap ple");
                }
                cuda_check(fc_embed_lookup_hc(
                    self.weights.tok_embd[rank].ptr(), self.weights.tok_embd[rank].dt(),
                    s.tok_ids.as_i32(), s.res_hc.as_f32_mut(), m_i, embd, hc, s.stream,
                ), "ms cap emb");
            }
            for il in 0..self.hp.n_layer {
                let skip_in = il > 0 && self.hp.ple_layer != Some(il);
                Self::run_layer_mixer_slots(
                    s, &self.hp, &self.hp_loc,
                    &self.weights.layers[rank][il], &self.layer_states[rank][il],
                    rb, il, m_i, skip_in,
                );
                unsafe {
                    cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                        s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                        self.weights.layers[rank][il].hc_ffn_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr,
                        std::ptr::null_mut(), 0, 0,
                        rank as c_int, (2 * il) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                    ), "ms cap far mix");
                }
                let next_w = if il + 1 < self.hp.n_layer && self.hp.ple_layer != Some(il + 1) {
                    self.weights.layers[rank][il + 1].hc_attn_norm.f32_ptr()
                } else {
                    std::ptr::null()
                };
                Self::run_layer_moe(s, &self.hp, &self.hp_loc, &self.weights.layers[rank][il], m_i, true);
                unsafe {
                    cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                        s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                        next_w, s.xn.as_f32_mut(), s.qx_xn.ptr,
                        std::ptr::null_mut(), 0, 0,
                        rank as c_int, (2 * il + 1) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                    ), "ms cap far moe");
                }
            }
            Self::run_hc_mix(
                s, &self.hp,
                &self.weights.output_hc_norm[rank], &self.weights.output_hc_down[rank], None, &self.weights.output_hc_up[rank],
                false, s.res_hc.as_f32(), m_i, false,
            );
            let out_w = if rank == 0 { &self.weights.output_r0_full } else { &self.weights.output_r1_half };
            let id_off = (rank * self.weights.vocab_split) as c_int;
            unsafe {
                cuda_check(fc_gemv(out_w.ptr(), out_w.dt(), s.cur.as_f32(), logits_ptrs[rank], m_i, v_half, embd, s.stream), "ms cap lm_head");
                cuda_check(fc_argmax_val_batch_f32(logits_ptrs[rank], s.argmax_val.as_f32_mut(), s.argmax_idx.as_i32_mut(), m_i, v_half, id_off, s.stream), "ms cap argmax");
                cuda_check(fc_memcpy_d2h_async(s.argmax_val_host.ptr, s.argmax_val.ptr, m * 4, s.stream), "ms cap d2h v");
                cuda_check(fc_memcpy_d2h_async(s.argmax_idx_host.ptr, s.argmax_idx.ptr, m * 4, s.stream), "ms cap d2h i");
                cuda_check(fc_stream_end_capture(s.stream, &mut execs[rank]), "ms cap end");
            }
        }
        let ms = self.multi_slot.as_mut().unwrap();
        ms.ranks[0].graphs[m] = execs[0];
        ms.ranks[1].graphs[m] = execs[1];
    }

    pub fn forward_batched_slots(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        need_topk: &[bool],
    ) -> Result<Vec<(i32, Option<(Vec<f32>, Vec<i32>)>)>> {
        let m = slots.len();
        assert!(m >= 1 && m <= 8 && tokens.len() == m && need_topk.len() == m);
        let logits_ptrs = self.ensure_batched_logits_ptrs();
        let embd = self.hp.n_embd as c_int;
        let hc = self.hp.hc as c_int;
        let v_half = self.weights.vocab_split as c_int;
        let m_i = m as c_int;
        let bf16_w: c_int = if self.bf16_wire { 1 } else { 0 };
        let any_topk = need_topk.iter().any(|&b| b);

        // Gather per-slot PLE embeddings and fill pinned metadata arrays
        {
            let ms = self.multi_slot.as_mut().expect("multi_slot not enabled");
            assert!(m <= ms.max_slots);
            let slot_ids_h = unsafe { std::slice::from_raw_parts_mut(ms.slot_ids_host.ptr as *mut i32, m) };
            let slot_pos_h = unsafe { std::slice::from_raw_parts_mut(ms.slot_pos_host.ptr as *mut i32, m) };
            let slot_kv_h = unsafe { std::slice::from_raw_parts_mut(ms.slot_kv_base_host.ptr as *mut i32, m) };
            let tok_h = unsafe { std::slice::from_raw_parts_mut(self.tok_host_buf.ptr as *mut i32, m) };
            let ple_slice = unsafe { std::slice::from_raw_parts_mut(self.ple_host_buf.ptr as *mut f32, m * self.hp.n_embd) };
            for i in 0..m {
                let sl = slots[i];
                assert!(sl < ms.max_slots);
                if ms.slot_pos[sl] + 1 > ms.slot_ctx_cap {
                    bail!("slot {} reached slot_ctx_cap {}", sl, ms.slot_ctx_cap);
                }
                slot_ids_h[i] = sl as i32;
                slot_pos_h[i] = ms.slot_pos[sl] as i32;
                slot_kv_h[i] = (sl * ms.slot_ctx_cap) as i32;
                tok_h[i] = tokens[i];
                let bs = ms.slot_history[sl].len();
                ms.slot_history[sl].push(tokens[i]);
                if self.hp.ple_layer.is_some() {
                    ple::gather_ple_embeddings(
                        self.model,
                        &self.hp,
                        &ms.slot_history[sl],
                        bs,
                        &mut ple_slice[i * self.hp.n_embd..(i + 1) * self.hp.n_embd],
                    )?;
                }
            }
        }

        // Lazy symmetric TP=2 CUDA Graph capture for M=1..=8 multi-slot steps!
        // Note: wait until after at least 1 eager run (or use_graphs) — g_attn_part_m is already
        // allocated by prefill_slot before forward_batched_slots is ever called.
        if self.use_graphs && self.multi_slot.as_ref().unwrap().ranks[0].graphs[m].is_null() {
            self.capture_slot_graph_m(m, logits_ptrs);
        }

        if self.use_graphs && !self.multi_slot.as_ref().unwrap().ranks[0].graphs[m].is_null() {
            let ms = self.multi_slot.as_ref().unwrap();
            let topk_bytes = m * TOPK_CANDIDATES * 4;
            unsafe {
                for rank in 0..2 {
                    cuda_check(fc_set_device(self.weights.devs[rank]), "ms gdev");
                    let s = &self.ranks[rank];
                    cuda_check(fc_graph_launch(ms.ranks[rank].graphs[m], s.stream), "ms glaunch");
                    if any_topk {
                        cuda_check(fc_topk_candidates_batch_f32(
                            logits_ptrs[rank], s.topk_vals_dev.as_f32_mut(), s.topk_ids_dev.as_i32_mut(),
                            m_i, v_half, s.stream,
                        ), "ms gtopk");
                        cuda_check(fc_memcpy_d2h_async(s.topk_vals_host.ptr, s.topk_vals_dev.ptr, topk_bytes, s.stream), "ms gtopk v");
                        cuda_check(fc_memcpy_d2h_async(s.topk_ids_host.ptr, s.topk_ids_dev.ptr, topk_bytes, s.stream), "ms gtopk i");
                    }
                }
                for rank in 0..2 {
                    cuda_check(fc_set_device(self.weights.devs[rank]), "ms gsync dev");
                    cuda_check(fc_stream_sync(self.ranks[rank].stream), "ms gsync");
                }
            }
            {
                let ms = self.multi_slot.as_mut().unwrap();
                for i in 0..m {
                    let sl = slots[i];
                    ms.slot_pos[sl] += 1;
                    if sl == 0 {
                        self.pos = ms.slot_pos[0];
                        self.history_tokens.push(tokens[i]);
                    }
                }
            }
            let bests = self.merge_argmax_host(m);
            let topk_all = if any_topk { Some(self.merge_rank_topk(m)) } else { None };
            let mut results = Vec::with_capacity(m);
            for i in 0..m {
                let tk = if need_topk[i] {
                    let (ref vals, ref ids) = topk_all.as_ref().unwrap();
                    let off = i * TOPK_CANDIDATES;
                    Some((vals[off..off + TOPK_CANDIDATES].to_vec(), ids[off..off + TOPK_CANDIDATES].to_vec()))
                } else {
                    None
                };
                results.push((bests[i], tk));
            }
            return Ok(results);
        }

        let ms = self.multi_slot.as_ref().unwrap();
        unsafe {
            for rank in 0..2 {
                cuda_check(fc_set_device(self.weights.devs[rank]), "ms step dev");
                let s = &self.ranks[rank];
                let rb = &ms.ranks[rank];
                cuda_check(fc_tp_inc_epoch(&self.comm, rank as c_int, s.stream), "ms step ep");
                cuda_check(fc_memcpy_h2d_async(s.tok_ids.ptr, self.tok_host_buf.ptr, m * 4, s.stream), "ms step tok");
                cuda_check(fc_memcpy_h2d_async(rb.d_slot_ids.ptr, ms.slot_ids_host.ptr, m * 4, s.stream), "ms step sids");
                cuda_check(fc_memcpy_h2d_async(rb.d_slot_pos.ptr, ms.slot_pos_host.ptr, m * 4, s.stream), "ms step spos");
                cuda_check(fc_memcpy_h2d_async(rb.d_slot_kv_base.ptr, ms.slot_kv_base_host.ptr, m * 4, s.stream), "ms step skvb");
                if self.hp.ple_layer.is_some() {
                    cuda_check(fc_memcpy_h2d_async(s.ple_emb.ptr, self.ple_host_buf.ptr, m * self.hp.n_embd * 4, s.stream), "ms step ple");
                }
                cuda_check(fc_embed_lookup_hc(
                    self.weights.tok_embd[rank].ptr(), self.weights.tok_embd[rank].dt(),
                    s.tok_ids.as_i32(), s.res_hc.as_f32_mut(), m_i, embd, hc, s.stream,
                ), "ms step emb");
            }
        }

        for il in 0..self.hp.n_layer {
            let skip_in = il > 0 && self.hp.ple_layer != Some(il);
            for rank in 0..2 {
                cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "ms lmix dev");
                let s = &self.ranks[rank];
                Self::run_layer_mixer_slots(
                    s, &self.hp, &self.hp_loc,
                    &self.weights.layers[rank][il], &self.layer_states[rank][il],
                    &ms.ranks[rank], il, m_i, skip_in,
                );
                unsafe {
                    cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                        s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                        self.weights.layers[rank][il].hc_ffn_norm.f32_ptr(), s.xn.as_f32_mut(), s.qx_xn.ptr,
                        std::ptr::null_mut(), 0, 0,
                        rank as c_int, (2 * il) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                    ), "ms far mix");
                }
            }
            let next_ws: [*const f32; 2] = if il + 1 < self.hp.n_layer && self.hp.ple_layer != Some(il + 1) {
                [self.weights.layers[0][il + 1].hc_attn_norm.f32_ptr(), self.weights.layers[1][il + 1].hc_attn_norm.f32_ptr()]
            } else {
                [std::ptr::null(), std::ptr::null()]
            };
            for rank in 0..2 {
                cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "ms lmoe dev");
                let s = &self.ranks[rank];
                Self::run_layer_moe(s, &self.hp, &self.hp_loc, &self.weights.layers[rank][il], m_i, true);
                unsafe {
                    cuda_check(fc_tp_allreduce_hc_combine_norm_f16(
                        s.block_out.as_f32(), s.res_hc.as_f32_mut(), s.inject.as_f32(),
                        next_ws[rank], s.xn.as_f32_mut(), s.qx_xn.ptr,
                        std::ptr::null_mut(), 0, 0,
                        rank as c_int, (2 * il + 1) as c_int, m_i, embd, hc, self.hp.rms_eps, bf16_w, &self.comm, s.stream,
                    ), "ms far moe");
                }
            }
        }

        // Batched output head + argmax (+ optional batched topk) across all M active slots
        let topk_bytes = m * TOPK_CANDIDATES * 4;
        for rank in 0..2 {
            cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "ms out dev");
            let s = &self.ranks[rank];
            Self::run_hc_mix(
                s, &self.hp,
                &self.weights.output_hc_norm[rank], &self.weights.output_hc_down[rank], None, &self.weights.output_hc_up[rank],
                false, s.res_hc.as_f32(), m_i, false,
            );
            let out_w = if rank == 0 { &self.weights.output_r0_full } else { &self.weights.output_r1_half };
            let id_off = (rank * self.weights.vocab_split) as c_int;
            unsafe {
                cuda_check(fc_gemv(out_w.ptr(), out_w.dt(), s.cur.as_f32(), logits_ptrs[rank], m_i, v_half, embd, s.stream), "ms lm_head");
                cuda_check(fc_argmax_val_batch_f32(logits_ptrs[rank], s.argmax_val.as_f32_mut(), s.argmax_idx.as_i32_mut(), m_i, v_half, id_off, s.stream), "ms argmax");
                cuda_check(fc_memcpy_d2h_async(s.argmax_val_host.ptr, s.argmax_val.ptr, m * 4, s.stream), "ms d2h v");
                cuda_check(fc_memcpy_d2h_async(s.argmax_idx_host.ptr, s.argmax_idx.ptr, m * 4, s.stream), "ms d2h i");
                if any_topk {
                    cuda_check(fc_topk_candidates_batch_f32(
                        logits_ptrs[rank], s.topk_vals_dev.as_f32_mut(), s.topk_ids_dev.as_i32_mut(),
                        m_i, v_half, s.stream,
                    ), "ms topk");
                    cuda_check(fc_memcpy_d2h_async(s.topk_vals_host.ptr, s.topk_vals_dev.ptr, topk_bytes, s.stream), "ms topk v");
                    cuda_check(fc_memcpy_d2h_async(s.topk_ids_host.ptr, s.topk_ids_dev.ptr, topk_bytes, s.stream), "ms topk i");
                }
            }
        }
        for rank in 0..2 {
            cuda_check(unsafe { fc_set_device(self.weights.devs[rank]) }, "ms out sync dev");
            cuda_check(unsafe { fc_stream_sync(self.ranks[rank].stream) }, "ms out sync");
        }

        // Advance slot positions (and keep Slot 0 mirrored with self.pos/self.history_tokens)
        {
            let ms = self.multi_slot.as_mut().unwrap();
            for i in 0..m {
                let sl = slots[i];
                ms.slot_pos[sl] += 1;
                if sl == 0 {
                    self.pos = ms.slot_pos[0];
                    self.history_tokens.push(tokens[i]);
                }
            }
        }

        let bests = self.merge_argmax_host(m);
        let topk_all = if any_topk { Some(self.merge_rank_topk(m)) } else { None };
        let mut results = Vec::with_capacity(m);
        for i in 0..m {
            let tk = if need_topk[i] {
                let (ref vals, ref ids) = topk_all.as_ref().unwrap();
                let off = i * TOPK_CANDIDATES;
                Some((vals[off..off + TOPK_CANDIDATES].to_vec(), ids[off..off + TOPK_CANDIDATES].to_vec()))
            } else {
                None
            };
            results.push((bests[i], tk));
        }
        Ok(results)
    }

}


pub enum VerifyOutput {
    Greedy(Vec<i32>),
    Candidates(Vec<f32>, Vec<i32>),
}

/// Unified runtime engine wrapper dispatching either Pipeline (`--tp 1`) or True Tensor Parallel (`--tp 2`).
pub enum RunEngine<'a> {
    Pipeline(Qwen4Engine<'a>),
    Tp2(Tp2Engine<'a>),
}

impl<'a> RunEngine<'a> {
    pub fn verify_draft(&mut self, block: &[i32], tree: Option<&DraftTree>, topk: bool) -> Result<VerifyOutput> {
        assert!((2..=8).contains(&block.len()));
        match self {
            Self::Tp2(e) => {
                let tokens = match tree {
                    Some(t) => {
                        assert!(t.len == block.len() && t.len >= 4 && !t.is_chain());
                        &t.tokens[..t.len]
                    }
                    None => block,
                };
                let ids = e.forward_dflash_inner(tokens, true, true, true, tree, topk)?;
                if topk {
                    let (v, i) = e.merge_rank_topk(tokens.len());
                    Ok(VerifyOutput::Candidates(v, i))
                } else {
                    Ok(VerifyOutput::Greedy(ids))
                }
            }
            Self::Pipeline(e) => {
                assert!(tree.is_none());
                let ids = e.forward_dflash_step(block, true, true)?;
                if topk {
                    let (v, i) = e.extract_verify_topk(block.len());
                    Ok(VerifyOutput::Candidates(v, i))
                } else {
                    Ok(VerifyOutput::Greedy(ids))
                }
            }
        }
    }

    pub fn has_live_kv(&self, st: &EnginePrefixState) -> bool {
        match self {
            Self::Pipeline(e) => e.live_kv.can_reuse(&st.attn_kv),
            Self::Tp2(e) => e.live_kv.can_reuse(&st.attn_kv),
        }
    }

    /// The rank-0 embedding tensor already lives on the same GPU as DFlash.
    /// The pipeline drafter runs on the other GPU and needs its own upload.
    pub fn draft_embedding(&self, model: &ModelSource) -> Result<Rc<GpuTensor>> {
        match self {
            Self::Tp2(e) => Ok(e.weights.tok_embd[0].clone()),
            Self::Pipeline(_) => {
                let (dtype, bytes) = model.token_embd_bytes()?;
                Ok(Rc::new(GpuTensor::from_bytes(self.stage1_dev(), dtype, bytes)))
            }
        }
    }

    pub fn hp(&self) -> &Qwen4HParams {
        match self { Self::Pipeline(e) => &e.hp, Self::Tp2(e) => &e.hp }
    }
    pub fn pos(&self) -> usize {
        match self { Self::Pipeline(e) => e.pos, Self::Tp2(e) => e.pos }
    }
    pub fn max_ctx(&self) -> usize {
        match self { Self::Pipeline(e) => e.max_ctx, Self::Tp2(e) => e.max_ctx }
    }
    pub fn max_batch(&self) -> usize {
        match self { Self::Pipeline(e) => e.max_batch(), Self::Tp2(e) => e.max_batch() }
    }
    pub fn kv_q8(&self) -> bool {
        match self { Self::Pipeline(e) => e.kv_q8, Self::Tp2(e) => e.kv_q8() }
    }
    pub fn is_tp2(&self) -> bool {
        matches!(self, Self::Tp2(_))
    }
    pub fn is_tp2_nvfp4(&self) -> bool {
        match self { Self::Pipeline(_) => false, Self::Tp2(e) => e.model.is_basalt() }
    }
    pub fn history_tokens(&self) -> &[i32] {
        match self { Self::Pipeline(e) => &e.history_tokens, Self::Tp2(e) => e.history_tokens() }
    }
    pub fn stage1_dev(&self) -> c_int {
        match self { Self::Pipeline(e) => e.weights.stage1_dev, Self::Tp2(e) => e.stage1_dev() }
    }
    pub fn stage1_stream(&self) -> *mut c_void {
        match self { Self::Pipeline(e) => e.stage1_stream(), Self::Tp2(e) => e.stage1_stream() }
    }
    pub fn lm_head_info(&self) -> (*const c_void, c_int) {
        match self { Self::Pipeline(e) => e.lm_head_info(), Self::Tp2(e) => e.lm_head_info() }
    }
    pub fn target_features_ptr(&self) -> *const f32 {
        match self { Self::Pipeline(e) => e.target_features_ptr(), Self::Tp2(e) => e.target_features_ptr() }
    }
    pub fn reset(&mut self) {
        match self { Self::Pipeline(e) => e.reset(), Self::Tp2(e) => e.reset() }
    }
    pub fn enable_dflash_verify(&mut self, tap_layers: Vec<usize>) {
        match self { Self::Pipeline(e) => e.enable_dflash_verify(tap_layers), Self::Tp2(e) => e.enable_dflash_verify(tap_layers) }
    }
    pub fn forward(&mut self, tokens: &[i32], return_logits: bool) -> Result<(i32, Option<Vec<f32>>)> {
        match self { Self::Pipeline(e) => e.forward(tokens, return_logits), Self::Tp2(e) => e.forward(tokens, return_logits) }
    }
    pub fn forward_prefill_only(&mut self, tokens: &[i32]) -> Result<()> {
        match self { Self::Pipeline(e) => e.forward_prefill_only(tokens), Self::Tp2(e) => e.forward_prefill_only(tokens) }
    }
    pub fn prefill(&mut self, tokens: &[i32], return_logits: bool) -> Result<(i32, Option<Vec<f32>>)> {
        match self { Self::Pipeline(e) => e.prefill(tokens, return_logits), Self::Tp2(e) => e.prefill(tokens, return_logits) }
    }
    pub fn forward_dflash_prefill_only(&mut self, tokens: &[i32]) -> Result<()> {
        match self { Self::Pipeline(e) => e.forward_dflash_prefill_only(tokens), Self::Tp2(e) => e.forward_dflash_prefill_only(tokens) }
    }
    pub fn forward_dflash_step(&mut self, tokens: &[i32], snapshot_for_rollback: bool, all_logits_argmax: bool) -> Result<Vec<i32>> {
        match self {
            Self::Pipeline(e) => e.forward_dflash_step(tokens, snapshot_for_rollback, all_logits_argmax),
            Self::Tp2(e) => e.forward_dflash_step(tokens, snapshot_for_rollback, all_logits_argmax),
        }
    }
    pub fn rollback_verify(&mut self, block_len: usize, n_commit: usize) {
        match self { Self::Pipeline(e) => e.rollback_verify(block_len, n_commit), Self::Tp2(e) => e.rollback_verify(block_len, n_commit) }
    }
    pub fn extract_prefill_topk(&self) -> (Vec<f32>, Vec<i32>) {
        match self { Self::Pipeline(e) => e.extract_prefill_topk(), Self::Tp2(e) => e.extract_prefill_topk() }
    }
    pub fn extract_verify_topk(&self, m: usize) -> (Vec<f32>, Vec<i32>) {
        match self { Self::Pipeline(e) => e.extract_verify_topk(m), Self::Tp2(e) => e.extract_verify_topk(m) }
    }
    pub fn read_prefill_logits(&self) -> Vec<f32> {
        match self { Self::Pipeline(e) => e.read_prefill_logits(), Self::Tp2(e) => e.read_prefill_logits() }
    }
    pub fn read_verify_logits_row(&self, row: usize) -> Vec<f32> {
        match self { Self::Pipeline(e) => e.read_verify_logits_row(row), Self::Tp2(e) => e.read_verify_logits_row(row) }
    }
    pub fn estimated_snapshot_bytes(&self) -> usize {
        match self { Self::Pipeline(e) => e.estimated_snapshot_bytes(), Self::Tp2(e) => e.estimated_snapshot_bytes() }
    }
    pub fn snapshot_prefix(&mut self) -> EnginePrefixState {
        match self { Self::Pipeline(e) => e.snapshot_prefix(), Self::Tp2(e) => e.snapshot_prefix() }
    }
    pub fn restore_prefix(&mut self, st: &EnginePrefixState, restore_kv: bool) {
        match self { Self::Pipeline(e) => e.restore_prefix(st, restore_kv), Self::Tp2(e) => e.restore_prefix(st, restore_kv) }
    }
    pub fn max_slots(&self) -> usize {
        match self { Self::Pipeline(_) => 1, Self::Tp2(e) => e.max_slots() }
    }
    pub fn slot_ctx_cap(&self) -> usize {
        match self { Self::Pipeline(e) => e.max_ctx, Self::Tp2(e) => e.slot_ctx_cap() }
    }
    pub fn slot_pos(&self, slot: usize) -> usize {
        match self { Self::Pipeline(e) => e.pos, Self::Tp2(e) => e.slot_pos(slot) }
    }
    pub fn sync_slot0_from_single(&mut self) {
        if let Self::Tp2(e) = self { e.sync_slot0_from_single(); }
    }
    pub fn reset_slot(&mut self, slot: usize) {
        match self { Self::Pipeline(e) => e.reset(), Self::Tp2(e) => e.reset_slot(slot) }
    }
    pub fn prefill_slot(&mut self, slot: usize, tokens: &[i32], need_topk: bool) -> Result<(i32, Option<(Vec<f32>, Vec<i32>)>)> {
        match self {
            Self::Pipeline(_) => bail!("multi-slot prefill requires --tp 2"),
            Self::Tp2(e) => e.prefill_slot(slot, tokens, need_topk),
        }
    }
    pub fn forward_batched_slots(&mut self, slots: &[usize], tokens: &[i32], need_topk: &[bool]) -> Result<Vec<(i32, Option<(Vec<f32>, Vec<i32>)>)>> {
        match self {
            Self::Pipeline(_) => bail!("multi-slot forward requires --tp 2"),
            Self::Tp2(e) => e.forward_batched_slots(slots, tokens, need_topk),
        }
    }
    pub fn read_batched_logits_row(&self, row: usize) -> Vec<f32> {
        match self {
            Self::Pipeline(_) => panic!("multi-slot logits require --tp 2"),
            Self::Tp2(e) => e.read_batched_logits_row(row),
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "needs two idle GPUs and FERRENCE_TEST_MODEL"]
fn rollback_layers_match_separate_kernels() {
    use std::path::Path;
    let path = std::env::var("FERRENCE_TEST_MODEL").unwrap();
    let model = ModelSource::open(Path::new(&path), None).unwrap();
    let hp = model.hparams().unwrap();
    let mut tp = Tp2Engine::new(&model, hp, 8192, 256, true, true, true, true, 1).unwrap();
    tp.enable_dflash_verify(vec![20, 24, 28, 32, 36]);
    let prefix: Vec<_> = (0..126).map(|i| (i * 991 + 333) % 25000).collect();
    let block = [122, 382, 8888, 105, 202, 5678, 901, 5];

    // Swapping out both tables and graphs selects the original layer loop.
    // Restore them before dropping the engine so graph destruction stays local.
    let mut tables = [None, None];
    let mut graphs = [[std::ptr::null_mut(); 8]; 2];
    for n in 1..=8 {
        let mut run = |batched: bool| {
            tp.reset();
            tp.forward_dflash_prefill_only(&prefix).unwrap();
            tp.forward_dflash_step(&block, true, true).unwrap();
            assert_eq!(
                tp.verify.as_ref().unwrap().ranks[0].replay_layers.is_some(),
                batched
            );
            tp.rollback_verify(8, n);
            let snap = tp.snapshot_prefix();
            for (r, vr) in tp.verify.as_mut().unwrap().ranks.iter_mut().enumerate() {
                std::mem::swap(&mut tables[r], &mut vr.replay_layers);
                std::mem::swap(&mut graphs[r], &mut vr.rollback_graphs);
            }
            snap
        };
        let a = run(true);
        let b = run(false);
        assert_eq!(a.tokens, b.tokens);
        assert!(a.ple_conv == b.ple_conv, "PLE after {n} rows");
        assert!(a.gdn_convs == b.gdn_convs, "convolutions after {n} rows");
        assert!(a.gdn_pool_s0 == b.gdn_pool_s0, "rank 0 after {n} rows");
        assert!(a.gdn_pool_s1 == b.gdn_pool_s1, "rank 1 after {n} rows");
    }
}

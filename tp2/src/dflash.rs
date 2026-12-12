use crate::ffi::*;
use crate::weights::GpuTensor;
use std::rc::Rc;
use crate::basalt_file::{BasaltModel, ModelSource};
use half::bf16;

/// Repack contiguous GGUF Q8_0 [N, K] (34 bytes per 32 elems) into 16B-aligned split-scale Q8_0_SOA:
/// per row: [int8 qs[K], f16 d[K/32], pad to 16B]. 100.000% bit-identical quantization!
fn repack_q8_0_to_soa(raw: &[u8], n_rows: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % 32, 0);
    let nb = k / 32;
    let src_rb = nb * 34;
    assert_eq!(raw.len(), n_rows * src_rb, "Q8_0 byte size mismatch for [{n_rows}, {k}]");
    let d_bytes_padded = ((nb * 2) + 15) & !15;
    let dst_rb = k + d_bytes_padded;
    let mut out = vec![0u8; n_rows * dst_rb];
    for r in 0..n_rows {
        let srow = &raw[r * src_rb..(r + 1) * src_rb];
        let drow = &mut out[r * dst_rb..(r + 1) * dst_rb];
        for b in 0..nb {
            let sblk = &srow[b * 34..(b + 1) * 34];
            drow[k + b * 2..k + b * 2 + 2].copy_from_slice(&sblk[0..2]);
            drow[b * 32..(b + 1) * 32].copy_from_slice(&sblk[2..34]);
        }
    }
    out
}

fn bf16_bytes_to_f32_bytes(raw: &[u8]) -> Vec<u8> {
    let n = raw.len() / 2;
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
        let f = bf16::from_bits(bits).to_f32();
        out[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    out
}

use std::collections::{HashMap, HashSet};

pub const DF_DRAFT_OUT_WORDS: usize = 34; // 2 (id, conf) + 16 (q_ids) + 16 (q_probs) per draft step

// These dimensions are baked into the GPU selector and host output buffers.
// A longer-block checkpoint cannot be supported by resizing just one buffer.
fn check_selector(
    block: usize, candidates: usize, rank: usize, draft_vocab: usize, max_batch: usize,
) -> Result<()> {
    anyhow::ensure!(
        (block, candidates, rank) == (8, 16, 256),
        "DFlash2 requires block_size=8, selector_top_k=16 and selector_rank=256, got {block}/{candidates}/{rank}"
    );
    anyhow::ensure!(draft_vocab == 0 || draft_vocab >= candidates,
        "--draft-vocab must be 0 (full vocabulary) or at least {candidates}");
    anyhow::ensure!(max_batch >= block, "--max-batch must be at least {block} with DFlash2");
    Ok(())
}

fn check_taps(taps: &[usize], layers: usize) -> Result<()> {
    anyhow::ensure!(taps.len() == 5 && taps.iter().enumerate()
        .all(|(i, t)| *t < layers && !taps[..i].contains(t)),
        "expected five distinct DFlash2 target taps below layer {layers}, got {taps:?}");
    Ok(())
}

#[cfg(test)]
mod selector_tests {
    use super::{check_selector, check_taps, choose_verify_m_sampled};

    #[test]
    fn taps_fit_projection_and_each_feature_is_written_once() {
        assert!(check_taps(&[20, 24, 28, 32, 36], 40).is_ok());
        assert!(check_taps(&[20, 24, 28, 32, 40], 40).is_err());
        assert!(check_taps(&[20, 24, 28, 32, 20], 40).is_err());
        assert!(check_taps(&[20, 24, 28, 32, 36, 38], 40).is_err());
    }

    #[test]
    fn sampled_stop_ignores_the_tail_on_both_backends() {
        for tp2 in [false, true] {
            let mut scores = [1.; 7];
            scores[1] = 0.001;
            assert_eq!(choose_verify_m_sampled("auto", 1.15, &scores, 8, tp2, true), 2);
            scores[2..].fill(0.);
            assert_eq!(choose_verify_m_sampled("auto", 1.15, &scores, 8, tp2, true), 2);
            assert_eq!(choose_verify_m_sampled("6", 1.15, &scores, 8, tp2, true), 6);
        }
    }

    #[test]
    fn rejects_unsupported_shapes_before_using_the_cuda_selector() {
        assert!(check_selector(8, 16, 256, 98304, 512).is_ok());
        assert!(check_selector(8, 16, 256, 0, 8).is_ok());
        for (block, k, rank, vocab, batch) in [
            (16, 32, 256, 98304, 512),
            (8, 32, 256, 98304, 512),
            (8, 16, 128, 98304, 512),
            (8, 16, 256, 8, 512),
            (8, 16, 256, 0, 4),
        ] {
            assert!(check_selector(block, k, rank, vocab, batch).is_err());
        }
    }
}

pub struct DraftBlock {
    pub ids: [i32; 7],
    pub confs: [f32; 7],
    pub q_ids: [[i32; 16]; 7],
    pub q_probs: [[f32; 16]; 7],
    pub sampled: bool,
}

struct ShortlistCtx {
    base_len: usize,
    ctx_rows: usize,
    row_bytes: usize,
    base_set: HashSet<i32>,
    ctx_ring: Vec<i32>,
    ctx_map: HashMap<i32, usize>,
    ctx_cursor: usize,
    d_upd_slots: DevBuf,
    d_upd_ids: DevBuf,
    h_upd_slots: PinnedHostBuf,
    h_upd_ids: PinnedHostBuf,
}

/// Build a compact remapped draft shortlist [draft_vocab] using:
/// 1) Critical special tokens (code fences, chat/thinking/tool specials)
/// 2) Basalt's frequency-ranked `mtp/draft_vocab` list (up to 106,056 high-frequency tokens!)
/// 3) `ctx_rows` (up to 4,096) dynamic prompt context rows updated in-place on GPU via `note_prompt()`
/// Every slot in `0..draft_vocab` holds a strictly unique token ID (zero duplicates in top-16!).
fn build_basalt_shortlist(
    b: &BasaltModel,
    dev: c_int,
    n_vocab: usize,
    draft_vocab: usize,
) -> Result<(Option<DevBuf>, c_int, Option<DevBuf>, Option<ShortlistCtx>)> {
    if draft_vocab == 0 || draft_vocab >= n_vocab || b.head_i8.is_none() {
        return Ok((None, 0, None, None));
    }
    let ctx_rows = if draft_vocab >= 16384 {
        4096usize.min(draft_vocab / 4)
    } else {
        (draft_vocab / 8).max(64).min(draft_vocab / 2)
    };
    let base_cap = draft_vocab - ctx_rows;

    let mut ids: Vec<i32> = Vec::with_capacity(draft_vocab);
    let mut seen: HashSet<i32> = HashSet::with_capacity(draft_vocab * 2);
    let push_unique = |id: i32, ids: &mut Vec<i32>, seen: &mut HashSet<i32>, cap: usize| {
        if ids.len() < cap && id >= 0 && (id as usize) < n_vocab && seen.insert(id) {
            ids.push(id);
        }
    };

    // 1. Critical special tokens (code fences, chat, think, tool tags)
    for &sp in &[
        71093i32, // ```
        248044,   // <|endoftext|>
        248045,   // <|im_start|>
        248046,   // <|im_end|>
        248058,   // <tool_call>
        248059,   // </tool_call>
        248068,   // <think>
        248069,   // </think>
        248077,   // mask
    ] {
        push_unique(sp, &mut ids, &mut seen, base_cap);
    }

    // 2. Basalt's curated `mtp/draft_vocab` list (106,056 high-frequency tokens across text + code!)
    if let Some(mtp_ids) = b.mtp_draft_vocab_ids() {
        for id in mtp_ids {
            if ids.len() >= base_cap { break; }
            push_unique(id as i32, &mut ids, &mut seen, base_cap);
        }
    }

    // 3. Fill any remaining base slots with lowest unseen IDs
    let mut fill = 0i32;
    while ids.len() < base_cap && (fill as usize) < n_vocab {
        push_unique(fill, &mut ids, &mut seen, base_cap);
        fill += 1;
    }
    let base_len = ids.len();
    let base_set = seen.clone();

    // 4. Initialize the `ctx_rows` dynamic context slots with unique remaining real token IDs
    let mut ctx_ring = Vec::with_capacity(ctx_rows);
    let mut ctx_map = HashMap::with_capacity(ctx_rows * 2);
    while ids.len() < draft_vocab && (fill as usize) < n_vocab {
        if seen.insert(fill) {
            let slot = ctx_ring.len();
            ctx_ring.push(fill);
            ctx_map.insert(fill, slot);
            ids.push(fill);
        }
        fill += 1;
    }
    let actual_ctx_rows = ctx_ring.len();

    let packed = b.pack_head_i8_ids(&ids)?;
    let row_bytes = packed.len() / ids.len();
    let head_buf = DevBuf::upload(dev, &packed);
    let remap_bytes = unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4) };
    let remap_buf = DevBuf::upload(dev, remap_bytes);
    let ctx = if actual_ctx_rows > 0 {
        Some(ShortlistCtx {
            base_len,
            ctx_rows: actual_ctx_rows,
            row_bytes,
            base_set,
            ctx_ring,
            ctx_map,
            ctx_cursor: 0,
            d_upd_slots: DevBuf::alloc(dev, actual_ctx_rows * 4),
            d_upd_ids: DevBuf::alloc(dev, actual_ctx_rows * 4),
            h_upd_slots: PinnedHostBuf::alloc(actual_ctx_rows * 4),
            h_upd_ids: PinnedHostBuf::alloc(actual_ctx_rows * 4),
        })
    } else {
        None
    };
    Ok((Some(head_buf), GgmlType::RowI8 as c_int, Some(remap_buf), ctx))
}

use crate::gguf::{GgmlType, GgufModel};
use anyhow::{anyhow, Result};
use std::os::raw::{c_int, c_void};
use std::path::Path;
use std::time::Instant;

struct DfTensor {
    buf: DevBuf,
    dtype: GgmlType,
}
impl DfTensor {
    fn load(g: &GgufModel, name: &str, dev: c_int) -> Result<Self> {
        let (info, slice) = g.tensor_bytes(name)?;
        Ok(Self { buf: DevBuf::upload(dev, slice), dtype: info.dtype })
    }
    fn load_mat(g: &GgufModel, name: &str, dev: c_int) -> Result<Self> {
        let (info, slice) = g.tensor_bytes(name)?;
        // HIP GEMV consumes interleaved GGUF blocks, not the CUDA SoA layout.
        if cfg!(ferrence_cuda) && info.dtype == GgmlType::Q8_0 && info.dims.len() == 2 && (info.dims[0] as usize) % 32 == 0 {
            let k = info.dims[0] as usize;
            let n = info.dims[1] as usize;
            let soa = repack_q8_0_to_soa(slice, n, k);
            return Ok(Self { buf: DevBuf::upload(dev, &soa), dtype: GgmlType::Q8_0Soa });
        }
        Ok(Self { buf: DevBuf::upload(dev, slice), dtype: info.dtype })
    }
    fn load_basalt(sec: &[u8], tmap: &serde_json::Map<String, serde_json::Value>, name: &str, dev: c_int, as_f32: bool, repack_mat: bool) -> Result<Self> {
        let rec = tmap.get(name).ok_or_else(|| anyhow!("missing dflash2 tensor {name}"))?;
        let off = rec["offset"].as_u64().ok_or_else(|| anyhow!("{name} offset"))? as usize;
        let bytes = rec["bytes"].as_u64().ok_or_else(|| anyhow!("{name} bytes"))? as usize;
        let ty = rec["type"].as_str().ok_or_else(|| anyhow!("{name} type"))?;
        let raw = &sec[off..off + bytes];
        if as_f32 {
            if ty == "BF16" {
                let f32b = bf16_bytes_to_f32_bytes(raw);
                return Ok(Self { buf: DevBuf::upload(dev, &f32b), dtype: GgmlType::F32 });
            } else if ty == "F32" {
                return Ok(Self { buf: DevBuf::upload(dev, raw), dtype: GgmlType::F32 });
            }
        }
        if ty == "Q8_0" {
            if cfg!(ferrence_cuda) && repack_mat {
                let shape = rec["shape"].as_array().ok_or_else(|| anyhow!("{name} shape"))?;
                let n = shape[0].as_u64().unwrap() as usize;
                let k = shape[1].as_u64().unwrap() as usize;
                if k % 32 == 0 {
                    let soa = repack_q8_0_to_soa(raw, n, k);
                    return Ok(Self { buf: DevBuf::upload(dev, &soa), dtype: GgmlType::Q8_0Soa });
                }
            }
            return Ok(Self { buf: DevBuf::upload(dev, raw), dtype: GgmlType::Q8_0 });
        } else if ty == "BF16" {
            return Ok(Self { buf: DevBuf::upload(dev, raw), dtype: GgmlType::Bf16 });
        } else if ty == "F32" {
            return Ok(Self { buf: DevBuf::upload(dev, raw), dtype: GgmlType::F32 });
        }
        anyhow::bail!("unsupported dflash2 basalt tensor type {ty} for {name}");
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
    token_embedding: Rc<GpuTensor>,
    shortlist_head: Option<DevBuf>,
    shortlist_dt: c_int,
    vocab_remap: Option<DevBuf>,
    shortlist_ctx: Option<ShortlistCtx>,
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
    tree_bufs: Option<(DevBuf, PinnedHostBuf)>,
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
    qx_tmp: DevBuf,       // Q8_1 for draft + injection of <16 rows. Larger calls use GEMM.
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
}

impl DFlash2Drafter {
    fn load(
        dflash_path: &Path,
        target_model: &ModelSource,
        token_embedding: Rc<GpuTensor>,
        max_ctx: usize,
        max_batch: usize,
        n_vocab: usize,
        draft_vocab: usize,
    ) -> Result<Self> {
        let dev = token_embedding.buf.dev;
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
        let conv_kern = g.kv_u32("dflash.conv_kernel_size")? as usize;
        let conv_group = g.kv_u32("dflash.conv_group_size")? as usize;
        let sel_rank = g.kv_u32("dflash.selector_rank")? as usize;
        let sel_top_k = g.kv_u32("dflash.selector_top_k")? as usize;
        check_selector(block_size, sel_top_k, sel_rank, draft_vocab, max_batch)?;
        anyhow::ensure!(conv_group != 0 && embd % conv_group == 0, "invalid DFlash2 convolution groups");
        let (prev, _) = g.tensor_bytes("selector_predecessor.weight")?;
        let (next, _) = g.tensor_bytes("selector_successor.weight")?;
        anyhow::ensure!(
            prev.dtype == next.dtype && matches!(prev.dtype, GgmlType::Q8_0 | GgmlType::Bf16)
                && prev.dims == [sel_rank, n_vocab] && next.dims == prev.dims,
            "DFlash2 requires two matching Q8_0 or BF16 selector tables of shape [{sel_rank}, {n_vocab}]"
        );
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

        let fc_w = DfTensor::load_mat(&g, "fc.weight", dev)?;
        let enc_norm = DfTensor::load(&g, "enc.output_norm.weight", dev)?;
        let output_norm = DfTensor::load(&g, "output_norm.weight", dev)?;
        let sel_hidden = DfTensor::load(&g, "selector_hidden.weight", dev)?;
        let sel_prev = DfTensor::load(&g, "selector_predecessor.weight", dev)?;
        let sel_next = DfTensor::load(&g, "selector_successor.weight", dev)?;

        let mut layers = Vec::with_capacity(n_layer);
        let kv_cap = max_ctx.min(swa_window.max(2048) + 64);
        let kv_bytes = kv_cap * n_kv * head_dim * 2;
        let max_batch = max_batch.min(kv_cap);
        for il in 0..n_layer {
            let p = format!("blk.{il}");
            layers.push(DfLayer {
                attn_norm: DfTensor::load(&g, &format!("{p}.attn_norm.weight"), dev)?,
                attn_conv_base: DfTensor::load(&g, &format!("{p}.attn_conv_base"), dev)?,
                attn_conv_proj: DfTensor::load_mat(&g, &format!("{p}.attn_conv_proj.weight"), dev)?,
                wq: DfTensor::load_mat(&g, &format!("{p}.attn_q.weight"), dev)?,
                wk: DfTensor::load_mat(&g, &format!("{p}.attn_k.weight"), dev)?,
                wv: DfTensor::load_mat(&g, &format!("{p}.attn_v.weight"), dev)?,
                wo: DfTensor::load_mat(&g, &format!("{p}.attn_output.weight"), dev)?,
                q_norm: DfTensor::load(&g, &format!("{p}.attn_q_norm.weight"), dev)?,
                k_norm: DfTensor::load(&g, &format!("{p}.attn_k_norm.weight"), dev)?,
                ffn_norm: DfTensor::load(&g, &format!("{p}.ffn_norm.weight"), dev)?,
                ffn_conv_base: DfTensor::load(&g, &format!("{p}.ffn_conv_base"), dev)?,
                ffn_conv_proj: DfTensor::load_mat(&g, &format!("{p}.ffn_conv_proj.weight"), dev)?,
                ffn_gate: DfTensor::load_mat(&g, &format!("{p}.ffn_gate.weight"), dev)?,
                ffn_up: DfTensor::load_mat(&g, &format!("{p}.ffn_up.weight"), dev)?,
                ffn_down: DfTensor::load_mat(&g, &format!("{p}.ffn_down.weight"), dev)?,
                k_cache: DevBuf::alloc_zero(dev, kv_bytes),
                v_cache: DevBuf::alloc_zero(dev, kv_bytes),
            });
        }

        let eff_dv = if draft_vocab > 0 && draft_vocab < n_vocab { draft_vocab } else { n_vocab };
        let (shortlist_head, shortlist_dt, vocab_remap, shortlist_ctx) = match target_model {
            ModelSource::Basalt(b) => build_basalt_shortlist(b, dev, n_vocab, eff_dv)?,
            ModelSource::Gguf(_) => (None, 0, None, None),
        };
        let f = |n: usize| DevBuf::alloc(dev, n * 4);
        let n_draft = block_size - 1;
        println!(
            "Loaded DFlash2 GGUF drafter on GPU {} in {:.2}s: {} layers, B={}, mask={}, taps={:?}, top_k={}, rank={}, dv={}{}",
            dev, t0.elapsed().as_secs_f64(), n_layer, block_size, mask_token_id, target_layers, sel_top_k, sel_rank, eff_dv,
            if vocab_remap.is_some() { " (remapped)" } else { "" }
        );

        Ok(Self {
            dev, target_layers, block_size, mask_token_id,
            n_layer, embd, n_ff, n_head, n_kv, head_dim, rope_base, rms_eps,
            conv_kern, conv_group, sel_rank, sel_top_k, swa_window, causal, max_ctx, kv_cap, n_vocab,
            draft_vocab: eff_dv,
            token_embedding, shortlist_head, shortlist_dt, vocab_remap, shortlist_ctx,
            fc_w, enc_norm, output_norm, sel_hidden, sel_prev, sel_next, layers,
            inp_g: f(max_batch * embd),
            inp_g_norm: f(max_batch * embd),
            inj_k: f(max_batch * n_kv * head_dim),
            inj_v: f(max_batch * n_kv * head_dim),
            blk_toks: f(block_size),
            blk_toks_host: PinnedHostBuf::alloc(block_size * 4),
            draft_out: f(n_draft * DF_DRAFT_OUT_WORDS),
            draft_out_host: PinnedHostBuf::alloc(n_draft * DF_DRAFT_OUT_WORDS * 4),
            tree_bufs: None,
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
            qx_tmp: DevBuf::alloc(dev, 15.max(block_size) * (n_ff.max(5 * embd) / 32) * 36),
            logits_7: f(n_draft * n_vocab),
            sel_gate: f(n_draft * sel_rank),
            part_ids: f(n_draft * 512),
            part_vals: f(n_draft * 512),
            cand_ids: f(n_draft * sel_top_k),
            cand_vals: f(n_draft * sel_top_k),
            d_meta: DevBuf::alloc_zero(dev, 7 * 4),
            meta_host: PinnedHostBuf::alloc(7 * 4),
            graph_draft: std::ptr::null_mut(),
            ctx_len: 0,
        })
    }


    pub fn load_auto(
        dflash_path: &Path,
        target_model: &ModelSource,
        token_embedding: Rc<GpuTensor>,
        max_ctx: usize,
        max_batch: usize,
        n_vocab: usize,
        draft_vocab: usize,
    ) -> Result<Self> {
        let path = dflash_path.to_string_lossy();
        let hp = target_model.hparams()?;
        let embedded = match target_model {
            ModelSource::Basalt(b) if b.has_dflash2() => Some(b),
            _ => None,
        };
        let df = match (path.as_ref(), embedded) {
            ("embedded" | "auto", Some(b)) => {
                Self::load_from_basalt(b, token_embedding, max_ctx, max_batch, n_vocab, draft_vocab)?
            }
            (p, _) if p.ends_with(".basalt") => {
                let b = BasaltModel::open(dflash_path)?;
                Self::load_from_basalt(&b, token_embedding, max_ctx, max_batch, n_vocab, draft_vocab)?
            }
            _ => Self::load(dflash_path, target_model, token_embedding, max_ctx, max_batch, n_vocab, draft_vocab)?,
        };
        anyhow::ensure!(df.embd == hp.n_embd && df.head_dim == 128
            && df.n_head * df.head_dim == df.embd && df.n_kv > 0 && df.n_head % df.n_kv == 0
            && df.n_ff > 0 && df.n_ff % 32 == 0 && df.n_layer > 0,
            "incompatible DFlash2 projection geometry");
        anyhow::ensure!((0..n_vocab as i32).contains(&df.mask_token_id), "DFlash2 mask outside target vocabulary");
        check_taps(&df.target_layers, hp.n_layer)?;
        Ok(df)
    }

    // The graph's fused convolution and attention write Q8_1 only. Eager
    // execution also materializes float buffers for non-Q8 GEMV fallbacks.
    pub fn can_capture(&self) -> bool {
        self.layers.iter().all(|l| {
            [&l.wq, &l.wk, &l.wv, &l.wo].iter().all(|w|
                matches!(w.dtype, GgmlType::Q8_0 | GgmlType::Q8_0Soa))
        })
    }

    fn load_from_basalt(
        b: &BasaltModel,
        token_embedding: Rc<GpuTensor>,
        max_ctx: usize,
        max_batch: usize,
        n_vocab: usize,
        draft_vocab: usize,
    ) -> Result<Self> {
        let dev = token_embedding.buf.dev;
        let t0 = Instant::now();
        let dfm = b.meta.get("dflash2").ok_or_else(|| anyhow!("missing meta.dflash2 in .basalt"))?;
        let tmap = dfm["tensors"].as_object().ok_or_else(|| anyhow!("meta.dflash2.tensors not object"))?;
        let sec = b.section_bytes("dflash2")?;

        let n_layer = dfm["layers"].as_u64().ok_or_else(|| anyhow!("dflash2.layers"))? as usize;
        let block_size = dfm["block"].as_u64().unwrap_or(8) as usize;
        let mask_token_id = dfm["mask_token_id"].as_u64().unwrap_or(248077) as i32;
        let n_ff = dfm["ff"].as_u64().unwrap_or(6144) as usize;
        let n_head = dfm["heads"].as_u64().unwrap_or(16) as usize;
        let n_kv = dfm["kv_heads"].as_u64().unwrap_or(2) as usize;
        let head_dim = dfm["head_dim"].as_u64().unwrap_or(128) as usize;
        let embd = n_head * head_dim; // 2048
        let rope_base = dfm["rope_theta"].as_f64().unwrap_or(1e7) as f32;
        let rms_eps = dfm["eps"].as_f64().unwrap_or(1e-6) as f32;
        let conv_group = dfm["conv_group"].as_u64().unwrap_or(16) as usize;
        let sel_rank = dfm["rank"].as_u64().unwrap_or(256) as usize;
        let sel_top_k = dfm["top_k"].as_u64().unwrap_or(16) as usize;
        check_selector(block_size, sel_top_k, sel_rank, draft_vocab, max_batch)?;
        anyhow::ensure!(conv_group != 0 && embd % conv_group == 0, "invalid DFlash2 convolution groups");
        let swa_window = dfm["window"].as_u64().unwrap_or(2048) as usize;
        let causal = dfm["causal"].as_bool().unwrap_or(true);
        let conv_kern = tmap["layers.0.attention_conv.base_kernel"]["shape"][1].as_u64().unwrap_or(2) as usize;
        // .basalt target_layers are 0-indexed layer outputs [19,23,27,31,35] -> Ferrence taps BEFORE layer L+1 -> [20,24,28,32,36]!
        let target_layers: Vec<usize> = dfm["target_layers"]
            .as_array()
            .ok_or_else(|| anyhow!("dflash2.target_layers"))?
            .iter()
            .map(|v| v.as_u64().and_then(|i| usize::try_from(i).ok())
                .and_then(|i| i.checked_add(1)).ok_or_else(|| anyhow!("invalid DFlash2 target layer")))
            .collect::<Result<_>>()?;

        let fc_w = DfTensor::load_basalt(sec, tmap, "fc.weight", dev, false, true)?;
        let enc_norm = DfTensor::load_basalt(sec, tmap, "hidden_norm.weight", dev, true, false)?;
        let output_norm = DfTensor::load_basalt(sec, tmap, "norm.weight", dev, true, false)?;
        let sel_hidden = DfTensor::load_basalt(sec, tmap, "candidate_selector.hidden_projection.weight", dev, false, false)?;
        let sel_prev = DfTensor::load_basalt(sec, tmap, "candidate_selector.predecessor_codebook", dev, false, false)?;
        let sel_next = DfTensor::load_basalt(sec, tmap, "candidate_selector.successor_codebook", dev, false, false)?;

        let mut layers = Vec::with_capacity(n_layer);
        let kv_cap = max_ctx.min(swa_window.max(2048) + 64);
        let kv_bytes = kv_cap * n_kv * head_dim * 2;
        let max_batch = max_batch.min(kv_cap);
        for il in 0..n_layer {
            let p = format!("layers.{il}");
            layers.push(DfLayer {
                attn_norm: DfTensor::load_basalt(sec, tmap, &format!("{p}.input_layernorm.weight"), dev, true, false)?,
                attn_conv_base: DfTensor::load_basalt(sec, tmap, &format!("{p}.attention_conv.base_kernel"), dev, true, false)?,
                attn_conv_proj: DfTensor::load_basalt(sec, tmap, &format!("{p}.attention_conv.kernel_projection.weight"), dev, false, false)?,
                wq: DfTensor::load_basalt(sec, tmap, &format!("{p}.self_attn.q_proj.weight"), dev, false, true)?,
                wk: DfTensor::load_basalt(sec, tmap, &format!("{p}.self_attn.k_proj.weight"), dev, false, true)?,
                wv: DfTensor::load_basalt(sec, tmap, &format!("{p}.self_attn.v_proj.weight"), dev, false, true)?,
                wo: DfTensor::load_basalt(sec, tmap, &format!("{p}.self_attn.o_proj.weight"), dev, false, true)?,
                q_norm: DfTensor::load_basalt(sec, tmap, &format!("{p}.self_attn.q_norm.weight"), dev, true, false)?,
                k_norm: DfTensor::load_basalt(sec, tmap, &format!("{p}.self_attn.k_norm.weight"), dev, true, false)?,
                ffn_norm: DfTensor::load_basalt(sec, tmap, &format!("{p}.post_attention_layernorm.weight"), dev, true, false)?,
                ffn_conv_base: DfTensor::load_basalt(sec, tmap, &format!("{p}.mlp_conv.base_kernel"), dev, true, false)?,
                ffn_conv_proj: DfTensor::load_basalt(sec, tmap, &format!("{p}.mlp_conv.kernel_projection.weight"), dev, false, false)?,
                ffn_gate: DfTensor::load_basalt(sec, tmap, &format!("{p}.mlp.gate_proj.weight"), dev, false, true)?,
                ffn_up: DfTensor::load_basalt(sec, tmap, &format!("{p}.mlp.up_proj.weight"), dev, false, true)?,
                ffn_down: DfTensor::load_basalt(sec, tmap, &format!("{p}.mlp.down_proj.weight"), dev, false, true)?,
                k_cache: DevBuf::alloc_zero(dev, kv_bytes),
                v_cache: DevBuf::alloc_zero(dev, kv_bytes),
            });
        }

        let eff_dv = if draft_vocab > 0 && draft_vocab < n_vocab { draft_vocab } else { n_vocab };
        let (shortlist_head, shortlist_dt, vocab_remap, shortlist_ctx) = build_basalt_shortlist(b, dev, n_vocab, eff_dv)?;
        let f = |n: usize| DevBuf::alloc(dev, n * 4);
        let n_draft = block_size - 1;
        println!(
            "Loaded embedded .basalt DFlash2 drafter (Q8_0_SOA + BF16 sel) on GPU {} in {:.2}s: {} layers, B={}, mask={}, taps={:?}, dv={}{}",
            dev, t0.elapsed().as_secs_f64(), n_layer, block_size, mask_token_id, target_layers, eff_dv,
            if vocab_remap.is_some() { " (remapped)" } else { "" }
        );

        Ok(Self {
            dev, target_layers, block_size, mask_token_id,
            n_layer, embd, n_ff, n_head, n_kv, head_dim, rope_base, rms_eps,
            conv_kern, conv_group, sel_rank, sel_top_k, swa_window, causal, max_ctx, kv_cap, n_vocab,
            draft_vocab: eff_dv,
            token_embedding, shortlist_head, shortlist_dt, vocab_remap, shortlist_ctx,
            fc_w, enc_norm, output_norm, sel_hidden, sel_prev, sel_next, layers,
            inp_g: f(max_batch * embd),
            inp_g_norm: f(max_batch * embd),
            inj_k: f(max_batch * n_kv * head_dim),
            inj_v: f(max_batch * n_kv * head_dim),
            blk_toks: f(block_size),
            blk_toks_host: PinnedHostBuf::alloc(block_size * 4),
            draft_out: f(n_draft * DF_DRAFT_OUT_WORDS),
            draft_out_host: PinnedHostBuf::alloc(n_draft * DF_DRAFT_OUT_WORDS * 4),
            tree_bufs: None,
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
            qx_tmp: DevBuf::alloc(dev, 15.max(block_size) * (n_ff.max(5 * embd) / 32) * 36),
            logits_7: f(n_draft * n_vocab),
            sel_gate: f(n_draft * sel_rank),
            part_ids: f(n_draft * 512),
            part_vals: f(n_draft * 512),
            cand_ids: f(n_draft * sel_top_k),
            cand_vals: f(n_draft * sel_top_k),
            d_meta: DevBuf::alloc_zero(dev, 7 * 4),
            meta_host: PinnedHostBuf::alloc(7 * 4),
            graph_draft: std::ptr::null_mut(),
            ctx_len: 0,
        })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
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
    /// Advance logical context position without running DFlash2 KV injection (for tokens strictly
    /// outside every SWA sliding window). Keeps `ctx_len == eng.pos()` for checkpoint invariants.
    pub fn advance_ctx_len(&mut self, new_ctx_len: usize) {
        self.ctx_len = new_ctx_len;
    }

    /// True if prefill chunk `[off, end)` overlaps the DFlash2 SWA sliding window `[target - swa, target)`
    /// of either the final prompt length or any planned prefix-cache checkpoint strictly after `off`.
    pub fn chunk_needs_inject(off: usize, end: usize, prompt_len: usize, ckpts: &[usize], swa_window: usize) -> bool {
        let win = swa_window.max(2048);
        if end > prompt_len.saturating_sub(win) {
            return true;
        }
        for &cp in ckpts {
            if cp > off && end > cp.saturating_sub(win) {
                return true;
            }
        }
        false
    }

    pub fn inject_context(&mut self, features_dev: *const f32, m: usize, pos_start: usize, stream: *mut c_void) {
        if m == 0 { return; }
        // Only the last ring's worth survives this call. Simultaneously
        // writing two rows for the same physical slot would be a data race.
        let skip = m.saturating_sub(self.kv_cap);
        let pos_start = pos_start + skip;
        let m = m - skip;
        let features_dev = unsafe { features_dev.add(skip * self.target_layers.len() * self.embd) };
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

            for lw in &self.layers {
                if m >= 16 {
                    cuda_check(fc_blas_gemm(lw.wk.ptr(), lw.wk.dt(), self.inp_g_norm.as_f32(), self.inj_k.as_f32_mut(), m_i, kv_dim, embd, stream), "df blas inj_k");
                    cuda_check(fc_blas_gemm(lw.wv.ptr(), lw.wv.dt(), self.inp_g_norm.as_f32(), self.inj_v.as_f32_mut(), m_i, kv_dim, embd, stream), "df blas inj_v");
                } else {
                    cuda_check(fc_gemv_q8_1(lw.wk.ptr(), lw.wk.dt(), self.qx_tmp.ptr, self.inp_g_norm.as_f32(), self.inj_k.as_f32_mut(), m_i, kv_dim, embd, stream), "df inj_k");
                    cuda_check(fc_gemv_q8_1(lw.wv.ptr(), lw.wv.dt(), self.qx_tmp.ptr, self.inp_g_norm.as_f32(), self.inj_v.as_f32_mut(), m_i, kv_dim, embd, stream), "df inj_v");
                }
                cuda_check(fc_dflash_inject_kv(
                    self.inj_k.as_f32(), self.inj_v.as_f32(), lw.k_norm.f32_ptr(),
                    lw.k_cache.ptr, lw.v_cache.ptr,
                    m_i, pos_start as c_int, self.kv_cap as c_int, self.n_kv as c_int, self.head_dim as c_int,
                    self.rope_base, self.rms_eps, stream,
                ), "df store_kv");
            }
        }
        self.ctx_len = pos_start + m;
    }

    #[cfg(all(ferrence_tp, ferrence_cuda))]
    pub fn enable_tree_scores(&mut self) -> bool {
        if self.sel_prev.dtype != GgmlType::Q8_0 || self.sel_next.dtype != GgmlType::Q8_0 {
            return false;
        }
        let bytes = std::mem::size_of::<crate::draft_tree::Scores>();
        self.tree_bufs = Some((DevBuf::alloc(self.dev, bytes), PinnedHostBuf::alloc(bytes)));
        true
    }

    pub fn tree_scores(&self) -> Option<&crate::draft_tree::Scores> {
        // draft_block_sampled synchronizes the graph's D2H copy before returning.
        self.tree_bufs.as_ref().map(|(_, host)| unsafe { &*host.ptr.cast() })
    }

    pub fn capture_draft_graph(
        &mut self,
        target_lm_head_ptr: *const c_void,
        target_lm_head_dt: c_int,
        stream: *mut c_void,
    ) {
        let t0 = Instant::now();
        let b = self.block_size as c_int;
        let n_draft = (self.block_size - 1) as c_int;
        let embd = self.embd as c_int;
        let n_ff = self.n_ff as c_int;
        let q_dim = (self.n_head * self.head_dim) as c_int;
        let kv_dim = (self.n_kv * self.head_dim) as c_int;
        let dyn_dim = (2 * self.conv_kern * (self.embd / self.conv_group)) as c_int;
        let dv = self.draft_vocab as c_int;

        let mut g: *mut c_void = std::ptr::null_mut();
        unsafe {
            cuda_check(fc_set_device(self.dev), "df cap set_dev");
            cuda_check(fc_stream_sync(stream), "df cap sync");
            cuda_check(fc_stream_begin_capture(stream), "df cap beg");

            cuda_check(fc_memcpy_h2d_async(self.blk_toks.ptr, self.blk_toks_host.ptr, self.block_size * 4, stream), "df cap h2d toks");
            cuda_check(fc_memcpy_h2d_async(self.d_meta.ptr, self.meta_host.ptr, 7 * 4, stream), "df cap h2d meta");
            cuda_check(fc_embed_lookup_plain(
                self.token_embedding.ptr(), self.token_embedding.dt(),
                self.blk_toks.as_i32(), self.inp_l.as_f32_mut(), b, embd, stream,
            ), "df cap embd");

            for lw in &self.layers {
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
                    self.q_buf.as_f32(), lw.k_cache.ptr, lw.v_cache.ptr,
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
                if (lw.ffn_gate.dt() == 8 || lw.ffn_gate.dt() == 43) && (lw.ffn_up.dt() == 8 || lw.ffn_up.dt() == 43) {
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
            let (eff_lm_ptr, eff_lm_dt) = match self.shortlist_head {
                Some(ref sh) => (sh.ptr as *const c_void, self.shortlist_dt),
                None => (target_lm_head_ptr, target_lm_head_dt),
            };
            let remap_ptr = self.vocab_remap.as_ref().map(|b| b.as_i32()).unwrap_or(std::ptr::null());
            cuda_check(fc_gemv(eff_lm_ptr, eff_lm_dt, embd_pos1, self.logits_7.as_f32_mut(), n_draft, dv, embd, stream), "df cap lm_head");
            cuda_check(fc_gemv(self.sel_hidden.ptr(), self.sel_hidden.dt(), embd_pos1, self.sel_gate.as_f32_mut(), n_draft, self.sel_rank as c_int, embd, stream), "df cap sel_hid");
            cuda_check(fc_dflash2_select_draft_dmeta_ext(
                self.logits_7.as_f32(), self.sel_prev.ptr(), self.sel_next.ptr(), self.sel_prev.dt(),
                self.sel_gate.as_f32(), self.d_meta.as_i32(), remap_ptr,
                self.part_ids.as_i32_mut(), self.part_vals.as_f32_mut(),
                self.cand_ids.as_i32_mut(), self.cand_vals.as_f32_mut(),
                self.draft_out.as_i32_mut(),
                n_draft, dv, self.sel_top_k as c_int, self.sel_rank as c_int, stream,
            ), "df cap select");
            #[cfg(all(ferrence_tp, ferrence_cuda))]
            if let Some((device, host)) = self.tree_bufs.as_ref() {
                cuda_check(fc_dflash2_tree_scores(
                    self.sel_prev.ptr(), self.sel_next.ptr(), self.sel_gate.as_f32(),
                    self.cand_ids.as_i32(), self.cand_vals.as_f32(), self.d_meta.as_i32(),
                    device.as_f32_mut(), stream,
                ), "df tree scores");
                cuda_check(fc_memcpy_d2h_async(host.ptr, device.ptr, device.bytes, stream), "df tree d2h");
            }
            cuda_check(fc_memcpy_d2h_async(self.draft_out_host.ptr, self.draft_out.ptr, (n_draft as usize) * DF_DRAFT_OUT_WORDS * 4, stream), "df cap d2h");
            cuda_check(fc_stream_end_capture(stream, &mut g), "df cap end");
        }
        self.graph_draft = g;
        println!("Captured static DFlash2 Draft CUDA Graph (draft_vocab={}) in {:.2} ms", self.draft_vocab, t0.elapsed().as_secs_f64() * 1000.0);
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

    /// Populate dynamic prompt context rows in the shortlist head (pure GPU D2D gather, <5 us,
    /// preserves captured static Draft CUDA Graph!). Scans from the tail so recent symbols always fit.
    pub fn note_prompt(&mut self, token_ids: &[i32], full_lm_head_dev: *const c_void, stream: *mut c_void) {
        let (Some(ref mut ctx), Some(ref mut sh), Some(ref mut remap)) =
            (&mut self.shortlist_ctx, &mut self.shortlist_head, &mut self.vocab_remap)
        else {
            return;
        };
        if token_ids.is_empty() || full_lm_head_dev.is_null() {
            return;
        }
        let n_vocab = self.n_vocab as i32;
        let max_upd = ctx.ctx_rows;
        let slots_h = unsafe { std::slice::from_raw_parts_mut(ctx.h_upd_slots.ptr as *mut i32, max_upd) };
        let ids_h = unsafe { std::slice::from_raw_parts_mut(ctx.h_upd_ids.ptr as *mut i32, max_upd) };
        let mut n_upd = 0usize;

        for &tok in token_ids.iter().rev() {
            if tok < 0 || tok >= n_vocab { continue; }
            if ctx.base_set.contains(&tok) || ctx.ctx_map.contains_key(&tok) { continue; }
            let ring_slot = ctx.ctx_cursor;
            ctx.ctx_cursor = (ctx.ctx_cursor + 1) % ctx.ctx_rows;
            let evicted = ctx.ctx_ring[ring_slot];
            ctx.ctx_map.remove(&evicted);
            ctx.ctx_ring[ring_slot] = tok;
            ctx.ctx_map.insert(tok, ring_slot);
            slots_h[n_upd] = (ctx.base_len + ring_slot) as i32;
            ids_h[n_upd] = tok;
            n_upd += 1;
            if n_upd >= max_upd { break; }
        }
        if n_upd == 0 {
            return;
        }
        unsafe {
            cuda_check(fc_set_device(self.dev), "df note dev");
            cuda_check(fc_memcpy_h2d_async(ctx.d_upd_slots.ptr, ctx.h_upd_slots.ptr, n_upd * 4, stream), "df note slots");
            cuda_check(fc_memcpy_h2d_async(ctx.d_upd_ids.ptr, ctx.h_upd_ids.ptr, n_upd * 4, stream), "df note ids");
            cuda_check(
                fc_df_update_ctx_rows(
                    sh.ptr,
                    full_lm_head_dev,
                    remap.as_i32_mut(),
                    ctx.d_upd_slots.as_i32(),
                    ctx.d_upd_ids.as_i32(),
                    n_upd as c_int,
                    ctx.row_bytes as c_int,
                    stream,
                ),
                "df note gather",
            );
        }
    }

    fn unpack_draft_out(&self, sampled: bool) -> DraftBlock {
        let mut ids = [0i32; 7];
        let mut confs = [0.0f32; 7];
        let mut q_ids = [[-1i32; 16]; 7];
        let mut q_probs = [[0.0f32; 16]; 7];
        let n_d = self.block_size - 1; // 7
        unsafe {
            let base_i = self.draft_out_host.ptr as *const i32;
            let base_f = self.draft_out_host.ptr as *const f32;
            std::ptr::copy_nonoverlapping(base_i, ids.as_mut_ptr(), 7);
            std::ptr::copy_nonoverlapping(base_f.add(n_d), confs.as_mut_ptr(), 7);
            for step in 0..7 {
                std::ptr::copy_nonoverlapping(base_i.add(2 * n_d + step * 16), q_ids[step].as_mut_ptr(), 16);
                std::ptr::copy_nonoverlapping(base_f.add(18 * n_d + step * 16), q_probs[step].as_mut_ptr(), 16);
            }
        }
        DraftBlock { ids, confs, q_ids, q_probs, sampled }
    }

    pub fn draft_block_with_conf(
        &mut self,
        anchor_tok: i32,
        pos_start: usize,
        target_lm_head_ptr: *const c_void,
        target_lm_head_dt: c_int,
        stream: *mut c_void,
    ) -> ([i32; 7], [f32; 7]) {
        let db = self.draft_block_sampled(anchor_tok, pos_start, 0.0, 1.0, 0, target_lm_head_ptr, target_lm_head_dt, stream);
        (db.ids, db.confs)
    }

    pub fn draft_block_sampled(
        &mut self,
        anchor_tok: i32,
        pos_start: usize,
        temp: f32,
        top_p: f32,
        rng_seed: u64,
        target_lm_head_ptr: *const c_void,
        target_lm_head_dt: c_int,
        stream: *mut c_void,
    ) -> DraftBlock {
        let sampled = temp > 1e-5;
        let eff_temp = if sampled { temp } else { 0.0f32 };
        let eff_top_p = if sampled { top_p } else { 1.0f32 };

        unsafe {
            let hp = self.blk_toks_host.ptr as *mut i32;
            *hp = anchor_tok;
            for i in 1..self.block_size { *hp.add(i) = self.mask_token_id; }
            let mp = self.meta_host.ptr as *mut i32;
            *mp.add(0) = pos_start as i32;
            *mp.add(1) = self.ctx_len as i32;
            *mp.add(2) = anchor_tok;
            *mp.add(3) = eff_temp.to_bits() as i32;
            *mp.add(4) = eff_top_p.to_bits() as i32;
            *mp.add(5) = (rng_seed & 0xFFFF_FFFF) as u32 as i32;
            *mp.add(6) = ((rng_seed >> 32) & 0xFFFF_FFFF) as u32 as i32;
        }

        if !self.graph_draft.is_null() {
            unsafe {
                cuda_check(fc_set_device(self.dev), "df gl set_dev");
                cuda_check(fc_graph_launch(self.graph_draft, stream), "df gl launch");
                cuda_check(fc_stream_sync(stream), "df gl sync");
            }
            return self.unpack_draft_out(sampled);
        }

        let b = self.block_size as c_int;
        let n_draft = (self.block_size - 1) as c_int;
        let embd = self.embd as c_int;
        let n_ff = self.n_ff as c_int;
        let q_dim = (self.n_head * self.head_dim) as c_int;
        let kv_dim = (self.n_kv * self.head_dim) as c_int;
        let dyn_dim = (2 * self.conv_kern * (self.embd / self.conv_group)) as c_int;
        let dv = self.draft_vocab as c_int;

        unsafe {
            cuda_check(fc_set_device(self.dev), "df set_dev draft");
            cuda_check(fc_memcpy_h2d_async(self.blk_toks.ptr, self.blk_toks_host.ptr, self.block_size * 4, stream), "df h2d toks");
            cuda_check(fc_memcpy_h2d_async(self.d_meta.ptr, self.meta_host.ptr, 7 * 4, stream), "df h2d meta");
            cuda_check(fc_embed_lookup_plain(
                self.token_embedding.ptr(), self.token_embedding.dt(),
                self.blk_toks.as_i32(), self.inp_l.as_f32_mut(), b, embd, stream,
            ), "df embd");

            for lw in &self.layers {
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
                    self.q_buf.as_f32(), lw.k_cache.ptr, lw.v_cache.ptr,
                    self.k_buf.as_f32(), self.v_buf.as_f32(), self.attn_ctx.as_f32_mut(),
                    b, self.ctx_len as c_int, self.kv_cap as c_int, self.swa_window as c_int,
                    self.n_head as c_int, self.n_kv as c_int, if self.causal { 1 } else { 0 }, stream,
                ), "df attn");
                cuda_check(fc_gemv(lw.wo.ptr(), lw.wo.dt(), self.attn_ctx.as_f32(), self.attn_out.as_f32_mut(), b, embd, q_dim, stream), "df wo");
                cuda_check(fc_dflash2_dyn_conv(
                    self.attn_out.as_f32(), self.dyn_buf.as_f32(), lw.attn_conv_base.f32_ptr(), self.h_conv.as_f32_mut(),
                    b, embd, self.conv_kern as c_int, self.conv_group as c_int, 1, stream,
                ), "df aconv1");
                cuda_check(fc_add_inplace_f32(self.inp_l.as_f32_mut(), self.h_conv.as_f32(), b * embd, stream), "df add1");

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

            let inp_pos1 = self.inp_l.as_f32().add(self.embd);
            let embd_pos1 = self.embd_out.as_f32_mut();
            cuda_check(fc_rms_norm_f32(inp_pos1, self.output_norm.f32_ptr(), embd_pos1, n_draft, embd, self.rms_eps, stream), "df out_norm");

            let (eff_lm_ptr, eff_lm_dt) = match self.shortlist_head {
                Some(ref sh) => (sh.ptr as *const c_void, self.shortlist_dt),
                None => (target_lm_head_ptr, target_lm_head_dt),
            };
            let remap_ptr = self.vocab_remap.as_ref().map(|b| b.as_i32()).unwrap_or(std::ptr::null());
            cuda_check(fc_gemv(eff_lm_ptr, eff_lm_dt, embd_pos1, self.logits_7.as_f32_mut(), n_draft, dv, embd, stream), "df lm_head");
            cuda_check(fc_gemv(self.sel_hidden.ptr(), self.sel_hidden.dt(), embd_pos1, self.sel_gate.as_f32_mut(), n_draft, self.sel_rank as c_int, embd, stream), "df sel_hid");
            cuda_check(fc_dflash2_select_draft_dmeta_ext(
                self.logits_7.as_f32(), self.sel_prev.ptr(), self.sel_next.ptr(), self.sel_prev.dt(),
                self.sel_gate.as_f32(), self.d_meta.as_i32(), remap_ptr,
                self.part_ids.as_i32_mut(), self.part_vals.as_f32_mut(),
                self.cand_ids.as_i32_mut(), self.cand_vals.as_f32_mut(),
                self.draft_out.as_i32_mut(),
                n_draft, dv, self.sel_top_k as c_int, self.sel_rank as c_int, stream,
            ), "df select");

            cuda_check(fc_memcpy_d2h_async(self.draft_out_host.ptr, self.draft_out.ptr, (n_draft as usize) * DF_DRAFT_OUT_WORDS * 4, stream), "df d2h draft");
            cuda_check(fc_stream_sync(stream), "df sync");
        }
        self.unpack_draft_out(sampled)
    }
}

impl Drop for DFlash2Drafter {
    fn drop(&mut self) {
        unsafe {
            if !self.graph_draft.is_null() {
                let _ = fc_set_device(self.dev);
                let _ = fc_graph_exec_destroy(self.graph_draft);
            }
        }
    }
}

/// Confidence-gated adaptive verify block size M in {2..=8} maximizing E[accepted_tokens(M)] / T(M).
/// T(M) = measured Strix Halo (gfx1151) draft + verify_M round latency (ms) at draft_vocab=65536.
#[allow(dead_code)]
pub fn choose_verify_m(mode: &str, gamma: f32, confs: &[f32; 7], rem: usize) -> usize {
    choose_verify_m_curve(mode, gamma, confs, rem, false)
}

pub fn choose_verify_m_curve(mode: &str, gamma: f32, confs: &[f32; 7], rem: usize, tp2_nvfp4: bool) -> usize {
    curve_width(mode, gamma, confs, rem, tp2_nvfp4, false)
}

fn curve_width(mode: &str, gamma: f32, confs: &[f32; 7], rem: usize, tp2_nvfp4: bool, sampled: bool) -> usize {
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
    // Measured per-round (draft + verify + rb+inj) latency in ms for M=2..8
    #[cfg(feature = "hip")]
    const T_MS: [(usize, f64); 7] = [
        (2, 24.1),
        (3, 26.1),
        (4, 28.1),
        (5, 29.7),
        (6, 31.4),
        (7, 33.1),
        (8, 34.7),
    ];
    #[cfg(not(feature = "hip"))]
    const T_MS: [(usize, f64); 7] = [
        (2, 9.00),
        (3, 10.25),
        (4, 11.45),
        (5, 12.36),
        (6, 12.95),
        (7, 13.88),
        (8, 15.85),
    ];
    let mut best_m = 2usize;
    let mut best_rate = -1.0f64;
    let mut e_acc = surv[0];
    let mut prev_k = 1usize;
    // Measured +3000 MHz GDDR7 OC + FP16x2 MoE + FP8 TC per-round latencies (ms)
    const T_MS_TP2_NVFP4: [(usize, f64); 7] = [
        (2, 5.55),
        (3, 5.85),
        (4, 6.15),
        (5, 6.42),
        (6, 6.68),
        (7, 6.92),
        (8, 7.12),
    ];
    let table: &[(usize, f64); 7] = if tp2_nvfp4 { &T_MS_TP2_NVFP4 } else { &T_MS };
    for &(mc, t_ms) in table {
        let cap = mc.min(rem.max(1));
        while prev_k < cap {
            e_acc += surv[prev_k];
            prev_k += 1;
        }
        let rate = e_acc / t_ms;
        // The distribution for the next proposal depends on earlier draws.
        // Once we decline it, a later confidence must never readmit that draw.
        if sampled && rate <= best_rate {
            break;
        }
        if rate > best_rate {
            best_rate = rate;
            best_m = mc;
        }
    }
    best_m
}

/// Use a causal stop with the measured cost model for each backend.
pub fn choose_verify_m_sampled(mode: &str, gamma: f32, confs: &[f32; 7], rem: usize, tp2_nvfp4: bool, sampled: bool) -> usize {
    if mode == "auto" && sampled && tp2_nvfp4 {
        return crate::draft_policy::sampled_width(confs, rem, gamma);
    }
    let eff_gamma = if sampled { gamma * 0.50 } else { gamma };
    curve_width(mode, eff_gamma, confs, rem, tp2_nvfp4, sampled)
}

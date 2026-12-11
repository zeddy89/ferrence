use crate::ffi::{cuda_check, fc_device_count, fc_device_info, DevBuf, FerrenceDeviceInfo};
use crate::gguf::{GgmlType, GgufModel, Qwen4HParams};
use anyhow::Result;
use std::os::raw::c_int;
use std::time::Instant;

pub const DEFAULT_KV_VRAM_CAP: usize = 262_144;

/// Compute how many KV token positions stay in GPU VRAM (Tier 0) before spilling to
/// zero-copy host RAM (Tier 1). Models with `max_ctx <= cap` stay 100% in VRAM.
/// Override via `FERRENCE_KV_VRAM_CTX` (aligned down to 64; set `0` to disable spill).
pub fn compute_kv_vram_ctx(max_ctx: usize) -> usize {
    let cap = std::env::var("FERRENCE_KV_VRAM_CTX")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(DEFAULT_KV_VRAM_CAP);
    if cap == 0 || max_ctx <= cap {
        max_ctx
    } else {
        (cap & !63).max(64).min(max_ctx)
    }
}

pub struct GpuTensor {
    pub buf: DevBuf,
    pub dtype: GgmlType,
}

impl GpuTensor {
    fn load(gguf: &GgufModel, name: &str, dev: c_int) -> Result<Self> {
        let (info, slice) = gguf.tensor_bytes(name)?;
        let buf = DevBuf::upload(dev, slice);
        gguf.evict_tensor(name);
        Ok(Self { buf, dtype: info.dtype })
    }
    fn load_concat(gguf: &GgufModel, name_a: &str, name_b: &str, dev: c_int) -> Result<Self> {
        let (info_a, slice_a) = gguf.tensor_bytes(name_a)?;
        let (info_b, slice_b) = gguf.tensor_bytes(name_b)?;
        anyhow::ensure!(
            info_a.dtype == info_b.dtype,
            "load_concat dtype mismatch for {name_a} ({:?}) vs {name_b} ({:?})",
            info_a.dtype, info_b.dtype
        );
        let mut combined = Vec::with_capacity(slice_a.len() + slice_b.len());
        combined.extend_from_slice(slice_a);
        combined.extend_from_slice(slice_b);
        let buf = DevBuf::upload(dev, &combined);
        gguf.evict_tensor(name_a);
        gguf.evict_tensor(name_b);
        Ok(Self { buf, dtype: info_a.dtype })
    }
    fn load_f32_scaled(gguf: &GgufModel, name: &str, scale: f32, dev: c_int) -> Result<Self> {
        let (info, slice) = gguf.tensor_bytes(name)?;
        anyhow::ensure!(info.dtype == GgmlType::F32, "{name} must be F32 for load_f32_scaled, got {:?}", info.dtype);
        anyhow::ensure!(slice.len() % 4 == 0, "{name} F32 byte len {} not divisible by 4", slice.len());
        let mut scaled = Vec::with_capacity(slice.len());
        for chunk in slice.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * scale;
            scaled.extend_from_slice(&v.to_le_bytes());
        }
        let buf = DevBuf::upload(dev, &scaled);
        Ok(Self { buf, dtype: GgmlType::F32 })
    }
    pub fn ptr(&self) -> *const std::os::raw::c_void { self.buf.ptr }
    pub fn f32_ptr(&self) -> *const f32 { self.buf.as_f32() }
    pub fn dt(&self) -> c_int { self.dtype as c_int }
}

pub struct GdnWeights {
    pub attn_qkv_gate: GpuTensor,
    pub ssm_beta_alpha: GpuTensor,
    pub ssm_conv1d: GpuTensor,
    pub ssm_dt: GpuTensor,
    pub ssm_a: GpuTensor,
    pub ssm_norm: GpuTensor,
    pub ssm_out: GpuTensor,
}

pub struct QsaIndexerWeights {
    pub qk_proj: GpuTensor, // concatenated [idx_n_head * idx_head_dim + idx_head_dim, embd]
    pub q_norm: GpuTensor,  // [idx_head_dim] F32
    pub k_norm: GpuTensor,  // [idx_head_dim] F32
}

pub struct FullAttnWeights {
    pub attn_q: GpuTensor,
    pub attn_k: GpuTensor,
    pub attn_v: GpuTensor,
    pub attn_output: GpuTensor,
    pub attn_q_norm: GpuTensor,
    pub attn_k_norm: GpuTensor,
    pub qsa: Option<QsaIndexerWeights>,
}

fn qsa_enabled_for(hp: &Qwen4HParams) -> bool {
    if hp.qsa_top_k_blocks() == 0 {
        return false;
    }
    match std::env::var("FERRENCE_NO_QSA") {
        Ok(v) if v == "1" || v.eq_ignore_ascii_case("true") => false,
        _ => true,
    }
}

fn try_load_qsa(
    gguf: &GgufModel,
    hp: &Qwen4HParams,
    p: &str,
    dev: c_int,
) -> Result<Option<(QsaIndexerWeights, usize)>> {
    if !qsa_enabled_for(hp) {
        return Ok(None);
    }
    let qn = format!("{p}.indexer.q_proj.weight");
    let kn = format!("{p}.indexer.k_proj.weight");
    let qnn = format!("{p}.indexer.q_norm.weight");
    let knn = format!("{p}.indexer.k_norm.weight");
    if !(gguf.tensors.contains_key(&qn)
        && gguf.tensors.contains_key(&kn)
        && gguf.tensors.contains_key(&qnn)
        && gguf.tensors.contains_key(&knn))
    {
        return Ok(None);
    }
    let qk_proj = GpuTensor::load_concat(gguf, &qn, &kn, dev)?;
    let q_norm = GpuTensor::load(gguf, &qnn, dev)?;
    let k_norm = GpuTensor::load(gguf, &knn, dev)?;
    let bytes = qk_proj.buf.bytes + q_norm.buf.bytes + k_norm.buf.bytes;
    Ok(Some((QsaIndexerWeights { qk_proj, q_norm, k_norm }, bytes)))
}

pub struct PleLayerWeights {
    pub ple_key: GpuTensor,
    pub ple_value: GpuTensor,
    pub ple_norm_key: GpuTensor,
    pub ple_norm_query: GpuTensor,
    pub ple_norm_conv: GpuTensor,
    pub ple_conv1d: GpuTensor,
}

pub enum MixerWeights {
    Gdn(GdnWeights),
    FullAttn(FullAttnWeights),
}

pub struct LayerWeights {
    pub dev: c_int,
    pub hc_attn_norm: GpuTensor,
    pub hc_attn_down_inject: GpuTensor,
    pub hc_attn_inject: Option<GpuTensor>,
    pub hc_attn_up: GpuTensor,
    pub hc_ffn_norm: GpuTensor,
    pub hc_ffn_down_inject: GpuTensor,
    pub hc_ffn_inject: Option<GpuTensor>,
    pub hc_ffn_up: GpuTensor,
    pub ple: Option<PleLayerWeights>,
    pub mixer: MixerWeights,
    pub ffn_gate_inp: GpuTensor,
    pub ffn_gate_exps: GpuTensor,
    pub ffn_up_exps: GpuTensor,
    pub ffn_down_exps: GpuTensor,
    pub ffn_gate_inp_shexp: GpuTensor,
    pub ffn_gate_shexp: GpuTensor,
    pub ffn_up_shexp: GpuTensor,
    pub ffn_down_shexp: GpuTensor,
    #[cfg(feature = "hybrid_runtime")]
    pub hybrid_cold: Option<crate::hybrid::HybridLayerCold>,
}

pub struct ModelWeights {
    pub stage0_dev: c_int,
    pub stage1_dev: c_int,
    pub split_layer: usize, // layers 0..split_layer on stage0_dev, split_layer..n_layer on stage1_dev
    pub tok_embd: GpuTensor,
    pub layers: Vec<LayerWeights>,
    pub output_hc_norm: GpuTensor,
    pub output_hc_down: GpuTensor,
    pub output_hc_up: GpuTensor,
    pub output: GpuTensor,
}

pub fn pick_devices() -> (c_int, c_int) {
    let n = unsafe { fc_device_count() };
    assert!(n >= 1, "No CUDA devices found");
    if n == 1 {
        return (0, 0);
    }
    let mut infos = Vec::new();
    for d in 0..n {
        let mut info = FerrenceDeviceInfo {
            device_id: 0, name: [0; 128], sm_major: 0, sm_minor: 0,
            multi_processor_count: 0, total_mem_bytes: 0, free_mem_bytes: 0,
            l2_cache_bytes: 0, persisting_l2_max_bytes: 0,
        };
        cuda_check(unsafe { fc_device_info(d, &mut info) }, "fc_device_info");
        infos.push(info);
    }
    // Sort fastest first by (sm_major, sm_minor, multi_processor_count)
    infos.sort_by(|a, b| {
        (b.sm_major, b.sm_minor, b.multi_processor_count)
            .cmp(&(a.sm_major, a.sm_minor, a.multi_processor_count))
    });
    (infos[0].device_id, infos[1].device_id)
}

impl ModelWeights {
    pub fn load(gguf: &GgufModel, hp: &Qwen4HParams, split_layer: usize, reverse_stages: bool) -> Result<Self> {
        let t0 = Instant::now();
        let (fast_dev, slow_dev) = pick_devices();
        let (stage0_dev, stage1_dev) = if reverse_stages { (slow_dev, fast_dev) } else { (fast_dev, slow_dev) };
        let mut bytes_s0: usize = 0;
        let mut bytes_s1: usize = 0;

        let tok_embd = GpuTensor::load(gguf, "token_embd.weight", stage0_dev)?;
        bytes_s0 += tok_embd.buf.bytes;

        let mut layers = Vec::with_capacity(hp.n_layer);
        let mut qsa_layers = 0usize;
        let mut qsa_w_bytes = 0usize;
        for il in 0..hp.n_layer {
            let dev = if il < split_layer { stage0_dev } else { stage1_dev };
            let p = format!("blk.{il}");
            let mut lbytes = 0usize;

            let mut load_t = |suffix: &str| -> Result<GpuTensor> {
                let t = GpuTensor::load(gguf, &format!("{p}.{suffix}"), dev)?;
                lbytes += t.buf.bytes;
                Ok(t)
            };

            let inv_hc = 1.0f32 / (hp.hc as f32);
            let mut extra_bytes: usize = 0;
            let hc_attn_norm = load_t("hc_attn_norm.weight")?;
            let (hc_attn_down_inject, hc_attn_inject) = if gguf.tensors.contains_key(&format!("{p}.hc_attn_down_inject.weight")) {
                (load_t("hc_attn_down_inject.weight")?, None)
            } else {
                let d = load_t("hc_attn_down.weight")?;
                let inj = GpuTensor::load_f32_scaled(gguf, &format!("{p}.hc_attn_inject.weight"), inv_hc, dev)?;
                extra_bytes += inj.buf.bytes;
                (d, Some(inj))
            };
            let hc_attn_up = load_t("hc_attn_up.weight")?;
            let hc_ffn_norm = load_t("hc_ffn_norm.weight")?;
            let (hc_ffn_down_inject, hc_ffn_inject) = if gguf.tensors.contains_key(&format!("{p}.hc_ffn_down_inject.weight")) {
                (load_t("hc_ffn_down_inject.weight")?, None)
            } else {
                let d = load_t("hc_ffn_down.weight")?;
                let inj = GpuTensor::load_f32_scaled(gguf, &format!("{p}.hc_ffn_inject.weight"), inv_hc, dev)?;
                extra_bytes += inj.buf.bytes;
                (d, Some(inj))
            };
            let hc_ffn_up = load_t("hc_ffn_up.weight")?;

            let ple = if hp.ple_layer == Some(il) {
                Some(PleLayerWeights {
                    ple_key: load_t("ple_key.weight")?,
                    ple_value: load_t("ple_value.weight")?,
                    ple_norm_key: load_t("ple_norm_key.weight")?,
                    ple_norm_query: load_t("ple_norm_query.weight")?,
                    ple_norm_conv: load_t("ple_norm_conv.weight")?,
                    ple_conv1d: load_t("ple_conv1d.weight")?,
                })
            } else {
                None
            };

            let mixer = if hp.is_recr[il] {
                let attn_qkv_gate = if gguf.tensors.contains_key(&format!("{p}.attn_qkv_gate.weight")) {
                    load_t("attn_qkv_gate.weight")?
                } else {
                    let t = GpuTensor::load_concat(gguf, &format!("{p}.attn_qkv.weight"), &format!("{p}.attn_gate.weight"), dev)?;
                    extra_bytes += t.buf.bytes;
                    t
                };
                let ssm_beta_alpha = if gguf.tensors.contains_key(&format!("{p}.ssm_beta_alpha.weight")) {
                    load_t("ssm_beta_alpha.weight")?
                } else {
                    let t = GpuTensor::load_concat(gguf, &format!("{p}.ssm_beta.weight"), &format!("{p}.ssm_alpha.weight"), dev)?;
                    extra_bytes += t.buf.bytes;
                    t
                };
                MixerWeights::Gdn(GdnWeights {
                    attn_qkv_gate,
                    ssm_beta_alpha,
                    ssm_conv1d: load_t("ssm_conv1d.weight")?,
                    ssm_dt: load_t("ssm_dt.bias")?,
                    ssm_a: load_t("ssm_a")?,
                    ssm_norm: load_t("ssm_norm.weight")?,
                    ssm_out: load_t("ssm_out.weight")?,
                })
            } else {
                let qsa = if let Some((qw, qb)) = try_load_qsa(gguf, hp, &p, dev)? {
                    extra_bytes += qb;
                    qsa_layers += 1;
                    qsa_w_bytes += qb;
                    Some(qw)
                } else {
                    None
                };
                MixerWeights::FullAttn(FullAttnWeights {
                    attn_q: load_t("attn_q.weight")?,
                    attn_k: load_t("attn_k.weight")?,
                    attn_v: load_t("attn_v.weight")?,
                    attn_output: load_t("attn_output.weight")?,
                    attn_q_norm: load_t("attn_q_norm.weight")?,
                    attn_k_norm: load_t("attn_k_norm.weight")?,
                    qsa,
                })
            };

            let ffn_gate_inp = load_t("ffn_gate_inp.weight")?;
            let ffn_gate_exps = load_t("ffn_gate_exps.weight")?;
            let ffn_up_exps = load_t("ffn_up_exps.weight")?;
            let ffn_down_exps = load_t("ffn_down_exps.weight")?;
            let ffn_gate_inp_shexp = load_t("ffn_gate_inp_shexp.weight")?;
            let ffn_gate_shexp = load_t("ffn_gate_shexp.weight")?;
            let ffn_up_shexp = load_t("ffn_up_shexp.weight")?;
            let ffn_down_shexp = load_t("ffn_down_shexp.weight")?;

            drop(load_t);
            lbytes += extra_bytes;
            if il < split_layer { bytes_s0 += lbytes; } else { bytes_s1 += lbytes; }

            layers.push(LayerWeights {
                dev,
                hc_attn_norm,
                hc_attn_down_inject,
                hc_attn_inject,
                hc_attn_up,
                hc_ffn_norm,
                hc_ffn_down_inject,
                hc_ffn_inject,
                hc_ffn_up,
                ple,
                mixer,
                ffn_gate_inp,
                ffn_gate_exps,
                ffn_up_exps,
                ffn_down_exps,
                ffn_gate_inp_shexp,
                ffn_gate_shexp,
                ffn_up_shexp,
                ffn_down_shexp,
                #[cfg(feature = "hybrid_runtime")]
                hybrid_cold: None,
            });
        }

        let output_hc_norm = GpuTensor::load(gguf, "output_hc_norm.weight", stage1_dev)?;
        let output_hc_down = GpuTensor::load(gguf, "output_hc_down.weight", stage1_dev)?;
        let output_hc_up = GpuTensor::load(gguf, "output_hc_up.weight", stage1_dev)?;
        let output = GpuTensor::load(gguf, "output.weight", stage1_dev)?;
        bytes_s1 += output_hc_norm.buf.bytes + output_hc_down.buf.bytes + output_hc_up.buf.bytes + output.buf.bytes;

        if qsa_layers > 0 {
            println!(
                "[QSA] Enabled native sparse attention on {qsa_layers} FullAttn layers (top_k={}, {}x4 blocks, weights={:.1} MiB)",
                hp.indexer_top_k, hp.qsa_top_k_blocks(), qsa_w_bytes as f64 / (1024.0 * 1024.0)
            );
        }
        println!(
            "Loaded weights in {:.2}s: Stage0 (GPU {}, layers 0..{}) = {:.2} GiB | Stage1 (GPU {}, layers {}..{}+head) = {:.2} GiB",
            t0.elapsed().as_secs_f64(),
            stage0_dev, split_layer, bytes_s0 as f64 / 1073741824.0,
            stage1_dev, split_layer, hp.n_layer, bytes_s1 as f64 / 1073741824.0,
        );

        Ok(Self {
            stage0_dev,
            stage1_dev,
            split_layer,
            tok_embd,
            layers,
            output_hc_norm,
            output_hc_down,
            output_hc_up,
            output,
        })
    }

    #[cfg(feature = "hybrid_runtime")]
    pub fn load_hybrid(
        gguf: &GgufModel,
        hp: &Qwen4HParams,
        split_layer: usize,
        max_ctx: usize,
        max_batch: usize,
        kv_q8: bool,
        hot_experts_req: usize,
        profile_path: Option<&std::path::Path>,
        enable_profile: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let (dev, _cold_dev, hot_label, cold_label) = crate::hybrid::select_hybrid_devices()?;
        let mut cuda_dense_bytes = 0usize;

        let tok_embd_req_vram = std::env::var("FERRENCE_HYB_TOKE_VRAM").map_or(false, |v| v == "1");
        let (_, tok_slice_probe) = gguf.tensor_bytes("token_embd.weight")?;
        let tok_embd_bytes_est = tok_slice_probe.len();

        // First load all dense spine + shared experts + output onto RTX 4080
        let mut partial_layers = Vec::with_capacity(hp.n_layer);
        let mut qsa_layers = 0usize;
        let mut qsa_w_bytes = 0usize;
        let mut total_routed_bytes = 0usize;
        let mut layer_slot_bytes: Vec<usize> = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let p = format!("blk.{il}");
            let mut load_t = |suffix: &str| -> Result<GpuTensor> {
                let t = GpuTensor::load(gguf, &format!("{p}.{suffix}"), dev)?;
                cuda_dense_bytes += t.buf.bytes;
                Ok(t)
            };
            let inv_hc = 1.0f32 / (hp.hc as f32);
            let mut extra_dense_bytes: usize = 0;
            let hc_attn_norm = load_t("hc_attn_norm.weight")?;
            let (hc_attn_down_inject, hc_attn_inject) = if gguf.tensors.contains_key(&format!("{p}.hc_attn_down_inject.weight")) {
                (load_t("hc_attn_down_inject.weight")?, None)
            } else {
                let d = load_t("hc_attn_down.weight")?;
                let inj = GpuTensor::load_f32_scaled(gguf, &format!("{p}.hc_attn_inject.weight"), inv_hc, dev)?;
                extra_dense_bytes += inj.buf.bytes;
                (d, Some(inj))
            };
            let hc_attn_up = load_t("hc_attn_up.weight")?;
            let hc_ffn_norm = load_t("hc_ffn_norm.weight")?;
            let (hc_ffn_down_inject, hc_ffn_inject) = if gguf.tensors.contains_key(&format!("{p}.hc_ffn_down_inject.weight")) {
                (load_t("hc_ffn_down_inject.weight")?, None)
            } else {
                let d = load_t("hc_ffn_down.weight")?;
                let inj = GpuTensor::load_f32_scaled(gguf, &format!("{p}.hc_ffn_inject.weight"), inv_hc, dev)?;
                extra_dense_bytes += inj.buf.bytes;
                (d, Some(inj))
            };
            let hc_ffn_up = load_t("hc_ffn_up.weight")?;
            let ple = if hp.ple_layer == Some(il) {
                Some(PleLayerWeights {
                    ple_key: load_t("ple_key.weight")?,
                    ple_value: load_t("ple_value.weight")?,
                    ple_norm_key: load_t("ple_norm_key.weight")?,
                    ple_norm_query: load_t("ple_norm_query.weight")?,
                    ple_norm_conv: load_t("ple_norm_conv.weight")?,
                    ple_conv1d: load_t("ple_conv1d.weight")?,
                })
            } else {
                None
            };
            let mixer = if hp.is_recr[il] {
                let attn_qkv_gate = if gguf.tensors.contains_key(&format!("{p}.attn_qkv_gate.weight")) {
                    load_t("attn_qkv_gate.weight")?
                } else {
                    let t = GpuTensor::load_concat(gguf, &format!("{p}.attn_qkv.weight"), &format!("{p}.attn_gate.weight"), dev)?;
                    extra_dense_bytes += t.buf.bytes;
                    t
                };
                let ssm_beta_alpha = if gguf.tensors.contains_key(&format!("{p}.ssm_beta_alpha.weight")) {
                    load_t("ssm_beta_alpha.weight")?
                } else {
                    let t = GpuTensor::load_concat(gguf, &format!("{p}.ssm_beta.weight"), &format!("{p}.ssm_alpha.weight"), dev)?;
                    extra_dense_bytes += t.buf.bytes;
                    t
                };
                MixerWeights::Gdn(GdnWeights {
                    attn_qkv_gate,
                    ssm_beta_alpha,
                    ssm_conv1d: load_t("ssm_conv1d.weight")?,
                    ssm_dt: load_t("ssm_dt.bias")?,
                    ssm_a: load_t("ssm_a")?,
                    ssm_norm: load_t("ssm_norm.weight")?,
                    ssm_out: load_t("ssm_out.weight")?,
                })
            } else {
                let qsa = if let Some((qw, qb)) = try_load_qsa(gguf, hp, &p, dev)? {
                    extra_dense_bytes += qb;
                    qsa_layers += 1;
                    qsa_w_bytes += qb;
                    Some(qw)
                } else {
                    None
                };
                MixerWeights::FullAttn(FullAttnWeights {
                    attn_q: load_t("attn_q.weight")?,
                    attn_k: load_t("attn_k.weight")?,
                    attn_v: load_t("attn_v.weight")?,
                    attn_output: load_t("attn_output.weight")?,
                    attn_q_norm: load_t("attn_q_norm.weight")?,
                    attn_k_norm: load_t("attn_k_norm.weight")?,
                    qsa,
                })
            };
            let ffn_gate_inp = load_t("ffn_gate_inp.weight")?;
            let ffn_gate_inp_shexp = load_t("ffn_gate_inp_shexp.weight")?;
            let ffn_gate_shexp = load_t("ffn_gate_shexp.weight")?;
            let ffn_up_shexp = load_t("ffn_up_shexp.weight")?;
            let ffn_down_shexp = load_t("ffn_down_shexp.weight")?;

            drop(load_t);
            cuda_dense_bytes += extra_dense_bytes;
            let mut layer_routed: usize = 0;
            for sfx in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                let (_, sl) = gguf.tensor_bytes(&format!("{p}.{sfx}"))?;
                layer_routed += sl.len();
            }
            total_routed_bytes += layer_routed;
            layer_slot_bytes.push((layer_routed / hp.n_expert).max(1));

            partial_layers.push((
                hc_attn_norm, hc_attn_down_inject, hc_attn_inject, hc_attn_up,
                hc_ffn_norm, hc_ffn_down_inject, hc_ffn_inject, hc_ffn_up,
                ple, mixer, ffn_gate_inp,
                ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp,
            ));
        }

        let output_hc_norm = GpuTensor::load(gguf, "output_hc_norm.weight", dev)?;
        let output_hc_down = GpuTensor::load(gguf, "output_hc_down.weight", dev)?;
        let output_hc_up = GpuTensor::load(gguf, "output_hc_up.weight", dev)?;
        let output = GpuTensor::load(gguf, "output.weight", dev)?;
        cuda_dense_bytes += output_hc_norm.buf.bytes + output_hc_down.buf.bytes + output_hc_up.buf.bytes + output.buf.bytes;

        // Compute exact hot-expert budget from live free hot-GPU VRAM!
        let (n_hot, avail_hot_bytes) = if hot_experts_req > 0 {
            let nh = hot_experts_req.min(hp.n_expert);
            let b: usize = layer_slot_bytes.iter().map(|&sb| sb * nh).sum();
            (nh, b)
        } else {
            let mut free_b = 0usize;
            let mut total_b = 0usize;
            cuda_check(unsafe { crate::hybrid::fc_mem_info(dev, &mut free_b, &mut total_b) }, "fc_mem_info");
            let n_full = hp.is_recr.iter().filter(|&&r| !r).count();
            let kv_row_b = if kv_q8 { 272 } else { hp.head_dim * 2 };
            let qsa_cache_total = if qsa_layers > 0 {
                let idx_blocks = max_ctx / 4;
                let per_layer = idx_blocks * hp.indexer_head_dim * 2
                    + 2 * 16 * hp.indexer_head_dim * 4
                    + 2 * 16 * 3 * 4;
                let scratch = 2 * (16 * idx_blocks * 4
                    + max_batch * hp.qsa_top_k_blocks() * 4
                    + max_batch * (hp.indexer_n_head + 1) * hp.indexer_head_dim * 4
                    + max_batch * hp.indexer_n_head * hp.indexer_head_dim * 2);
                qsa_layers * per_layer + scratch
            } else {
                0
            };
            let vram_ctx = compute_kv_vram_ctx(max_ctx);
            let kv_total = n_full * 2 * vram_ctx * hp.n_head_kv * kv_row_b + qsa_cache_total;
            // Scale VRAM reserve cleanly for larger embd/DFlash2 and max_batch > 256
            let base_res = if hp.n_embd > 2048 { 1980 } else { 1420 };
            let extra_mb = if hp.n_embd > 2048 {
                max_batch.saturating_sub(256) * 2
            } else {
                max_batch.saturating_sub(256)
            };
            let reserve = (base_res + extra_mb) * 1024 * 1024;
            let avail = free_b.saturating_sub(kv_total + reserve + if tok_embd_req_vram { tok_embd_bytes_est } else { 0 });
            let bytes_per_slot = (total_routed_bytes / hp.n_expert).max(1);
            ((avail / bytes_per_slot).min(hp.n_expert), avail)
        };

        let mut loaded_live_profile = false;
        let mut layer_hot_obs: Option<Vec<(usize, f64)>> = None;
        let profile_orders = if let Some(pp) = profile_path {
            let live_p = crate::hybrid::live_profile_path_for(pp);
            if live_p.exists() {
                match crate::hybrid::load_expert_profile_with_obs(&live_p, hp.n_layer, hp.n_expert) {
                    Ok((orders, obs)) => {
                        loaded_live_profile = true;
                        layer_hot_obs = obs;
                        Some(orders)
                    }
                    Err(e) => {
                        eprintln!("[Hybrid] Ignoring unreadable live profile {}: {e}", live_p.display());
                        let (orders, obs) = crate::hybrid::load_expert_profile_with_obs(pp, hp.n_layer, hp.n_expert)?;
                        layer_hot_obs = obs;
                        Some(orders)
                    }
                }
            } else {
                let (orders, obs) = crate::hybrid::load_expert_profile_with_obs(pp, hp.n_layer, hp.n_expert)?;
                layer_hot_obs = obs;
                Some(orders)
            }
        } else {
            None
        };

        let all_hot = n_hot >= hp.n_expert;
        let var_nhot_opt_in = std::env::var("FERRENCE_VAR_NHOT").map_or(false, |v| v == "1");
        let n_hot_per_layer: Vec<usize> = if !all_hot && hot_experts_req == 0 && var_nhot_opt_in {
            if let Some(ref obs) = layer_hot_obs {
                if let Some(var_nh) = crate::hybrid::compute_variable_layer_nhot(
                    n_hot, hp.n_expert, avail_hot_bytes, &layer_slot_bytes, obs,
                ) {
                    let mn = *var_nh.iter().min().unwrap_or(&n_hot);
                    let mx = *var_nh.iter().max().unwrap_or(&n_hot);
                    let avg = var_nh.iter().sum::<usize>() as f64 / var_nh.len().max(1) as f64;
                    println!(
                        "[Hybrid] Per-layer variable hot budget active: min={mn} max={mx} avg={avg:.1}/{0} (flat={n_hot})",
                        hp.n_expert
                    );
                    var_nh
                } else {
                    vec![n_hot; hp.n_layer]
                }
            } else {
                vec![n_hot; hp.n_layer]
            }
        } else {
            vec![n_hot; hp.n_layer]
        };
        let mut tok_fits = false;
        if all_hot {
            let mut free_now = 0usize; let mut tot_now = 0usize;
            if unsafe { crate::hybrid::fc_mem_info(dev, &mut free_now, &mut tot_now) } == 0 {
                tok_fits = free_now > total_routed_bytes + tok_embd_bytes_est + (1536 * 1024 * 1024);
            }
        }
        let tok_embd = if tok_embd_req_vram || tok_fits {
            let t = GpuTensor::load(gguf, "token_embd.weight", dev)?;
            cuda_dense_bytes += t.buf.bytes;
            t
        } else {
            let (info, slice) = gguf.tensor_bytes("token_embd.weight")?;
            let buf = DevBuf::upload_host_mapped(dev, slice);
            gguf.evict_tensor("token_embd.weight");
            println!(
                "[Hybrid] Mapped token_embd.weight ({:.1} MiB) in zero-copy host RAM -> reclaimed for hot experts!",
                buf.bytes as f64 / 1048576.0
            );
            GpuTensor { buf, dtype: info.dtype }
        };

        // Initialize HIP cold worker only when cold experts actually exist
        if !all_hot {
            crate::hybrid::hip_check(
                unsafe { crate::hybrid::fhc_init(max_batch as c_int, hp.n_embd as c_int, hp.n_ff_exp as c_int, hp.n_expert_used as c_int) },
                "fhc_init weights",
            );
        }

        let mut layers = Vec::with_capacity(hp.n_layer);
        let mut hot_exp_bytes = 0usize;
        let mut cold_exp_bytes = 0usize;
        for (il, part) in partial_layers.into_iter().enumerate() {
            let (ffn_gate_exps, ffn_up_exps, ffn_down_exps, hybrid_cold) = if all_hot {
                let p = format!("blk.{il}");
                let g = GpuTensor::load(gguf, &format!("{p}.ffn_gate_exps.weight"), dev)?;
                let u = GpuTensor::load(gguf, &format!("{p}.ffn_up_exps.weight"), dev)?;
                let d = GpuTensor::load(gguf, &format!("{p}.ffn_down_exps.weight"), dev)?;
                hot_exp_bytes += g.buf.bytes + u.buf.bytes + d.buf.bytes;
                (g, u, d, None)
            } else {
                let order_ref = profile_orders.as_ref().map(|v| v[il].as_slice());
                let (g, u, d, cold) = crate::hybrid::split_and_upload_layer_experts(
                    gguf, il, hp.n_expert, n_hot_per_layer[il], order_ref, dev, enable_profile,
                )?;
                hot_exp_bytes += g.buf.bytes + u.buf.bytes + d.buf.bytes;
                cold_exp_bytes += cold.gate_exps.bytes + cold.up_exps.bytes + cold.down_exps.bytes;
                (g, u, d, Some(cold))
            };
            layers.push(LayerWeights {
                dev,
                hc_attn_norm: part.0,
                hc_attn_down_inject: part.1,
                hc_attn_inject: part.2,
                hc_attn_up: part.3,
                hc_ffn_norm: part.4,
                hc_ffn_down_inject: part.5,
                hc_ffn_inject: part.6,
                hc_ffn_up: part.7,
                ple: part.8,
                mixer: part.9,
                ffn_gate_inp: part.10,
                ffn_gate_exps,
                ffn_up_exps,
                ffn_down_exps,
                ffn_gate_inp_shexp: part.11,
                ffn_gate_shexp: part.12,
                ffn_up_shexp: part.13,
                ffn_down_shexp: part.14,
                hybrid_cold,
            });
        }

        if qsa_layers > 0 {
            let idx_cache_mb = (qsa_layers * (max_ctx / 4) * hp.indexer_head_dim * 2) as f64 / (1024.0 * 1024.0);
            println!(
                "[QSA] Enabled native sparse attention on {qsa_layers} FullAttn layers (top_k={}, {}x4 blocks, weights={:.1} MiB, idx_k_cache={:.1} MiB)",
                hp.indexer_top_k, hp.qsa_top_k_blocks(), qsa_w_bytes as f64 / (1024.0 * 1024.0), idx_cache_mb
            );
        }
        println!(
            "Loaded HYBRID weights in {:.2}s: {} = {:.2} GiB (spine {:.2} + {}/{} hot exps {:.2}) | {} = {:.2} GiB ({}/{} cold exps){}",
            t0.elapsed().as_secs_f64(), hot_label,
            (cuda_dense_bytes + hot_exp_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
            cuda_dense_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            n_hot, hp.n_expert,
            hot_exp_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            cold_label,
            cold_exp_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            hp.n_expert - n_hot, hp.n_expert,
            if loaded_live_profile { " [ADAPTIVE LIVE PROFILE]" } else if profile_orders.is_some() { " [PROFILED HOTNESS]" } else { " [CONTIGUOUS 0..N]" },
        );

        Ok(Self {
            stage0_dev: dev,
            stage1_dev: dev,
            split_layer,
            tok_embd,
            layers,
            output_hc_norm,
            output_hc_down,
            output_hc_up,
            output,
        })
    }
}

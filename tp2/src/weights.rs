use crate::basalt_file::{BasaltModel, ModelSource};
use crate::ffi::{cuda_check, fc_device_count, fc_device_info, DevBuf, FerrenceDeviceInfo};
use crate::gguf::{GgmlType, GgufModel, Qwen4HParams};
use anyhow::Result;
use std::os::raw::c_int;
#[cfg(ferrence_tp)]
use std::rc::Rc;
use std::time::Instant;

#[cfg(ferrence_tp)]
pub const DEFAULT_KV_VRAM_CAP: usize = 262_144;

#[cfg(ferrence_tp)]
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
    fn load_gguf(gguf: &GgufModel, name: &str, dev: c_int) -> Result<Self> {
        let (info, slice) = gguf.tensor_bytes(name)?;
        let buf = DevBuf::upload(dev, slice);
        Ok(Self { buf, dtype: info.dtype })
    }
    pub fn from_bytes(dev: c_int, dtype: GgmlType, bytes: &[u8]) -> Self {
        Self { buf: DevBuf::upload(dev, bytes), dtype }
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

pub struct FullAttnWeights {
    pub attn_q: GpuTensor,
    pub attn_k: GpuTensor,
    pub attn_v: GpuTensor,
    pub attn_output: GpuTensor,
    pub attn_q_norm: GpuTensor,
    pub attn_k_norm: GpuTensor,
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
}

pub struct ModelWeights {
    pub stage0_dev: c_int,
    pub stage1_dev: c_int,
    pub split_layer: usize,
    pub tok_embd: GpuTensor,
    pub layers: Vec<LayerWeights>,
    pub output_hc_norm: GpuTensor,
    pub output_hc_down: GpuTensor,
    pub output_hc_up: GpuTensor,
    pub output: GpuTensor,
}

pub fn pick_devices() -> (c_int, c_int) {
    let n = unsafe { fc_device_count() };
    assert!(n >= 1, "No {} devices found", crate::ffi::BACKEND);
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
    infos.sort_by(|a, b| {
        (b.sm_major, b.sm_minor, b.multi_processor_count)
            .cmp(&(a.sm_major, a.sm_minor, a.multi_processor_count))
    });
    (infos[0].device_id, infos[1].device_id)
}

impl ModelWeights {
    pub fn load(model: &ModelSource, hp: &Qwen4HParams, split_layer: usize, reverse_stages: bool) -> Result<Self> {
        match model {
            ModelSource::Gguf(g) => Self::load_gguf(g, hp, split_layer, reverse_stages),
            ModelSource::Basalt(b) => Self::load_basalt(b, hp, split_layer, reverse_stages),
        }
    }

    fn load_gguf(gguf: &GgufModel, hp: &Qwen4HParams, split_layer: usize, reverse_stages: bool) -> Result<Self> {
        let t0 = Instant::now();
        let (fast_dev, slow_dev) = pick_devices();
        let (stage0_dev, stage1_dev) = if reverse_stages { (slow_dev, fast_dev) } else { (fast_dev, slow_dev) };
        let mut bytes_s0: usize = 0;
        let mut bytes_s1: usize = 0;

        let tok_embd = GpuTensor::load_gguf(gguf, "token_embd.weight", stage0_dev)?;
        bytes_s0 += tok_embd.buf.bytes;

        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let dev = if il < split_layer { stage0_dev } else { stage1_dev };
            let p = format!("blk.{il}");
            let mut lbytes = 0usize;

            let mut load_t = |suffix: &str| -> Result<GpuTensor> {
                let t = GpuTensor::load_gguf(gguf, &format!("{p}.{suffix}"), dev)?;
                lbytes += t.buf.bytes;
                Ok(t)
            };

            let hc_attn_norm = load_t("hc_attn_norm.weight")?;
            let hc_attn_down_inject = load_t("hc_attn_down_inject.weight")?;
            let hc_attn_up = load_t("hc_attn_up.weight")?;
            let hc_ffn_norm = load_t("hc_ffn_norm.weight")?;
            let hc_ffn_down_inject = load_t("hc_ffn_down_inject.weight")?;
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
                MixerWeights::Gdn(GdnWeights {
                    attn_qkv_gate: load_t("attn_qkv_gate.weight")?,
                    ssm_beta_alpha: load_t("ssm_beta_alpha.weight")?,
                    ssm_conv1d: load_t("ssm_conv1d.weight")?,
                    ssm_dt: load_t("ssm_dt.bias")?,
                    ssm_a: load_t("ssm_a")?,
                    ssm_norm: load_t("ssm_norm.weight")?,
                    ssm_out: load_t("ssm_out.weight")?,
                })
            } else {
                MixerWeights::FullAttn(FullAttnWeights {
                    attn_q: load_t("attn_q.weight")?,
                    attn_k: load_t("attn_k.weight")?,
                    attn_v: load_t("attn_v.weight")?,
                    attn_output: load_t("attn_output.weight")?,
                    attn_q_norm: load_t("attn_q_norm.weight")?,
                    attn_k_norm: load_t("attn_k_norm.weight")?,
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

            if il < split_layer { bytes_s0 += lbytes; } else { bytes_s1 += lbytes; }

            layers.push(LayerWeights {
                dev,
                hc_attn_norm,
                hc_attn_down_inject,
                hc_attn_inject: None,
                hc_attn_up,
                hc_ffn_norm,
                hc_ffn_down_inject,
                hc_ffn_inject: None,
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
            });
        }

        let output_hc_norm = GpuTensor::load_gguf(gguf, "output_hc_norm.weight", stage1_dev)?;
        let output_hc_down = GpuTensor::load_gguf(gguf, "output_hc_down.weight", stage1_dev)?;
        let output_hc_up = GpuTensor::load_gguf(gguf, "output_hc_up.weight", stage1_dev)?;
        let output = GpuTensor::load_gguf(gguf, "output.weight", stage1_dev)?;
        bytes_s1 += output_hc_norm.buf.bytes + output_hc_down.buf.bytes + output_hc_up.buf.bytes + output.buf.bytes;

        println!(
            "Loaded GGUF weights in {:.2}s: Stage0 (GPU {}, layers 0..{}) = {:.2} GiB | Stage1 (GPU {}, layers {}..{}+head) = {:.2} GiB",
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

    fn load_basalt(b: &BasaltModel, hp: &Qwen4HParams, split_layer: usize, reverse_stages: bool) -> Result<Self> {
        let t0 = Instant::now();
        let (fast_dev, slow_dev) = pick_devices();
        let (stage0_dev, stage1_dev) = if reverse_stages { (slow_dev, fast_dev) } else { (fast_dev, slow_dev) };
        let mut bytes_s0: usize = 0;
        let mut bytes_s1: usize = 0;

        let (tok_dt, tok_raw) = b.gguf_tensor_bytes("token_embd.weight")?;
        let tok_embd = GpuTensor::from_bytes(stage0_dev, tok_dt, tok_raw);
        bytes_s0 += tok_embd.buf.bytes;

        let inv_hc = 1.0f32 / (hp.hc as f32);
        let qkv_dim = (2 * hp.ssm_n_group + hp.ssm_dt_rank) * hp.ssm_d_state;
        let n_v = hp.ssm_dt_rank;

        // Pre-unpack NVFP4 experts across CPU cores in batches of 8 layers so upload is blazing fast
        let mut layers = Vec::with_capacity(hp.n_layer);
        for chunk_start in (0..hp.n_layer).step_by(8) {
            let chunk_end = (chunk_start + 8).min(hp.n_layer);
            let packed_exps: Vec<Result<(Vec<u8>, Vec<u8>, Vec<u8>)>> = std::thread::scope(|s| {
                let mut handles = Vec::new();
                for il in chunk_start..chunk_end {
                    handles.push(s.spawn(move || {
                        b.pack_nvfp4_experts(il, hp.n_embd, hp.n_ff_exp, 0..hp.n_ff_exp)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            for (offset_i, exp_res) in packed_exps.into_iter().enumerate() {
                let il = chunk_start + offset_i;
                let (g_buf, u_buf, d_buf) = exp_res?;
                let dev = if il < split_layer { stage0_dev } else { stage1_dev };
                let p = format!("blk.{il}");
                let lbytes = std::cell::Cell::new(0usize);
                let add_b = |n: usize| lbytes.set(lbytes.get() + n);

                let load_dense = |suffix: &str| -> Result<GpuTensor> {
                    let (dt, raw) = b.dense_bytes(&format!("{p}.{suffix}"))?;
                    let t = GpuTensor::from_bytes(dev, dt, raw);
                    add_b(t.buf.bytes);
                    Ok(t)
                };
                let load_hc_fp8 = |suffix: &str| -> Result<GpuTensor> {
                    let raw = b.pack_hc_fp8(&format!("{p}.{suffix}"))?;
                    let t = GpuTensor::from_bytes(dev, GgmlType::RowFp8, &raw);
                    add_b(t.buf.bytes);
                    Ok(t)
                };
                let load_i8 = |suffix: &str| -> Result<GpuTensor> {
                    let raw = b.pack_dense_i8_full(&format!("{p}.{suffix}"))?;
                    let t = GpuTensor::from_bytes(dev, GgmlType::RowI8, &raw);
                    add_b(t.buf.bytes);
                    Ok(t)
                };

                let hc_attn_norm = load_dense("hc_attn_norm.weight")?;
                let hc_attn_down_inject = load_hc_fp8("hc_attn_down.weight")?;
                let hc_attn_inject_raw = b.dense_bf16_scaled(&format!("{p}.hc_attn_inject.weight"), inv_hc)?;
                let hc_attn_inject = GpuTensor::from_bytes(dev, GgmlType::Bf16, &hc_attn_inject_raw);
                add_b(hc_attn_inject.buf.bytes);
                let hc_attn_up = load_hc_fp8("hc_attn_up.weight")?;

                let hc_ffn_norm = load_dense("hc_ffn_norm.weight")?;
                let hc_ffn_down_inject = load_hc_fp8("hc_ffn_down.weight")?;
                let hc_ffn_inject_raw = b.dense_bf16_scaled(&format!("{p}.hc_ffn_inject.weight"), inv_hc)?;
                let hc_ffn_inject = GpuTensor::from_bytes(dev, GgmlType::Bf16, &hc_ffn_inject_raw);
                add_b(hc_ffn_inject.buf.bytes);
                let hc_ffn_up = load_hc_fp8("hc_ffn_up.weight")?;

                let ple = if hp.ple_layer == Some(il) {
                    Some(PleLayerWeights {
                        ple_key: load_dense("ple_key.weight")?,
                        ple_value: load_dense("ple_value.weight")?,
                        ple_norm_key: load_dense("ple_norm_key.weight")?,
                        ple_norm_query: load_dense("ple_norm_query.weight")?,
                        ple_norm_conv: load_dense("ple_norm_conv.weight")?,
                        ple_conv1d: load_dense("ple_conv1d.weight")?,
                    })
                } else {
                    None
                };

                let mixer = if hp.is_recr[il] {
                    let qkv_name = format!("{p}.attn_qkv.weight");
                    let gate_name = format!("{p}.attn_gate.weight");
                    let qkvg_raw = b.pack_dense_i8_concat(
                        &[(&qkv_name, 0..qkv_dim), (&gate_name, 0..hp.ssm_d_inner)],
                        0..hp.n_embd,
                    )?;
                    let attn_qkv_gate = GpuTensor::from_bytes(dev, GgmlType::RowI8, &qkvg_raw);
                    add_b(attn_qkv_gate.buf.bytes);

                    let beta_name = format!("{p}.ssm_beta.weight");
                    let alpha_name = format!("{p}.ssm_alpha.weight");
                    let ba_raw = b.concat_dense_bf16(&[(&beta_name, 0..n_v), (&alpha_name, 0..n_v)])?;
                    let ssm_beta_alpha = GpuTensor::from_bytes(dev, GgmlType::Bf16, &ba_raw);
                    add_b(ssm_beta_alpha.buf.bytes);

                    MixerWeights::Gdn(GdnWeights {
                        attn_qkv_gate,
                        ssm_beta_alpha,
                        ssm_conv1d: load_dense("ssm_conv1d.weight")?,
                        ssm_dt: load_dense("ssm_dt.bias")?,
                        ssm_a: load_dense("ssm_a")?,
                        ssm_norm: load_dense("ssm_norm.weight")?,
                        ssm_out: load_i8("ssm_out.weight")?,
                    })
                } else {
                    MixerWeights::FullAttn(FullAttnWeights {
                        attn_q: load_i8("attn_q.weight")?,
                        attn_k: load_i8("attn_k.weight")?,
                        attn_v: load_i8("attn_v.weight")?,
                        attn_output: load_i8("attn_output.weight")?,
                        attn_q_norm: load_dense("attn_q_norm.weight")?,
                        attn_k_norm: load_dense("attn_k_norm.weight")?,
                    })
                };

                let ffn_gate_inp = load_dense("ffn_gate_inp.weight")?;
                let ffn_gate_exps = GpuTensor::from_bytes(dev, GgmlType::Nvfp4, &g_buf);
                let ffn_up_exps = GpuTensor::from_bytes(dev, GgmlType::Nvfp4, &u_buf);
                let ffn_down_exps = GpuTensor::from_bytes(dev, GgmlType::Nvfp4, &d_buf);
                add_b(ffn_gate_exps.buf.bytes + ffn_up_exps.buf.bytes + ffn_down_exps.buf.bytes);

                let shexp_inp_raw = b.dense_as_f32_bytes(&format!("{p}.ffn_gate_inp_shexp.weight"), 1.0)?;
                let ffn_gate_inp_shexp = GpuTensor::from_bytes(dev, GgmlType::F32, &shexp_inp_raw);
                add_b(ffn_gate_inp_shexp.buf.bytes);

                let ffn_gate_shexp = load_i8("ffn_gate_shexp.weight")?;
                let ffn_up_shexp = load_i8("ffn_up_shexp.weight")?;
                let ffn_down_shexp = load_i8("ffn_down_shexp.weight")?;

                if il < split_layer { bytes_s0 += lbytes.get(); } else { bytes_s1 += lbytes.get(); }

                layers.push(LayerWeights {
                    dev,
                    hc_attn_norm,
                    hc_attn_down_inject,
                    hc_attn_inject: Some(hc_attn_inject),
                    hc_attn_up,
                    hc_ffn_norm,
                    hc_ffn_down_inject,
                    hc_ffn_inject: Some(hc_ffn_inject),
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
                });
            }
        }

        let (ohn_dt, ohn_raw) = b.dense_bytes("output_hc_norm.weight")?;
        let output_hc_norm = GpuTensor::from_bytes(stage1_dev, ohn_dt, ohn_raw);
        let output_hc_down = GpuTensor::from_bytes(stage1_dev, GgmlType::RowFp8, &b.pack_hc_fp8("output_hc_down.weight")?);
        let output_hc_up = GpuTensor::from_bytes(stage1_dev, GgmlType::RowFp8, &b.pack_hc_fp8("output_hc_up.weight")?);
        let output = GpuTensor::from_bytes(stage1_dev, GgmlType::RowI8, &b.pack_head_i8(0..hp.n_vocab)?);
        bytes_s1 += output_hc_norm.buf.bytes + output_hc_down.buf.bytes + output_hc_up.buf.bytes + output.buf.bytes;

        println!(
            "Loaded Basalt NVFP4 weights in {:.2}s: Stage0 (GPU {}, layers 0..{}) = {:.2} GiB | Stage1 (GPU {}, layers {}..{}+head) = {:.2} GiB",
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
}

#[cfg(ferrence_tp)]
pub struct Tp2Weights {
    pub devs: [c_int; 2],
    pub tok_embd: [Rc<GpuTensor>; 2],
    pub layers: [Vec<LayerWeights>; 2],
    pub output_hc_norm: [GpuTensor; 2],
    pub output_hc_down: [GpuTensor; 2],
    pub output_hc_up: [GpuTensor; 2],
    /// Rank 0 holds all rows for DFlash. Target inference uses the first
    /// shard on rank 0 and the contiguous remainder on rank 1.
    pub output_r0_full: GpuTensor,
    pub output_r1_shard: GpuTensor,
    pub vocab_rows: [usize; 2],
}

#[cfg(ferrence_tp)]
// Move whole strides of k_topk16_strided_f32 so every token that stays on
// rank 1 keeps its candidate group. The default stays balanced.
fn head_shards(vocab: usize, rank0_percent: usize) -> [usize; 2] {
    const STRIDE: usize = 256 * crate::engine::TOPK_BLOCKS;
    let half = vocab / 2;
    let desired = vocab * rank0_percent.clamp(50, 75) / 100;
    let extra = ((desired - half + STRIDE / 2) / STRIDE) * STRIDE;
    let first = if half + extra < vocab { half + extra } else { half };
    [first, vocab - first]
}

#[cfg(ferrence_tp)]
#[test]
fn head_partition_covers_the_vocabulary_without_changing_strided_groups() {
    assert_eq!(head_shards(248320, 60), [148736, 99584]);
    for n in [16384, 248320, 256000] {
        assert_eq!(head_shards(n, 50)[0], n / 2);
        for pct in 50..=75 {
            let [a, b] = head_shards(n, pct);
            assert_eq!(a + b, n);
            assert!(a >= n / 2 && b > 0);
            assert_eq!((a - n / 2) % 8192, 0);
        }
    }
}

#[cfg(ferrence_tp)]
impl Tp2Weights {
    pub fn load_basalt(b: &BasaltModel, hp: &Qwen4HParams) -> Result<Self> {
        let t0 = Instant::now();
        let (dev0, dev1) = pick_devices();
        if dev0 == dev1 {
            anyhow::bail!("--tp 2 requires 2 CUDA GPUs");
        }
        let devs = [dev0, dev1];
        let mut bytes_per_dev = [0usize; 2];

        let (tok_dt, tok_raw) = b.gguf_tensor_bytes("token_embd.weight")?;
        let tok_embd = [
            Rc::new(GpuTensor::from_bytes(dev0, tok_dt, tok_raw)),
            Rc::new(GpuTensor::from_bytes(dev1, tok_dt, tok_raw)),
        ];
        bytes_per_dev[0] += tok_embd[0].buf.bytes;
        bytes_per_dev[1] += tok_embd[1].buf.bytes;

        let inv_hc = 1.0f32 / (hp.hc as f32);
        let hd_s = hp.ssm_d_state; // 128
        let nk_half = hp.ssm_n_group / 2; // 8
        let nv_q = hp.ssm_dt_rank / 4; // 8
        let k_off = hp.ssm_n_group * hd_s; // 2048
        let v_off = 2 * hp.ssm_n_group * hd_s; // 4096
        let inter_half = hp.n_ff_exp / 2; // 256
        let shexp_half = hp.n_ff_shexp / 2; // 256
        let nh_half = hp.n_head / 2; // 8
        let nkv_half = hp.n_head_kv / 2; // 1
        let q_half_rows = nh_half * 2 * hp.head_dim; // 4096
        let kv_half_rows = nkv_half * hp.head_dim; // 256
        let attn_out_half_cols = nh_half * hp.head_dim; // 2048

        b.prewarm_ple();
        let mut layers0 = Vec::with_capacity(hp.n_layer);
        let mut layers1 = Vec::with_capacity(hp.n_layer);

        // Unpack NVFP4 experts in parallel chunks of 8 layers (both halves per layer)
        for chunk_start in (0..hp.n_layer).step_by(8) {
            let chunk_end = (chunk_start + 8).min(hp.n_layer);
            let packed_exps: Vec<Result<((Vec<u8>, Vec<u8>, Vec<u8>), (Vec<u8>, Vec<u8>, Vec<u8>))>> =
                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for il in chunk_start..chunk_end {
                        handles.push(s.spawn(move || {
                            let r0 = b.pack_nvfp4_experts(il, hp.n_embd, hp.n_ff_exp, 0..inter_half)?;
                            let r1 = b.pack_nvfp4_experts(il, hp.n_embd, hp.n_ff_exp, inter_half..hp.n_ff_exp)?;
                            Ok((r0, r1))
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });

            for (offset_i, exp_res) in packed_exps.into_iter().enumerate() {
                let il = chunk_start + offset_i;
                let ((g0, u0, d0), (g1, u1, d1)) = exp_res?;
                let p = format!("blk.{il}");

                // Prepare replicated CPU buffers once for both GPUs
                let (hc_an_dt, hc_an_raw) = b.dense_bytes(&format!("{p}.hc_attn_norm.weight"))?;
                let hc_ad_raw = b.pack_hc_fp8(&format!("{p}.hc_attn_down.weight"))?;
                let hc_ai_raw = b.dense_bf16_scaled(&format!("{p}.hc_attn_inject.weight"), inv_hc)?;
                let hc_au_raw = b.pack_hc_fp8(&format!("{p}.hc_attn_up.weight"))?;
                let (hc_fn_dt, hc_fn_raw) = b.dense_bytes(&format!("{p}.hc_ffn_norm.weight"))?;
                let hc_fd_raw = b.pack_hc_fp8(&format!("{p}.hc_ffn_down.weight"))?;
                let hc_fi_raw = b.dense_bf16_scaled(&format!("{p}.hc_ffn_inject.weight"), inv_hc)?;
                let hc_fu_raw = b.pack_hc_fp8(&format!("{p}.hc_ffn_up.weight"))?;
                let (rtr_dt, rtr_raw) = b.dense_bytes(&format!("{p}.ffn_gate_inp.weight"))?;
                let shexp_inp_raw = b.dense_as_f32_bytes(&format!("{p}.ffn_gate_inp_shexp.weight"), 1.0)?;

                let exp_bufs = [(g0, u0, d0), (g1, u1, d1)];

                for (rank, (gb, ub, db)) in exp_bufs.into_iter().enumerate() {
                    let dev = devs[rank];
                    let mut lbytes = 0usize;
                    let mut mk = |dt: GgmlType, raw: &[u8]| -> GpuTensor {
                        let t = GpuTensor::from_bytes(dev, dt, raw);
                        lbytes += t.buf.bytes;
                        t
                    };

                    let hc_attn_norm = mk(hc_an_dt, hc_an_raw);
                    let hc_attn_down_inject = mk(GgmlType::RowFp8, &hc_ad_raw);
                    let hc_attn_inject = mk(GgmlType::Bf16, &hc_ai_raw);
                    let hc_attn_up = mk(GgmlType::RowFp8, &hc_au_raw);
                    let hc_ffn_norm = mk(hc_fn_dt, hc_fn_raw);
                    let hc_ffn_down_inject = mk(GgmlType::RowFp8, &hc_fd_raw);
                    let hc_ffn_inject = mk(GgmlType::Bf16, &hc_fi_raw);
                    let hc_ffn_up = mk(GgmlType::RowFp8, &hc_fu_raw);

                    let ple = if hp.ple_layer == Some(il) {
                        let (pk_dt, pk_raw) = b.dense_bytes(&format!("{p}.ple_key.weight"))?;
                        let (pv_dt, pv_raw) = b.dense_bytes(&format!("{p}.ple_value.weight"))?;
                        let (pnk_dt, pnk_raw) = b.dense_bytes(&format!("{p}.ple_norm_key.weight"))?;
                        let (pnq_dt, pnq_raw) = b.dense_bytes(&format!("{p}.ple_norm_query.weight"))?;
                        let (pnc_dt, pnc_raw) = b.dense_bytes(&format!("{p}.ple_norm_conv.weight"))?;
                        let (pc_dt, pc_raw) = b.dense_bytes(&format!("{p}.ple_conv1d.weight"))?;
                        Some(PleLayerWeights {
                            ple_key: mk(pk_dt, pk_raw),
                            ple_value: mk(pv_dt, pv_raw),
                            ple_norm_key: mk(pnk_dt, pnk_raw),
                            ple_norm_query: mk(pnq_dt, pnq_raw),
                            ple_norm_conv: mk(pnc_dt, pnc_raw),
                            ple_conv1d: mk(pc_dt, pc_raw),
                        })
                    } else {
                        None
                    };

                    let mixer = if hp.is_recr[il] {
                        // GDN: h_qk = h % n_k_heads (16).
                        // Rank 0: Q/K heads 0..8, V/gate/beta/alpha/dt/a/ssm_out heads [0..8, 16..24]
                        // Rank 1: Q/K heads 8..16, V/gate/beta/alpha/dt/a/ssm_out heads [8..16, 24..32]
                        let q_r = (rank * nk_half * hd_s)..((rank + 1) * nk_half * hd_s);
                        let k_r = (k_off + rank * nk_half * hd_s)..(k_off + (rank + 1) * nk_half * hd_s);
                        let v0_h = (rank * nv_q)..((rank + 1) * nv_q);
                        let v1_h = (2 * nv_q + rank * nv_q)..(2 * nv_q + (rank + 1) * nv_q);
                        let v0_r = (v_off + v0_h.start * hd_s)..(v_off + v0_h.end * hd_s);
                        let v1_r = (v_off + v1_h.start * hd_s)..(v_off + v1_h.end * hd_s);
                        let g0_r = (v0_h.start * hd_s)..(v0_h.end * hd_s);
                        let g1_r = (v1_h.start * hd_s)..(v1_h.end * hd_s);

                        let qkv_name = format!("{p}.attn_qkv.weight");
                        let gate_name = format!("{p}.attn_gate.weight");
                        let qkvg_raw = b.pack_dense_i8_concat(
                            &[
                                (&qkv_name, q_r.clone()),
                                (&qkv_name, k_r.clone()),
                                (&qkv_name, v0_r.clone()),
                                (&qkv_name, v1_r.clone()),
                                (&gate_name, g0_r.clone()),
                                (&gate_name, g1_r.clone()),
                            ],
                            0..hp.n_embd,
                        )?;
                        let beta_name = format!("{p}.ssm_beta.weight");
                        let alpha_name = format!("{p}.ssm_alpha.weight");
                        let ba_raw = b.concat_dense_bf16(&[
                            (&beta_name, v0_h.clone()),
                            (&beta_name, v1_h.clone()),
                            (&alpha_name, v0_h.clone()),
                            (&alpha_name, v1_h.clone()),
                        ])?;
                        let conv_raw = b.slice_dense_f32_rows(
                            &format!("{p}.ssm_conv1d.weight"),
                            &[q_r, k_r, v0_r, v1_r],
                        )?;
                        let dt_raw = b.slice_dense_f32_rows(&format!("{p}.ssm_dt.bias"), &[v0_h.clone(), v1_h.clone()])?;
                        let a_raw = b.slice_dense_f32_rows(&format!("{p}.ssm_a"), &[v0_h, v1_h])?;
                        let (sn_dt, sn_raw) = b.dense_bytes(&format!("{p}.ssm_norm.weight"))?;
                        let ssm_out_raw = b.pack_dense_i8_col_slices(
                            &format!("{p}.ssm_out.weight"),
                            &[g0_r, g1_r],
                        )?;

                        MixerWeights::Gdn(GdnWeights {
                            attn_qkv_gate: mk(GgmlType::RowI8, &qkvg_raw),
                            ssm_beta_alpha: mk(GgmlType::Bf16, &ba_raw),
                            ssm_conv1d: mk(GgmlType::F32, &conv_raw),
                            ssm_dt: mk(GgmlType::F32, &dt_raw),
                            ssm_a: mk(GgmlType::F32, &a_raw),
                            ssm_norm: mk(sn_dt, sn_raw),
                            ssm_out: mk(GgmlType::RowI8, &ssm_out_raw),
                        })
                    } else {
                        let q_name = format!("{p}.attn_q.weight");
                        let k_name = format!("{p}.attn_k.weight");
                        let v_name = format!("{p}.attn_v.weight");
                        let o_name = format!("{p}.attn_output.weight");
                        let q_raw = b.pack_dense_i8_concat(&[(&q_name, (rank * q_half_rows)..((rank + 1) * q_half_rows))], 0..hp.n_embd)?;
                        let k_raw = b.pack_dense_i8_concat(&[(&k_name, (rank * kv_half_rows)..((rank + 1) * kv_half_rows))], 0..hp.n_embd)?;
                        let v_raw = b.pack_dense_i8_concat(&[(&v_name, (rank * kv_half_rows)..((rank + 1) * kv_half_rows))], 0..hp.n_embd)?;
                        let o_raw = b.pack_dense_i8_concat(&[(&o_name, 0..hp.n_embd)], (rank * attn_out_half_cols)..((rank + 1) * attn_out_half_cols))?;
                        let (qn_dt, qn_raw) = b.dense_bytes(&format!("{p}.attn_q_norm.weight"))?;
                        let (kn_dt, kn_raw) = b.dense_bytes(&format!("{p}.attn_k_norm.weight"))?;

                        MixerWeights::FullAttn(FullAttnWeights {
                            attn_q: mk(GgmlType::RowI8, &q_raw),
                            attn_k: mk(GgmlType::RowI8, &k_raw),
                            attn_v: mk(GgmlType::RowI8, &v_raw),
                            attn_output: mk(GgmlType::RowI8, &o_raw),
                            attn_q_norm: mk(qn_dt, qn_raw),
                            attn_k_norm: mk(kn_dt, kn_raw),
                        })
                    };

                    let ffn_gate_inp = mk(rtr_dt, rtr_raw);
                    let ffn_gate_exps = mk(GgmlType::Nvfp4, &gb);
                    let ffn_up_exps = mk(GgmlType::Nvfp4, &ub);
                    let ffn_down_exps = mk(GgmlType::Nvfp4, &db);
                    let ffn_gate_inp_shexp = mk(GgmlType::F32, &shexp_inp_raw);

                    let sh_g_name = format!("{p}.ffn_gate_shexp.weight");
                    let sh_u_name = format!("{p}.ffn_up_shexp.weight");
                    let sh_d_name = format!("{p}.ffn_down_shexp.weight");
                    let sh_r = (rank * shexp_half)..((rank + 1) * shexp_half);
                    let sh_g_raw = b.pack_dense_i8_concat(&[(&sh_g_name, sh_r.clone())], 0..hp.n_embd)?;
                    let sh_u_raw = b.pack_dense_i8_concat(&[(&sh_u_name, sh_r.clone())], 0..hp.n_embd)?;
                    let sh_d_raw = b.pack_dense_i8_concat(&[(&sh_d_name, 0..hp.n_embd)], sh_r)?;

                    let ffn_gate_shexp = mk(GgmlType::RowI8, &sh_g_raw);
                    let ffn_up_shexp = mk(GgmlType::RowI8, &sh_u_raw);
                    let ffn_down_shexp = mk(GgmlType::RowI8, &sh_d_raw);

                    bytes_per_dev[rank] += lbytes;

                    let lw = LayerWeights {
                        dev,
                        hc_attn_norm,
                        hc_attn_down_inject,
                        hc_attn_inject: Some(hc_attn_inject),
                        hc_attn_up,
                        hc_ffn_norm,
                        hc_ffn_down_inject,
                        hc_ffn_inject: Some(hc_ffn_inject),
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
                    };
                    if rank == 0 { layers0.push(lw); } else { layers1.push(lw); }
                }
            }
        }

        let (ohn_dt, ohn_raw) = b.dense_bytes("output_hc_norm.weight")?;
        let ohd_raw = b.pack_hc_fp8("output_hc_down.weight")?;
        let ohu_raw = b.pack_hc_fp8("output_hc_up.weight")?;
        anyhow::ensure!(hp.n_vocab >= 2 && hp.n_vocab % 2 == 0, "expected a nonempty, even TP vocabulary");
        let share = std::env::var("FERRENCE_TP_HEAD_PERCENT").ok()
            .and_then(|s| s.parse().ok()).filter(|n| (50..=75).contains(n)).unwrap_or(50);
        let vocab_rows = head_shards(hp.n_vocab, share);
        let head_full_raw = b.pack_head_i8(0..hp.n_vocab)?;
        let head_r1_raw = b.pack_head_i8(vocab_rows[0]..hp.n_vocab)?;

        let output_hc_norm = [
            GpuTensor::from_bytes(dev0, ohn_dt, ohn_raw),
            GpuTensor::from_bytes(dev1, ohn_dt, ohn_raw),
        ];
        let output_hc_down = [
            GpuTensor::from_bytes(dev0, GgmlType::RowFp8, &ohd_raw),
            GpuTensor::from_bytes(dev1, GgmlType::RowFp8, &ohd_raw),
        ];
        let output_hc_up = [
            GpuTensor::from_bytes(dev0, GgmlType::RowFp8, &ohu_raw),
            GpuTensor::from_bytes(dev1, GgmlType::RowFp8, &ohu_raw),
        ];
        let output_r0_full = GpuTensor::from_bytes(dev0, GgmlType::RowI8, &head_full_raw);
        let output_r1_shard = GpuTensor::from_bytes(dev1, GgmlType::RowI8, &head_r1_raw);

        bytes_per_dev[0] += output_hc_norm[0].buf.bytes + output_hc_down[0].buf.bytes + output_hc_up[0].buf.bytes + output_r0_full.buf.bytes;
        bytes_per_dev[1] += output_hc_norm[1].buf.bytes + output_hc_down[1].buf.bytes + output_hc_up[1].buf.bytes + output_r1_shard.buf.bytes;

        println!(
            "Loaded TP=2 Basalt NVFP4 weights in {:.2}s: Rank0 (GPU {}, all {} layers+head) = {:.2} GiB | Rank1 (GPU {}, all {} layers+head shard) = {:.2} GiB. Target head rows {}/{}",
            t0.elapsed().as_secs_f64(),
            dev0, hp.n_layer, bytes_per_dev[0] as f64 / 1073741824.0,
            dev1, hp.n_layer, bytes_per_dev[1] as f64 / 1073741824.0,
            vocab_rows[0], vocab_rows[1],
        );

        Ok(Self {
            devs,
            tok_embd,
            layers: [layers0, layers1],
            output_hc_norm,
            output_hc_down,
            output_hc_up,
            output_r0_full,
            output_r1_shard,
            vocab_rows,
        })
    }
}

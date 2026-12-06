use crate::ffi::{cuda_check, fc_device_count, fc_device_info, DevBuf, FerrenceDeviceInfo};
use crate::gguf::{GgmlType, GgufModel, Qwen4HParams};
use anyhow::Result;
use std::os::raw::c_int;
use std::time::Instant;

pub struct GpuTensor {
    pub buf: DevBuf,
    pub dtype: GgmlType,
}

impl GpuTensor {
    fn load(gguf: &GgufModel, name: &str, dev: c_int) -> Result<Self> {
        let (info, slice) = gguf.tensor_bytes(name)?;
        let buf = DevBuf::upload(dev, slice);
        Ok(Self { buf, dtype: info.dtype })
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
    pub hc_attn_up: GpuTensor,
    pub hc_ffn_norm: GpuTensor,
    pub hc_ffn_down_inject: GpuTensor,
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
        for il in 0..hp.n_layer {
            let dev = if il < split_layer { stage0_dev } else { stage1_dev };
            let p = format!("blk.{il}");
            let mut lbytes = 0usize;

            let mut load_t = |suffix: &str| -> Result<GpuTensor> {
                let t = GpuTensor::load(gguf, &format!("{p}.{suffix}"), dev)?;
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
                hc_attn_up,
                hc_ffn_norm,
                hc_ffn_down_inject,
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

        let output_hc_norm = GpuTensor::load(gguf, "output_hc_norm.weight", stage1_dev)?;
        let output_hc_down = GpuTensor::load(gguf, "output_hc_down.weight", stage1_dev)?;
        let output_hc_up = GpuTensor::load(gguf, "output_hc_up.weight", stage1_dev)?;
        let output = GpuTensor::load(gguf, "output.weight", stage1_dev)?;
        bytes_s1 += output_hc_norm.buf.bytes + output_hc_down.buf.bytes + output_hc_up.buf.bytes + output.buf.bytes;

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
}

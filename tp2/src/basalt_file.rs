#![allow(dead_code)]
use crate::gguf::{GgmlType, GgufModel, Qwen4HParams};
use crate::tokenizer::BpeTokenizer;
use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::path::Path;

const BASALT_MAGIC: &[u8; 8] = b"BASALTMF";

#[derive(Debug, Clone)]
pub struct SectionRange {
    pub offset: usize,
    pub bytes: usize,
}

#[derive(Debug, Clone)]
pub struct DenseEntry {
    pub dtype: GgmlType,
    pub src_off: usize,
    pub src_bytes: usize,
    pub ne0: usize,
    pub ne1: usize,
}

#[derive(Debug, Clone)]
pub struct DenseI8Entry {
    pub offset: usize,
    pub k_in: usize,
    pub n_out: usize,
    pub scales_offset: usize,
}

#[derive(Debug, Clone)]
pub struct HcFp8Entry {
    pub rows: usize,
    pub cols: usize,
    pub codes: usize,
    pub scales: usize,
}

#[derive(Debug, Clone)]
pub struct HeadI8Entry {
    pub k_in: usize,
    pub n_out: usize,
    pub scales_offset: usize,
}

#[derive(Debug, Clone)]
pub struct GgufSecTensor {
    pub dtype: GgmlType,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub bytes: usize,
}

#[derive(Debug, Clone)]
pub struct ExpertLayerLayout {
    pub layer: usize,
    pub gu_type: u32,
    pub d_type: u32,
    pub offset: usize,
    pub blob_bytes: usize,
}

pub struct BasaltModel {
    pub mmap: Mmap,
    pub sections: HashMap<String, SectionRange>,
    pub meta: Value,
    pub dense_index: HashMap<String, DenseEntry>,
    pub dense_i8: HashMap<String, DenseI8Entry>,
    pub hc_fp8: HashMap<String, HcFp8Entry>,
    pub head_i8: Option<HeadI8Entry>,
    pub gguf_tensors: HashMap<String, GgufSecTensor>,
    pub expert_layers: Vec<ExpertLayerLayout>,
    pub n_experts: usize,
}

impl BasaltModel {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 64 {
            bail!("{} is too small for a .basalt file", path.display());
        }
        if &mmap[0..8] != BASALT_MAGIC {
            bail!("{} has invalid .basalt magic", path.display());
        }
        let version = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
        if version != 2 {
            bail!("unsupported .basalt version {version} (expected 2)");
        }
        let n_sections = u32::from_le_bytes(mmap[12..16].try_into().unwrap()) as usize;
        let file_bytes = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
        if file_bytes != mmap.len() {
            bail!(".basalt file truncated: header says {file_bytes}, actual {}", mmap.len());
        }

        let mut sections = HashMap::with_capacity(n_sections);
        for i in 0..n_sections {
            let base = 64 + i * 128;
            let name_raw = &mmap[base..base + 64];
            let nul = name_raw.iter().position(|&b| b == 0).unwrap_or(64);
            let name = std::str::from_utf8(&name_raw[..nul])?.to_string();
            let offset = u64::from_le_bytes(mmap[base + 64..base + 72].try_into().unwrap()) as usize;
            let bytes = u64::from_le_bytes(mmap[base + 72..base + 80].try_into().unwrap()) as usize;
            if offset + bytes > mmap.len() {
                bail!("section {name} exceeds file length");
            }
            sections.insert(name, SectionRange { offset, bytes });
        }

        let meta_sec = sections.get("meta").ok_or_else(|| anyhow!("missing meta section"))?;
        let meta: Value = serde_json::from_slice(&mmap[meta_sec.offset..meta_sec.offset + meta_sec.bytes])
            .context("parsing .basalt meta JSON")?;

        // Parse dense.index
        let mut dense_index = HashMap::new();
        if let Some(sec) = sections.get("dense.index") {
            let txt = std::str::from_utf8(&mmap[sec.offset..sec.offset + sec.bytes])?;
            for line in txt.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let p: Vec<&str> = line.split_whitespace().collect();
                if p.len() < 9 {
                    continue;
                }
                let kind: u32 = p[2].parse()?;
                let src_off: usize = p[3].parse()?;
                let src_bytes: usize = p[4].parse()?;
                let ne0: usize = p[7].parse()?;
                let ne1: usize = p[8].parse()?;
                if kind == 0 || src_bytes == 0 {
                    continue;
                }
                let dtype = match kind {
                    2 => GgmlType::F32,
                    4 => GgmlType::Bf16,
                    5 => GgmlType::F16,
                    other => bail!("unsupported dense.index kind {other} for {}", p[0]),
                };
                dense_index.insert(
                    p[0].to_string(),
                    DenseEntry { dtype, src_off, src_bytes, ne0, ne1 },
                );
            }
        }

        // Parse meta.dense_i8
        let mut dense_i8 = HashMap::new();
        if let Some(tmap) = meta.get("dense_i8").and_then(|v| v.get("tensors")).and_then(|v| v.as_object()) {
            for (name, rec) in tmap {
                dense_i8.insert(
                    name.clone(),
                    DenseI8Entry {
                        offset: rec["offset"].as_u64().ok_or_else(|| anyhow!("dense_i8 {name} offset"))? as usize,
                        k_in: rec["in"].as_u64().ok_or_else(|| anyhow!("dense_i8 {name} in"))? as usize,
                        n_out: rec["out"].as_u64().ok_or_else(|| anyhow!("dense_i8 {name} out"))? as usize,
                        scales_offset: rec["scales_offset"].as_u64().ok_or_else(|| anyhow!("dense_i8 {name} scales_offset"))? as usize,
                    },
                );
            }
        }

        // Parse meta.hc_fp8
        let mut hc_fp8 = HashMap::new();
        if let Some(tmap) = meta.get("hc_fp8").and_then(|v| v.get("tensors")).and_then(|v| v.as_object()) {
            for (name, rec) in tmap {
                hc_fp8.insert(
                    name.clone(),
                    HcFp8Entry {
                        rows: rec["rows"].as_u64().ok_or_else(|| anyhow!("hc_fp8 {name} rows"))? as usize,
                        cols: rec["cols"].as_u64().ok_or_else(|| anyhow!("hc_fp8 {name} cols"))? as usize,
                        codes: rec["codes"].as_u64().ok_or_else(|| anyhow!("hc_fp8 {name} codes"))? as usize,
                        scales: rec["scales"].as_u64().ok_or_else(|| anyhow!("hc_fp8 {name} scales"))? as usize,
                    },
                );
            }
        }

        // Parse meta.head_i8
        let head_i8 = if let Some(rec) = meta.get("head_i8") {
            Some(HeadI8Entry {
                k_in: rec["in"].as_u64().ok_or_else(|| anyhow!("head_i8 in"))? as usize,
                n_out: rec["out"].as_u64().ok_or_else(|| anyhow!("head_i8 out"))? as usize,
                scales_offset: rec["scales_offset"].as_u64().ok_or_else(|| anyhow!("head_i8 scales_offset"))? as usize,
            })
        } else {
            None
        };

        // Parse meta.tensors (in `gguf` section)
        let mut gguf_tensors = HashMap::new();
        if let Some(tmap) = meta.get("tensors").and_then(|v| v.as_object()) {
            for (name, rec) in tmap {
                let type_id = rec["type_id"].as_u64().ok_or_else(|| anyhow!("meta.tensors {name} type_id"))? as u32;
                let dtype = match GgmlType::from_u32(type_id) {
                    Ok(dt) => dt,
                    Err(_) => continue,
                };
                let shape = rec["shape"]
                    .as_array()
                    .ok_or_else(|| anyhow!("meta.tensors {name} shape"))?
                    .iter()
                    .map(|x| x.as_u64().unwrap() as usize)
                    .collect();
                let offset = rec["offset"].as_u64().ok_or_else(|| anyhow!("meta.tensors {name} offset"))? as usize;
                let bytes = rec["bytes"].as_u64().ok_or_else(|| anyhow!("meta.tensors {name} bytes"))? as usize;
                gguf_tensors.insert(name.clone(), GgufSecTensor { dtype, shape, offset, bytes });
            }
        }

        // Parse experts.layout
        let mut expert_layers = Vec::new();
        let mut n_experts = 256usize;
        if let Some(sec) = sections.get("experts.layout") {
            let txt = std::str::from_utf8(&mmap[sec.offset..sec.offset + sec.bytes])?;
            for line in txt.lines() {
                let line = line.trim();
                if line.starts_with('#') {
                    if let Some(pos) = line.find("n_expert ") {
                        let rest = &line[pos + 9..];
                        let num: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                        if let Ok(n) = num.parse::<usize>() {
                            n_experts = n;
                        }
                    }
                    continue;
                }
                if line.is_empty() {
                    continue;
                }
                let p: Vec<&str> = line.split_whitespace().collect();
                if p.len() < 5 {
                    continue;
                }
                expert_layers.push(ExpertLayerLayout {
                    layer: p[0].parse()?,
                    gu_type: p[1].parse()?,
                    d_type: p[2].parse()?,
                    offset: p[3].parse()?,
                    blob_bytes: p[4].parse()?,
                });
            }
        }

        Ok(Self {
            mmap,
            sections,
            meta,
            dense_index,
            dense_i8,
            hc_fp8,
            head_i8,
            gguf_tensors,
            expert_layers,
            n_experts,
        })
    }

    pub fn section_bytes(&self, name: &str) -> Result<&[u8]> {
        let s = self.sections.get(name).ok_or_else(|| anyhow!("missing .basalt section {name}"))?;
        Ok(&self.mmap[s.offset..s.offset + s.bytes])
    }

    fn kv(&self, key: &str) -> Result<&Value> {
        self.meta
            .get("gguf_kv")
            .and_then(|m| m.get(key))
            .ok_or_else(|| anyhow!("missing meta.gguf_kv.{key}"))
    }

    fn kv_u32(&self, key: &str) -> Result<u32> {
        self.kv(key)?.as_u64().map(|v| v as u32).ok_or_else(|| anyhow!("{key} is not u32"))
    }

    fn kv_f32(&self, key: &str) -> Result<f32> {
        self.kv(key)?.as_f64().map(|v| v as f32).ok_or_else(|| anyhow!("{key} is not f32"))
    }

    pub fn hparams(&self) -> Result<Qwen4HParams> {
        let block_count = self.kv_u32("qwen4exp.block_count")? as usize;
        let nextn = self.kv_u32("qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
        let n_layer = block_count - nextn;
        let n_embd = self.kv_u32("qwen4exp.embedding_length")? as usize;
        let n_vocab = self
            .gguf_tensors
            .get("token_embd.weight")
            .map(|t| t.shape[1])
            .or_else(|| self.head_i8.as_ref().map(|h| h.n_out))
            .ok_or_else(|| anyhow!("cannot determine n_vocab"))?;
        let is_recr: Vec<bool> = self
            .kv("qwen4exp.attention.recurrent_layers")?
            .as_array()
            .ok_or_else(|| anyhow!("recurrent_layers not array"))?
            .iter()
            .map(|v| v.as_bool().unwrap_or(false))
            .collect();

        let ple_layers: Vec<u32> = self
            .kv("qwen4exp.ple.layers")
            .ok()
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect())
            .unwrap_or_default();
        let ple_layer = ple_layers.first().map(|&x| x as usize);

        let (ple_ngram_size, ple_heads_per_ngram, ple_n_heads, ple_head_dim, ple_conv_kernel, ple_eos_token_id, ple_multipliers, ple_head_offsets, ple_head_vocab_sizes) =
            if ple_layer.is_some() {
                let ng = self.kv_u32("qwen4exp.ple.ngram_size")? as usize;
                let hpn = self.kv_u32("qwen4exp.ple.heads_per_ngram")? as usize;
                let nh = (ng - 1) * hpn;
                let hd = self.kv_u32("qwen4exp.embedding_length_per_layer_input")? as usize;
                let ck = self.kv_u32("qwen4exp.ple.conv_kernel")? as usize;
                let peos = self.kv_u32("qwen4exp.ple.eos_token_id")? as i32;
                let mult = self.kv("qwen4exp.ple.layer_multipliers")?.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
                let offs = self.kv("qwen4exp.ple.head_offsets")?.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
                let vsz = self.kv("qwen4exp.ple.head_vocab_sizes")?.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
                (ng, hpn, nh, hd, ck, peos, mult, offs, vsz)
            } else {
                (0, 0, 0, 0, 0, 0, vec![], vec![], vec![])
            };

        Ok(Qwen4HParams {
            n_layer,
            n_layer_all: block_count,
            n_embd,
            n_vocab,
            n_head: self.kv_u32("qwen4exp.attention.head_count")? as usize,
            n_head_kv: self.kv_u32("qwen4exp.attention.head_count_kv")? as usize,
            head_dim: self.kv_u32("qwen4exp.attention.key_length")? as usize,
            rope_dim: self.kv_u32("qwen4exp.rope.dimension_count")? as usize,
            rope_freq_base: self.kv_f32("qwen4exp.rope.freq_base")?,
            rms_eps: self.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon")?,
            hc: self.kv_u32("qwen4exp.hyper_connection.count")? as usize,
            hc_low_rank: self.kv_u32("qwen4exp.hyper_connection.low_rank")? as usize,
            n_expert: self.kv_u32("qwen4exp.expert_count")? as usize,
            n_expert_used: self.kv_u32("qwen4exp.expert_used_count")? as usize,
            n_ff_exp: self.kv_u32("qwen4exp.expert_feed_forward_length")? as usize,
            n_ff_shexp: self.kv_u32("qwen4exp.expert_shared_feed_forward_length")? as usize,
            ssm_d_conv: self.kv_u32("qwen4exp.ssm.conv_kernel")? as usize,
            ssm_d_state: self.kv_u32("qwen4exp.ssm.state_size")? as usize,
            ssm_n_group: self.kv_u32("qwen4exp.ssm.group_count")? as usize,
            ssm_dt_rank: self.kv_u32("qwen4exp.ssm.time_step_rank")? as usize,
            ssm_d_inner: self.kv_u32("qwen4exp.ssm.inner_size")? as usize,
            is_recr,
            ple_layer,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            eos_token_id: self.kv_u32("tokenizer.ggml.eos_token_id").unwrap_or(248046) as i32,
        })
    }

    pub fn tokenizer(&self) -> Result<BpeTokenizer> {
        let vocab_map: HashMap<String, usize> = serde_json::from_slice(self.section_bytes("tokenizer/vocab.json")?)
            .context("parsing tokenizer/vocab.json")?;
        let n_vocab = vocab_map.values().copied().max().map(|m| m + 1).unwrap_or(0);
        let mut tokens = vec![String::new(); n_vocab];
        for (tok, id) in vocab_map {
            tokens[id] = tok;
        }
        let merges_txt = std::str::from_utf8(self.section_bytes("tokenizer/merges.txt")?)?;
        let merges: Vec<String> = merges_txt.lines().filter(|l| !l.is_empty()).map(|l| l.to_string()).collect();
        let token_types: Option<Vec<i32>> = self
            .section_bytes("tokenizer/token_type.json")
            .ok()
            .and_then(|b| serde_json::from_slice(b).ok());
        let eos_id = self.kv_u32("tokenizer.ggml.eos_token_id").unwrap_or(248046) as i32;
        BpeTokenizer::from_parts(tokens, &merges, token_types.as_deref(), eos_id)
    }

    /// Warm the mmap'd PLE table into Linux OS page cache sequentially so token lookups never stall on random 4KB NVMe faults.
    pub fn prewarm_ple(&self) {
        if let Ok((_, slice)) = self.gguf_tensor_bytes("per_layer_token_embd.weight") {
            let t0 = std::time::Instant::now();
            #[cfg(target_os = "linux")]
            unsafe {
                extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: std::os::raw::c_int) -> std::os::raw::c_int; }
                const MADV_WILLNEED: std::os::raw::c_int = 3;
                let base = slice.as_ptr() as usize;
                let aligned = base & !4095usize;
                let len = (base - aligned) + slice.len();
                let _ = madvise(aligned as *mut std::ffi::c_void, len, MADV_WILLNEED);
            }
            let n_threads = 8usize;
            let chunk = (slice.len() + n_threads - 1) / n_threads;
            let mut sum = 0u64;
            let partials: Vec<u64> = std::thread::scope(|sc| {
                let mut hs = Vec::with_capacity(n_threads);
                for tid in 0..n_threads {
                    let lo = tid * chunk;
                    let hi = (lo + chunk).min(slice.len());
                    if lo < hi {
                        let sub = &slice[lo..hi];
                        hs.push(sc.spawn(move || {
                            let mut acc = 0u64;
                            let mut off = 0usize;
                            while off < sub.len() {
                                acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(sub.as_ptr().add(off)) } as u64);
                                off += 4096;
                            }
                            acc
                        }));
                    }
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for x in partials { sum = sum.wrapping_add(x); }
            std::hint::black_box(sum);
            println!(
                "Pre-warmed PLE Engram table ({:.2} GiB) into RAM cache in {:.2}s",
                slice.len() as f64 / 1073741824.0,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    pub fn gguf_tensor_bytes(&self, name: &str) -> Result<(GgmlType, &[u8])> {
        let t = self.gguf_tensors.get(name).ok_or_else(|| anyhow!("missing gguf-section tensor {name}"))?;
        let sec = self.section_bytes("gguf")?;
        Ok((t.dtype, &sec[t.offset..t.offset + t.bytes]))
    }

    pub fn dense_bytes(&self, name: &str) -> Result<(GgmlType, &[u8])> {
        let e = self.dense_index.get(name).ok_or_else(|| anyhow!("missing dense tensor {name}"))?;
        let sec = self.section_bytes("dense")?;
        Ok((e.dtype, &sec[e.src_off..e.src_off + e.src_bytes]))
    }

    /// Read a dense tensor and convert F32/BF16/F16 to FP32 bytes (optionally scaled by `scale`).
    pub fn dense_as_f32_bytes(&self, name: &str, scale: f32) -> Result<Vec<u8>> {
        let (dt, raw) = self.dense_bytes(name)?;
        let out_f32: Vec<f32> = match dt {
            GgmlType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) * scale).collect(),
            GgmlType::Bf16 => raw.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32() * scale).collect(),
            GgmlType::F16 => raw.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32() * scale).collect(),
            other => bail!("dense_as_f32_bytes unsupported dtype {:?} for {name}", other),
        };
        let mut bytes = vec![0u8; out_f32.len() * 4];
        for (i, &v) in out_f32.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(bytes)
    }

    /// Read a dense BF16 tensor and scale by `scale` (keeping BF16).
    pub fn dense_bf16_scaled(&self, name: &str, scale: f32) -> Result<Vec<u8>> {
        let (dt, raw) = self.dense_bytes(name)?;
        if dt != GgmlType::Bf16 {
            bail!("expected BF16 for {name}, got {:?}", dt);
        }
        let mut out = vec![0u8; raw.len()];
        for (i, c) in raw.chunks_exact(2).enumerate() {
            let v = bf16::from_le_bytes([c[0], c[1]]).to_f32() * scale;
            out[2 * i..2 * i + 2].copy_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        Ok(out)
    }

    /// Concatenate two dense BF16 tensors along rows, optionally slicing rows `[row_range]` from each.
    pub fn concat_dense_bf16(&self, parts: &[(&str, Range<usize>)]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for (name, rr) in parts {
            let e = self.dense_index.get(*name).ok_or_else(|| anyhow!("missing dense tensor {name}"))?;
            if e.dtype != GgmlType::Bf16 {
                bail!("expected BF16 for {name}, got {:?}", e.dtype);
            }
            let sec = self.section_bytes("dense")?;
            let row_bytes = e.ne0 * 2;
            let raw = &sec[e.src_off..e.src_off + e.src_bytes];
            out.extend_from_slice(&raw[rr.start * row_bytes..rr.end * row_bytes]);
        }
        Ok(out)
    }

    /// Slice rows from a dense F32 tensor (e.g., ssm_conv1d [4, 8192] or 1D [32]).
    pub fn slice_dense_f32_rows(&self, name: &str, parts: &[Range<usize>]) -> Result<Vec<u8>> {
        let e = self.dense_index.get(name).ok_or_else(|| anyhow!("missing dense tensor {name}"))?;
        if e.dtype != GgmlType::F32 {
            bail!("expected F32 for {name}, got {:?}", e.dtype);
        }
        let sec = self.section_bytes("dense")?;
        let raw = &sec[e.src_off..e.src_off + e.src_bytes];
        let elem_stride = if e.ne1 == 0 { 4 } else { e.ne0 * 4 };
        let mut out = Vec::new();
        for rr in parts {
            out.extend_from_slice(&raw[rr.start * elem_stride..rr.end * elem_stride]);
        }
        Ok(out)
    }

    /// Pack one or more dense_i8 slices `[ (name, row_range), ... ]` for columns `col_range`
    /// into Ferrence `FC_TYPE_ROW_I8`: each row is `[int8 codes[k_sub], f32 scale, 12B zero pad]` (stride = k_sub + 16).
    pub fn pack_dense_i8_concat(&self, parts: &[(&str, Range<usize>)], col_range: Range<usize>) -> Result<Vec<u8>> {
        let sec = self.section_bytes("dense_i8")?;
        let k_sub = col_range.end - col_range.start;
        assert_eq!(k_sub % 16, 0, "RowI8 k_sub must be multiple of 16");
        let row_stride = k_sub + 16;
        let total_rows: usize = parts.iter().map(|(_, rr)| rr.end - rr.start).sum();
        let mut out = vec![0u8; total_rows * row_stride];
        let mut dst_row = 0usize;
        for (name, rr) in parts {
            let e = self.dense_i8.get(*name).ok_or_else(|| anyhow!("missing dense_i8 tensor {name}"))?;
            assert!(rr.end <= e.n_out && col_range.end <= e.k_in, "dense_i8 {name} slice OOB");
            let codes_base = e.offset;
            let scales_base = e.scales_offset;
            for r in rr.clone() {
                let dst = &mut out[dst_row * row_stride..(dst_row + 1) * row_stride];
                let src_c = codes_base + r * e.k_in + col_range.start;
                dst[..k_sub].copy_from_slice(&sec[src_c..src_c + k_sub]);
                let src_s = scales_base + r * 4;
                dst[k_sub..k_sub + 4].copy_from_slice(&sec[src_s..src_s + 4]);
                dst_row += 1;
            }
        }
        Ok(out)
    }

    pub fn pack_dense_i8_full(&self, name: &str) -> Result<Vec<u8>> {
        let e = self.dense_i8.get(name).ok_or_else(|| anyhow!("missing dense_i8 tensor {name}"))?;
        self.pack_dense_i8_concat(&[(name, 0..e.n_out)], 0..e.k_in)
    }

    /// Pack a dense_i8 tensor selecting one or more column ranges (e.g. GDN ssm_out V-head subsets) into FC_TYPE_ROW_I8.
    pub fn pack_dense_i8_col_slices(&self, name: &str, col_ranges: &[Range<usize>]) -> Result<Vec<u8>> {
        let e = self.dense_i8.get(name).ok_or_else(|| anyhow!("missing dense_i8 tensor {name}"))?;
        let sec = self.section_bytes("dense_i8")?;
        let k_sub: usize = col_ranges.iter().map(|cr| cr.end - cr.start).sum();
        assert_eq!(k_sub % 16, 0, "RowI8 k_sub must be multiple of 16");
        let row_stride = k_sub + 16;
        let mut out = vec![0u8; e.n_out * row_stride];
        for r in 0..e.n_out {
            let dst = &mut out[r * row_stride..(r + 1) * row_stride];
            let mut off = 0usize;
            for cr in col_ranges {
                let len = cr.end - cr.start;
                let src_c = e.offset + r * e.k_in + cr.start;
                dst[off..off + len].copy_from_slice(&sec[src_c..src_c + len]);
                off += len;
            }
            let src_s = e.scales_offset + r * 4;
            dst[k_sub..k_sub + 4].copy_from_slice(&sec[src_s..src_s + 4]);
        }
        Ok(out)
    }

    /// Pack `head_i8` rows `row_range` into `FC_TYPE_ROW_I8`.
    pub fn pack_head_i8(&self, row_range: Range<usize>) -> Result<Vec<u8>> {
        let e = self.head_i8.as_ref().ok_or_else(|| anyhow!("missing head_i8"))?;
        let sec = self.section_bytes("head_i8")?;
        assert!(row_range.end <= e.n_out);
        let k = e.k_in;
        let row_stride = k + 16;
        let n_rows = row_range.end - row_range.start;
        let mut out = vec![0u8; n_rows * row_stride];
        for (i, r) in row_range.enumerate() {
            let dst = &mut out[i * row_stride..(i + 1) * row_stride];
            let src_c = r * k;
            dst[..k].copy_from_slice(&sec[src_c..src_c + k]);
            let src_s = e.scales_offset + r * 4;
            dst[k..k + 4].copy_from_slice(&sec[src_s..src_s + 4]);
        }
        Ok(out)
    }

    pub fn has_dflash2(&self) -> bool {
        self.sections.contains_key("dflash2") && self.meta.get("dflash2").is_some()
    }

    pub fn pack_head_i8_ids(&self, ids: &[i32]) -> Result<Vec<u8>> {
        let e = self.head_i8.as_ref().ok_or_else(|| anyhow!("missing head_i8"))?;
        let sec = self.section_bytes("head_i8")?;
        let k = e.k_in;
        let row_stride = k + 16;
        let mut out = vec![0u8; ids.len() * row_stride];
        for (i, &id) in ids.iter().enumerate() {
            let r = id as usize;
            assert!(r < e.n_out);
            let dst = &mut out[i * row_stride..(i + 1) * row_stride];
            let src_c = r * k;
            dst[..k].copy_from_slice(&sec[src_c..src_c + k]);
            let src_s = e.scales_offset + r * 4;
            dst[k..k + 4].copy_from_slice(&sec[src_s..src_s + 4]);
        }
        Ok(out)
    }

    pub fn mtp_draft_vocab_ids(&self) -> Option<Vec<u32>> {
        let sec = self.section_bytes("mtp/draft_vocab").ok()?;
        let n = sec.len() / 4;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(u32::from_le_bytes(sec[i * 4..i * 4 + 4].try_into().unwrap()));
        }
        Some(out)
    }

    /// Pack `hc_fp8` tensor into `FC_TYPE_ROW_FP8`: each row is `[u8 e4m3[cols], u16 bf16_scale, 14B zero pad]` (stride = cols + 16).
    pub fn pack_hc_fp8(&self, name: &str) -> Result<Vec<u8>> {
        let e = self.hc_fp8.get(name).ok_or_else(|| anyhow!("missing hc_fp8 tensor {name}"))?;
        let sec = self.section_bytes("hc_fp8")?;
        let k = e.cols;
        assert_eq!(k % 16, 0);
        let row_stride = k + 16;
        let mut out = vec![0u8; e.rows * row_stride];
        for r in 0..e.rows {
            let dst = &mut out[r * row_stride..(r + 1) * row_stride];
            let src_c = e.codes + r * k;
            dst[..k].copy_from_slice(&sec[src_c..src_c + k]);
            let src_s = e.scales + r * 2;
            dst[k..k + 2].copy_from_slice(&sec[src_s..src_s + 2]);
        }
        Ok(out)
    }

    /// De-interleave layer `il`'s 256 NVFP4 expert blobs for intermediate range `inter_range`
    /// into separate `(gate_exps, up_exps, down_exps)` buffers in Ferrence `FC_TYPE_NVFP4` layout:
    ///   per expert: `[f32 s_mat (4B), 12B zero pad | n_rows * ((K/64)*36) bytes]`
    pub fn pack_nvfp4_experts(
        &self,
        il: usize,
        n_embd: usize,
        full_inter: usize,
        inter_range: Range<usize>,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let lay = self
            .expert_layers
            .iter()
            .find(|l| l.layer == il)
            .ok_or_else(|| anyhow!("missing experts.layout entry for layer {il}"))?;
        if lay.gu_type != 40 || lay.d_type != 40 {
            bail!("layer {il} experts are not NVFP4 (gu={}, d={})", lay.gu_type, lay.d_type);
        }
        let sec = self.section_bytes("experts")?;
        let n_exp = self.n_experts;
        let sub_inter = inter_range.end - inter_range.start;
        assert_eq!(inter_range.start % 64, 0);
        assert_eq!(sub_inter % 64, 0);

        let gu_rb = (n_embd / 64) * 36;
        let dn_full_rb = (full_inter / 64) * 36;
        let dn_sub_rb = (sub_inter / 64) * 36;
        let dn_col_byte_off = (inter_range.start / 64) * 36;

        let src_gate_bytes = full_inter * gu_rb;
        let src_up_off = src_gate_bytes;
        let src_dn_off = 2 * src_gate_bytes;
        let src_tail_off = src_dn_off + n_embd * dn_full_rb;
        assert_eq!(src_tail_off + 16, lay.blob_bytes, "NVFP4 blob_bytes mismatch");

        let dst_gu_stride = 16 + sub_inter * gu_rb;
        let dst_dn_stride = 16 + n_embd * dn_sub_rb;
        let mut gate_out = vec![0u8; n_exp * dst_gu_stride];
        let mut up_out = vec![0u8; n_exp * dst_gu_stride];
        let mut down_out = vec![0u8; n_exp * dst_dn_stride];

        for e in 0..n_exp {
            let b0 = lay.offset + e * lay.blob_bytes;
            let blob = &sec[b0..b0 + lay.blob_bytes];
            let tail = &blob[src_tail_off..src_tail_off + 16];

            // gate [inter_range, n_embd]
            let gdst = &mut gate_out[e * dst_gu_stride..(e + 1) * dst_gu_stride];
            gdst[0..4].copy_from_slice(&tail[0..4]);
            let gsrc0 = inter_range.start * gu_rb;
            gdst[16..].copy_from_slice(&blob[gsrc0..gsrc0 + sub_inter * gu_rb]);

            // up [inter_range, n_embd]
            let udst = &mut up_out[e * dst_gu_stride..(e + 1) * dst_gu_stride];
            udst[0..4].copy_from_slice(&tail[4..8]);
            let usrc0 = src_up_off + inter_range.start * gu_rb;
            udst[16..].copy_from_slice(&blob[usrc0..usrc0 + sub_inter * gu_rb]);

            // down [n_embd, inter_range]
            let ddst = &mut down_out[e * dst_dn_stride..(e + 1) * dst_dn_stride];
            ddst[0..4].copy_from_slice(&tail[8..12]);
            if dn_sub_rb == dn_full_rb {
                ddst[16..].copy_from_slice(&blob[src_dn_off..src_dn_off + n_embd * dn_full_rb]);
            } else {
                for r in 0..n_embd {
                    let s0 = src_dn_off + r * dn_full_rb + dn_col_byte_off;
                    let d0 = 16 + r * dn_sub_rb;
                    ddst[d0..d0 + dn_sub_rb].copy_from_slice(&blob[s0..s0 + dn_sub_rb]);
                }
            }
        }
        Ok((gate_out, up_out, down_out))
    }
}

pub enum ModelSource {
    Gguf(GgufModel),
    Basalt(BasaltModel),
}

impl ModelSource {
    pub fn open(path: &Path, ple_path: Option<&Path>) -> Result<Self> {
        let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic == BASALT_MAGIC {
            Ok(Self::Basalt(BasaltModel::open(path)?))
        } else {
            Ok(Self::Gguf(GgufModel::open(path, ple_path)?))
        }
    }

    pub fn is_basalt(&self) -> bool {
        matches!(self, Self::Basalt(_))
    }

    pub fn hparams(&self) -> Result<Qwen4HParams> {
        match self {
            Self::Gguf(g) => Qwen4HParams::from_gguf(g),
            Self::Basalt(b) => b.hparams(),
        }
    }

    pub fn tokenizer(&self) -> Result<BpeTokenizer> {
        match self {
            Self::Gguf(g) => BpeTokenizer::from_gguf(g),
            Self::Basalt(b) => b.tokenizer(),
        }
    }

    pub fn token_embd_bytes(&self) -> Result<(GgmlType, &[u8])> {
        match self {
            Self::Gguf(g) => {
                let (info, slice) = g.tensor_bytes("token_embd.weight")?;
                Ok((info.dtype, slice))
            }
            Self::Basalt(b) => b.gguf_tensor_bytes("token_embd.weight"),
        }
    }

    pub fn ple_table_bytes(&self) -> Result<(GgmlType, &[u8], f32)> {
        match self {
            Self::Gguf(g) => {
                let (info, slice) = g.tensor_bytes("per_layer_token_embd.weight")?;
                let scale = if let Ok((_, sb)) = g.tensor_bytes("per_layer_token_embd.scale") {
                    f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]])
                } else {
                    1.0
                };
                Ok((info.dtype, slice, scale))
            }
            Self::Basalt(b) => {
                let (dt, slice) = b.gguf_tensor_bytes("per_layer_token_embd.weight")?;
                let scale = if let Ok((_, sb)) = b.gguf_tensor_bytes("per_layer_token_embd.scale") {
                    f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]])
                } else {
                    1.0
                };
                Ok((dt, slice, scale))
            }
        }
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Gguf(g) => format!("GGUF ({} shards, {} tensors)", g.mmaps.len(), g.tensors.len()),
            Self::Basalt(b) => format!(
                "Basalt v2 ({} sections, {} dense, {} dense_i8, {} hc_fp8, {} expert layers)",
                b.sections.len(), b.dense_index.len(), b.dense_i8.len(), b.hc_fp8.len(), b.expert_layers.len()
            ),
        }
    }
}

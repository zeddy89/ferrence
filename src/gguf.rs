#![allow(dead_code)]
use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq4Nl = 20,
    Bf16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            20 => Ok(Self::Iq4Nl),
            30 => Ok(Self::Bf16),
            other => bail!("Unsupported GGML tensor type: {other}"),
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Iq4Nl => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 => 18,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Iq4Nl => 18,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    pub fn row_bytes(self, ne0: usize) -> usize {
        assert_eq!(ne0 % self.block_size(), 0, "ne0={ne0} not divisible by block_size for {:?}", self);
        (ne0 / self.block_size()) * self.type_size()
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayU32(Vec<u32>),
    ArrayI32(Vec<i32>),
    ArrayU64(Vec<u64>),
    ArrayF32(Vec<f32>),
    ArrayBool(Vec<bool>),
    ArrayStr(Vec<String>),
}

impl GgufValue {
    pub fn as_u32(&self) -> Result<u32> {
        match self {
            Self::U32(v) => Ok(*v),
            Self::I32(v) => Ok(*v as u32),
            Self::U64(v) => Ok(*v as u32),
            _ => bail!("expected u32, got {:?}", self),
        }
    }
    pub fn as_f32(&self) -> Result<f32> {
        match self {
            Self::F32(v) => Ok(*v),
            Self::F64(v) => Ok(*v as f32),
            _ => bail!("expected f32, got {:?}", self),
        }
    }
    pub fn as_str(&self) -> Result<&str> {
        match self {
            Self::Str(s) => Ok(s.as_str()),
            _ => bail!("expected string"),
        }
    }
    pub fn as_u32_vec(&self) -> Result<Vec<u32>> {
        match self {
            Self::ArrayU32(v) => Ok(v.clone()),
            Self::ArrayI32(v) => Ok(v.iter().map(|&x| x as u32).collect()),
            Self::ArrayU64(v) => Ok(v.iter().map(|&x| x as u32).collect()),
            _ => bail!("expected u32 array"),
        }
    }
    pub fn as_u64_vec(&self) -> Result<Vec<u64>> {
        match self {
            Self::ArrayU64(v) => Ok(v.clone()),
            Self::ArrayU32(v) => Ok(v.iter().map(|&x| x as u64).collect()),
            Self::ArrayI32(v) => Ok(v.iter().map(|&x| x as u64).collect()),
            _ => bail!("expected u64 array"),
        }
    }
    pub fn as_bool_vec(&self) -> Result<Vec<bool>> {
        match self {
            Self::ArrayBool(v) => Ok(v.clone()),
            _ => bail!("expected bool array"),
        }
    }
    pub fn as_str_vec(&self) -> Result<&[String]> {
        match self {
            Self::ArrayStr(v) => Ok(v.as_slice()),
            _ => bail!("expected string array"),
        }
    }
    pub fn as_i32_vec(&self) -> Result<&[i32]> {
        match self {
            Self::ArrayI32(v) => Ok(v.as_slice()),
            _ => bail!("expected i32 array"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: GgmlType,
    pub shard_idx: usize,
    pub data_offset: usize,
    pub nbytes: usize,
}

impl TensorInfo {
    pub fn nelements(&self) -> usize {
        self.dims.iter().product()
    }
}

pub struct GgufModel {
    pub mmaps: Vec<Mmap>,
    pub files: Vec<File>,
    pub kv: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            bail!("unexpected EOF at {} + {} > {}", self.pos, n, self.buf.len());
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn r_u8(&mut self) -> Result<u8> { Ok(self.read_bytes(1)?[0]) }
    fn r_i8(&mut self) -> Result<i8> { Ok(self.read_bytes(1)?[0] as i8) }
    fn r_u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn r_i16(&mut self) -> Result<i16> { Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into()?)) }
    fn r_u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn r_i32(&mut self) -> Result<i32> { Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn r_f32(&mut self) -> Result<f32> { Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into()?)) }
    fn r_u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn r_i64(&mut self) -> Result<i64> { Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn r_f64(&mut self) -> Result<f64> { Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into()?)) }
    fn r_str(&mut self) -> Result<String> {
        let len = self.r_u64()? as usize;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn r_val(&mut self, vtype: u32) -> Result<GgufValue> {
        Ok(match vtype {
            0 => GgufValue::U8(self.r_u8()?),
            1 => GgufValue::I8(self.r_i8()?),
            2 => GgufValue::U16(self.r_u16()?),
            3 => GgufValue::I16(self.r_i16()?),
            4 => GgufValue::U32(self.r_u32()?),
            5 => GgufValue::I32(self.r_i32()?),
            6 => GgufValue::F32(self.r_f32()?),
            7 => GgufValue::Bool(self.r_u8()? != 0),
            8 => GgufValue::Str(self.r_str()?),
            10 => GgufValue::U64(self.r_u64()?),
            11 => GgufValue::I64(self.r_i64()?),
            12 => GgufValue::F64(self.r_f64()?),
            9 => {
                let et = self.r_u32()?;
                let n = self.r_u64()? as usize;
                match et {
                    4 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.r_u32()?); }
                        GgufValue::ArrayU32(v)
                    }
                    5 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.r_i32()?); }
                        GgufValue::ArrayI32(v)
                    }
                    6 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.r_f32()?); }
                        GgufValue::ArrayF32(v)
                    }
                    7 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.r_u8()? != 0); }
                        GgufValue::ArrayBool(v)
                    }
                    8 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.r_str()?); }
                        GgufValue::ArrayStr(v)
                    }
                    10 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.r_u64()?); }
                        GgufValue::ArrayU64(v)
                    }
                    11 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.r_i64()? as u64); }
                        GgufValue::ArrayU64(v)
                    }
                    other => bail!("unsupported GGUF array element type {other}"),
                }
            }
            other => bail!("unsupported GGUF value type {other}"),
        })
    }
}

impl GgufModel {
    /// Load one or more GGUF files (e.g., shard 00001 + shard 00002).
    /// If `path` is a `-00001-of-NNNNN.gguf` shard, automatically discovers sibling shards!
    pub fn open(first_path: &Path, extra_ple: Option<&Path>) -> Result<Self> {
        let mut paths: Vec<PathBuf> = Vec::new();
        let name = first_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow!("invalid gguf path"))?;

        if let Some(pos) = name.find("-00001-of-") {
            let prefix = &name[..pos];
            let suffix = &name[pos + 10..]; // e.g. "00002.gguf"
            let total: usize = suffix
                .strip_suffix(".gguf")
                .unwrap_or("1")
                .parse()
                .unwrap_or(1);
            let parent = first_path.parent().unwrap_or_else(|| Path::new("."));
            for i in 1..=total {
                let p = parent.join(format!("{prefix}-{i:05}-of-{total:05}.gguf"));
                if p.exists() {
                    paths.push(p);
                }
            }
        } else {
            paths.push(first_path.to_path_buf());
        }
        if let Some(ple_p) = extra_ple {
            paths.push(ple_p.to_path_buf());
        }

        let mut mmaps = Vec::with_capacity(paths.len());
        let mut files = Vec::with_capacity(paths.len());
        let mut kv = HashMap::new();
        let mut tensors = HashMap::new();

        for (shard_idx, path) in paths.iter().enumerate() {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let mmap = unsafe { Mmap::map(&file)? };
            let mut cur = Cursor::new(&mmap);
            let magic = cur.read_bytes(4)?;
            if magic != b"GGUF" {
                bail!("not a GGUF file: {}", path.display());
            }
            let ver = cur.r_u32()?;
            if ver < 2 || ver > 3 {
                bail!("unsupported GGUF version {ver}");
            }
            let n_tensors = cur.r_u64()? as usize;
            let n_kv = cur.r_u64()? as usize;

            let mut alignment: usize = 32;
            for _ in 0..n_kv {
                let k = cur.r_str()?;
                let vt = cur.r_u32()?;
                let v = cur.r_val(vt)?;
                if k == "general.alignment" {
                    if let Ok(a) = v.as_u32() {
                        alignment = a as usize;
                    }
                }
                if shard_idx == 0 {
                    kv.insert(k, v);
                } else {
                    kv.entry(k).or_insert(v);
                }
            }

            let mut shard_tensors = Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let tname = cur.r_str()?;
                let nd = cur.r_u32()? as usize;
                let mut dims = Vec::with_capacity(nd);
                for _ in 0..nd {
                    dims.push(cur.r_u64()? as usize);
                }
                let dtype = GgmlType::from_u32(cur.r_u32()?)?;
                let rel_offset = cur.r_u64()? as usize;
                let ne0 = dims[0];
                let n_rows: usize = dims[1..].iter().product();
                let nbytes = dtype.row_bytes(ne0) * n_rows;
                shard_tensors.push((tname, dims, dtype, rel_offset, nbytes));
            }

            let data_start = (cur.pos + alignment - 1) / alignment * alignment;
            for (tname, dims, dtype, rel_offset, nbytes) in shard_tensors {
                let data_offset = data_start + rel_offset;
                // Later shards (like explicit --ple) override earlier ones if same name
                tensors.insert(
                    tname.clone(),
                    TensorInfo {
                        name: tname,
                        dims,
                        dtype,
                        shard_idx,
                        data_offset,
                        nbytes,
                    },
                );
            }
            mmaps.push(mmap);
            files.push(file);
        }

        Ok(Self { mmaps, files, kv, tensors })
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor: {name}"))?;
        let slice = &self.mmaps[info.shard_idx][info.data_offset..info.data_offset + info.nbytes];
        Ok((info, slice))
    }

    /// Synchronously drop clean file-backed page-cache pages for an already-uploaded tensor
    /// so 70+ GiB GGUF weights do not compete with ROCm/TTM unified-RAM allocations.
    pub fn evict_tensor(&self, name: &str) {
        #[cfg(target_os = "linux")]
        if let Some(info) = self.tensors.get(name) {
            if info.nbytes < 1024 * 1024 { return; }
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn madvise(addr: *mut std::os::raw::c_void, length: usize, advice: std::os::raw::c_int) -> std::os::raw::c_int;
                fn posix_fadvise(fd: std::os::raw::c_int, offset: i64, len: i64, advice: std::os::raw::c_int) -> std::os::raw::c_int;
            }
            const PAGE: usize = 4096;
            const MADV_DONTNEED: std::os::raw::c_int = 4;
            const POSIX_FADV_DONTNEED: std::os::raw::c_int = 4;
            let slice = &self.mmaps[info.shard_idx][info.data_offset..info.data_offset + info.nbytes];
            let start = slice.as_ptr() as usize;
            let end = start + slice.len();
            let a_start = (start + PAGE - 1) & !(PAGE - 1);
            let a_end = end & !(PAGE - 1);
            if a_end > a_start {
                unsafe {
                    let _ = madvise(a_start as *mut std::os::raw::c_void, a_end - a_start, MADV_DONTNEED);
                }
            }
            let fd = self.files[info.shard_idx].as_raw_fd();
            let f_start = (info.data_offset + PAGE - 1) & !(PAGE - 1);
            let f_end = (info.data_offset + info.nbytes) & !(PAGE - 1);
            if f_end > f_start {
                unsafe {
                    let _ = posix_fadvise(fd, f_start as i64, (f_end - f_start) as i64, POSIX_FADV_DONTNEED);
                }
            }
        }
    }

    pub fn kv_u32(&self, key: &str) -> Result<u32> {
        self.kv
            .get(key)
            .ok_or_else(|| anyhow!("missing KV {key}"))?
            .as_u32()
    }
    pub fn kv_f32(&self, key: &str) -> Result<f32> {
        self.kv
            .get(key)
            .ok_or_else(|| anyhow!("missing KV {key}"))?
            .as_f32()
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4HParams {
    pub n_layer: usize,      // trunk layers = 40
    pub n_layer_all: usize,  // 41 (includes blk.40 MTP)
    pub n_embd: usize,       // 2048
    pub n_vocab: usize,      // 248320
    pub n_head: usize,       // 16
    pub n_head_kv: usize,    // 2
    pub head_dim: usize,     // 256
    pub rope_dim: usize,     // 64
    pub rope_sections: [usize; 4], // IMRoPE sections (e.g. [11, 11, 10, 0])
    pub rope_freq_base: f32, // 10_000_000.0
    pub rms_eps: f32,        // 1e-6
    pub hc: usize,           // 4
    pub hc_low_rank: usize,  // 256
    pub n_expert: usize,     // 256
    pub n_expert_used: usize,// 8
    pub n_ff_exp: usize,     // 512
    pub n_ff_shexp: usize,   // 512
    pub ssm_d_conv: usize,   // 4
    pub ssm_d_state: usize,  // 128
    pub ssm_n_group: usize,  // 16 (n_k_heads)
    pub ssm_dt_rank: usize,  // 32 (n_v_heads)
    pub ssm_d_inner: usize,  // 4096
    pub is_recr: Vec<bool>,
    pub ple_layer: Option<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_n_heads: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: i32,
    pub ple_image_token_id: i32,
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub eos_token_id: i32,
    pub indexer_n_head: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub qsa_block_size: usize,
}

impl Qwen4HParams {
    pub fn from_gguf(gguf: &GgufModel) -> Result<Self> {
        let block_count = gguf.kv_u32("qwen4exp.block_count")? as usize;
        let nextn = gguf.kv_u32("qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
        let n_layer = block_count - nextn;
        let n_embd = gguf.kv_u32("qwen4exp.embedding_length")? as usize;
        let n_vocab = gguf.tensors.get("token_embd.weight")
            .ok_or_else(|| anyhow!("missing token_embd.weight"))?.dims[1];
        let is_recr = if let Some(v) = gguf.kv.get("qwen4exp.attention.recurrent_layers") {
            v.as_bool_vec()?
        } else if let Some(v) = gguf.kv.get("qwen4exp.attention.compress_ratios") {
            v.as_u32_vec()?.into_iter().take(n_layer).map(|r| r == 0).collect()
        } else {
            let interval = gguf.kv_u32("qwen4exp.full_attention_interval").unwrap_or(4).max(1) as usize;
            (0..n_layer).map(|i| (i + 1) % interval != 0).collect()
        };

        let ple_layers = gguf
            .kv
            .get("qwen4exp.ple.layers")
            .and_then(|v| v.as_u32_vec().ok())
            .unwrap_or_default();
        let ple_layer = ple_layers.first().map(|&x| x as usize);
        let (ple_ngram_size, ple_heads_per_ngram, ple_n_heads, ple_head_dim, ple_conv_kernel, ple_eos_token_id, ple_multipliers, ple_head_offsets, ple_head_vocab_sizes) =
            if ple_layer.is_some() {
                let ng = gguf.kv_u32("qwen4exp.ple.ngram_size")? as usize;
                let hpn = gguf.kv_u32("qwen4exp.ple.heads_per_ngram")? as usize;
                let nh = (ng - 1) * hpn;
                let hd = gguf.kv_u32("qwen4exp.embedding_length_per_layer_input")? as usize;
                let ck = gguf.kv_u32("qwen4exp.ple.conv_kernel")? as usize;
                let peos = gguf.kv_u32("qwen4exp.ple.eos_token_id")? as i32;
                let mult = gguf.kv.get("qwen4exp.ple.layer_multipliers").unwrap().as_u64_vec()?;
                let offs = gguf.kv.get("qwen4exp.ple.head_offsets").unwrap().as_u64_vec()?;
                let vsz = gguf.kv.get("qwen4exp.ple.head_vocab_sizes").unwrap().as_u64_vec()?;
                (ng, hpn, nh, hd, ck, peos, mult, offs, vsz)
            } else {
                (0, 0, 0, 0, 0, 0, vec![], vec![], vec![])
            };

        Ok(Self {
            n_layer,
            n_layer_all: block_count,
            n_embd,
            n_vocab,
            n_head: gguf.kv_u32("qwen4exp.attention.head_count")? as usize,
            n_head_kv: gguf.kv_u32("qwen4exp.attention.head_count_kv")? as usize,
            head_dim: gguf.kv_u32("qwen4exp.attention.key_length")? as usize,
            rope_dim: gguf.kv_u32("qwen4exp.rope.dimension_count")? as usize,
            rope_sections: {
                let mut secs = [11usize, 11, 10, 0];
                if let Some(v) = gguf.kv.get("qwen4exp.rope.dimension_sections") {
                    if let Ok(arr) = v.as_u32_vec() {
                        for (i, &val) in arr.iter().take(4).enumerate() {
                            secs[i] = val as usize;
                        }
                    } else if let Ok(arr) = v.as_i32_vec() {
                        for (i, &val) in arr.iter().take(4).enumerate() {
                            secs[i] = val.max(0) as usize;
                        }
                    }
                }
                secs
            },
            rope_freq_base: gguf.kv_f32("qwen4exp.rope.freq_base")?,
            rms_eps: gguf.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon")?,
            hc: gguf.kv_u32("qwen4exp.hyper_connection.count")? as usize,
            hc_low_rank: gguf.kv_u32("qwen4exp.hyper_connection.low_rank")? as usize,
            n_expert: gguf.kv_u32("qwen4exp.expert_count")? as usize,
            n_expert_used: gguf.kv_u32("qwen4exp.expert_used_count")? as usize,
            n_ff_exp: gguf.kv_u32("qwen4exp.expert_feed_forward_length")? as usize,
            n_ff_shexp: gguf.kv_u32("qwen4exp.expert_shared_feed_forward_length")? as usize,
            ssm_d_conv: gguf.kv_u32("qwen4exp.ssm.conv_kernel")? as usize,
            ssm_d_state: gguf.kv_u32("qwen4exp.ssm.state_size")? as usize,
            ssm_n_group: gguf.kv_u32("qwen4exp.ssm.group_count")? as usize,
            ssm_dt_rank: gguf.kv_u32("qwen4exp.ssm.time_step_rank")? as usize,
            ssm_d_inner: gguf.kv_u32("qwen4exp.ssm.inner_size")? as usize,
            is_recr,
            ple_layer,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id: {
                let img_id = gguf.kv_u32("qwen4exp.ple.image_token_id").unwrap_or(0) as i32;
                if img_id > 0 { img_id } else { ple_eos_token_id }
            },
            ple_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            eos_token_id: gguf.kv_u32("tokenizer.ggml.eos_token_id").unwrap_or(248046) as i32,
            indexer_n_head: gguf.kv_u32("qwen4exp.attention.indexer.head_count").unwrap_or(0) as usize,
            indexer_head_dim: gguf.kv_u32("qwen4exp.attention.indexer.key_length").unwrap_or(0) as usize,
            indexer_top_k: gguf.kv_u32("qwen4exp.attention.indexer.top_k").unwrap_or(0) as usize,
            qsa_block_size: gguf
                .kv
                .get("qwen4exp.attention.compress_ratios")
                .and_then(|v| v.as_u32_vec().ok())
                .and_then(|arr| arr.into_iter().find(|&r| r > 0))
                .unwrap_or(4) as usize,
        })
    }

    pub fn qsa_top_k_blocks(&self) -> usize {
        if self.indexer_n_head == 4
            && self.indexer_head_dim == 128
            && self.qsa_block_size == 4
            && self.indexer_top_k >= 4
        {
            self.indexer_top_k / self.qsa_block_size
        } else {
            0
        }
    }
}

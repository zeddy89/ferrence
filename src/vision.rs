//! Multimodal Vision Encoder client for Ferrence.
//!
//! Spawns `/opt/ferrence/bin/ferrence-vision` lazily on first image request,
//! running the Qwen4/Qwen3-VL ViT + merger projector on AMD Strix Halo (ROCm/HIP)
//! via llama.cpp's prebuilt `libmtmd.so` so 0 bytes of NVIDIA RTX 4080 VRAM are used.
//!
//! Includes a pure-Rust base64/data-URI decoder (zero external crates) and a small
//! LRU cache of recently encoded images so multi-turn vision conversations skip
//! redundant ViT encodes.

use anyhow::{anyhow, bail, Context, Result};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;

const FVIS_MAGIC: u32 = 0x4656_4953; // "FVIS"
const MAX_CACHED_IMAGES: usize = 32;

#[derive(Clone, Debug)]
pub struct EncodedImage {
    pub byte_len: usize,
    pub hash128: u128,
    pub n_tokens: usize,
    pub n_embd: usize,
    pub n_pos: usize,
    pub use_mrope: bool,
    /// Relative `(t, y, x)` M-RoPE offsets, length `n_tokens * 3`.
    pub rel_tyx: Vec<i32>,
    /// FP32 visual embeddings, length `n_tokens * n_embd`.
    pub embd: Vec<f32>,
}

/// Deterministic 64-bit prefix-cache key for visual token `tok_idx` of an encoded image.
/// Bit 63 is ALWAYS set (`1`), guaranteeing zero collisions with BPE token IDs (`0..n_vocab`).
#[inline]
pub fn image_token_cache_key(byte_len: usize, hash128: u128, tok_idx: usize) -> u64 {
    let mut z = (hash128 as u64)
        ^ ((hash128 >> 64) as u64).rotate_left(17)
        ^ (byte_len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (tok_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z = z ^ (z >> 31);
    z | (1u64 << 63)
}

struct HelperProc {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
    n_embd: usize,
    #[allow(dead_code)]
    use_mrope: bool,
}

impl Drop for HelperProc {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(&0u32.to_le_bytes());
        let _ = self.stdin.flush();
        // Give it a brief chance to exit cleanly, then ensure cleanup.
        for _ in 0..10 {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct VisionEncoder {
    model_path: PathBuf,
    mmproj_path: PathBuf,
    helper_bin: PathBuf,
    proc: Option<HelperProc>,
    cache: VecDeque<((usize, u128), Arc<EncodedImage>)>,
}

impl VisionEncoder {
    pub fn new(model_path: PathBuf, mmproj_path: PathBuf) -> Self {
        let helper_bin = std::env::var("FERRENCE_VISION_BIN")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/opt/ferrence/bin/ferrence-vision"));
        Self {
            model_path,
            mmproj_path,
            helper_bin,
            proc: None,
            cache: VecDeque::with_capacity(MAX_CACHED_IMAGES),
        }
    }

    fn ensure_started(&mut self) -> Result<&mut HelperProc> {
        if let Some(ref mut p) = self.proc {
            if p.child.try_wait().ok().flatten().is_none() {
                return Ok(self.proc.as_mut().unwrap());
            }
            self.proc = None;
        }
        if !self.helper_bin.exists() {
            bail!("vision helper binary not found at {}", self.helper_bin.display());
        }
        if !self.mmproj_path.exists() {
            bail!("mmproj file not found at {}", self.mmproj_path.display());
        }
        let mut cmd = Command::new(&self.helper_bin);
        cmd.arg(&self.model_path)
            .arg(&self.mmproj_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn {}", self.helper_bin.display()))?;
        let stdin = child.stdin.take().ok_or_else(|| anyhow!("missing helper stdin"))?;
        let mut stdout = child.stdout.take().ok_or_else(|| anyhow!("missing helper stdout"))?;

        let mut hello = [0u8; 12];
        stdout
            .read_exact(&mut hello)
            .context("failed to read ferrence-vision startup handshake")?;
        let magic = u32::from_le_bytes(hello[0..4].try_into().unwrap());
        let n_embd = u32::from_le_bytes(hello[4..8].try_into().unwrap()) as usize;
        let use_mrope = u32::from_le_bytes(hello[8..12].try_into().unwrap()) != 0;
        if magic != FVIS_MAGIC || n_embd == 0 {
            let _ = child.kill();
            bail!("invalid ferrence-vision handshake: magic=0x{magic:08x} n_embd={n_embd}");
        }
        self.proc = Some(HelperProc {
            child,
            stdin,
            stdout,
            n_embd,
            use_mrope,
        });
        Ok(self.proc.as_mut().unwrap())
    }

    fn encode_via_helper(&mut self, img_bytes: &[u8]) -> Result<EncodedImage> {
        if img_bytes.is_empty() || img_bytes.len() > 64 * 1024 * 1024 {
            bail!("image size {} bytes out of range (1..64 MiB)", img_bytes.len());
        }
        let p = self.ensure_started()?;
        let len_u32 = img_bytes.len() as u32;
        p.stdin.write_all(&len_u32.to_le_bytes())?;
        p.stdin.write_all(img_bytes)?;
        p.stdin.flush()?;

        let mut hdr = [0u8; 20];
        p.stdout
            .read_exact(&mut hdr)
            .context("failed to read ferrence-vision response header")?;
        let status = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let n_tokens = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let n_embd = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let n_pos = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let use_mrope = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) != 0;
        if status != 0 || n_tokens == 0 || n_embd == 0 {
            bail!("ferrence-vision failed to decode/encode image (status={status})");
        }
        if n_embd != p.n_embd {
            bail!("ferrence-vision n_embd mismatch: got {n_embd}, expected {}", p.n_embd);
        }

        let mut rel_tyx = vec![0i32; n_tokens * 3];
        let tyx_bytes = unsafe {
            std::slice::from_raw_parts_mut(rel_tyx.as_mut_ptr() as *mut u8, rel_tyx.len() * 4)
        };
        p.stdout.read_exact(tyx_bytes)?;

        let mut embd = vec![0f32; n_tokens * n_embd];
        let embd_bytes = unsafe {
            std::slice::from_raw_parts_mut(embd.as_mut_ptr() as *mut u8, embd.len() * 4)
        };
        p.stdout.read_exact(embd_bytes)?;

        Ok(EncodedImage {
            byte_len: img_bytes.len(),
            hash128: fnv1a_128(img_bytes),
            n_tokens,
            n_embd,
            n_pos,
            use_mrope,
            rel_tyx,
            embd,
        })
    }

    pub fn encode(&mut self, img_bytes: &[u8]) -> Result<Arc<EncodedImage>> {
        let key = (img_bytes.len(), fnv1a_128(img_bytes));
        if let Some(pos) = self.cache.iter().position(|(k, _)| *k == key) {
            let entry = self.cache.remove(pos).unwrap();
            let arc = entry.1.clone();
            self.cache.push_back(entry);
            return Ok(arc);
        }

        // Retry once if a previously running helper exited unexpectedly
        let encoded = match self.encode_via_helper(img_bytes) {
            Ok(e) => e,
            Err(first_err) => {
                self.proc = None;
                self.encode_via_helper(img_bytes)
                    .map_err(|second_err| anyhow!("{first_err}; retry failed: {second_err}"))?
            }
        };

        let arc = Arc::new(encoded);
        if self.cache.len() >= MAX_CACHED_IMAGES {
            self.cache.pop_front();
        }
        self.cache.push_back((key, arc.clone()));
        Ok(arc)
    }

    #[allow(dead_code)]
    pub fn mmproj_path(&self) -> &Path {
        &self.mmproj_path
    }
}

fn fnv1a_128(data: &[u8]) -> u128 {
    let mut h: u128 = 0x6c62272e07bb0142_62b821756295c58d;
    const PRIME: u128 = 0x0000000001000000_000000000000013b;
    for &b in data {
        h ^= b as u128;
        h = h.wrapping_mul(PRIME);
    }
    h
}

/// Decode an OpenAI `image_url` string (`data:image/png;base64,...` or raw base64) into raw image bytes.
pub fn decode_image_source(src: &str) -> Result<Vec<u8>> {
    let trimmed = src.trim();
    if trimmed.is_empty() {
        bail!("empty image_url");
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        bail!("remote http(s) image_url is not supported; send a base64 data URI (data:image/png;base64,...)");
    }
    let b64 = if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, payload) = rest
            .split_once(',')
            .ok_or_else(|| anyhow!("malformed data URI (missing ',')"))?;
        if !meta.to_ascii_lowercase().contains(";base64") {
            bail!("unsupported data URI encoding (expected ';base64')");
        }
        payload
    } else {
        trimmed
    };
    decode_base64(b64)
}

/// RFC 4648 base64 decoder (tolerates whitespace and URL-safe `-`/`_`, ignores optional `=` padding).
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() / 4) * 3);
    let mut buf = [0u8; 4];
    let mut n = 0usize;
    let mut seen_pad = false;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            seen_pad = true;
            continue;
        }
        if seen_pad {
            bail!("invalid base64: non-padding character after '='");
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => bail!("invalid base64 byte 0x{b:02x}"),
        };
        buf[n] = val;
        n += 1;
        if n == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            out.push((buf[1] << 4) | (buf[2] >> 2));
            out.push((buf[2] << 6) | buf[3]);
            n = 0;
        }
    }
    match n {
        0 => {}
        1 => bail!("invalid base64 length (trailing single sextet)"),
        2 => {
            out.push((buf[0] << 2) | (buf[1] >> 4));
        }
        3 => {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            out.push((buf[1] << 4) | (buf[2] >> 2));
        }
        _ => unreachable!(),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base64_and_data_uri() {
        assert_eq!(decode_base64("").unwrap(), b"");
        assert_eq!(decode_base64("Zg==").unwrap(), b"f");
        assert_eq!(decode_base64("Zm8=").unwrap(), b"fo");
        assert_eq!(decode_base64("Zm9v").unwrap(), b"foo");
        assert_eq!(decode_base64("Zm9v\nYmFy").unwrap(), b"foobar");
        let uri = "data:image/png;base64,iVBORw0KGgo=";
        assert_eq!(decode_image_source(uri).unwrap(), vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        assert!(decode_image_source("https://example.com/a.png").is_err());
        let k0 = image_token_cache_key(123, 0xABCD, 0);
        let k1 = image_token_cache_key(123, 0xABCD, 1);
        let k_other = image_token_cache_key(123, 0xABCE, 0);
        assert_ne!(k0 >> 63, 0);
        assert_ne!(k0, k1);
        assert_ne!(k0, k_other);
    }
}

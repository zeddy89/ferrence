#![allow(dead_code)]
use crate::gguf::GgufModel;
use anyhow::{anyhow, Result};
use fancy_regex::Regex;
use std::collections::HashMap;

pub struct BpeTokenizer {
    pub id_to_token: Vec<String>,
    token_to_id: HashMap<String, i32>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, i32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pre_regex: Regex,
    pub eos_id: i32,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::new();
    for b in b'!'..=b'~' { bs.push(b as u32); }
    for b in 0xA1u32..=0xACu32 { bs.push(b); }
    for b in 0xAEu32..=0xFFu32 { bs.push(b); }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

impl BpeTokenizer {
    pub fn from_gguf(gguf: &GgufModel) -> Result<Self> {
        let tokens = gguf
            .kv
            .get("tokenizer.ggml.tokens")
            .ok_or_else(|| anyhow!("missing tokenizer.ggml.tokens"))?
            .as_str_vec()?
            .to_vec();
        let merges_raw = gguf
            .kv
            .get("tokenizer.ggml.merges")
            .ok_or_else(|| anyhow!("missing tokenizer.ggml.merges"))?
            .as_str_vec()?;
        let token_types = gguf
            .kv
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32_vec().ok());

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as i32);
            let tt = token_types.map(|s| s[i]).unwrap_or(1);
            // 3 = CONTROL, 4 = USER_DEFINED (Qwen special tags like <|im_start|>, <|im_end|>, <think>, </think>)
            if (tt == 3 || tt == 4) && !t.is_empty() {
                special_tokens.push((t.clone(), i as i32));
            }
        }
        // Longest special token first for greedy match
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, m) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        // Exact LLAMA_VOCAB_PRE_TYPE_QWEN35 / qwen4 pre-tokenization regex
        let pre_regex = Regex::new(
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )?;

        let eos_id = gguf.kv_u32("tokenizer.ggml.eos_token_id").unwrap_or(248046) as i32;

        Ok(Self {
            id_to_token: tokens,
            token_to_id,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
            pre_regex,
            eos_id,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut pos = 0;
        let bytes_len = text.len();
        let mut chunk_start = 0;

        while pos < bytes_len {
            let rest = &text[pos..];
            let mut matched_special: Option<(usize, i32)> = None;
            if rest.starts_with('<') {
                for (st, sid) in &self.special_tokens {
                    if rest.starts_with(st.as_str()) {
                        matched_special = Some((st.len(), *sid));
                        break;
                    }
                }
            }
            if let Some((slen, sid)) = matched_special {
                if pos > chunk_start {
                    self.encode_normal(&text[chunk_start..pos], &mut out);
                }
                out.push(sid);
                pos += slen;
                chunk_start = pos;
            } else {
                let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                pos += ch_len;
            }
        }
        if chunk_start < bytes_len {
            self.encode_normal(&text[chunk_start..], &mut out);
        }
        out
    }

    fn encode_normal(&self, text: &str, out: &mut Vec<i32>) {
        for mat in self.pre_regex.find_iter(text).flatten() {
            let piece = mat.as_str();
            let mut mapped = String::with_capacity(piece.len() * 2);
            for &b in piece.as_bytes() {
                mapped.push(self.byte_to_char[b as usize]);
            }
            // qwen4 sets ignore_merges = true: direct whole-piece lookup first
            if let Some(&id) = self.token_to_id.get(&mapped) {
                out.push(id);
                continue;
            }
            // Standard BPE merge loop
            let mut word: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
            while word.len() > 1 {
                let mut best_rank = usize::MAX;
                let mut best_idx = usize::MAX;
                for i in 0..word.len() - 1 {
                    if let Some(&r) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                        if r < best_rank {
                            best_rank = r;
                            best_idx = i;
                        }
                    }
                }
                if best_idx == usize::MAX {
                    break;
                }
                let merged = format!("{}{}", word[best_idx], word[best_idx + 1]);
                word[best_idx] = merged;
                word.remove(best_idx + 1);
            }
            for w in word {
                if let Some(&id) = self.token_to_id.get(&w) {
                    out.push(id);
                }
            }
        }
    }

    /// Append raw decoded bytes for a single token ID into `out`, preserving
    /// partial UTF-8 byte sequences across byte-level BPE token boundaries.
    pub fn decode_token_bytes(&self, id: i32, out: &mut Vec<u8>) {
        if id < 0 || (id as usize) >= self.id_to_token.len() {
            return;
        }
        let s = &self.id_to_token[id as usize];
        // Special tokens like <|im_end|> pass through verbatim
        if s.starts_with("<|") && s.ends_with("|>") {
            out.extend_from_slice(s.as_bytes());
            return;
        }
        for ch in s.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                out.push(b);
            } else {
                let mut tmp = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
    }

    pub fn decode_token(&self, id: i32) -> String {
        let mut bytes = Vec::with_capacity(16);
        self.decode_token_bytes(id, &mut bytes);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            self.decode_token_bytes(id, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Incremental UTF-8 decoder for streaming byte-level BPE tokens.
/// Buffers trailing incomplete UTF-8 byte sequences (1..3 bytes) across token
/// boundaries so split emojis and multibyte Unicode characters reassemble cleanly
/// instead of emitting U+FFFD replacement diamonds.
#[derive(Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self { pending: Vec::with_capacity(16) }
    }

    pub fn push_token(&mut self, tok: &BpeTokenizer, id: i32) -> String {
        tok.decode_token_bytes(id, &mut self.pending);
        self.drain_valid()
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        self.drain_valid()
    }

    fn drain_valid(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        // SAFETY: guaranteed valid UTF-8 by Utf8Error::valid_up_to
                        let s = unsafe { std::str::from_utf8_unchecked(&self.pending[..valid_up_to]) };
                        out.push_str(s);
                    }
                    match e.error_len() {
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid_up_to + invalid_len);
                        }
                        None => {
                            if valid_up_to > 0 {
                                self.pending.drain(..valid_up_to);
                            }
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    pub fn discard_pending(&mut self) {
        self.pending.clear();
    }

    /// Flush any leftover incomplete UTF-8 bytes at end-of-stream.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_utf8_stream_decoder_split_emojis_and_unicode() {
        let mut dec = Utf8StreamDecoder::new();
        let mut acc = String::new();

        // 2-token emoji 😄 (f0 9f 98 | 84) + 3-token emoji 🚀 (f0 9f | 9a | 80) + 4-token 🛠️ + split CJK
        let chunks: &[&[u8]] = &[
            b"Glad you like it ",
            &[0xF0, 0x9F, 0x98],
            &[0x84],
            b" Android ",
            &[0xF0, 0x9F],
            &[0x9A],
            &[0x80],
            b" ",
            &[0xF0, 0x9F],
            &[0x9B],
            &[0xA0],
            &[0xEF, 0xB8, 0x8F],
            b" ",
            &[0xE4, 0xBD],
            &[0xA0, 0xE5],
            &[0xA5, 0xBD],
        ];
        for c in chunks {
            acc.push_str(&dec.push_bytes(c));
        }
        acc.push_str(&dec.finish());
        assert_eq!(acc, "Glad you like it 😄 Android 🚀 🛠️ 你好");

        // Truly invalid byte in middle recovers cleanly without stalling
        let mut dec2 = Utf8StreamDecoder::new();
        let mut out2 = String::new();
        out2.push_str(&dec2.push_bytes(b"ok"));
        out2.push_str(&dec2.push_bytes(&[0x80]));
        out2.push_str(&dec2.push_bytes(b"fine"));
        out2.push_str(&dec2.finish());
        assert_eq!(out2, "ok\u{FFFD}fine");

        // Truncated EOF flushes U+FFFD only on finish()
        let mut dec3 = Utf8StreamDecoder::new();
        assert_eq!(dec3.push_bytes(&[0xF0, 0x9F]), "");
        assert_eq!(dec3.finish(), "\u{FFFD}");
    }
}

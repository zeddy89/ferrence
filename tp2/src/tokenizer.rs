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
        let eos_id = gguf.kv_u32("tokenizer.ggml.eos_token_id").unwrap_or(248046) as i32;
        Self::from_parts(tokens, merges_raw, token_types, eos_id)
    }

    pub fn from_parts(
        tokens: Vec<String>,
        merges_raw: &[String],
        token_types: Option<&[i32]>,
        eos_id: i32,
    ) -> Result<Self> {
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as i32);
            let tt = token_types.and_then(|s| s.get(i).copied()).unwrap_or(1);
            if (tt == 3 || tt == 4) && !t.is_empty() {
                special_tokens.push((t.clone(), i as i32));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, m) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let pre_regex = Regex::new(
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )?;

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

    pub fn decode_token(&self, id: i32) -> String {
        if id < 0 || (id as usize) >= self.id_to_token.len() {
            return String::new();
        }
        let s = &self.id_to_token[id as usize];
        // Special tokens like <|im_end|> pass through verbatim
        if s.starts_with("<|") && s.ends_with("|>") {
            return s.clone();
        }
        let mut bytes = Vec::with_capacity(s.len());
        for ch in s.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id < 0 || (id as usize) >= self.id_to_token.len() { continue; }
            let s = &self.id_to_token[id as usize];
            if s.starts_with("<|") && s.ends_with("|>") {
                bytes.extend_from_slice(s.as_bytes());
                continue;
            }
            for ch in s.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

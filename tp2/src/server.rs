use crate::copy_draft::SuffixSpeculator;
use crate::cache::PrefixCache;
use crate::dflash::DFlash2Drafter;
use crate::engine::{TOPK_BLOCKS, TOPK_CANDIDATES, TOPK_PER_BLK};
use crate::telemetry::{
    format_hms, ActiveRequestInfo, HybridTimingSnapshot, ModelCatalogEntry, RecentRequest,
    TelemetryHandle, HEX_COUNT,
};
use crate::runtime::{RunEngine, VerifyOutput};

const WEB_HTML: &str = include_str!("../web/index.html");
const WEB_CSS: &str = include_str!("../web/app.css");
const WEB_JS: &str = include_str!("../web/app.js");
const WEB_EMBLEM_PNG: &[u8] = include_bytes!("../web/assets/emblem.png");
const WEB_HERO_BG_WEBP: &[u8] = include_bytes!("../web/assets/hero-bg.webp");
use crate::tokenizer::BpeTokenizer;
use crate::tools::{
    extract_tool_schemas, render_qwen4_chat, ChatMessage, OutgoingToolCall, Qwen4OutputParser,
    StreamEvent,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
}

#[derive(Deserialize)]
struct CompletionRequest {
    model: Option<String>,
    prompt: String,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<Value>,
}

#[derive(Serialize)]
struct PromptTokensDetails {
    cached_tokens: usize,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptTokensDetails,
}

fn parse_stop_sequences(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect(),
        _ => Vec::new(),
    }
}

fn rng_uniform01(rng: &mut u64) -> f32 {
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let v = (*rng).wrapping_mul(0x2545F4914F6CDD1D);
    // Strictly in [0.0, 1.0) with exact 24-bit f32 mantissa uniformity.
    ((v >> 40) as f32) * (1.0f32 / 16777216.0f32)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PenaltyParams {
    presence: f32,
    frequency: f32,
    repetition: f32,
}

impl PenaltyParams {
    #[cfg(test)]
    const NONE: Self = Self {
        presence: 0.0,
        frequency: 0.0,
        repetition: 1.0,
    };

    #[inline]
    fn is_active(&self) -> bool {
        self.presence != 0.0 || self.frequency != 0.0 || (self.repetition - 1.0).abs() > 1e-6
    }

    /// True iff applying penalties can NEVER increase any logit (preserves exactness of the GPU top-512 floor bound).
    #[inline]
    fn is_monotone_non_increasing(&self) -> bool {
        self.presence >= 0.0 && self.frequency >= 0.0 && self.repetition >= 1.0
    }

    #[inline]
    fn apply(&self, id: i32, mut logit: f32, counts: &HashMap<i32, u32>, extra: &[i32]) -> f32 {
        if !self.is_active() {
            return logit;
        }
        let mut c = counts.get(&id).copied().unwrap_or(0);
        for &t in extra {
            if t == id {
                c += 1;
            }
        }
        if c > 0 {
            if (self.repetition - 1.0).abs() > 1e-6 {
                logit = if logit > 0.0 {
                    logit / self.repetition
                } else {
                    logit * self.repetition
                };
            }
            logit -= self.presence + self.frequency * (c as f32);
        }
        logit
    }
}

/// Official Qwen4-35B-A3B recommended defaults when client omits sampling params:
/// - Thinking mode (coding/reasoning): T=0.6, top_p=0.95, top_k=20, presence_penalty=0.0
/// - Non-thinking mode (instruct/chat): T=0.7, top_p=0.80, top_k=20, presence_penalty=1.5
/// Explicit client values (including `temperature: 0.0`) are always honored verbatim.
fn resolve_sampling_defaults(
    is_chat: bool,
    thinking_open: bool,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
) -> (f32, f32, usize, f32, PenaltyParams) {
    let (def_temp, def_top_p, def_pp) = if is_chat && !thinking_open {
        (0.7, 0.80, 1.5)
    } else {
        (0.6, 0.95, 0.0)
    };
    (
        temperature.unwrap_or(def_temp),
        top_p.unwrap_or(def_top_p),
        top_k.unwrap_or(20),
        min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        PenaltyParams {
            presence: presence_penalty.unwrap_or(def_pp),
            frequency: frequency_penalty.unwrap_or(0.0),
            repetition: repetition_penalty.unwrap_or(1.0),
        },
    )
}

fn resolve_top_k(top_k: usize, n_vocab: usize) -> usize {
    if top_k == 0 || top_k > 256 {
        40usize.min(n_vocab)
    } else {
        top_k.min(n_vocab)
    }
}

/// Convert sorted descending top-k `(token_id, logit)` pairs into a normalized
/// temperature + min-p + top-p (nucleus) probability distribution summing to 1.0.
fn normalize_top_candidates(
    top: &[(i32, f32)],
    temp: f32,
    top_p: f32,
    min_p: f32,
) -> Vec<(i32, f32)> {
    debug_assert!(!top.is_empty());
    if temp <= 1e-5 {
        return vec![(top[0].0, 1.0)];
    }
    let max_l = top[0].1;
    let mut probs: Vec<(i32, f32)> = top
        .iter()
        .map(|&(id, l)| (id, ((l - max_l) / temp).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|x| x.1).sum();
    if sum > 0.0 {
        for p in &mut probs {
            p.1 /= sum;
        }
    } else {
        probs.truncate(1);
        probs[0].1 = 1.0;
        return probs;
    }

    if min_p > 0.0 && probs.len() > 1 {
        let thresh = probs[0].1 * min_p;
        let keep = probs.iter().take_while(|&&(_, p)| p >= thresh).count().max(1);
        if keep < probs.len() {
            probs.truncate(keep);
            let renorm: f32 = probs.iter().map(|x| x.1).sum();
            if renorm > 0.0 {
                for p in &mut probs {
                    p.1 /= renorm;
                }
            }
        }
    }

    let mut cum = 0.0f32;
    let mut cut = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p;
        if cum >= top_p {
            cut = idx + 1;
            break;
        }
    }
    probs.truncate(cut.max(1));
    if probs.len() == 1 {
        probs[0].1 = 1.0;
    } else {
        let renorm: f32 = probs.iter().map(|x| x.1).sum();
        if renorm > 0.0 {
            for p in &mut probs {
                p.1 /= renorm;
            }
        }
    }
    probs
}

/// Exact penalized top-k + temperature + min-p + top-p distribution from a full `[n_vocab]` logit vector.
fn build_probs_from_full_logits(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    penalties: PenaltyParams,
    gen_counts: &HashMap<i32, u32>,
    extra_emitted: &[i32],
) -> Vec<(i32, f32)> {
    let k = if temp <= 1e-5 {
        1
    } else {
        resolve_top_k(top_k, logits.len())
    };
    let mut top: Vec<(i32, f32)> = Vec::with_capacity(k + 1);
    let mut min_in_top = f32::NEG_INFINITY;
    let apply_pen = penalties.is_active();
    for (i, &raw_v) in logits.iter().enumerate() {
        let id = i as i32;
        let v = if apply_pen {
            penalties.apply(id, raw_v, gen_counts, extra_emitted)
        } else {
            raw_v
        };
        if top.len() < k {
            top.push((id, v));
            if top.len() == k {
                top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                min_in_top = top[k - 1].1;
            }
        } else if v > min_in_top {
            top[k - 1] = (id, v);
            let mut j = k - 1;
            while j > 0 && (top[j].1 > top[j - 1].1 || (top[j].1 == top[j - 1].1 && top[j].0 < top[j - 1].0)) {
                top.swap(j, j - 1);
                j -= 1;
            }
            min_in_top = top[k - 1].1;
        }
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    normalize_top_candidates(&top, temp, top_p, min_p)
}

/// Exact penalized top-k + temperature + min-p + top-p distribution from GPU strided 32x16=512 candidates.
/// Returns `None` ONLY if the exactness certificate fails (`cands[k-1].val <= floor_val` or boosting penalty),
/// signaling the caller to fall back to reading the full logit row for 100% exactness.
fn build_probs_from_topk(
    vals: &[f32],
    ids: &[i32],
    n_vocab: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    penalties: PenaltyParams,
    gen_counts: &HashMap<i32, u32>,
    extra_emitted: &[i32],
) -> Option<Vec<(i32, f32)>> {
    debug_assert_eq!(vals.len(), TOPK_CANDIDATES);
    debug_assert_eq!(ids.len(), TOPK_CANDIDATES);
    if penalties.is_active() && !penalties.is_monotone_non_increasing() {
        return None;
    }
    let k = if temp <= 1e-5 {
        1
    } else {
        resolve_top_k(top_k, n_vocab)
    };
    let mut floor_val = f32::NEG_INFINITY;
    for blk in 0..TOPK_BLOCKS {
        let last = blk * TOPK_PER_BLK + (TOPK_PER_BLK - 1);
        if ids[last] >= 0 && vals[last] > floor_val {
            floor_val = vals[last];
        }
    }
    let apply_pen = penalties.is_active();
    let mut cands: Vec<(i32, f32)> = Vec::with_capacity(TOPK_CANDIDATES);
    for i in 0..TOPK_CANDIDATES {
        let id = ids[i];
        if id >= 0 {
            let v = if apply_pen {
                penalties.apply(id, vals[i], gen_counts, extra_emitted)
            } else {
                vals[i]
            };
            cands.push((id, v));
        }
    }
    if cands.len() < k {
        return None;
    }
    // Keep the same deterministic tie order, but only sort the winners.
    let order = |a: &(i32, f32), b: &(i32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if k < cands.len() {
        cands.select_nth_unstable_by(k, order);
        cands.truncate(k);
    }
    cands.sort_unstable_by(order);
    if n_vocab > TOPK_CANDIDATES && cands[k - 1].1 <= floor_val {
        return None;
    }
    Some(normalize_top_candidates(&cands, temp, top_p, min_p))
}

fn sample_from_probs(probs: &[(i32, f32)], rng: &mut u64) -> i32 {
    let u = rng_uniform01(rng);
    let mut acc = 0.0f32;
    for &(id, p) in probs {
        acc += p;
        if acc > u {
            return id;
        }
    }
    probs.last().map_or(0, |&(id, _)| id)
}

/// Lossless Leviathan et al. speculative rejection sampling for greedy (one-hot) draft tokens.
/// Given deterministic draft tokens `drafts[0..m_use-1]` and lazy target distributions
/// `get_row_probs(row, emitted_so_far)` (each normalized to sum 1.0, conditioned on tokens already
/// accepted earlier in this verify block for exact presence/frequency/repetition penalties):
/// - Accepts `d = drafts[i]` with exact probability `p_i(d)`.
/// - On rejection, samples replacement from exact residual `p_res(x) = p_i(x) / (1 - p_i(d))` for `x != d`
///   (using `rem_sum * u` without dividing by `1 - p_i(d)`), guaranteeing marginal `P(out == x) == p_i(x)`.
/// - If all `m_use - 1` draft tokens accept, samples the bonus token from `p_{m_use - 1}`.
fn spec_verify_sample_with_provider<F>(
    m_use: usize,
    drafts: &[i32],
    rng: &mut u64,
    mut get_row_probs: F,
) -> Vec<i32>
where
    F: FnMut(usize, &[i32]) -> Vec<(i32, f32)>,
{
    debug_assert!(m_use >= 2 && drafts.len() >= m_use - 1);
    let mut emitted = Vec::with_capacity(m_use);
    for i in 0..(m_use - 1) {
        let d = drafts[i];
        let probs = get_row_probs(i, &emitted);
        let p_d = probs.iter().find(|&&(id, _)| id == d).map_or(0.0f32, |&(_, p)| p);
        let u = rng_uniform01(rng);
        if u < p_d {
            emitted.push(d);
        } else {
            let rem_sum: f32 = probs
                .iter()
                .filter(|&&(id, _)| id != d)
                .map(|&(_, p)| p)
                .sum();
            let replacement = if rem_sum <= 0.0 {
                d
            } else {
                let target = rng_uniform01(rng) * rem_sum;
                let mut acc = 0.0f32;
                let mut chosen = d;
                for &(id, p) in &probs {
                    if id == d {
                        continue;
                    }
                    chosen = id;
                    acc += p;
                    if acc > target {
                        break;
                    }
                }
                chosen
            };
            emitted.push(replacement);
            return emitted;
        }
    }
    let bonus_probs = get_row_probs(m_use - 1, &emitted);
    emitted.push(sample_from_probs(&bonus_probs, rng));
    emitted
}

/// Provably lossless Leviathan et al. (2023) speculative sampling for general draft distribution `q_i`:
/// - Accepts `d = drafts[i]` with exact probability `min(1, p_i(d) / q_i(d))`.
/// - On rejection, samples replacement from exact residual `norm(max(0, p_i(x) - q_i(x)))`.
/// - Marginal output distribution is mathematically identical to `p_i(x)` for EVERY token `x`.
fn spec_verify_sample_pq<F>(
    m_use: usize,
    drafts: &[i32],
    q_ids: &[[i32; 16]],
    q_probs: &[[f32; 16]],
    rng: &mut u64,
    mut get_row_probs: F,
) -> Vec<i32>
where
    F: FnMut(usize, &[i32]) -> Vec<(i32, f32)>,
{
    debug_assert!(m_use >= 2 && drafts.len() >= m_use - 1);
    let mut emitted = Vec::with_capacity(m_use);
    for i in 0..(m_use - 1) {
        let d = drafts[i];
        let probs = get_row_probs(i, &emitted);
        let q_lookup = |tok_id: i32| -> f32 {
            let ids = &q_ids[i];
            let ps = &q_probs[i];
            for j in 0..16 {
                if ids[j] == tok_id {
                    return ps[j];
                }
            }
            0.0f32
        };
        let p_d = probs.iter().find(|&&(id, _)| id == d).map_or(0.0f32, |&(_, p)| p);
        let q_d = q_lookup(d);
        let acc_prob = if q_d > 0.0 { (p_d / q_d).min(1.0) } else { 0.0 };
        let u = rng_uniform01(rng);
        if u < acc_prob {
            emitted.push(d);
        } else {
            let mut res_sum = 0.0f32;
            let mut residual: Vec<(i32, f32)> = Vec::with_capacity(probs.len());
            for &(id, p) in &probs {
                let r = (p - q_lookup(id)).max(0.0);
                if r > 0.0 {
                    res_sum += r;
                    residual.push((id, r));
                }
            }
            let replacement = if res_sum > 1e-12 {
                let target = rng_uniform01(rng) * res_sum;
                let mut acc = 0.0f32;
                let mut chosen = residual[0].0;
                for &(id, r) in &residual {
                    chosen = id;
                    acc += r;
                    if acc > target {
                        break;
                    }
                }
                chosen
            } else {
                sample_from_probs(&probs, rng)
            };
            emitted.push(replacement);
            return emitted;
        }
    }
    let bonus_probs = get_row_probs(m_use - 1, &emitted);
    emitted.push(sample_from_probs(&bonus_probs, rng));
    emitted
}

fn sample_logits(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    penalties: PenaltyParams,
    gen_counts: &HashMap<i32, u32>,
    rng: &mut u64,
) -> i32 {
    if temp <= 1e-5 && !penalties.is_active() {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as i32;
    }
    let probs = build_probs_from_full_logits(logits, temp, top_k, top_p, min_p, penalties, gen_counts, &[]);
    sample_from_probs(&probs, rng)
}

/// Robust HTTP/1.1 request reader supporting large bodies (multi-MB tool schemas) and chunked encoding.
fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, String)> {
    let mut reader = BufReader::with_capacity(64 * 1024, stream.try_clone().ok()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).ok()? == 0 {
        return None;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return None;
    }
    let method = parts[0].to_string();
    let raw_path = parts[1];
    let path = raw_path.split('?').next().unwrap_or(raw_path).to_string();

    let mut content_len: Option<usize> = None;
    let mut is_chunked = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let v_trim = v.trim();
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v_trim.parse().ok();
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v_trim.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut size_line = String::new();
            if reader.read_line(&mut size_line).ok()? == 0 {
                break;
            }
            let hex_part = size_line.trim().split(';').next().unwrap_or("").trim();
            let sz = usize::from_str_radix(hex_part, 16).ok()?;
            if sz == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            let start = body.len();
            body.resize(start + sz, 0u8);
            reader.read_exact(&mut body[start..start + sz]).ok()?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(cl) = content_len {
        if cl > 0 {
            body.resize(cl, 0u8);
            reader.read_exact(&mut body).ok()?;
        }
    }

    Some((method, path, String::from_utf8_lossy(&body).into_owned()))
}

fn write_json(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_static(stream: &mut TcpStream, content_type: &str, body: &str) {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn write_bytes(stream: &mut TcpStream, content_type: &str, body: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: public, max-age=3600\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn detect_display_host(bind_addr: &str) -> String {
    if let Some(port) = bind_addr.strip_prefix("0.0.0.0:") {
        if let Ok(sock) = std::net::UdpSocket::bind("0.0.0.0:0") {
            if sock.connect("1.1.1.1:80").is_ok() {
                if let Ok(local) = sock.local_addr() {
                    return format!("{}:{port}", local.ip());
                }
            }
        }
    }
    bind_addr.to_string()
}

fn sync_tel_prefix_cache(tel: &TelemetryHandle, pc: &PrefixCache, queue_depth: usize) {
    let mut g = tel.inner.lock().unwrap();
    g.queue_depth = queue_depth;
    g.prefix_cache.enabled = pc.is_enabled();
    g.prefix_cache.entries = pc.entry_count();
    g.prefix_cache.used_mb = (pc.total_mb() * 10.0).round() / 10.0;
    g.prefix_cache.hits_live = pc.hits_live;
    g.prefix_cache.hits_ckpt_fast = pc.hits_ckpt_fast;
    g.prefix_cache.hits_ckpt_full = pc.hits_ckpt_full;
    g.prefix_cache.misses = pc.misses;
}

fn sample_experts(eng: &mut RunEngine, tel: &TelemetryHandle, width: usize, batched: bool) {
    // Never hold the telemetry mutex during the GPU read.
    if let Some(ids) = eng.sample_router(width) {
        if let Some(map) = &mut tel.inner.lock().unwrap().expert_activity {
            map.record(&ids, width, batched, Instant::now());
        }
    }
}

fn pulse_hex_heat(hex_heat: &mut [u8; HEX_COUNT], seed: u64, count: usize) {
    let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
    for _ in 0..count {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let idx = ((x.wrapping_mul(0x2545F4914F6CDD1D) >> 32) as usize) % HEX_COUNT;
        hex_heat[idx] = hex_heat[idx].saturating_add(150).min(255);
    }
}

enum ClientMsg {
    StartStream,
    SseChunk(String),
    SseDone,
    JsonResponse(&'static str, String),
}

struct IncomingJob {
    method: String,
    path: String,
    req: ParsedRequest,
    tx: mpsc::Sender<ClientMsg>,
}

struct QueuedJob {
    method: String,
    path: String,
    req: ParsedRequest,
    prompt_ids: Vec<i32>,
    tx: mpsc::Sender<ClientMsg>,
}

struct LiveServerState {
    tp: usize,
    dflash2: bool,
    kv_quant: &'static str,
    max_ctx: usize,
    max_batch: usize,
    max_slots: usize,
    slot_ctx_cap: usize,
    active_slots: usize,
    queued_requests: usize,
    batched_steps: u64,
    prefix_enabled: bool,
    prefix_entries: usize,
    prefix_used_mb: f64,
    hits_live: u64,
    hits_ckpt_fast: u64,
    hits_ckpt_full: u64,
    misses: u64,
}

impl LiveServerState {
    fn sync_cache(&mut self, pc: &PrefixCache, active_slots: usize, queued_requests: usize) {
        self.active_slots = active_slots;
        self.queued_requests = queued_requests;
        self.prefix_enabled = pc.is_enabled();
        self.prefix_entries = pc.entry_count();
        self.prefix_used_mb = (pc.total_mb() * 10.0).round() / 10.0;
        self.hits_live = pc.hits_live;
        self.hits_ckpt_fast = pc.hits_ckpt_fast;
        self.hits_ckpt_full = pc.hits_ckpt_full;
        self.misses = pc.misses;
    }

    fn health_json(&self) -> String {
        json!({
            "status": "ok",
            "tp": self.tp,
            "dflash2": self.dflash2,
            "kv_quant": self.kv_quant,
            "max_ctx": self.max_ctx,
            "max_batch": self.max_batch,
            "max_slots": self.max_slots,
            "slot_ctx_cap": self.slot_ctx_cap,
            "active_slots": self.active_slots,
            "queued_requests": self.queued_requests,
            "batched_steps": self.batched_steps,
            "prefix_cache": {
                "enabled": self.prefix_enabled,
                "entries": self.prefix_entries,
                "used_mb": self.prefix_used_mb,
                "hits_live": self.hits_live,
                "hits_ckpt_fast": self.hits_ckpt_fast,
                "hits_ckpt_full": self.hits_ckpt_full,
                "misses": self.misses
            }
        })
        .to_string()
    }
}

fn send_sse_chunk(tx: &mpsc::Sender<ClientMsg>, payload: &Value) -> bool {
    tx.send(ClientMsg::SseChunk(payload.to_string())).is_ok()
}

fn emit_stream_events_tx(
    events: Vec<StreamEvent>,
    tx: &mpsc::Sender<ClientMsg>,
    req_id: &str,
    now: u64,
    model_name: &str,
    sent_role: &mut bool,
) -> bool {
    for ev in events {
        match ev {
            StreamEvent::Reasoning(r) => {
                let mut delta = serde_json::Map::new();
                if !*sent_role {
                    delta.insert("role".into(), json!("assistant"));
                    *sent_role = true;
                }
                delta.insert("reasoning_content".into(), json!(r));
                let chunk = json!({
                    "id": req_id, "object": "chat.completion.chunk", "created": now, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": Value::Null}]
                });
                if !send_sse_chunk(tx, &chunk) {
                    return false;
                }
            }
            StreamEvent::Content(c) => {
                let mut delta = serde_json::Map::new();
                if !*sent_role {
                    delta.insert("role".into(), json!("assistant"));
                    *sent_role = true;
                }
                delta.insert("content".into(), json!(c));
                let chunk = json!({
                    "id": req_id, "object": "chat.completion.chunk", "created": now, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": Value::Null}]
                });
                if !send_sse_chunk(tx, &chunk) {
                    return false;
                }
            }
            StreamEvent::ToolCall { index, call } => {
                let mut delta1 = serde_json::Map::new();
                if !*sent_role {
                    delta1.insert("role".into(), json!("assistant"));
                    *sent_role = true;
                }
                delta1.insert(
                    "tool_calls".into(),
                    json!([{
                        "index": index,
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": ""}
                    }]),
                );
                let chunk1 = json!({
                    "id": req_id, "object": "chat.completion.chunk", "created": now, "model": model_name,
                    "choices": [{"index": 0, "delta": delta1, "finish_reason": Value::Null}]
                });
                if !send_sse_chunk(tx, &chunk1) {
                    return false;
                }
                let chunk2 = json!({
                    "id": req_id, "object": "chat.completion.chunk", "created": now, "model": model_name,
                    "choices": [{"index": 0, "delta": {
                        "tool_calls": [{
                            "index": index,
                            "function": {"arguments": call.function.arguments}
                        }]
                    }, "finish_reason": Value::Null}]
                });
                if !send_sse_chunk(tx, &chunk2) {
                    return false;
                }
            }
        }
    }
    true
}

struct ParsedRequest {
    prompt: String,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    penalties: PenaltyParams,
    is_stream: bool,
    include_usage: bool,
    is_chat: bool,
    thinking_open: bool,
    model_name: String,
    tool_schemas: crate::tools::ToolSchemas,
    stops: Vec<String>,
}

/// Helper to check whether `raw_gen` hits any stop sequence; if so returns the prefix of `piece`
/// strictly before the stop sequence and signals stop.
fn apply_stop_check(
    raw_gen: &mut String,
    piece: &str,
    stops: &[String],
    decoder: &mut crate::tokenizer::Utf8StreamDecoder,
) -> (String, bool) {
    let prev_len = raw_gen.len();
    raw_gen.push_str(piece);
    if stops.is_empty() {
        return (piece.to_string(), false);
    }
    for st in stops {
        if let Some(idx) = raw_gen.find(st.as_str()) {
            let keep = if idx > prev_len {
                raw_gen[prev_len..idx].to_string()
            } else {
                String::new()
            };
            raw_gen.truncate(idx);
            // The token may end with an incomplete character after the stop.
            // Flushing it at end of stream would emit a replacement character.
            decoder.discard_pending();
            return (keep, true);
        }
    }
    (piece.to_string(), false)
}

// A slot is smaller than the solo context. Admit the complete requested
// generation budget, including tokens already emitted before promotion.
fn fits_slot(prompt: usize, output: usize, capacity: usize) -> bool {
    prompt.checked_add(output.max(1)).is_some_and(|n| n <= capacity)
}

impl QueuedJob {
    fn fits_slot(&self, capacity: usize) -> bool {
        fits_slot(self.prompt_ids.len(), self.req.max_tokens, capacity)
    }
}

fn should_promote(slot: &ActiveSlot, queue: &VecDeque<QueuedJob>, capacity: usize) -> bool {
    let Some(next) = queue.front() else { return false; };
    let finish_short_utility = slot.prompt_len <= 1024
        && slot.req.tool_schemas.is_empty()
        && slot.gen_count < 192
        && queue.len() == 1
        && next.prompt_ids.len() >= 2048;
    !finish_short_utility
        && fits_slot(slot.prompt_len, slot.req.max_tokens, capacity)
        && next.fits_slot(capacity)
}

fn find_free_slot(active: &[ActiveSlot], max_slots: usize) -> Option<usize> {
    for sl in 0..max_slots {
        if !active.iter().any(|a| a.slot_id == sl) {
            return Some(sl);
        }
    }
    None
}

struct ActiveSlot {
    slot_id: usize,
    method: String,
    path: String,
    req: ParsedRequest,
    req_id: String,
    short_id: String,
    t_req_total: Instant,
    now: u64,
    prompt_len: usize,
    cached_len: usize,
    cache_mode: String,
    restore_ms: f64,
    prefilled_n: usize,
    pre_ms: f64,
    tx: mpsc::Sender<ClientMsg>,
    need_logits: bool,
    gen_counts: HashMap<i32, u32>,
    parser: Qwen4OutputParser,
    raw_text: String,
    raw_comp_text: String,
    utf8: crate::tokenizer::Utf8StreamDecoder,
    gen_count: usize,
    sent_role: bool,
    hit_eos: bool,
    hit_ctx_cap: bool,
    client_disconnected: bool,
    t_dec: Instant,
    pending_tok: i32,
    rng_state: u64,
    mode_tag: &'static str,
    df_rounds: usize,
    df_commits: usize,
    copy_hits: usize,
}

impl ActiveSlot {
    fn start_stream_if_needed(&mut self) -> bool {
        if self.req.is_stream {
            if self.tx.send(ClientMsg::StartStream).is_err() {
                self.client_disconnected = true;
                return false;
            }
        }
        true
    }

    fn push_token(&mut self, t: i32, tok: &BpeTokenizer, eos_id: i32) -> bool {
        if t == eos_id || t == 248046 || t == 248044 {
            self.hit_eos = true;
            return false;
        }
        let raw_piece = self.utf8.push_token(tok, t);
        self.gen_count += 1;
        self.emit_piece(&raw_piece)
    }

    fn emit_piece(&mut self, raw_piece: &str) -> bool {
        let (piece, stopped) = apply_stop_check(
            &mut self.raw_text, raw_piece, &self.req.stops, &mut self.utf8,
        );

        if self.req.is_chat {
            if !piece.is_empty() {
                let evs = self.parser.push(&piece);
                if self.req.is_stream && !evs.is_empty() {
                    if !emit_stream_events_tx(
                        evs,
                        &self.tx,
                        &self.req_id,
                        self.now,
                        &self.req.model_name,
                        &mut self.sent_role,
                    ) {
                        self.client_disconnected = true;
                        return false;
                    }
                }
            }
        } else if !piece.is_empty() {
            if self.req.is_stream {
                let chunk = json!({
                    "id": self.req_id, "object": "text_completion", "created": self.now, "model": self.req.model_name,
                    "choices": [{"index": 0, "text": piece, "finish_reason": Value::Null}]
                });
                if !send_sse_chunk(&self.tx, &chunk) {
                    self.client_disconnected = true;
                    return false;
                }
            } else {
                self.raw_comp_text.push_str(&piece);
            }
        }

        if stopped {
            self.hit_eos = true;
            return false;
        }
        true
    }

    fn finish_and_send(mut self, tel: &TelemetryHandle) {
        let tail = self.utf8.finish();
        if !tail.is_empty() && !self.client_disconnected {
            self.emit_piece(&tail);
        }
        if self.req.is_chat {
            let tail_evs = self.parser.finish();
            if self.req.is_stream && !self.client_disconnected && !tail_evs.is_empty() {
                let _ = emit_stream_events_tx(
                    tail_evs,
                    &self.tx,
                    &self.req_id,
                    self.now,
                    &self.req.model_name,
                    &mut self.sent_role,
                );
            }
        }

        let dec_s = self.t_dec.elapsed().as_secs_f64();
        let tps = if self.gen_count > 1 && dec_s > 0.0 {
            (self.gen_count - 1) as f64 / dec_s
        } else {
            0.0
        };
        let finish_reason = if self.req.is_chat && !self.parser.tool_calls.is_empty() {
            "tool_calls"
        } else if !self.hit_eos && (self.gen_count >= self.req.max_tokens || self.hit_ctx_cap) {
            "length"
        } else {
            "stop"
        };

        let usage = Usage {
            prompt_tokens: self.prompt_len,
            completion_tokens: self.gen_count,
            total_tokens: self.prompt_len + self.gen_count,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: self.cached_len,
            },
        };

        let mut acc_str = String::new();
        if self.req.penalties.presence != 0.0 {
            acc_str.push_str(&format!(" pp={:.2}", self.req.penalties.presence));
        }
        if self.df_rounds > 0 {
            acc_str.push_str(&format!(" acc={:.2}", self.df_commits as f64 / self.df_rounds as f64));
        }
        let pre_s = self.pre_ms / 1000.0;
        let pre_tps = if self.prefilled_n > 0 && pre_s > 0.0005 {
            self.prefilled_n as f64 / pre_s
        } else {
            0.0
        };
        let dur_s = self.t_req_total.elapsed().as_secs_f64();
        let df_acc_req = if self.df_rounds > 0 {
            self.df_commits as f64 / self.df_rounds as f64
        } else {
            0.0
        };
        let endpoint_tag = if self.req.is_chat { "chat" } else { "comp" };
        let rec = RecentRequest {
            time_hms: format_hms(),
            id: self.short_id.clone(),
            model: self.req.model_name.clone(),
            finish_reason: finish_reason.to_string(),
            endpoint: endpoint_tag.to_string(),
            prompt_tokens: self.prompt_len,
            cached_tokens: self.cached_len,
            output_tokens: self.gen_count,
            decode_tps: tps,
            prefill_tps: pre_tps,
            prefill_s: pre_s,
            duration_s: dur_s,
            dflash_accept: df_acc_req,
            copy_hits: self.copy_hits,
            hot_hit_pct: 100.0,
        };
        {
            let mut g = tel.inner.lock().unwrap();
            g.requests_served += 1;
            g.tokens_written += self.gen_count as u64;
            g.prompt_tokens_total += self.prompt_len as u64;
            g.reused_from_cache_total += self.cached_len as u64;
            g.time_reading_s += pre_s;
            g.time_generating_s += dec_s;
            if tps > g.best_decode_tps { g.best_decode_tps = tps; }
            if pre_tps > g.best_prefill_tps { g.best_prefill_tps = pre_tps; }
            g.last_request = Some(rec.clone());
            if g.recent_requests.len() >= 20 { g.recent_requests.pop_back(); }
            g.recent_requests.push_front(rec);
        }
        let tag_str = if self.mode_tag.trim().is_empty() {
            String::new()
        } else {
            format!(" [{}]", self.mode_tag.trim())
        };
        tel.push_log(
            "info",
            "server",
            format!(
                "{} {}{} | prompt={} (cached={} {}) | gen={} {:.1}t/s{} | {:.2}s ({})",
                self.short_id, endpoint_tag, tag_str, self.prompt_len, self.cached_len, self.cache_mode,
                self.gen_count, tps, acc_str, dur_s, finish_reason
            ),
        );
        println!(
            "[HTTP{}] {} {} | prompt={} (cached={} {} {:.1}ms, new={} in {:.1}ms) | gen={} ({:.2} tok/s, T={:.2}{}) | finish={} tools={}",
            self.mode_tag,
            self.method,
            self.path,
            self.prompt_len,
            self.cached_len,
            self.cache_mode,
            self.restore_ms,
            self.prefilled_n,
            self.pre_ms,
            self.gen_count,
            tps,
            self.req.temp,
            acc_str,
            finish_reason,
            self.parser.tool_calls.len(),
        );

        if self.req.is_stream {
            if !self.client_disconnected {
                let done_chunk = if self.req.is_chat {
                    json!({
                        "id": self.req_id, "object": "chat.completion.chunk", "created": self.now, "model": self.req.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "timings": {"prompt_ms": self.pre_ms, "cache_restore_ms": self.restore_ms, "cached_tokens": self.cached_len, "predicted_per_second": tps}
                    })
                } else {
                    json!({
                        "id": self.req_id, "object": "text_completion", "created": self.now, "model": self.req.model_name,
                        "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                        "timings": {"prompt_ms": self.pre_ms, "cache_restore_ms": self.restore_ms, "cached_tokens": self.cached_len, "predicted_per_second": tps}
                    })
                };
                let _ = send_sse_chunk(&self.tx, &done_chunk);
                if self.req.include_usage {
                    let usage_chunk = json!({
                        "id": self.req_id,
                        "object": if self.req.is_chat { "chat.completion.chunk" } else { "text_completion" },
                        "created": self.now,
                        "model": self.req.model_name,
                        "choices": [],
                        "usage": usage
                    });
                    let _ = send_sse_chunk(&self.tx, &usage_chunk);
                }
                let _ = self.tx.send(ClientMsg::SseDone);
            }
        } else {
            let resp = if self.req.is_chat {
                let mut msg = serde_json::Map::new();
                msg.insert("role".into(), json!("assistant"));
                if self.parser.content_full.is_empty() && !self.parser.tool_calls.is_empty() {
                    msg.insert("content".into(), Value::Null);
                } else {
                    msg.insert("content".into(), json!(self.parser.content_full));
                }
                if !self.parser.reasoning_full.is_empty() {
                    msg.insert("reasoning_content".into(), json!(self.parser.reasoning_full));
                }
                if !self.parser.tool_calls.is_empty() {
                    let tcs: Vec<OutgoingToolCall> = self.parser.tool_calls;
                    msg.insert("tool_calls".into(), serde_json::to_value(tcs).unwrap());
                }
                json!({
                    "id": self.req_id, "object": "chat.completion", "created": self.now, "model": self.req.model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                    "usage": usage,
                    "timings": {"prompt_ms": self.pre_ms, "cache_restore_ms": self.restore_ms, "cached_tokens": self.cached_len, "predicted_per_second": tps}
                })
            } else {
                json!({
                    "id": self.req_id, "object": "text_completion", "created": self.now, "model": self.req.model_name,
                    "choices": [{"index": 0, "text": self.raw_comp_text, "finish_reason": finish_reason}],
                    "usage": usage,
                    "timings": {"prompt_ms": self.pre_ms, "cache_restore_ms": self.restore_ms, "cached_tokens": self.cached_len, "predicted_per_second": tps}
                })
            };
            let _ = self.tx.send(ClientMsg::JsonResponse("200 OK", resp.to_string()));
        }
    }
}

fn handle_http_connection(
    mut stream: TcpStream,
    live: Arc<Mutex<LiveServerState>>,
    tel: TelemetryHandle,
    served_models: Arc<Vec<String>>,
    job_tx: mpsc::Sender<IncomingJob>,
) {
    let _ = stream.set_nodelay(true);
    let Some((method, raw_path, body)) = read_http_request(&mut stream) else { return };
    let path = raw_path.split('?').next().unwrap_or(&raw_path).to_string();

    if method == "OPTIONS" {
        write_json(&mut stream, "200 OK", "{}");
        return;
    }
    if method == "GET" && (path == "/" || path == "/index.html") {
        write_static(&mut stream, "text/html; charset=utf-8", WEB_HTML);
        return;
    }
    if method == "GET" && path == "/app.css" {
        write_static(&mut stream, "text/css; charset=utf-8", WEB_CSS);
        return;
    }
    if method == "GET" && path == "/app.js" {
        write_static(&mut stream, "application/javascript; charset=utf-8", WEB_JS);
        return;
    }
    if method == "GET" && (path == "/assets/emblem.png" || path == "/favicon.ico") {
        write_bytes(&mut stream, "image/png", WEB_EMBLEM_PNG);
        return;
    }
    if method == "GET" && path == "/assets/hero-bg.webp" {
        write_bytes(&mut stream, "image/webp", WEB_HERO_BG_WEBP);
        return;
    }
    if method == "GET" && path == "/api/metrics" {
        let snap = tel.snapshot();
        let body = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".into());
        write_json(&mut stream, "200 OK", &body);
        return;
    }
    if method == "GET" && path == "/api/logs" {
        let snap = tel.snapshot();
        let body = serde_json::to_string(&snap.logs).unwrap_or_else(|_| "[]".into());
        write_json(&mut stream, "200 OK", &body);
        return;
    }
    if method == "GET" && path == "/api/requests" {
        let snap = tel.snapshot();
        let resp = json!({
            "active": snap.active,
            "recent": snap.recent_requests,
            "requests_served": snap.requests_served,
        });
        write_json(&mut stream, "200 OK", &resp.to_string());
        return;
    }
    if method == "GET" && path == "/api/models" {
        let snap = tel.snapshot();
        let body = serde_json::to_string(&snap.models).unwrap_or_else(|_| "[]".into());
        write_json(&mut stream, "200 OK", &body);
        return;
    }
    if method == "GET" && (path == "/health" || path == "/v1/health") {
        let body = live.lock().unwrap().health_json();
        write_json(&mut stream, "200 OK", &body);
        return;
    }
    if method == "GET" && (path == "/v1/models" || path == "/models") {
        let max_ctx = live.lock().unwrap().max_ctx;
        let data: Vec<_> = served_models
            .iter()
            .map(|id| {
                json!({
                    "id": id,
                    "object": "model",
                    "owned_by": "ferrence",
                    "max_model_len": max_ctx
                })
            })
            .collect();
        let resp = json!({ "object": "list", "data": data });
        write_json(&mut stream, "200 OK", &resp.to_string());
        return;
    }

    let req = if method == "POST" && path == "/v1/chat/completions" {
        let cr: ChatRequest = match serde_json::from_str(&body) {
            Ok(r) => r,
            Err(e) => {
                write_json(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}).to_string(),
                );
                return;
            }
        };
        let enable_thinking = cr
            .chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("enable_thinking"))
            .and_then(|v| v.as_bool());
        let (prompt, thinking_open) = render_qwen4_chat(
            &cr.messages,
            cr.tools.as_deref(),
            cr.tool_choice.as_ref(),
            enable_thinking,
            cr.reasoning_effort.as_deref(),
        );
        let tool_schemas = cr
            .tools
            .as_deref()
            .map(extract_tool_schemas)
            .unwrap_or_default();
        let max_tokens = cr.max_completion_tokens.or(cr.max_tokens).unwrap_or(2048);
        let (temp, top_p, top_k, min_p, penalties) = resolve_sampling_defaults(
            true,
            thinking_open,
            cr.temperature,
            cr.top_p,
            cr.top_k,
            cr.min_p,
            cr.presence_penalty,
            cr.frequency_penalty,
            cr.repetition_penalty,
        );
        ParsedRequest {
            prompt,
            max_tokens,
            temp,
            top_p,
            top_k,
            min_p,
            penalties,
            is_stream: cr.stream.unwrap_or(false),
            include_usage: cr.stream_options.as_ref().map_or(false, |o| o.include_usage),
            is_chat: true,
            thinking_open,
            model_name: cr.model.unwrap_or_else(|| "qwen4-35b-a3b".into()),
            tool_schemas,
            stops: parse_stop_sequences(cr.stop.as_ref()),
        }
    } else if method == "POST" && path == "/v1/completions" {
        let cr: CompletionRequest = match serde_json::from_str(&body) {
            Ok(r) => r,
            Err(e) => {
                write_json(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}).to_string(),
                );
                return;
            }
        };
        let (temp, top_p, top_k, min_p, penalties) = resolve_sampling_defaults(
            false,
            false,
            cr.temperature,
            cr.top_p,
            cr.top_k,
            cr.min_p,
            cr.presence_penalty,
            cr.frequency_penalty,
            cr.repetition_penalty,
        );
        ParsedRequest {
            prompt: cr.prompt,
            max_tokens: cr.max_tokens.unwrap_or(256),
            temp,
            top_p,
            top_k,
            min_p,
            penalties,
            is_stream: cr.stream.unwrap_or(false),
            include_usage: cr.stream_options.as_ref().map_or(false, |o| o.include_usage),
            is_chat: false,
            thinking_open: false,
            model_name: cr.model.unwrap_or_else(|| "qwen4-35b-a3b".into()),
            tool_schemas: Default::default(),
            stops: parse_stop_sequences(cr.stop.as_ref()),
        }
    } else {
        write_json(
            &mut stream,
            "404 Not Found",
            &json!({"error": {"message": "not found", "type": "not_found"}}).to_string(),
        );
        return;
    };

    let (client_tx, client_rx) = mpsc::channel::<ClientMsg>();
    if job_tx.send(IncomingJob { method, path, req, tx: client_tx }).is_err() {
        write_json(
            &mut stream,
            "503 Service Unavailable",
            &json!({"error": {"message": "server shutting down", "type": "server_error"}}).to_string(),
        );
        return;
    }

    while let Ok(msg) = client_rx.recv() {
        match msg {
            ClientMsg::StartStream => {
                if stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n",
                ).is_err() || stream.flush().is_err() {
                    break;
                }
            }
            ClientMsg::SseChunk(payload) => {
                let line = format!("data: {payload}\n\n");
                if stream.write_all(line.as_bytes()).is_err() || stream.flush().is_err() {
                    break;
                }
            }
            ClientMsg::SseDone => {
                let _ = stream.write_all(b"data: [DONE]\n\n");
                let _ = stream.flush();
                break;
            }
            ClientMsg::JsonResponse(status, resp_body) => {
                write_json(&mut stream, status, &resp_body);
                break;
            }
        }
    }
}

fn validate_and_enqueue(
    job: IncomingJob,
    tok: &BpeTokenizer,
    max_ctx: usize,
    queue: &mut VecDeque<QueuedJob>,
) {
    let prompt_ids = tok.encode(&job.req.prompt);
    if prompt_ids.is_empty() {
        let _ = job.tx.send(ClientMsg::JsonResponse(
            "400 Bad Request",
            json!({"error": {"message": "empty prompt", "type": "invalid_request_error"}}).to_string(),
        ));
        return;
    }
    if prompt_ids.len() >= max_ctx {
        let _ = job.tx.send(ClientMsg::JsonResponse(
            "400 Bad Request",
            json!({"error": {"message": format!("prompt length {} exceeds max_ctx {}", prompt_ids.len(), max_ctx), "type": "invalid_request_error"}}).to_string(),
        ));
        return;
    }
    queue.push_back(QueuedJob {
        method: job.method,
        path: job.path,
        req: job.req,
        prompt_ids,
        tx: job.tx,
    });
}

fn drain_incoming(
    job_rx: &mpsc::Receiver<IncomingJob>,
    tok: &BpeTokenizer,
    max_ctx: usize,
    queue: &mut VecDeque<QueuedJob>,
) {
    while let Ok(job) = job_rx.try_recv() {
        validate_and_enqueue(job, tok, max_ctx, queue);
    }
}

fn sample_slot_from_topk_or_fallback<F>(
    vals: &[f32],
    ids: &[i32],
    n_vocab: usize,
    req: &ParsedRequest,
    gen_counts: &HashMap<i32, u32>,
    rng: &mut u64,
    fallback_full: F,
) -> i32
where
    F: FnOnce() -> Vec<f32>,
{
    let probs = build_probs_from_topk(
        vals,
        ids,
        n_vocab,
        req.temp,
        req.top_k,
        req.top_p,
        req.min_p,
        req.penalties,
        gen_counts,
        &[],
    )
    .unwrap_or_else(|| {
        let full = fallback_full();
        build_probs_from_full_logits(
            &full,
            req.temp,
            req.top_k,
            req.top_p,
            req.min_p,
            req.penalties,
            gen_counts,
            &[],
        )
    });
    sample_from_probs(&probs, rng)
}

fn run_multi_slot_loop(
    eng: &mut RunEngine,
    tok: &BpeTokenizer,
    mut dflash: Option<&mut DFlash2Drafter>,
    prefix_cache: &PrefixCache,
    live: &Arc<Mutex<LiveServerState>>,
    tel: &TelemetryHandle,
    job_rx: &mpsc::Receiver<IncomingJob>,
    queue: &mut VecDeque<QueuedJob>,
    mut active: Vec<ActiveSlot>,
    req_counter: &mut u64,
    master_rng: &mut u64,
) {
    let max_slots = eng.max_slots();
    let slot_ctx_cap = eng.slot_ctx_cap();
    let eos_id = eng.hp().eos_token_id;
    let n_vocab = eng.hp().n_vocab;
    let mut ema_agg_tps: f64 = 0.0;
    let mut c8_step_idx: u64 = 0;

    loop {
        drain_incoming(job_rx, tok, eng.max_ctx(), queue);

        while active.len() < max_slots {
            let can_admit = queue.front().is_some_and(|q| q.fits_slot(slot_ctx_cap));
            if !can_admit {
                break;
            }
            let Some(slot_id) = find_free_slot(&active, max_slots) else { break };
            let qj = queue.pop_front().unwrap();
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            *req_counter += 1;
            let req_id = format!("chatcmpl-ferrence-{now}-{}", *req_counter);
            let need_logits = qj.req.temp > 1e-5 || qj.req.penalties.is_active();
            let mut slot_rng = (*master_rng).wrapping_add((*req_counter).wrapping_mul(0x9E3779B97F4A7C15));
            let _ = rng_uniform01(&mut slot_rng);

            let t_pre = Instant::now();
            eng.reset_slot(slot_id);
            let prefill_res = eng.prefill_slot(slot_id, &qj.prompt_ids, need_logits);
            let (gt, topk_opt) = match prefill_res {
                Ok(r) => r,
                Err(e) => {
                    let _ = qj.tx.send(ClientMsg::JsonResponse(
                        "500 Internal Server Error",
                        json!({"error": {"message": e.to_string(), "type": "server_error"}}).to_string(),
                    ));
                    continue;
                }
            };
            let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
            let mut gen_counts: HashMap<i32, u32> = HashMap::new();
            let first_tok = if let Some((vals, ids)) = topk_opt {
                sample_slot_from_topk_or_fallback(
                    &vals,
                    &ids,
                    n_vocab,
                    &qj.req,
                    &gen_counts,
                    &mut slot_rng,
                    || eng.read_prefill_logits(),
                )
            } else {
                gt
            };
            if qj.req.penalties.is_active() {
                *gen_counts.entry(first_tok).or_insert(0) += 1;
            }

            let parser = Qwen4OutputParser::new(
                qj.req.is_chat && qj.req.thinking_open,
                qj.req.tool_schemas.clone(),
                format!("{}", *req_counter),
            );
            let short_id = format!("r_{:04}", *req_counter);
            let pre_tps = if pre_ms > 0.5 {
                qj.prompt_ids.len() as f64 / (pre_ms / 1000.0)
            } else {
                0.0
            };
            if pre_tps > 0.0 {
                let mut g = tel.inner.lock().unwrap();
                g.live_prefill_tps = pre_tps;
                if pre_tps > g.pending_prefill_peak { g.pending_prefill_peak = pre_tps; }
                if pre_tps > g.best_prefill_tps { g.best_prefill_tps = pre_tps; }
            }
            let mut slot = ActiveSlot {
                slot_id,
                method: qj.method,
                path: qj.path,
                req: qj.req,
                req_id,
                short_id,
                t_req_total: t_pre,
                now,
                prompt_len: qj.prompt_ids.len(),
                cached_len: 0,
                cache_mode: format!("slot{slot_id}"),
                restore_ms: 0.0,
                prefilled_n: qj.prompt_ids.len(),
                pre_ms,
                tx: qj.tx,
                need_logits,
                gen_counts,
                parser,
                raw_text: String::new(),
                raw_comp_text: String::new(),
                utf8: crate::tokenizer::Utf8StreamDecoder::new(),
                gen_count: 0,
                sent_role: false,
                hit_eos: false,
                hit_ctx_cap: false,
                client_disconnected: false,
                t_dec: Instant::now(),
                pending_tok: first_tok,
                rng_state: slot_rng,
                mode_tag: " Batch",
                df_rounds: 0,
                df_commits: 0,
                copy_hits: 0,
            };

            let alive = slot.start_stream_if_needed() && slot.push_token(first_tok, tok, eos_id);
            let at_cap = eng.slot_pos(slot_id) + 1 >= slot_ctx_cap;
            if at_cap { slot.hit_ctx_cap = true; }
            if !alive || slot.gen_count >= slot.req.max_tokens || at_cap {
                slot.finish_and_send(tel);
            } else {
                active.push(slot);
            }
        }

        {
            let mut st = live.lock().unwrap();
            st.sync_cache(prefix_cache, active.len(), queue.len());
        }

        if active.is_empty() {
            break;
        }

        let slot_ids: Vec<usize> = active.iter().map(|a| a.slot_id).collect();
        let in_toks: Vec<i32> = active.iter().map(|a| a.pending_tok).collect();
        let need_topks: Vec<bool> = active.iter().map(|a| a.need_logits).collect();

        let n_slots_step = active.len();
        let t_step = Instant::now();
        let step_res = match eng.forward_batched_slots(&slot_ids, &in_toks, &need_topks) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[Batch ERROR] {e}");
                tel.push_log("warn", "engine", format!("C8 batch error: {e}"));
                for sl in active.drain(..) {
                    sl.finish_and_send(tel);
                }
                break;
            }
        };
        sample_experts(eng, tel, n_slots_step, true);
        let step_s = t_step.elapsed().as_secs_f64().max(1e-5);
        let inst_agg_tps = (n_slots_step as f64 / step_s).min(5000.0);
        ema_agg_tps = if ema_agg_tps <= 0.1 {
            inst_agg_tps
        } else {
            0.25 * inst_agg_tps + 0.75 * ema_agg_tps
        };
        c8_step_idx += 1;

        {
            let mut st = live.lock().unwrap();
            st.batched_steps += 1;
        }

        let mut next_active = Vec::with_capacity(active.len());
        for (row, (mut slot, (gt, topk_opt))) in active.into_iter().zip(step_res.into_iter()).enumerate() {
            let next_tok = if let Some((vals, ids)) = topk_opt {
                sample_slot_from_topk_or_fallback(
                    &vals,
                    &ids,
                    n_vocab,
                    &slot.req,
                    &slot.gen_counts,
                    &mut slot.rng_state,
                    || eng.read_batched_logits_row(row),
                )
            } else {
                gt
            };
            if slot.req.penalties.is_active() {
                *slot.gen_counts.entry(next_tok).or_insert(0) += 1;
            }
            let alive = slot.push_token(next_tok, tok, eos_id);
            slot.pending_tok = next_tok;
            let at_cap = eng.slot_pos(slot.slot_id) + 1 >= slot_ctx_cap;
            if at_cap { slot.hit_ctx_cap = true; }
            if !alive || slot.gen_count >= slot.req.max_tokens || at_cap {
                slot.finish_and_send(tel);
            } else {
                next_active.push(slot);
            }
        }
        active = next_active;

        if !active.is_empty() && (c8_step_idx == 1 || c8_step_idx % 2 == 0) {
            let lead = &active[0];
            let sum_out: usize = active.iter().map(|s| s.gen_count).sum();
            let sum_max: usize = active.iter().map(|s| s.req.max_tokens).sum();
            let sum_prompt: usize = active.iter().map(|s| s.prompt_len).sum();
            let mut g = tel.inner.lock().unwrap();
            g.state = format!("Generating (C8: {} slots)", active.len());
            g.queue_depth = queue.len();
            g.live_decode_tps = ema_agg_tps;
            if ema_agg_tps > g.best_decode_tps { g.best_decode_tps = ema_agg_tps; }
            g.active = Some(ActiveRequestInfo {
                id: format!("{} (+{})", lead.short_id, active.len().saturating_sub(1)),
                endpoint: format!("C8×{}", active.len()),
                model: lead.req.model_name.clone(),
                prompt_tokens: sum_prompt,
                cached_tokens: 0,
                output_tokens: sum_out,
                max_tokens: sum_max,
                ctx_pos: eng.slot_pos(lead.slot_id),
                elapsed_s: lead.t_req_total.elapsed().as_secs_f64(),
                decode_tps: ema_agg_tps,
                prefill_tps: g.live_prefill_tps,
                dflash_accept: 0.0,
                dflash_draft_ms: 0.0,
                dflash_verify_ms: step_s * 1000.0,
                temp: lead.req.temp,
            });
            if !eng.is_tp2() { pulse_hex_heat(&mut g.hex_heat, c8_step_idx.wrapping_add(sum_out as u64), 36); }
        }
    }

    eng.reset();
    if let Some(df) = dflash.as_deref_mut() {
        df.reset();
    }
    {
        let mut g = tel.inner.lock().unwrap();
        g.state = "Idle".into();
        g.live_decode_tps = 0.0;
        g.live_prefill_tps = 0.0;
        g.active = None;
    }
    sync_tel_prefix_cache(tel, prefix_cache, queue.len());
    let mut st = live.lock().unwrap();
    st.sync_cache(prefix_cache, 0, queue.len());
}

pub fn serve(
    addr: &str,
    eng: &mut RunEngine,
    tok: &BpeTokenizer,
    mut dflash: Option<&mut DFlash2Drafter>,
    verify_m: &str,
    adapt_gamma: f32,
    prefix_cache_mb: usize,
    served_models: &[String],
) -> Result<()> {
    let listener = TcpListener::bind(addr)?;
    let mut prefix_cache = PrefixCache::new(prefix_cache_mb);
    let max_slots = eng.max_slots();
    let slot_ctx_cap = eng.slot_ctx_cap();
    println!(
        "Ferrence OpenAI server listening on http://{addr} | TP={} | DFlash2={} | KV={} | PrefixCache={} MiB | MaxBatch={} | MaxCtx={} | MaxSlots={} ({} tok/slot) | Models={:?}",
        if eng.is_tp2() { 2 } else { 1 },
        if dflash.is_some() { "ON" } else { "OFF" },
        if eng.kv_q8() { "Q8_0" } else { "F16" },
        prefix_cache_mb,
        eng.max_batch(),
        eng.max_ctx(),
        max_slots,
        slot_ctx_cap,
        served_models,
    );

    let live = Arc::new(Mutex::new(LiveServerState {
        tp: if eng.is_tp2() { 2 } else { 1 },
        dflash2: dflash.is_some(),
        kv_quant: if eng.kv_q8() { "q8" } else { "f16" },
        max_ctx: eng.max_ctx(),
        max_batch: eng.max_batch(),
        max_slots,
        slot_ctx_cap,
        active_slots: 0,
        queued_requests: 0,
        batched_steps: 0,
        prefix_enabled: prefix_cache.is_enabled(),
        prefix_entries: 0,
        prefix_used_mb: 0.0,
        hits_live: 0,
        hits_ckpt_fast: 0,
        hits_ckpt_full: 0,
        misses: 0,
    }));
    let display_host = detect_display_host(addr);
    let mode_str = if eng.is_tp2() {
        "TP=2 NVFP4".to_string()
    } else {
        crate::ffi::BACKEND.to_string()
    };
    let primary_id = served_models
        .first()
        .cloned()
        .unwrap_or_else(|| "Qwen4-35B-A3B-NVFP4".to_string());
    let model_display = if eng.is_tp2() {
        format!("{primary_id} · TP=2 C{max_slots}")
    } else {
        primary_id.clone()
    };
    let catalog = vec![ModelCatalogEntry {
        id: primary_id.clone(),
        name: model_display.clone(),
        max_ctx: eng.max_ctx(),
        status: "loaded".into(),
        has_dflash: dflash.is_some(),
        has_vision: false,
    }];
    let n_expert = eng.hp().n_expert;
    let total_experts = eng.hp().n_layer * n_expert;
    let half_per_layer = if eng.is_tp2() { n_expert / 2 } else { n_expert };
    let cold_per_layer = if eng.is_tp2() { n_expert - half_per_layer } else { 0 };
    let hyb_snap = HybridTimingSnapshot {
        is_hybrid: false,
        experts_per_layer: n_expert,
        hot_per_layer: half_per_layer,
        cold_per_layer,
        hot_experts_total: eng.hp().n_layer * half_per_layer,
        cold_experts_total: eng.hp().n_layer * cold_per_layer,
        total_experts,
        hot_hit_pct: if eng.is_tp2() { 50.0 } else { 100.0 },
        cold_hit_pct: if eng.is_tp2() { 50.0 } else { 0.0 },
        zero_cold_pct: 100.0,
        ev_tx_ms: 0.0,
        hip_cold_ms: 0.0,
        cuda_enq_ms: 0.0,
        profiled: false,
    };
    let mut hex_tiers = [0u8; HEX_COUNT];
    if eng.is_tp2() {
        for i in 0..HEX_COUNT {
            hex_tiers[i] = if (i % 16) < 8 { 0 } else { 1 };
        }
    }
    let tel = TelemetryHandle::new(
        display_host.clone(),
        mode_str,
        model_display,
        Some(primary_id),
        None,
        catalog,
        served_models.to_vec(),
        if eng.kv_q8() { "q8".into() } else { "f16".into() },
        eng.max_ctx(),
        eng.max_batch(),
        prefix_cache_mb,
        dflash.is_some(),
        verify_m.to_string(),
        hyb_snap,
        hex_tiers,
        "Idle",
    );
    if eng.is_tp2() {
        tel.inner.lock().unwrap().expert_activity = Some(crate::expert_activity::ExpertActivity::new(
            eng.hp().n_layer, n_expert, eng.hp().n_expert_used,
        ));
    }
    println!("Ferrence Dashboard UI ready at http://{display_host}/");

    let served_arc = Arc::new(served_models.to_vec());
    let (job_tx, job_rx) = mpsc::channel::<IncomingJob>();

    {
        let live_acc = Arc::clone(&live);
        let tel_acc = tel.clone();
        let served_acc = Arc::clone(&served_arc);
        let tx_acc = job_tx.clone();
        std::thread::spawn(move || {
            for incoming in listener.incoming() {
                let Ok(stream) = incoming else { continue };
                let live_c = Arc::clone(&live_acc);
                let tel_c = tel_acc.clone();
                let served_c = Arc::clone(&served_acc);
                let tx_c = tx_acc.clone();
                std::thread::spawn(move || {
                    handle_http_connection(stream, live_c, tel_c, served_c, tx_c);
                });
            }
        });
    }

    let mut rng_state: u64 = 0x9E3779B97F4A7C15;
    let mut req_counter: u64 = 0;
    let mut queue: VecDeque<QueuedJob> = VecDeque::new();
    let eos_id = eng.hp().eos_token_id;

    loop {
        if queue.is_empty() {
            let Ok(job) = job_rx.recv() else { break };
            validate_and_enqueue(job, tok, eng.max_ctx(), &mut queue);
        }
        drain_incoming(&job_rx, tok, eng.max_ctx(), &mut queue);
        if queue.is_empty() {
            continue;
        }

        let is_tiny_util_pair = queue.len() == 2 && {
            let a = &queue[0];
            let b = &queue[1];
            let a_util = a.prompt_ids.len() <= 1024 && a.req.tool_schemas.is_empty();
            let b_util = b.prompt_ids.len() <= 1024 && b.req.tool_schemas.is_empty();
            (a_util && b.prompt_ids.len() >= 2048) || (b_util && a.prompt_ids.len() >= 2048)
        };
        if is_tiny_util_pair && queue[1].prompt_ids.len() <= 1024 && queue[1].req.tool_schemas.is_empty() {
            queue.swap(0, 1); // Run the ~80ms title-gen solo first, then main coding turn gets Slot 0 (262K + DFlash2 + PrefixCache)!
        }

        if max_slots > 1
            && !is_tiny_util_pair
            && queue.len() >= 2
            && queue.iter().take(2).all(|q| q.fits_slot(slot_ctx_cap))
        {
            run_multi_slot_loop(
                eng,
                tok,
                dflash.as_deref_mut(),
                &prefix_cache,
                &live,
                &tel,
                &job_rx,
                &mut queue,
                Vec::new(),
                &mut req_counter,
                &mut rng_state,
            );
            continue;
        }

        let qj = queue.pop_front().unwrap();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        req_counter += 1;
        let req_id = format!("chatcmpl-ferrence-{now}-{req_counter}");
        let short_id = format!("r_{req_counter:04}");
        let endpoint_tag = if qj.req.is_chat { "chat" } else { "comp" };
        let need_logits = qj.req.temp > 1e-5 || qj.req.penalties.is_active();
        let mut gen_counts: HashMap<i32, u32> = HashMap::new();
        let use_df = dflash.is_some();
        let t_pre = Instant::now();

        {
            let mut g = tel.inner.lock().unwrap();
            g.state = "Prefilling".into();
            g.queue_depth = queue.len();
            g.live_decode_tps = 0.0;
            g.active = Some(ActiveRequestInfo {
                id: short_id.clone(),
                endpoint: endpoint_tag.into(),
                model: qj.req.model_name.clone(),
                prompt_tokens: qj.prompt_ids.len(),
                cached_tokens: 0,
                output_tokens: 0,
                max_tokens: qj.req.max_tokens,
                ctx_pos: 0,
                elapsed_s: 0.0,
                decode_tps: 0.0,
                prefill_tps: 0.0,
                dflash_accept: 0.0,
                dflash_draft_ms: 0.0,
                dflash_verify_ms: 0.0,
                temp: qj.req.temp,
            });
        }
        {
            let mut st = live.lock().unwrap();
            st.sync_cache(&prefix_cache, 1, queue.len());
        }

        let (cached_len, cache_mode, restore_ms) =
            prefix_cache.prepare_prefill(eng, dflash.as_deref_mut(), &qj.prompt_ids, use_df);
        let ckpts = PrefixCache::plan_checkpoints(&qj.prompt_ids, cached_len);
        let mb = eng.max_batch();

        let mut next_tok = 0i32;
        let mut prefill_err: Option<String> = None;

        if use_df {
            let df = dflash.as_deref_mut().unwrap();
            let s1_stream = eng.stage1_stream();
            let mut off = cached_len;
            let mut cp_idx = 0usize;
            while off < qj.prompt_ids.len() {
                let next_cp = ckpts.get(cp_idx).copied().unwrap_or(qj.prompt_ids.len());
                let target_end = next_cp.min(qj.prompt_ids.len());
                let end = (off + mb).min(target_end);
                let pos0 = eng.pos();
                if end < qj.prompt_ids.len() {
                    if DFlash2Drafter::chunk_needs_inject(off, end, qj.prompt_ids.len(), &ckpts, df.swa_window) {
                        if let Err(e) = eng.forward_dflash_prefill_only(&qj.prompt_ids[off..end]) {
                            prefill_err = Some(e.to_string());
                            break;
                        }
                        df.inject_context(eng.target_features_ptr(), end - off, pos0, s1_stream);
                    } else {
                        if let Err(e) = eng.forward_prefill_only(&qj.prompt_ids[off..end]) {
                            prefill_err = Some(e.to_string());
                            break;
                        }
                        df.advance_ctx_len(end);
                    }
                } else {
                    match eng.forward_dflash_step(&qj.prompt_ids[off..end], false, false) {
                        Ok(v) => {
                            next_tok = if need_logits {
                                let (vals, ids) = eng.extract_prefill_topk();
                                sample_slot_from_topk_or_fallback(
                                    &vals,
                                    &ids,
                                    eng.hp().n_vocab,
                                    &qj.req,
                                    &gen_counts,
                                    &mut rng_state,
                                    || eng.read_prefill_logits(),
                                )
                            } else {
                                v[0]
                            };
                            df.inject_context(eng.target_features_ptr(), end - off, pos0, s1_stream);
                        }
                        Err(e) => {
                            prefill_err = Some(e.to_string());
                            break;
                        }
                    }
                }
                off = end;
                if off == next_cp && cp_idx < ckpts.len() {
                    prefix_cache.save_snapshot(eng, Some(df));
                    cp_idx += 1;
                }
            }
        } else {
            let mut off = cached_len;
            let mut cp_idx = 0usize;
            while off < qj.prompt_ids.len() {
                let next_cp = ckpts.get(cp_idx).copied().unwrap_or(qj.prompt_ids.len());
                let target_end = next_cp.min(qj.prompt_ids.len());
                let end = (off + mb).min(target_end);
                if end < qj.prompt_ids.len() {
                    if let Err(e) = eng.forward_prefill_only(&qj.prompt_ids[off..end]) {
                        prefill_err = Some(e.to_string());
                        break;
                    }
                } else {
                    match eng.forward(&qj.prompt_ids[off..end], need_logits) {
                        Ok((gt, lopt)) => {
                            next_tok = if let Some(ref l) = lopt {
                                sample_logits(
                                    l,
                                    qj.req.temp,
                                    qj.req.top_k,
                                    qj.req.top_p,
                                    qj.req.min_p,
                                    qj.req.penalties,
                                    &gen_counts,
                                    &mut rng_state,
                                )
                            } else {
                                gt
                            };
                        }
                        Err(e) => {
                            prefill_err = Some(e.to_string());
                            break;
                        }
                    }
                }
                off = end;
                if off == next_cp && cp_idx < ckpts.len() {
                    prefix_cache.save_snapshot(eng, None);
                    cp_idx += 1;
                }
            }
        }

        if let Some(e) = prefill_err {
            {
                let mut g = tel.inner.lock().unwrap();
                g.state = "Idle".into();
                g.live_prefill_tps = 0.0;
                g.active = None;
            }
            tel.push_log("warn", "engine", format!("prefill error on {short_id}: {e}"));
            let _ = qj.tx.send(ClientMsg::JsonResponse(
                "500 Internal Server Error",
                json!({"error": {"message": e, "type": "server_error"}}).to_string(),
            ));
            let mut st = live.lock().unwrap();
            st.sync_cache(&prefix_cache, 0, queue.len());
            continue;
        }

        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let prefilled_n = qj.prompt_ids.len() - cached_len;
        let pre_tps_solo = if prefilled_n > 0 && pre_ms > 0.5 {
            prefilled_n as f64 / (pre_ms / 1000.0)
        } else {
            0.0
        };
        {
            let mut g = tel.inner.lock().unwrap();
            g.state = "Generating".into();
            g.live_prefill_tps = pre_tps_solo;
            if pre_tps_solo > g.pending_prefill_peak { g.pending_prefill_peak = pre_tps_solo; }
            if pre_tps_solo > g.best_prefill_tps { g.best_prefill_tps = pre_tps_solo; }
            if let Some(ref mut a) = g.active {
                a.cached_tokens = cached_len;
                a.prefill_tps = pre_tps_solo;
                a.ctx_pos = eng.pos();
            }
        }
        sync_tel_prefix_cache(&tel, &prefix_cache, queue.len());
        if qj.req.penalties.is_active() {
            *gen_counts.entry(next_tok).or_insert(0) += 1;
        }

        let parser = Qwen4OutputParser::new(
            qj.req.is_chat && qj.req.thinking_open,
            qj.req.tool_schemas.clone(),
            format!("{req_counter}"),
        );
        let mut slot = ActiveSlot {
            slot_id: 0,
            method: qj.method,
            path: qj.path,
            req: qj.req,
            req_id,
            short_id,
            t_req_total: t_pre,
            now,
            prompt_len: qj.prompt_ids.len(),
            cached_len,
            cache_mode: cache_mode.to_string(),
            restore_ms,
            prefilled_n,
            pre_ms,
            tx: qj.tx,
            need_logits,
            gen_counts,
            parser,
            raw_text: String::new(),
            raw_comp_text: String::new(),
            utf8: crate::tokenizer::Utf8StreamDecoder::new(),
            gen_count: 0,
            sent_role: false,
            hit_eos: false,
            hit_ctx_cap: false,
            client_disconnected: false,
            t_dec: Instant::now(),
            pending_tok: next_tok,
            rng_state,
            mode_tag: if use_df { " DFlash2" } else { "" },
            df_rounds: 0,
            df_commits: 0,
            copy_hits: 0,
        };

        let mut alive = slot.start_stream_if_needed() && slot.push_token(next_tok, tok, eos_id);
        let mut promoted = false;

        if use_df && alive && slot.gen_count < slot.req.max_tokens {
            let (lm_ptr, lm_dt) = eng.lm_head_info();
            let s1_stream = eng.stage1_stream();
            let sfx_min = crate::copy_draft::min_match(eng.is_tp2_nvfp4(), slot.req.temp > 1e-5);
            let mut suffix = SuffixSpeculator::new(&qj.prompt_ids, sfx_min != 0);
            suffix.push(slot.pending_tok);
            // Submit one gather. The asynchronous host-to-device copies in
            // note_prompt share a single pair of pinned staging buffers.
            dflash.as_deref_mut().unwrap().note_prompt(suffix.tokens(), lm_ptr, s1_stream);
            let mut ema_dec_tps: f64 = 0.0;

            while alive && slot.gen_count < slot.req.max_tokens && eng.pos() + 8 <= eng.max_ctx() {
                drain_incoming(&job_rx, tok, eng.max_ctx(), &mut queue);
                if max_slots > 1 && should_promote(&slot, &queue, slot_ctx_cap) {
                    eng.sync_slot0_from_single();
                    slot.mode_tag = " Batch";
                    promoted = true;
                    break;
                }

                let pos0 = eng.pos();
                let rem = slot.req.max_tokens - slot.gen_count;
                let t_round = Instant::now();
                let mut tree = None;
                let (drafts, m_use, draft_q, is_copy, draft_ms) = if let Some((sd, n_avail)) = suffix.lookup(sfx_min) {
                    let mu = (n_avail + 1).min(rem.max(1)).clamp(2, 8);
                    (sd, mu, None, true, 0.0)
                } else {
                    let t_dr = Instant::now();
                    let draft_seed = slot.rng_state ^ ((pos0 as u64).wrapping_mul(0xBF58476D1CE4E5B9));
                    let _ = rng_uniform01(&mut slot.rng_state);
                    let db = {
                        let df = dflash.as_deref_mut().unwrap();
                        df.draft_block_sampled(
                            slot.pending_tok,
                            pos0,
                            slot.req.temp,
                            slot.req.top_p,
                            draft_seed,
                            lm_ptr,
                            lm_dt,
                            s1_stream,
                        )
                    };
                    if let Some(scores) = dflash.as_deref().unwrap().tree_scores() {
                        // This decision is independent of the random draws in db.ids.
                        tree = crate::draft_tree::plan(
                            slot.pending_tok, &db.q_ids, scores, &slot.gen_counts,
                            slot.req.penalties.presence * 0.6, rem,
                        );
                    }
                    let dr_ms = t_dr.elapsed().as_secs_f64() * 1000.0;
                    let mu = tree.as_ref().map(|t| t.len).unwrap_or_else(|| crate::dflash::choose_verify_m_sampled(
                        verify_m,
                        adapt_gamma,
                        &db.confs,
                        rem,
                        eng.is_tp2_nvfp4(),
                        db.sampled,
                    ));
                    let q_opt = if db.sampled { Some((db.q_ids, db.q_probs)) } else { None };
                    (db.ids, mu, q_opt, false, dr_ms)
                };

                let mut block = [0i32; 8];
                block[0] = slot.pending_tok;
                block[1..8].copy_from_slice(&drafts);
                let t_ver = Instant::now();
                let result = match eng.verify_draft(&block[..m_use], tree.as_ref(), slot.need_logits) {
                    Ok(v) => v,
                    Err(_) => break,
                };
                let verify_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
                let mut visited = [0; 8];
                let mut emitted = match result {
                    VerifyOutput::Candidates(vals, ids) => {
                        let n_vocab = eng.hp().n_vocab;
                        let get_row_probs = |row: usize, emitted_in_round: &[i32]| {
                            let off = row * TOPK_CANDIDATES;
                            build_probs_from_topk(
                                &vals[off..off + TOPK_CANDIDATES],
                                &ids[off..off + TOPK_CANDIDATES],
                                n_vocab,
                                slot.req.temp,
                                slot.req.top_k,
                                slot.req.top_p,
                                slot.req.min_p,
                                slot.req.penalties,
                                &slot.gen_counts,
                                emitted_in_round,
                            )
                            .unwrap_or_else(|| {
                                let full = eng.read_verify_logits_row(row);
                                build_probs_from_full_logits(
                                    &full,
                                    slot.req.temp,
                                    slot.req.top_k,
                                    slot.req.top_p,
                                    slot.req.min_p,
                                    slot.req.penalties,
                                    &slot.gen_counts,
                                    emitted_in_round,
                                )
                            })
                        };
                        if let Some(t) = &tree {
                            let (tokens, path) = t.verify(|row, prefix| {
                                sample_from_probs(&get_row_probs(row, prefix), &mut slot.rng_state)
                            });
                            visited = path;
                            tokens
                        } else if let Some((ref q_ids, ref q_probs)) = draft_q {
                            spec_verify_sample_pq(m_use, &drafts, q_ids, q_probs, &mut slot.rng_state, get_row_probs)
                        } else {
                            spec_verify_sample_with_provider(m_use, &drafts, &mut slot.rng_state, get_row_probs)
                        }
                    }
                    VerifyOutput::Greedy(target_next) => {
                        if let Some(t) = &tree {
                            let (tokens, path) = t.verify(|row, _| target_next[row]);
                            visited = path;
                            tokens
                        } else {
                            let mut n_match = 0usize;
                            for i in 0..(m_use - 1) {
                                if target_next[i] == drafts[i] {
                                    n_match += 1;
                                } else {
                                    break;
                                }
                            }
                            target_next[..n_match + 1].to_vec()
                        }
                    }
                };
                let max_rem = slot.req.max_tokens.saturating_sub(slot.gen_count);
                if max_rem > 0 && emitted.len() > max_rem {
                    emitted.truncate(max_rem);
                }
                if let Some(stop_pos) = emitted.iter().position(|&t| t == eos_id || t == 248046 || t == 248044) {
                    emitted.truncate(stop_pos + 1);
                }
                let n_commit = emitted.len();
                sample_experts(eng, &tel, m_use, false);
                if slot.req.penalties.is_active() {
                    for &tok_out in &emitted {
                        *slot.gen_counts.entry(tok_out).or_insert(0) += 1;
                    }
                }
                for &tok_out in &emitted {
                    suffix.push(tok_out);
                }
                slot.df_rounds += 1;
                slot.df_commits += n_commit;
                if is_copy { slot.copy_hits += 1; }
                eng.commit_verified(tree.as_ref(), &visited[..n_commit], m_use);
                {
                    let df = dflash.as_deref_mut().unwrap();
                    df.inject_context(eng.target_features_ptr(), n_commit, pos0, s1_stream);
                    df.note_prompt(&emitted, lm_ptr, s1_stream);
                }
                for &tok_out in &emitted {
                    if slot.gen_count >= slot.req.max_tokens {
                        alive = false;
                        break;
                    }
                    if !slot.push_token(tok_out, tok, eos_id) {
                        alive = false;
                        break;
                    }
                }
                slot.pending_tok = emitted[n_commit - 1];

                let round_s = t_round.elapsed().as_secs_f64().max(1e-5);
                let inst_tps = (n_commit as f64 / round_s).min(3000.0);
                ema_dec_tps = if ema_dec_tps <= 0.1 {
                    inst_tps
                } else {
                    0.30 * inst_tps + 0.70 * ema_dec_tps
                };
                {
                    let mut g = tel.inner.lock().unwrap();
                    g.state = "Generating".into();
                    g.queue_depth = queue.len();
                    g.live_decode_tps = ema_dec_tps;
                    if ema_dec_tps > g.best_decode_tps { g.best_decode_tps = ema_dec_tps; }
                    g.dflash.total_rounds += 1;
                    g.dflash.total_commits += n_commit as u64;
                    if is_copy {
                        g.dflash.copy_draft_hits += 1;
                        g.dflash.copy_commits += n_commit as u64;
                    }
                    if m_use < g.dflash.m_hist.len() { g.dflash.m_hist[m_use] += 1; }
                    g.dflash.avg_accept = g.dflash.total_commits as f64 / g.dflash.total_rounds.max(1) as f64;
                    g.dflash.last_draft_ms = draft_ms;
                    g.dflash.last_verify_ms = verify_ms;
                    let req_acc = slot.df_commits as f64 / slot.df_rounds.max(1) as f64;
                    if let Some(ref mut a) = g.active {
                        a.output_tokens = slot.gen_count;
                        a.ctx_pos = eng.pos();
                        a.elapsed_s = slot.t_req_total.elapsed().as_secs_f64();
                        a.decode_tps = ema_dec_tps;
                        a.dflash_accept = req_acc;
                        a.dflash_draft_ms = draft_ms;
                        a.dflash_verify_ms = verify_ms;
                    }
                    if !eng.is_tp2() { pulse_hex_heat(&mut g.hex_heat, (slot.df_rounds as u64).wrapping_add(pos0 as u64), 28); }
                }
            }
        } else {
            let mut ema_dec_tps: f64 = 0.0;
            while alive && slot.gen_count < slot.req.max_tokens && eng.pos() + 1 < eng.max_ctx() {
                drain_incoming(&job_rx, tok, eng.max_ctx(), &mut queue);
                if max_slots > 1 && should_promote(&slot, &queue, slot_ctx_cap) {
                    eng.sync_slot0_from_single();
                    slot.mode_tag = " Batch";
                    promoted = true;
                    break;
                }
                let (gt, lopt) = match eng.forward(&[slot.pending_tok], slot.need_logits) {
                    Ok(r) => r,
                    Err(_) => break,
                };
                sample_experts(eng, &tel, 1, false);
                let nxt = if let Some(ref l) = lopt {
                    sample_logits(
                        l,
                        slot.req.temp,
                        slot.req.top_k,
                        slot.req.top_p,
                        slot.req.min_p,
                        slot.req.penalties,
                        &slot.gen_counts,
                        &mut slot.rng_state,
                    )
                } else {
                    gt
                };
                if slot.req.penalties.is_active() {
                    *slot.gen_counts.entry(nxt).or_insert(0) += 1;
                }
                slot.pending_tok = nxt;
                alive = slot.push_token(nxt, tok, eos_id);
                if slot.gen_count <= 2 || slot.gen_count % 4 == 0 {
                    let dec_s = slot.t_dec.elapsed().as_secs_f64().max(1e-4);
                    let avg_tps = slot.gen_count.saturating_sub(1) as f64 / dec_s;
                    ema_dec_tps = if ema_dec_tps <= 0.1 { avg_tps } else { 0.35 * avg_tps + 0.65 * ema_dec_tps };
                    let mut g = tel.inner.lock().unwrap();
                    g.state = "Generating".into();
                    g.queue_depth = queue.len();
                    g.live_decode_tps = ema_dec_tps;
                    if let Some(ref mut a) = g.active {
                        a.output_tokens = slot.gen_count;
                        a.ctx_pos = eng.pos();
                        a.elapsed_s = slot.t_req_total.elapsed().as_secs_f64();
                        a.decode_tps = ema_dec_tps;
                    }
                    if !eng.is_tp2() { pulse_hex_heat(&mut g.hex_heat, slot.gen_count as u64, 20); }
                }
            }
        }

        rng_state = slot.rng_state;
        if promoted {
            run_multi_slot_loop(
                eng,
                tok,
                dflash.as_deref_mut(),
                &prefix_cache,
                &live,
                &tel,
                &job_rx,
                &mut queue,
                vec![slot],
                &mut req_counter,
                &mut rng_state,
            );
        } else {
            if alive && slot.gen_count < slot.req.max_tokens && !slot.hit_eos && !slot.client_disconnected {
                slot.hit_ctx_cap = true;
            }
            slot.finish_and_send(&tel);
            {
                let mut g = tel.inner.lock().unwrap();
                g.state = "Idle".into();
                g.live_decode_tps = 0.0;
                g.live_prefill_tps = 0.0;
                g.active = None;
            }
            sync_tel_prefix_cache(&tel, &prefix_cache, queue.len());
            let mut st = live.lock().unwrap();
            st.sync_cache(&prefix_cache, 0, queue.len());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_discards_an_incomplete_character_after_the_marker() {
        let mut decoder = crate::tokenizer::Utf8StreamDecoder::new();
        let mut raw = String::new();
        let stops = ["\n".to_string()];
        let piece = decoder.push_bytes(b"keep\n\xe2");
        let (visible, stopped) = apply_stop_check(&mut raw, &piece, &stops, &mut decoder);
        assert!(stopped);
        assert_eq!(visible, "keep");
        assert_eq!(raw, "keep");
        assert_eq!(decoder.finish(), "");

        // Without a match, an incomplete character must survive to the next token.
        let piece = decoder.push_bytes(b"price \xe2");
        assert!(!apply_stop_check(&mut raw, &piece, &stops, &mut decoder).1);
        assert_eq!(decoder.push_bytes(b"\x82\xac"), "€");
    }

    #[test]
    fn batching_reserves_the_entire_output() {
        assert!(!fits_slot(32_000, 2048, 32_768));
        assert!(fits_slot(32_000, 768, 32_768));
        assert!(!fits_slot(32_000, 769, 32_768));
        assert!(fits_slot(32_767, 1, 32_768));
        assert!(!fits_slot(32_768, 0, 32_768));
        assert!(!fits_slot(64, usize::MAX, 32_768));
    }

    #[test]
    fn test_leviathan_speculative_sampling_exact_distribution() {
        // Target distribution over 5 tokens summing to 1.0.
        let target = vec![
            (10i32, 0.42f32),
            (20i32, 0.28f32),
            (30i32, 0.17f32),
            (40i32, 0.09f32),
            (50i32, 0.04f32),
        ];
        // Test across draft choices: top-1, mid-tier, tail, and out-of-support (p_d == 0).
        for &draft_tok in &[10i32, 30, 50, 999] {
            let mut counts = [0usize; 5];
            let mut rng = 0xDEADBEEFCAFEBABEu64 ^ (draft_tok as u64);
            let n_draws = 200_000usize;
            for _ in 0..n_draws {
                // M=2 with deterministic bonus token 777 when draft is accepted; we inspect emitted[0].
                let emitted = spec_verify_sample_with_provider(2, &[draft_tok], &mut rng, |row, _| {
                    if row == 0 {
                        target.clone()
                    } else {
                        vec![(777, 1.0)]
                    }
                });
                if emitted[0] == draft_tok {
                    assert_eq!(emitted.len(), 2, "accepted draft must also emit bonus token");
                    assert_eq!(emitted[1], 777);
                } else {
                    assert_eq!(emitted.len(), 1, "rejected draft must stop immediately");
                }
                let idx = target
                    .iter()
                    .position(|&(id, _)| id == emitted[0])
                    .expect("emitted token must be in target support");
                counts[idx] += 1;
            }
            for (i, &(tok, p_true)) in target.iter().enumerate() {
                let p_emp = counts[i] as f64 / n_draws as f64;
                assert!(
                    (p_emp - p_true as f64).abs() < 0.004,
                    "draft={draft_tok} tok={tok}: empirical {p_emp:.5} vs exact {p_true:.5}"
                );
            }
        }

        // Single-token p_d == 1.0 must ALWAYS accept all M-1 drafts and emit the bonus token.
        let mut rng = 42u64;
        for _ in 0..1000 {
            let emitted = spec_verify_sample_with_provider(4, &[1, 2, 3], &mut rng, |row, _| {
                vec![((row + 1) as i32, 1.0)]
            });
            assert_eq!(emitted, vec![1, 2, 3, 4]);
        }
    }

    #[test]
    fn test_topk_exactness_proof_and_fallback() {
        // Simulate 32 blocks x 16 candidates per block for n_vocab = 248320.
        let n_vocab = 248_320usize;
        let mut full = vec![-10.0f32; n_vocab];
        // Spread 40 high logits across different blocks (guaranteed exact).
        for i in 0..40 {
            let id = (i * 32) + 5; // distinct blocks
            full[id] = 10.0 - (i as f32) * 0.1;
        }
        let mut vals = vec![-10.0f32; TOPK_CANDIDATES];
        let mut ids = vec![0i32; TOPK_CANDIDATES];
        for blk in 0..TOPK_BLOCKS {
            let mut blk_items: Vec<(i32, f32)> = Vec::new();
            for wid in 0..8 {
                for lane in 0..32 {
                    let mut idx = (wid * TOPK_BLOCKS + blk) * 32 + lane;
                    while idx < n_vocab {
                        blk_items.push((idx as i32, full[idx]));
                        idx += 8 * TOPK_BLOCKS * 32;
                    }
                }
            }
            blk_items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for k in 0..TOPK_PER_BLK {
                let dst = blk * TOPK_PER_BLK + k;
                ids[dst] = blk_items[k].0;
                vals[dst] = blk_items[k].1;
            }
        }
        let empty_counts = HashMap::new();
        let p_fast = build_probs_from_topk(&vals, &ids, n_vocab, 0.7, 40, 0.95, 0.0, PenaltyParams::NONE, &empty_counts, &[])
            .expect("spread top-40 must pass exactness certificate");
        let p_full = build_probs_from_full_logits(&full, 0.7, 40, 0.95, 0.0, PenaltyParams::NONE, &empty_counts, &[]);
        assert_eq!(p_fast.len(), p_full.len());
        for (a, b) in p_fast.iter().zip(p_full.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-6);
        }

        // Now force 20 top logits into block 0 alone -> certificate MUST return None to trigger fallback!
        let mut vals_bad = vals.clone();
        let mut ids_bad = ids.clone();
        for k in 0..TOPK_PER_BLK {
            vals_bad[k] = 20.0 - (k as f32) * 0.05; // block 0 floor = 19.25 > all other blocks!
            ids_bad[k] = k as i32;
        }
        assert!(
            build_probs_from_topk(&vals_bad, &ids_bad, n_vocab, 0.7, 20, 0.95, 0.0, PenaltyParams::NONE, &empty_counts, &[]).is_none(),
            "clustered >16 tokens in one block must trigger exact full-row fallback"
        );

        // Verify presence + frequency + repetition penalties match full logits bit-for-bit on GPU top-512 path.
        let mut counts = HashMap::new();
        counts.insert(5i32, 2u32);
        counts.insert(37i32, 1u32);
        let pen = PenaltyParams { presence: 1.5, frequency: 0.25, repetition: 1.1 };
        let extra = [69i32];
        let p_fast_pen = build_probs_from_topk(&vals, &ids, n_vocab, 0.7, 20, 0.95, 0.02, pen, &counts, &extra)
            .expect("monotone penalty with clear margin must pass exactness certificate");
        let p_full_pen = build_probs_from_full_logits(&full, 0.7, 20, 0.95, 0.02, pen, &counts, &extra);
        assert_eq!(p_fast_pen.len(), p_full_pen.len());
        for (a, b) in p_fast_pen.iter().zip(p_full_pen.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-6);
        }
        // Negative (boosting) presence penalty must trigger safe full-row fallback.
        let neg_pen = PenaltyParams { presence: -1.0, frequency: 0.0, repetition: 1.0 };
        assert!(build_probs_from_topk(&vals, &ids, n_vocab, 0.7, 20, 0.95, 0.0, neg_pen, &counts, &[]).is_none());
    }

    #[test]
    fn test_sampling_defaults_and_in_round_penalties() {
        // Thinking mode defaults: T=0.6, top_p=0.95, top_k=20, pp=0.0
        let (t, tp, tk, mp, pen) = resolve_sampling_defaults(true, true, None, None, None, None, None, None, None);
        assert_eq!((t, tp, tk, mp, pen.presence), (0.6, 0.95, 20, 0.0, 0.0));
        // Non-thinking mode defaults: T=0.7, top_p=0.80, top_k=20, pp=1.5
        let (t, tp, tk, mp, pen) = resolve_sampling_defaults(true, false, None, None, None, None, None, None, None);
        assert_eq!((t, tp, tk, mp, pen.presence), (0.7, 0.80, 20, 0.0, 1.5));
        // Explicit temperature=0.0 is preserved verbatim
        let (t, _, _, _, _) = resolve_sampling_defaults(true, true, Some(0.0), None, None, None, None, None, None);
        assert_eq!(t, 0.0);

        // Verify in-round emitted tokens update penalty for subsequent rows inside the same verify step!
        let mut counts = HashMap::new();
        let pen = PenaltyParams { presence: 5.0, frequency: 0.0, repetition: 1.0 };
        let logits = vec![10.0f32, 9.0, 0.0]; // raw argmax is 0; after emitting 0, penalized argmax is 1!
        let mut rng = 123u64;
        let emitted = spec_verify_sample_with_provider(3, &[0, 1], &mut rng, |_row, extra| {
            build_probs_from_full_logits(&logits, 0.0, 20, 0.95, 0.0, pen, &counts, extra)
        });
        // Row 0 (extra=[]): emits 0 (matches draft 0); Row 1 (extra=[0]): 0 penalized to 5.0 < 9.0 so emits 1 (matches draft 1);
        // Row 2 bonus (extra=[0, 1]): 0->5.0, 1->4.0, 2->0.0 so emits 0!
        assert_eq!(emitted, vec![0, 1, 0]);
        counts.insert(0, 1);
        let p_after = build_probs_from_full_logits(&logits, 0.0, 20, 0.95, 0.0, pen, &counts, &[]);
        assert_eq!(p_after[0].0, 1);
    }

    #[test]
    fn test_live_health_and_slot_allocation() {
        let mut st = LiveServerState {
            tp: 2,
            dflash2: true,
            kv_quant: "q8",
            max_ctx: 262144,
            max_batch: 2048,
            max_slots: 8,
            slot_ctx_cap: 32768,
            active_slots: 3,
            queued_requests: 2,
            batched_steps: 42,
            prefix_enabled: true,
            prefix_entries: 1,
            prefix_used_mb: 128.5,
            hits_live: 5,
            hits_ckpt_fast: 2,
            hits_ckpt_full: 1,
            misses: 3,
        };
        let v: Value = serde_json::from_str(&st.health_json()).unwrap();
        assert_eq!(v["status"], "ok");
        assert_eq!(v["max_slots"], 8);
        assert_eq!(v["slot_ctx_cap"], 32768);
        assert_eq!(v["active_slots"], 3);
        assert_eq!(v["batched_steps"], 42);
        let pc = PrefixCache::new(0);
        st.sync_cache(&pc, 0, 0);
        assert_eq!(st.active_slots, 0);
        assert!(!st.prefix_enabled);
        assert_eq!(find_free_slot(&[], 8), Some(0));
    }

    #[test]
    fn test_leviathan_pq_general_draft_exact_distribution() {
        // Arbitrary target distribution p and mismatched draft distribution q (including q > p, q < p, and out-of-support!)
        let target = vec![
            (10i32, 0.42f32),
            (20i32, 0.28f32),
            (30i32, 0.17f32),
            (40i32, 0.09f32),
            (50i32, 0.04f32),
        ];
        let mut q_ids = [[-1i32; 16]; 7];
        let mut q_probs = [[0.0f32; 16]; 7];
        q_ids[0][0] = 10; q_probs[0][0] = 0.30; // q < p -> always accepts (p/q > 1)
        q_ids[0][1] = 20; q_probs[0][1] = 0.35; // q > p -> accepts 28/35 = 80%
        q_ids[0][2] = 30; q_probs[0][2] = 0.20;
        q_ids[0][3] = 40; q_probs[0][3] = 0.05;
        q_ids[0][4] = 999; q_probs[0][4] = 0.10; // out of target support -> always rejects!

        let mut counts = [0usize; 5];
        let mut accepted = 0usize;
        let mut rng = 0x123456789ABCDEF0u64;
        let n_draws = 250_000usize;
        for _ in 0..n_draws {
            // Draw draft from q_0
            let u = rng_uniform01(&mut rng);
            let mut cdf = 0.0f32;
            let mut d = 10i32;
            for j in 0..5 {
                cdf += q_probs[0][j];
                d = q_ids[0][j];
                if u < cdf { break; }
            }
            let emitted = spec_verify_sample_pq(2, &[d], &q_ids, &q_probs, &mut rng, |row, _| {
                if row == 0 { target.clone() } else { vec![(777, 1.0)] }
            });
            if emitted.len() == 2 {
                assert_eq!(emitted[0], d);
                assert_eq!(emitted[1], 777);
                accepted += 1;
            }
            let idx = target.iter().position(|&(id, _)| id == emitted[0]).expect("must be in target support");
            counts[idx] += 1;
        }
        // Expected acceptance = sum_x min(p(x), q(x)) = 0.30 + 0.28 + 0.17 + 0.05 + 0 = 0.80!
        let emp_acc = accepted as f64 / n_draws as f64;
        assert!((emp_acc - 0.80).abs() < 0.005, "expected ~0.80 acceptance, got {emp_acc:.4}");
        for (i, &(tok, p_true)) in target.iter().enumerate() {
            let p_emp = counts[i] as f64 / n_draws as f64;
            assert!(
                (p_emp - p_true as f64).abs() < 0.004,
                "tok={tok}: empirical {p_emp:.5} vs exact {p_true:.5}"
            );
        }
    }

    #[test]
    fn test_suffix_speculator() {
        let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 100, 101, 1, 2, 3, 4];
        let mut sfx = SuffixSpeculator::new(&prompt, true);
        let (drafts, avail) = sfx.lookup(4).expect("should match 4-gram [1,2,3,4]");
        assert_eq!(avail, 7);
        assert_eq!(drafts, [5, 6, 7, 8, 9, 10, 11]);
        // 6-gram requirement should not match a 4-gram
        assert!(sfx.lookup(6).is_none());
        sfx.push(5);
        sfx.push(6);
        let (drafts6, avail6) = sfx.lookup(6).expect("should match 6-gram [1..6]");
        assert_eq!(avail6, 7);
        assert_eq!(drafts6, [7, 8, 9, 10, 11, 12, 100]);
    }
}

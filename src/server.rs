use crate::cache::PrefixCache;
use crate::engine::{Qwen4Engine, TOPK_BLOCKS, TOPK_CANDIDATES, TOPK_PER_BLK};
use crate::models::{unload_active_model, LoadedModel, ModelRegistry};
use crate::telemetry::{
    format_hms, ActiveRequestInfo, HybridTimingSnapshot, RecentRequest, TelemetryHandle, HEX_COUNT,
};

const WEB_HTML: &str = include_str!("../web/index.html");
const WEB_CSS: &str = include_str!("../web/app.css");
const WEB_JS: &str = include_str!("../web/app.js");
const WEB_EMBLEM_PNG: &[u8] = include_bytes!("../web/assets/emblem.png");
const WEB_HERO_BG_WEBP: &[u8] = include_bytes!("../web/assets/hero-bg.webp");
use crate::tools::{
    extract_tool_schemas, render_qwen4_chat_multimodal, split_multimodal_prompt, ChatMessage,
    OutgoingToolCall, PromptPart, Qwen4OutputParser, StreamEvent,
};
use crate::vision::{decode_image_source, image_token_cache_key};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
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

fn resolve_top_k(top_k: usize, n_vocab: usize) -> usize {
    if top_k == 0 || top_k > 256 {
        40usize.min(n_vocab)
    } else {
        top_k.min(n_vocab)
    }
}

/// Convert sorted descending top-k `(token_id, logit)` pairs into a normalized
/// temperature + top-p (nucleus) probability distribution summing to 1.0.
fn normalize_top_candidates(top: &[(i32, f32)], temp: f32, top_p: f32) -> Vec<(i32, f32)> {
    debug_assert!(!top.is_empty());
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

/// Exact top-k + temperature + top-p distribution from a full `[n_vocab]` logit vector.
fn build_probs_from_full_logits(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
) -> Vec<(i32, f32)> {
    let k = resolve_top_k(top_k, logits.len());
    let mut top: Vec<(i32, f32)> = Vec::with_capacity(k + 1);
    let mut min_in_top = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        let id = i as i32;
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
    normalize_top_candidates(&top, temp, top_p)
}

/// Exact top-k + temperature + top-p distribution from GPU strided 32x16=512 candidates.
/// Returns `None` ONLY if the exactness certificate fails (`cands[k-1].val <= floor_val`),
/// signaling the caller to fall back to reading the full logit row for 100% exactness.
fn build_probs_from_topk(
    vals: &[f32],
    ids: &[i32],
    n_vocab: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
) -> Option<Vec<(i32, f32)>> {
    debug_assert_eq!(vals.len(), TOPK_CANDIDATES);
    debug_assert_eq!(ids.len(), TOPK_CANDIDATES);
    let k = resolve_top_k(top_k, n_vocab);
    let mut floor_val = f32::NEG_INFINITY;
    for blk in 0..TOPK_BLOCKS {
        let last = blk * TOPK_PER_BLK + (TOPK_PER_BLK - 1);
        if ids[last] >= 0 && vals[last] > floor_val {
            floor_val = vals[last];
        }
    }
    let mut cands: Vec<(i32, f32)> = Vec::with_capacity(TOPK_CANDIDATES);
    for i in 0..TOPK_CANDIDATES {
        if ids[i] >= 0 {
            cands.push((ids[i], vals[i]));
        }
    }
    if cands.len() < k {
        return None;
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if n_vocab > TOPK_CANDIDATES && cands[k - 1].1 <= floor_val {
        return None;
    }
    cands.truncate(k);
    Some(normalize_top_candidates(&cands, temp, top_p))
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
/// `get_row_probs(row)` (each normalized to sum 1.0):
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
    F: FnMut(usize) -> Vec<(i32, f32)>,
{
    debug_assert!(m_use >= 2 && drafts.len() >= m_use - 1);
    let mut emitted = Vec::with_capacity(m_use);
    for i in 0..(m_use - 1) {
        let d = drafts[i];
        let probs = get_row_probs(i);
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
    let bonus_probs = get_row_probs(m_use - 1);
    emitted.push(sample_from_probs(&bonus_probs, rng));
    emitted
}

fn sample_logits(logits: &[f32], temp: f32, top_k: usize, top_p: f32, rng: &mut u64) -> i32 {
    if temp <= 1e-5 {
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
    let probs = build_probs_from_full_logits(logits, temp, top_k, top_p);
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

fn write_sse_chunk(stream: &mut TcpStream, payload: &Value) -> bool {
    let line = format!("data: {payload}\n\n");
    if stream.write_all(line.as_bytes()).is_err() {
        return false;
    }
    let _ = stream.flush();
    true
}

fn emit_stream_events(
    events: Vec<StreamEvent>,
    stream: &mut TcpStream,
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
                if !write_sse_chunk(stream, &chunk) {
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
                if !write_sse_chunk(stream, &chunk) {
                    return false;
                }
            }
            StreamEvent::ToolCall { index, call } => {
                // OpenAI SSE tool_calls protocol: delta 1 carries id/type/name, delta 2 carries arguments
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
                if !write_sse_chunk(stream, &chunk1) {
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
                if !write_sse_chunk(stream, &chunk2) {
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
    is_stream: bool,
    include_usage: bool,
    is_chat: bool,
    thinking_open: bool,
    requested_model: Option<String>,
    tool_schemas: crate::tools::ToolSchemas,
    stops: Vec<String>,
    images: Vec<String>,
}

#[derive(Deserialize)]
struct LoadModelRequest {
    model: String,
    #[serde(default)]
    wait: bool,
}

#[derive(Deserialize)]
struct TuneRequest {
    verify_m: Option<String>,
    adapt_gamma: Option<f32>,
    rx_zc: Option<bool>,
    no_rebalance: Option<bool>,
    adaptive_tms: Option<bool>,
    c2_batch: Option<bool>,
}

fn parse_inference_request(method: &str, path: &str, body: &str) -> std::result::Result<ParsedRequest, (&'static str, String)> {
    if method == "POST" && path == "/v1/chat/completions" {
        let cr: ChatRequest = serde_json::from_str(body)
            .map_err(|e| ("400 Bad Request", format!("Invalid JSON: {e}")))?;
        let enable_thinking = cr
            .chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("enable_thinking"))
            .and_then(|v| v.as_bool());
        let (prompt, thinking_open, images) = render_qwen4_chat_multimodal(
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
        let max_tokens = cr.max_completion_tokens.or(cr.max_tokens).unwrap_or(16384);
        Ok(ParsedRequest {
            prompt,
            max_tokens,
            temp: cr.temperature.unwrap_or(0.7),
            top_p: cr.top_p.unwrap_or(0.95),
            top_k: cr.top_k.unwrap_or(20),
            is_stream: cr.stream.unwrap_or(false),
            include_usage: cr.stream_options.as_ref().map_or(false, |o| o.include_usage),
            is_chat: true,
            thinking_open,
            requested_model: cr.model,
            tool_schemas,
            stops: parse_stop_sequences(cr.stop.as_ref()),
            images,
        })
    } else if method == "POST" && path == "/v1/completions" {
        let cr: CompletionRequest = serde_json::from_str(body)
            .map_err(|e| ("400 Bad Request", format!("Invalid JSON: {e}")))?;
        Ok(ParsedRequest {
            prompt: cr.prompt,
            max_tokens: cr.max_tokens.unwrap_or(256),
            temp: cr.temperature.unwrap_or(0.0),
            top_p: cr.top_p.unwrap_or(0.95),
            top_k: cr.top_k.unwrap_or(20),
            is_stream: cr.stream.unwrap_or(false),
            include_usage: cr.stream_options.as_ref().map_or(false, |o| o.include_usage),
            is_chat: false,
            thinking_open: false,
            requested_model: cr.model,
            tool_schemas: Default::default(),
            stops: parse_stop_sequences(cr.stop.as_ref()),
            images: Vec::new(),
        })
    } else {
        Err(("404 Not Found", "not found".into()))
    }
}

struct Slot1Session {
    stream: TcpStream,
    method: String,
    path: String,
    req: ParsedRequest,
    req_id: String,
    short_id: String,
    endpoint_tag: &'static str,
    now: u64,
    req_model_name: String,
    prompt_len: usize,
    need_logits: bool,
    pre_ms: f64,
    t_req_total: Instant,
    t_dec: Instant,
    parser: Qwen4OutputParser,
    utf8_dec: crate::tokenizer::Utf8StreamDecoder,
    raw_text: String,
    raw_comp_text: String,
    gen_count: usize,
    sent_role: bool,
    hit_eos: bool,
    client_disconnected: bool,
    next_tok: i32,
    alive: bool,
    df_rounds: usize,
    df_commits: usize,
}

impl Slot1Session {
    fn process_token(&mut self, t: i32, tok: &crate::tokenizer::BpeTokenizer, eos_id: i32) -> bool {
        if t == eos_id || t == 248046 || t == 248044 {
            self.hit_eos = true;
            return false;
        }
        let raw_piece = self.utf8_dec.push_token(tok, t);
        let (piece, stopped) = apply_stop_check(
            &mut self.raw_text, &raw_piece, &self.req.stops, &mut self.utf8_dec,
        );
        self.gen_count += 1;
        if self.req.is_chat {
            if !piece.is_empty() {
                let evs = self.parser.push(&piece);
                if self.req.is_stream && !evs.is_empty() {
                    if !emit_stream_events(
                        evs,
                        &mut self.stream,
                        &self.req_id,
                        self.now,
                        &self.req_model_name,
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
                    "id": self.req_id, "object": "text_completion", "created": self.now, "model": self.req_model_name,
                    "choices": [{"index": 0, "text": piece, "finish_reason": Value::Null}]
                });
                if !write_sse_chunk(&mut self.stream, &chunk) {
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

    fn finish_and_send(
        mut self,
        eng: &Qwen4Engine,
        tel: &TelemetryHandle,
        hist_prev: &mut Vec<u32>,
    ) -> usize {
        let utf8_tail = self.utf8_dec.finish();
        if !utf8_tail.is_empty() {
            let (piece, _) = apply_stop_check(
                &mut self.raw_text, &utf8_tail, &self.req.stops, &mut self.utf8_dec,
            );
            if !piece.is_empty() {
                if self.req.is_chat {
                    let evs = self.parser.push(&piece);
                    if self.req.is_stream && !self.client_disconnected && !evs.is_empty() {
                        if !emit_stream_events(
                            evs,
                            &mut self.stream,
                            &self.req_id,
                            self.now,
                            &self.req_model_name,
                            &mut self.sent_role,
                        ) {
                            self.client_disconnected = true;
                        }
                    }
                } else if self.req.is_stream && !self.client_disconnected {
                    let chunk = json!({
                        "id": self.req_id, "object": "text_completion", "created": self.now, "model": self.req_model_name,
                        "choices": [{"index": 0, "text": piece, "finish_reason": Value::Null}]
                    });
                    if !write_sse_chunk(&mut self.stream, &chunk) {
                        self.client_disconnected = true;
                    }
                } else {
                    self.raw_comp_text.push_str(&piece);
                }
            }
        }
        if self.req.is_chat {
            let tail_evs = self.parser.finish();
            if self.req.is_stream && !self.client_disconnected && !tail_evs.is_empty() {
                let _ = emit_stream_events(
                    tail_evs,
                    &mut self.stream,
                    &self.req_id,
                    self.now,
                    &self.req_model_name,
                    &mut self.sent_role,
                );
            }
        }
        let dec_s = self.t_dec.elapsed().as_secs_f64();
        let tps = if self.gen_count > 1 && dec_s > 1e-4 {
            (self.gen_count - 1) as f64 / dec_s
        } else {
            0.0
        };
        let pre_s = self.pre_ms / 1000.0;
        let pre_tps = if self.prompt_len > 0 && pre_s > 1e-4 {
            self.prompt_len as f64 / pre_s
        } else {
            0.0
        };
        let finish_reason = if self.req.is_chat && !self.parser.tool_calls.is_empty() {
            "tool_calls"
        } else if !self.hit_eos && self.gen_count >= self.req.max_tokens {
            "length"
        } else {
            "stop"
        };
        let usage = Usage {
            prompt_tokens: self.prompt_len,
            completion_tokens: self.gen_count,
            total_tokens: self.prompt_len + self.gen_count,
            prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
        };
        let acc_str = if self.df_rounds > 0 {
            format!(" acc={:.2}", self.df_commits as f64 / self.df_rounds as f64)
        } else {
            String::new()
        };
        let final_hot_pct = sync_hybrid_telemetry(eng, tel, hist_prev, true);
        let dur_s = self.t_req_total.elapsed().as_secs_f64();
        let df_acc_req = if self.df_rounds > 0 {
            self.df_commits as f64 / self.df_rounds as f64
        } else {
            0.0
        };
        let rec = RecentRequest {
            time_hms: format_hms(),
            id: self.short_id.clone(),
            model: self.req_model_name.clone(),
            finish_reason: finish_reason.to_string(),
            endpoint: self.endpoint_tag.to_string(),
            prompt_tokens: self.prompt_len,
            cached_tokens: 0,
            output_tokens: self.gen_count,
            decode_tps: tps,
            prefill_tps: pre_tps,
            prefill_s: pre_s,
            duration_s: dur_s,
            dflash_accept: df_acc_req,
            copy_hits: 0,
            hot_hit_pct: final_hot_pct,
        };
        {
            let mut g = tel.inner.lock().unwrap();
            g.requests_served += 1;
            g.tokens_written += self.gen_count as u64;
            g.prompt_tokens_total += self.prompt_len as u64;
            g.time_reading_s += pre_s;
            g.time_generating_s += dec_s;
            g.last_request = Some(rec.clone());
            if g.recent_requests.len() >= 20 { g.recent_requests.pop_back(); }
            g.recent_requests.push_front(rec);
        }
        tel.push_log(
            "info",
            "server",
            format!(
                "{} {} [C2] | prompt={} | gen={} {:.1}t/s{} | {:.1}s ({})",
                self.short_id, self.endpoint_tag, self.prompt_len, self.gen_count, tps, acc_str, dur_s, finish_reason
            ),
        );
        println!(
            "[HTTP DFlash2 C2] {} {} | prompt={} (slot1 cold in {:.1}ms) | gen={} ({:.2} tok/s, T={:.2}{}) | finish={} tools={}",
            self.method, self.path, self.prompt_len, self.pre_ms, self.gen_count, tps, self.req.temp, acc_str, finish_reason, self.parser.tool_calls.len(),
        );
        if self.req.is_stream {
            if !self.client_disconnected {
                let done_chunk = if self.req.is_chat {
                    json!({
                        "id": self.req_id, "object": "chat.completion.chunk", "created": self.now, "model": self.req_model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "timings": {"prompt_ms": self.pre_ms, "cache_restore_ms": 0.0, "cached_tokens": 0, "predicted_per_second": tps}
                    })
                } else {
                    json!({
                        "id": self.req_id, "object": "text_completion", "created": self.now, "model": self.req_model_name,
                        "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                        "timings": {"prompt_ms": self.pre_ms, "cache_restore_ms": 0.0, "cached_tokens": 0, "predicted_per_second": tps}
                    })
                };
                let _ = write_sse_chunk(&mut self.stream, &done_chunk);
                if self.req.include_usage {
                    let usage_chunk = json!({
                        "id": self.req_id,
                        "object": if self.req.is_chat { "chat.completion.chunk" } else { "text_completion" },
                        "created": self.now,
                        "model": self.req_model_name,
                        "choices": [],
                        "usage": usage
                    });
                    let _ = write_sse_chunk(&mut self.stream, &usage_chunk);
                }
                let _ = self.stream.write_all(b"data: [DONE]

");
                let _ = self.stream.flush();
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
                    "id": self.req_id, "object": "chat.completion", "created": self.now, "model": self.req_model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                    "usage": usage,
                    "timings": {"prompt_ms": self.pre_ms, "cache_restore_ms": 0.0, "cached_tokens": 0, "predicted_per_second": tps}
                })
            } else {
                json!({
                    "id": self.req_id, "object": "text_completion", "created": self.now, "model": self.req_model_name,
                    "choices": [{"index": 0, "text": self.raw_comp_text, "finish_reason": finish_reason}],
                    "usage": usage,
                    "timings": {"prompt_ms": self.pre_ms, "cache_restore_ms": 0.0, "cached_tokens": 0, "predicted_per_second": tps}
                })
            };
            write_json(&mut self.stream, "200 OK", &resp.to_string());
        }
        self.gen_count + self.prompt_len
    }
}

enum WorkerCmd {
    Inference {
        stream: TcpStream,
        method: String,
        path: String,
        body: String,
    },
    LoadModel {
        model_id: String,
        reason: String,
        reply: Option<std::sync::mpsc::Sender<std::result::Result<(String, f64), String>>>,
    },
    UnloadModel {
        reply: Option<std::sync::mpsc::Sender<std::result::Result<(), String>>>,
    },
    Tune {
        req: TuneRequest,
        reply: std::sync::mpsc::Sender<Value>,
    },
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


fn write_bytes(stream: &mut TcpStream, content_type: &str, body: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: public, max-age=86400\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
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

fn sync_hybrid_telemetry(
    eng: &Qwen4Engine,
    tel: &TelemetryHandle,
    #[allow(unused_variables)] hist_prev: &mut Vec<u32>,
    sample_hist: bool,
) -> f64 {
    #[cfg(feature = "hybrid_runtime")]
    {
        if let Some(ref br) = eng.hybrid {
            use std::sync::atomic::Ordering;
            let h = br.hot_hits.load(Ordering::Relaxed);
            let c = br.cold_hits.load(Ordering::Relaxed);
            let tot = h + c;
            let zl = br.zero_cold_layers.load(Ordering::Relaxed);
            let tl = br.total_layers.load(Ordering::Relaxed);
            let n_layers_f = eng.weights.layers.len().max(1) as f64;
            let steps = (tl as f64 / n_layers_f).max(1.0);
            let hot_pct = if tot > 0 { 100.0 * (h as f64) / (tot as f64) } else {
                let nh_sum: usize = eng.weights.layers.iter().filter_map(|l| l.hybrid_cold.as_ref()).map(|x| x.n_hot).sum();
                let n_exp_tot = (eng.weights.layers.len() * eng.hp.n_expert).max(1) as f64;
                100.0 * (nh_sum as f64) / n_exp_tot
            };
            let cold_pct = (100.0 - hot_pct).max(0.0);
            let zc_pct = if tl > 0 { 100.0 * (zl as f64) / (tl as f64) } else { 0.0 };
            let ev_ms = br.ns_ev_tx.load(Ordering::Relaxed) as f64 / 1e6 / steps;
            let hip_ms = br.ns_hip_cold.load(Ordering::Relaxed) as f64 / 1e6 / steps;
            let enq_ms = br.ns_cuda_enq.load(Ordering::Relaxed) as f64 / 1e6 / steps;

            let mut heat_buf = [0u8; HEX_COUNT];
            let got_hist = if sample_hist {
                br.sample_expert_hist(&eng.weights.layers, hist_prev, &mut heat_buf)
            } else {
                false
            };

            let mut g = tel.inner.lock().unwrap();
            g.hybrid.hot_hit_pct = hot_pct;
            g.hybrid.cold_hit_pct = cold_pct;
            g.hybrid.zero_cold_pct = zc_pct;
            g.hybrid.ev_tx_ms = ev_ms;
            g.hybrid.hip_cold_ms = hip_ms;
            g.hybrid.cuda_enq_ms = enq_ms;
            if got_hist {
                for i in 0..HEX_COUNT {
                    if heat_buf[i] > g.hex_heat[i] {
                        g.hex_heat[i] = heat_buf[i];
                    }
                }
            }
            return hot_pct;
        }
    }
    let _ = (eng, tel, sample_hist);
    100.0
}

pub fn serve_registry(addr: &str, registry: ModelRegistry, autoload: bool) -> Result<()> {
    let listener = TcpListener::bind(addr)?;
    let display_host = detect_display_host(addr);

    let mode_str = if cfg!(feature = "hip-hybrid") {
        "DUAL-HIP HYBRID".to_string()
    } else if cfg!(feature = "hybrid") {
        "HYBRID CUDA+HIP".to_string()
    } else if cfg!(feature = "hip") {
        "HIP".to_string()
    } else {
        "CUDA".to_string()
    };

    let init_loading = if autoload {
        registry.default_spec().map(|s| s.id.clone())
    } else {
        None
    };
    let init_name = if let Some(ref lid) = init_loading {
        let disp = registry.resolve(lid).map(|s| s.display_name()).unwrap_or_else(|| lid.clone());
        format!("Loading {disp}...")
    } else {
        "No model loaded".to_string()
    };
    let init_state = if init_loading.is_some() { "Loading" } else { "Unloaded" };
    let init_catalog = registry.catalog_entries(None, init_loading.as_deref());
    let init_hybrid = HybridTimingSnapshot {
        is_hybrid: cfg!(feature = "hybrid_runtime"),
        experts_per_layer: 0,
        hot_per_layer: 0,
        cold_per_layer: 0,
        hot_experts_total: 0,
        cold_experts_total: 0,
        total_experts: 0,
        hot_hit_pct: 0.0,
        cold_hit_pct: 0.0,
        zero_cold_pct: 0.0,
        ev_tx_ms: 0.0,
        hip_cold_ms: 0.0,
        cuda_enq_ms: 0.0,
        profiled: false,
    };

    let tel = TelemetryHandle::new(
        display_host.clone(),
        mode_str.clone(),
        init_name,
        None,
        init_loading.clone(),
        init_catalog,
        registry.ids(),
        registry.defaults.kv_quant.clone(),
        registry.defaults.max_ctx,
        registry.defaults.max_batch,
        registry.defaults.prefix_cache_mb,
        false,
        registry.defaults.verify_m.clone(),
        init_hybrid,
        [0u8; HEX_COUNT],
        init_state,
    );

    println!(
        "Ferrence OpenAI server + Dashboard listening on http://{display_host} ({mode_str}) | Catalog={:?} | Default={:?}",
        registry.ids(),
        registry.default_model,
    );

    let (tx, rx) = std::sync::mpsc::channel::<WorkerCmd>();
    if let Some(lid) = init_loading {
        let _ = tx.send(WorkerCmd::LoadModel { model_id: lid, reason: "startup".into(), reply: None });
    }

    let tel_http = tel.clone();
    let reg_http = std::sync::Arc::new(registry.clone());
    std::thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(mut stream) = incoming else { continue };
            let _ = stream.set_nodelay(true);
            let tx_c = tx.clone();
            let tel_c = tel_http.clone();
            let reg_c = std::sync::Arc::clone(&reg_http);
            std::thread::spawn(move || {
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
                let Some((method, raw_path, body)) = read_http_request(&mut stream) else { return };
                let _ = stream.set_read_timeout(None);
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
                    let snap = tel_c.snapshot();
                    let body = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".into());
                    write_json(&mut stream, "200 OK", &body);
                    return;
                }
                if method == "GET" && (path == "/health" || path == "/v1/health") {
                    let snap = tel_c.snapshot();
                    let status_str = if snap.loading_model_id.is_some() {
                        "loading"
                    } else if snap.active_model_id.is_some() {
                        "ok"
                    } else {
                        "unloaded"
                    };
                    let resp = json!({
                        "status": status_str,
                        "mode": snap.mode,
                        "active_model": snap.active_model_id,
                        "loading_model": snap.loading_model_id,
                        "dflash2": snap.dflash.enabled,
                        "kv_quant": snap.kv_quant,
                        "max_ctx": snap.max_ctx,
                        "max_batch": snap.max_batch,
                        "prefix_cache": {
                            "enabled": snap.prefix_cache.enabled,
                            "entries": snap.prefix_cache.entries,
                            "used_mb": (snap.prefix_cache.used_mb * 10.0).round() / 10.0,
                            "hits_live": snap.prefix_cache.hits_live,
                            "hits_ckpt_fast": snap.prefix_cache.hits_ckpt_fast,
                            "hits_ckpt_full": snap.prefix_cache.hits_ckpt_full,
                            "misses": snap.prefix_cache.misses
                        }
                    });
                    write_json(&mut stream, "200 OK", &resp.to_string());
                    return;
                }
                if method == "GET" && (path == "/v1/models" || path == "/models") {
                    let snap = tel_c.snapshot();
                    let data: Vec<_> = snap.models.iter().map(|m| json!({
                        "id": m.id,
                        "object": "model",
                        "owned_by": "ferrence",
                        "display_name": m.name,
                        "max_model_len": m.max_ctx,
                        "vision": m.has_vision,
                        "status": { "value": m.status }
                    })).collect();
                    let resp = json!({ "object": "list", "data": data });
                    write_json(&mut stream, "200 OK", &resp.to_string());
                    return;
                }
                if method == "POST" && path == "/api/models/load" {
                    let req: LoadModelRequest = match serde_json::from_str(&body) {
                        Ok(r) => r,
                        Err(e) => {
                            write_json(&mut stream, "400 Bad Request", &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}).to_string());
                            return;
                        }
                    };
                    let Some(spec) = reg_c.resolve(&req.model) else {
                        write_json(
                            &mut stream,
                            "404 Not Found",
                            &json!({"error": {"message": format!("Unknown model '{}'. Available: {:?}", req.model, reg_c.ids()), "type": "invalid_request_error"}}).to_string(),
                        );
                        return;
                    };
                    let canonical = spec.id.clone();
                    if req.wait {
                        let (rtx, rrx) = std::sync::mpsc::channel();
                        let _ = tx_c.send(WorkerCmd::LoadModel { model_id: canonical.clone(), reason: "API /api/models/load".into(), reply: Some(rtx) });
                        match rrx.recv() {
                            Ok(Ok((id, secs))) => write_json(&mut stream, "200 OK", &json!({"status": "loaded", "model": id, "load_s": (secs * 100.0).round() / 100.0}).to_string()),
                            Ok(Err(e)) => write_json(&mut stream, "500 Internal Server Error", &json!({"error": {"message": e, "type": "server_error"}}).to_string()),
                            Err(_) => write_json(&mut stream, "500 Internal Server Error", &json!({"error": {"message": "worker channel closed", "type": "server_error"}}).to_string()),
                        }
                    } else {
                        let _ = tx_c.send(WorkerCmd::LoadModel { model_id: canonical.clone(), reason: "dashboard".into(), reply: None });
                        write_json(&mut stream, "202 Accepted", &json!({"status": "loading", "model": canonical}).to_string());
                    }
                    return;
                }
                if method == "POST" && path == "/api/tune" {
                    let treq: TuneRequest = match serde_json::from_str(&body) {
                        Ok(r) => r,
                        Err(e) => {
                            write_json(&mut stream, "400 Bad Request", &json!({"error": {"message": format!("Invalid JSON: {e}"), "type": "invalid_request_error"}}).to_string());
                            return;
                        }
                    };
                    let (rtx, rrx) = std::sync::mpsc::channel();
                    let _ = tx_c.send(WorkerCmd::Tune { req: treq, reply: rtx });
                    match rrx.recv() {
                        Ok(val) => write_json(&mut stream, "200 OK", &val.to_string()),
                        Err(_) => write_json(&mut stream, "500 Internal Server Error", &json!({"error": {"message": "worker channel closed"}}).to_string()),
                    }
                    return;
                }
                if method == "POST" && (path == "/api/models/unload" || path == "/unload") {
                    let (rtx, rrx) = std::sync::mpsc::channel();
                    let _ = tx_c.send(WorkerCmd::UnloadModel { reply: Some(rtx) });
                    match rrx.recv() {
                        Ok(Ok(())) => write_json(&mut stream, "200 OK", &json!({"status": "unloaded"}).to_string()),
                        Ok(Err(e)) => write_json(&mut stream, "500 Internal Server Error", &json!({"error": {"message": e, "type": "server_error"}}).to_string()),
                        Err(_) => write_json(&mut stream, "500 Internal Server Error", &json!({"error": {"message": "worker channel closed", "type": "server_error"}}).to_string()),
                    }
                    return;
                }
                if method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions") {
                    {
                        let mut g = tel_c.inner.lock().unwrap();
                        g.queue_depth += 1;
                    }
                    let _ = tx_c.send(WorkerCmd::Inference { stream, method, path, body });
                    return;
                }
                write_json(
                    &mut stream,
                    "404 Not Found",
                    &json!({"error": {"message": "not found", "type": "not_found"}}).to_string(),
                );
            });
        }
    });

    let mut active: Option<LoadedModel> = None;
    let mut rng_state: u64 = 0x9E3779B97F4A7C15;
    let mut req_counter: u64 = 0;
    let mut hist_prev: Vec<u32> = Vec::new();
    #[cfg(feature = "hybrid_runtime")]
    let mut tokens_since_rebal: usize = 0;
    let mut runtime_no_rebalance = std::env::var("FERRENCE_NO_REBALANCE").map_or(false, |v| v == "1");
    let mut runtime_adaptive_tms = std::env::var("FERRENCE_STATIC_TMS").map_or(true, |v| v != "1");
    let mut runtime_c2_batch = std::env::var("FERRENCE_NO_C2_BATCH").map_or(true, |v| v != "1");
    let mut pending_cmds: std::collections::VecDeque<WorkerCmd> = std::collections::VecDeque::new();

    let ensure_loaded = |target_id: &str,
                         reason: &str,
                         active: &mut Option<LoadedModel>,
                         hist_prev: &mut Vec<u32>,
                         #[cfg(feature = "hybrid_runtime")] tokens_since_rebal: &mut usize|
     -> std::result::Result<(String, f64), String> {
        let Some(spec) = registry.resolve(target_id) else {
            return Err(format!("Unknown model '{target_id}'. Available: {:?}", registry.ids()));
        };
        if let Some(ref cur) = active {
            if cur.spec.id == spec.id {
                return Ok((cur.spec.id.clone(), 0.0));
            }
        }
        let disp = spec.display_name();
        tel.set_loading(
            &spec.id,
            &disp,
            reason,
            registry.catalog_entries(active.as_ref().map(|m| m.spec.id.as_str()), Some(&spec.id)),
        );

        unload_active_model(active);
        hist_prev.clear();
        #[cfg(feature = "hybrid_runtime")]
        {
            *tokens_since_rebal = 0;
        }

        match LoadedModel::load(spec, &registry.defaults) {
            Ok(loaded) => {
                let (hyb_meta, hex_tiers) = loaded.build_hybrid_telemetry();
                let secs = loaded.load_secs;
                let id = loaded.spec.id.clone();
                let name = loaded.spec.display_name();
                let cat = registry.catalog_entries(Some(&id), None);
                tel.set_loaded(
                    id.clone(),
                    name.clone(),
                    loaded.kv_quant.clone(),
                    loaded.eng.max_ctx,
                    loaded.eng.max_batch(),
                    loaded.prefix_cache_mb,
                    loaded.dflash.is_some(),
                    loaded.verify_m.clone(),
                    hyb_meta.clone(),
                    hex_tiers,
                    cat,
                );
                let regime_tag = if hyb_meta.cold_per_layer == 0 && hyb_meta.hot_per_layer > 0 {
                    format!("All-Hot Single-GPU ({}/{} hot, 0 cold, GPU Graphs)", hyb_meta.hot_per_layer, hyb_meta.experts_per_layer)
                } else if hyb_meta.is_hybrid {
                    format!("Hybrid Overflow ({}/{} hot + {} cold)", hyb_meta.hot_per_layer, hyb_meta.experts_per_layer, hyb_meta.cold_per_layer)
                } else {
                    format!("Single GPU ({} experts)", loaded.eng.hp.n_expert)
                };
                tel.push_log(
                    "info",
                    "model",
                    format!(
                        "Loaded {} ({}) in {:.2}s | {} | DFlash2={} | KV={}",
                        id,
                        name,
                        secs,
                        regime_tag,
                        if loaded.dflash.is_some() { "ON" } else { "OFF" },
                        loaded.kv_quant,
                    ),
                );
                *active = Some(loaded);
                Ok((id, secs))
            }
            Err(e) => {
                let msg = format!("Failed to load '{}': {e:#}", spec.id);
                eprintln!("[ModelLoader] {msg}");
                tel.push_log("warn", "engine", msg.clone());
                tel.set_load_error(msg.clone(), registry.catalog_entries(None, None));
                Err(msg)
            }
        }
    };

    loop {
        let cmd = match pending_cmds.pop_front() {
            Some(c) => c,
            None => match rx.recv() {
                Ok(c) => c,
                Err(_) => break,
            },
        };
        let (mut stream, method, path, body) = match cmd {
            WorkerCmd::LoadModel { model_id, reason, reply } => {
                let res = ensure_loaded(
                    &model_id,
                    &reason,
                    &mut active,
                    &mut hist_prev,
                    #[cfg(feature = "hybrid_runtime")]
                    &mut tokens_since_rebal,
                );
                if let Some(rtx) = reply {
                    let _ = rtx.send(res);
                }
                continue;
            }
            WorkerCmd::UnloadModel { reply } => {
                let prev_id = active.as_ref().map(|m| m.spec.id.clone());
                unload_active_model(&mut active);
                hist_prev.clear();
                #[cfg(feature = "hybrid_runtime")]
                {
                    tokens_since_rebal = 0;
                }
                tel.set_unloaded(registry.catalog_entries(None, None));
                if let Some(pid) = prev_id {
                    tel.push_log("info", "model", format!("Unloaded {pid} (GPU VRAM/RAM released)"));
                }
                if let Some(rtx) = reply {
                    let _ = rtx.send(Ok(()));
                }
                continue;
            }
            WorkerCmd::Tune { req: treq, reply } => {
                if let Some(nr) = treq.no_rebalance {
                    runtime_no_rebalance = nr;
                }
                if let Some(at) = treq.adaptive_tms {
                    runtime_adaptive_tms = at;
                }
                if let Some(cb) = treq.c2_batch {
                    runtime_c2_batch = cb;
                }
                if let Some(ref mut cur) = active {
                    if let Some(vm) = treq.verify_m {
                        cur.verify_m = vm.clone();
                        let mut g = tel.inner.lock().unwrap();
                        g.dflash.verify_mode = vm;
                    }
                    if let Some(ag) = treq.adapt_gamma {
                        cur.adapt_gamma = ag;
                    }
                    #[cfg(feature = "hybrid_runtime")]
                    if let Some(rz) = treq.rx_zc {
                        if let Some(ref mut br) = cur.eng.hybrid {
                            br.rx_use_dma = !rz;
                        }
                    }
                }
                let state = if let Some(ref cur) = active {
                    #[cfg(feature = "hybrid_runtime")]
                    let rx_zc = cur.eng.hybrid.as_ref().map_or(false, |b| !b.rx_use_dma);
                    #[cfg(not(feature = "hybrid_runtime"))]
                    let rx_zc = false;
                    json!({
                        "active_model": cur.spec.id,
                        "verify_m": cur.verify_m,
                        "adapt_gamma": cur.adapt_gamma,
                        "adaptive_tms": runtime_adaptive_tms,
                        "verify_t_ms": cur.verify_t_ms,
                        "rx_zc": rx_zc,
                        "no_rebalance": runtime_no_rebalance,
                        "c2_batch": runtime_c2_batch,
                    })
                } else {
                    json!({
                        "active_model": Value::Null,
                        "adaptive_tms": runtime_adaptive_tms,
                        "no_rebalance": runtime_no_rebalance,
                        "c2_batch": runtime_c2_batch,
                    })
                };
                let _ = reply.send(state);
                continue;
            }
            WorkerCmd::Inference { stream, method, path, body } => (stream, method, path, body),
        };
        {
            let mut g = tel.inner.lock().unwrap();
            g.queue_depth = g.queue_depth.saturating_sub(1);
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
                    continue;
                }
            };
            let enable_thinking = cr
                .chat_template_kwargs
                .as_ref()
                .and_then(|v| v.get("enable_thinking"))
                .and_then(|v| v.as_bool());
            let (prompt, thinking_open, images) = render_qwen4_chat_multimodal(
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
            let max_tokens = cr.max_completion_tokens.or(cr.max_tokens).unwrap_or(16384);
            ParsedRequest {
                prompt,
                max_tokens,
                temp: cr.temperature.unwrap_or(0.7),
                top_p: cr.top_p.unwrap_or(0.95),
                top_k: cr.top_k.unwrap_or(20),
                is_stream: cr.stream.unwrap_or(false),
                include_usage: cr.stream_options.as_ref().map_or(false, |o| o.include_usage),
                is_chat: true,
                thinking_open,
                requested_model: cr.model,
                tool_schemas,
                stops: parse_stop_sequences(cr.stop.as_ref()),
                images,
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
                    continue;
                }
            };
            ParsedRequest {
                prompt: cr.prompt,
                max_tokens: cr.max_tokens.unwrap_or(256),
                temp: cr.temperature.unwrap_or(0.0),
                top_p: cr.top_p.unwrap_or(0.95),
                top_k: cr.top_k.unwrap_or(20),
                is_stream: cr.stream.unwrap_or(false),
                include_usage: cr.stream_options.as_ref().map_or(false, |o| o.include_usage),
                is_chat: false,
                thinking_open: false,
                requested_model: cr.model,
                tool_schemas: Default::default(),
                stops: parse_stop_sequences(cr.stop.as_ref()),
                images: Vec::new(),
            }
        } else {
            write_json(
                &mut stream,
                "404 Not Found",
                &json!({"error": {"message": "not found", "type": "not_found"}}).to_string(),
            );
            continue;
        };

        // Resolve target model (auto-loading / hot-swapping if different from active!)
        let target_spec = if let Some(ref m) = req.requested_model {
            match registry.resolve(m) {
                Some(spec) => spec.clone(),
                None => {
                    write_json(
                        &mut stream,
                        "404 Not Found",
                        &json!({"error": {"message": format!("Unknown model '{}'. Available: {:?}", m, registry.ids()), "type": "invalid_request_error"}}).to_string(),
                    );
                    continue;
                }
            }
        } else if let Some(ref cur) = active {
            cur.spec.clone()
        } else if let Some(def) = registry.default_spec() {
            def.clone()
        } else {
            write_json(
                &mut stream,
                "503 Service Unavailable",
                &json!({"error": {"message": "No model configured or loaded", "type": "server_error"}}).to_string(),
            );
            continue;
        };

        if let Err(err_msg) = ensure_loaded(
            &target_spec.id,
            "API auto-swap",
            &mut active,
            &mut hist_prev,
            #[cfg(feature = "hybrid_runtime")]
            &mut tokens_since_rebal,
        ) {
            write_json(
                &mut stream,
                "500 Internal Server Error",
                &json!({"error": {"message": err_msg, "type": "server_error"}}).to_string(),
            );
            continue;
        }

        let loaded = active.as_mut().unwrap();
        let eng = &mut loaded.eng;
        let tok = &loaded.tok;
        let mut dflash = loaded.dflash.as_mut();
        let vision = &mut loaded.vision;
        let prefix_cache = &mut loaded.cache;
        let verify_m = loaded.verify_m.clone();
        let adapt_gamma = loaded.adapt_gamma;
        let verify_t_ms = &mut loaded.verify_t_ms;
        let verify_t_seen = &mut loaded.verify_t_seen;
        let active_model_id = loaded.spec.id.clone();
        let req_model_name = req.requested_model.clone().unwrap_or_else(|| active_model_id.clone());

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        req_counter += 1;
        let req_id = format!("chatcmpl-ferrence-{now}-{req_counter}");

        enum PrefillSeg {
            Text(Vec<i32>),
            Image(std::sync::Arc<crate::vision::EncodedImage>),
        }

        let need_logits = req.temp > 1e-5;
        let use_df = dflash.is_some();
        let short_id = format!("r_{:04}", req_counter);
        let endpoint_tag = if req.is_chat { "chat" } else { "comp" };
        let t_req_total = Instant::now();

        let mut mm_segs: Vec<PrefillSeg> = Vec::new();
        let mut prompt_ids: Vec<i32> = Vec::new();
        let prompt_len: usize;
        if !req.images.is_empty() {
            let Some(ref mut vis) = vision else {
                write_json(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": {"message": format!("Model '{}' does not have a vision projector (mmproj) configured. Switch to one of the Qwen4-35B models for image input.", active_model_id), "type": "invalid_request_error"}}).to_string(),
                );
                continue;
            };
            let mut raw_imgs: Vec<Vec<u8>> = Vec::with_capacity(req.images.len());
            let mut img_err: Option<String> = None;
            for (idx, src) in req.images.iter().enumerate() {
                match decode_image_source(src) {
                    Ok(bytes) => raw_imgs.push(bytes),
                    Err(e) => {
                        img_err = Some(format!("image[{idx}]: {e}"));
                        break;
                    }
                }
            }
            if let Some(e) = img_err {
                write_json(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": {"message": e, "type": "invalid_request_error"}}).to_string(),
                );
                continue;
            }
            let t_vis = Instant::now();
            let mut encoded_imgs = Vec::with_capacity(raw_imgs.len());
            for (idx, bytes) in raw_imgs.iter().enumerate() {
                match vis.encode(bytes) {
                    Ok(enc) => {
                        if enc.n_embd != eng.hp.n_embd {
                            img_err = Some(format!(
                                "vision mmproj n_embd={} does not match model n_embd={}",
                                enc.n_embd, eng.hp.n_embd
                            ));
                            break;
                        }
                        encoded_imgs.push(enc);
                    }
                    Err(e) => {
                        img_err = Some(format!("failed to encode image[{idx}]: {e}"));
                        break;
                    }
                }
            }
            if let Some(e) = img_err {
                tel.push_log("warn", "vision", format!("{short_id}: {e}"));
                write_json(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": {"message": e, "type": "invalid_request_error"}}).to_string(),
                );
                continue;
            }
            let vis_ms = t_vis.elapsed().as_secs_f64() * 1000.0;
            let total_img_toks: usize = encoded_imgs.iter().map(|e| e.n_tokens).sum();
            tel.push_log(
                "info",
                "vision",
                format!(
                    "{short_id}: encoded {} image(s) -> {} visual tok in {:.1} ms (Strix Halo ROCm, 0 MiB RTX 4080)",
                    encoded_imgs.len(),
                    total_img_toks,
                    vis_ms
                ),
            );
            let mut tot = 0usize;
            for part in split_multimodal_prompt(&req.prompt) {
                match part {
                    PromptPart::Text(txt) => {
                        let ids = tok.encode(&txt);
                        if !ids.is_empty() {
                            tot += ids.len();
                            mm_segs.push(PrefillSeg::Text(ids));
                        }
                    }
                    PromptPart::Image(idx) => {
                        if let Some(enc) = encoded_imgs.get(idx) {
                            tot += enc.n_tokens;
                            mm_segs.push(PrefillSeg::Image(enc.clone()));
                        }
                    }
                }
            }
            if !matches!(mm_segs.last(), Some(PrefillSeg::Text(_))) {
                let nl = tok.encode("
");
                tot += nl.len();
                mm_segs.push(PrefillSeg::Text(nl));
            }
            prompt_len = tot;
        } else {
            prompt_ids = tok.encode(&req.prompt);
            prompt_len = prompt_ids.len();
        }

        if prompt_len == 0 {
            write_json(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": "empty prompt", "type": "invalid_request_error"}}).to_string(),
            );
            continue;
        }
        if prompt_len >= eng.max_ctx {
            write_json(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": format!("prompt length {} exceeds max_ctx {}", prompt_len, eng.max_ctx), "type": "invalid_request_error"}}).to_string(),
            );
            continue;
        }

        // The first token comes from prefill. Reserve space for the
        // remaining inputs and report a length stop at the context limit.
        #[cfg(strix_halo)]
        let req = ParsedRequest {
            max_tokens: req.max_tokens.min(eng.max_ctx - prompt_len),
            ..req
        };

        let t_pre = Instant::now();
        {
            let mut g = tel.inner.lock().unwrap();
            g.state = "Prefilling".into();
            g.live_decode_tps = 0.0;
            g.active = Some(ActiveRequestInfo {
                id: short_id.clone(),
                endpoint: endpoint_tag.into(),
                model: req_model_name.clone(),
                prompt_tokens: prompt_len,
                cached_tokens: 0,
                output_tokens: 0,
                max_tokens: req.max_tokens,
                ctx_pos: 0,
                elapsed_s: 0.0,
                decode_tps: 0.0,
                prefill_tps: 0.0,
                dflash_accept: 0.0,
                dflash_draft_ms: 0.0,
                dflash_verify_ms: 0.0,
                temp: req.temp,
            });
            g.ticker_line = format!(
                "{}  server  prefill | {} prompt={} tok{}",
                format_hms(),
                short_id,
                prompt_len,
                if req.images.is_empty() { String::new() } else { format!(" ({} img)", req.images.len()) }
            );
        }

        let mb = eng.max_batch();
        let mut next_tok = 0i32;
        let mut prefill_err: Option<String> = None;

        // === PHASE 2: UNIFIED PREFIX CACHE PREPARE (text + multimodal via disjoint 64-bit keys) ===
        let prompt_keys: Vec<u64> = if !mm_segs.is_empty() {
            let mut keys = Vec::with_capacity(prompt_len);
            for seg in &mm_segs {
                match seg {
                    PrefillSeg::Text(ids) => {
                        keys.extend(ids.iter().map(|&t| (t as u32) as u64));
                    }
                    PrefillSeg::Image(enc) => {
                        for t_i in 0..enc.n_tokens {
                            keys.push(image_token_cache_key(enc.byte_len, enc.hash128, t_i));
                        }
                    }
                }
            }
            keys
        } else {
            prompt_ids.iter().map(|&t| (t as u32) as u64).collect()
        };

        let (mut cached_len, mut cache_mode, mut restore_ms) =
            prefix_cache.prepare_prefill(eng, dflash.as_deref_mut(), &prompt_keys, use_df);

        // Defensive guard: never resume strictly mid-image (rope_delta updates once at image end).
        if !mm_segs.is_empty() && cached_len > 0 {
            let mut cursor = 0usize;
            let mut mid_image = false;
            for seg in &mm_segs {
                let slen = match seg {
                    PrefillSeg::Image(enc) => enc.n_tokens,
                    PrefillSeg::Text(ids) => ids.len(),
                };
                if matches!(seg, PrefillSeg::Image(_)) && cursor < cached_len && cached_len < cursor + slen {
                    mid_image = true;
                    break;
                }
                cursor += slen;
            }
            if mid_image {
                eng.reset();
                if let Some(df) = dflash.as_deref_mut() {
                    df.reset();
                }
                cached_len = 0;
                cache_mode = "mm-cold";
                restore_ms = 0.0;
            }
        }

        if cached_len > 0 {
            if let Ok(mut g) = tel.inner.lock() {
                if let Some(ref mut a) = g.active {
                    a.cached_tokens = cached_len;
                }
            }
        }

        let ckpts = PrefixCache::plan_checkpoints(&prompt_keys, cached_len);

        if !mm_segs.is_empty() {
            // === MULTIMODAL PREFILL (3D IMRoPE + PLE image tokens + DFlash2 tap + Prefix Checkpoints) ===
            let n_segs = mm_segs.len();
            let s1_stream = eng.stage1_stream();
            let mut seg_start = 0usize;
            let mut cp_idx = 0usize;
            for (si, seg) in mm_segs.iter().enumerate() {
                let is_last_seg = si + 1 == n_segs;
                let seg_len = match seg {
                    PrefillSeg::Image(enc) => enc.n_tokens,
                    PrefillSeg::Text(ids) => ids.len(),
                };
                let seg_end = seg_start + seg_len;
                if seg_end <= cached_len {
                    seg_start = seg_end;
                    continue;
                }
                match seg {
                    PrefillSeg::Image(enc) => {
                        let rope0 = (eng.pos as i32) - eng.rope_delta;
                        let mut off = 0usize;
                        while off < enc.n_tokens {
                            let end = (off + mb).min(enc.n_tokens);
                            let chunk_m = end - off;
                            let mut abs_tyx = Vec::with_capacity(chunk_m * 3);
                            for t_i in off..end {
                                if enc.use_mrope {
                                    abs_tyx.push(rope0 + enc.rel_tyx[t_i * 3]);
                                    abs_tyx.push(rope0 + enc.rel_tyx[t_i * 3 + 1]);
                                    abs_tyx.push(rope0 + enc.rel_tyx[t_i * 3 + 2]);
                                } else {
                                    let p1d = rope0 + (t_i as i32);
                                    abs_tyx.push(p1d);
                                    abs_tyx.push(p1d);
                                    abs_tyx.push(p1d);
                                }
                            }
                            let embd_slice = &enc.embd[off * enc.n_embd..end * enc.n_embd];
                            let key_slice = &prompt_keys[seg_start + off..seg_start + end];
                            let pos0 = eng.pos;
                            if let Err(e) = eng.forward_image_chunk(embd_slice, &abs_tyx, key_slice, use_df) {
                                prefill_err = Some(e.to_string());
                                break;
                            }
                            if let Some(df) = dflash.as_deref_mut() {
                                df.inject_context(eng.target_features_ptr(), chunk_m, pos0, s1_stream);
                            }
                            off = end;
                        }
                        if prefill_err.is_some() {
                            break;
                        }
                        eng.rope_delta += (enc.n_tokens as i32) - (enc.n_pos as i32);
                        eng.has_multimodal = true;
                        while cp_idx < ckpts.len() && ckpts[cp_idx] < seg_end {
                            cp_idx += 1;
                        }
                        if cp_idx < ckpts.len() && ckpts[cp_idx] == seg_end {
                            prefix_cache.save_snapshot(eng, if use_df { dflash.as_deref() } else { None });
                            cp_idx += 1;
                        }
                    }
                    PrefillSeg::Text(ids) => {
                        let mut off = cached_len.saturating_sub(seg_start);
                        while off < ids.len() {
                            let global_off = seg_start + off;
                            let next_cp = ckpts.get(cp_idx).copied().unwrap_or(prompt_len);
                            let target_seg_end = if next_cp > global_off && next_cp <= seg_end {
                                next_cp - seg_start
                            } else {
                                ids.len()
                            };
                            let end = (off + mb).min(target_seg_end);
                            let is_final_chunk = is_last_seg && end == ids.len();
                            let pos0 = eng.pos;
                            if use_df {
                                let df = dflash.as_deref_mut().unwrap();
                                if !is_final_chunk {
                                    if let Err(e) = eng.forward_dflash_prefill_only(&ids[off..end]) {
                                        prefill_err = Some(e.to_string());
                                        break;
                                    }
                                    df.inject_context(eng.target_features_ptr(), end - off, pos0, s1_stream);
                                } else {
                                    match eng.forward_dflash_step(&ids[off..end], false, false) {
                                        Ok(v) => {
                                            next_tok = if need_logits {
                                                let (vals, tid_arr) = eng.extract_prefill_topk();
                                                let probs = build_probs_from_topk(
                                                    &vals,
                                                    &tid_arr,
                                                    eng.hp.n_vocab,
                                                    req.temp,
                                                    req.top_k,
                                                    req.top_p,
                                                )
                                                .unwrap_or_else(|| {
                                                    let full = eng.read_prefill_logits();
                                                    build_probs_from_full_logits(&full, req.temp, req.top_k, req.top_p)
                                                });
                                                sample_from_probs(&probs, &mut rng_state)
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
                            } else if !is_final_chunk {
                                if let Err(e) = eng.forward_prefill_only(&ids[off..end]) {
                                    prefill_err = Some(e.to_string());
                                    break;
                                }
                            } else {
                                match eng.forward(&ids[off..end], need_logits) {
                                    Ok((gt, lopt)) => {
                                        next_tok = if let Some(ref l) = lopt {
                                            sample_logits(l, req.temp, req.top_k, req.top_p, &mut rng_state)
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
                            if seg_start + off == next_cp && cp_idx < ckpts.len() {
                                prefix_cache.save_snapshot(eng, if use_df { dflash.as_deref() } else { None });
                                cp_idx += 1;
                            }
                        }
                        if prefill_err.is_some() {
                            break;
                        }
                    }
                }
                seg_start = seg_end;
            }
        } else {

            // === PHASE 1+2: CHUNKED PREFILL WITH STRATEGIC AUTO-CHECKPOINTING ===
            if use_df {
                let df = dflash.as_deref_mut().unwrap();
                let s1_stream = eng.stage1_stream();
                let mut off = cached_len;
                let mut cp_idx = 0usize;
                while off < prompt_ids.len() {
                    let next_cp = ckpts.get(cp_idx).copied().unwrap_or(prompt_ids.len());
                    let target_end = next_cp.min(prompt_ids.len());
                    let end = (off + mb).min(target_end);
                    let pos0 = eng.pos;
                    if !df.needs_prefill_taps(target_end - end) {
                        if let Err(e) = eng.forward_prefill_only(&prompt_ids[off..end]) {
                            prefill_err = Some(e.to_string());
                            break;
                        }
                    } else if end < prompt_ids.len() {
                        if let Err(e) = eng.forward_dflash_prefill_only(&prompt_ids[off..end]) {
                            prefill_err = Some(e.to_string());
                            break;
                        }
                        df.inject_context(eng.target_features_ptr(), end - off, pos0, s1_stream);
                    } else {
                        match eng.forward_dflash_step(&prompt_ids[off..end], false, false) {
                            Ok(v) => {
                                next_tok = if need_logits {
                                    let (vals, ids) = eng.extract_prefill_topk();
                                    let probs = build_probs_from_topk(
                                        &vals,
                                        &ids,
                                        eng.hp.n_vocab,
                                        req.temp,
                                        req.top_k,
                                        req.top_p,
                                    )
                                    .unwrap_or_else(|| {
                                        let full = eng.read_prefill_logits();
                                        build_probs_from_full_logits(&full, req.temp, req.top_k, req.top_p)
                                    });
                                    sample_from_probs(&probs, &mut rng_state)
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
                while off < prompt_ids.len() {
                    let next_cp = ckpts.get(cp_idx).copied().unwrap_or(prompt_ids.len());
                    let target_end = next_cp.min(prompt_ids.len());
                    let end = (off + mb).min(target_end);
                    if end < prompt_ids.len() {
                        if let Err(e) = eng.forward_prefill_only(&prompt_ids[off..end]) {
                            prefill_err = Some(e.to_string());
                            break;
                        }
                    } else {
                        match eng.forward(&prompt_ids[off..end], need_logits) {
                            Ok((gt, lopt)) => {
                                next_tok = if let Some(ref l) = lopt {
                                    sample_logits(l, req.temp, req.top_k, req.top_p, &mut rng_state)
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
        }

        if let Some(e) = prefill_err {
            {
                let mut g = tel.inner.lock().unwrap();
                g.state = "Idle".into();
                g.active = None;
            }
            tel.push_log("warn", "engine", format!("prefill error on {short_id}: {e}"));
            write_json(
                &mut stream,
                "500 Internal Server Error",
                &json!({"error": {"message": e, "type": "server_error"}}).to_string(),
            );
            continue;
        }

        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let prefilled_n = prompt_len - cached_len;

        if req.is_stream {
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n",
            );
            let _ = stream.flush();
        }

        let mut parser = Qwen4OutputParser::new(
            req.is_chat && req.thinking_open,
            req.tool_schemas.clone(),
            format!("{req_counter}"),
        );
        let mut raw_text = String::new();
        let mut raw_comp_text = String::new();
        let mut gen_count = 0usize;
        let mut sent_role = false;
        let mut hit_eos = false;
        let mut client_disconnected = false;
        let pre_s = pre_ms / 1000.0;
        let pre_tps = if prefilled_n > 0 && pre_s > 1e-4 { prefilled_n as f64 / pre_s } else { 0.0 };
        #[cfg(feature = "hybrid_runtime")]
        if cached_len == 0 && prefilled_n >= 64 && !runtime_no_rebalance && eng.hybrid.is_some() {
            let (swaps, rebal_ms) = eng.rebalance_hybrid_experts(12);
            if swaps > 0 {
                let tot_swaps = eng.hybrid.as_ref().map_or(0, |b| b.rebal.total_swaps);
                let nl = eng.weights.layers.len().min(40);
                let hex_stride = (eng.hp.n_expert / 16).max(1);
                let mut new_tiers = [0u8; HEX_COUNT];
                for il in 0..nl {
                    if let Some(ref hc) = eng.weights.layers[il].hybrid_cold {
                        for b in 0..16 {
                            let eid = b * hex_stride + ((il * 5 + b * 3) % hex_stride);
                            let is_hot = hc.expert_map_host.get(eid).copied().unwrap_or(-1) >= 0;
                            new_tiers[il * 16 + b] = if is_hot { 0 } else { 1 };
                        }
                    }
                }
                {
                    let mut g = tel.inner.lock().unwrap();
                    g.hex_tiers = new_tiers;
                }
                let msg = format!(
                    "Post-prefill rebalance: swapped {swaps} experts (hot <-> cold) in {rebal_ms:.1} ms (total={tot_swaps})"
                );
                tel.push_log("info", "hybrid", msg.clone());
                println!("[Hybrid] {msg}");
            }
        }
        let _ = sync_hybrid_telemetry(eng, &tel, &mut hist_prev, true);
        {
            let mut g = tel.inner.lock().unwrap();
            g.state = if req.is_chat && req.thinking_open { "Thinking".into() } else { "Generating".into() };
            g.live_prefill_tps = pre_tps;
            if pre_tps > g.pending_prefill_peak { g.pending_prefill_peak = pre_tps; }
            if pre_tps > g.best_prefill_tps { g.best_prefill_tps = pre_tps; }
            g.time_reading_s += pre_s;
            g.prompt_tokens_total += prompt_len as u64;
            g.reused_from_cache_total += cached_len as u64;
            g.prefix_cache.entries = prefix_cache.entry_count();
            g.prefix_cache.used_mb = prefix_cache.total_mb();
            g.prefix_cache.hits_live = prefix_cache.hits_live;
            g.prefix_cache.hits_ckpt_fast = prefix_cache.hits_ckpt_fast;
            g.prefix_cache.hits_ckpt_full = prefix_cache.hits_ckpt_full;
            g.prefix_cache.misses = prefix_cache.misses;
            g.prefix_cache.evictions = prefix_cache.evictions;
            if let Some(ref mut a) = g.active {
                a.cached_tokens = cached_len;
                a.prefill_tps = pre_tps;
                a.ctx_pos = eng.pos;
            }
        }
        let t_dec = Instant::now();
        let mut last_hist_sample = Instant::now();
        let eos_id = eng.hp.eos_token_id;

        let mut utf8_dec = crate::tokenizer::Utf8StreamDecoder::new();
        let mut process_token = |t: i32,
                                     gc: &mut usize,
                                     st: &mut TcpStream,
                                     parser: &mut Qwen4OutputParser,
                                     raw_text: &mut String,
                                     raw_comp_text: &mut String,
                                     sent_role: &mut bool,
                                     hit_eos: &mut bool,
                                     disc: &mut bool|
         -> bool {
            if t == eos_id || t == 248046 || t == 248044 {
                *hit_eos = true;
                return false;
            }
            let raw_piece = utf8_dec.push_token(tok, t);
            let (piece, stopped) = apply_stop_check(raw_text, &raw_piece, &req.stops, &mut utf8_dec);
            *gc += 1;

            if req.is_chat {
                if !piece.is_empty() {
                    let evs = parser.push(&piece);
                    if req.is_stream && !evs.is_empty() {
                        if !emit_stream_events(evs, st, &req_id, now, &req_model_name, sent_role) {
                            *disc = true;
                            return false;
                        }
                    }
                }
            } else if !piece.is_empty() {
                if req.is_stream {
                    let chunk = json!({
                        "id": req_id, "object": "text_completion", "created": now, "model": req_model_name,
                        "choices": [{"index": 0, "text": piece, "finish_reason": Value::Null}]
                    });
                    if !write_sse_chunk(st, &chunk) {
                        *disc = true;
                        return false;
                    }
                } else {
                    raw_comp_text.push_str(&piece);
                }
            }

            if stopped {
                *hit_eos = true;
                return false;
            }
            true
        };

        let mut df_rounds = 0usize;
        let mut df_commits = 0usize;
        let mut req_copy_hits = 0usize;
        let mut slot1: Option<Slot1Session> = None;
        let mut c2_extra_tokens: usize = 0;
        let mut win_t0 = t_dec;
        let mut win_toks_base: usize = 0;
        let mut win_tps: f64 = 0.0;
        let mut live_dec_toks: usize = 0;
        if use_df {
            let df = dflash.as_deref_mut().unwrap();
            let (lm_ptr, lm_dt) = eng.lm_head_info();
            let s1_stream = eng.stage1_stream();

            let mut alive = process_token(
                next_tok,
                &mut gen_count,
                &mut stream,
                &mut parser,
                &mut raw_text,
                &mut raw_comp_text,
                &mut sent_role,
                &mut hit_eos,
                &mut client_disconnected,
            );
            let half_ctx = eng.c2_max_ctx();
            let no_copy_draft = std::env::var("FERRENCE_NO_COPY_DRAFT").map_or(false, |v| v == "1");
            let no_async_draft = std::env::var("FERRENCE_NO_ASYNC_DRAFT").map_or(false, |v| v == "1");
            let log_host_gap = std::env::var("FERRENCE_LOG_HOST_GAP").map_or(false, |v| v == "1");
            let mut copy_drafter = crate::dflash::CopyDrafter::new(&prompt_ids);
            copy_drafter.push_slice(&[next_tok]);
            let allow_m16_copy = eng.can_verify_m16() && verify_m == "auto" && std::env::var("FERRENCE_COPY_M16").map_or(false, |v| v == "1");
            enum PendingDraft {
                Copy(crate::dflash::CopyDraft),
                GpuAsync { t_launch: Instant },
            }
            let mut pending_draft: Option<PendingDraft> = None;
            let mut last_vf_end: Option<Instant> = None;
            let mut host_gap_sum_ms = 0.0f64;
            let mut host_gap_cnt = 0usize;
            let mut copy_draft_hits = 0usize;
            let single_room = crate::dflash::SINGLE_VERIFY_ROOM;
            while alive && gen_count < req.max_tokens {
                if slot1.is_some() {
                    if eng.pos + 8 > half_ctx { break; }
                } else if eng.pos + single_room > eng.max_ctx {
                    break;
                }
                // Continuous 2-slot batching (C2): opportunistically admit a queued same-model request into Slot 1!
                if slot1.is_none()
                    && runtime_c2_batch
                    && !eng.has_multimodal
                    && pending_cmds.is_empty()
                    && eng.pos + 16 <= half_ctx
                {
                    if let Ok(cmd) = rx.try_recv() {
                        match cmd {
                            WorkerCmd::Inference { stream: mut st1, method: m1, path: p1, body: b1 } => {
                                match parse_inference_request(&m1, &p1, &b1) {
                                    Ok(req1) => {
                                        let same_model = match req1.requested_model {
                                            None => true,
                                            Some(ref rm) => registry.resolve(rm).map_or(false, |sp| sp.id == active_model_id),
                                        };
                                        let p1_ids = tok.encode(&req1.prompt);
                                        if same_model
                                            && req1.images.is_empty()
                                            && !p1_ids.is_empty()
                                            && p1_ids.len() + 16 <= half_ctx
                                            && eng.ensure_c2_slot()
                                        {
                                            {
                                                let mut g = tel.inner.lock().unwrap();
                                                g.queue_depth = g.queue_depth.saturating_sub(1);
                                            }
                                            if let Some(PendingDraft::GpuAsync { .. }) = pending_draft.take() {
                                                let _ = df.finish_draft_block_async(s1_stream);
                                            }
                                            pending_draft = None;
                                            df.ensure_c2_slot1(lm_ptr, lm_dt, s1_stream);
                                            eng.reset_slot1();
                                            df.reset_slot(1);

                                            let t_s1_tot = Instant::now();
                                            let t_s1_pre = Instant::now();
                                            let need_l1 = req1.temp > 1e-5;
                                            let mut off1 = 0usize;
                                            let mut next_tok1 = 0i32;
                                            let mut pre1_ok = true;
                                            while off1 < p1_ids.len() {
                                                let end1 = (off1 + mb).min(p1_ids.len());
                                                let p1_pos0 = eng.slot1_pos();
                                                if end1 < p1_ids.len() {
                                                    if eng.forward_slot1_dflash_prefill_only(&p1_ids[off1..end1]).is_err() {
                                                        pre1_ok = false;
                                                        break;
                                                    }
                                                    df.inject_context_slot(1, eng.target_features_ptr_at(0), end1 - off1, p1_pos0, s1_stream);
                                                } else {
                                                    match eng.forward_slot1_dflash_step(&p1_ids[off1..end1], false, false) {
                                                        Ok(v) => {
                                                            next_tok1 = if need_l1 {
                                                                let (vals, ids) = eng.extract_prefill_topk();
                                                                let probs = build_probs_from_topk(
                                                                    &vals, &ids, eng.hp.n_vocab, req1.temp, req1.top_k, req1.top_p,
                                                                )
                                                                .unwrap_or_else(|| {
                                                                    let full = eng.read_prefill_logits();
                                                                    build_probs_from_full_logits(&full, req1.temp, req1.top_k, req1.top_p)
                                                                });
                                                                sample_from_probs(&probs, &mut rng_state)
                                                            } else {
                                                                v[0]
                                                            };
                                                            df.inject_context_slot(1, eng.target_features_ptr_at(0), end1 - off1, p1_pos0, s1_stream);
                                                        }
                                                        Err(_) => {
                                                            pre1_ok = false;
                                                            break;
                                                        }
                                                    }
                                                }
                                                off1 = end1;
                                            }
                                            if pre1_ok {
                                                let pre1_ms = t_s1_pre.elapsed().as_secs_f64() * 1000.0;
                                                let now1 = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
                                                req_counter += 1;
                                                let req1_id = format!("chatcmpl-ferrence-{now1}-{req_counter}");
                                                let short1_id = format!("r_{:04}", req_counter);
                                                let ep1 = if req1.is_chat { "chat" } else { "comp" };
                                                let model1_name = req1.requested_model.clone().unwrap_or_else(|| active_model_id.clone());
                                                if req1.is_stream {
                                                    let _ = st1.write_all(
                                                        b"HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache
Access-Control-Allow-Origin: *
Access-Control-Allow-Headers: *
Connection: close

",
                                                    );
                                                    let _ = st1.flush();
                                                }
                                                let parser1 = Qwen4OutputParser::new(
                                                    req1.is_chat && req1.thinking_open,
                                                    req1.tool_schemas.clone(),
                                                    format!("{req_counter}"),
                                                );
                                                let mut sess = Slot1Session {
                                                    stream: st1,
                                                    method: m1,
                                                    path: p1,
                                                    req: req1,
                                                    req_id: req1_id,
                                                    short_id: short1_id,
                                                    endpoint_tag: ep1,
                                                    now: now1,
                                                    req_model_name: model1_name,
                                                    prompt_len: p1_ids.len(),
                                                    need_logits: need_l1,
                                                    pre_ms: pre1_ms,
                                                    t_req_total: t_s1_tot,
                                                    t_dec: Instant::now(),
                                                    parser: parser1,
                                                    utf8_dec: crate::tokenizer::Utf8StreamDecoder::new(),
                                                    raw_text: String::new(),
                                                    raw_comp_text: String::new(),
                                                    gen_count: 0,
                                                    sent_role: false,
                                                    hit_eos: false,
                                                    client_disconnected: false,
                                                    next_tok: next_tok1,
                                                    alive: true,
                                                    df_rounds: 0,
                                                    df_commits: 0,
                                                };
                                                sess.alive = sess.process_token(next_tok1, tok, eos_id);
                                                if !sess.alive || sess.gen_count >= sess.req.max_tokens || eng.slot1_pos() + 8 > half_ctx {
                                                    c2_extra_tokens += sess.finish_and_send(eng, &tel, &mut hist_prev);
                                                } else {
                                                    slot1 = Some(sess);
                                                }
                                            } else {
                                                write_json(&mut st1, "500 Internal Server Error", &json!({"error": {"message": "slot1 prefill failed", "type": "server_error"}}).to_string());
                                            }
                                        } else {
                                            pending_cmds.push_back(WorkerCmd::Inference { stream: st1, method: m1, path: p1, body: b1 });
                                        }
                                    }
                                    Err(_) => {
                                        pending_cmds.push_back(WorkerCmd::Inference { stream: st1, method: m1, path: p1, body: b1 });
                                    }
                                }
                            }
                            other => {
                                pending_cmds.push_back(other);
                            }
                        }
                    }
                }

                if let Some(ref mut s1) = slot1 {
                    // === C2 LOCK-STEP BATCHED DFLASH2 STEP (Slot 0 + Slot 1 sharing ONE MoE + LM Head pass!) ===
                    let pos0 = eng.pos;
                    let pos1 = eng.slot1_pos();
                    let t_dr0 = Instant::now();
                    let (drafts0, confs0) = df.draft_block_with_conf_slot(0, next_tok, pos0, lm_ptr, lm_dt, s1_stream);
                    let (drafts1, confs1) = df.draft_block_with_conf_slot(1, s1.next_tok, pos1, lm_ptr, lm_dt, s1_stream);
                    let dr_ms = t_dr0.elapsed().as_secs_f64() * 1000.0;

                    let rem0 = (req.max_tokens - gen_count).min(6).max(2);
                    let rem1 = (s1.req.max_tokens - s1.gen_count).min(6).max(2);
                    let mut m0 = if runtime_adaptive_tms {
                        crate::dflash::choose_verify_m_with_table(&verify_m, adapt_gamma, &confs0, rem0, verify_t_ms)
                    } else {
                        crate::dflash::choose_verify_m(&verify_m, adapt_gamma, &confs0, rem0)
                    }.clamp(2, 6);
                    let mut m1 = if runtime_adaptive_tms {
                        crate::dflash::choose_verify_m_with_table(&verify_m, adapt_gamma, &confs1, rem1, verify_t_ms)
                    } else {
                        crate::dflash::choose_verify_m(&verify_m, adapt_gamma, &confs1, rem1)
                    }.clamp(2, 6);
                    while m0 + m1 > 8 {
                        if m0 >= m1 { m0 -= 1; } else { m1 -= 1; }
                    }
                    m0 = m0.min(half_ctx.saturating_sub(pos0).max(2));
                    m1 = m1.min(half_ctx.saturating_sub(pos1).max(2));

                    let mut blk0 = [0i32; 8];
                    blk0[0] = next_tok;
                    blk0[1..8].copy_from_slice(&drafts0);
                    let mut blk1 = [0i32; 8];
                    blk1[0] = s1.next_tok;
                    blk1[1..8].copy_from_slice(&drafts1);

                    let t_vf0 = Instant::now();
                    let (tn0, tn1) = match eng.forward_c2_dflash_step(&blk0[..m0], &blk1[..m1]) {
                        Ok(v) => v,
                        Err(_) => break,
                    };
                    let vf_ms = t_vf0.elapsed().as_secs_f64() * 1000.0;
                    let m_tot = m0 + m1;

                    let topk_pair = if need_logits || s1.need_logits {
                        Some(eng.extract_verify_topk(m_tot))
                    } else {
                        None
                    };
                    let n_vocab = eng.hp.n_vocab;

                    let emitted0: Vec<i32> = if need_logits {
                        let (ref vals, ref ids) = topk_pair.as_ref().unwrap();
                        spec_verify_sample_with_provider(m0, &drafts0, &mut rng_state, |row| {
                            let off = row * TOPK_CANDIDATES;
                            build_probs_from_topk(
                                &vals[off..off + TOPK_CANDIDATES],
                                &ids[off..off + TOPK_CANDIDATES],
                                n_vocab, req.temp, req.top_k, req.top_p,
                            )
                            .unwrap_or_else(|| {
                                let full = eng.read_verify_logits_row(row);
                                build_probs_from_full_logits(&full, req.temp, req.top_k, req.top_p)
                            })
                        })
                    } else {
                        let mut nm = 0usize;
                        for i in 0..(m0 - 1) {
                            if tn0[i] == drafts0[i] { nm += 1; } else { break; }
                        }
                        tn0[..nm + 1].to_vec()
                    };

                    let emitted1: Vec<i32> = if s1.need_logits {
                        let (ref vals, ref ids) = topk_pair.as_ref().unwrap();
                        spec_verify_sample_with_provider(m1, &drafts1, &mut rng_state, |row| {
                            let g_row = m0 + row;
                            let off = g_row * TOPK_CANDIDATES;
                            build_probs_from_topk(
                                &vals[off..off + TOPK_CANDIDATES],
                                &ids[off..off + TOPK_CANDIDATES],
                                n_vocab, s1.req.temp, s1.req.top_k, s1.req.top_p,
                            )
                            .unwrap_or_else(|| {
                                let full = eng.read_verify_logits_row(g_row);
                                build_probs_from_full_logits(&full, s1.req.temp, s1.req.top_k, s1.req.top_p)
                            })
                        })
                    } else {
                        let mut nm = 0usize;
                        for i in 0..(m1 - 1) {
                            if tn1[i] == drafts1[i] { nm += 1; } else { break; }
                        }
                        tn1[..nm + 1].to_vec()
                    };

                    let nc0 = emitted0.len();
                    let nc1 = emitted1.len();
                    df_rounds += 1;
                    df_commits += nc0;
                    s1.df_rounds += 1;
                    s1.df_commits += nc1;

                    eng.rollback_verify_c2(m0, nc0, m1, nc1);
                    df.inject_context_slot(0, eng.target_features_ptr_at(0), nc0, pos0, s1_stream);
                    df.inject_context_slot(1, eng.target_features_ptr_at(m0), nc1, pos1, s1_stream);

                    for &tok_out in &emitted0 {
                        if gen_count >= req.max_tokens { alive = false; break; }
                        if !process_token(
                            tok_out, &mut gen_count, &mut stream, &mut parser,
                            &mut raw_text, &mut raw_comp_text, &mut sent_role, &mut hit_eos, &mut client_disconnected,
                        ) {
                            alive = false;
                            break;
                        }
                    }
                    next_tok = emitted0[nc0 - 1];
                    copy_drafter.push_slice(&emitted0);

                    for &tok_out in &emitted1 {
                        if s1.gen_count >= s1.req.max_tokens { s1.alive = false; break; }
                        if !s1.process_token(tok_out, tok, eos_id) {
                            s1.alive = false;
                            break;
                        }
                    }
                    s1.next_tok = emitted1[nc1 - 1];

                    let s1_done = !s1.alive || s1.gen_count >= s1.req.max_tokens || eng.slot1_pos() + 8 > half_ctx;
                    let do_hist = last_hist_sample.elapsed().as_millis() >= 450;
                    if do_hist { last_hist_sample = Instant::now(); }
                    let hot_pct_now = sync_hybrid_telemetry(eng, &tel, &mut hist_prev, do_hist);
                    live_dec_toks += nc0 + nc1;
                    let win_dt = win_t0.elapsed().as_secs_f64();
                    let win_dtoks = live_dec_toks.saturating_sub(win_toks_base);
                    let live_tps = if win_dt >= 0.45 && win_dtoks > 0 {
                        let inst = win_dtoks as f64 / win_dt;
                        win_tps = if win_tps > 0.0 { 0.45 * win_tps + 0.55 * inst } else { inst };
                        win_t0 = Instant::now();
                        win_toks_base = live_dec_toks;
                        win_tps
                    } else if win_tps > 0.0 {
                        if win_dt >= 0.18 && win_dtoks > 0 {
                            0.65 * win_tps + 0.35 * (win_dtoks as f64 / win_dt)
                        } else {
                            win_tps
                        }
                    } else {
                        let dec_el = t_dec.elapsed().as_secs_f64();
                        if live_dec_toks > 0 && dec_el > 1e-4 { live_dec_toks as f64 / dec_el } else { 0.0 }
                    };
                    let acc_now = if df_rounds > 0 { df_commits as f64 / df_rounds as f64 } else { 0.0 };
                    {
                        let mut g = tel.inner.lock().unwrap();
                        g.state = "Generating (C2)".into();
                        g.live_decode_tps = live_tps;
                        g.dflash.total_rounds += 2;
                        g.dflash.total_commits += (nc0 + nc1) as u64;
                        g.dflash.avg_accept = if g.dflash.total_rounds > 0 {
                            g.dflash.total_commits as f64 / g.dflash.total_rounds as f64
                        } else { 0.0 };
                        g.dflash.last_draft_ms = dr_ms;
                        g.dflash.last_verify_ms = vf_ms;
                        if m_tot < 9 { g.dflash.m_hist[m_tot] += 1; }
                        if let Some(ref mut a) = g.active {
                            a.output_tokens = gen_count;
                            a.ctx_pos = eng.pos;
                            a.elapsed_s = t_req_total.elapsed().as_secs_f64();
                            a.decode_tps = live_tps;
                            a.dflash_accept = acc_now;
                            a.dflash_draft_ms = dr_ms;
                            a.dflash_verify_ms = vf_ms;
                        }
                        g.ticker_line = format!(
                            "{}  server  C2 | {} tg={}/{} + {} tg={}/{} | hot {:.1}%",
                            format_hms(), short_id, gen_count, req.max_tokens, s1.short_id, s1.gen_count, s1.req.max_tokens, hot_pct_now
                        );
                    }
                    if s1_done {
                        let done_s1 = slot1.take().unwrap();
                        c2_extra_tokens += done_s1.finish_and_send(eng, &tel, &mut hist_prev);
                    }
                    continue;
                }

                let pos0 = eng.pos;
                let rem = req.max_tokens - gen_count;
                if let Some(t_ve) = last_vf_end.take() {
                    host_gap_sum_ms += t_ve.elapsed().as_secs_f64() * 1000.0;
                    host_gap_cnt += 1;
                }
                let choose_copy_m = |cd: &crate::dflash::CopyDraft, rem_now: usize, pos_now: usize, max_ctx: usize, vt: &[f64; 9]| -> usize {
                    if cd.widened_m16 && allow_m16_copy && rem_now >= 16 && pos_now + 16 <= max_ctx {
                        return 16;
                    }
                    if runtime_adaptive_tms {
                        cd.verify_width(&verify_m, adapt_gamma, rem_now, vt)
                    } else {
                        cd.verify_width(&verify_m, adapt_gamma, rem_now, &crate::dflash::default_verify_t_ms())
                    }
                };
                let mut used_copy_draft = false;
                let (drafts_vec, dr_ms, m_use): (Vec<i32>, f64, usize) = match pending_draft.take() {
                    Some(PendingDraft::Copy(cd)) => {
                        used_copy_draft = true;
                        copy_draft_hits += 1;
                        req_copy_hits += 1;
                        let mu = choose_copy_m(&cd, rem, pos0, eng.max_ctx, verify_t_ms);
                        (cd.drafts, 0.0f64, mu)
                    }
                    Some(PendingDraft::GpuAsync { t_launch }) => {
                        let (d, c) = df.finish_draft_block_async(s1_stream);
                        let d_ms = t_launch.elapsed().as_secs_f64() * 1000.0;
                        let mu = if runtime_adaptive_tms {
                            crate::dflash::choose_verify_m_with_table(&verify_m, adapt_gamma, &c, rem, verify_t_ms)
                        } else {
                            crate::dflash::choose_verify_m(&verify_m, adapt_gamma, &c, rem)
                        };
                        (d.to_vec(), d_ms, mu)
                    }
                    None => {
                        let copy_opt = if !no_copy_draft {
                            copy_drafter.draft(rem, allow_m16_copy && pos0 + 16 <= eng.max_ctx)
                        } else {
                            None
                        };
                        if let Some(cd) = copy_opt {
                            used_copy_draft = true;
                            copy_draft_hits += 1;
                            req_copy_hits += 1;
                            let mu = choose_copy_m(&cd, rem, pos0, eng.max_ctx, verify_t_ms);
                            (cd.drafts, 0.0f64, mu)
                        } else {
                            let t_dr0 = Instant::now();
                            let (d, c) = df.draft_block_with_conf(next_tok, pos0, lm_ptr, lm_dt, s1_stream);
                            let d_ms = t_dr0.elapsed().as_secs_f64() * 1000.0;
                            let mu = if runtime_adaptive_tms {
                                crate::dflash::choose_verify_m_with_table(&verify_m, adapt_gamma, &c, rem, verify_t_ms)
                            } else {
                                crate::dflash::choose_verify_m(&verify_m, adapt_gamma, &c, rem)
                            };
                            (d.to_vec(), d_ms, mu)
                        }
                    }
                };
                let mut block = [0i32; 16];
                block[0] = next_tok;
                let m_use = m_use.min(eng.max_ctx - pos0);
                let n_copy_blk = (m_use - 1).min(drafts_vec.len());
                block[1..1 + n_copy_blk].copy_from_slice(&drafts_vec[..n_copy_blk]);
                let t_vf0 = Instant::now();
                let target_next = match eng.forward_dflash_step(&block[..m_use], true, true) {
                    Ok(v) => v,
                    Err(_) => break,
                };
                let vf_ms = t_vf0.elapsed().as_secs_f64() * 1000.0;
                if !used_copy_draft && runtime_adaptive_tms && (2..=8).contains(&m_use) && (dr_ms + vf_ms) < 200.0 {
                    let obs = dr_ms + vf_ms;
                    let base_ref = crate::dflash::default_verify_t_ms();
                    // Cross-M plausibility check: find the fastest (warmest) scale already observed
                    // across any M in 2..=8 so a single cold NVMe PLE page fault on seen==1 of a new M
                    // can NEVER poison verify_t_ms[m_use..=8] and lock out larger M!
                    let mut min_scale = f64::INFINITY;
                    for k in 2..=8 {
                        if verify_t_seen[k] >= 1 {
                            let sc = verify_t_ms[k] / base_ref[k].max(1.0);
                            if sc < min_scale {
                                min_scale = sc;
                            }
                        }
                    }
                    let obs_scale = obs / base_ref[m_use].max(1.0);
                    let is_cold_spike = min_scale.is_finite() && obs > base_ref[m_use] * min_scale * 1.85;
                    if !is_cold_spike {
                        verify_t_seen[m_use] += 1;
                        let seen = verify_t_seen[m_use];
                        // If this fresh clean observation is much faster than an earlier cold-start
                        // seen<=2 entry at another M, purge that stale spike and re-anchor it cleanly.
                        if !min_scale.is_finite() || obs_scale < min_scale {
                            for k in 2..=8 {
                                if k != m_use && verify_t_seen[k] <= 2 && verify_t_ms[k] > base_ref[k] * obs_scale * 1.85 {
                                    verify_t_seen[k] = 0;
                                    verify_t_ms[k] = base_ref[k] * obs_scale;
                                }
                            }
                        }
                        if seen == 1 {
                            for k in 2..=8 {
                                if verify_t_seen[k] == 0 {
                                    verify_t_ms[k] = base_ref[k] * obs_scale;
                                }
                            }
                            verify_t_ms[m_use] = obs;
                        } else if seen <= 4 {
                            if obs < verify_t_ms[m_use] {
                                verify_t_ms[m_use] = obs;
                                for k in 2..=8 {
                                    if verify_t_seen[k] == 0 {
                                        verify_t_ms[k] = base_ref[k] * obs_scale;
                                    }
                                }
                            } else if obs <= verify_t_ms[m_use] * 1.45 {
                                verify_t_ms[m_use] = verify_t_ms[m_use] * 0.7 + obs * 0.3;
                            }
                        } else if obs <= verify_t_ms[m_use] * 1.65 {
                            let alpha = if obs < verify_t_ms[m_use] { 0.30 } else { 0.12 };
                            verify_t_ms[m_use] = verify_t_ms[m_use] * (1.0 - alpha) + obs * alpha;
                        }
                        // Bidirectional monotone clamp anchored at freshly measured m_use
                        for k in (2..m_use).rev() {
                            if verify_t_ms[k] > verify_t_ms[k + 1] {
                                verify_t_ms[k] = verify_t_ms[k + 1];
                            }
                        }
                        for k in (m_use + 1)..=8 {
                            if verify_t_ms[k] < verify_t_ms[k - 1] {
                                verify_t_ms[k] = verify_t_ms[k - 1];
                            }
                        }
                    }
                }
                let mut emitted: Vec<i32> = if need_logits {
                    let (vals, ids) = eng.extract_verify_topk(m_use);
                    let n_vocab = eng.hp.n_vocab;
                    spec_verify_sample_with_provider(m_use, &drafts_vec, &mut rng_state, |row| {
                        let off = row * TOPK_CANDIDATES;
                        build_probs_from_topk(
                            &vals[off..off + TOPK_CANDIDATES],
                            &ids[off..off + TOPK_CANDIDATES],
                            n_vocab,
                            req.temp,
                            req.top_k,
                            req.top_p,
                        )
                        .unwrap_or_else(|| {
                            let full = eng.read_verify_logits_row(row);
                            build_probs_from_full_logits(&full, req.temp, req.top_k, req.top_p)
                        })
                    })
                } else {
                    let mut n_match = 0usize;
                    for i in 0..(m_use - 1) {
                        if target_next[i] == drafts_vec[i] {
                            n_match += 1;
                        } else {
                            break;
                        }
                    }
                    target_next[..n_match + 1].to_vec()
                };
                let n_commit = crate::dflash::committed_prefix(
                    &emitted, rem, &[eos_id, 248046, 248044],
                );
                emitted.truncate(n_commit);
                df_rounds += 1;
                df_commits += n_commit;
                if used_copy_draft {
                    copy_drafter.record_outcome(m_use.saturating_sub(1), n_commit.saturating_sub(1));
                } else {
                    copy_drafter.note_dflash_round();
                }
                eng.rollback_verify(m_use, n_commit);
                df.inject_context(eng.target_features_ptr(), n_commit, pos0, s1_stream);
                next_tok = emitted[n_commit - 1];
                copy_drafter.push_slice(&emitted);
                let next_rem = req.max_tokens.saturating_sub(gen_count + n_commit);
                let will_continue = next_rem > 0
                    && eng.pos + single_room <= eng.max_ctx
                    && !emitted.iter().any(|&t| t == eos_id || t == 248046 || t == 248044);
                if will_continue {
                    if !no_copy_draft {
                        if let Some(cd) = copy_drafter.draft(next_rem, allow_m16_copy && eng.pos + 16 <= eng.max_ctx) {
                            pending_draft = Some(PendingDraft::Copy(cd));
                        }
                    }
                    if pending_draft.is_none() && !no_async_draft && slot1.is_none() {
                        if df.launch_draft_block_async(0, next_tok, eng.pos, s1_stream) {
                            pending_draft = Some(PendingDraft::GpuAsync { t_launch: Instant::now() });
                        }
                    }
                }
                last_vf_end = Some(Instant::now());
                for &tok_out in &emitted {
                    if gen_count >= req.max_tokens {
                        alive = false;
                        break;
                    }
                    if !process_token(
                        tok_out,
                        &mut gen_count,
                        &mut stream,
                        &mut parser,
                        &mut raw_text,
                        &mut raw_comp_text,
                        &mut sent_role,
                        &mut hit_eos,
                        &mut client_disconnected,
                    ) {
                        alive = false;
                        break;
                    }
                }
                let do_hist = last_hist_sample.elapsed().as_millis() >= 450;
                if do_hist { last_hist_sample = Instant::now(); }
                let hot_pct_now = sync_hybrid_telemetry(eng, &tel, &mut hist_prev, do_hist);
                live_dec_toks += n_commit;
                let win_dt = win_t0.elapsed().as_secs_f64();
                let win_dtoks = live_dec_toks.saturating_sub(win_toks_base);
                let live_tps = if win_dt >= 0.45 && win_dtoks > 0 {
                    let inst = win_dtoks as f64 / win_dt;
                    win_tps = if win_tps > 0.0 { 0.45 * win_tps + 0.55 * inst } else { inst };
                    win_t0 = Instant::now();
                    win_toks_base = live_dec_toks;
                    win_tps
                } else if win_tps > 0.0 {
                    if win_dt >= 0.18 && win_dtoks > 0 {
                        0.65 * win_tps + 0.35 * (win_dtoks as f64 / win_dt)
                    } else {
                        win_tps
                    }
                } else {
                    let dec_el = t_dec.elapsed().as_secs_f64();
                    if live_dec_toks > 0 && dec_el > 1e-4 { live_dec_toks as f64 / dec_el } else { 0.0 }
                };
                let acc_now = if df_rounds > 0 { df_commits as f64 / df_rounds as f64 } else { 0.0 };
                {
                    let mut g = tel.inner.lock().unwrap();
                    g.state = if req.is_chat && parser.is_thinking() { "Thinking".into() } else { "Generating".into() };
                    g.live_decode_tps = live_tps;
                    g.dflash.total_rounds += 1;
                    g.dflash.total_commits += n_commit as u64;
                    g.dflash.avg_accept = if g.dflash.total_rounds > 0 {
                        g.dflash.total_commits as f64 / g.dflash.total_rounds as f64
                    } else { 0.0 };
                    g.dflash.last_draft_ms = dr_ms;
                    g.dflash.last_verify_ms = vf_ms;
                    if m_use < 9 { g.dflash.m_hist[m_use] += 1; }
                    if let Some(ref mut a) = g.active {
                        a.output_tokens = gen_count;
                        a.ctx_pos = eng.pos;
                        a.elapsed_s = t_req_total.elapsed().as_secs_f64();
                        a.decode_tps = live_tps;
                        a.dflash_accept = acc_now;
                        a.dflash_draft_ms = dr_ms;
                        a.dflash_verify_ms = vf_ms;
                    }
                    g.ticker_line = format!(
                        "{}  server  live | {} tg={}/{} {:.1}t/s | DFlash2 {:.2}/8 | hot {:.1}%",
                        format_hms(), short_id, gen_count, req.max_tokens, live_tps, acc_now, hot_pct_now
                    );
                }
            }
            if let Some(PendingDraft::GpuAsync { .. }) = pending_draft.take() {
                let _ = df.finish_draft_block_async(s1_stream);
            }
            if log_host_gap && host_gap_cnt > 0 {
                println!(
                    "[HostGap] {} rounds={} avg_gap={:.3}ms copy_hits={}",
                    short_id, host_gap_cnt, host_gap_sum_ms / (host_gap_cnt as f64), copy_draft_hits
                );
            }
        } else {
            for step in 0..req.max_tokens {
                if !process_token(
                    next_tok,
                    &mut gen_count,
                    &mut stream,
                    &mut parser,
                    &mut raw_text,
                    &mut raw_comp_text,
                    &mut sent_role,
                    &mut hit_eos,
                    &mut client_disconnected,
                ) {
                    break;
                }
                if step + 1 < req.max_tokens && eng.pos + 1 < eng.max_ctx {
                    let (gt, lopt) = match eng.forward(&[next_tok], need_logits) {
                        Ok(r) => r,
                        Err(_) => break,
                    };
                    next_tok = if let Some(ref l) = lopt {
                        sample_logits(l, req.temp, req.top_k, req.top_p, &mut rng_state)
                    } else {
                        gt
                    };
                    live_dec_toks += 1;
                    if step % 4 == 3 {
                        let do_hist = last_hist_sample.elapsed().as_millis() >= 450;
                        if do_hist { last_hist_sample = Instant::now(); }
                        let hot_pct_now = sync_hybrid_telemetry(eng, &tel, &mut hist_prev, do_hist);
                        let win_dt = win_t0.elapsed().as_secs_f64();
                        let win_dtoks = live_dec_toks.saturating_sub(win_toks_base);
                        let live_tps = if win_dt >= 0.45 && win_dtoks > 0 {
                            let inst = win_dtoks as f64 / win_dt;
                            win_tps = if win_tps > 0.0 { 0.45 * win_tps + 0.55 * inst } else { inst };
                            win_t0 = Instant::now();
                            win_toks_base = live_dec_toks;
                            win_tps
                        } else if win_tps > 0.0 {
                            if win_dt >= 0.18 && win_dtoks > 0 {
                                0.65 * win_tps + 0.35 * (win_dtoks as f64 / win_dt)
                            } else {
                                win_tps
                            }
                        } else {
                            let dec_el = t_dec.elapsed().as_secs_f64();
                            if live_dec_toks > 0 && dec_el > 1e-4 { live_dec_toks as f64 / dec_el } else { 0.0 }
                        };
                        let mut g = tel.inner.lock().unwrap();
                        g.state = if req.is_chat && parser.is_thinking() { "Thinking".into() } else { "Generating".into() };
                        g.live_decode_tps = live_tps;
                        if let Some(ref mut a) = g.active {
                            a.output_tokens = gen_count;
                            a.ctx_pos = eng.pos;
                            a.elapsed_s = t_req_total.elapsed().as_secs_f64();
                            a.decode_tps = live_tps;
                        }
                        g.ticker_line = format!(
                            "{}  server  live | {} tg={}/{} {:.1}t/s | hot {:.1}%",
                            format_hms(), short_id, gen_count, req.max_tokens, live_tps, hot_pct_now
                        );
                    }
                }
            }
        }

        // Flush any trailing incomplete UTF-8 bytes before parser finish
        let utf8_tail = utf8_dec.finish();
        if !utf8_tail.is_empty() {
            let (piece, _) = apply_stop_check(&mut raw_text, &utf8_tail, &req.stops, &mut utf8_dec);
            if !piece.is_empty() {
                if req.is_chat {
                    let evs = parser.push(&piece);
                    if req.is_stream && !client_disconnected && !evs.is_empty() {
                        if !emit_stream_events(evs, &mut stream, &req_id, now, &req_model_name, &mut sent_role) {
                            client_disconnected = true;
                        }
                    }
                } else if req.is_stream && !client_disconnected {
                    let chunk = json!({
                        "id": req_id, "object": "text_completion", "created": now, "model": req_model_name,
                        "choices": [{"index": 0, "text": piece, "finish_reason": Value::Null}]
                    });
                    if !write_sse_chunk(&mut stream, &chunk) {
                        client_disconnected = true;
                    }
                } else {
                    raw_comp_text.push_str(&piece);
                }
            }
        }

        // Flush any buffered parser tail
        if req.is_chat {
            let tail_evs = parser.finish();
            if req.is_stream && !client_disconnected && !tail_evs.is_empty() {
                let _ = emit_stream_events(
                    tail_evs,
                    &mut stream,
                    &req_id,
                    now,
                    &req_model_name,
                    &mut sent_role,
                );
            }
        }

        let dec_s = t_dec.elapsed().as_secs_f64();
        let tps = if gen_count > 1 {
            (gen_count - 1) as f64 / dec_s
        } else {
            0.0
        };
        let finish_reason = if req.is_chat && !parser.tool_calls.is_empty() {
            "tool_calls"
        } else if !hit_eos && gen_count >= req.max_tokens {
            "length"
        } else {
            "stop"
        };

        let usage = Usage {
            prompt_tokens: prompt_len,
            completion_tokens: gen_count,
            total_tokens: prompt_len + gen_count,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: cached_len,
            },
        };

        let acc_str = if use_df && df_rounds > 0 {
            format!(" acc={:.2}", df_commits as f64 / df_rounds as f64)
        } else {
            String::new()
        };
        let final_hot_pct = sync_hybrid_telemetry(eng, &tel, &mut hist_prev, true);
        let dur_s = t_req_total.elapsed().as_secs_f64();
        let df_acc_req = if use_df && df_rounds > 0 { df_commits as f64 / df_rounds as f64 } else { 0.0 };
        let rec = RecentRequest {
            time_hms: format_hms(),
            id: short_id.clone(),
            model: active_model_id.clone(),
            finish_reason: finish_reason.to_string(),
            endpoint: endpoint_tag.to_string(),
            prompt_tokens: prompt_len,
            cached_tokens: cached_len,
            output_tokens: gen_count,
            decode_tps: tps,
            prefill_tps: pre_tps,
            prefill_s: pre_s,
            duration_s: dur_s,
            dflash_accept: df_acc_req,
            copy_hits: req_copy_hits,
            hot_hit_pct: final_hot_pct,
        };
        {
            let mut g = tel.inner.lock().unwrap();
            g.state = "Idle".into();
            g.active = None;
            g.live_decode_tps = 0.0;
            g.live_prefill_tps = 0.0;
            g.requests_served += 1;
            g.tokens_written += gen_count as u64;
            g.time_generating_s += dec_s;
            if tps > g.best_decode_tps { g.best_decode_tps = tps; }
            g.dflash.copy_draft_hits += req_copy_hits as u64;
            if tps > 0.0 {
                if let Some(last) = g.decode_series.back_mut() {
                    if *last < tps * 0.5 { *last = (tps * 10.0).round() / 10.0; }
                }
            }
            g.last_request = Some(rec.clone());
            if g.recent_requests.len() >= 20 { g.recent_requests.pop_back(); }
            g.recent_requests.push_front(rec);
            g.prefix_cache.entries = prefix_cache.entry_count();
            g.prefix_cache.used_mb = prefix_cache.total_mb();
            g.prefix_cache.hits_live = prefix_cache.hits_live;
            g.prefix_cache.hits_ckpt_fast = prefix_cache.hits_ckpt_fast;
            g.prefix_cache.hits_ckpt_full = prefix_cache.hits_ckpt_full;
            g.prefix_cache.misses = prefix_cache.misses;
            g.prefix_cache.evictions = prefix_cache.evictions;
        }
        tel.push_log(
            "info",
            "server",
            format!(
                "{} {} | prompt={} (cached={} {}) | gen={} {:.1}t/s{} | {:.1}s ({})",
                short_id, endpoint_tag, prompt_len, cached_len, cache_mode, gen_count, tps, acc_str, dur_s, finish_reason
            ),
        );
        println!(
            "[HTTP{}] {} {} | prompt={} (cached={} {} {:.1}ms, new={} in {:.1}ms) | gen={} ({:.2} tok/s, T={:.2}{}) | finish={} tools={}",
            if use_df { " DFlash2" } else { "" },
            method,
            path,
            prompt_len,
            cached_len,
            cache_mode,
            restore_ms,
            prefilled_n,
            pre_ms,
            gen_count,
            tps,
            req.temp,
            acc_str,
            finish_reason,
            parser.tool_calls.len(),
        );

        if req.is_stream {
            if !client_disconnected {
                let done_chunk = if req.is_chat {
                    json!({
                        "id": req_id, "object": "chat.completion.chunk", "created": now, "model": req_model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "timings": {"prompt_ms": pre_ms, "cache_restore_ms": restore_ms, "cached_tokens": cached_len, "predicted_per_second": tps}
                    })
                } else {
                    json!({
                        "id": req_id, "object": "text_completion", "created": now, "model": req_model_name,
                        "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                        "timings": {"prompt_ms": pre_ms, "cache_restore_ms": restore_ms, "cached_tokens": cached_len, "predicted_per_second": tps}
                    })
                };
                let _ = write_sse_chunk(&mut stream, &done_chunk);
                if req.include_usage {
                    let usage_chunk = json!({
                        "id": req_id,
                        "object": if req.is_chat { "chat.completion.chunk" } else { "text_completion" },
                        "created": now,
                        "model": req_model_name,
                        "choices": [],
                        "usage": usage
                    });
                    let _ = write_sse_chunk(&mut stream, &usage_chunk);
                }
                let _ = stream.write_all(b"data: [DONE]\n\n");
                let _ = stream.flush();
            }
        } else {
            let resp = if req.is_chat {
                let mut msg = serde_json::Map::new();
                msg.insert("role".into(), json!("assistant"));
                if parser.content_full.is_empty() && !parser.tool_calls.is_empty() {
                    msg.insert("content".into(), Value::Null);
                } else {
                    msg.insert("content".into(), json!(parser.content_full));
                }
                if !parser.reasoning_full.is_empty() {
                    msg.insert("reasoning_content".into(), json!(parser.reasoning_full));
                }
                if !parser.tool_calls.is_empty() {
                    let tcs: Vec<OutgoingToolCall> = parser.tool_calls;
                    msg.insert("tool_calls".into(), serde_json::to_value(tcs).unwrap());
                }
                json!({
                    "id": req_id, "object": "chat.completion", "created": now, "model": req_model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                    "usage": usage,
                    "timings": {"prompt_ms": pre_ms, "cache_restore_ms": restore_ms, "cached_tokens": cached_len, "predicted_per_second": tps}
                })
            } else {
                json!({
                    "id": req_id, "object": "text_completion", "created": now, "model": req_model_name,
                    "choices": [{"index": 0, "text": raw_comp_text, "finish_reason": finish_reason}],
                    "usage": usage,
                    "timings": {"prompt_ms": pre_ms, "cache_restore_ms": restore_ms, "cached_tokens": cached_len, "predicted_per_second": tps}
                })
            };
            write_json(&mut stream, "200 OK", &resp.to_string());
        }
        drop(stream);

        // If Slot 0 finished before Slot 1, complete Slot 1's remaining tokens at full solo M=2..8 speed!
        if let Some(mut s1) = slot1.take() {
            if use_df {
                let df = dflash.as_deref_mut().unwrap();
                let (lm_ptr, lm_dt) = eng.lm_head_info();
                let s1_stream = eng.stage1_stream();
                let half_ctx = eng.c2_max_ctx();
                while s1.alive && s1.gen_count < s1.req.max_tokens && eng.slot1_pos() + 8 <= half_ctx {
                    let pos1 = eng.slot1_pos();
                    let (drafts1, confs1) = df.draft_block_with_conf_slot(1, s1.next_tok, pos1, lm_ptr, lm_dt, s1_stream);
                    let rem1 = s1.req.max_tokens - s1.gen_count;
                    let m1 = if runtime_adaptive_tms {
                        crate::dflash::choose_verify_m_with_table(&verify_m, adapt_gamma, &confs1, rem1, verify_t_ms)
                    } else {
                        crate::dflash::choose_verify_m(&verify_m, adapt_gamma, &confs1, rem1)
                    };
                    let mut blk1 = [0i32; 8];
                    blk1[0] = s1.next_tok;
                    blk1[1..8].copy_from_slice(&drafts1);
                    let tn1 = match eng.forward_slot1_dflash_step(&blk1[..m1], true, true) {
                        Ok(v) => v,
                        Err(_) => break,
                    };
                    let emitted1: Vec<i32> = if s1.need_logits {
                        let (vals, ids) = eng.extract_verify_topk(m1);
                        let n_vocab = eng.hp.n_vocab;
                        spec_verify_sample_with_provider(m1, &drafts1, &mut rng_state, |row| {
                            let off = row * TOPK_CANDIDATES;
                            build_probs_from_topk(
                                &vals[off..off + TOPK_CANDIDATES],
                                &ids[off..off + TOPK_CANDIDATES],
                                n_vocab, s1.req.temp, s1.req.top_k, s1.req.top_p,
                            )
                            .unwrap_or_else(|| {
                                let full = eng.read_verify_logits_row(row);
                                build_probs_from_full_logits(&full, s1.req.temp, s1.req.top_k, s1.req.top_p)
                            })
                        })
                    } else {
                        let mut nm = 0usize;
                        for i in 0..(m1 - 1) {
                            if tn1[i] == drafts1[i] { nm += 1; } else { break; }
                        }
                        tn1[..nm + 1].to_vec()
                    };
                    let nc1 = emitted1.len();
                    s1.df_rounds += 1;
                    s1.df_commits += nc1;
                    eng.rollback_verify_c2(0, 0, m1, nc1);
                    df.inject_context_slot(1, eng.target_features_ptr_at(0), nc1, pos1, s1_stream);
                    for &tok_out in &emitted1 {
                        if s1.gen_count >= s1.req.max_tokens { s1.alive = false; break; }
                        if !s1.process_token(tok_out, tok, eos_id) {
                            s1.alive = false;
                            break;
                        }
                    }
                    s1.next_tok = emitted1[nc1 - 1];
                }
            }
            c2_extra_tokens += s1.finish_and_send(eng, &tel, &mut hist_prev);
        }

        // Idle-time lossless adaptive hot/cold expert rebalancer (RTX 4080 <-> Radeon 8060S).
        // Runs strictly AFTER the HTTP response is flushed & closed so client latency = 0 ms.
        #[cfg(feature = "hybrid_runtime")]
        {
            let healthy_for_rebal = !use_df || df_rounds < 8 || (df_commits as f64 / df_rounds.max(1) as f64) > 1.08;
            if healthy_for_rebal {
                tokens_since_rebal += gen_count + prefilled_n + c2_extra_tokens;
            }
            if healthy_for_rebal
                && tokens_since_rebal >= 64
                && !runtime_no_rebalance
            {
                tokens_since_rebal = 0;
                let (swaps, rebal_ms) = eng.rebalance_hybrid_experts(12);
            if swaps > 0 {
                let tot_swaps = eng.hybrid.as_ref().map_or(0, |b| b.rebal.total_swaps);
                let nl = eng.weights.layers.len().min(40);
                let hex_stride = (eng.hp.n_expert / 16).max(1);
                let mut new_tiers = [0u8; HEX_COUNT];
                for il in 0..nl {
                    if let Some(ref hc) = eng.weights.layers[il].hybrid_cold {
                        for b in 0..16 {
                            let eid = b * hex_stride + ((il * 5 + b * 3) % hex_stride);
                            let is_hot = hc.expert_map_host.get(eid).copied().unwrap_or(-1) >= 0;
                            new_tiers[il * 16 + b] = if is_hot { 0 } else { 1 };
                        }
                    }
                }
                {
                    let mut g = tel.inner.lock().unwrap();
                    g.hex_tiers = new_tiers;
                }
                let saved_note = match eng.save_hybrid_live_profile() {
                    Ok(Some(p)) => format!(" | saved {}", p.file_name().and_then(|s| s.to_str()).unwrap_or("live profile")),
                    Ok(None) => String::new(),
                    Err(e) => format!(" | save err: {e}"),
                };
                let msg = format!(
                    "Adaptive rebalance: swapped {swaps} experts (hot <-> cold) in {rebal_ms:.1} ms (total={tot_swaps}){saved_note}"
                );
                tel.push_log("info", "hybrid", msg.clone());
                println!("[Hybrid] {msg}");
            }
            }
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
                let emitted = spec_verify_sample_with_provider(2, &[draft_tok], &mut rng, |row| {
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
            let emitted = spec_verify_sample_with_provider(4, &[1, 2, 3], &mut rng, |row| {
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
        let p_fast = build_probs_from_topk(&vals, &ids, n_vocab, 0.7, 40, 0.95)
            .expect("spread top-40 must pass exactness certificate");
        let p_full = build_probs_from_full_logits(&full, 0.7, 40, 0.95);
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
            build_probs_from_topk(&vals_bad, &ids_bad, n_vocab, 0.7, 20, 0.95).is_none(),
            "clustered >16 tokens in one block must trigger exact full-row fallback"
        );
    }
}

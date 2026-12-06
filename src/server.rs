use crate::cache::PrefixCache;
use crate::dflash::DFlash2Drafter;
use crate::engine::{Qwen4Engine, TOPK_BLOCKS, TOPK_CANDIDATES, TOPK_PER_BLK};
use crate::tokenizer::BpeTokenizer;
use crate::tools::{
    extract_tool_schemas, render_qwen4_chat, ChatMessage, OutgoingToolCall, Qwen4OutputParser,
    StreamEvent,
};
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
    model_name: String,
    tool_schemas: crate::tools::ToolSchemas,
    stops: Vec<String>,
}

/// Helper to check whether `raw_gen` hits any stop sequence; if so returns the prefix of `piece`
/// strictly before the stop sequence and signals stop.
fn apply_stop_check(raw_gen: &mut String, piece: &str, stops: &[String]) -> (String, bool) {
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
            return (keep, true);
        }
    }
    (piece.to_string(), false)
}

pub fn serve(
    addr: &str,
    eng: &mut Qwen4Engine,
    tok: &BpeTokenizer,
    mut dflash: Option<&mut DFlash2Drafter>,
    verify_m: &str,
    adapt_gamma: f32,
    prefix_cache_mb: usize,
    served_models: &[String],
) -> Result<()> {
    let listener = TcpListener::bind(addr)?;
    let mut prefix_cache = PrefixCache::new(prefix_cache_mb);
    println!(
        "Ferrence OpenAI server listening on http://{addr} | DFlash2={} | KV={} | PrefixCache={} MiB | MaxBatch={} | MaxCtx={} | Models={:?}",
        if dflash.is_some() { "ON" } else { "OFF" },
        if eng.kv_q8 { "Q8_0" } else { "F16" },
        prefix_cache_mb,
        eng.max_batch(),
        eng.max_ctx,
        served_models,
    );
    let mut rng_state: u64 = 0x9E3779B97F4A7C15;
    let mut req_counter: u64 = 0;

    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else { continue };
        let Some((method, path, body)) = read_http_request(&mut stream) else { continue };

        if method == "OPTIONS" {
            write_json(&mut stream, "200 OK", "{}");
            continue;
        }
        if method == "GET" && (path == "/health" || path == "/v1/health") {
            let resp = json!({
                "status": "ok",
                "dflash2": dflash.is_some(),
                "kv_quant": if eng.kv_q8 { "q8" } else { "f16" },
                "max_ctx": eng.max_ctx,
                "max_batch": eng.max_batch(),
                "prefix_cache": {
                    "enabled": prefix_cache.is_enabled(),
                    "entries": prefix_cache.entry_count(),
                    "used_mb": (prefix_cache.total_mb() * 10.0).round() / 10.0,
                    "hits_live": prefix_cache.hits_live,
                    "hits_ckpt_fast": prefix_cache.hits_ckpt_fast,
                    "hits_ckpt_full": prefix_cache.hits_ckpt_full,
                    "misses": prefix_cache.misses
                }
            });
            write_json(&mut stream, "200 OK", &resp.to_string());
            continue;
        }
        if method == "GET" && path == "/v1/models" {
            let data: Vec<_> = served_models.iter().map(|id| json!({
                "id": id,
                "object": "model",
                "owned_by": "ferrence",
                "max_model_len": eng.max_ctx
            })).collect();
            let resp = json!({
                "object": "list",
                "data": data
            });
            write_json(&mut stream, "200 OK", &resp.to_string());
            continue;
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
            ParsedRequest {
                prompt,
                max_tokens,
                temp: cr.temperature.unwrap_or(0.0),
                top_p: cr.top_p.unwrap_or(0.95),
                top_k: cr.top_k.unwrap_or(20),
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
            continue;
        };

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        req_counter += 1;
        let req_id = format!("chatcmpl-ferrence-{now}-{req_counter}");

        let prompt_ids = tok.encode(&req.prompt);
        if prompt_ids.is_empty() {
            write_json(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": "empty prompt", "type": "invalid_request_error"}}).to_string(),
            );
            continue;
        }
        if prompt_ids.len() >= eng.max_ctx {
            write_json(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": format!("prompt length {} exceeds max_ctx {}", prompt_ids.len(), eng.max_ctx), "type": "invalid_request_error"}}).to_string(),
            );
            continue;
        }

        let need_logits = req.temp > 1e-5;
        let use_df = dflash.is_some();
        let t_pre = Instant::now();

        // === PHASE 2: PREFIX CACHE PREPARE (Tier 0 live / Tier 1 fast or full / Cold) ===
        let (cached_len, cache_mode, restore_ms) =
            prefix_cache.prepare_prefill(eng, dflash.as_deref_mut(), &prompt_ids, use_df);
        let ckpts = PrefixCache::plan_checkpoints(&prompt_ids, cached_len);
        let mb = eng.max_batch();

        // === PHASE 1+2: CHUNKED PREFILL WITH STRATEGIC AUTO-CHECKPOINTING ===
        let mut next_tok = 0i32;
        let mut prefill_err: Option<String> = None;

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
                if end < prompt_ids.len() {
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

        if let Some(e) = prefill_err {
            write_json(
                &mut stream,
                "500 Internal Server Error",
                &json!({"error": {"message": e, "type": "server_error"}}).to_string(),
            );
            continue;
        }

        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let prefilled_n = prompt_ids.len() - cached_len;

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
        let t_dec = Instant::now();
        let eos_id = eng.hp.eos_token_id;

        let process_token = |t: i32,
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
            let raw_piece = tok.decode_token(t);
            let (piece, stopped) = apply_stop_check(raw_text, &raw_piece, &req.stops);
            *gc += 1;

            if req.is_chat {
                if !piece.is_empty() {
                    let evs = parser.push(&piece);
                    if req.is_stream && !evs.is_empty() {
                        if !emit_stream_events(evs, st, &req_id, now, &req.model_name, sent_role) {
                            *disc = true;
                            return false;
                        }
                    }
                }
            } else if !piece.is_empty() {
                if req.is_stream {
                    let chunk = json!({
                        "id": req_id, "object": "text_completion", "created": now, "model": req.model_name,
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
            while alive && gen_count < req.max_tokens && eng.pos + 8 <= eng.max_ctx {
                let pos0 = eng.pos;
                let (drafts, confs) =
                    df.draft_block_with_conf(next_tok, pos0, lm_ptr, lm_dt, s1_stream);
                let rem = req.max_tokens - gen_count;
                let m_use = crate::dflash::choose_verify_m(verify_m, adapt_gamma, &confs, rem);
                let mut block = [0i32; 8];
                block[0] = next_tok;
                block[1..8].copy_from_slice(&drafts);
                let target_next = match eng.forward_dflash_step(&block[..m_use], true, true) {
                    Ok(v) => v,
                    Err(_) => break,
                };
                let emitted: Vec<i32> = if need_logits {
                    let (vals, ids) = eng.extract_verify_topk(m_use);
                    let n_vocab = eng.hp.n_vocab;
                    spec_verify_sample_with_provider(m_use, &drafts, &mut rng_state, |row| {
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
                        if target_next[i] == drafts[i] {
                            n_match += 1;
                        } else {
                            break;
                        }
                    }
                    target_next[..n_match + 1].to_vec()
                };
                let n_commit = emitted.len();
                df_rounds += 1;
                df_commits += n_commit;
                eng.rollback_verify(m_use, n_commit);
                df.inject_context(eng.target_features_ptr(), n_commit, pos0, s1_stream);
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
                next_tok = emitted[n_commit - 1];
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
                    &req.model_name,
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
            prompt_tokens: prompt_ids.len(),
            completion_tokens: gen_count,
            total_tokens: prompt_ids.len() + gen_count,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: cached_len,
            },
        };

        let acc_str = if use_df && df_rounds > 0 {
            format!(" acc={:.2}", df_commits as f64 / df_rounds as f64)
        } else {
            String::new()
        };
        println!(
            "[HTTP{}] {} {} | prompt={} (cached={} {} {:.1}ms, new={} in {:.1}ms) | gen={} ({:.2} tok/s, T={:.2}{}) | finish={} tools={}",
            if use_df { " DFlash2" } else { "" },
            method,
            path,
            prompt_ids.len(),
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
                        "id": req_id, "object": "chat.completion.chunk", "created": now, "model": req.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "timings": {"prompt_ms": pre_ms, "cache_restore_ms": restore_ms, "cached_tokens": cached_len, "predicted_per_second": tps}
                    })
                } else {
                    json!({
                        "id": req_id, "object": "text_completion", "created": now, "model": req.model_name,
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
                        "model": req.model_name,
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
                    "id": req_id, "object": "chat.completion", "created": now, "model": req.model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                    "usage": usage,
                    "timings": {"prompt_ms": pre_ms, "cache_restore_ms": restore_ms, "cached_tokens": cached_len, "predicted_per_second": tps}
                })
            } else {
                json!({
                    "id": req_id, "object": "text_completion", "created": now, "model": req.model_name,
                    "choices": [{"index": 0, "text": raw_comp_text, "finish_reason": finish_reason}],
                    "usage": usage,
                    "timings": {"prompt_ms": pre_ms, "cache_restore_ms": restore_ms, "cached_tokens": cached_len, "predicted_per_second": tps}
                })
            };
            write_json(&mut stream, "200 OK", &resp.to_string());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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

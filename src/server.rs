use crate::cache::PrefixCache;
use crate::dflash::DFlash2Drafter;
use crate::engine::Qwen4Engine;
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
    let k = if top_k == 0 || top_k > 256 {
        40
    } else {
        top_k.min(logits.len())
    };
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    let mut min_in_top = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if top.len() < k {
            top.push((i, v));
            if top.len() == k {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                min_in_top = top[k - 1].1;
            }
        } else if v > min_in_top {
            top[k - 1] = (i, v);
            let mut j = k - 1;
            while j > 0 && top[j].1 > top[j - 1].1 {
                top.swap(j, j - 1);
                j -= 1;
            }
            min_in_top = top[k - 1].1;
        }
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    let max_l = top[0].1;
    let mut probs: Vec<(usize, f32)> = top
        .iter()
        .map(|&(id, l)| (id, ((l - max_l) / temp).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|x| x.1).sum();
    for p in &mut probs {
        p.1 /= sum;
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
    let renorm: f32 = probs.iter().map(|x| x.1).sum();

    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let u = ((*rng).wrapping_mul(0x2545F4914F6CDD1D) as f64 / u64::MAX as f64) as f32 * renorm;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if acc >= u {
            return id as i32;
        }
    }
    probs[0].0 as i32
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
        let use_df = dflash.is_some() && !need_logits;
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
                            next_tok = v[0];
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
                let mut n_match = 0usize;
                for i in 0..(m_use - 1) {
                    if target_next[i] == drafts[i] {
                        n_match += 1;
                    } else {
                        break;
                    }
                }
                let n_commit = n_match + 1;
                eng.rollback_verify(m_use, n_commit);
                df.inject_context(eng.target_features_ptr(), n_commit, pos0, s1_stream);
                for i in 0..n_commit {
                    if gen_count >= req.max_tokens {
                        alive = false;
                        break;
                    }
                    if !process_token(
                        target_next[i],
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
                next_tok = target_next[n_commit - 1];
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

        println!(
            "[HTTP{}] {} {} | prompt={} (cached={} {} {:.1}ms, new={} in {:.1}ms) | gen={} ({:.2} tok/s) | finish={} tools={}",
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

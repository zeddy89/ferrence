use crate::dflash::DFlash2Drafter;
use crate::engine::Qwen4Engine;
use crate::tokenizer::BpeTokenizer;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    stream: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct CompletionRequest {
    model: Option<String>,
    prompt: String,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    stream: Option<bool>,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

fn format_qwen4_chat(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let mut out = String::new();
    for m in messages {
        let text = match &m.content {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join(""),
            _ => String::new(),
        };
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&text);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if !enable_thinking {
        out.push_str("<think></think>");
    } else {
        out.push_str("<think>");
    }
    out
}

fn sample_logits(logits: &[f32], temp: f32, top_k: usize, top_p: f32, rng: &mut u64) -> i32 {
    if temp <= 1e-5 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v { best_v = v; best_i = i; }
        }
        return best_i as i32;
    }
    let k = if top_k == 0 || top_k > 256 { 40 } else { top_k.min(logits.len()) };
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
    for p in &mut probs { p.1 /= sum; }

    // Top-p nucleus truncation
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

    // xorshift64*
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let u = ((*rng).wrapping_mul(0x2545F4914F6CDD1D) as f64 / u64::MAX as f64) as f32 * renorm;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if acc >= u { return id as i32; }
    }
    probs[0].0 as i32
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, String)> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).ok()? == 0 { return None; }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 { return None; }
    let method = parts[0].to_string();
    let path = parts[1].to_string();
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 { break; }
        let trimmed = line.trim();
        if trimmed.is_empty() { break; }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    Some((method, path, String::from_utf8_lossy(&body).into_owned()))
}

fn write_json(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn serve(addr: &str, eng: &mut Qwen4Engine, tok: &BpeTokenizer, mut dflash: Option<&mut DFlash2Drafter>, verify_m: &str, adapt_gamma: f32) -> Result<()> {
    let listener = TcpListener::bind(addr)?;
    println!("Ferrence OpenAI HTTP/SSE server listening on http://{addr}");
    println!("  Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions");

    let mut rng_state: u64 = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64 | 1;

    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(_) => continue,
        };
        let Some((method, path, body)) = read_http_request(&mut stream) else {
            continue;
        };
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();

        if method == "OPTIONS" {
            let _ = stream.write_all(b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n");
            continue;
        }
        if path == "/health" {
            write_json(&mut stream, "200 OK", r#"{"status":"ok","engine":"ferrence"}"#);
            continue;
        }
        if path == "/v1/models" {
            let body = format!(
                r#"{{"object":"list","data":[{{"id":"qwen4-35b-a3b","object":"model","created":{now},"owned_by":"ferrence"}}]}}"#
            );
            write_json(&mut stream, "200 OK", &body);
            continue;
        }

        let (prompt, max_tokens, temp, top_p, top_k, is_stream, is_chat, model_name) =
            if path == "/v1/chat/completions" {
                let req: ChatRequest = match serde_json::from_str(&body) {
                    Ok(r) => r,
                    Err(e) => {
                        write_json(&mut stream, "400 Bad Request", &format!(r#"{{"error":"{e}"}}"#));
                        continue;
                    }
                };
                let enable_thinking = req
                    .chat_template_kwargs
                    .as_ref()
                    .and_then(|v| v.get("enable_thinking"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                (
                    format_qwen4_chat(&req.messages, enable_thinking),
                    req.max_tokens.unwrap_or(512),
                    req.temperature.unwrap_or(0.0),
                    req.top_p.unwrap_or(0.95),
                    req.top_k.unwrap_or(20),
                    req.stream.unwrap_or(false),
                    true,
                    req.model.unwrap_or_else(|| "qwen4-35b-a3b".into()),
                )
            } else if path == "/v1/completions" {
                let req: CompletionRequest = match serde_json::from_str(&body) {
                    Ok(r) => r,
                    Err(e) => {
                        write_json(&mut stream, "400 Bad Request", &format!(r#"{{"error":"{e}"}}"#));
                        continue;
                    }
                };
                (
                    req.prompt,
                    req.max_tokens.unwrap_or(256),
                    req.temperature.unwrap_or(0.0),
                    0.95,
                    20,
                    req.stream.unwrap_or(false),
                    false,
                    req.model.unwrap_or_else(|| "qwen4-35b-a3b".into()),
                )
            } else {
                write_json(&mut stream, "404 Not Found", r#"{"error":"not found"}"#);
                continue;
            };

        eng.reset();
        let prompt_ids = tok.encode(&prompt);
        let need_logits = temp > 1e-5;
        let use_df = dflash.is_some() && !need_logits;
        let t_pre = Instant::now();

        if use_df {
            let df = dflash.as_deref_mut().unwrap();
            df.reset();
            let (lm_ptr, lm_dt) = eng.lm_head_info();
            let s1_stream = eng.stage1_stream();
            let mut off = 0usize;
            let mut next_tok = 0i32;
            while off < prompt_ids.len() {
                let end = (off + 64).min(prompt_ids.len());
                let pos0 = eng.pos;
                let out = match eng.forward_dflash_step(&prompt_ids[off..end], false, false) {
                    Ok(v) => v,
                    Err(e) => { write_json(&mut stream, "500 Internal Server Error", &format!(r#"{{"error":"{e}"}}"#)); break; }
                };
                df.inject_context(eng.target_features_ptr(), end - off, pos0, s1_stream);
                next_tok = out[0];
                off = end;
            }
            let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
            let req_id = format!("ferrence-{now}");
            if is_stream {
                let _ = stream.write_all(b"HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache
Access-Control-Allow-Origin: *
Connection: close

");
                let _ = stream.flush();
            }
            let mut full_text = String::new();
            let mut gen_count = 0usize;
            let t_dec = Instant::now();

            let eos_id = eng.hp.eos_token_id;
            let mut emit_tok = |t: i32, gc: &mut usize, st: &mut TcpStream| -> bool {
                if t == eos_id || t == 248046 || t == 248044 { return false; }
                let piece = tok.decode_token(t);
                *gc += 1;
                if is_stream {
                    let chunk = if is_chat {
                        serde_json::json!({"id": req_id, "object": "chat.completion.chunk", "created": now, "model": model_name, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": serde_json::Value::Null}]})
                    } else {
                        serde_json::json!({"id": req_id, "object": "text_completion", "created": now, "model": model_name, "choices": [{"index": 0, "text": piece, "finish_reason": serde_json::Value::Null}]})
                    };
                    if st.write_all(format!("data: {chunk}

").as_bytes()).is_err() { return false; }
                    let _ = st.flush();
                } else {
                    full_text.push_str(&piece);
                }
                true
            };

            let mut alive = emit_tok(next_tok, &mut gen_count, &mut stream);
            while alive && gen_count < max_tokens && eng.pos + 8 <= eng.max_ctx {
                let pos0 = eng.pos;
                let (drafts, confs) = df.draft_block_with_conf(next_tok, pos0, lm_ptr, lm_dt, s1_stream);
                let rem = max_tokens - gen_count;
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
                    if target_next[i] == drafts[i] { n_match += 1; } else { break; }
                }
                let n_commit = n_match + 1;
                eng.rollback_verify(m_use, n_commit);
                df.inject_context(eng.target_features_ptr(), n_commit, pos0, s1_stream);
                for i in 0..n_commit {
                    if gen_count >= max_tokens { alive = false; break; }
                    if !emit_tok(target_next[i], &mut gen_count, &mut stream) { alive = false; break; }
                }
                next_tok = target_next[n_commit - 1];
            }
            let dec_s = t_dec.elapsed().as_secs_f64();
            let tps = if gen_count > 1 { (gen_count - 1) as f64 / dec_s } else { 0.0 };
            println!("[HTTP DFlash2] {} {} | prompt={} ({:.1}ms) gen={} ({:.2} tok/s)", method, path, prompt_ids.len(), pre_ms, gen_count, tps);
            if is_stream {
                let done_chunk = if is_chat {
                    serde_json::json!({"id": req_id, "object": "chat.completion.chunk", "created": now, "model": model_name, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "timings": {"prompt_ms": pre_ms, "predicted_per_second": tps}})
                } else {
                    serde_json::json!({"id": req_id, "object": "text_completion", "created": now, "model": model_name, "choices": [{"index": 0, "text": "", "finish_reason": "stop"}], "timings": {"prompt_ms": pre_ms, "predicted_per_second": tps}})
                };
                let _ = stream.write_all(format!("data: {done_chunk}

data: [DONE]

").as_bytes());
                let _ = stream.flush();
            } else {
                let usage = Usage { prompt_tokens: prompt_ids.len(), completion_tokens: gen_count, total_tokens: prompt_ids.len() + gen_count };
                let resp = if is_chat {
                    serde_json::json!({"id": req_id, "object": "chat.completion", "created": now, "model": model_name, "choices": [{"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": "stop"}], "usage": usage, "timings": {"prompt_ms": pre_ms, "predicted_per_second": tps}})
                } else {
                    serde_json::json!({"id": req_id, "object": "text_completion", "created": now, "model": model_name, "choices": [{"index": 0, "text": full_text, "finish_reason": "stop"}], "usage": usage, "timings": {"prompt_ms": pre_ms, "predicted_per_second": tps}})
                };
                write_json(&mut stream, "200 OK", &resp.to_string());
            }
            continue;
        }

        let (greedy_tok, logits_opt) = match eng.prefill(&prompt_ids, need_logits) {
            Ok(r) => r,
            Err(e) => {
                write_json(&mut stream, "500 Internal Server Error", &format!(r#"{{"error":"{e}"}}"#));
                continue;
            }
        };
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let mut next_tok = if let Some(ref l) = logits_opt {
            sample_logits(l, temp, top_k, top_p, &mut rng_state)
        } else {
            greedy_tok
        };

        let req_id = format!("ferrence-{now}");
        if is_stream {
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
            let _ = stream.flush();
        }

        let mut full_text = String::new();
        let mut gen_count = 0usize;
        let t_dec = Instant::now();
        for step in 0..max_tokens {
            if next_tok == eng.hp.eos_token_id || next_tok == 248046 || next_tok == 248044 {
                break;
            }
            let piece = tok.decode_token(next_tok);
            gen_count += 1;
            if is_stream {
                let chunk = if is_chat {
                    serde_json::json!({
                        "id": req_id, "object": "chat.completion.chunk", "created": now, "model": model_name,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": serde_json::Value::Null}]
                    })
                } else {
                    serde_json::json!({
                        "id": req_id, "object": "text_completion", "created": now, "model": model_name,
                        "choices": [{"index": 0, "text": piece, "finish_reason": serde_json::Value::Null}]
                    })
                };
                let line = format!("data: {}\n\n", chunk);
                if stream.write_all(line.as_bytes()).is_err() { break; }
                let _ = stream.flush();
            } else {
                full_text.push_str(&piece);
            }

            if step + 1 < max_tokens && eng.pos + 1 < eng.max_ctx {
                let (gt, lopt) = match eng.forward(&[next_tok], need_logits) {
                    Ok(r) => r,
                    Err(_) => break,
                };
                next_tok = if let Some(ref l) = lopt {
                    sample_logits(l, temp, top_k, top_p, &mut rng_state)
                } else {
                    gt
                };
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let tps = if gen_count > 1 { (gen_count - 1) as f64 / dec_s } else { 0.0 };
        println!(
            "[HTTP] {} {} | prompt={} ({:.1}ms) gen={} ({:.2} tok/s)",
            method, path, prompt_ids.len(), pre_ms, gen_count, tps
        );

        if is_stream {
            let done_chunk = if is_chat {
                serde_json::json!({
                    "id": req_id, "object": "chat.completion.chunk", "created": now, "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "timings": {"prompt_ms": pre_ms, "predicted_per_second": tps}
                })
            } else {
                serde_json::json!({
                    "id": req_id, "object": "text_completion", "created": now, "model": model_name,
                    "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
                    "timings": {"prompt_ms": pre_ms, "predicted_per_second": tps}
                })
            };
            let _ = stream.write_all(format!("data: {done_chunk}\n\ndata: [DONE]\n\n").as_bytes());
            let _ = stream.flush();
        } else {
            let usage = Usage {
                prompt_tokens: prompt_ids.len(),
                completion_tokens: gen_count,
                total_tokens: prompt_ids.len() + gen_count,
            };
            let resp = if is_chat {
                serde_json::json!({
                    "id": req_id, "object": "chat.completion", "created": now, "model": model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": "stop"}],
                    "usage": usage,
                    "timings": {"prompt_ms": pre_ms, "predicted_per_second": tps}
                })
            } else {
                serde_json::json!({
                    "id": req_id, "object": "text_completion", "created": now, "model": model_name,
                    "choices": [{"index": 0, "text": full_text, "finish_reason": "stop"}],
                    "usage": usage,
                    "timings": {"prompt_ms": pre_ms, "predicted_per_second": tps}
                })
            };
            write_json(&mut stream, "200 OK", &resp.to_string());
        }
    }
    Ok(())
}

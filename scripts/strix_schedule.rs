//! Match the entire neural draft / verify / rollback workload across builds.
//! Record greedy verifier widths and accepted prefixes once. On replay run
//! the drafter and the target for real, but never let changed predictions
//! change the inputs, batch sizes or amount of recovery work.

use crate::{dflash, engine::Qwen4Engine, ffi, gguf, tokenizer::BpeTokenizer};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Serialize, Deserialize)]
struct Request {
    name: String,
    body: serde_json::Value,
    #[serde(default)]
    first: i32,
    #[serde(default)]
    steps: Vec<Step>,
}

#[derive(Serialize, Deserialize)]
struct Step {
    draft: [i32; 7],
    confidence: [u32; 7],
    // One prediction per verified input, including the rejected tail.
    target: Vec<i32>,
    keep: usize,
}

fn commits(ids: &[i32; 7], target: &[i32], rem: usize, stops: &[i32]) -> usize {
    let matched = ids
        .iter()
        .zip(target)
        .take(target.len() - 1)
        .take_while(|(a, b)| a == b)
        .count();
    let n = rem.min(1 + matched);
    target[..n]
        .iter()
        .position(|t| stops.contains(t))
        .map_or(n, |i| i + 1)
}

#[test]
#[ignore = "requires one 8060S, target and draft GGUFs and synthetic prompts or a recorded schedule"]
fn matched_rounds() -> Result<()> {
    let schedule = env::var("STRIX_SCHEDULE")?;
    let record = env::var_os("STRIX_REQUESTS");
    let mut requests: Vec<Request> = if let Some(ref path) = record {
        BufReader::new(File::open(path)?)
            .lines()
            .map(|s| Ok(serde_json::from_str(&s?)?))
            .collect::<Result<_>>()?
    } else {
        serde_json::from_reader(File::open(&schedule)?)?
    };
    ensure!(!requests.is_empty());
    let variable = env::var("STRIX_ALLOW_ATOMICS").as_deref() == Ok("1");
    let model = Arc::new(gguf::GgufModel::open(
        Path::new(&env::var("STRIX_MODEL")?),
        None,
    )?);
    let hp = gguf::Qwen4HParams::from_gguf(&model)?;
    let tokenizer = BpeTokenizer::from_gguf(&model)?;
    let valid = |t: &i32| (*t as usize) < hp.n_vocab;
    let stops = [hp.eos_token_id, 248046, 248044];
    const CTX: usize = 65536;
    const BATCH: usize = 512;
    let mut engine = Qwen4Engine::new(
        model.clone(),
        hp.clone(),
        20,
        CTX,
        BATCH,
        true,
        true,
        true,
        true,
    )?;
    let w = &engine.weights;
    ensure!(w.stage0_dev == w.stage1_dev);
    let mut df = dflash::DFlash2Drafter::load(
        Path::new(&env::var("STRIX_DRAFT")?),
        &model,
        w.stage1_dev,
        CTX,
        BATCH,
        hp.n_vocab,
        98304,
        Some((w.tok_embd.ptr(), w.tok_embd.dtype)),
    )?;
    engine.enable_dflash_verify(df.target_layers.clone());
    let (lm, dt) = engine.lm_head_info();
    let stream = engine.stage1_stream();
    df.capture_draft_graph(lm, dt, stream);
    let sync = || ffi::cuda_check(unsafe { ffi::fc_device_sync() }, "schedule boundary");

    // Touch the file-backed embeddings before timing either build.
    let (_, ple) = model.tensor_bytes("per_layer_token_embd.weight")?;
    for page in ple.chunks(4096) {
        std::hint::black_box(page[0]);
    }
    let major_faults = || -> Result<u64> {
        let counters = std::fs::read_to_string("/proc/self/stat")?;
        Ok(counters
            .rsplit_once(')')
            .unwrap()
            .1
            .split_whitespace()
            .nth(9)
            .unwrap()
            .parse()?)
    };
    for r in &mut requests {
        let path = if r.body.get("messages").is_some() {
            "/v1/chat/completions"
        } else {
            "/v1/completions"
        };
        let req = super::parse_inference_request("POST", path, &r.body.to_string())
            .expect("benchmark request");
        ensure!(req.temp == 0.0 && req.images.is_empty() && (2..=4096).contains(&req.max_tokens));
        let prompt = tokenizer.encode(&req.prompt);
        ensure!(!prompt.is_empty() && prompt.len() + req.max_tokens + 8 <= CTX);
        ensure!(r.steps.is_empty() == record.is_some());
        sync();
        let before = major_faults()?;
        df.reset();
        engine.reset();
        let start = Instant::now();
        let mut first = -1;
        for chunk in prompt.chunks(BATCH) {
            let at = engine.pos;
            let remaining = prompt.len() - at - chunk.len();
            if !df.needs_prefill_taps(remaining) {
                engine.forward_prefill_only(chunk)?;
                continue;
            }
            if remaining == 0 {
                first = engine.forward_dflash_step(chunk, false, false)?[0];
            } else {
                engine.forward_dflash_prefill_only(chunk)?;
            }
            df.inject_context(engine.target_features_ptr(), chunk.len(), at, stream);
        }
        sync();
        let pp = start.elapsed().as_secs_f64();
        if record.is_some() {
            r.first = first;
        }
        ensure!(valid(&r.first));
        let mut changes = usize::from(r.first != first);
        let mut next = r.first;
        let mut done = 0;
        let mut rounds = 0;
        let mut widths = [0; 9];
        let mut mismatch = 0;
        let start = Instant::now();
        while done + 1 < req.max_tokens && !stops.contains(&next) {
            let at = engine.pos;
            ensure!(at == prompt.len() + done);
            let rem = req.max_tokens - done - 1;
            let (ids, probs) = df.draft_block_with_conf(next, at, lm, dt, stream);
            ensure!(probs.iter().all(|p| p.is_finite()));
            let (draft, m) = if record.is_some() {
                (ids, dflash::choose_verify_m("auto", 1.15, &probs, rem))
            } else {
                ensure!(rounds < r.steps.len());
                let s = &r.steps[rounds];
                mismatch += usize::from(ids != s.draft || probs.map(f32::to_bits) != s.confidence);
                (s.draft, s.target.len())
            };
            ensure!((2..=8).contains(&m) && draft.iter().all(valid));
            let mut block = [next; 8];
            block[1..].copy_from_slice(&draft);
            let target = engine.forward_dflash_step(&block[..m], true, true)?;
            ensure!(target.len() == m);
            if record.is_some() {
                let keep = commits(&ids, &target, rem, &stops);
                r.steps.push(Step {
                    draft,
                    confidence: probs.map(f32::to_bits),
                    target: target.clone(),
                    keep,
                });
            }
            let s = &r.steps[rounds];
            ensure!(
                s.target.iter().all(valid) && s.keep == commits(&draft, &s.target, rem, &stops)
            );
            changes += s.target.iter().zip(&target).filter(|(a, b)| a != b).count();
            engine.rollback_verify(m, s.keep);
            df.inject_context(engine.target_features_ptr(), s.keep, at, stream);
            next = s.target[s.keep - 1];
            done += s.keep;
            widths[m] += 1;
            rounds += 1;
        }
        sync();
        let sec = start.elapsed().as_secs_f64();
        ensure!(done > 0 && rounds == r.steps.len() && engine.pos == prompt.len() + done);
        println!(
            "SCHEDULE {}",
            serde_json::json!({
                "name":r.name,"major_faults":major_faults()? - before,"prompt":prompt.len(),"commits":done,"rounds":rounds,
                "m2_to_8":&widths[2..],"decode_s":sec,"prefill_s":pp,
                "target_differences":changes,"draft_differences":mismatch
            })
        );
        ensure!(variable || (changes == 0 && mismatch == 0));
    }
    if record.is_some() {
        let f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(schedule)?;
        serde_json::to_writer(f, &requests)?;
    }
    Ok(())
}

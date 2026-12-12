//! Optional neural-drafter diagnostic. Run with --ignored --nocapture.
//! Keep the actual target text and start positions fixed when asking what
//! a better ranking of the same 16 candidates at each step could achieve.
//! Device readback and per-request resets make this unsuitable for timing.
use super::{choose_verify_m, committed_prefix, DFlash2Drafter};
use crate::{engine::Qwen4Engine, ffi, gguf, tokenizer::BpeTokenizer};
use anyhow::{ensure, Result};
use std::env;
use std::path::Path;
use std::sync::Arc;

#[derive(serde::Deserialize)]
struct Prompt {
    name: String,
    prefix: String,
    #[serde(default)]
    repeat: usize,
}

struct Start {
    first: usize,
    committed: usize,
    draft: [i32; 7],
    candidates: [[i32; 16]; 7],
}

#[test]
#[ignore = "needs target and draft GGUFs, examples and an isolated 8060S"]
fn candidate_coverage() -> Result<()> {
    const CTX: usize = 65536;
    const BATCH: usize = 512;
    const LIMIT: usize = 256;
    let model = Arc::new(gguf::GgufModel::open(
        Path::new(&env::var("STRIX_MODEL")?),
        None,
    )?);
    let hp = gguf::Qwen4HParams::from_gguf(&model)?;
    let tok = BpeTokenizer::from_gguf(&model)?;
    let mut eng = Qwen4Engine::new(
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
    let weights = &eng.weights;
    assert_eq!(weights.stage0_dev, weights.stage1_dev);
    let mut df = DFlash2Drafter::load(
        Path::new(&env::var("STRIX_DRAFT")?),
        &model,
        weights.stage1_dev,
        CTX,
        BATCH,
        hp.n_vocab,
        98304,
        Some((weights.tok_embd.ptr(), weights.tok_embd.dtype)),
    )?;
    eng.enable_dflash_verify(df.target_layers.clone());
    let (lm, dt) = eng.lm_head_info();
    let stream = eng.stage1_stream();
    df.capture_draft_graph(lm, dt, stream);
    let stops = [hp.eos_token_id, 248046, 248044];
    let examples = std::fs::read_to_string(env::var("STRIX_EXAMPLES")?)?;
    let mut total = 0;
    for line in examples.lines() {
        let p: Prompt = serde_json::from_str(line)?;
        let ids = tok.encode(&p.prefix);
        let repeats = p.repeat.max(1);
        ensure!(!ids.is_empty() && repeats <= (CTX - LIMIT - 8) / ids.len());
        let prompt = ids.repeat(repeats);
        eng.reset();
        df.reset();
        let mut output = Vec::with_capacity(LIMIT);
        for chunk in prompt.chunks(BATCH) {
            let start = eng.pos;
            let remaining = prompt.len() - start - chunk.len();
            if !df.needs_prefill_taps(remaining) {
                eng.forward_prefill_only(chunk)?;
                continue;
            }
            if remaining == 0 {
                output.push(eng.forward_dflash_step(chunk, false, false)?[0]);
            } else {
                eng.forward_dflash_prefill_only(chunk)?;
            }
            df.inject_context(eng.target_features_ptr(), chunk.len(), start, stream);
        }
        let mut rounds = Vec::new();
        while output.len() < LIMIT {
            let anchor = *output.last().unwrap();
            if stops.contains(&anchor) {
                break;
            }
            let pos = eng.pos;
            let remaining = LIMIT - output.len();
            let (draft, c) = df.draft_block_with_conf(anchor, pos, lm, dt, stream);
            let m = choose_verify_m("auto", 1.15, &c, remaining);
            let mut candidates = [[0i32; 16]; 7];
            assert_eq!(std::mem::size_of_val(&candidates), df.cand_ids.bytes);
            unsafe {
                ffi::cuda_check(
                    ffi::fc_memcpy_d2h(
                        candidates.as_mut_ptr().cast(),
                        df.cand_ids.ptr,
                        df.cand_ids.bytes,
                    ),
                    "read draft candidates",
                );
            }
            assert!(candidates
                .iter()
                .zip(draft)
                .all(|(row, t)| row.contains(&t)));
            let mut block = [anchor; 8];
            block[1..].copy_from_slice(&draft);
            let target = eng.forward_dflash_step(&block[..m], true, true)?;
            let n = draft
                .iter()
                .zip(&target)
                .take(m - 1)
                .take_while(|(x, y)| x == y)
                .count();
            let committed = committed_prefix(&target[..=n], remaining, &stops);
            rounds.push(Start {
                first: output.len(),
                committed,
                draft,
                candidates,
            });
            eng.rollback_verify(m, committed);
            df.inject_context(eng.target_features_ptr(), committed, pos, stream);
            output.extend_from_slice(&target[..committed]);
        }
        let (mut count, mut kept, mut chain, mut ceiling, mut absent, mut outside) =
            (0, 0, 0, 0, 0, 0);
        for r in rounds {
            if r.first + 8 > output.len() {
                continue;
            }
            let target = &output[r.first..r.first + 7];
            let exact = r
                .draft
                .iter()
                .zip(target)
                .take_while(|(x, y)| x == y)
                .count();
            let available = r
                .candidates
                .iter()
                .zip(target)
                .take_while(|(row, y)| row.contains(y))
                .count();
            assert!(r.committed <= 1 + exact && exact <= available);
            count += 1;
            kept += r.committed;
            chain += 1 + exact;
            ceiling += 1 + available;
            if exact < 7 && exact == available {
                absent += 1;
                if target[exact] as usize >= df.draft_vocab {
                    outside += 1;
                }
            }
        }
        total += count;
        println!(
            "COVERAGE {} {count} {kept} {chain} {ceiling} {absent} {outside}",
            p.name
        );
    }
    assert!(total > 0);
    Ok(())
}

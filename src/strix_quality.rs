//! Score the same continuations in every build, regardless of speculative choices.
//! This test uses the target alone. Do not time the CPU softmax or D2H readback.
use crate::{engine::Qwen4Engine, ffi, gguf, tokenizer::BpeTokenizer};
use anyhow::{ensure, Result};
use serde::Deserialize;
use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

#[derive(Deserialize)]
struct Example {
    name: String,
    prefix: String,
    continuation: String,
    #[serde(default)]
    repeat: usize,
}

#[test]
#[ignore = "requires a target GGUF, an isolated 8060S and score file paths"]
fn score_continuations() -> Result<()> {
    let examples = BufReader::new(File::open(env::var("STRIX_EXAMPLES")?)?);
    let mut scores = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(env::var("STRIX_SCORES")?)?,
    );
    let model = Arc::new(gguf::GgufModel::open(
        Path::new(&env::var("STRIX_MODEL")?),
        None,
    )?);
    let hp = gguf::Qwen4HParams::from_gguf(&model)?;
    let tok = BpeTokenizer::from_gguf(&model)?;
    const CTX: usize = 65536;
    const BATCH: usize = 512;
    const M: usize = 8;
    let mut eng = Qwen4Engine::new(model, hp, 20, CTX, BATCH, true, true, true, true)?;
    assert_eq!(eng.weights.stage0_dev, eng.weights.stage1_dev);
    eng.enable_dflash_verify(vec![20]);
    let mut loss = 0.;
    let mut n = 0;
    let mut hits = 0;
    for line in examples.lines() {
        let e: Example = serde_json::from_str(&line?)?;
        ensure!(!e.name.is_empty() && !e.name.contains(char::is_whitespace));
        let mut prefix = tok.encode(&e.prefix);
        let expected = tok.encode(&e.continuation);
        ensure!(!prefix.is_empty() && !expected.is_empty());
        let repeats = e.repeat.max(1);
        ensure!(repeats <= CTX / prefix.len());
        prefix = prefix.repeat(repeats);
        ensure!(prefix.len() + expected.len() + M <= CTX);

        eng.reset();
        // The last prefix token predicts the first answer token.
        let mut teacher = vec![prefix.pop().unwrap()];
        teacher.extend_from_slice(&expected[..expected.len() - 1]);
        for chunk in prefix.chunks(BATCH) {
            eng.forward_prefill_only(chunk)?;
        }
        for (i, chunk) in teacher.chunks(M).enumerate() {
            let mut input = [13; M];
            input[..chunk.len()].copy_from_slice(chunk);
            let ids = eng.forward_dflash_step(&input, true, true)?;
            for (j, &id) in ids.iter().take(chunk.len()).enumerate() {
                let index = M * i + j;
                let wanted = expected[index];
                let logits = eng.read_verify_logits_row(j);
                let max = f64::from(logits[id as usize]);
                let mut sum = 0.;
                for x in logits.iter().copied().map(f64::from) {
                    ensure!(x.is_finite() && x <= max);
                    sum += (x - max).exp();
                }
                let nll = max + sum.ln() - f64::from(logits[wanted as usize]);
                writeln!(scores, "{} {index} {wanted} {id} {nll:.12}", e.name)?;
                loss += nll;
                n += 1;
                hits += usize::from(id == wanted);
            }
            eng.rollback_verify(M, chunk.len());
        }
    }
    ffi::cuda_check(unsafe { ffi::fc_device_sync() }, "finish scoring");
    ensure!(n > 0);
    scores.flush()?;
    println!("tokens={n} hits={hits} mean_nll={:.8}", loss / n as f64);
    Ok(())
}

#[path = "strix_reference.rs"]
mod reference;

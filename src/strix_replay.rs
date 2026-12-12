//! Opt-in full-vocabulary comparison across HIP builds. The next input and
//! commit count never depend on the predictions. Compare output files with cmp.
use crate::{dflash::DFlash2Drafter, engine::Qwen4Engine, ffi, gguf, tokenizer::BpeTokenizer};
use anyhow::Result;
use std::env;
use std::fs::OpenOptions;
use std::io::{BufWriter, Seek, Write};
use std::path::Path;
use std::sync::Arc;

const SEED: [i32; 16] = [
    760, 6511, 314, 9338, 369, 11751, 13, 561, 1492, 220, 17, 15, 3847, 821, 510, 2941,
];

#[test]
#[ignore = "needs an isolated 8060S, target and draft GGUFs and a new trace file"]
fn replay_logits() -> Result<()> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(env::var("STRIX_TRACE")?)?;
    let mut output = BufWriter::new(file);
    let model = Arc::new(gguf::GgufModel::open(
        Path::new(&env::var("STRIX_MODEL")?),
        None,
    )?);
    let hp = gguf::Qwen4HParams::from_gguf(&model)?;
    let tok = BpeTokenizer::from_gguf(&model)?;
    // 3,072 exceeds the 35B drafter's 2,112-row ring. The longer run
    // also crosses the hierarchical selector boundary at 32,768 tokens.
    // The spill run also crosses the static split and the default
    // 262,144-token boundary between resident KV and host-mapped KV.
    let mode = env::var("STRIX_LONG_REPLAY");
    let spill = mode.as_deref() == Ok("spill");
    let long = spill || mode.as_deref() == Ok("1");
    let wide = env::var("STRIX_WIDE_REPLAY").as_deref() == Ok("1");
    let graphs = env::var("STRIX_EAGER").as_deref() != Ok("1");
    let full_taps = env::var("STRIX_FULL_TAPS").as_deref() == Ok("1");
    assert!(!(long && wide));
    let batch = if spill {
        1536
    } else if long || wide {
        3072
    } else {
        512
    };
    let ctx = if spill { 327680 } else { 65536 };
    let mut eng = Qwen4Engine::new(
        model.clone(),
        hp.clone(),
        20,
        ctx,
        batch,
        graphs,
        true,
        true,
        true,
    )?;
    let w = &eng.weights;
    assert_eq!(w.stage0_dev, w.stage1_dev);
    let mut df = DFlash2Drafter::load(
        Path::new(&env::var("STRIX_DRAFT")?),
        &model,
        w.stage1_dev,
        ctx,
        batch,
        hp.n_vocab,
        98304,
        Some((w.tok_embd.ptr(), w.tok_embd.dtype)),
    )?;
    eng.enable_dflash_verify(df.target_layers.clone());
    let (lm, dt) = eng.lm_head_info();
    let stream = eng.stage1_stream();
    if graphs {
        df.capture_draft_graph(lm, dt, stream);
    }
    // Include both decode-only inputs, an incomplete prefill tile and a ring wrap.
    let prompts = if wide || long {
        // Capture the wide graph on a small prompt, then grow each
        // prefill workspace across requests before reusing the graph.
        let lengths = if wide {
            [37, 257, 961, 2143, 4097, 37]
        } else if spill {
            [37, 89, 225, 257, 3093, 267457]
        } else {
            [37, 89, 225, 257, 3093, 36947]
        };
        lengths
            .into_iter()
            .map(|n| SEED.iter().copied().cycle().take(n).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    } else {
        vec![
            tok.encode("def fibonacci(n):\n    "),
            tok.encode("My favorite time of the day is"),
            tok.encode(&"One two three four five six seven eight. ".repeat(124)),
            SEED[1..].iter().copied().cycle().take(2533).collect(),
        ]
    };
    let mut rows = 0;
    let mut bytes = vec![0; hp.n_vocab * 4];
    for (i, prompt) in prompts.iter().enumerate() {
        ffi::cuda_check(unsafe { ffi::fc_device_sync() }, "reset replay");
        df.reset();
        eng.reset();
        for chunk in prompt.chunks(batch) {
            let start = eng.pos;
            let remaining = prompt.len() - start - chunk.len();
            if !full_taps && !df.needs_prefill_taps(remaining) {
                eng.forward_prefill_only(chunk)?;
                continue;
            }
            if remaining == 0 {
                let next = eng.forward_dflash_step(chunk, false, false)?[0];
                output.write_all(&next.to_le_bytes())?;
            } else {
                eng.forward_dflash_prefill_only(chunk)?;
            }
            df.inject_context(eng.target_features_ptr(), chunk.len(), start, stream);
        }
        let mut pos: usize = 0;
        let mut round = 0;
        while pos < 80 {
            let start = eng.pos;
            assert_eq!(start, prompt.len() + pos);
            let m = if wide {
                [16, 16, 8, 16][round % 4]
            } else {
                2 + (round * 5 + round / 7 * 3 + i * 5) % 7
            };
            let mut block = [13; 16];
            for (j, token) in block.iter_mut().take((80 - pos).min(m)).enumerate() {
                let p = pos + j;
                *token = SEED[(p + i) % 16] + ((p / 16 + i) % 4) as i32;
            }
            let (draft, confidence) = df.draft_block_with_conf(block[0], start, lm, dt, stream);
            for id in draft {
                output.write_all(&id.to_le_bytes())?;
            }
            for p in confidence {
                assert!(p.is_finite());
                output.write_all(&p.to_le_bytes())?;
            }
            let targets = eng.forward_dflash_step(&block[..m], true, true)?;
            // Also check the rows which are going to be discarded.
            for (r, &id) in targets[..m].iter().enumerate() {
                let logits = eng.read_verify_logits_row(r);
                assert_eq!(logits.len(), hp.n_vocab);
                assert!(logits
                    .iter()
                    .all(|v| v.is_finite() && *v <= logits[id as usize]));
                for (b, v) in bytes.chunks_exact_mut(4).zip(logits) {
                    b.copy_from_slice(&v.to_le_bytes());
                }
                output.write_all(&id.to_le_bytes())?;
                output.write_all(&bytes)?;
                rows += 1;
            }
            let keep = if round % 3 == 2 {
                m
            } else {
                1 + (round / 3 + round * 3) % (m - 1)
            };
            let keep = keep.min(80 - pos);
            eng.rollback_verify(m, keep);
            df.inject_context(eng.target_features_ptr(), keep, start, stream);
            pos += keep;
            round += 1;
        }
        println!(
            "prompt={} rows={} bytes={}",
            prompt.len(),
            rows,
            output.stream_position()?
        );
    }
    ffi::cuda_check(unsafe { ffi::fc_device_sync() }, "finish replay");
    assert_eq!(
        rows,
        if wide {
            768
        } else if long {
            756
        } else {
            498
        }
    );
    output.flush()?;
    Ok(())
}

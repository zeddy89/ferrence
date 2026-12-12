//! Optional check against the public Basalt Qwen4 BF16 assistant reference.
//! Feed reference tokens in eight-row verifier blocks. Score only positions
//! with an assistant target, even on conversations containing several turns.
use super::{env, ffi, gguf, Arc, Path, Qwen4Engine, Result};
use serde_json::Value;
use std::sync::mpsc::sync_channel;

struct Reference {
    conversations: Vec<usize>,
    tokens: Vec<i32>,
    rows: Vec<usize>,
    ids: Vec<i32>,
    logp: Vec<f32>,
    remainder: Vec<f32>,
}

impl Reference {
    fn open(path: &str, vocab: usize) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let size = usize::try_from(u64::from_le_bytes(bytes[..8].try_into()?))?;
        assert!(size <= 4_000_000);
        let table: Value = serde_json::from_slice(&bytes[8..8 + size])?;
        let data = &bytes[8 + size..];
        let array = |key: &str, kind: &str, width: usize| {
            let entry = &table[key];
            assert_eq!(entry["dtype"], kind);
            let index =
                |n: usize| usize::try_from(entry["data_offsets"][n].as_u64().unwrap()).unwrap();
            let buf = &data[index(0)..index(1)];
            assert_eq!(buf.len() % width, 0);
            assert_eq!(entry["shape"], serde_json::json!([buf.len() / width]));
            buf
        };
        let offsets = |key| {
            array(key, "I64", 8)
                .chunks_exact(8)
                .map(|b| usize::try_from(i64::from_le_bytes(b.try_into().unwrap())).unwrap())
                .collect()
        };
        let ids = |key| {
            array(key, "I32", 4)
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        let floats = |key| {
            array(key, "F32", 4)
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        let reference = Self {
            conversations: offsets("conv_off"),
            tokens: ids("tokens"),
            rows: offsets("row_off"),
            ids: ids("topk_ids"),
            logp: floats("topk_lp"),
            remainder: floats("leftover"),
        };
        let n = reference.tokens.len();
        assert_eq!(reference.rows.len(), n + 1);
        assert_eq!(reference.remainder.len(), n);
        assert_eq!(reference.ids.len(), reference.logp.len());
        for (offsets, limit) in [
            (&reference.rows, reference.ids.len()),
            (&reference.conversations, n),
        ] {
            assert_eq!(offsets.first(), Some(&0));
            assert_eq!(offsets.last(), Some(&limit));
            assert!(offsets.windows(2).all(|w| w[0] <= w[1]));
        }
        let roles = array("roles", "U8", 1);
        assert_eq!(roles.len(), n);
        for (i, w) in reference.rows.windows(2).enumerate() {
            assert_eq!(w[0] < w[1], roles.get(i + 1) == Some(&1));
        }
        assert!(reference
            .tokens
            .iter()
            .chain(&reference.ids)
            .all(|&id| (id as usize) < vocab));
        Ok(reference)
    }
}

#[derive(Default)]
struct Scores {
    rows: usize,
    matches: usize,
    divergence: f64,
    covered: usize,
    excess_loss: f64,
}

impl Scores {
    fn observe(&mut self, r: &Reference, i: usize, logits: &[f32], best: i32) {
        let max = f64::from(logits[best as usize]);
        let partition: f64 = logits
            .iter()
            .map(|&x| {
                let x = f64::from(x);
                assert!(x.is_finite() && x <= max);
                (x - max).exp()
            })
            .sum();
        let normalizer = max + partition.ln();
        let mut mass = 0.;
        self.rows += 1;
        self.matches += usize::from(best == r.ids[r.rows[i]]);
        for j in r.rows[i]..r.rows[i + 1] {
            let p = f64::from(r.logp[j]);
            let q = f64::from(logits[r.ids[j] as usize]) - normalizer;
            mass += q.exp();
            self.divergence += p.exp() * (p - q);
            // Perplexity relative to the BF16 model requires its probability
            // of the actual next token, which can fall outside the shortlist.
            if r.ids[j] == r.tokens[i + 1] {
                self.covered += 1;
                self.excess_loss += p - q;
            }
        }
        let rest = f64::from(r.remainder[i]);
        if rest > 0. {
            self.divergence += rest * (rest / (1. - mass).max(1e-12)).ln();
        }
        assert!(self.divergence.is_finite() && self.excess_loss.is_finite());
    }
}

#[test]
#[ignore = "needs STRIX_MODEL, STRIX_REFERENCE and an isolated 8060S"]
fn assistant_reference() -> Result<()> {
    const CTX: usize = 36864;
    const BATCH: usize = 512;
    let model = Arc::new(gguf::GgufModel::open(
        Path::new(&env::var("STRIX_MODEL")?),
        None,
    )?);
    let hp = gguf::Qwen4HParams::from_gguf(&model)?;
    let dataset = Reference::open(&env::var("STRIX_REFERENCE")?, hp.n_vocab)?;
    let stride = env::var("STRIX_STRIDE")
        .unwrap_or_else(|_| "5".into())
        .parse::<usize>()?;
    assert!(stride > 0);
    let mut eng = Qwen4Engine::new(model, hp, 20, CTX, BATCH, true, true, true, true)?;
    assert_eq!(eng.weights.stage0_dev, eng.weights.stage1_dev);
    eng.enable_dflash_verify(vec![20]);
    let mut count = 0;
    std::thread::scope(|scope| -> Result<()> {
        // The CPU computes a full-vocabulary FP64 normalization while the
        // GPU verifies the next block. Only per-conversation sums are saved.
        let (tx, rx) = sync_channel::<(usize, Vec<f32>, i32)>(16);
        let r = &dataset;
        let worker = scope.spawn(move || {
            let mut out = std::collections::BTreeMap::<usize, Scores>::new();
            for (i, logits, best) in rx {
                let id = r.conversations.partition_point(|&x| x <= i) - 1;
                out.entry(id).or_default().observe(r, i, &logits, best);
            }
            out
        });
        for (id, indices) in r.conversations.windows(2).enumerate().step_by(stride) {
            let (start, end) = (indices[0], indices[1]);
            assert!(end >= start + 2 && end - start <= CTX);
            let first = (start..end - 1)
                .find(|&i| r.rows[i] < r.rows[i + 1])
                .unwrap();
            eng.reset();
            for chunk in r.tokens[start..first].chunks(BATCH) {
                eng.forward_prefill_only(chunk)?;
            }
            for (block, ids) in r.tokens[first..end - 1].chunks(8).enumerate() {
                let mut buf = [0; 8];
                buf[..ids.len()].copy_from_slice(ids);
                let m = ids.len().max(2);
                let top = eng.forward_dflash_step(&buf[..m], true, true)?;
                for (j, &best) in top[..ids.len()].iter().enumerate() {
                    let pos = first + 8 * block + j;
                    if r.rows[pos] != r.rows[pos + 1] {
                        tx.send((pos, eng.read_verify_logits_row(j), best)).unwrap();
                    }
                }
                eng.rollback_verify(m, ids.len());
            }
            count += 1;
            if count % 10 == 1 {
                println!("Scored through conversation {id}");
            }
        }
        drop(tx);
        let totals = worker.join().unwrap();
        assert_eq!(totals.len(), count);
        assert!(count > 0);
        for (id, s) in totals {
            println!(
                "QUALITY {id} {} {} {} {} {}",
                s.rows, s.matches, s.divergence, s.covered, s.excess_loss
            );
        }
        Ok(())
    })?;
    ffi::cuda_check(unsafe { ffi::fc_device_sync() }, "finish reference");
    Ok(())
}

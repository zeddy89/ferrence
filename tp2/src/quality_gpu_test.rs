//! Offline, teacher-forced TP2 quality check against Basalt's public BF16
//! assistant reference. Only aggregate measurements leave the process.
use crate::basalt_file::ModelSource;
use crate::tp_engine::Tp2Engine;
use serde_json::Value;
use std::{env, path::Path, sync::mpsc::sync_channel};

struct Reference {
    offsets: Vec<i64>,
    tokens: Vec<i32>,
    rows: Vec<i64>,
    ids: Vec<i32>,
    logp: Vec<f32>,
    leftover: Vec<f32>,
}

fn read(path: &str) -> Reference {
    // The slim safetensors reference keeps all input tokens. Its empty
    // intervals skip rows whose next token is outside the assistant role.
    let data = std::fs::read(path).unwrap();
    let len = usize::try_from(u64::from_le_bytes(data[..8].try_into().unwrap())).unwrap();
    assert!(len <= 4_000_000);
    let table: Value = serde_json::from_slice(&data[8..8 + len]).unwrap();
    let tensor = |name: &str, dtype: &str, size: usize| {
        let entry = &table[name];
        assert_eq!(entry["dtype"], dtype);
        let off = &entry["data_offsets"];
        let start = usize::try_from(off[0].as_u64().unwrap()).unwrap();
        let end = usize::try_from(off[1].as_u64().unwrap()).unwrap();
        let buf = &data[8 + len..][start..end];
        assert_eq!(buf.len() % size, 0);
        buf
    };
    let longs = |name| {
        tensor(name, "I64", 8)
            .chunks_exact(8)
            .map(|r| i64::from_le_bytes(r.try_into().unwrap()))
            .collect()
    };
    let ints = |name| {
        tensor(name, "I32", 4)
            .chunks_exact(4)
            .map(|r| i32::from_le_bytes(r.try_into().unwrap()))
            .collect()
    };
    let floats = |name| {
        tensor(name, "F32", 4)
            .chunks_exact(4)
            .map(|r| f32::from_le_bytes(r.try_into().unwrap()))
            .collect()
    };
    let r = Reference {
        offsets: longs("conv_off"),
        tokens: ints("tokens"),
        rows: longs("row_off"),
        ids: ints("topk_ids"),
        logp: floats("topk_lp"),
        leftover: floats("leftover"),
    };
    let roles = tensor("roles", "U8", 1);
    assert_eq!(roles.len(), r.tokens.len());
    assert_eq!(r.rows.len(), r.tokens.len() + 1);
    assert_eq!(r.logp.len(), r.ids.len());
    assert_eq!(r.leftover.len(), r.tokens.len());
    for (seq, limit) in [(&r.rows, r.ids.len()), (&r.offsets, r.tokens.len())] {
        assert_eq!(seq[0], 0);
        assert_eq!(*seq.last().unwrap(), limit as i64);
        assert!(seq.windows(2).all(|w| w[0] <= w[1]));
    }
    assert!(r
        .rows
        .windows(2)
        .enumerate()
        .all(|(i, w)| (w[0] < w[1]) == (roles.get(i + 1) == Some(&1))));
    r
}

#[derive(Default)]
struct Score {
    n: usize,
    kl: f64,
    same: usize,
    n_target: usize,
    loss_delta: f64,
}

impl Score {
    fn add(&mut self, r: &Reference, i: usize, logits: &[f32], best: i32) {
        let range = r.rows[i] as usize..r.rows[i + 1] as usize;
        let top = logits[best as usize];
        assert!(top.is_finite());
        let sum: f64 = logits
            .iter()
            .map(|&v| ((v as f64) - (top as f64)).exp())
            .sum();
        let norm = (top as f64) + sum.ln();
        assert!(norm.is_finite());
        self.n += 1;
        self.same += usize::from(best == r.ids[range.start]);
        let mut q_sum = 0.;
        for j in range {
            let p = r.logp[j] as f64;
            let q = logits[r.ids[j] as usize] as f64 - norm;
            self.kl += p.exp() * (p - q);
            q_sum += q.exp();
            if r.ids[j] == r.tokens[i + 1] {
                self.loss_delta += p - q;
                self.n_target += 1;
            }
        }
        let p = r.leftover[i] as f64;
        if p > 0. {
            self.kl += p * (p / (1. - q_sum).max(1e-12)).ln();
        }
    }
}

#[test]
#[ignore = "needs two idle GPUs, FERRENCE_TEST_MODEL and FERRENCE_TEST_REFERENCE"]
fn tp2_quality_reference() {
    let path = env::var("FERRENCE_TEST_MODEL").unwrap();
    let model = ModelSource::open(Path::new(&path), None).unwrap();
    let hp = model.hparams().unwrap();
    let r = read(&env::var("FERRENCE_TEST_REFERENCE").unwrap());
    assert!(r
        .tokens
        .iter()
        .chain(&r.ids)
        .all(|&id| id >= 0 && (id as usize) < hp.n_vocab));
    let batch: usize = env::var("FERRENCE_TEST_BATCH")
        .unwrap_or("512".into())
        .parse()
        .unwrap();
    assert!((16..=2048).contains(&batch));
    let subset = env::var("FERRENCE_TEST_SET").unwrap_or_else(|_| "smoke".into());
    let ctx = match subset.as_str() {
        "smoke" | "standard" => 8192,
        "long" | "all" | "transfer" => 36864,
        _ => panic!("expected smoke, standard, long, all or transfer"),
    };
    let mut eng = Tp2Engine::new(&model, hp, ctx, batch, true, true, true, true, 1).unwrap();
    eng.enable_dflash_verify(vec![20, 24, 28, 32, 36]);
    // CPU log-sum-exp over the full vocabulary overlaps the next GPU block.
    // Unlike a top-256 export this also measures low-ranked reference ids.
    let mut totals = vec![];
    std::thread::scope(|scope| {
        let (tx, rx) = sync_channel::<(usize, usize, Vec<f32>, i32)>(16);
        let scores = scope.spawn(|| {
            let mut v: Vec<_> = (0..r.offsets.len() - 1).map(|_| Score::default()).collect();
            for (c, i, row, best) in rx {
                v[c].add(&r, i, &row, best);
            }
            v
        });
        for (c, pair) in r.offsets.windows(2).enumerate() {
            let (a, b) = (pair[0] as usize, pair[1] as usize);
            let len = b - a;
            if len < 2 || len > ctx {
                continue;
            }
            let Some(first) = (a..b - 1).find(|&i| r.rows[i] != r.rows[i + 1]) else {
                continue;
            };
            let include = match subset.as_str() {
                "smoke" => c % 20 == 0 && len < 5000,
                "standard" => len <= 5120,
                "long" => len > 5120,
                // Only a prompt chunk of at least 256 tokens uses pipelining.
                "transfer" => first - a >= 256 && batch >= 256,
                "all" => true,
                _ => unreachable!(),
            };
            if !include {
                continue;
            }
            eng.reset();
            // A row at i predicts token i+1. Feed the prompt before i, then
            // teacher-force the actual tokens through the verification path.
            for chunk in r.tokens[a..first].chunks(batch) {
                eng.forward_dflash_step(chunk, false, false).unwrap();
            }
            for (k, chunk) in r.tokens[first..b - 1].chunks(8).enumerate() {
                let mut block = [0; 8];
                block[..chunk.len()].copy_from_slice(chunk);
                let width = chunk.len().max(2);
                let top = eng
                    .forward_dflash_step(&block[..width], true, true)
                    .unwrap();
                for (j, &best) in top.iter().take(chunk.len()).enumerate() {
                    let i = first + 8 * k + j;
                    if r.rows[i] != r.rows[i + 1] {
                        tx.send((c, i, eng.read_verify_logits_row(j), best))
                            .unwrap();
                    }
                }
                eng.rollback_verify(width, chunk.len());
            }
            if c % 20 == 0 {
                println!("Evaluated conversation {c}");
            }
        }
        drop(tx);
        totals = scores.join().unwrap();
    });
    let mut total = Score::default();
    for (c, s) in totals.iter().enumerate().filter(|(_, s)| s.n > 0) {
        println!(
            "QUALITY {c} {} {} {} {} {}",
            s.n, s.same, s.kl, s.n_target, s.loss_delta
        );
        total.n += s.n;
        total.same += s.same;
        total.kl += s.kl;
        total.n_target += s.n_target;
        total.loss_delta += s.loss_delta;
    }
    assert!(total.n > 0 && total.n_target > 0);
    println!(
        "Overall: {} rows, top1 {:.4}%, KLD {:.6}, PPL ratio {:.5}",
        total.n,
        100. * total.same as f64 / total.n as f64,
        total.kl / total.n as f64,
        (total.loss_delta / total.n_target as f64).exp()
    );
}

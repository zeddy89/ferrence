//! Compare one-token decode, with or without returning all logits.
use super::{cuda_check, fc_memcpy_d2h, Qwen4Engine};
use crate::gguf;
use anyhow::{ensure, Result};
use std::env;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

#[test]
#[ignore = "needs a target GGUF and a fresh output path on the 8060S"]
fn decode_rows() -> Result<()> {
    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(env::var("STRIX_TRACE")?)?;
    let mut out = BufWriter::new(file);
    let model = Arc::new(gguf::GgufModel::open(
        Path::new(&env::var("STRIX_MODEL")?),
        None,
    )?);
    let hp = gguf::Qwen4HParams::from_gguf(&model)?;
    let get_logits = env::var("STRIX_AR_LOGITS").as_deref() == Ok("1");
    let graphs = env::var("STRIX_EAGER").as_deref() != Ok("1");
    let q8 = env::var("STRIX_KV").as_deref() != Ok("f16");
    let mut eng = Qwen4Engine::new(model, hp.clone(), 20, 16384, 512, graphs, true, true, q8)?;
    let ids = [
        760, 6511, 314, 9338, 369, 11751, 13, 561, 1492, 220, 17, 15, 3847, 821, 510, 2941,
    ];
    let mut bytes = vec![0u8; 4 * hp.n_vocab];
    for n in [6, 57, 513, 2037, 4081, 8552] {
        eng.reset();
        let prompt = ids.iter().copied().cycle().take(n).collect::<Vec<_>>();
        eng.prefill(&prompt, false)?;
        for i in 0..36 {
            let (id, logits) = eng.forward(&[ids[(n + i) % 16] + (i / 16) as i32], get_logits)?;
            ensure!(logits.is_some() == get_logits && eng.pos == n + i + 1);
            let row = if let Some(v) = logits {
                v
            } else {
                let mut v = vec![0f32; hp.n_vocab];
                unsafe {
                    cuda_check(
                        fc_memcpy_d2h(
                            v.as_mut_ptr().cast(),
                            eng.s1.logits.as_ref().unwrap().ptr,
                            v.len() * 4,
                        ),
                        "test decode logits",
                    );
                }
                v
            };
            ensure!(
                row.len() == hp.n_vocab
                    && row.iter().all(|p| p.is_finite() && *p <= row[id as usize])
            );
            for (b, v) in bytes.chunks_exact_mut(4).zip(row) {
                b.copy_from_slice(&v.to_le_bytes());
            }
            out.write_all(&id.to_le_bytes())?;
            out.write_all(&bytes)?;
        }
        println!("decode rows prompt={n} graphs={graphs} logits={get_logits} q8={q8}");
    }
    out.flush()?;
    Ok(())
}

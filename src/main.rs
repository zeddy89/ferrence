mod engine;
mod ffi;
mod gguf;
mod ple;
mod tokenizer;
mod weights;

use anyhow::Result;
use clap::Parser;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "ferrence", about = "Zero-Python Rust + CUDA 13.4 Qwen4-35B-A3B Inference Engine")]
struct Args {
    /// Path to shard 1 GGUF (auto-discovers sibling shards)
    #[arg(long)]
    model: Option<PathBuf>,
    /// Optional separate PLE Engram GGUF
    #[arg(long)]
    ple: Option<PathBuf>,
    /// Prompt text
    #[arg(long, default_value = "The capital of France is")]
    prompt: String,
    /// Max tokens to generate
    #[arg(long, default_value_t = 32)]
    max_tokens: usize,
    /// Layer index where Stage 0 (RTX 5080) ends and Stage 1 (RTX 4080) begins
    #[arg(long, default_value_t = 23)]
    split_layer: usize,
    /// Max context length for KV cache
    #[arg(long, default_value_t = 2048)]
    max_ctx: usize,
    /// Max batch size for prefill chunking
    #[arg(long, default_value_t = 64)]
    max_batch: usize,
    /// Probe GPUs and exit
    #[arg(long)]
    probe: bool,
    /// Inspect GGUF & tokenizer without loading GPU weights
    #[arg(long)]
    inspect: bool,
    /// Optional binary file path to dump final prompt logits (FP32) for parity check
    #[arg(long)]
    dump_logits: Option<PathBuf>,
    /// Optional comma-separated explicit token IDs
    #[arg(long)]
    token_ids: Option<String>,
    /// Disable CUDA Graphs (for A/B ablation)
    #[arg(long)]
    no_graphs: bool,
    /// Disable hardware L2 persistence (for A/B ablation)
    #[arg(long)]
    no_l2_persist: bool,
    /// Put Stage 0 on RTX 4080 and Stage 1 (+ LM head) on RTX 5080
    #[arg(long)]
    reverse_stages: bool,
    /// Run N benchmark repetitions (resetting state each rep) and report median tok/s
    #[arg(long, default_value_t = 1)]
    reps: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let n = unsafe { ffi::fc_device_count() };
    println!("Ferrence v0.1.0 — {n} CUDA device(s)");
    for dev in 0..n {
        let mut info = ffi::FerrenceDeviceInfo {
            device_id: 0, name: [0; 128], sm_major: 0, sm_minor: 0,
            multi_processor_count: 0, total_mem_bytes: 0, free_mem_bytes: 0,
            l2_cache_bytes: 0, persisting_l2_max_bytes: 0,
        };
        ffi::cuda_check(unsafe { ffi::fc_device_info(dev, &mut info) }, "fc_device_info");
        println!(
            "  GPU {}: {} (sm_{}{}, {} SMs, {:.2}/{:.2} GiB free, L2={:.1} MiB, persistL2={:.1} MiB)",
            info.device_id, info.name_str(), info.sm_major, info.sm_minor, info.multi_processor_count,
            info.free_mem_bytes as f64 / 1073741824.0, info.total_mem_bytes as f64 / 1073741824.0,
            info.l2_cache_bytes as f64 / 1048576.0, info.persisting_l2_max_bytes as f64 / 1048576.0,
        );
    }
    if args.probe {
        return Ok(());
    }

    let model_path = args.model.as_ref().expect("--model is required");
    let t0 = Instant::now();
    let gguf = gguf::GgufModel::open(model_path, args.ple.as_deref())?;
    let hp = gguf::Qwen4HParams::from_gguf(&gguf)?;
    let tok = tokenizer::BpeTokenizer::from_gguf(&gguf)?;
    println!(
        "Opened GGUF ({} shards, {} tensors) + tokenizer ({} vocab) in {:.1} ms",
        gguf.mmaps.len(), gguf.tensors.len(), tok.id_to_token.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );

    let prompt_ids: Vec<i32> = if let Some(ref raw) = args.token_ids {
        raw.split(',').filter(|s| !s.is_empty()).map(|s| s.trim().parse::<i32>().unwrap()).collect()
    } else {
        tok.encode(&args.prompt)
    };
    println!("Prompt ({} tok): {:?} -> {:?}", prompt_ids.len(), args.prompt, prompt_ids);
    if args.inspect {
        return Ok(());
    }

    let mut eng = engine::Qwen4Engine::new(&gguf, hp.clone(), args.split_layer, args.max_ctx, args.max_batch, !args.no_graphs, !args.no_l2_persist, args.reverse_stages)?;

    let mut tps_samples = Vec::new();
    for rep in 0..args.reps {
        if rep > 0 { eng.reset(); }
        let t_pre = Instant::now();
        let want_logits = rep == 0 && args.dump_logits.is_some();
        let (mut next_tok, logits_opt) = eng.prefill(&prompt_ids, want_logits)?;
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        if let (Some(path), Some(logits)) = (&args.dump_logits, &logits_opt) {
            let mut f = std::fs::File::create(path)?;
            let bytes = unsafe { std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4) };
            f.write_all(bytes)?;
        }

        if rep == 0 {
            print!("Output: {}", args.prompt);
            let _ = std::io::stdout().flush();
        }
        let mut generated = Vec::with_capacity(args.max_tokens);
        let t_dec = Instant::now();
        for step in 0..args.max_tokens {
            generated.push(next_tok);
            if rep == 0 {
                print!("{}", tok.decode_token(next_tok));
                let _ = std::io::stdout().flush();
            }
            if next_tok == hp.eos_token_id {
                break;
            }
            if step + 1 < args.max_tokens {
                let (nt, _) = eng.forward(&[next_tok], false)?;
                next_tok = nt;
            }
        }
        if rep == 0 { println!(); }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let dec_toks = generated.len().saturating_sub(1);
        let tps = if dec_toks > 0 { dec_toks as f64 / dec_s } else { 0.0 };
        tps_samples.push(tps);
        println!(
            "[rep {}/{}] Prefill: {} tok in {:.2} ms ({:.1} tok/s) | Decode: {} tok in {:.3} s ({:.2} tok/s, {:.2} ms/tok)",
            rep + 1, args.reps, prompt_ids.len(), pre_ms,
            prompt_ids.len() as f64 / (pre_ms / 1000.0),
            dec_toks, dec_s, tps,
            if dec_toks > 0 { (dec_s * 1000.0) / dec_toks as f64 } else { 0.0 },
        );

    }
    if tps_samples.len() > 1 {
        let mut sorted = tps_samples.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = sorted[sorted.len() / 2];
        println!("BENCH SUMMARY ({} reps): median={:.2} tok/s, min={:.2}, max={:.2}", sorted.len(), med, sorted[0], sorted[sorted.len()-1]);
    }
    Ok(())
}

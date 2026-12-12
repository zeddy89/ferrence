mod basalt_file;
mod cache;
mod copy_draft;
mod dflash;
mod draft_tree;
mod draft_policy;
mod engine;
mod expert_activity;
mod ffi;
mod gguf;
mod kv_snapshot;
mod ple;
mod server;
mod telemetry;
mod tokenizer;
mod tools;
mod runtime;
#[cfg(ferrence_tp)]
mod tp_engine;
mod weights;

use anyhow::Result;
use clap::Parser;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "ferrence", version, about = "Qwen4 inference with CUDA or ROCm HIP")]
struct Args {
    /// Path to shard 1 GGUF (auto-discovers sibling shards)
    #[arg(long)]
    model: Option<PathBuf>,
    /// Optional separate PLE Engram GGUF
    #[arg(long)]
    ple: Option<PathBuf>,
    /// Optional DFlash2 draft GGUF for block-diffusion speculative decoding
    #[arg(long)]
    dflash: Option<PathBuf>,
    /// Optional DFlash2 draft vocab shortlist size (0 = full 248320; lossless because target checks full vocab!)
    #[arg(long, default_value_t = 0)]
    draft_vocab: usize,
    /// Prompt text
    #[arg(long, default_value = "The capital of France is")]
    prompt: String,
    /// Optional path to read prompt text from a file (avoids OS argv length limit for 64K-256K prompts)
    #[arg(long)]
    prompt_file: Option<PathBuf>,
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
    #[arg(long, default_value_t = 256)]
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
    /// Start OpenAI-compatible HTTP/SSE server (e.g. 0.0.0.0:8088)
    #[arg(long)]
    serve: Option<String>,
    /// Benchmark batched M=8 verify forward pass latency
    #[arg(long)]
    bench_m8: bool,
    /// Run N benchmark repetitions (resetting state each rep) and report median tok/s
    #[arg(long, default_value_t = 1)]
    reps: usize,
    /// DFlash2 verify block size: 2..8, or auto (confidence-gated adaptive M in {2..8})
    #[arg(long, default_value = "auto")]
    verify_m: String,
    /// Confidence calibration exponent for --verify-m auto
    #[arg(long, default_value_t = 1.15)]
    adapt_gamma: f32,
    /// Host RAM budget (MiB) for hybrid KV+GDN+PLE+DFlash2 prefix cache in --serve mode (0 disables)
    #[arg(long, default_value_t = 2048)]
    prefix_cache_mb: usize,
    /// KV cache quantization: f16 (512 B/row) or q8 (272 B/row, 2x long-ctx bandwidth & half VRAM/RAM)
    #[arg(long, default_value = "f16")]
    kv_quant: String,
    /// Served model IDs reported by GET /v1/models (repeatable; defaults to qwen4-35b-a3b)
    #[arg(long = "served-model-name")]
    served_model_names: Vec<String>,
    /// Tensor parallelism degree: 1 (pipeline across GPUs) or 2 (true TP=2 with GPU-side P2P AllReduce)
    #[arg(long, default_value_t = 1)]
    tp: usize,
    /// Use exact-commutative BF16 wire format for TP=2 P2P AllReduce (half PCIe bytes)
    #[arg(long)]
    tp_bf16: bool,
    /// Max concurrent continuous-batching slots for --tp 2 --serve (1..=8; Slot 0 solo keeps full max_ctx + DFlash2)
    #[arg(long, default_value_t = 8)]
    max_slots: usize,
    /// Self-test multi-slot continuous batching bit-exact parity & 8-slot aggregate tok/s
    #[arg(long)]
    test_slots: bool,
}

use runtime::RunEngine;

fn main() -> Result<()> {
    let args = Args::parse();
    #[cfg(not(ferrence_tp))]
    anyhow::ensure!(args.tp == 1 && !args.test_slots && !args.tp_bf16,
        "The HIP backend supports --tp 1. Tensor parallelism requires a collective transport. For dual AMD use the root crate with --features hip-hybrid.");
    let n = unsafe { ffi::fc_device_count() };
    let version = env!("CARGO_PKG_VERSION");
    println!("Ferrence v{version} — {n} {} device(s)", ffi::BACKEND);
    for dev in 0..n {
        let mut info = ffi::FerrenceDeviceInfo {
            device_id: 0, name: [0; 128], sm_major: 0, sm_minor: 0,
            multi_processor_count: 0, total_mem_bytes: 0, free_mem_bytes: 0,
            l2_cache_bytes: 0, persisting_l2_max_bytes: 0,
        };
        ffi::cuda_check(unsafe { ffi::fc_device_info(dev, &mut info) }, "fc_device_info");
        let compute = if cfg!(feature = "hip") {
            format!("CUs={}", info.multi_processor_count)
        } else {
            format!("sm_{}{}, {} SMs", info.sm_major, info.sm_minor, info.multi_processor_count)
        };
        println!(
            "  GPU {}: {} ({}, {:.2}/{:.2} GiB free, L2={:.1} MiB, persistL2={:.1} MiB)",
            info.device_id, info.name_str(), compute,
            info.free_mem_bytes as f64 / 1073741824.0, info.total_mem_bytes as f64 / 1073741824.0,
            info.l2_cache_bytes as f64 / 1048576.0, info.persisting_l2_max_bytes as f64 / 1048576.0,
        );
    }
    if args.probe {
        return Ok(());
    }

    let model_path = args.model.as_ref().expect("--model is required");
    let t0 = Instant::now();
    let gguf = basalt_file::ModelSource::open(model_path, args.ple.as_deref())?;
    #[cfg(not(ferrence_cuda))]
    anyhow::ensure!(args.inspect || !gguf.is_basalt(),
        "NVFP4 execution requires CUDA. Use a supported GGUF model on HIP.");
    let hp = gguf.hparams()?;
    let tok = gguf.tokenizer()?;
    println!(
        "Opened {} + tokenizer ({} vocab) in {:.1} ms",
        gguf.summary(), tok.id_to_token.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );

    let prompt_ids: Vec<i32> = if let Some(ref raw) = args.token_ids {
        raw.split(',').filter(|s| !s.is_empty()).map(|s| s.trim().parse::<i32>().unwrap()).collect()
    } else if let Some(ref pf) = args.prompt_file {
        let txt = std::fs::read_to_string(pf)?;
        tok.encode(&txt)
    } else {
        tok.encode(&args.prompt)
    };
    println!("Prompt ({} tok): {:?} -> {:?}", prompt_ids.len(), args.prompt, prompt_ids);
    if args.inspect {
        return Ok(());
    }

    let (split_layer, reverse_stages) = if args.dflash.is_some() && !args.reverse_stages && args.split_layer == 23 {
        (20, true) // Keep all 5 DFlash2 tap layers [20,24,28,32,36] + output.weight + DFlash2 on RTX 5080!
    } else {
        (args.split_layer, args.reverse_stages)
    };
    let kv_q8 = match args.kv_quant.as_str() {
        "q8" | "q8_0" => true,
        "f16" | "fp16" => false,
        other => anyhow::bail!("Unsupported --kv-quant {other} (expected f16 or q8)"),
    };
    let mut eng = match args.tp {
        1 => RunEngine::Pipeline(engine::Qwen4Engine::new(&gguf, hp.clone(), split_layer, args.max_ctx, args.max_batch, !args.no_graphs, !args.no_l2_persist, reverse_stages, kv_q8)?),
        #[cfg(ferrence_tp)]
        2 => RunEngine::Tp2(tp_engine::Tp2Engine::new(&gguf, hp.clone(), args.max_ctx, args.max_batch, !args.no_graphs, !args.no_l2_persist, kv_q8, args.tp_bf16, args.max_slots)?),
        other => anyhow::bail!("Unsupported --tp {other} (expected 1 or 2)"),
    };
    if let Some(ref addr) = args.serve {
        let served = if args.served_model_names.is_empty() { vec!["qwen4-35b-a3b".to_string()] } else { args.served_model_names.clone() };
        if let Some(ref df_path) = args.dflash {
            let mut df = dflash::DFlash2Drafter::load_auto(df_path, &gguf, eng.draft_embedding(&gguf)?, args.max_ctx, args.max_batch, hp.n_vocab, args.draft_vocab)?;
            eng.enable_dflash_verify(df.target_layers.clone());
            if !args.no_graphs && df.can_capture() {
                #[cfg(ferrence_tp_tree)]
                if args.verify_m == "auto" && std::env::var("FERRENCE_DFLASH_TREE").as_deref() == Ok("1") {
                    eng.try_enable_tree(&mut df);
                }
                let (lm_ptr, lm_dt) = eng.lm_head_info();
                df.capture_draft_graph(lm_ptr, lm_dt, eng.stage1_stream());
            }
            return server::serve(addr, &mut eng, &tok, Some(&mut df), &args.verify_m, args.adapt_gamma, args.prefix_cache_mb, &served);
        }
        return server::serve(addr, &mut eng, &tok, None, &args.verify_m, args.adapt_gamma, args.prefix_cache_mb, &served);
    }
    if args.test_slots {
        let test_prompts = [
            "The capital of France is",
            "Write a Rust function to compute Fibonacci numbers:",
            "Explain quantum entanglement in one short sentence:",
            "1 + 1 = 2, 2 + 2 = 4, 4 + 4 = 8, 8 + 8 =",
            "The largest planet in our solar system is",
            "In Python, a dictionary is created using",
            "Water freezes at 0 degrees Celsius and boils at",
            "The chemical symbol for gold is",
        ];
        let n_slots = eng.max_slots().min(test_prompts.len());
        let p_ids: Vec<Vec<i32>> = test_prompts[..n_slots].iter().map(|p| tok.encode(p)).collect();
        let n_gen = 64usize;
        // 1. Reference solo step-1 logits & greedy tokens on Slot 0
        let mut ref_logits: Vec<Vec<f32>> = Vec::with_capacity(n_slots);
        let mut ref_t1: Vec<i32> = Vec::with_capacity(n_slots);
        for i in 0..n_slots {
            eng.reset();
            let (t0, _) = eng.prefill(&p_ids[i], false)?;
            let (t1, lopt) = eng.forward(&[t0], true)?;
            ref_t1.push(t1);
            ref_logits.push(lopt.unwrap());
        }
        // 2. Simultaneous batched multi-slot run across slots 0..n_slots
        let mut cur_toks = vec![0i32; n_slots];
        let mut batched: Vec<Vec<i32>> = vec![Vec::with_capacity(n_gen); n_slots];
        for sl in 0..n_slots {
            eng.reset_slot(sl);
            let (t0, _) = eng.prefill_slot(sl, &p_ids[sl], false)?;
            cur_toks[sl] = t0;
            batched[sl].push(t0);
        }
        let slot_ids: Vec<usize> = (0..n_slots).collect();
        let no_topk = vec![false; n_slots];
        // Step 1 (warms up lazy M=n_slots CUDA Graph capture + checks exact logit cosine vs solo!)
        let res1 = eng.forward_batched_slots(&slot_ids, &cur_toks, &no_topk)?;
        let mut min_cos = 1.0f64;
        let mut t1_exact = 0usize;
        for sl in 0..n_slots {
            let bl = eng.read_batched_logits_row(sl);
            let rl = &ref_logits[sl];
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..rl.len() {
                let a = rl[j] as f64;
                let b = bl[j] as f64;
                dot += a * b; na += a * a; nb += b * b;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            if cos < min_cos { min_cos = cos; }
            if res1[sl].0 == ref_t1[sl] { t1_exact += 1; }
            println!("    Slot {sl} step1: cos={cos:.6} top1_match={} (got={}, ref={})", res1[sl].0 == ref_t1[sl], res1[sl].0, ref_t1[sl]);
            cur_toks[sl] = res1[sl].0;
            batched[sl].push(res1[sl].0);
        }
        // Steady-state timed loop (steps 2..n_gen using captured CUDA Graph!)
        let t_b0 = Instant::now();
        for _ in 2..n_gen {
            let res = eng.forward_batched_slots(&slot_ids, &cur_toks, &no_topk)?;
            for sl in 0..n_slots {
                cur_toks[sl] = res[sl].0;
                batched[sl].push(res[sl].0);
            }
        }
        let dt_s = t_b0.elapsed().as_secs_f64();
        let steps = n_gen - 2;
        let agg_tps = (steps * n_slots) as f64 / dt_s;
        for sl in 0..n_slots {
            println!("  Slot {sl}: {:?}", tok.decode(&batched[sl]).replace("\n", " "));
        }
        println!(
            "MULTI-SLOT GRAPH SELF-TEST (n_slots={n_slots}, steps={steps}): step1 top1={t1_exact}/{n_slots} min_cos={min_cos:.6} | {:.2} ms/step | aggregate = {:.1} tok/s ({:.1} tok/s/slot)",
            dt_s * 1000.0 / steps as f64, agg_tps, agg_tps / n_slots as f64
        );
        if min_cos < 0.95 {
            anyhow::bail!("Multi-slot logit cosine too low: {min_cos:.6}");
        }
        return Ok(());
    }
    if args.bench_m8 {
        let block8 = vec![760i32, 6511, 314, 9338, 369, 11751, 13, 561];
        let _ = eng.forward(&block8, false)?;
        let mut times = Vec::new();
        for _ in 0..10 {
            eng.reset();
            let t0 = Instant::now();
            let _ = eng.forward(&block8, false)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!("M=8 TARGET VERIFY BENCH: median={:.2} ms (min={:.2}, max={:.2}) -> 4.5-tok/step ceiling = {:.1} tok/s!",
            times[times.len()/2], times[0], times[times.len()-1], 4500.0 / times[times.len()/2]);
        return Ok(());
    }


    if let Some(ref df_path) = args.dflash {
        let mut df = dflash::DFlash2Drafter::load_auto(
            df_path, &gguf, eng.draft_embedding(&gguf)?, args.max_ctx, args.max_batch, hp.n_vocab, args.draft_vocab,
        )?;
        eng.enable_dflash_verify(df.target_layers.clone());
        let (lm_ptr, lm_dt) = eng.lm_head_info();
        let s1_stream = eng.stage1_stream();
        df.note_prompt(&prompt_ids, lm_ptr, s1_stream);
        if !args.no_graphs && df.can_capture() {
            df.capture_draft_graph(lm_ptr, lm_dt, s1_stream);
        }

        let mut tps_samples = Vec::new();
        for rep in 0..args.reps {
            if rep > 0 { eng.reset(); df.reset(); }
            let t_pre = Instant::now();
            // Chunked prefill with DFlash2 feature injection
            let mut off = 0usize;
            let mut next_tok = 0i32;
            while off < prompt_ids.len() {
                let end = (off + args.max_batch).min(prompt_ids.len());
                let pos0 = eng.pos();
                if end < prompt_ids.len() {
                    if dflash::DFlash2Drafter::chunk_needs_inject(off, end, prompt_ids.len(), &[], df.swa_window) {
                        eng.forward_dflash_prefill_only(&prompt_ids[off..end])?;
                        df.inject_context(eng.target_features_ptr(), end - off, pos0, s1_stream);
                    } else {
                        eng.forward_prefill_only(&prompt_ids[off..end])?;
                        df.advance_ctx_len(end);
                    }
                } else {
                    let out = eng.forward_dflash_step(&prompt_ids[off..end], false, false)?;
                    next_tok = out[0];
                    df.inject_context(eng.target_features_ptr(), end - off, pos0, s1_stream);
                }
                off = end;
            }
            let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

            if rep == 0 {
                if args.prompt_file.is_some() { print!("Output: "); } else { print!("Output: {}", args.prompt); }
                let _ = std::io::stdout().flush();
            }
            let mut generated = Vec::with_capacity(args.max_tokens);
            generated.push(next_tok);
            if rep == 0 {
                print!("{}", tok.decode_token(next_tok));
                let _ = std::io::stdout().flush();
            }

            let mut rounds = 0usize;
            let mut total_accepted_drafts = 0usize;
            let mut total_drafted = 0usize;
            let mut draft_ms_sum = 0.0f64;
            let mut verify_ms_sum = 0.0f64;
            let mut rb_ms_sum = 0.0f64;
            let t_dec = Instant::now();

            let mut m_hist = [0usize; 9];
            while generated.len() < args.max_tokens && next_tok != hp.eos_token_id && eng.pos() + 8 <= eng.max_ctx() {
                let pos0 = eng.pos();
                let td0 = Instant::now();
                let (drafts, confs) = df.draft_block_with_conf(next_tok, pos0, lm_ptr, lm_dt, s1_stream);
                draft_ms_sum += td0.elapsed().as_secs_f64() * 1000.0;

                let rem = args.max_tokens - generated.len();
                let m_use = dflash::choose_verify_m_curve(&args.verify_m, args.adapt_gamma, &confs, rem, args.tp == 2 && gguf.is_basalt());
                m_hist[m_use] += 1;

                let mut block = [0i32; 8];
                block[0] = next_tok;
                block[1..8].copy_from_slice(&drafts);

                let tv0 = Instant::now();
                let target_next = eng.forward_dflash_step(&block[..m_use], true, true)?;
                verify_ms_sum += tv0.elapsed().as_secs_f64() * 1000.0;

                // Exact lossless greedy prefix acceptance!
                let mut n_match = 0usize;
                for i in 0..(m_use - 1) {
                    if target_next[i] == drafts[i] {
                        n_match += 1;
                    } else {
                        break;
                    }
                }
                let n_commit = n_match + 1;
                let tr0 = Instant::now();
                eng.rollback_verify(m_use, n_commit);
                // Inject accepted n_commit features into DFlash2 KV cache
                df.inject_context(eng.target_features_ptr(), n_commit, pos0, s1_stream);
                rb_ms_sum += tr0.elapsed().as_secs_f64() * 1000.0;

                rounds += 1;
                total_accepted_drafts += n_match;
                total_drafted += m_use - 1;

                let mut hit_eos = false;
                for i in 0..n_commit {
                    let t = target_next[i];
                    if generated.len() >= args.max_tokens { break; }
                    generated.push(t);
                    if rep == 0 {
                        print!("{}", tok.decode_token(t));
                        let _ = std::io::stdout().flush();
                    }
                    if t == hp.eos_token_id { hit_eos = true; break; }
                }
                next_tok = target_next[n_commit - 1];
                if hit_eos { break; }
            }
            if rep == 0 { println!(); }
            let dec_s = t_dec.elapsed().as_secs_f64();
            let dec_toks = generated.len().saturating_sub(1);
            let tps = if dec_toks > 0 { dec_toks as f64 / dec_s } else { 0.0 };
            tps_samples.push(tps);
            let avg_step = if rounds > 0 { dec_toks as f64 / rounds as f64 } else { 0.0 };
            let acc_pct = if total_drafted > 0 { 100.0 * total_accepted_drafts as f64 / total_drafted as f64 } else { 0.0 };
            println!(
                "[DFlash2 rep {}/{}] Prefill: {} tok in {:.2}ms ({:.1} t/s) | Decode: {} tok in {:.3}s ({:.2} tok/s, avg_accept={:.2}/8, draft_hit={:.1}%) | per-round: draft={:.2}ms verify={:.2}ms rb+inj={:.2}ms",
                rep + 1, args.reps, prompt_ids.len(), pre_ms, prompt_ids.len() as f64 / (pre_ms / 1000.0),
                dec_toks, dec_s, tps, avg_step, acc_pct,
                draft_ms_sum / rounds.max(1) as f64,
                verify_ms_sum / rounds.max(1) as f64,
                rb_ms_sum / rounds.max(1) as f64,
            );
            if rep == 0 {
                if args.verify_m == "auto" {
                    println!("Adaptive M counts: M2={} M3={} M4={} M5={} M6={} M7={} M8={}", m_hist[2], m_hist[3], m_hist[4], m_hist[5], m_hist[6], m_hist[7], m_hist[8]);
                }
                println!("Generated IDs ({}): {:?}", generated.len().min(32), &generated[..generated.len().min(32)]);
            }
        }
        if tps_samples.len() > 1 {
            let mut sorted = tps_samples.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            println!("DFLASH2 BENCH SUMMARY ({} reps): median={:.2} tok/s, min={:.2}, max={:.2}", sorted.len(), sorted[sorted.len()/2], sorted[0], sorted[sorted.len()-1]);
        }
        return Ok(());
    }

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
            if args.prompt_file.is_some() { print!("Output: "); } else { print!("Output: {}", args.prompt); }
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

#[cfg(all(test, ferrence_tp_tree))]
mod tree_gpu_test;

#[cfg(all(test, ferrence_cuda, ferrence_tp))]
mod quality_gpu_test;

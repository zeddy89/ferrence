mod cache;
mod dflash;
mod engine;
mod ffi;
mod gguf;
#[cfg(feature = "hybrid_runtime")]
mod hybrid;
mod models;
mod ple;
mod server;
#[cfg(all(test, strix_halo))]
mod strix_quality;
#[cfg(all(test, strix_halo))]
mod strix_replay;
mod telemetry;
mod tokenizer;
mod tools;
mod vision;
mod weights;

use anyhow::Result;
use clap::Parser;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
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
    /// Multi-model JSON catalog config for dynamic switching in --serve mode (Basalt-style)
    #[arg(long)]
    models_config: Option<PathBuf>,
    /// Start --serve without auto-loading the default model until first request or /api/models/load
    #[arg(long)]
    no_autoload: bool,
    /// Benchmark batched M=8 verify forward pass latency
    #[arg(long)]
    bench_m8: bool,
    /// Teacher-forced graphed verify replay benchmark (deterministic, zero acceptance drift)
    #[arg(long)]
    bench_replay: bool,
    /// Context length to prefill before --bench-replay
    #[arg(long, default_value_t = 512)]
    replay_ctx: usize,
    /// Number of timed M=8 verify rounds in --bench-replay
    #[arg(long, default_value_t = 30)]
    replay_rounds: usize,
    /// Benchmark cold long-prompt prefill throughput across comma-separated lengths (e.g. --bench-prefill 4096,27000)
    #[arg(long)]
    bench_prefill: Option<String>,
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
    /// Hybrid mode: hot experts per layer on RTX 4080 (0 = auto-size from live free VRAM)
    #[arg(long, default_value_t = 0)]
    hot_experts: usize,
    /// Hybrid mode: path to per-layer expert hotness ranking profile file
    #[arg(long)]
    expert_profile: Option<PathBuf>,
    /// Hybrid mode: record expert routing histograms and dump hotness profile on exit
    #[arg(long)]
    dump_expert_profile: Option<PathBuf>,
    /// Hybrid mode (CLI): adaptively rebalance hot/cold experts between reps using live EMA routing counts
    #[arg(long, default_value_t = false)]
    adaptive_rebalance: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let n = unsafe { ffi::fc_device_count() };
    let backend = if cfg!(feature = "hip") { "HIP" } else { "CUDA" };
    let version = env!("CARGO_PKG_VERSION");
    println!("Ferrence v{version} — {n} {backend} device(s)");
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

    if let Some(ref addr) = args.serve {
        let defaults = models::ServerDefaults {
            max_ctx: args.max_ctx,
            max_batch: args.max_batch,
            kv_quant: args.kv_quant.clone(),
            verify_m: args.verify_m.clone(),
            adapt_gamma: args.adapt_gamma,
            prefix_cache_mb: args.prefix_cache_mb,
            draft_vocab: args.draft_vocab,
            hot_experts: args.hot_experts,
            split_layer: args.split_layer,
            reverse_stages: args.reverse_stages,
            use_graphs: !args.no_graphs,
            use_l2_persist: !args.no_l2_persist,
        };
        let registry = if let Some(ref cfg_path) = args.models_config {
            models::ModelRegistry::from_file(cfg_path, defaults)?
        } else {
            let mp = args.model.clone().expect("--model or --models-config is required for --serve");
            models::ModelRegistry::from_single_cli(
                mp,
                args.ple.clone(),
                args.dflash.clone(),
                args.expert_profile.clone(),
                &args.served_model_names,
                defaults,
            )
        };
        return server::serve_registry(addr, registry, !args.no_autoload);
    }

    let model_path = args.model.as_ref().expect("--model is required");
    let t0 = Instant::now();
    let gguf = Arc::new(gguf::GgufModel::open(model_path, args.ple.as_deref())?);
    let hp = gguf::Qwen4HParams::from_gguf(&gguf)?;
    let tok = tokenizer::BpeTokenizer::from_gguf(&gguf)?;
    println!(
        "Opened GGUF ({} shards, {} tensors) + tokenizer ({} vocab) in {:.1} ms",
        gguf.mmaps.len(), gguf.tensors.len(), tok.id_to_token.len(),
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

    let (split_layer, _reverse_stages) = if let Some(ref df_path) = args.dflash {
        if !args.reverse_stages && args.split_layer == 23 {
            let min_tap = gguf::GgufModel::open(df_path, None)
                .ok()
                .and_then(|dg| dg.kv.get("dflash.target_layers").and_then(|v| v.as_u32_vec().ok()))
                .and_then(|v| v.into_iter().min())
                .map(|x| x as usize)
                .unwrap_or(20);
            (min_tap, true) // Keep all DFlash2 tap layers + output.weight + DFlash2 on Stage 1!
        } else {
            (args.split_layer, args.reverse_stages)
        }
    } else if (args.bench_replay || args.bench_prefill.is_some()) && !args.reverse_stages && args.split_layer == 23 {
        (7, false) // Default Qwen4 min tap layer so PLE stays on Stage 0 and taps on Stage 1
    } else {
        (args.split_layer, args.reverse_stages)
    };
    let kv_q8 = match args.kv_quant.as_str() {
        "q8" | "q8_0" => true,
        "f16" | "fp16" => false,
        other => anyhow::bail!("Unsupported --kv-quant {other} (expected f16 or q8)"),
    };
    #[cfg(feature = "hybrid_runtime")]
    let mut eng = engine::Qwen4Engine::new_hybrid(
        Arc::clone(&gguf), hp.clone(), split_layer, args.max_ctx, args.max_batch,
        !args.no_l2_persist, kv_q8, args.hot_experts,
        args.expert_profile.as_deref(), true,
    )?;
    #[cfg(not(feature = "hybrid_runtime"))]
    let mut eng = engine::Qwen4Engine::new(Arc::clone(&gguf), hp.clone(), split_layer, args.max_ctx, args.max_batch, !args.no_graphs, !args.no_l2_persist, _reverse_stages, kv_q8)?;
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
        #[cfg(feature = "hybrid_runtime")]
        if let Some(ref br) = eng.hybrid { br.print_stats("bench-m8"); }
        return Ok(());
    }
    if args.bench_replay {
        let tap_layers = vec![7usize, 15, 23, 31, 39].into_iter().filter(|&l| l < hp.n_layer).collect();
        eng.enable_dflash_verify(tap_layers);
        // Use a realistic natural-language + Rust/Python technical corpus (or custom --prompt)
        // so expert routing hit rates match real LLM workloads instead of synthetic IDs.
        let corpus_text = if args.prompt != "The capital of France is" && args.prompt.len() >= 64 {
            args.prompt.clone()
        } else {
            concat!(
                "In modern mixture-of-experts transformer inference, autoregressive decoding is primarily bounded by memory bandwidth ",
                "because each forward pass must stream active expert weights and dense spine projections across DRAM or HBM. ",
                "When running hybrid dual-GPU execution across a discrete GPU and a unified-memory APU, hot experts reside in high-bandwidth VRAM ",
                "while cold experts execute concurrently on the secondary device over zero-copy PCIe or Thunderbolt buffers. ",
                "fn binary_search<T: Ord>(slice: &[T], target: &T) -> Option<usize> { let (mut lo, mut hi) = (0usize, slice.len()); ",
                "while lo < hi { let mid = lo + (hi - lo) / 2; match slice[mid].cmp(target) { std::cmp::Ordering::Equal => return Some(mid), ",
                "std::cmp::Ordering::Less => lo = mid + 1, std::cmp::Ordering::Greater => hi = mid } } None } ",
                "class LruCache: def __init__(self, capacity: int): self.cap = capacity; self.data = {}; self.order = [] ",
                "def get(self, key): return self.data.get(key, -1) ",
                "Speculative decoding with DFlash2 drafts up to seven candidate tokens in parallel and verifies all eight positions in one batched pass, ",
                "amortizing spine bandwidth and host-device synchronization across multiple accepted tokens per round. ",
                "To achieve optimal throughput on heterogeneous systems, the hot-expert placement should match the empirical routing distribution ",
                "so that both devices finish their respective expert projections at nearly the same wall-clock time without idle bubbles.
"
            ).to_string()
        };
        let real_stream = tok.encode(&corpus_text);
        let stream_toks = if real_stream.len() >= 32 {
            real_stream
        } else {
            vec![760i32, 6511, 314, 9338, 369, 11751, 13, 561, 1492, 220, 17, 15, 3847, 821, 510, 2941]
        };
        let mut ctx_toks = Vec::with_capacity(args.replay_ctx);
        for i in 0..args.replay_ctx {
            ctx_toks.push(stream_toks[i % stream_toks.len()]);
        }
        let mut off = 0usize;
        while off < ctx_toks.len() {
            let end = (off + args.max_batch).min(ctx_toks.len());
            eng.forward_dflash_prefill_only(&ctx_toks[off..end])?;
            off = end;
        }
        let mut vf_ms = Vec::with_capacity(args.replay_rounds);
        let mut rb_ms = Vec::with_capacity(args.replay_rounds);
        // 4 warmup rounds (captures graphs & warms clocks), then reset hybrid stats for clean M=8 numbers
        for r in 0..(args.replay_rounds + 4) {
            if r == 4 {
                #[cfg(feature = "hybrid_runtime")]
                if let Some(ref br) = eng.hybrid { br.reset_stats(); }
            }
            let mut blk = [0i32; 8];
            for j in 0..8 {
                blk[j] = stream_toks[(r * 4 + j) % stream_toks.len()];
            }
            let t0 = Instant::now();
            let _ = eng.forward_dflash_step(&blk, true, true)?;
            let v_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let tr0 = Instant::now();
            eng.rollback_verify(8, 4);
            let r_ms = tr0.elapsed().as_secs_f64() * 1000.0;
            if r >= 4 {
                vf_ms.push(v_ms);
                rb_ms.push(r_ms);
            }
        }
        vf_ms.sort_by(|a, b| a.total_cmp(b));
        rb_ms.sort_by(|a, b| a.total_cmp(b));
        let v_med = vf_ms[vf_ms.len() / 2];
        let v_p90 = vf_ms[(vf_ms.len() * 9) / 10];
        let r_med = rb_ms[rb_ms.len() / 2];
        println!(
            "REPLAY M=8 (ctx={}, rounds={}, graphs={}): verify median={:.2} ms (min={:.2}, p90={:.2}) | rollback={:.2} ms | total={:.2} ms -> 4.0-tok={:.1} tok/s, 4.5-tok={:.1} tok/s",
            args.replay_ctx, args.replay_rounds, !args.no_graphs,
            v_med, vf_ms[0], v_p90, r_med, v_med + r_med,
            4000.0 / (v_med + r_med), 4500.0 / (v_med + r_med)
        );
        #[cfg(feature = "hybrid_runtime")]
        if let Some(ref br) = eng.hybrid { br.print_stats("bench-replay-m8"); }
        // Optional skip-sweep knob for crisp single-M profiling (e.g. rocprofv3)
        if std::env::var("FERRENCE_REPLAY_M8_ONLY").map_or(false, |v| v == "1") {
            return Ok(());
        }
        // Also measure graphed T(M) for M=2..8 at this context
        let mut tm = Vec::new();
        for m_try in 2..=8usize {
            let mut ts = Vec::new();
            for r in 0..8 {
                let mut blk = [0i32; 8];
                for j in 0..m_try { blk[j] = stream_toks[(r * 4 + j) % stream_toks.len()]; }
                let t0 = Instant::now();
                let _ = eng.forward_dflash_step(&blk[..m_try], true, true)?;
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                eng.rollback_verify(m_try, 1);
                if r >= 2 { ts.push(dt); }
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            tm.push(format!("M{}={:.2}", m_try, ts[ts.len() / 2]));
        }
        if eng.can_verify_m16() {
            let mut ts16 = Vec::new();
            for r in 0..8 {
                let mut blk16 = [0i32; 16];
                for j in 0..16 { blk16[j] = stream_toks[(r * 4 + j) % stream_toks.len()]; }
                let t0 = Instant::now();
                let _ = eng.forward_dflash_step(&blk16, true, true)?;
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                eng.rollback_verify(16, 1);
                if r >= 2 { ts16.push(dt); }
            }
            ts16.sort_by(|a, b| a.total_cmp(b));
            tm.push(format!("M16={:.2}", ts16[ts16.len() / 2]));
        }
        println!("REPLAY T(M) ms: {}", tm.join("  "));
        return Ok(());
    }
    if let Some(ref lens_str) = args.bench_prefill {
        let seed_toks = [760i32, 6511, 314, 9338, 369, 11751, 13, 561, 1492, 220, 17, 15, 3847, 821, 510, 2941];
        // Warmup 1 chunk so scratch / clocks are warm
        let warm: Vec<i32> = (0..args.max_batch.min(256)).map(|i| seed_toks[i % seed_toks.len()]).collect();
        let _ = eng.prefill(&warm, false)?;
        for part in lens_str.split(',') {
            let plen: usize = part.trim().parse().unwrap_or(0);
            if plen == 0 || plen >= args.max_ctx { continue; }
            let mut toks = Vec::with_capacity(plen);
            for i in 0..plen {
                toks.push(seed_toks[i % seed_toks.len()] + ((i / seed_toks.len()) % 11) as i32);
            }
            let mut times_ms = Vec::new();
            for _ in 0..3 {
                eng.reset();
                let t0 = Instant::now();
                let _ = eng.prefill(&toks, false)?;
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times_ms.sort_by(|a, b| a.total_cmp(b));
            let med_ms = times_ms[times_ms.len() / 2];
            println!(
                "PREFILL BENCH (len={}, max_batch={}, kv={}): median={:.1} ms ({:.0} tok/s) | min={:.1} ms ({:.0} tok/s)",
                plen, args.max_batch, args.kv_quant,
                med_ms, (plen as f64) * 1000.0 / med_ms,
                times_ms[0], (plen as f64) * 1000.0 / times_ms[0]
            );
        }
        return Ok(());
    }

    // Allow a full prompt for --dump-logits. Keep generation in bounds
    // with or without a draft model.
    #[cfg(strix_halo)]
    let args = {
        anyhow::ensure!(!prompt_ids.is_empty(), "empty prompt");
        anyhow::ensure!(prompt_ids.len() <= eng.max_ctx, "prompt exceeds the context");
        Args {
            max_tokens: args.max_tokens.min(eng.max_ctx - prompt_ids.len()),
            ..args
        }
    };

    if let Some(ref df_path) = args.dflash {
        let shared_emb = if eng.weights.stage0_dev == eng.weights.stage1_dev { Some((eng.weights.tok_embd.ptr(), eng.weights.tok_embd.dtype)) } else { None };
        let mut df = dflash::DFlash2Drafter::load(
            df_path, &gguf, eng.weights.stage1_dev, args.max_ctx, args.max_batch, hp.n_vocab, args.draft_vocab, shared_emb,
        )?;
        eng.enable_dflash_verify(df.target_layers.clone());
        let (lm_ptr, lm_dt) = eng.lm_head_info();
        let s1_stream = eng.stage1_stream();
        if !args.no_graphs {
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
                if !df.needs_prefill_taps(prompt_ids.len() - end) {
                    eng.forward_prefill_only(&prompt_ids[off..end])?;
                    off = end;
                    continue;
                }
                let pos0 = eng.pos;
                if end < prompt_ids.len() {
                    eng.forward_dflash_prefill_only(&prompt_ids[off..end])?;
                } else {
                    let out = eng.forward_dflash_step(&prompt_ids[off..end], false, false)?;
                    next_tok = out[0];
                }
                df.inject_context(eng.target_features_ptr(), end - off, pos0, s1_stream);
                off = end;
            }
            let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

            if rep == 0 {
                if args.prompt_file.is_some() { print!("Output: "); } else { print!("Output: {}", args.prompt); }
                let _ = std::io::stdout().flush();
            }
            let mut generated = Vec::with_capacity(args.max_tokens);
            let mut utf8_dec = tokenizer::Utf8StreamDecoder::new();
            if !cfg!(strix_halo) || args.max_tokens > 0 {
                generated.push(next_tok);
                if rep == 0 {
                    print!("{}", utf8_dec.push_token(&tok, next_tok));
                    let _ = std::io::stdout().flush();
                }
            }

            let mut rounds = 0usize;
            let mut total_accepted_drafts = 0usize;
            let mut total_drafted = 0usize;
            let mut draft_ms_sum = 0.0f64;
            let mut verify_ms_sum = 0.0f64;
            let mut rb_ms_sum = 0.0f64;
            let t_dec = Instant::now();

            let mut m_hist = [0usize; 9];
            while generated.len() < args.max_tokens && next_tok != hp.eos_token_id
                && eng.pos + dflash::SINGLE_VERIFY_ROOM <= eng.max_ctx
            {
                let pos0 = eng.pos;
                let td0 = Instant::now();
                let (drafts, confs) = df.draft_block_with_conf(next_tok, pos0, lm_ptr, lm_dt, s1_stream);
                draft_ms_sum += td0.elapsed().as_secs_f64() * 1000.0;

                let rem = args.max_tokens - generated.len();
                let m_use = dflash::choose_verify_m(&args.verify_m, args.adapt_gamma, &confs, rem);
                let m_use = m_use.min(eng.max_ctx - pos0);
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
                let n_commit = dflash::committed_prefix(
                    &target_next[..=n_match], rem, &[hp.eos_token_id],
                );
                let tr0 = Instant::now();
                eng.rollback_verify(m_use, n_commit);
                // Inject accepted n_commit features into DFlash2 KV cache
                df.inject_context(eng.target_features_ptr(), n_commit, pos0, s1_stream);
                rb_ms_sum += tr0.elapsed().as_secs_f64() * 1000.0;

                rounds += 1;
                total_accepted_drafts += n_commit - 1;
                total_drafted += m_use - 1;

                let mut hit_eos = false;
                for i in 0..n_commit {
                    let t = target_next[i];
                    if generated.len() >= args.max_tokens { break; }
                    generated.push(t);
                    if rep == 0 {
                        print!("{}", utf8_dec.push_token(&tok, t));
                        let _ = std::io::stdout().flush();
                    }
                    if t == hp.eos_token_id { hit_eos = true; break; }
                }
                next_tok = target_next[n_commit - 1];
                if hit_eos { break; }
            }
            if rep == 0 {
                print!("{}", utf8_dec.finish());
                println!();
            }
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
            #[cfg(feature = "hybrid_runtime")]
            if args.adaptive_rebalance && rep + 1 < args.reps {
                let (swaps, rms) = eng.rebalance_hybrid_experts(32);
                if rep == 0 {
                    if let Some(ref br) = eng.hybrid { br.print_stats("dflash2_cold_rep0"); br.reset_stats(); }
                }
                println!("[Hybrid] Adaptive rebalance after rep {}: swapped {} experts in {:.1} ms", rep + 1, swaps, rms);
            }
        }
        if tps_samples.len() > 1 {
            let mut sorted = tps_samples.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            println!("DFLASH2 BENCH SUMMARY ({} reps): median={:.2} tok/s, min={:.2}, max={:.2}", sorted.len(), sorted[sorted.len()/2], sorted[0], sorted[sorted.len()-1]);
        }
        #[cfg(feature = "hybrid_runtime")]
        {
            if let Some(ref br) = eng.hybrid { br.print_stats("dflash2"); }
            if let Some(ref dp) = args.dump_expert_profile {
                hybrid::dump_expert_profile(&eng.weights.layers, eng.weights.stage0_dev, dp)?;
            }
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
        let mut utf8_dec = tokenizer::Utf8StreamDecoder::new();
        let t_dec = Instant::now();
        for step in 0..args.max_tokens {
            generated.push(next_tok);
            if rep == 0 {
                print!("{}", utf8_dec.push_token(&tok, next_tok));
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
        if rep == 0 {
            print!("{}", utf8_dec.finish());
            println!();
        }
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
        #[cfg(feature = "hybrid_runtime")]
        if args.adaptive_rebalance && rep + 1 < args.reps {
            let (swaps, rms) = eng.rebalance_hybrid_experts(32);
            if rep == 0 {
                if let Some(ref br) = eng.hybrid { br.print_stats("decode_cold_rep0"); br.reset_stats(); }
            }
            println!("[Hybrid] Adaptive rebalance after rep {}: swapped {} experts in {:.1} ms", rep + 1, swaps, rms);
        }
    }
    if tps_samples.len() > 1 {
        let mut sorted = tps_samples.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = sorted[sorted.len() / 2];
        println!("BENCH SUMMARY ({} reps): median={:.2} tok/s, min={:.2}, max={:.2}", sorted.len(), med, sorted[0], sorted[sorted.len()-1]);
    }
    #[cfg(feature = "hybrid_runtime")]
    {
        if let Some(ref br) = eng.hybrid { br.print_stats("decode"); }
        if let Some(ref dp) = args.dump_expert_profile {
            hybrid::dump_expert_profile(&eng.weights.layers, eng.weights.stage0_dev, dp)?;
        }
    }
    Ok(())
}

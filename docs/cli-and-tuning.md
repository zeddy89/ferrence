# CLI Flags, Environment Variables & Performance Tuning

---

## 1. CLI Flags Reference

### Server & model loading
| Flag | Default | Description |
|---|---|---|
| `--serve <ADDR:PORT>` | *(CLI mode)* | Start OpenAI-compatible HTTP/SSE server and web dashboard (e.g. `0.0.0.0:8080`) |
| `--models-config <PATH>` | *(none)* | Multi-model JSON catalog for dynamic model switching in `--serve` mode |
| `--no-autoload` | `false` | Don't load `default_model` on startup; wait for first request or `/api/models/load` |
| `--model <PATH>` | *(none)* | Single-model mode: path to shard 1 GGUF (auto-discovers sibling shards) |
| `--served-model-name <NAME>` | `qwen4-35b-a3b` | Model ID reported by `GET /v1/models` in single-model mode (repeatable) |
| `--dflash <PATH>` | *(none)* | Path to DFlash2 draft GGUF for block-diffusion speculative decoding |
| `--draft-vocab <N>` | `0` | Lossless DFlash2 draft vocab shortlist (`98304` for Qwen4-35B, `65536` for 177B, `0` = full 248K) |
| `--ple <PATH>` | *(none)* | Optional separate PLE Engram GGUF |

### Context, KV cache & speculative decoding
| Flag | Default | Description |
|---|---|---|
| `--max-ctx <N>` | `2048` | Max context length allocated in KV cache (e.g. `131072` or `262144`) |
| `--kv-quant <f16\|q8>` | `f16` | KV cache format: **`q8`** (`272 B/row`) halves KV VRAM and doubles long-context attention bandwidth |
| `--max-batch <N>` | `256` | Prefill chunk size (`256` recommended for hybrid, `512` for pure HIP) |
| `--prefix-cache-mb <N>` | `2048` | Host RAM budget in MiB for the 3-tier prefix cache (`16384` recommended on 128 GB systems; `0` disables) |
| `--verify-m <auto\|2..8>` | `auto` | DFlash2 verification block size (`auto` uses live per-model EMA timings + confidence gating) |
| `--adapt-gamma <F32>` | `1.15` | Confidence exponent for `--verify-m auto` (`1.30` recommended in hybrid mode) |

### Multi-GPU & Hybrid mode
| Flag | Default | Description |
|---|---|---|
| `--split-layer <N>` | `23` | Dual-CUDA pipeline split layer between GPU 0 and GPU 1 |
| `--reverse-stages` | `false` | Swap Stage 0 / Stage 1 GPU assignment in dual-CUDA mode |
| `--hot-experts <N>` | `0` | Hybrid mode: hot experts per layer on NVIDIA GPU (`0` = auto-size from live free VRAM) |
| `--expert-profile <PATH>` | *(none)* | Hybrid mode: initial per-layer expert hotness ranking file |
| `--dump-expert-profile <PATH>` | *(none)* | Hybrid mode (CLI): save recorded routing hotness rankings on exit |
| `--adaptive-rebalance` | `false` | Hybrid mode (CLI): rebalance hot/cold experts between `--reps` |

### Benchmarking & diagnostics
| Flag | Default | Description |
|---|---|---|
| `--probe` | `false` | Print detected GPUs, SM counts, free VRAM, and L2 sizes, then exit |
| `--inspect` | `false` | Inspect GGUF tensors and tokenizer without allocating GPU memory |
| `--prompt <TEXT>` / `--prompt-file <PATH>` | `"The capital of France is"` | CLI benchmark prompt |
| `--max-tokens <N>` | `32` | Tokens to generate in CLI mode |
| `--reps <N>` | `1` | Benchmark repetitions in CLI mode (reports median tok/s) |
| `--no-graphs` / `--no-l2-persist` | `false` | Ablation flags to disable CUDA Graphs or L2 persistence |

---

## 2. Runtime Environment Variables

| Variable | Default | Description |
|---|---|---|
| `FERRENCE_VISION_BIN` | `/opt/ferrence/bin/ferrence-vision` | Path to the compiled `ferrence-vision` helper binary |
| `FERRENCE_NO_QSA=1` | `0` | Disable Qwen4 Native Sparse Attention (fallback to dense FlashAttention) |
| `FERRENCE_NO_REBALANCE=1` | `0` | Freeze hybrid hot/cold expert placement (useful for clean A/B benchmarks) |
| `FERRENCE_NO_C2_BATCH=1` | `0` | Disable opportunistic C2 continuous 2-slot batching |
| `FERRENCE_STATIC_TMS=1` | `0` | Use static verify timing table instead of live EMA calibration |
| `FERRENCE_HYB_TOKE_VRAM=1` | `0` | Keep `token_embd.weight` in NVIDIA VRAM instead of host-mapped zero-copy RAM |
| `FERRENCE_RX_ZC=1` | `0` | Use zero-copy RX reads instead of coalesced DMA burst for cold MoE results (DMA is usually faster) |

---

## 3. Practical Tuning Tips

1. **Context length vs. decode speed (Hybrid 16 GB VRAM):**
   - On `Qwen4-35B-A3B`, `262K` Q8 KV + QSA uses ~3.0 GiB of NVIDIA VRAM.
   - If your workflow fits in **`131072` (128K)**, cutting `--max-ctx` in half frees ~1.5 GiB of VRAM — automatically adding **+12 to +20 more hot experts per layer** on the NVIDIA GPU and noticeably speeding up every decode round.
2. **Always use `--kv-quant q8` for contexts > 32K:**
   - Halves KV VRAM/RAM footprint and doubles attention bandwidth with virtually no quality loss.
3. **Choose the right quant for your goal:**
   - **`UD-Q4_K_XL`** (~33.8 GiB): fits `~102/256` hot experts on a 16 GB GPU (`~188–282 tok/s` greedy, `~120–145 tok/s` at 50K ctx `T=1.0`).
   - **`Q8_0`** (~55.3 GiB): near-lossless quality, fits `~64/256` hot experts (`~160–203 tok/s` greedy).
4. **Keep `--verify-m auto --adapt-gamma 1.30` in hybrid mode:**
   - Unique cold experts scale with verify batch size `M`; adaptive gating avoids wasting Strix Halo bandwidth on low-confidence draft tokens.

---

## 4. Running Tests & Benchmarks

```bash
# Run Rust + GPU unit tests (HIP backend)
CARGO_TARGET_DIR=target-hip cargo test --no-default-features --features hip

# Run Rust unit tests (Hybrid backend)
CARGO_TARGET_DIR=target-hybrid cargo test --no-default-features --features hybrid

# Run 3-prompt A/B server benchmark (code / sys / math)
python3 scripts/bench_hybrid_ab.py \
  --base http://127.0.0.1:8080 \
  --model qwen4-35b-a3b \
  --tag my_run
```

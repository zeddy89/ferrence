# CLI Flags, Tuning, Prefix Cache & Vision

This page covers the root crate. For the standalone CUDA TP2 runtime, see [NVFP4 launch settings and diagnostic switches](../tp2/README.md#diagnostics), including `FERRENCE_COPY_MIN_MATCH`, `FERRENCE_NO_PF_PIPELINE` and `FERRENCE_NO_ROLLBACK_GRAPHS`.

---

## 1. CLI Flags Reference

### Server & model loading
| Flag | Default | Description |
|---|---|---|
| `--serve <ADDR:PORT>` | *(CLI mode)* | Start OpenAI-compatible HTTP/SSE server and web dashboard (e.g. `0.0.0.0:8080`) |
| `--models-config <PATH>` | *(none)* | Multi-model JSON catalog for live model hot-swapping |
| `--no-autoload` | `false` | Don't load `default_model` on startup; wait for first request or `/api/models/load` |
| `--model <PATH>` | *(none)* | Single-model mode: path to shard 1 GGUF (auto-discovers sibling shards) |
| `--served-model-name <NAME>` | `qwen4-35b-a3b` | Model ID reported by `GET /v1/models` in single-model mode (repeatable) |
| `--dflash <PATH>` | *(none)* | Path to DFlash2 draft GGUF for speculative decoding. The gfx1151 selector uses eight rows, top-k 16 and rank 256. Use a matching feature projection, a batch of at least eight and either the full vocabulary or a shortlist of at least 16. |
| `--draft-vocab <N>` | `0` | Lossless DFlash2 draft vocab shortlist (`98304` for 35B, `65536` for 177B, `0` = full 248K) |
| `--ple <PATH>` | *(none)* | Optional separate PLE Engram GGUF |

### Context, KV cache & speculative decoding
| Flag | Default | Description |
|---|---|---|
| `--max-ctx <N>` | `2048` | Max context length (e.g. `262144`, or `1048576` with automatic tiered VRAM + zero-copy host-RAM KV spill past 256K) |
| `--kv-quant <f16\|q8>` | `f16` | **`q8`** (`272 B/row`) halves KV VRAM and doubles long-context attention bandwidth |
| `--max-batch <N>` | `256` | Prefill chunk size (`256` recommended for hybrid, `512` for pure HIP) |
| `--prefix-cache-mb <N>` | `2048` | Host RAM budget in MiB for the 3-tier prefix cache (`16384` on 128 GB hosts; `0` disables) |
| `--verify-m <auto\|2..8>` | `auto` | DFlash2 verification block size (`auto` uses live EMA timings + confidence gating) |
| `--adapt-gamma <F32>` | `1.15` | Confidence exponent for `--verify-m auto` (`1.30` recommended in hybrid mode) |

### Multi-GPU, hybrid & diagnostics
| Flag | Default | Description |
|---|---|---|
| `--split-layer <N>` / `--reverse-stages` | `23` / `false` | Dual-CUDA pipeline split layer and stage ordering |
| `--hot-experts <N>` | `0` | Hybrid mode: hot experts/layer on hot GPU (`0` = auto-size from live free VRAM) |
| `--expert-profile <PATH>` | *(none)* | Hybrid mode: initial per-layer expert hotness profile |
| `--dump-expert-profile <PATH>` | *(none)* | Hybrid CLI: save recorded routing hotness rankings on exit |
| `--adaptive-rebalance` | `false` | Hybrid CLI: rebalance hot/cold experts between `--reps` |
| `--probe` / `--inspect` | `false` | Print detected GPUs or inspect GGUF tensors/tokenizer and exit |
| `--prompt <TEXT>` / `--prompt-file <PATH>` / `--max-tokens <N>` / `--reps <N>` / `--bench-m8` | — | CLI generation and `M=8` verify benchmarking |
| `--no-graphs` / `--no-l2-persist` | `false` | Ablation flags to disable GPU Graphs or L2 persistence |

---

## 2. Runtime Environment Variables

| Variable | Default | Description |
|---|---|---|
| `FERRENCE_HOT_GPU` / `FERRENCE_COLD_GPU` | *auto* | Override automatic discrete=hot / integrated=cold GPU indices in hybrid modes |
| `FERRENCE_VISION_BIN` | `/opt/ferrence/bin/ferrence-vision` | Path to compiled `ferrence-vision` helper binary |
| `FERRENCE_NO_QSA=1` | `0` | Disable Qwen4 Native Sparse Attention (fallback to dense FlashAttention) |
| `FERRENCE_NO_REBALANCE=1` | `0` | Freeze hybrid hot/cold expert placement (useful for clean A/B benchmarks) |
| `FERRENCE_NO_C2_BATCH=1` | `0` | Disable opportunistic C2 continuous 2-slot batching |
| `FERRENCE_STATIC_TMS=1` | `0` | Use static verify timing table instead of live EMA calibration |
| `FERRENCE_HYB_TOKE_VRAM=1` | `0` | Force `token_embd.weight` into hot GPU VRAM even in overflow hybrid mode |
| `FERRENCE_RX_ZC=1` | `0` | Use zero-copy RX reads instead of coalesced DMA burst for cold MoE results |
| `FERRENCE_WMMA_M` | `2` (`gfx12*`) / `16` (`gfx11*`) | Minimum `M` threshold for native small-M INT8 WMMA Q8_0 dense GEMM (`99` disables) |
| `FERRENCE_PREFETCH_PLE=1` | `0` | On native Linux gfx1151, read the mapped per-layer embedding table during model load. The OS may reclaim these pages. Allow room for the table in addition to weights and KV. This can increase startup time and reduce disk stalls on early requests. |
| `FERRENCE_NO_BATCHED_RECOVERY=1` | `0` | Fall back to per-layer speculative rollback on native gfx1151. Useful for numerical comparisons. |
| `FERRENCE_COPY_M16=1` | `0` | Opt into 16-row copy verification with automatic sizing. On native gfx1151 this needs QSA, a previous fully accepted copy, a match of at least 12 tokens and 15 more prompt tokens. Keep it off for general chat. |
| `FERRENCE_NO_COPY_DRAFT=1` | `0` | Disable lossless suffix/copy drafter before DFlash2 |
| `FERRENCE_NO_ASYNC_DRAFT=1` | `0` | Disable overlapping GPU DFlash2 draft launch with SSE emission |
| `FERRENCE_KV_VRAM_CTX` | `262144` | Tier-0 VRAM KV cap before spilling positions `vram_ctx..max_ctx` to zero-copy host RAM (`0` = keep all KV in VRAM) |

---

## 3. Tuning Tips & Running Tests

- **Tiered 1M context (`--max-ctx 1048576 --kv-quant q8`):** Keeps positions `0..262,144` (`2.66 GiB`) + the full 1M QSA indexer (`640 MiB`) in GPU VRAM and spills `262,144..1,048,576` (`7.97 GiB`) into zero-copy mapped host RAM — zero slowdown under 256K, Static GPU Graphs stay enabled, and `UD-Q4_K_XL` / `UD-Q5_K_M` remain 256/256 All-Hot on 32 GB GPUs (C2 caps at `vram_ctx / 2 = 128K/slot`).
- **Context vs. hot experts (16–20 GB hot GPU):** `262K` Q8 KV + QSA uses ~3.0 GiB VRAM; dropping to `--max-ctx 131072` frees ~1.5 GiB for ~20 extra hot experts/layer.
- **Always use `--kv-quant q8`:** Halves KV VRAM and doubles long-context attention throughput with negligible quality impact.
- **Keep `--verify-m auto --adapt-gamma 1.30` in hybrid overflow mode:** Avoids wasting cold-GPU bandwidth on low-confidence draft tokens.

```bash
# Run unit & GPU E2E tests (pick your backend)
CARGO_TARGET_DIR=target-hip cargo test --release --no-default-features --features hip -- --test-threads=1
CARGO_TARGET_DIR=target-hip-hybrid cargo test --release --no-default-features --features hip-hybrid -- --test-threads=1
CARGO_TARGET_DIR=target-hybrid cargo test --release --no-default-features --features hybrid -- --test-threads=1
```

---

## 4. 3-Tier Multimodal Prefix Caching

Ferrence caches the full Qwen4 state (`FullAttn KV`, `QSA` indexer/rings, `GDN` SSM & conv states, `PLE` history, `3D M-RoPE rope_delta`, `has_multimodal`, and `DFlash2 KV`) in a host-RAM LRU (`--prefix-cache-mb`):

| Tier | Label | Restore Time | When It Triggers |
|---|---|---:|---|
| **Tier 0** | `live` | **`0.0 ms`** | Live GPU state is already an exact prefix of the incoming prompt |
| **Tier 1 (Fast)** | `ckpt-fast` | **`~4–15 ms`** | Prompt matches a saved turn-boundary checkpoint whose KV is still live — restores only ~63 MiB of recurrent state |
| **Tier 1 (Full)** | `ckpt-full` | **`~5–150 ms`** | Restores both recurrent state and KV from host RAM after another session evicted live KV |
| **Miss** | `cold` | `0.0 ms` | No matching prefix |

- Checkpoints automatically snapshot at `<|im_end|>\n` boundaries (after system+tools and before `<|im_start|>assistant`), so coding agents that strip prior `<think>` blocks still hit `ckpt-fast`.
- **Multimodal safety:** Text keys use bit 63 = `0`; image token keys use SplitMix64 hashes of `(byte_len, fnv1a_128(image_bytes), tok_idx)` with bit 63 = `1`, so identical-dimension images never collide and checkpoints never split mid-image.

---

## 5. Vision Encoder (`ferrence-vision`)

To avoid stealing hot-GPU VRAM, image encoding runs in a persistent out-of-process helper (`ferrence-vision`) on AMD ROCm / CPU via `llama.cpp`'s `libmtmd.so` (0 MiB hot-GPU VRAM, 32-image embedding LRU, configured via `"mmproj"` in `models.json`):

```bash
LLAMA_DIR=/opt/llm/llama.cpp
mkdir -p bin
g++ -O3 -std=c++17 vision/ferrence_vision.cpp \
  -I"${LLAMA_DIR}/include" -I"${LLAMA_DIR}/ggml/include" -I"${LLAMA_DIR}/tools/mtmd" \
  -L"${LLAMA_DIR}/build/bin" -Wl,-rpath,"${LLAMA_DIR}/build/bin" \
  -lmtmd -lllama -lggml -lggml-base \
  -o bin/ferrence-vision
```

# Ferrence

A zero-Python **Rust + CUDA / ROCm HIP** inference engine built from scratch for **Qwen4 (`qwen4exp`)** Mixture-of-Experts models (`Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` 177B).

Ferrence compiles to a single native binary with an OpenAI-compatible HTTP/SSE server, a built-in live telemetry dashboard, native **DFlash2** block-diffusion speculative decoding, **QSA** (Qwen4 native sparse attention) up to **256K context**, **multimodal vision (3D IMRoPE)**, and **3-tier prefix caching** for both text and images.

---

## Supported Backends

Ferrence builds for three hardware topologies from the same codebase via Cargo features:

| Backend | Cargo Feature | Hardware Target | Best For |
|---|---|---|---|
| **CUDA** *(default)* | `--features cuda` | 1–2 NVIDIA GPUs (`sm_89` Ada, `sm_120` Blackwell) | Peak speed when the model fits in NVIDIA VRAM |
| **HIP (ROCm)** | `--no-default-features --features hip` | AMD unified-memory APUs (e.g. Strix Halo Radeon 8060S `gfx1151`, 128 GB RAM) | Running large models (35B Q8/BF16, 177B Q4) with no discrete GPU |
| **Hybrid CUDA + HIP** | `--no-default-features --features hybrid` | 16 GB NVIDIA GPU (PCIe or Thunderbolt 5 eGPU) + AMD Strix Halo APU | **Best of both worlds:** hot experts + dense spine + KV + DFlash2 on NVIDIA GDDR7/6X, cold experts on Strix Halo unified RAM |

---

## Key Features

- **Native DFlash2 Speculative Decoding:** 5-layer parallel block-diffusion drafter (`B=8`) with confidence-gated adaptive verification (`--verify-m auto`) and lossless vocabulary shortlists (`--draft-vocab`).
- **Dual-Vendor Hybrid MoE Engine:** Automatically packs the hottest experts per layer into NVIDIA VRAM while streaming cold experts on AMD Strix Halo over a zero-copy shared ring buffer — with automatic idle-time **adaptive expert rebalancing**.
- **256K Context with QSA + Q8_0 KV Cache:** Native Qwen4 sparse attention indexer (`top_k=2048`) and `--kv-quant q8` (`272 B/row`, half the VRAM/RAM of F16 KV).
- **3-Tier Multimodal Prefix Caching (`live`, `ckpt-fast`, `ckpt-full`):** Caches KV, GDN recurrent states, PLE n-gram history, 3D M-RoPE `rope_delta`, and DFlash2 KV across multi-turn chats — **including conversations with images**, using disjoint 64-bit token/image cache keys.
- **Vision (3D IMRoPE):** Persistent out-of-process vision encoder (`ferrence-vision`) running on AMD ROCm/CPU so encoding screenshots uses **0 MiB** of NVIDIA VRAM, with an in-memory 32-image embedding LRU.
- **Dynamic Multi-Model Server & Live Dashboard:** OpenAI-compatible `/v1/chat/completions` & `/v1/completions` (streaming SSE, tool calling, `<think>` parsing), C2 continuous 2-slot batching, live model hot-swapping via `models.json`, and a built-in web UI at `http://<host>:8080`.

---

## Measured Performance

Single-user greedy (`T=0.0`, DFlash2 ON) benchmarks across real hardware:

| Hardware Setup | Backend | Model / Quant | Code | Math | Cold Prefill |
|---|---|---|---:|---:|---:|
| **RTX 5080 + RTX 4080** (32 GB VRAM) | `cuda` | `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | `266 tok/s` | `303 tok/s` | `962 tok/s` |
| **RTX 5070 Ti (TB5) + Strix Halo 8060S** | `hybrid` | `Qwen4-35B-A3B` (Unsloth `UD-Q4_K_XL`) | **`183–194 tok/s`** | **`247–282 tok/s`** | `1,600+ tok/s` |
| **RTX 5070 Ti (TB5) + Strix Halo 8060S** | `hybrid` | `Qwen4-35B-A3B` (`Q8_0`, 55 GiB) | **`165 tok/s`** | **`203 tok/s`** | `1,600+ tok/s` |
| **RTX 4080 (TB5) + Strix Halo 8060S** | `hybrid` | `Qwen3.8-Flash-Next` (**177B** `UD-Q4_K_XL`) | `103–115 tok/s` | `107–111 tok/s` | — |
| **Strix Halo 8060S Solo** (128 GB RAM) | `hip` | `Qwen4-35B-A3B` (`Q8_0`, 256K KV) | `46–61 tok/s` | `60–68 tok/s` | `760 tok/s` |

> **Real-world agent sessions:** At 50K+ context and `temperature = 1.0`, DFlash2 accepts fewer speculative tokens (`~1.7–2.5` vs `2.7–4.5` at `T=0`), yielding **`~115–145 tok/s`** sustained on the 5070 Ti + 8060S hybrid setup with **`~100–350 ms`** prefix-cached prefills.

---

## Quick Start

### 1. Build for your hardware

```bash
# NVIDIA CUDA only (1–2 GPUs)
cargo build --release

# AMD ROCm / HIP only (e.g. Strix Halo 8060S)
CARGO_TARGET_DIR=target-hip cargo build --release --no-default-features --features hip

# Dual-Vendor Hybrid (NVIDIA CUDA GPU + AMD Strix Halo HIP APU)
CARGO_TARGET_DIR=target-hybrid cargo build --release --no-default-features --features hybrid
```

*(Override the target AMD GPU architecture with `HIP_ARCH=gfx1151` if needed; CUDA compiles `sm_89` + `sm_120` by default.)*

### 2. Configure your models

Copy the portable catalog template and point it at your downloaded GGUF files (e.g. from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)):

```bash
cp models.example.json models.json
# Edit models.json with your local GGUF, DFlash2, and optional mmproj paths
```

### 3. Start the OpenAI server & dashboard

```bash
./target-hybrid/release/ferrence \
  --models-config ./models.json \
  --kv-quant q8 \
  --max-ctx 262144 \
  --max-batch 256 \
  --verify-m auto \
  --adapt-gamma 1.30 \
  --prefix-cache-mb 16384 \
  --serve 0.0.0.0:8080
```

Or run a single model directly without a catalog file:

```bash
./target/release/ferrence \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --dflash /path/to/dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --draft-vocab 98304 \
  --kv-quant q8 \
  --max-ctx 131072 \
  --serve 0.0.0.0:8080
```

### 4. Test it & open the dashboard

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a 15-line Rust binary search."}],
    "max_tokens": 256,
    "temperature": 0.2
  }'
```

Open **`http://<server-ip>:8080`** in your browser for live decode/prefill charts, hot/cold expert heatmaps, prefix-cache stats, and one-click model switching.

---

## Documentation

| Guide | What You Will Learn |
|---|---|
| **[Getting Started](docs/getting-started.md)** | Prerequisites, building all 3 backends, downloading GGUFs/DFlash2, `models.json` setup, and systemd deployment |
| **[Hybrid CUDA+HIP & TB5 eGPU Guide](docs/hybrid-and-egpu.md)** | How hot/cold MoE offloading works + the **Linux Blackwell (RTX 50-series) Thunderbolt 5 stability & clock-locking guide** |
| **[API, Clients & Dashboard](docs/api-and-dashboard.md)** | OpenAI endpoints, streaming, tool calling, vision requests, model hot-swapping, `/api/tune`, and connecting OpenCode / Pi |
| **[Prefix Caching & Vision](docs/prefix-caching-and-vision.md)** | How 3-tier `live`/`ckpt-fast`/`ckpt-full` multimodal prefix caching works and how to build `ferrence-vision` |
| **[CLI Flags & Performance Tuning](docs/cli-and-tuning.md)** | Full CLI flag reference, environment variables, context vs. hot-expert trade-offs, and running tests |

Deep-dive engineering notes and kernel roofline analyses live in [`ARCHITECTURE.md`](ARCHITECTURE.md), [`THEORY.md`](THEORY.md), [`THEORY_HIP.md`](THEORY_HIP.md), [`THEORY_HYBRID.md`](THEORY_HYBRID.md), and [`PLAN_HYBRID.md`](PLAN_HYBRID.md).

---

## Repository Layout

```text
ferrence/
├── src/                  # Rust runtime (engine, DFlash2, prefix cache, GGUF, HTTP server, vision bridge)
├── cuda/                 # Custom CUDA kernels (__dp4a GEMV/GEMM, FlashAttn, QSA, GDN, DFlash2, top-k)
├── hip/                  # Custom AMD ROCm/HIP kernels (WMMA prefill, Split-K Q8/BF16/Q4 cold MoE)
├── vision/               # Out-of-process vision encoder helper (ferrence_vision.cpp via libmtmd)
├── web/                  # Embedded live telemetry dashboard (HTML/CSS/JS)
├── docs/                 # User guides, API reference, and TB5/Blackwell setup docs
├── scripts/              # Benchmark harnesses and GPU memory/kernel microbenchmarks
├── models.example.json   # Portable template for multi-model --models-config
└── qwen*_hot_experts.txt # Baseline per-layer MoE expert hotness profiles for hybrid mode
```

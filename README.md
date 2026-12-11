# Ferrence

A zero-Python **Rust + CUDA / ROCm HIP** inference engine built from scratch for **Qwen4 (`qwen4exp`)** Mixture-of-Experts models (`Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` 177B).

Ferrence compiles to a single native binary with an OpenAI-compatible HTTP/SSE server, a built-in live telemetry dashboard, native **DFlash2** block-diffusion speculative decoding, **QSA** (Qwen4 native sparse attention) up to **256K context**, **multimodal vision (3D IMRoPE)**, and **3-tier prefix caching** for both text and images.

---

## Supported Backends

Ferrence builds for four hardware topologies from the same codebase via Cargo features:

| Backend | Cargo Feature | Hardware Target | Best For |
|---|---|---|---|
| **CUDA** *(default)* | `--features cuda` | 1–2 NVIDIA GPUs (`sm_89` Ada, `sm_120` Blackwell) | Peak speed when the model fits in NVIDIA VRAM |
| **HIP (ROCm)** | `--no-default-features --features hip` | AMD GPUs & unified-memory APUs (e.g. Strix Halo Radeon 8060S `gfx1151`, 128 GB RAM) | Running large models (35B Q8/BF16, 177B Q4) with no discrete GPU |
| **Hybrid CUDA + HIP** | `--no-default-features --features hybrid` | NVIDIA GPU (PCIe, OCuLink, or TB5 eGPU) + AMD GPU / Strix Halo APU | **Flagship speed:** hot experts + dense spine + KV + DFlash2 on NVIDIA GDDR7/6X, cold experts in parallel on AMD VRAM / Strix Halo RAM |
| **Dual-HIP Hybrid** | `--no-default-features --features hip-hybrid` | Discrete AMD GPU (**RX 7900 XT/XTX `gfx1100`**, **R9700 / RX 9070 XT `gfx1201`**) + AMD Strix Halo (`gfx1151`) | **All-AMD parallel hybrid** on pure ROCm (zero `hipblas`/Tensile); auto-switches to zero-overhead GPU Graphs when 100% of experts fit in discrete VRAM |

---

## Key Features

- **Native DFlash2 Speculative Decoding:** 5-layer parallel block-diffusion drafter (`B=8`) with confidence-gated adaptive verification (`--verify-m auto`) and lossless vocabulary shortlists (`--draft-vocab`).
- **Parallel Hybrid MoE Engine (CUDA+HIP & Dual-HIP):** Automatically packs the hottest experts per layer into discrete GPU VRAM (NVIDIA RTX or AMD RDNA 3/4) while executing cold experts in parallel on a second AMD GPU or Strix Halo APU over a coherent zero-copy ring buffer — with automatic idle-time **adaptive expert rebalancing** and an automatic **100%-fit GPU-Graph fast path** when all experts fit in VRAM.
- **256K Context with QSA + Q8_0 KV Cache:** Native Qwen4 sparse attention indexer (`top_k=2048`) and `--kv-quant q8` (`272 B/row`, half the VRAM/RAM of F16 KV).
- **3-Tier Multimodal Prefix Caching (`live`, `ckpt-fast`, `ckpt-full`):** Caches KV, GDN recurrent states, PLE n-gram history, 3D M-RoPE `rope_delta`, and DFlash2 KV across multi-turn chats — **including conversations with images**, using disjoint 64-bit token/image cache keys.
- **Vision (3D IMRoPE):** Persistent out-of-process vision encoder (`ferrence-vision`) running on AMD ROCm/CPU so encoding screenshots uses **0 MiB** of NVIDIA VRAM, with an in-memory 32-image embedding LRU.
- **Dynamic Multi-Model Server & Live Dashboard:** OpenAI-compatible `/v1/chat/completions` & `/v1/completions` (streaming SSE, tool calling, `<think>` parsing), C2 continuous 2-slot batching, live model hot-swapping via `models.json`, and a built-in web UI at `http://<host>:8080`.

---

## Measured Performance

Single-user greedy (`T=0.0`, DFlash2 ON) benchmarks across real hardware:

| Hardware Setup | Backend | Model / Quant | Decode (`T=0.0`) | Long-Ctx / Notes | Cold Prefill |
|---|---|---|---:|---|---:|
| **RTX 5080 (16 GB) + Radeon AI PRO R9700 (32 GB)** *(Native PCIe)*¹ | `hybrid` | `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | **`497.2 tok/s`** CLI / **`392.1 tok/s`** HTTP | **`279.9 tok/s` med (`318.3` peak)** at 27.5K coding (`T=0.70`); **`397.3 tok/s`** 28.5K needle (`PASS`) | **`4,535+ tok/s`** (`78.3 ms` `ckpt-fast` TTFT) |
| **RTX 5080 + RTX 4080** *(32 GB PCIe)* | `cuda` | `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | `266–303 tok/s` | 2-stage pipeline across 32 GB VRAM | `962 tok/s` |
| **RTX 5070 Ti (TB5) + Strix Halo 8060S** | `hybrid` | `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | **`183–282 tok/s`** | `183–194` code / `247–282` math; `~115–145 tok/s` at 50K+ ctx (`T=1.0`) | `1,600+ tok/s` |
| **RTX 5070 Ti (TB5) + Strix Halo 8060S** | `hybrid` | `Qwen4-35B-A3B` (`Q8_0`, 55 GiB) | **`165–203 tok/s`** | `165` code / `203` math; 256K Q8_0 KV | `1,600+ tok/s` |
| **Radeon AI PRO R9700 (32 GB, TB5) + Strix Halo 8060S** *(`libhrx`² / ROCm 10.2)* | `hip-hybrid` | `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | **`149.4–199.9 tok/s`** *(`101.7–117.1` ROCm)* | Auto **256/256 all-hot** GPU-Graph fast path (`13.88 ms` live verify on `libhrx`) | `461–641 tok/s` *(short)* |
| **Radeon AI PRO R9700 (32 GB, TB5) + Strix Halo 8060S** *(`libhrx`² / ROCm 10.2)* | `hip-hybrid` | `Qwen4-35B-A3B` (`Q8_0`, 34.5 GiB) | **`103.3–145.4 tok/s`** *(`80.1–95.4` ROCm)* | 200 hot R9700 + 56 cold 8060S (**`99.2%`** hot hit, `1.08 ms` cold) | `294–440 tok/s` *(short)* |
| **RTX 4080 (TB5) + Strix Halo 8060S** | `hybrid` | `Qwen3.8-Flash-Next` (**177B** `UD-Q4_K_XL`) | `103–115 tok/s` | 177B MoE streaming hot/cold across 16 GB + 128 GB | — |
| **Strix Halo 8060S Solo** *(128 GB RAM)* | `hip` | `Qwen4-35B-A3B` (`Q8_0`, 256K KV) | `46–68 tok/s` | `46–61` code / `60–68` math, no discrete GPU | `760 tok/s` |

> ² *`libhrx` (`ROCm/hrx-system` drop-in `libamdhip64.so.7`) cuts HIP Graph dispatch overhead 10.7× (`4.65 → 0.43 µs`/node) and speeds up R9700 Dual-HIP by +24–71% over stock ROCm 10.2 with zero binary changes.*

> ¹ *Flagship native PCIe desktop rig (RTX 5080 16 GB + Radeon AI PRO R9700 32 GB, 6000 MT/s DDR5, `9.49 ms/round` = `1.06 ms` draft + `8.34 ms` verify). Includes desktop-rig C8 batching, 84-SM Split-K attention, fused `rx_seq` cold reduction, and `MADV_HUGEPAGE` tuning currently being merged to `master`.*

---

## Quick Start

### 1. Build for your hardware

```bash
# NVIDIA CUDA only (1–2 GPUs)
cargo build --release

# AMD ROCm / HIP only (e.g. Strix Halo 8060S)
CARGO_TARGET_DIR=target-hip cargo build --release --no-default-features --features hip

# Dual-Vendor Hybrid (NVIDIA CUDA GPU + AMD HIP GPU/APU)
CARGO_TARGET_DIR=target-hybrid cargo build --release --no-default-features --features hybrid

# Dual-HIP Parallel Hybrid (Discrete AMD RX 7900 XT/XTX or R9700 + AMD Strix Halo APU)
CARGO_TARGET_DIR=target-hip-hybrid cargo build --release --no-default-features --features hip-hybrid
```

*(`hip-hybrid` compiles multi-arch `HIP_HOT_ARCH="gfx1100,gfx1201,gfx1151"` + `HIP_COLD_ARCH="gfx1151"` by default with **zero `hipblas`/Tensile** dependency; solo `hip` defaults to `HIP_ARCH=gfx1151`; CUDA compiles `sm_89` + `sm_120` by default.)*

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
| **[Getting Started](docs/getting-started.md)** | Prerequisites, building all 4 backends, downloading GGUFs/DFlash2, `models.json` setup, and systemd deployment |
| **[Hybrid (CUDA+HIP & Dual-HIP) & eGPU Guide](docs/hybrid-and-egpu.md)** | How hot/cold MoE offloading works + the **Linux Blackwell (RTX 50-series) Thunderbolt 5 stability & clock-locking guide** |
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

# Ferrence

A zero-Python **Rust + CUDA / ROCm HIP** inference engine built from scratch for **Qwen4 (`qwen4exp`)** MoE models (`Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` 177B).

Compiles to a single native binary with an OpenAI-compatible HTTP/SSE server, live web dashboard, native **DFlash2** speculative decoding, **QSA** sparse attention (up to **1M context** via tiered VRAM + zero-copy host-RAM KV spill), **multimodal vision (3D IMRoPE)**, and **3-tier text+image prefix caching**.

## Backends

For **Qwen4-35B-A3B NVFP4 in Basalt format on two NVIDIA GPUs**, build the [standalone TP2 crate](tp2/README.md) with `cargo build --release --locked --manifest-path tp2/Cargo.toml`. On an RTX 5080 and RTX 4080 it reached a median **563.5 tok/s** for greedy code generation and **7,391 tok/s** for a 17,107-token cold prompt. See the [paired measurements](tp2/benchmarks/README.md) for prompts, cache behavior and limitations.

The root crate provides these backends.

| Backend | Cargo Feature | Hardware Target |
|---|---|---|
| **CUDA** *(default)* | `--features cuda` | 1–2 NVIDIA GPUs (`sm_80` Ampere, `sm_89` Ada, `sm_120` Blackwell) |
| **HIP (ROCm)** | `--no-default-features --features hip` | Single AMD GPU or unified-memory APU (e.g. Strix Halo 8060S `gfx1151`) |
| **Hybrid CUDA + HIP** | `--no-default-features --features hybrid` | NVIDIA GPU (PCIe / OCuLink / TB5) + AMD GPU or Strix Halo APU |
| **Dual-HIP Hybrid** | `--no-default-features --features hip-hybrid` | Discrete AMD GPU (RX 7900 XT/XTX `gfx1100`, R9700 `gfx1201`) + Strix Halo (`gfx1151`), pure `libamdhip64` (zero `hipblas`/Tensile) |

## Benchmark Highlights

Single-user greedy (`T=0.0`, DFlash2 ON). See **[docs/benchmarks.md](docs/benchmarks.md)** for full prompt-by-prompt tables, prefill rates, long-context runs, and `libhrx` vs ROCm 10.2 comparisons.

| Hardware Setup | Backend | Model / Quant *(GGUF → GPU)* | Regime | Decode (`T=0.0`) |
|---|---|---|---|---:|
| **RTX 5080 (16 GB) + R9700 (32 GB)** *(PCIe)*¹ | `hybrid` | `35B-A3B` `UD-Q4_K_XL` *(33.8 → 22.5 GiB)* | Hybrid overflow | **`497.2`** CLI / **`392.1`** HTTP |
| **RTX 5070 Ti (16 GB, TB5) + Strix Halo 8060S** | `hybrid` | `35B-A3B` `UD-Q4_K_XL` *(33.8 → 22.5 GiB)* | Hybrid overflow | **`183–282 tok/s`** |
| **RTX 5070 Ti (16 GB, TB5) + Strix Halo 8060S** | `hybrid` | `35B-A3B` `Q8_0` *(55.3 → 34.5 GiB)* | Hybrid overflow | **`165–203 tok/s`** |
| **R9700 (32 GB, TB5) + Strix Halo 8060S**² | `hip-hybrid` | `35B-A3B` `UD-Q4_K_XL` *(33.8 → 22.5 GiB)* | **All-Hot R9700** *(256/256, 0 Halo calls)* | **`152–252 tok/s`** *(up to **`356`** code-edit; `102–117` ROCm)* |
| **R9700 (32 GB, TB5) + Strix Halo 8060S**² | `hip-hybrid` | `35B-A3B` `Q8_0` *(55.3 → 34.5 GiB)* | **Dual-HIP overflow** *(200 hot / 56 Halo)* | **`95–163 tok/s`** *(up to **`208`** code-edit; `80–95` ROCm)* |
| **RTX 4080 (16 GB, TB5) + Strix Halo 8060S** | `hybrid` | `177B` `UD-Q4_K_XL` *(103.7 → 76.8 GiB)* | Hybrid overflow | `103–115 tok/s` |
| **Strix Halo 8060S Solo** *(128 GB)* | `hip` | `35B-A3B` `Q8_0` *(55.3 → 34.5 GiB)* | Single APU | `46–68 tok/s` |

In the [single-APU comparison](docs/strix-halo/README.md), the 8060S decoded **100.6 tok/s on Q4, 97.0 on Q5 and 87.2 on Q8** with stock ROCm. These are pooled rates over 40 requests per quant, including edits and long prompts. The earlier Q8 range in the table used a different workload.

> *Why GGUF size > GPU footprint:* Qwen4's per-layer embedding (PLE) table (`10.8 GiB` on `UD-Q4_K_XL`, `20.3 GiB` on `Q8_0`, `26.9 GiB` on `177B`) stays in zero-copy mmap host RAM, so `UD-Q4_K_XL` fits completely on a 32 GB R9700 (auto GPU-Graph fast path, zero Halo calls) while `Q8_0` overflows cold experts to Strix Halo.
>
> ¹ *Desktop PCIe rig includes C8 batching, 84-SM Split-K attention, and `MADV_HUGEPAGE` tuning being merged to `master`.*  
> ² *Measured with `ROCm/hrx-system` [`libhrx`](docs/hybrid-and-egpu.md#3-optional-libhrx-drop-in-runtime) (ROCm 10.2 baseline in parentheses).*

## Quick Start

```bash
# 1. Build for your hardware (pick one)
cargo build --release                                                        # NVIDIA CUDA
cargo build --release --no-default-features --features hip                   # Single AMD GPU / APU
cargo build --release --no-default-features --features hybrid                # NVIDIA + AMD Hybrid
cargo build --release --no-default-features --features hip-hybrid            # Dual AMD Hybrid (7900 XT / R9700 + Strix Halo)

# 2. Create models.json if needed, then edit it for your GGUF and optional DFlash2
cp -n examples/models.example.json models.json

# 3. Start OpenAI server + live dashboard (http://<host>:8080)
./target/release/ferrence \
  --models-config models.json --kv-quant q8 --max-ctx 262144 \
  --verify-m auto --adapt-gamma 1.30 --prefix-cache-mb 16384 \
  --serve 0.0.0.0:8080
```

The example uses [expert profiles](profiles/) relative to the repository root. If you already have a `models.json`, [update its profile paths](docs/getting-started.md#4-configure-modelsjson) to keep your settings.

## Documentation

| Guide | Covers |
|---|---|
| **[Getting Started](docs/getting-started.md)** | Prerequisites, build flags/targets, downloading GGUFs & DFlash2, `models.json`, and systemd setup |
| **[Benchmarks & Regimes](docs/benchmarks.md)** | Full hardware benchmark tables, All-Hot vs. Hybrid Overflow breakdown, `libhrx` vs. ROCm 10.2 A/B, and long-context runs |
| **[Hybrid Mode & eGPU Guide](docs/hybrid-and-egpu.md)** | Hot/cold MoE architecture, RX 7900 XT / R9700 Dual-HIP setup, `libhrx` patch & build, and Blackwell TB5 stability |
| **[API, Clients & Dashboard](docs/api-and-dashboard.md)** | OpenAI endpoints, streaming, tool calling, vision requests, live model hot-swapping, and OpenCode/Pi setup |
| **[CLI, Tuning, Prefix Cache & Vision](docs/cli-and-tuning.md)** | CLI flags, environment variables, 3-tier multimodal prefix caching, building `ferrence-vision`, and running tests |

## Acknowledgments

Dashboard design inspired by **Basalt**. I appreciated its approach to visualizing inference performance and expert placement, so I adapted the design for Ferrence's heterogeneous inference architecture.

## License

Licensed under the [Apache License 2.0](LICENSE). Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

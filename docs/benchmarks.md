# Benchmarks & Operating Regimes

All numbers below are measured on real hardware with **DFlash2 speculative decoding ON** and **Q8_0 KV cache (`--kv-quant q8`)** unless noted otherwise.

---

## 1. Understanding GGUF Size vs. GPU Memory Footprint

Qwen4 models include a large **per-layer embedding (PLE / Engram)** lookup table that Ferrence keeps in zero-copy `mmap` host RAM (only a handful of rows are fetched per token on layer 1). Actual GPU weight footprints are therefore significantly smaller than the GGUF file on disk:

| Model / Quant | GGUF on Disk | GPU Weights (Spine + Experts) | Host-mmap PLE |
|---|---:|---:|---:|
| `Qwen4-35B-A3B` (`UD-Q4_K_XL`, Unsloth) | `33.75 GiB` | **`22.46 GiB`** (`2.54` spine + `19.92` exps) | `10.77 GiB` |
| `Qwen4-35B-A3B` (`Q8_0`, Uncensored / Unsloth) | `55.32–55.87 GiB` | **`34.54–35.07 GiB`** (`2.67` spine + `31.87` exps)* | `20.29 GiB` |
| `Qwen3.8-Flash-Next` (`177B UD-Q4_K_XL`) | `103.69 GiB` | **`76.82 GiB`** (`5.09` spine + `71.73` exps) | `26.85 GiB` |

*\*In hybrid overflow mode, `token_embd.weight` (`0.50 GiB` on `Q8_0`) is also mapped in zero-copy host RAM to reclaim extra hot-expert VRAM.*

### Two distinct regimes on R9700 (32 GB) + Strix Halo (128 GB)
Because `UD-Q4_K_XL`'s GPU weights (`22.46 GiB`) fit entirely inside the R9700's 32 GB VRAM while `Q8_0` (`34.54 GiB`) does not, `--features hip-hybrid` operates in **two completely different regimes** on that exact hardware pair:

1. **All-Hot Single-GPU Regime (`UD-Q4_K_XL` on 32 GB R9700):**
   - `256/256` experts fit on the R9700 (`0/256` cold).
   - Ferrence automatically loads `token_embd` in VRAM, bypasses the cross-GPU ring buffer (`ev_tx_ms = 0.0 ms`), and enables full static HIP Graphs (`M=1` and `M=2..8`).
   - **The Strix Halo 8060S is not invoked at all during prefill or decode.**
2. **Dual-HIP Overflow Regime (`Q8_0` on 32 GB R9700, or `UD-Q4_K_XL` / `Q8_0` on a 20 GB RX 7900 XT):**
   - On R9700 + Strix Halo with `Q8_0`, **`200/256` hot experts (`27.57 GiB` total)** stay on the R9700 and **`56/256` cold experts (`6.97 GiB`)** overflow to Strix Halo (`196/60` on ROCm 10.2).
   - Every layer runs hot experts on R9700 in parallel with cold overflow experts on Strix Halo over a shared zero-copy host ring buffer, with idle-time adaptive rebalancing driving **`98.5–99.2%`** hot-expert hit rates.

---

## 2. AMD R9700 (32 GB, TB5) + Strix Halo 8060S — ROCm 10.2 vs. `libhrx`

Apples-to-apples live HTTP server A/B (`--verify-m auto --adapt-gamma 1.30 --kv-quant q8 --max-ctx 262144`, `T=0.0`, 256 output tokens per prompt) on the exact same `ferrence-hip-hybrid` binary:

### Regime A — All-Hot R9700 (`UD-Q4_K_XL`: 256/256 hot, 0 Halo calls, GPU Graphs ON)

| Prompt / Metric (`T=0.0`, 3-rep median) | ROCm 10.2 | `libhrx` (Base) | **`libhrx` + RDNA 4 Kernels** |
|---|---:|---:|---:|
| C++20 Binary Search | `117.14 tok/s` | `120.55 tok/s` | **`152.29 tok/s`** *(peak `159.4`)* |
| Rust Levenshtein | `101.74 tok/s` | `147.28 tok/s` | **`168.91 tok/s`** *(peak `172.8`)* |
| Python LRU Cache | `113.83 tok/s` | `165.35 tok/s` | **`191.03 tok/s`** *(peak `201.3`)* |
| Step-by-step Math | — | `226.47 tok/s` | **`251.55 tok/s`** *(peak `267.8`)* |
| Code-Edit Refactor *(lossless copy drafter)* | — | — | **`356.30 tok/s`** *(`acc=5.67/8`)* |
| Graphed `M=8` verify / `draft_ms` | `23.37 / 3.42 ms` | `18.35 / 2.81 ms` | **`15.63 / 2.37 ms`** |
| CLI `--bench-m8` eager steady-state | `19.98 ms` | `19.24 ms` | **`17.47 ms`** |

### Regime B — Dual-HIP Overflow (`Q8_0`: R9700 hot + Strix Halo 8060S cold)

| Prompt / Metric (`T=0.0`, 3-rep median) | ROCm 10.2 (`196/60`) | `libhrx` Base (`200/56`) | **`libhrx` + RDNA 4 Kernels (`200/56`)** |
|---|---:|---:|---:|
| C++20 Binary Search | `95.37 tok/s` | `82.39 tok/s` | **`94.84 tok/s`** *(peak `97.7`)* |
| Rust Levenshtein | `80.08 tok/s` | `102.42 tok/s` | **`110.75 tok/s`** *(peak `118.2`)* |
| Python LRU Cache | `92.57 tok/s` | `96.05 tok/s` | **`109.10 tok/s`** *(peak `119.3`)* |
| Step-by-step Math | — | `120.28 tok/s` | **`163.43 tok/s`** *(peak `173.2`)* |
| Code-Edit Refactor *(lossless copy drafter)* | — | — | **`208.45 tok/s`** *(`dr=0.00 ms`, `acc=5.67/8`)* |
| Hot Hit / Cold Latency (`hip_cold_ms`) | `97.8%` / `1.47 ms` | `99.2%` / `1.08 ms` | **`98.6–99.2%`** / **`~1.08 ms`** |

> **Why `libhrx` is so much faster:** Microbenchmarks on R9700 show 600 graphed no-op launches drop from `2.79 ms` (`4.65 µs`/node) on stock ROCm 10.2 to **`0.26 ms`** (`0.43 µs`/node, **10.7×**) on `libhrx`, and 40× TB5 zero-copy ping-pong drops from `2.76 ms → 1.89 ms` (**32% faster**).

---

## 3. Flagship Native PCIe Hybrid — RTX 5080 (16 GB) + R9700 (32 GB)

Measured on a desktop PCIe rig (6000 MT/s DDR5, `UD-Q4_K_XL`, `hybrid` CUDA+HIP backend)¹:

| Workload | Measured Speed | Details |
|---|---:|---|
| CLI Single-Stream Steady-State (`T=0.0`) | **`497.2 tok/s`** | `9.49 ms/round` (`1.06 ms` draft + `8.34 ms` verify) |
| Live HTTP Short-Context Greedy (`T=0.0`) | **`392.1 tok/s`** | `9.00–9.96 ms/round` |
| Live HTTP 27.5K Coding (`T=0.70`, `<think>`) | **`279.9 tok/s` med / `318.3` peak** | Real multi-turn agentic coding workload |
| 28.5K Needle-in-a-Haystack Decode | **`397.3 tok/s`** | `PASS` (exact recall) |
| 27.5K Cold Prefill / `ckpt-fast` TTFT | **`4,535+ tok/s`** | **`78.3 ms`** TTFT (`4.0 ms` recurrent state restore) |

> ¹ *Includes desktop-rig C8 batching, 84-SM Split-K attention, fused `rx_seq` cold reduction, and `MADV_HUGEPAGE` tuning currently being merged from the desktop rig branch to `master`.*

---

## 4. Other Verified Hardware Setups

| Hardware Setup | Backend | Model / Quant | Code (`T=0.0`) | Math (`T=0.0`) | Cold Prefill | Notes |
|---|---|---|---:|---:|---:|---|
| **RTX 5080 + RTX 4080** *(32 GB PCIe)* | `cuda` | `35B-A3B` `UD-Q4_K_XL` | `266 tok/s` | `303 tok/s` | `962 tok/s` | 2-stage CUDA pipeline |
| **RTX 5070 Ti (16 GB, TB5) + Strix Halo 8060S** | `hybrid` | `35B-A3B` `UD-Q4_K_XL` | **`183–194 tok/s`** | **`247–282 tok/s`** | `1,600+ tok/s` | `~115–145 tok/s` at 50K+ ctx (`T=1.0`) |
| **RTX 5070 Ti (16 GB, TB5) + Strix Halo 8060S** | `hybrid` | `35B-A3B` `Q8_0` | **`165 tok/s`** | **`203 tok/s`** | `1,600+ tok/s` | 256K Q8_0 KV, hybrid overflow |
| **RTX 4080 (16 GB, TB5) + Strix Halo 8060S** | `hybrid` | `177B` `UD-Q4_K_XL` | `103–115 tok/s` | `107–111 tok/s` | — | 512-expert hybrid overflow |
| **Strix Halo 8060S Solo** *(128 GB)* | `hip` | `35B-A3B` `Q8_0` | `46–61 tok/s` | `60–68 tok/s` | `760 tok/s` | Pure APU, no discrete GPU |

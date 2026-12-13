# Benchmarks & Operating Regimes

The [single-user CUDA TP2 measurements](../tp2/benchmarks/README.md) cover Qwen4-35B-A3B NVFP4 on an RTX 5080 and RTX 4080. They include cold prefill, decode, prefix reuse and forced KV spill tests against the previous TP2 build.

The [Radeon 8060S single-user results](strix-halo/README.md) cover native gfx1151 HIP with Q4, Q5 and Q8. They include matched coding and chat requests, long-context retrieval, replay controls and a breakdown of memory traffic.

The [benchmark ledgers](../benchmarks/) preserve earlier CUDA, HIP, hybrid and QSA runs. The [HIP Q8](../scripts/bench_hip_q8.py), [QSA](../scripts/bench_qsa.py) and [hybrid A/B](../scripts/bench_hybrid_ab.py) scripts append new results to Git-ignored `benchmarks/ledger_*.local.jsonl` files. The hybrid script also accepts `--ledger PATH`.

All numbers below are measured on real hardware with **DFlash2 speculative decoding ON** and **Q8_0 KV cache (`--kv-quant q8`)** unless noted otherwise.

> **Benchmark methodology note:** For strict kernel-only A/B comparisons without speculative acceptance drift, use the deterministic teacher-forced graphed verify harness (`--bench-replay --replay-ctx 512|4096`). For fixed-M live HTTP runs without suffix copy-draft overrides, pass `FERRENCE_NO_COPY_DRAFT=1`.

---

## 1. Understanding GGUF Size vs. GPU Memory Footprint

Qwen4 models include a large **per-layer embedding (PLE / Engram)** lookup table that Ferrence keeps in zero-copy `mmap` host RAM (only a handful of rows are fetched per token on layer 2). Actual GPU weight footprints are therefore significantly smaller than the GGUF file on disk:

| Model / Quant | GGUF on Disk | GPU Weights (Spine + Experts) | Host-mmap PLE |
|---|---:|---:|---:|
| `Qwen4-35B-A3B` (`UD-Q4_K_XL`, Unsloth) | `33.75 GiB` | **`22.46 GiB`** (`2.54` spine + `19.92` exps) | `10.77 GiB` |
| `Qwen4-35B-A3B` (`UD-Q5_K_M`, Unsloth) | `39.47 GiB` | **`24.83 GiB`** (`2.26` spine + `22.57` exps) | `14.31 GiB` |
| `Qwen4-35B-A3B` (`Q8_0`, Uncensored / Unsloth) | `55.32–55.87 GiB` | **`34.54–35.07 GiB`** (`2.67` spine + `31.87` exps)* | `20.29 GiB` |
| `Qwen3.8-Flash-Next` (`177B UD-Q4_K_XL`) | `103.69 GiB` | **`76.82 GiB`** (`5.09` spine + `71.73` exps) | `26.85 GiB` |

*\*In hybrid overflow mode, `token_embd.weight` (`0.50 GiB` on `Q8_0`) is also mapped in zero-copy host RAM to reclaim extra hot-expert VRAM.*

### Two distinct regimes on R9700 (32 GB) + Strix Halo (128 GB)
Because `UD-Q4_K_XL` (`22.46 GiB`) and `UD-Q5_K_M` (`24.83 GiB`, `Q8_0` spine + `Q5_K` gate/up + `Q6_K` down across all 40 layers) fit entirely inside the R9700's 32 GB VRAM while `Q8_0` (`34.54 GiB`) does not, `--features hip-hybrid` operates in **two completely different regimes** on that exact hardware pair:

1. **All-Hot Single-GPU Regime (`UD-Q4_K_XL` or `UD-Q5_K_M` on 32 GB R9700):**
   - `256/256` experts fit on the R9700 (`0/256` cold).
   - Ferrence automatically loads `token_embd` in VRAM, bypasses the cross-GPU ring buffer (`ev_tx_ms = 0.0 ms`), and enables full static HIP Graphs (`M=1` and `M=2..8`).
   - **The Strix Halo 8060S stays on standby and is not invoked during prefill or decode.**
2. **Dual-HIP Overflow Regime (`Q8_0` on 32 GB R9700, or `UD-Q4_K_XL` / `Q8_0` on a 20 GB RX 7900 XT):**
   - On R9700 + Strix Halo with `Q8_0`, **`200/256` hot experts (`27.57 GiB` total)** stay on the R9700 and **`56/256` cold experts (`6.97 GiB`)** overflow to Strix Halo (`196/60` on ROCm 10.2).
   - Every layer runs hot experts on R9700 inside **captured per-layer HIP graphs** (`41` graph launches/pass vs `~870` eager, **bit-exact SHA parity** with eager) in parallel with cold overflow experts on Strix Halo over a shared zero-copy host ring buffer, with idle-time adaptive rebalancing driving **`98.5–99.2%`** hot-expert hit rates.

---

## 2. AMD R9700 (32 GB, TB5) + Strix Halo 8060S (`libhrx`)

### 2A. Teacher-Forced Graphed Verify Replay (`--bench-replay`, Zero Acceptance Drift)

Deterministic `M=8` verify latency (full 40L forward + 5-layer DFlash2 feature taps + GDN rollback snapshot + LM head + argmax, `KV=q8`, `libhrx`):

| Model / Regime | `ctx=512` `M=8` Verify | `ctx=4096` `M=8` Verify | Graphed `T(M)` (`ctx=512`, `M2..M8` ms) | Notes |
|---|---:|---:|---|---|
| **`UD-Q4_K_XL`** *(All-Hot, 256/0)* | **`15.38 ms`** | **`16.26 ms`** | `9.95 / 10.75 / 12.07 / 12.43 / 13.21 / 14.32 / 15.08` | 2 static HIP graphs |
| **`UD-Q5_K_M`** *(All-Hot, 256/0)* | **`15.88 ms`** | **`16.72 ms`** | `10.00 / 11.13 / 12.59 / 12.98 / 13.84 / 14.97 / 15.93` | Only `+0.50 ms` over Q4 |
| **`Q8_0` Dual-HIP Eager** *(200/56)* | `26.91 ms` | — | `17.50 / 18.91 / 20.38 / 21.79 / 22.49 / 23.59 / 26.55` | `FERRENCE_HYBRID_GRAPHS=0` |
| **`Q8_0` Dual-HIP Graphed** *(200/56)* | **`22.42 ms`** *(**`-4.49 ms` / `+20.0%`**)* | — | **`12.81 / 14.48 / 15.97 / 16.62 / 18.43 / 19.90 / 22.05`** | 41 per-layer HIP graphs, bit-exact SHA |

### 2B. Live HTTP Decode (`--verify-m auto --adapt-gamma 1.30 --kv-quant q8 --max-ctx 262144`, `T=0.0`, 256 output tokens)

All three regimes below ran the exact same 4-prompt coding/math suite + verbatim code-edit prompt (`3`-rep median, `libhrx`, upgraded full-context `CopyDrafter` with measured acceptance EMA + EOS prefix-cache clamp):

| Prompt (`T=0.0`, 3-rep median) | **`UD-Q5_K_M`** *(All-Hot, 256/0)* | **`UD-Q4_K_XL`** *(All-Hot, 256/0)* | **`Q8_0` Graphed** *(Dual-HIP, 200/56)* | `Q8_0` Eager *(pre-graph)* |
|---|---:|---:|---:|---:|
| C++20 Binary Search | **`192.36 tok/s`** | `141.75–152.29 tok/s` | **`107.51 tok/s`** *(peak `145.3`)* | `94.84 tok/s` |
| Rust Levenshtein | **`202.43 tok/s`** | `167.67–168.91 tok/s` | **`147.69 tok/s`** *(peak `149.6`)* | `110.75 tok/s` |
| Python LRU Cache | **`223.35 tok/s`** | `191.03–192.74 tok/s` | **`156.33 tok/s`** *(peak `163.3`)* | `109.10 tok/s` |
| Step-by-step Math Proof | **`216.73 tok/s`** | `186.89–251.55 tok/s` | **`131.90 tok/s`** *(peak `142.2`)* | `163.43 tok/s` |
| **Core 4-Prompt Mean** | **`208.72 tok/s`** | **`172.3–190.9 tok/s`** | **`135.86 tok/s`** *(**`+13.7%`**)* | `119.53 tok/s` |
| Verbatim Code Edit *(copy drafter)* | **`329.22 tok/s`** *(`acc=5.22`)* | **`268.3–356.3 tok/s`** | **`210.99 tok/s`** *(`acc=4.25`)* | `208.45 tok/s` |

> **Why `libhrx` beats stock ROCm 10.2:** Microbenchmarks on R9700 show 600 graphed no-op launches drop from `2.79 ms` (`4.65 µs`/node) on stock ROCm 10.2 to **`0.26 ms`** (`0.43 µs`/node, **10.7×**) on `libhrx`, and 40× TB5 zero-copy ping-pong drops from `2.76 ms → 1.89 ms` (**32% faster**). Earlier stock ROCm 10.2 baselines on the pre-RDNA4 binary measured `101.7–117.1 tok/s` (all-hot `UD-Q4_K_XL`, `23.37 ms` graphed M=8) and `80.1–95.4 tok/s` (`Q8_0` `196/60` eager).

### 2C. Cold Long-Prompt Prefill Scaling (`--bench-prefill 4096,27000`, `KV=q8`, `libhrx`)

| Model (All-Hot R9700) | Prompt Length | `--max-batch 256` | `--max-batch 512` | `--max-batch 1024` | Gain (`256 → 1024`) |
|---|---:|---:|---:|---:|---:|
| **`UD-Q4_K_XL`** | `4,096 tok` | `1,493 tok/s` (`2.74 s`) | `1,707 tok/s` (`2.40 s`) | **`1,882 tok/s`** (`2.18 s`) | **`+26.1%`** |
| **`UD-Q4_K_XL`** | `27,000 tok` | `1,359 tok/s` (`19.87 s`) | `1,551 tok/s` (`17.41 s`) | **`1,688 tok/s`** (`15.99 s`) | **`+24.2%`** |
| **`UD-Q5_K_M`** | `4,096 tok` | `994 tok/s` (`4.12 s`) | **`1,727 tok/s`** (`2.37 s`) | **`1,878 tok/s`** (`2.18 s`) | **`+88.9%`** *(0-scratch 64×64 FP16 WMMA)* |
| **`UD-Q5_K_M`** | `27,000 tok` | `935 tok/s` (`28.89 s`) | **`1,568 tok/s`** (`17.22 s`) | **`1,685 tok/s`** (`16.02 s`) | **`+80.2%`** *(0-scratch 64×64 FP16 WMMA)* |

> Per-model `max_batch` in `models.json` keeps `Q8_0` overflow at `256` (zero hot experts evicted) while running `UD-Q5_K_M` at `512` and `UD-Q4_K_XL` at `1024`.

### 2D. Qwen3.8-Flash-Next (`177B UD-Q4_K_XL`, Dual-HIP `181/331` Hot/Cold, `libhrx`)

Teacher-forced `--bench-replay --split-layer 6 --replay-ctx 512 --replay-rounds 15` (`embd=2560`, `inter=640`, `top_k=10`, `hc_low_rank=320`, 48 layers, `29.86 GiB` R9700 + `46.37 GiB` 8060S):

| Build | Replay `M=8` med *(min / p90)* | `T(M)` `M=2 .. M=8` | Live Prompt `verify` *(~70% hot)* | Notes |
|---|---:|---:|---:|---|
| Pre-177B kernels (`25e9078`) | `48.03 ms` *(`44.58 / 51.29`)* | `29.11 .. 47.74 ms` | `35.89 ms` *(`ev_tx=17.48 ms`)* | Ungrouped `Q5_1`/`Q8_0` hot down, unfused `lr=320` HC-mix, 2-pass `embd=2560` norm |
| 177B HIP kernels (`c74944a`, synthetic trace) | `47.28 ms` *(`43.36 / 49.48`)* | `28.04 .. 46.23 ms` | `32.19 ms` *(`ev_tx=16.18 ms`)* | Grouped pipelined `Q5_1`/`Q8_0` hot down, fused `lr=320` HC-mix, single-pass `embd=2560` norm |
| **177B + Cold HIP Graphs + ZC RX + `rx_seq` spin** *(real-text replay, 56.0% hot)* | **`42.92 ms`** *(`40.09 / 45.86`)* | **`25.81 .. 41.52 ms`** | — | Default zero-copy RX (`-0.5` to `-3.1 ms`), per-layer cold HIP graphs, zero-ioctl `rx_seq` spin-poll, `n_layers`-accurate bridge stats |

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

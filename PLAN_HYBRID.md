# Hybrid Inference Optimization Plan & Experiment Ledger (.242)

- **Hardware:** RTX 4080 16 GiB TB5 eGPU (`599.3 GB/s` GEMV) + AMD Strix Halo Radeon 8060S (`232.9 GB/s` DRAM GEMV, `890.2 GB/s` 32 MiB MALL).
- **Models:** `qwen3.8-flash-next` (`177B`, `512`-expert, `48L`, `256K` Q8_0 KV) and `qwen4-35b-a3b-uncensored-q8` (`35B Q8_0`, `256`-expert, `40L`, `256K` Q8_0 KV).
- **Ground rules:** 100% lossless optimizations only, one lever per experiment, fixed expert map (`no_rebalance=true`) during A/B brackets, Control -> Candidate -> Control, 6-sample medians (`reps=2` x 3 diverse prompts), numerical parity + 16K needle recall qualification.

## Final Qualified Results (Clean Boot, All Winners ON)

| Metric | Baseline (before) | Final (now) | Delta | Theoretical Ceiling |
|---|---:|---:|---:|---:|
| `177B` C1 median (`tok/s`) | `85.12` (mean `84.27`) | **`104.74`** (mean `99.25`, peak `114.8`) | **`+23.0%`** | `~210` (at 45% hot) |
| `177B` C2 aggregate (`tok/s`) | `79.74` (serial ctrl) | **`90.81`** warm (`86.94` cold, peak `92.8`) | **`+13.9%`** | `~140` (at 27% hot) |
| `177B` `hip_cold_ms` / `hot_hit` | `30.08 ms` / `10.4%` (`34/512`) | **`24.09 ms`** / **`27.0%`** (`40/512`) | **`-19.9%`** | `232.9 GB/s` DRAM (`92–99%` util) |
| `35B Q8` C1 median (`tok/s`) | `132.75` live / `146.35` pinned | **`150.34`** (mean `154.01`, math **`215.9`**) | **`+13.3%`** live / **`+2.7%`** pinned | `~235–320` |
| `35B Q8` C2 aggregate (`tok/s`) | `101.53` initial / `115.98` ctrl | **`151.61`** warm (`130.72` cold, peak **`164.6`**) | **`+49.3%`** init / **`+30.7%`** ctrl | `~220–280` |
| `35B Q8` `hip_cold_ms` / `hot_hit` | `10.55 ms` / `53.1%` (`64/256`) | **`7.99 ms`** / **`61.4%`** (`67/256`) | **`-24.3%`** | `232.9 GB/s` DRAM (`92–96%` util) |
| 16K Needle Recall (`~19K` tok) | — | **PASS** on C1 & concurrent C2 (`19K+19K` both slots) | 0 cross-slot bleed | 100% |
| RTX 4080 Free VRAM | `~795 MiB` (unused) | `471 MiB` C1 / `301 MiB` C2 (`177B`); `531` / `451 MiB` (`35B`) | Zero OOM / 0 GPU faults | `>= 300–400 MiB` |

## Complete Experiment Ledger (Accepted & Rejected)

1. **Lever 1a — Live per-model EMA `verify_t_ms[2..=8]` + `adapt_gamma = 1.30` (`src/dflash.rs`, `src/models.rs`, `src/server.rs`) — ACCEPTED**
   - `177B` frozen-map bracket: `ctrl_start = 85.12`, `atms_g130 = 93.15 tok/s`, `ctrl_end = 91.61` (beats both controls; measured `tms = [29.1, 35.3, 39.4, 45.2, 48.3, 51.6, 56.3]`).
   - `35B Q8` frozen-map bracket: `ctrl_start = 146.35`, `atms_g130 = 152.91 tok/s`, `ctrl_end = 150.15` (beats both controls; measured `tms = [15.4, 18.4, 22.9, 23.5, 23.5, 25.9, 25.9]`).
   - **Rejected variants:** Fixed `M=6` (`127.34`), fixed `M=8` (`116.44` on 35B / `80.54` on 177B), lower `adapt_gamma` `1.00`/`0.80` (`131.26`/`140.95` on 35B, `86.84`/`88.73` on 177B) — unique cold experts scale linearly with `M`, so live `T_MS[2..=8]` + `gamma=1.30` is optimal.

2. **Lever 2 — Reclaim RTX 4080 VRAM via Zero-Copy Host-Mapped `token_embd.weight` (`src/ffi.rs`, `src/weights.rs`, `src/server.rs`) — ACCEPTED**
   - Mapped `token_embd.weight` (`644.1 MiB` on `177B` / `515.3 MiB` on `35B Q8`) in page-aligned pinned host RAM (`cudaHostRegisterMapped`) + bumped `base_res` (`1980` / `1420 MiB`) for safe `471 / 531 MiB` headroom + added `healthy_for_rebal` guard and cleared poisoned `qwen38_flash_next_hot_experts.live.txt`.
   - `177B`: hot experts expanded `34 -> 40/512`, `hip_cold_ms` dropped `30.08 -> 24.84 ms`, C1 mean jumped `84.27 -> 94.22 tok/s` (`+11.8%`).
   - `35B Q8`: hot experts expanded `64 -> 67/256`, `hot_hit_pct` rose `53.1% -> 57.9%` (`61.4%` with rebal), `hip_cold_ms` dropped `8.94 -> 8.41 ms`, C1 mean jumped `148.74 -> 155.94 tok/s`, load time dropped `49.1 -> 42.9s`.

3. **Lever 3 — Overlap 4080/8060S Sync — PARTIAL ACCEPT / PARTIAL REJECT**
   - **Early CUDA TX stream flush (`fc_stream_query` after `fc_moe_split_pack_tx_zc` in `src/engine.rs`) — KEPT.**
   - **Zero-copy RX (`rx_zc = true`) — REJECTED:** `35B Q8` `145.10` (mean `142.74`) vs controls `146.35 / 150.15`; `177B` `ev_tx` rose `12.72 -> 13.59 ms`. Keep coalesced DMA burst (`rx_use_dma = true`).
   - **Coherent host-spin completion in `k_reduce_cold_sum` (`hip_host_spin = true`) — REJECTED & REVERTED:** `35B Q8` `144.30` vs controls `145.93 / 154.65`; `177B` `93.56` vs `95.33 / 94.23`. `hipDeviceScheduleSpin` already spins in userspace on HSA completion signals (`<= 1 us/layer` difference).

4. **Lever 4 — HIP `cold_moe.hip` Kernel Profiling, `gate_up_v2`, and MALL Nontemporal Tiering — PROFILED & REJECTED/REVERTED**
   - **`hip_gate_up_v2` (2-row pipe2 + dynamic LDS `s_qx`) — REJECTED & REVERTED:** Verified exact parity (`max_abs <= 1e-5`), but regressed both models (`177B`: `90.09` vs `94.23 / 93.73`; `35B Q8`: `142.48` vs `154.65 / 149.90`) because most unique cold experts have `cnt == 1` where legacy `k_moe_gate_up_grouped_dp4a`'s register-light zero-LDS fast path sustains max wave occupancy.
   - **`mall_nt_thresh` (`__builtin_nontemporal_load`) — REJECTED & REVERTED:** Verified exact parity, but regressed `177B` (`84.6–87.3` vs `87.9 / 90.3`) and `35B Q8` (`141.2–149.6`) because RDNA 3.5 `GLC=1, SLC=1` bypasses L1/L2 coalescing on sub-line `Q4_K` scale and `Q8_0` 34-byte block loads.
   - **Per-kernel `hipEvent` profile (proved why legacy `cold_moe.hip` is already hardware-ceilinged at `91–99%` of `232.9 GB/s` DRAM):**
     - `35B_Q8 M=4 (14 uniq)`: `grp=8.9us gu=115.8us (269.4 GB/s — MALL hits!) q=5.6us dn=72.0us (216.6 GB/s) red=7.1us | TOT=209.3us (223.6 GB/s)`
     - `35B_Q8 M=8 (27 uniq)`: `grp=11.7us gu=263.2us (228.6 GB/s) q=6.2us dn=134.9us (223.0 GB/s) red=7.7us | TOT=423.6us (213.0 GB/s)`
     - `177B M=4 (36 uniq)`: `grp=11.2us gu=441.7us (216.3 GB/s) q=6.3us dn=281.6us (226.2 GB/s) red=9.2us | TOT=750.0us (212.3 GB/s)`
     - `177B M=8 (72 uniq)`: `grp=16.6us gu=873.3us (218.8 GB/s) q=7.7us dn=553.5us (230.2 GB/s) red=11.0us | TOT=1462.1us (217.8 GB/s)`

5. **Lever 1b — Continuous 2-Slot Concurrent Batched Decode (`C2`) (`src/dflash.rs`, `src/engine.rs`, `src/server.rs`) — ACCEPTED**
   - Splits existing `256K` Attention KV cache into `[0..128K)` (Slot 0) and `[128K..256K)` (Slot 1) — **0 extra Attention KV VRAM**, full `256K` preserved for single user — with lazy Slot-1 GDN/conv/PLE state (`62.8 MiB` on `35B Q8`, `112.2 MiB` on `177B`) and lazy `10.3 MiB` Slot-1 DFlash2 KV + Draft CUDA Graph (`0.26 ms`).
   - Shares ONE RTX 4080 dense spine + Hot MoE + Radeon 8060S Cold MoE + LM Head pass (`m0 + m1 <= 8`) across both concurrent requests with full DFlash2 speculation on both slots.
   - `35B Q8` bracket: `ctrl_start = 115.98`, **`c2=True = 151.61 tok/s`** (peak `164.6`, **`+30.7%`** vs ctrl, **`+49.3%`** vs `101.53` baseline), `ctrl_end = 118.38`.
   - `177B` bracket: `ctrl_start = 79.74`, **`c2=True = 90.81 tok/s`** (peak `92.8`, **`+13.9%`** vs ctrl), `ctrl_end = 81.75`.
   - Verified 100% lossless isolation via concurrent `19K + 19K` dual-slot needle recall (`QUASAR-3819-DELTA` in Slot 0 + `NEBULA-9054-OMEGA` in Slot 1) on both models.

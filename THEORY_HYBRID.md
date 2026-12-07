# Ferrence Dual-Vendor Hybrid Theoretical Ceilings (.242: RTX 4080 TB5 + Strix Halo 8060S)

## Measured Hardware Ceilings
- **RTX 4080 (CUDA 0, TB5 eGPU, sm_89):** 16 GiB GDDR6X (`717 GB/s` spec, **`599.3 GB/s`** measured GEMV, 64 MiB L2 / 44 MiB persistL2).
- **Radeon 8060S (HIP 0, Strix Halo APU, gfx1151):** 123 GiB unified LPDDR5X-8000 (`256 GB/s` spec, **`243.4 GB/s`** raw `float4`, **`232.9 GB/s`** measured Q8 GEMV, **`890.2 GB/s`** inside 32 MiB MALL cache).
- **Combined effective GEMV bandwidth:** `~832 GB/s` (`~72%` 4080 / `~28%` 8060S optimal MoE balance point).

## Per-Model Decode Ceilings (DFlash2 verify M=4..8, Q8_0 KV @ 256K ctx)
### 1. Qwen4-35B-A3B-Uncensored-Q8_0 (40L, 256 experts, top_k=8, 3.34 MiB/expert)
- Dense spine (excl. 515 MiB `token_embd`, incl. 515 MiB LM head): `~2.63 GB / 599 GB/s = 4.39 ms`
- Active MoE @ M=4 (~18 unique experts/layer * 40L = 2.40 GB):
  - At 53% hot / 47% cold: 4080 `2.12 ms` vs 8060S `4.85 ms` -> `9.24 ms` + `1.5 ms` draft = `10.74 ms/round`.
  - At 60% hot / 40% cold + MALL warm-cold hits: 8060S `~3.5 ms` -> `~9.4 ms/round`.
  - At `avg_accept = 2.5..3.0`: **`235..320 tok/s`** single-user (`c1`) ceiling (baseline: `132.8 tok/s` = ~48% of ceiling).
  - Concurrent `c2` (shared MoE weights + overlap): **`350..450 tok/s`** aggregate ceiling (baseline: `101.5 tok/s`).

### 2. Qwen3.8-Flash-Next (177B UD-Q4_K_XL / Q5_1, 48L, 512 experts, top_k=10, 3.07 MiB/expert)
- Dense spine (excl. 644 MiB `token_embd`): `~4.45 GB / 599 GB/s = 7.43 ms`
- Active MoE @ M=6 (~32 unique experts/layer * 48L = 4.72 GB):
  - At 40% hot / 60% cold: 4080 `3.15 ms` vs 8060S `12.15 ms` -> `~19.6 ms` + `2.0 ms` draft = `21.6 ms/round`.
  - At 45% hot (`tok_embd` offloaded -> 40/512 hot) + MALL warm-cold hits: 8060S `~9.5 ms` -> `~18.9 ms/round`.
  - At `avg_accept = 4.5`: **`~210..240 tok/s`** ceiling (baseline: `~72..95 tok/s`).

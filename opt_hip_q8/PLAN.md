# Pure-HIP Strix Halo 8060S (`gfx1151`) Q8_0 & BF16 Optimization Ledger

## Experiment Ledger (Noise-Controlled A/B on `qwen4-35b-a3b-uncensored-q8`)

| Exp | Label | Lever Tested | SHORT T=0.0 (med 3) | SHORT T=1.0 (med 3) | 5.4K PF / Dec | 12.1K PF / Dec | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| 0 | `hip_q8_baseline` | Pure HIP baseline (`--max-batch 256`) | `48.14 tok/s` | `36.72 tok/s` | `685.8 / 47.90` | `685.9 / 48.50` | Baseline |
| 1 | `hip_q8_exp1_kernels` | Port 0-LDS Split-K=2 `Q8_0`/`BF16` MoE decode + scalar 0-LDS `Q8_0` prefill | `46.58 tok/s` | `35.74 tok/s` | `558.6 / 48.29` | `554.9 / 46.14` | **Split:** Keep decode (`183–204 GB/s` cold) & `BF16` CSR prefill; revert scalar `Q8_0` prefill (WMMA wins at `M=256`) |
| 2 | `hip_q8_exp2_bf16_hc_vec8` | `k_gemm_bf16_vec8_tile_splitk<1..8,4>` in `fc_gemv_q8_1` & `fc_gemv` (`17.08->2.62 ms` at `M=8`, `7.82->1.70 ms` at `M=2`), 8-warp swizzled `k_hc_up_pre_mix_bf16_tile<1..8>`, restore `Q8_0` WMMA prefill | `55.59 tok/s` (+15.5%) | `44.91 tok/s` (+22.3%) | `692.3 / 68.15` (+42.3% dec) | `696.5 / 60.91` (+25.6% dec) | **KEEP** (`verify_t_ms[8]: 66.04 -> 50.04 ms`, `-24.2%`!) |
| 2b | *(microbench rejected)* | Fused `k_hip_moe_wmma_gu_q8_0` (`152` VGPRs, `9` waves/SIMD) | — | — | `PF MoE 189.9 -> 248.7 ms` | — | **REVERT** (occupancy drop + W_gate/W_up L2 thrash) |
| 3 | `hip_q8_exp3_wmma_prefill` | 128-bit `global_load_b128` (`__builtin_memcpy`) across all 4 Q8_0 WMMA kernels + 2-block `K=64` LDS + L2-swapped `(M,N)` grid (`attn_qkv_gate 41.4->17.6 ms`, `22.0 TF/s`) + native RDNA 3.5 `k_hip_wmma_dense_bf16` & zero-barrier `smalln` (`hc_down 30.2->12.1 ms`, `hc_up 18.0->10.8 ms`) | **`57.01 tok/s`** (+18.4%, peak `61.63`) | `44.46 tok/s` (+21.1%) | `789.6 / 66.66` (+15.1% PF) | `797.1 / 63.83` (+16.2% PF) | **KEEP** (non-MoE `M=256`: `120.6 -> 61.6 ms`, `1.96x`!) |
| 4 | `hip_q8_exp4_maxbatch512` | `--max-batch 512` on pure-HIP launch branch (`+0.24 GiB` RAM, fills `16x16` MoE WMMA tiles `8/16 -> 16/16`) | `55.49 tok/s` | **`45.81 tok/s`** (+24.8%) | **`872.6` / `63.66`** (+27.2% PF) | **`872.7` / `58.33`** (+27.2% PF) | **KEEP** (`last_verify_ms: 26.38 ms`, `39.79 / 116 GiB`) |
| 5 | `adapt_gamma` live check | `1.30` (default) vs `1.15` vs `1.00` on warm Rust coding `T=0.0` + `T=1.0` | **`71.54 tok/s`** (peak **`75.14`**) at `1.30` | **`47.20 tok/s`** (peak `53.72`) at `1.30` | — | — | **KEEP `1.30`** (best on coding `T=0.0`, added explicitly to pure-HIP launch script) |

## Verification & Qualification
- **Strict GPU unit tests (`cargo test --release --features hip`):** **13/13 PASS** (0 spills on all new kernels):
  - `Q8_0` decode `M=1` (`max_res_err=0.0052`, `max_xn_err=0.000003`), `M=8` (`max_res_err=0.0238`, `max_xn_err=0.000003`), prefill `M=40` (`cnt=25>16`, `max_res_err=0.0178`)
  - `BF16` decode `M=1` (`max_res_err=0.000034`, `max_xn_err=0.000001`), `M=8` (`max_res_err=0.000038`, `max_xn_err=0.000001`), prefill `M=40` (`max_res_err=0.000027`)
  - `BF16` HC `hc_down_inject` (`[260,8192]`) & `hc_up_pre_mix` (`[8192,256]`) `M=1,2,8`: `hc_down_err=0.000031`, `hc_up_err=0.000000`
  - Native BF16 WMMA dense (`smalln 40x260x512` `max_err=0.004477`, `largeN 70x1024x256` `max_err=0.003546`) & Q8_0 WMMA dense (`smalln` `0.012198`, `largeN` `0.014326`)
  - Native QSA sparse attention (`err_f16=0.000002`, `err_q8=0.000036`)
- **All 3 targets built cleanly:** `cargo check --release` (`cuda`), `cargo build --release --features hip` (`/opt/ferrence/bin/ferrence-hip`), `cargo build --release --features hybrid` (`/opt/ferrence/bin/ferrence-hybrid`).
- **Live 56.5K QSA Needle-in-a-Haystack (`prompt=56,508 tok`):** **`837.7 tok/s` prefill** (`67.9 s` total), exact match `OMEGA-4927`.
- **Greedy sanity (`17 * 23`):** exact `391`.

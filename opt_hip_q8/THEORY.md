# Strix Halo Radeon 8060S (`gfx1151`) Pure-HIP Q8_0 / BF16 Roofline Analysis

## Hardware Parameters (Measured on `.242`)
- **GPU:** AMD Radeon 8060S (`gfx1151`, RDNA 3.5, 40 CUs / 20 WGPs, Wave32, 32 MiB MALL, 2 MiB L2)
- **Memory:** 128 GB unified LPDDR5X (114–116 GiB GPU pool), **238 GB/s** measured streaming bandwidth
- **Compute:** ~59 TFLOP/s peak RDNA 3.5 `16x16x16` FP16/BF16/INT8 WMMA
- **Stack:** ROCm 10.2 / LLVM 24, pure HIP (`ferrence-hip`), RTX 4080 TB5 eGPU disconnected

## Model Footprint (`qwen4-35b-a3b-uncensored-q8`)
- 40 layers (30 GDN + 10 FullAttn with native QSA top-512), 256 experts (`top_k = 8`, `inter = 512`, `embd = 2048`)
- **Non-MoE per step (`M=1..8`):** `~2.33 GB`
  - `hc_attn/ffn_down_inject` (`BF16 [260, 8192]` × 80): `340.8 MB`
  - `hc_attn/ffn_up` (`BF16 [8192, 256]` × 80): `335.5 MB`
  - `attn_qkv_gate` (`Q8_0 [12288, 2048]` × 30): `802.2 MB`
  - `ssm_out` + `attn_output` (`Q8_0 [2048, 4096]` × 40): `356.5 MB`
  - `attn_q` (`Q8_0 [8192, 2048]` × 10): `178.3 MB`
  - `output.weight` (`Q8_0 [248320, 2048]` × 1): `540.3 MB`
  - `router` (`F32`, `83.9 MB`), `shexp` (`Q8_0`, `133.7 MB`), `attn_k/v`, `ssm_beta_alpha`, QSA `q/k_proj`, GDN state (`125.8 MB`)
- **MoE active weights (`Q8_0`, `3.342 MB/expert`):**
  - `M=1` (`8` experts/layer): `1.07 GB` -> `3.40 GB` total -> `14.3 ms` (`70.0 tok/s` AR ceiling)
  - `M=2` (`~15.5` unique experts/layer): `2.07 GB` -> `4.40 GB` total -> `18.5 ms` verify ceiling
  - `M=5` (`~32` unique experts/layer): `4.28 GB` -> `6.61 GB` total -> `27.8 ms` verify + `1.7 ms` draft = `29.5 ms` -> **`74.6 tok/s`** at `acc=2.2`, **`88.1 tok/s`** at `acc=2.6`
  - `M=8` (`~50` unique experts/layer): `6.68 GB` -> `9.01 GB` total -> `37.9 ms` verify ceiling
- **Prefill bandwidth ceiling:**
  - All 256 experts × 40 layers = `34.23 GB` MoE + `~2.3 GB` dense = `36.5 GB` / chunk
  - At `M=256`: `36.5 GB / 238 GB/s = 153 ms` -> **`1,670 tok/s`** bandwidth ceiling (plus ~50–60 ms compute/attn/GDN -> ~`1,100–1,200 tok/s` practical ceiling)
  - At `M=512`: `36.5 GB` amortized across `512` tokens (`16` tokens/expert = full `16x16` WMMA tiles instead of half-empty `8/16`) -> **`~3,340 tok/s`** pure bandwidth ceiling (compute/attention-bound around ~`1,000–1,300 tok/s`)

## Cold-Cache LPDDR5X Operator Bottleneck Discovery
Direct cold-cache profiling (1.2 GB weight pool >> 32 MiB MALL) revealed why baseline pure-HIP `Q8_0` decode was trapped at `48.14 tok/s`:
1. **`hc_down_inject` (`BF16 [260, 8192]` × 80) via `fc_gemv_q8_1`:** fell straight into untiled scalar `k_gemv<<<(65, M)>>>`, burning **`7.82 ms` (`43.6 GB/s`) at `M=2`** and **`17.08 ms` (`19.9 GB/s`) at `M=8`**! This steepened `verify_t_ms` (`38.0 -> 66.0 ms`), trapping `verify_m=auto` at `M=2` for 61% of rounds.
2. **`hc_up_pre_mix` (`BF16 [8192, 256]` × 80):** 4-warp unswizzled loads on 512 B power-of-2 row stride hit only **`78.4 GB/s` (`4.28 ms`) at `M=8`**.
3. **Prefill `M=256` non-MoE (`120.6 ms`):**
   - `hc_down` (`30.17 ms`) and `hc_up` (`18.00 ms`) copied `BF16 -> FP16` and called hipBLAS (`2.89–4.77 TFLOP/s`).
   - `k_hip_wmma_dense_q8_0` and `k_hip_moe_wmma_proj/dn<Q8_0>` issued 16 scalar `uint16_t` loads + shifts + ORs per Q8_0 block, and dense WMMA walked `N` before `M` (`(N/64, M/64)`), evicting `26.7 MB` of `attn_qkv_gate` weights from L2 between `M`-tiles (`41.38 ms`, `9.34 TFLOP/s`).

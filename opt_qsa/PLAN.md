# Native Qwen4 QSA Sparse Attention (`top_k = 2048` = `512 × 4-token blocks`) in Ferrence

## Goal & Theoretical Diagnosis
- **Bottleneck:** At 61K context on `.242` (RTX 4080 16 GB TB5 + Strix Halo 8060S 128 GB), dense Q8_0 KV FlashAttention scanned all `61,000` KV rows × 10 FullAttn layers (`~664 MiB` KV traffic/verify pass), adding `~14–15 ms/step` to decode and $O(N^2)$ overhead to long-context prefill.
- **Native Qwen4 Mechanism (verified 0-ULP against Loom `.loom` kernels):** Every Qwen4 GGUF (`BF16`, `Q8_0`, `Q4_K`, `177B`) ships native QSA indexer weights (`blk.L.indexer.{q_proj,k_proj,q_norm,k_norm}`, 4 Q heads × 128 dims, 1 K head × 128 dims, `top_k = 2048` = `512` 4-token blocks).
  - Attend to **at most 2,051 tokens** (`512 × 4` selected blocks + `0..3` trailing tokens) regardless of context length (`61K → 256K`), giving **$O(1)$ decode attention traffic (`2.2 MiB/layer`)** and **$O(N)$ prefill attention**.
  - Below `2,051` tokens (`complete_blocks <= 512`), fall back directly to exact dense FlashAttention with zero overhead.

## Architecture Implemented
- **`cuda/qsa_ops.cuh` (portable CUDA `sm_89/sm_120` + AMD HIP `gfx1151` Wave32):**
  - `k_qsa_prep_q_and_pool_k` + `k_qsa_commit_raw_tail`: RMSNorm + NeoX partial IMRoPE (64 dims) -> BF16 for 4 indexer Q heads; 4-token raw-K mean pooling -> RMSNorm -> NeoX partial IMRoPE at first member's `(t, y, x)` coordinate -> BF16 `idx_k_cache`. Uses a rollback-safe 16-slot raw-K + pos ring (zero rollback copy needed for DFlash2 `M <= 8` verify).
  - `k_qsa_score_blocks`: 16-query shared-memory cooperative tile (`16 KiB`) streaming `idx_k_cache` once via coalesced `uint2` BF16 loads (`score[b] = sum_{h=0..3} max(0, dot(q[h], k[b]))`).
  - `k_qsa_select_top512`: 4-pass 256-bin shared-memory radix threshold + deterministic ascending-order Hillis-Steele compaction (earliest block index breaks ties; zero warp-ballot portability issues).
  - `k_attn_gqa_splitk_qsa_p1`: Cooperative `BK=8` (2 selected 4-token blocks per LDS load) sparse GQA FlashAttention for both FP16 and Q8_0 KV, supporting `n_splits=32` (`USE_DPOS` static CUDA Graph safe via runtime cutoff) and `n_splits=1` `DIRECT_OUT` for `M >= 32` prefill.
- **Rust Wiring (`src/gguf.rs`, `src/ffi.rs`, `src/weights.rs`, `src/engine.rs`, `src/hybrid.rs`):**
  - Fused `idx_qk_proj` via `GpuTensor::load_concat` (single GEMV/GEMM per layer, `25 MiB` weights on 35B, `37.5 MiB` on 177B).
  - Exact BF16 `idx_k_cache` (`160 MiB` on 35B, `192 MiB` on 177B for 256K ctx) accounted for in `load_hybrid` auto-VRAM budget; zero hot experts dropped on pinned BF16 (`30/256`).
  - Full support for `USE_DPOS` CUDA Graphs, C2 dual-slot split, Vision IMRoPE + post-image `rope_delta`, prefix-cache `snapshot_prefix`/`restore_prefix` (including `ckpt-fast` ring restoration), and `FERRENCE_NO_QSA=1` kill switch.

## Verification & Results (`.242`, `no_rebalance=true`, `gamma=1.30`, 61K ctx)
- **Unit Tests (`test_qsa_indexer_and_sparse_attn_e2e`):** 20/20 PASS on CUDA/Hybrid AND AMD HIP Wave32 (`idx_k_cache` after `M=8` rollback: `99.71%–99.91%` exact BF16, `<=1 ULP` `99.96%–99.99%`; 100.00% bit-exact top-512 block set + tie-breaking; sparse GQA `err_f16 = 0.000002`, `err_q8 = 0.000036`).
- **Live 61K Benchmarks (`opt_qsa/ledger_qsa.jsonl`):**
  - `qwen4-35b-a3b-uncensored-q8` (`VRAM free = 403 MiB`):
    - 61K `T=0.0`: `75.22 → 107.87 tok/s` (`+43.4%`, needle `OMEGA-4927 = True`)
    - 61K `T=1.0`: `82.23 → 102.68 tok/s` (`+24.9%`, step speed `+35.8%`)
    - 61K prefill: `1,129.3 → 1,264.1 tok/s` (`54.05s → 48.28s`, `+11.9%`)
  - `qwen4-35b-a3b-bf16` (`VRAM free = 281 MiB` pre-Vision, `211 MiB` post-Vision):
    - 61K `T=0.0`: `52.94 → 75.16 tok/s` (`+42.0%`, needle `OMEGA-4927 = True`)
    - 61K `T=1.0`: `70.50 → 78.59 tok/s` (`+11.5%`)
    - 61K prefill: `717.6 → 731.0 tok/s` (`85.05s → 83.50s`, `+1.9%`)
    - Live Vision (`128x128` red square on blue) + multi-turn follow-up: PASS.

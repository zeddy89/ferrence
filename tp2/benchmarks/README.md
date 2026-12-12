# Single-user Ferrence performance on the RTX 5080 and RTX 4080

For the latest results see [the 168-request comparison, Basalt workloads and quality checks](verification.md).

These measurements cover the first TP2 optimization pass. The [DFlash2 follow-up](dflash.md) measures the subsequent changes to proposal selection and verification.

The biggest improvement was in long conversations. A 16-token follow-up after a roughly 90K-token prompt needed **65 ms of prompt processing**, down from 394 ms. Cold prefill rose **16–17%**, and single-user decode improved **2–3%** on the main workloads.

## Measured results

[Main comparison](final.jsonl) · [Forced spill comparison](spill.jsonl) · [Comparison script](../scripts/compare_tp2.py)

| Single-user measurement | Baseline | Optimized | Change | Pairs |
|---|---:|---:|---:|---:|
| Code decode, greedy | 546.0 tok/s | 563.5 tok/s | +3.2% | 3 |
| Prose decode, greedy | 347.1 tok/s | 357.6 tok/s | +3.0% | 3 |
| Math decode, greedy | 469.5 tok/s | 484.2 tok/s | +3.1% | 3 |
| Code decode, temperature 0.6 | 555.5 tok/s | 574.6 tok/s | +3.4% | 3 |
| Decode after 17,107 tokens | 362.1 tok/s | 371.3 tok/s | +2.6% | 3 |
| Decode after 89,984 tokens | 282.6 tok/s | 288.1 tok/s | +2.0% | 1 |
| Cold prefill, 17,107 tokens | 6,296 tok/s | 7,391 tok/s | +17.4% | 3 |
| Cold prefill, 89,984 tokens | 4,220 tok/s | 4,886 tok/s | +15.8% | 1 |
| Process 16 new tokens at 17K | 124.8 ms | 58.7 ms | −53.0% | 3 |
| Process 16 new tokens at 90K | 393.5 ms | 65.1 ms | −83.5% | 1 |
| Rewind to a live checkpoint at 90K, one new token | 364.1 ms | 40.7 ms | −88.8% | 1 |
| Restore an evicted GPU prefix from RAM at 90K, one new token | 72.3 ms | 72.4 ms | +0.2% | 1 |

Each three-pair row shows the median for each build. Percentages use unrounded times and rates. The 90K case is one paired observation. Processing its cold prompt saved 2.91 seconds. The full follow-up request, including 48 output tokens, took 245 ms instead of 576 ms. Full cache restores were essentially flat, and small cold prompts showed mixed results. The benchmark uses synthetic completions, so performance on tool calls and interactive chats can vary with draft acceptance.

## What passed

- Returned text hashes, token counts, cache behavior and finish reasons matched in **33/33** main comparisons and **9/9** forced-spill comparisons including warmups. The spill case used a 5,879-token prompt with 4,096 tokens resident on the GPU and exercised both rewind and full restore.
- All 14 Rust tests passed in release mode. Both GPUs passed the FP4 tests for all 256 single-byte pairs and 65,536 grouped inputs, including signed zero.
- The dual-GPU reduction test verified both ranks after 96 consecutive exchanges each at 512, 256, 511, mixed and 512 tokens. The last 512-token measurement dropped from 372 to 234 microseconds per exchange. Both the original and overlapping paths returned exact expected values.
- These tests cover the deployed CUDA TP2 mode. The HIP and pipeline backends, concurrent client throughput and a fully populated 1M context were outside the measurements.

## Environment and method

The [baseline commit](https://github.com/zeddy89/ferrence/commit/0fc45cb6e5689d0c582816f8ac4b7f0c0c96805b) captures the TP2 build inputs used before optimization. The [performance commit](https://github.com/zeddy89/ferrence/commit/ed6c09558bdbb535f1ffbdc3a2cf52dd142db003) contains the changes and test harness. Both use the standalone TP2 crate. The JSONL files identify the baseline by its path at measurement time.

- The host used a Ryzen 9 7950X3D, 61 GiB RAM, an RTX 5080 and an RTX 4080 with 16 GB each, NVIDIA driver 620.70.10, CUDA 13.4.92 and Cargo 1.100.1. CUDA reported no direct peer access. The original and optimized binaries used the existing clock settings. Clocks were free to vary.
- Both ran Qwen4-35B-A3B NVFP4 with the Q8_0 DFlash2 draft, 98,304 draft vocabulary entries, TP=2, BF16 communication, Q8 KV, 512-token prefill batches, adaptive verification with gamma 1.15, 24,576 MiB prefix budget and 8 available slots. The client sent one request at a time over loopback. No user prompts were replayed.
- The principal test retained the 1,048,576-token limit with 262,144 rows in VRAM. The largest measured prompt fit in VRAM. The spill test lowered the boundary to 4,096 and the context limit to 16,384, using a fixed verification width of four to exercise both sides of the boundary at low cost.
- Prefill rate is newly processed tokens divided by server prompt time, including checkpoint work. For tiny follow-ups the table reports prompt time in milliseconds. Decode is generated tokens after the first divided by server decode time. Full HTTP times are recorded separately. Warmup is excluded from the speed table.
- The comparison checks returned text SHA-256, prompt and generated token counts, cache mode and length, temperature, finish reason and request order. The test checks agreement between builds. It does not establish determinism across different request histories or bitwise equivalence of all logits. For example, the baseline build itself produced different code continuations on its first and second repetitions.

## Implementation

1. On this pair of GPUs, large BF16 prefill reductions pass through pinned host memory. [The exchange](../cuda/tp_p2p.cu) divides each buffer into four stripes. CUDA events order each read behind the other rank's write, and the next stripe travels in the opposite direction concurrently. Small batches and direct peer links keep the original path. Set `FERRENCE_NO_PF_PIPELINE=1` to isolate this change.
2. [Intermediate prompt batches](../src/tp_engine.rs) of at least 16 tokens stop after the last layer stores KV or updates recurrent state. The last output projection, expert computation and two reductions have no downstream user for these batches. The final logits pass and speculative verification keep all layers.
3. [KV checkpoints](../src/kv_snapshot.rs) share immutable rows within a live session. They copy the new suffix and may recopy one short tail to limit fragmentation. Recurrent state and the draft ring still have separate snapshots. Weak references allow eviction. The LRU charges the full logical size of every snapshot, so reported cache usage can exceed actual allocation.
4. [The MoE gate/up projection](../cuda/gemv.cu) packs each activation once while grouping experts and reuses the down-projection scratch space until that step starts. Verification launches at most one group per route. The FP8 hyper-connection projection applies SiLU in its final reduction. [The RTX 4080 code](../cuda/basalt_kernels.cuh) expands packed E2M1 weights in registers, keeping native conversion on the 5080.
5. [DFlash2 rollback](../src/tp_engine.rs) uses one CUDA graph launch per rank for a full commit or 1–7 accepted rows. `FERRENCE_NO_ROLLBACK_GRAPHS=1` selects the original eager rollback. The `--no-graphs` path also uses eager rollback.

These measurements compare the complete set of changes. They do not isolate the contribution of every kernel.

## Reproduction

To check the recorded pairs without loading any models, run these commands from the repository root.

```bash
cd tp2
python3 scripts/compare_tp2.py benchmarks/final.jsonl
python3 scripts/compare_tp2.py benchmarks/spill.jsonl
```

To collect new data, use an idle CUDA host with both GPUs available. Run the rest of the commands in the same Bash session inside `tp2/` with the baseline commit available locally. The harness launches each binary on loopback and leaves service management to the operator. Use fresh output paths on every run.

```bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
work=$(mktemp -d)
git -C .. archive 0fc45cb6e5689d0c582816f8ac4b7f0c0c96805b:tp2 | tar -x -C "$work"
cargo build --manifest-path "$work/Cargo.toml" --locked --release --target-dir "$work/target"
base="$work/target/release/ferrence"
mkdir -p "$work/candidate" target
git -C .. archive ed6c09558bdbb535f1ffbdc3a2cf52dd142db003:tp2 | tar -x -C "$work/candidate"
cargo build --manifest-path "$work/candidate/Cargo.toml" --locked --release --target-dir "$work/candidate/target"
cargo test --manifest-path "$work/candidate/Cargo.toml" --locked --release --target-dir "$work/candidate/target"
candidate="$work/candidate/target/release/ferrence"

flags=(-O3 --use_fast_math -std=c++17 -Icuda -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120a,code=sm_120a)
nvcc "${flags[@]}" scripts/test_fp4_unpack.cu -o target/test_fp4_unpack
target/test_fp4_unpack 0
target/test_fp4_unpack 1
nvcc "${flags[@]}" scripts/test_tp_prefill.cu -o target/test_tp_prefill
FERRENCE_NO_PF_PIPELINE=1 target/test_tp_prefill
target/test_tp_prefill

models=(--model /models/basalt/Qwen4-35B-A3B-NVFP4.basalt --dflash /models/dflash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf)
python3 scripts/bench_tp2.py "${models[@]}" --output "$work/repeat.jsonl" --sample --long-rows 3660 "$base" "$candidate"
python3 scripts/compare_tp2.py --baseline "$base" "$work/repeat.jsonl"
FERRENCE_KV_VRAM_CTX=4096 python3 scripts/bench_tp2.py "${models[@]}" --port 18091 --output "$work/repeat-spill.jsonl" --ctx 16384 --rows 250 --reps 1 --tokens 64 --verify 4 "$candidate" "$base"
python3 scripts/compare_tp2.py --baseline "$base" "$work/repeat-spill.jsonl"
```

The hashes below identify the two executables used for the recorded comparisons. Compiler and environment changes can affect the hashes of new builds.

| Linux executable | SHA-256 |
|---|---|
| Baseline | `3b3ed2b9ebaf9319c4af9b2e85c5229a00ef93ba58123697ff61e5a35895f7c7` |
| Optimized | `432a39f668d26d8f93612a7bd54091e8a5f15db6945661bf3d7aab7a60df3507` |

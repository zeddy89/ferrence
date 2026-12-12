# Single-user inference on Radeon 8060S

This is the native HIP engine on one Strix Halo APU. The workload is Qwen4-35B-A3B serving one request at a time with DFlash2, INT8 KV, automatic verification and a 98,304-token drafter shortlist. These numbers compare master at `4de697f` with the optimized build at `d293e94` on the same machine. Later changes are measured separately. The discrete GPU did no work for either build.

[Reproduce the runs](reproduce.md) · [Per-workload data and controls](results/README.md) · [Successful and rejected experiments](experiments.md)

## What changed for one user

File edits saw the largest decode gains. The copy drafter can find the source passage again after a change and reuse a consistent replacement it has seen twice. The target still verifies each proposal. Removing the three edit tasks leaves a decode gain of 7.0% on Q4, 6.1% on Q5 and 9.0% on Q8.

Each row covers 40 matched requests per build, with four 17,129-token inventory prompts among them. Decode is pooled across measured outputs. Long prefill is the median for those four prompts and long decode pools their outputs. Wall time is the sum for all 40 requests. The arrows go from master to the candidate.

| Weights | Decode tok/s | Change | Long prefill tok/s | Change | Long decode tok/s | Wall s | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 | 89.0 → 100.6 | +13.1% | 1,056 → 1,434 | +35.8% | 85.6 → 91.3 | 238.0 → 201.2 | −15.5% |
| Q5 | 87.0 → 97.0 | +11.5% | 914 → 1,471 | +61.0% | 80.0 → 80.5 | 256.0 → 204.9 | −20.0% |
| Q8 | 76.2 → 87.2 | +14.3% | 1,035 → 1,481 | +43.1% | 72.9 → 85.6 | 268.0 → 223.0 | −16.8% |

[Prompt processing](results/README.md#prefill-by-request) was faster in 116 of 120 comparisons. On Q5 it accounted for 33.24 of the 51.08 seconds saved. The long prompt took a median of **11.65 seconds**, down from 18.75 seconds. Median time to receive the entire response fell from 25.11 to 18.31 seconds. Long decode alone was nearly flat. Some short responses slowed down. For the loop fix and invoice together, Q4 and Q8 decoded 3.9% and 6.0% more slowly. The eight short responses on each model still took about three seconds in total.

The two orders, master first and candidate first, agree on the direction of the pooled speed change for all three quants. Repeating a few prompts does not measure the range of possible real workloads. The [full breakdown](results/README.md) includes exact reply counts, thermal samples and the effect of excluding edits.

A [streaming test on Q5](results/README.md#streaming-latency) measured what the client saw. The median time to first output across five requests fell from 288 to 142 ms. In the conversation without thinking, the first answer text arrived after 142 ms. The standard chat spent the whole 512-token budget on reasoning on both builds. In the inventory task the first text arrived 7.15 seconds sooner, even though the subsequent decode was slower on this run.

### One million tokens

On Q5, processing a **1,034,617-token** inventory and generating 256 tokens took **16 min 08 s**, down from **34 min 53 s**. Both replies started with the correct audit passphrase from a third of the way into the inventory. Both reached the token budget and produced different continuations. [Request records](results/million.jsonl) · [Settings and commands](reproduce.md#additional-controls)

| Metric | Master | Candidate | Change |
|---|---:|---:|---:|
| Prefill tok/s | 495.84 | 1,072.70 | +116.3% |
| Prefill seconds | 2,086.59 | 964.50 | −53.8% |
| Decode tok/s | 40.15 | 75.44 | +87.9% |
| Committed tokens per round | 2.22 | 2.77 | +25.0% |
| Elapsed decode ms per round | 55.22 | 36.74 | −33.5% |

This is **one matched pair**, master first, with a 1,048,576-token capacity, batch 1,536, a static verify timing table, automatic width and a warm embedding mapping. The first 262,144 KV positions used the device allocation and the rest used mapped host memory. These buffers share the APU's physical RAM. Neither run had a major page fault. Median busy GPU clocks were 2,732 and 2,453 MHz respectively. Both had a median reported temperature of 70 °C.

Master took 115 rounds and accepted 36.18% of drafts. The candidate took 92 rounds and accepted 45.53%. One candidate round used copy drafting. Both lower round latency and higher acceptance contributed. The size of the decode gain depends on the continuation. One retrieval check does not measure general long-document accuracy.

A second [retrieval test with 311,499 input tokens](results/README.md#retrieval-past-the-kv-split) asked for three codes in a different order from their appearance. The last code in the input lay beyond the resident KV boundary. All six runs returned exactly the requested codes. Prefill throughput rose 66.4% on Q4, 80.0% on Q5 and 77.7% on Q8.

### DFlash2 and adaptive verification

| Weights | Rounds | Mean verification width | Copy rounds | Committed tokens per round | Accepted drafts |
|---|---:|---:|---:|---:|---:|
| Q4 | 5,820 → 5,286 | 4.32 → 4.53 | 960 → 689 | 2.54 → 2.81 | 46.35% → 51.18% |
| Q5 | 5,761 → 5,289 | 4.35 → 4.52 | 1,062 → 723 | 2.57 → 2.79 | 46.85% → 51.03% |
| Q8 | 5,947 → 5,283 | 4.04 → 4.27 | 939 → 596 | 2.49 → 2.81 | 49.01% → 55.35% |

One position per round is guaranteed by the target. A width of eight tests seven drafts. These counts include the copy path. During Q5 edits the verifier committed 5.38 positions per round, up from 3.68. In conversation that change was much smaller at 1.82 to 1.88. This is why the mix of requests matters.

The runner keeps the live timing table and gamma 1.15. A larger gamma raised acceptance in a separate test but reduced committed tokens per second. The [experiment log](experiments.md#decode-speculation-and-graph-scheduling) also covers shorter shortlists, conditional ranking, branch verification, copy thresholds and wider verification. The engine now batches recovery for the committed prefix, including full acceptance. It limits commits by the first stop and the remaining generation budget.

To separate kernel cost from changes in acceptance, I [replayed the same draft tokens, widths and committed prefixes](results/README.md#same-decisions-at-every-round). All 30 paired requests decoded faster. At that fixed workload, the improvement was 4.04% on Q4, 3.85% on Q5 and 3.64% on Q8.

For repeatable greedy comparisons, [freeze only the timing estimates](results/README.md#static-timing-with-variable-widths). The candidate repeated 27/27 replies to identical inputs within a process. Decode still improved 8.1–10.4% over master, with much of that gain on edit tasks.

### Task checks and numerical agreement

Both builds returned the requested Python loop and TOML file exactly in all 12 trials per task. They also returned all required lines for both longer edits. [Checking the entire answer](quality.md#edit-formatting) revealed extra formatting and text. Only 1 of 12 Python file edits on master and 4 of 12 on the candidate returned just the requested code. Both found the embedded passphrase in 12 of 12 long prompts. They returned valid UTF-8. Both **failed all 12 strict invoice JSON checks**. The paid IDs and total were correct after removing Markdown fences. The default chat and Rust cases spent the 512-token budget on reasoning in both builds. The non-thinking chat variant returned visible answers. At a [4,096-token limit on Q5](results/README.md#longer-answers-on-q5), both builds returned working Unicode distance functions. The candidate ran out of room during its unit tests. Master finished with some incorrect test expectations.

Only **36 of 120** live replies matched master exactly, counting text, reasoning, length and finish reason. Master uses atomic additions in expert prefill, and its own outputs vary. Adaptive scheduling can also change which tokens the target processes together. The optimized path sums experts in routing order. On identical requests, master matched itself on [56 of 168 repeat pairs](results/README.md#how-repeatable-are-the-replies) and the candidate matched itself on 93 of 168. The comparisons below isolate arithmetic changes from changing text.

- With the same input tokens and verification schedule, the optimized engine agreed byte for byte with the [ordered control](reproduce.md#numerical-controls) on Q4, Q5 and Q8. Each comparison covered 498 rows of 248,320 FP32 target logits, draft IDs, confidences and predicted tokens. This also checks rows that were later discarded.
- On [four short prompts](results/README.md#short-prompts-against-unmodified-master) below the grouped prefill threshold, all 24 measured replies matched unmodified master exactly with verification fixed at eight and copy drafting off. Decode improved by 1.4–2.4% and median prompt time increased by less than a millisecond.
- In [fixed-width HTTP serving](results/README.md#fixed-width-serving) with copy drafting disabled, all 30 ordered comparisons returned identical replies. With the same verification work and outputs, decode rose by 3.2% on Q4, 3.0% on Q5 and 2.8% on Q8.
- Two [extended Q5 comparisons](quality.md#ordered-replay-hashes) matched across 756 rows each. The longest prompts were 36,947 and 267,457 tokens. The latter crossed the 262,144-token boundary into mapped host KV. In each case the control collected the full draft history. These comparisons include the first request after loading. The [first-call race](experiments.md#first-request-mismatch) had to be fixed before they passed.
- An [independent check with master's kernels](quality.md#ordered-replay-hashes) forced router order by running the original expert projection once per slot. All 1,494 rows across Q4, Q5 and Q8 matched byte for byte, including draft IDs and confidences.
- The ordered control contains prefill and ring fixes. It isolates the effects of later changes. [Master against itself](quality.md#replaying-identical-token-blocks) changed 38–45 top predictions in 261 grouped-prefill verification rows per quant. The candidate changed 36–50 against master. The same 237 short-prompt rows matched exactly across all comparisons.

In the [fixed-text quality tests](quality.md), the Q4 model assigned slightly lower probability to the small set of expected answers. Average loss rose by 0.0046 nats per token, above all six baseline passes. On 5,606 Rust and documentation tokens it fell by 0.0022. The results for Q5 were also mixed. Q8 loss fell on both sets. All six paired intervals included zero. A [separate BF16 check](quality.md#assistant-tokens-against-bf16) covered 45,424 assistant positions per quant. The paired intervals for top prediction agreement, KL divergence and relative perplexity all included zero change.

## Where the time goes

**Decode is primarily limited by weight traffic in unified memory.** The installed memory configuration implies 256 GB/s at the pins. The 256 MiB streaming-copy test measured 214 GB/s counting both reads and writes. On the original build, selected dense and grouped expert projection kernels ran close to this rate. Their combined dispatch times accounted for 58–70% of the measured M=8 interval.

| Master at M=8 | Selected projections, ms | Share of elapsed | Request volume per step, GB | Effective GB/s | Time outside GPU kernels, ms |
|---|---:|---:|---:|---:|---:|
| Q4 | 20.085 | 58.2% | 4.053 | 207.3 | 2.367 |
| Q5 | 24.989 | 70.2% | 5.118 | 208.5 | 2.257 |
| Q8 | 28.692 | 67.3% | 5.986 | 215.5 | 2.277 |

Each replay starts at 512 context tokens, verifies eight inputs and retains four. The timing pass measured 15 complete intervals after warm-up. A separate serialized pass counted ten rounds with warm-ups. The [profile helper](../../scripts/profile_strix.py) groups the same expert, direct Q6_K and tiled DP4A kernels in each. It multiplies the GCEA read and write request counts by 32 bytes, calibrated with the copy test, and divides by their combined kernel duration. These are cache-side requests. Values above the copy result can occur. The counters do not give a direct reading of physical DRAM traffic. The profiler advised a different clock preset for stable counter collection, so treat rates as diagnostic.

On Q5 the profiler measured the memory unit busy for [94% of the time](results/README.md#memory-activity) in the selected projections, including stalls.

A [controlled reuse test](results/README.md#weight-reuse-at-fixed-work) kept the arithmetic and output bits fixed. Repeatedly reading one matrix instead of 52 identical copies shortened Q5 gate/up from 337.5 to 102.0 µs. Q8 went from 534.4 to 90.7 µs. This isolates the effect of weight locality. Sharing distinct experts this way would change the model.

Time outside the union of kernel intervals includes transfers, the host and profiling overhead. These gaps total about 5–7% of elapsed replay time. A separate test with the [alternate runtime](results/README.md#alternate-hip-runtime) improved Q5 decode by 4.7% on six identical replies. Most of the time still went into GPU kernels. Joining both stages into a single HIP graph for M=2 through 8 saved about 1.5% in matched serving tests.

At fixed work, the [320-round control](results/README.md#controlled-verifier-latency) measured a 1.6–2.3% drop in the sum of median verify and rollback times. Dispatch traces show 50 fewer kernels per round on every quant. In Q5 the selected projections still account for 70.7% of the optimized interval.

**Prefill has different limits.** Many prompt rows reuse the same weights. Conversion, tiled matrix operations, reductions and sparse attention take a larger share. For example, the original Q5 batch of 512 spent 97 ms in one dense FP16 WMMA kernel family and 189 ms in grouped expert projections out of 491 ms elapsed. [Those projection kernels](results/README.md#q5-prefill-traffic) saved 127 ms while reducing cache-side requests from 99.83 to 44.43 GB. Reusing activations in local data share, changing the Q6_K conversion path, preserving the reduction order when fusing the mixer and skipping the unused last-layer output of intermediate batches produced much larger gains here. Long prompts also spend increasing time scoring and selecting sparse attention blocks.

AMD lists [the Radeon 8060S as RDNA 3.5 with 32 MiB of Infinity Cache and 2 MiB of L2](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html). A single replay interval requests several gigabytes across the selected projection kernels. The small firmware carveout on this machine is compatible with [AMD's description of GTT-backed allocations](https://rocm.docs.amd.com/en/latest/reference/system-optimization/rdna3-5.html). The firmware reservation and the dynamic aperture draw from the same physical memory.

### Changes after the main comparison

A [follow-up for `--no-graphs`](results/README.md#matching-dflash2-with-graphs-disabled) puts the drafter on the same fused kernels as graph capture. All three eager replays now match the original graph-enabled traces, including the draft confidences. The four-request Q5 check gained 1.4% versus the previous eager implementation.

For [decoding without a drafter](results/README.md#autoregressive-decoding), a single HIP graph now covers both stages on this APU. It also supports callers that need the full logits. Q5 gained 2.3% across eight matched requests.

[Changing the layout of expert tiles](results/README.md#expert-tiles-in-shared-memory) in shared memory gave a further 4.3% on Q4, 1.7% on Q5 and 0.9% on Q8 during prefill of the 17,129-token prompt. These are single-pair observations. All twelve responses and the three full logit replays matched the previous build.

## Single-user settings

For mixed requests, start with the Q5 configuration below. It uses the same generation settings as the primary measurements. Set `Q5` to the first Q5_K_M shard and `DRAFT` to the [Q8_0 drafter](results/models.sha256). Adjust the GPU index if necessary. The probe should show only the 8060S.

```bash
export PATH=/opt/rocm/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/lib
export HIP_ARCH=gfx1151 ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
cargo build --locked --release --no-default-features --features hip
target/release/ferrence --probe
target/release/ferrence --model "$Q5" --dflash "$DRAFT" \
    --draft-vocab 98304 --kv-quant q8 --max-ctx 65536 --max-batch 512 \
    --verify-m auto --adapt-gamma 1.15 --prefix-cache-mb 0 \
    --served-model-name strix --serve 127.0.0.1:18064
```

- Use temperature zero for comparisons. Keep HIP graphs, copy drafting and the adaptive timing table enabled. Leave 16-row copy verification off. The [wider verifier](experiments.md#decode-speculation-and-graph-scheduling) helped some edits and hurt others.
- For sustained long prompts with memory to spare, try `--max-batch 1536`. The CLI default is 256. In the [batch sweep](results/README.md#synthetic-prefill-by-batch-size), Q5 with 1,536 rows nearly matched 2,048 at 8,192 tokens and was faster at 6,144. Check memory use with the intended context size before increasing it. Batch boundaries can change generated text.
- The example disables prefix reuse so repeated prompts still measure prefill. For follow-ups with the same history, try `--prefix-cache-mb 4096`. Inspect the [cache hit and restore results](results/README.md#other-q5-settings) separately from cold prefill.
- For a long-lived server with enough memory, try `FERRENCE_PREFETCH_PLE=1` to warm the per-layer embeddings at load time. The [cold mapping tests](experiments.md#unified-memory-and-runtime) show the startup cost. The main measurements used a warm mapping on both sides.

## Hardware and scope

- Ryzen AI Max+ 395, integrated Radeon 8060S, gfx1151, 40 compute units with Wave32. The firmware reported eight 16 GiB LPDDR5 devices at 8,000 MT/s with a 32-bit data width each. Linux reported 123.5 GiB of system memory, 2 GiB reserved as VRAM and a 114 GiB GTT aperture. The APU shares system memory with the CPU.
- Fedora 45, Linux amdgpu 7.3.6-300.fc45.x86_64, ROCm 10.2.0, HIP 7.17.26434, AMD Clang 24.0.0git and Rust 1.100.0. Stock `libamdhip64` SHA-256 `5f6db6a4649a4f75d1a40f4a21fafa9e1448fdadc0c530726759af3c5dc8869e`.
- Single-architecture `hip` build, both pipeline stages resident on the 8060S. No host overflow for experts. The primary comparison used a 65,536-token context, maximum batch 512, graphs on, no prefix cache, temperature zero, gamma 1.15 and a 512-token generation cap. Mapped embeddings were warmed on both sides before measurement.
- The host retained its existing `high` clock policy. Frequency still varied under load. See [measurements by run order](results/README.md#order-and-clocks). No changes to power limits, firmware, clock settings or service configuration were needed.

## Compatibility and boundary checks

All five release builds and test binaries linked on the same Linux host. These are checks of the production code used for the main table. [Build commands](reproduce.md#other-backends). The CUDA toolkit was 13.5. The compiler and linker checks do not establish runtime behavior on an NVIDIA GPU.

| Feature | Additional checks |
|---|---|
| Native HIP, gfx1151 | 26 Rust tests passed. The standalone top-16, sparse selection, prefill and attention tests passed. The two opt-in model tests were run separately. |
| CUDA | 17 CPU tests passed. The binary links CUDA runtime and cuBLAS. |
| CUDA + HIP | 17 CPU tests and one hybrid placement test passed. Both runtimes linked. |
| Dual HIP, gfx1201 + gfx1151 | 17 CPU tests and one hybrid placement test passed. The dependency check found HIP and no CUDA runtime. |
| Dual HIP, gfx1151 for both stages | All 30 tests passed on the 8060S, including synthetic expert, routing, rebalance and DMA checks. This setup cannot measure inter-device transfers. |
| HIP, gfx1151 and gfx1201 in one binary | 17 CPU tests passed. The probe found the 8060S. The Strix specializations stay off in this build. |

In a [separate dual-device check](reproduce.md#other-backends), the R9700 handled hot experts and the 8060S handled cold experts. Three synthetic rebalance tests passed. They covered routing and weight movement at 256 and 512 experts, plus verification and prefill after swapping experts. Only the test fixtures changed to select the two physical devices. We did not benchmark hybrid serving.

A Q5 two-client smoke test added a request during decode and repeated the experiment with the 64- and 160-token limits swapped. Admission to the shared path was checked in the server log. With fixed width four and prompt copying disabled, the two concurrent pairs and their eight solo controls matched across builds. One of the four concurrent responses differed from its solo equivalent on both builds. All solo responses returned to their earlier hashes after each pair.

On the native Q5 server, requests with one through ten tokens of space left each generated exactly that many tokens and returned a length stop. The CLI received 2,041 prompt tokens at a 2,048-token limit. Asking for 12 more tokens yielded seven IDs with and without DFlash2. These checks exercise the final speculative window and the first token from prefill.

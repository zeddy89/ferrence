# Strix Halo tuning notes

See [the single-user results and commands](README.md) for the end-to-end comparison. This log records how each change was chosen. M means input tokens in one forward pass, including the current token for speculative verification. Q4, Q5 and Q8 below refer to the model variants. An individual layer can use several weight formats.

## Scope and controls

- The baseline is `4de697f`. Native path measurements use one visible 8060S and the stock HIP runtime unless stated. A separate runtime was compared using the same binaries. No settings for clocks, voltage or memory reservation were changed.
- Kernel timings below come from isolated sweeps on this GPU. Each arrow compares the same shape and inputs. The sweeps informed kernel selection. Some used prototype binaries. End-to-end gains cannot be added across rows. Use the checked-in benchmarks to quantify the combined effect.
- Discarded early incremental builds when their symbol tables showed that Cargo had reused a newer HIP object for an older source archive. Subsequent variants used fresh source directories, forced rebuilds of native inputs and checksums. Request pairs with the same executable hash are rejected by the harness. The original release baseline had a separate build.
- A repeat of the same baseline with the same token tape changed 18 and 23 target argmaxes on the 1,117 and 2,533 token prompts. It matched exactly on two short prompts. The grouped MoE down projection had atomic FP32 additions whose order varied between runs. The Strix prefill path gives each selected expert its own result in temporary space, then sums in top-k routing order. Two independent replays matched on all 498 rows. Initial 4,096 / 8,192 token Q5 rates were 996 / 985 before and 994 / 986 after ordering. This became the numerical control.
- Kept the packed quantized formats, KV representation, verification rule and FP32 reduction trees. Rejected several faster variants that changed rounding. The ordered reduction is an intentional change to the summation order relative to master. Natural completions can also diverge when changing the grouping of input tokens into verification rounds.

## First-request mismatch

A 37-token prompt occasionally produced the same first token but different draft IDs on the very first request. The exact problem disappeared in a layer dump. One run had 127 consecutive good repeats after the failure. Other launches of the same binary passed all 128. Waiting after the engine reset, varying the file cache, comparing 1,010 intermediate buffers and changing runtime did not explain the pattern.

The ordered reduction reuses an existing workspace as an inverse route table. Its original initialization used the default stream. The [HIP runtime implementation of device fills](https://github.com/ROCm/rocm-systems/blob/develop/projects/clr/hipamd/src/hip_memory.cpp#L3770-L3798) can enqueue a fill without waiting for completion. Ferrence deliberately creates nonblocking compute streams. A fill finishing late could therefore zero the table **after** the compute stream built it.

In a diagnostic build I released prefill scratch before each 37-token trial, varied queued work on the default stream and compared draft IDs, confidences and two full target rows. With both clears on the default stream, 3/32 trials matched the reference. Moving only the activation clear still yielded 3/32. Moving both clears to the compute stream gave 32/32. In an independent test, emulating a late clear of just the first layer's routing table reproduced the original three hashes exactly. Clearing a later layer or the contribution buffer produced distinct signatures.

After the fix, the uninstrumented long replay matched the ordered control byte for byte across 756 rows and all six prompt sizes. The change also handles a new maximum batch after the first request. The prefill test now builds a fresh routing table on a nonblocking stream. The long replay starts with this short case before any warm-up.

## Prefill

| Change tested | Isolated measurement | Decision |
|---|---|---|
| Finish intermediate chunks after their last state update | Q5 batch 512, 4,096 and 8,192 tokens, 959 to 996 and 945 to 985 tokens/s | Skip the unused terminal mixer only when there is no output to read. Keep all state and required feature taps. |
| Q6_K GDN projection, K=2,048 and N=12,288 | M=512, 3.599 to 1.033 ms including conversion | Tile the FP16 conversion for Wave32 WMMA. The large projected weight matrix is consumed in the same inner-product order. |
| Q6_K direct conversion for short prompts | M=22, 1.727 to 0.137 ms. M=32/128/256, 604/637/750 to 102/278/550 µs compared with the packed path | Use direct fragments through M=256 on supported shapes. Keep the packed path for large batches. Reordered accumulators failed parity. |
| Packed activations for dense Q8_0 | 11,397-token Q5 prompt, 1,122 to 1,203 tokens/s. Five matching response hashes | Reuse the packed activations across output channels. Prevent reassociation of activation scaling by the fast-math compiler. |
| Split grouped experts into eight independent workgroups | Skewed M=2,048 Q5 gate/up, 9.96 to 7.86 ms. Balanced Q5, 7.85 to 8.23 ms | Dropped the unconditional split. |
| Stage one tile per group of eight waves using local data share | Balanced M=512 Q4/Q5/Q8 gate/up, 2.316/2.837/3.476 to 1.621/1.851/2.691 ms | Keep eight waves. Four and eight waves tied at 1,308 tokens/s for 13,305 tokens. Eight reused a single staged activation tile. |
| Stage the expert down projection | Q6_K M=512, 1.658 to 1.198 ms. M=1,536, 3.095 to 2.116 ms | Keep the version with explicit fused multiply-add order. The first version differed by up to 4.47e-8. |
| Fuse the gated mean in the HC mixer | M=512, 206 to 105 µs. M=1,536, 966 to 445 µs | Preserve the original reduction tree. An unroll-by-four variant drifted. |
| Tile causal GDN convolution and use packed Q/K loads in recurrent prefill | M=512, convolution 280 to 73 µs, recurrence 578 to 354 µs. M=1,536, 1,007 to 460 and 1,848 to 1,291 µs | Keep for prefill. Avoid at M=8, where recurrence regressed. Rejected a two-step unroll that perturbed state. |

### Later prefill trials

- In the [shared-memory layout comparison](results/README.md#expert-tiles-in-shared-memory), padding both activations and scales separated neighboring chunks without changing the arithmetic. The earlier gate tile used a 1 KiB stride between chunks. I also tested shorter unrolls and alternate accumulator mappings with uniform and skewed routing. The 504 isolated comparisons matched, though the best configuration varied by quant and expert load.
- I tested 11 ways of loading and exchanging dense Q8 activation scales over 42 shapes. All 462 outputs matched. Duplicating scale loads across half waves, replacing them with vector loads or grouping even and odd rows did not give a consistent advantage over the existing kernel. The worst full-width version took 3.5 times as long.
- Skipping the server's normal turn boundaries when the cache was disabled changed five of ten Q5 responses even with the same fixed verification width and no copy drafting. The 17,129-token prefill stayed at 1,464 tok/s. I kept the original boundaries.
- Four CPU workers reduced a warm, isolated 512-token embedding gather from 452–655 to 199 µs, but eight tokens took 125 µs instead of 4.4. I enabled the workers only at 128 tokens or more in a trial. On warm Q5 the four HTTP requests took 22.53 s either way. With fresh file mappings, the long prompt gained 7.3% in prefill while pooled decode lost 3.3%. Total request time stayed at 27.22 s. All eight measured replies matched. I kept the serial path.

## Sparse attention and long context

| Change tested | Isolated measurement | Decision |
|---|---|---|
| Wave32 stable selection and ballot compaction | M=8 at 17,129 and 65,535 context, 76 to 32 and 194 to 98 µs | Use lane-ordered compaction with the same tie breaking. Test equal, zero, random and incomplete groups. |
| Group independent prefill queries | M=512 at 65,535, 5.104 to 3.345 ms | Reuse space for up to 128 queries. Extra scratch is bounded by the score buffer for a 1M context. |
| Hierarchical selection for dynamic positions | M=8 with 16,383/65,535/262,143 pooled keys, 49/216/1,071 to 24/45/109 µs | Partition large scans and merge exact local winners. |
| Split static selection for very long prompts | M=512 near 1M, 75.50 to 51.79 ms. At 250,353 prompt tokens, 1,369 versus 1,371 tokens/s with identical replies | Limit to long contexts. A threshold crossing late in a prompt has little effect on total prefill. |
| Reuse Q8 sparse K/V and pair exponentials | The first staged variant reduced a 17K attention pass from 9.34 to 6.96 ms with a 4.84e-8 error. A later exact variant took 7.30 ms. Pairing reduced 7.76 to 7.23 ms in a separate sweep | Preserve rounding for complete groups and the causal tail separately. Compare scores, selected IDs and attention outputs, including partial rows. |
| Reuse duplicate Wave32 sums across two, four or eight queries | With selection included, M=8 at 262,143 tokens, 186 to 146 µs. At 1,048,447 tokens, 706 to 604 µs. Q5 batch 1,536 at 65,122 tokens, 1,592 to 1,608 prefill tokens/s and about 91 decode tokens/s in both runs | Keep the lane permutations. Check every raw FP32 score as well as the final selected IDs. |
| Size the static score tiles for very long contexts | Swept 313 configurations. At M=512 and 262,144 / 524,288 / 1,047,813 context, selection fell from 8.43 / 20.64 / 49.56 to 7.82 / 16.52 / 34.85 ms. The combined score and selection pass at M=129 near 1M took 12.61 vs 8.43 ms. | Use groups of 40 for long scans starting at 196,608. At a 1M token capacity the score scratch per stage grows from 16 to 41.875 MiB. The [506,597-token control](results/README.md#isolating-the-long-qsa-tile-change) saved 6.44 seconds at identical output. Keep support for callers with smaller buffers. |
| Use `v_dot2_f32_bf16` for QSA scores | Five schedules including masked lanes and mixed scalar operations. Median time for one was 11.5% lower. All 340 comparisons changed some raw scores. Peak absolute error reached 16 in stress inputs. | Rejected. Even a change near a tie can alter sparse token selection. |
| Replace dense attention with a half-precision Wave32 variant | Up to 0.01 drift from omitted half rounding. Explicit conversion still differed by about 1e-6 and slowed long inputs | Discarded. Fixed a shared-memory bound for the existing 16-row causal tail. Excluded old M=16 timings from comparisons. |

## Decode, speculation and graph scheduling

Reviewed the NVIDIA TP2 recurrent replay (`fe0079c`), ring-bounded injection (`2813347`), stream-ordered scratch (`39c386a`), copy filtering (`c01d0f7`), branch verification (`1496f07`), draft geometry checks (`7c52b2e`) and paired workload reports through `34a3f72`. TP2's prompt weight reuse also motivated the grouped tiling experiments. PCIe exchange, FP8 and NVFP4 techniques have different operands and traffic on a single APU.

| Experiment | Result | Decision |
|---|---|---|
| Batch recurrent recovery by stage | Synchronized partial recovery, 0.678 to 0.548 ms on Q5. About 0.2–0.3% in a matched HTTP comparison | Replay every retained prefix including full acceptance. Test 1 through 16 inputs, convolution history and subsequent state. |
| Keep speculative recurrent state read-only | M=2/4/8, 25.82/27.53/30.82 to 13.76/15.75/19.51 µs per layer. Four matching Q5 pairs, 89.06 to 90.13 tokens/s | Avoid materializing intermediate states. Replay from saved inputs after the prefix is known. |
| Keep top-16 candidates in registers | Draft shortlist of 98,304, 177 to 31 µs. Full sampler at 248,320 and M=8, 219 to 37 µs | Keep both with stable ties. Include graph replay, boundaries and equal scores in tests. |
| Join two static stage graphs on one GPU | Q5 with fixed timing table, 88.56 to 89.91 and 88.54 to 89.94 tokens/s in opposite orders. Q4, 98.09 to 99.59. Q8, 86.43 to 87.60 after repeating with the full PLE mapping warm. Same responses and zero major faults | One launch through M=8. Wait for the other stream's rollback before starting. Retain two graphs for M=16 and separate devices. |
| Fuse routing and grouping | 6.98 to 4.4 µs, 98.99 to 99.45 tokens/s on four Q5 cases | Parked. The prototype duplicated routing code for a small single-run gain. |
| Repack HC weights by channel | 19.66 to 18.63 µs at M=8 | Parked. Under 0.1 ms per round for another permanent weight layout. |
| Stop a neural verification window after a proposed stop token | Full draft vocabulary, Q5 with a fixed timing table. All 18 responses matched over 3,962 output tokens. Only 24 rows avoided in 1,758 rounds. Decode 76.42 → 76.46 and 76.41 → 76.47 tok/s in opposite orders | Left out. No measurable end-to-end benefit. |
| Change adaptive gamma from 1.15 to 1.65 | Q5 warm ABBA, 14 cases, 352-token budget, 89.22 to 88.37 tokens/s. Acceptance 48.6% to 55.3%, commits per round 2.54 to 2.41 | Keep 1.15. Smaller rounds inflated acceptance while yielding fewer tokens per second. Earlier 224-token tests had large page-fault imbalances. |
| Fit a conditional acceptance model | Held out two task names per fold across 40 non-edit trajectories. Logistic models using depth, neighboring confidence, suffix length and prompt agreement projected 75.40 tokens/s at best. The original gamma predicted 74.12 and gamma 1.65 predicted 75.32. | Rejected. The incremental gain over the simpler proposal was small and its live result had already contradicted the model. The simulated policy uses recorded median costs and a fixed token tape. |
| Shorten the drafter shortlist or adjust its prior | A 32,768 shortlist lost 1.31 tokens/s in trace simulation. A 49,152 shortlist augmented with history suggested at most 0.52 tokens/s with assumed overhead | Keep 98,304 for these runs. No change to candidate scoring. |
| Branch verification inspired by TP2 | Checked 3,840 rounds of seven conditional scores on the GPU. Argmax matched and probabilities differed by at most 9.71e-7 against CPU. On ten non-edit tapes a modeled extra branch raised commits from 2.37 to 2.54 but lowered predicted throughput from 79.75 to 77.18 tokens/s | Offline projection only. Rejected a multi-branch KV, QSA, PLE and recurrent rollback implementation. |
| Gate copy drafts on an acceptance moving average | Eight Q5 cases, 98.74 to 99.04 tokens/s with four changed replies. A fixed longer minimum match hurt held-out edits | Dropped the extra threshold. |
| Use prompt alignment after systematic edits | Q8 warm, unchanged 23-line edit hash, 135.94 to 176.89 tokens/s, 5.18 to 6.88 commits per round. Revision produced all 24 requested lines in both runs but changed the explanation | Bound the number of bigram anchors and recent tokens. Check every proposed token with the original target. |
| Widen copy verification to 16 | Unrestricted widening hurt two Q5 edits, 203 to 142 and 154 to 83 tokens/s. Guarded widening with aligned prompt matches recovered 222 and 191 tokens/s in a later comparison | Leave `FERRENCE_COPY_M16=1` opt-in. Check position, room, match strength, previous acceptance and workspace generation. |

## How much could a different DFlash2 policy recover?

A separate GPU diagnostic measures how often the drafter already considered the correct continuation. It uses the 16 [raw prompt prefixes](../../scripts/strix-quality.jsonl), greedy generation up to 256 tokens, a 98,304-token shortlist, the static timing table and automatic width at gamma 1.15. It disables copy drafting. See the [commands](reproduce.md#draft-candidate-coverage).

For every round with at least eight generated tokens left on its actual trajectory, keep the starting point fixed and compare three counts. **Observed** is the actual number committed. **Seven proposals** uses the longest prefix of the existing seven proposals that matches the continuation, plus one token from the target. **Perfect ranking** lets an oracle select any of the 16 candidates per position, up to the first missing target, again counting one target token. All three columns are means per eligible start.

| Target | Starts | Observed | Seven proposals | Perfect ranking | First mismatch missing from top 16 | Of those, beyond shortlist |
|---|---:|---:|---:|---:|---:|---:|
| Q4 | 1,644 | 2.032 | 2.095 | 3.433 | 709 | 61 |
| Q5 | 1,657 | 2.042 | 2.093 | 3.466 | 675 | 65 |
| Q8 | 1,667 | 2.034 | 2.078 | 3.415 | 709 | 82 |

On this tape, verifying every proposal could recover just 261 additional tokens across 4,968 starts, before paying for larger batches. Of 2,093 first misses absent from the candidate set, 1,885 were **inside** the shortlist. Extending the shortlist alone would still leave those tokens competing for a top-16 slot. Improving prediction and ranking early in a round looks more promising. Changing a decision in live serving can move the next starting point and change the text. These counts use hindsight and cannot predict a live speedup.

### Indexing prompt copies on the host

I also tried backward links between matching bigrams and a flat hash table with an explicit collision chain. On the CPU, all three versions produced identical proposals over 2,048 updates for each of four token patterns at three lengths. At 1,034,617 tokens of repeated reference text, the original index took 24.2 ms to construct and 5.3 ms to drop. Backward links cut these to 14.9 and 0.4 ms, and the flat table to 8.8 and 0.3 ms. Looking up a proposal every three tokens took 0.66, 1.13 and 0.95 ms in total, respectively. Uniform pseudo-random tokens exaggerated the allocation cost (126 ms to construct the original index). These were standalone CPU tests. Against a 968-second million-token request, neither alternative justified changing the lookup code.

## Unified memory and runtime

Cold PLE tests used the same executable, static timing table and fresh XFS reflinks of the two GGUF shards for each process. Each run included one warm-up, Python, dialogue and a 9,100-token request with a 384-token output limit. All 12 paired output hashes and verification histograms matched including warm-ups. Each quant had one pair, with prefetch first for Q4 and second for Q5 and Q8.

| Quant | Startup seconds, demand → prefetch | Major faults across requests | Decode tokens/s | Elapsed including startup and warm-up, seconds |
|---|---:|---:|---:|---:|
| Q4 | 19.01 → 21.20 | 32,411 → 0 | 64.53 → 78.84 | 47.00 → 44.89 |
| Q5 | 17.60 → 21.23 | 28,502 → 0 | 69.61 → 83.22 | 43.97 → 43.73 |
| Q8 | 30.65 → 36.52 | 32,363 → 0 | 59.39 → 72.02 | 60.25 → 61.86 |

`FERRENCE_PREFETCH_PLE=1` populates the Linux file mapping during loading. Use it for predictable service latency when enough memory is available. Q8 added more startup time than this short session recovered. The harness's `--prime-ple` is a separate control that warms both sides outside request timing.

At 512 tokens, a 50-round M=8 replay on the original executable with the stock runtime took 33.57/35.17/41.52 ms for Q4/Q5/Q8. The alternate libhrx runtime took 32.48/34.11/40.69 ms. A no-op graph kernel took 1.72 versus 0.38 µs. These are separate runtime experiments. The benchmark does not change the production runtime or require a replacement library. The [optimized Q5 comparison](results/README.md#alternate-hip-runtime) measured 4.7% faster decode on libhrx with higher reported power.

## Incremental HTTP comparisons

These are single paired measurements during development. Each arrow compares a change with its immediate control on the same prompts. All used Q5 except where labeled, Q8 KV and a static verification timing table. There were zero major page faults across these measured pairs. Some changes were tested together and some used instrumented builds. Earlier builds also predate the first-request fix above. Small fluctuations such as 0.1 tok/s are inconclusive. Use the [release comparisons](results/README.md) for the net result against master.

The limit column shows prefill batch / output budget. Python, chat and long decode are in tokens/s. The long prompt size is in tokens and long prefill is in tokens/s. Exact counts cover the whole run, including cases outside the three displayed here. The wide-copy comparison had a different explanation after the requested edits.

| Change | Batch / limit | Prompt | Python | Chat | Long decode | Long prefill | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q6 prefill and recovery | 512 / 256 | 11,397 | 94.7 → 94.9 | 70.0 → 70.2 | 69.2 → 69.3 | 969 → 1,128 | 4/4 |
| Staged expert inputs and sampler | 512 / 256 | 8,529 | 95.4 → 95.5 | 70.6 → 70.7 | 92.6 → 92.8 | 1,213 → 1,308 | 4/4 |
| Expert down projection and state replay | 512 / 256 | 17,129 | 95.5 → 96.3 | 70.7 → 71.4 | 67.3 → 68.0 | 1,291 → 1,345 | 4/4 |
| HC mean and small Q6 | 512 / 288 | 12,351 | 94.5 → 94.6 | 71.8 → 71.9 | 68.9 → 68.9 | 1,351 → 1,404 | 5/5 |
| Sparse Q8 tiles | 512 / 256 | 18,081 | 96.4 → 96.4 | 71.5 → 71.4 | 73.4 → 73.6 | 1,399 → 1,451 | 4/4 |
| Score and merge | 1536 / 320 | 64,871 | 95.0 → 94.8 | 71.7 → 71.6 | 83.7 → 84.5 | 1,513 → 1,522 | 4/4 |
| Mid-size Q6 | 512 / 224 | 17,129 | 98.0 → 97.9 | 71.3 → 71.2 | 68.7 → 68.7 | 1,442 → 1,439 | 9/9 |
| Paired sparse attention | 512 / 320 | 17,129 | 94.8 → 94.8 | 71.5 → 71.6 | 65.9 → 66.1 | 1,460 → 1,462 | 4/4 |
| Tiled convolution | 512 / 320 | 17,129 | 94.9 → 94.8 | 71.7 → 71.6 | 66.1 → 66.1 | 1,476 → 1,487 | 4/4 |
| Packed recurrence | 512 / 320 | 17,129 | 94.8 → 94.8 | 71.6 → 71.6 | 66.1 → 66.0 | 1,493 → 1,498 | 4/4 |
| One graph, Q4 | 512 / 384 | 17,129 | 105.8 → 107.3 | 66.6 → 67.6 | 85.6 → 86.9 | 1,464 → 1,451 | 4/4 |
| One graph, Q5 | 512 / 384 | 17,129 | 94.0 → 95.4 | 69.9 → 71.0 | 65.5 → 66.5 | 1,498 → 1,493 | 4/4 |
| One graph, Q5 reverse | 512 / 384 | 17,129 | 94.0 → 95.4 | 69.9 → 71.0 | 65.5 → 66.5 | 1,491 → 1,494 | 4/4 |
| One graph, Q8 reverse | 512 / 384 | 17,129 | 82.4 → 83.5 | 59.9 → 60.8 | 84.3 → 85.5 | 1,496 → 1,503 | 4/4 |
| Fold score reductions | 1536 / 256 | 65,122 | 96.3 → 96.2 | 71.4 → 71.4 | 91.0 → 91.0 | 1,592 → 1,608 | 4/4 |
| Order workspace clears | 512 / 320 | 17,129 | 94.8 → 94.8 | 71.6 → 71.6 | 66.0 → 66.1 | 1,500 → 1,490 | 4/4 |
| Fused router, rejected | 512 / 448 | 10,918 | 97.7 → 98.1 | 68.0 → 68.3 | 98.0 → 98.4 | 1,467 → 1,461 | 4/4 |
| Wide copy guard, opt-in | 512 / 512 | 6,834 | 100.6 → 101.4 | 68.2 → 68.2 | 89.7 → 89.7 | 1,449 → 1,448 | 5/6 |

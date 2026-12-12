# Qwen4 TP2 verification, prefill and quality

A typical DFlash2 round includes a correction or bonus token from the target. A reading of **2.55/8** therefore represents about **1.55 matched draft tokens** per round. Committed tokens divided by round time predicts decode speed. Giving the verifier another row only pays when the extra accepted tokens justify its latency.

## Single-user results

We tested one process and one request at a time on a 16 GiB RTX 5080 and 16 GiB RTX 4080. Both used the same Qwen4-35B-A3B NVFP4 target, [RadixArk DFlash2 Q8_0](drafters.md), Q8 KV, BF16 tensor parallelism, eight slots, automatic verification and a 1,048,576-token context limit. The GPUs exchanged data through host memory.

[Per-request measurements](verification.jsonl) · [Paired analysis](../scripts/compare_dflash.py) · [Reproduction](#reproduction)

| Requests | Count | Previous commits / round | Candidate commits / round | Previous tok/s | Candidate tok/s | Change |
|---|---:|---:|---:|---:|---:|---:|
| Original suite | 90 | 3.75 | 4.03 | 441.2 | 490.1 | +11.1% |
| Coding subset | 30 | 5.89 | 5.91 | 654.4 | 692.1 | +5.8% |
| Code edit subset | 6 | 7.73 | 7.73 | 844.0 | 886.6 | +5.0% |
| Chat subset | 18 | 2.55 | 2.88 | 300.6 | 355.0 | +18.1% |
| Greedy subset | 36 | 4.22 | 4.76 | 511.2 | 576.7 | +12.8% |
| Additional chat | 60 | 3.04 | 3.24 | 350.5 | 395.6 | +12.9% |
| Long prompts | 18 | 2.80 | 3.22 | 287.9 | 325.9 | +13.2% |
| All requests | 168 | 3.35 | 3.62 | 383.7 | 430.1 | +12.1% |

The previous build was [23c4fe4](https://github.com/zeddy89/ferrence/commit/23c4fe4fb0055b90b9e6742a760ee675a2c5f1db). It used 512-token prefill batches, a 98,304-row draft vocabulary, linear verification, an even output-head split and BF16 transfers. The candidate combined [be34444](https://github.com/zeddy89/ferrence/commit/be3444409580e322e2d8e48ae777ad3fd72d865b) with [the monitor](https://github.com/zeddy89/ferrence/commit/330ef9da9b3fe53858f8121edb7154d661b7990f). Its 2,048-token batches use compressed prefill transfers, a 65,536-row draft vocabulary, tree verification and a 148,736 / 99,584 output-head split. Expert widths remain 50/50. Both configurations require a 32-token match to try copying a prior span.

The original 90 requests have a 256-token output limit. Of these, 72 are raw completions at temperatures 0 and 0.6, including 30 coding requests, and 18 use the non-thinking chat template at temperature 0.7, top-p 0.8 and presence penalty 1.5. The additional 60 chat requests cover 20 more prompts. Eighteen long completions use 17,107, 38,528 and 49,878 input tokens. Each suite includes three repetitions and excludes warm-up from its totals. Repetitions can reuse cached prefixes.

We pooled commits and rounds. Decode rate divides all output tokens after the first by their total decode time. The 10th percentile treats each request equally and helps expose slow replies. Three repetitions of a few related prompts cannot establish how an arbitrary workload will behave.

Of the original 90 responses, **74 decoded faster**. The 10th percentile rose from 272.6 to 298.9 tok/s overall, from 545.5 to 610.3 on code, and from 238.4 to 296.0 on chat. Six candidate replies averaged at least seven commits per round, down from ten previously. A faster and narrower round can still finish a response sooner.

Only 6 of 36 greedy text hashes matched across the complete upgrade. Isolating the final FP8 kernel change preserved all 90 response hashes, lengths, commits, verification round counts and summed widths. Pooled speed in that comparison was 487.4 and 490.1 tok/s. That small difference could include timing noise.

The 60 additional requests yielded 59 and 60 nonempty replies free of replacement characters. Both builds failed all six strict checks for a raw JSON response or an arithmetic answer beginning with 980. On long prompts the complete tracking string appeared in the first 64 characters of 0/6 and 2/6 responses. [Earlier target-only checks](drafters.md) found sensitivity to formatting and prompting. These are speed tests with limited checks on task success.

## Can the average reach seven?

Repeated JSON and edits are favorable cases. On less predictable requests the target often chooses a token missing from the draft candidates. To separate ranking errors from coverage, we replayed the top 16 candidates at captured block starts using the actual target continuation. An oracle could choose the best available path until the first missing token. It could not change the candidate set or move the block starts. We excluded copy rounds and short tails with fewer than four tokens remaining.

| Captured workload | Starts | Observed commits per round | Best path in the saved candidates |
|---|---:|---:|---:|
| Raw coding | 1,233 | 5.88 | 6.95 |
| Other raw completions | 2,506 | 3.76 | 5.26 |
| Original chat | 1,579 | 2.89 | 4.22 |
| Additional coding chat | 1,800 | 4.12 | 5.86 |
| Additional conversation | 2,464 | 2.64 | 3.87 |

These ceilings apply only to that replay. The exercise suggests that consistently reaching seven in conversation would require different proposals. We measured [nine drafter configurations](drafters.md) and kept RadixArk for mixed use. Training could be worth exploring if a larger representative set shows the same coverage gap. A useful evaluation would compare top-16 coverage, time per round, correctness and repetition on held-out examples using the intended chat template and sampler.

In a separate sweep of seven verification policies using 150 requests per policy, forcing all eight rows raised pooled yield from 4.03 to 4.19 on the original 90. Chat throughput fell from 353 to 349 tok/s. A shorter policy reached 701 tok/s on coding and lowered overall yield to 3.87. We retained adaptive sizing. The tree spends some of the same eight rows on alternate continuations, so a rejected first guess can still advance the response.

## Same prompts as Basalt

| Workload | Previous Ferrence | Optimized Ferrence | Change | Basalt on this pair |
|---|---:|---:|---:|---:|
| Conversation | 347.5 | 386.1 | +11.1% | 381.1 |
| Structured JSON | 764.5 | 792.6 | +3.7% | 889.1 |
| Prose | 254.6 | 292.8 | +15.0% | 316.2 |
| Cold prefill, 16,676 tokens | 6,638 | 9,885 | +48.9% | 20,776 |
| Cold prefill, 33,323 tokens | 6,149 | 9,542 | +55.2% | 20,574 |

All speeds are in tokens per second. Each Ferrence JSON run produced 200 objects with all required fields, in the requested order. Across three repetitions, the optimized build averaged 7.43 commits per round for JSON, 3.22 for conversation and 2.38 for prose. Variation across three conversation runs was substantial. The roughly 5 tok/s difference between engines on that task is too small to claim a reliable lead.

The [published Basalt speed table](https://github.com/jesdga95/basalt/blob/35b7a4bb4291dcfa26a311eb4f254dc009988467/docs/models/qwen4-35b-a3b.md#speed) uses a single 400 W RTX 5090 and the second of two runs. Its 1,080 tok/s result is for structured output. Conversation and prose measured 445 and 369 tok/s. Aggregate throughput across concurrent users is a separate measure.

We ran [Basalt 0.7.2](https://github.com/jesdga95/basalt/tree/c696074aa19b348df8efcdf2ce5da31f3a61293e) in peer mode on the same two cards with its packaged DFlash2 drafter, INT8 KV, RAM-backed PLE and 262,144-token context. The main card held the dense layers, KV and about 66% of experts. Its peer held the rest. Ferrence splits each expert across the two cards, requiring two cross-card reductions per layer. Basalt can also use FP4 products for long prefills. The two implementations differ in scheduling, storage, arithmetic and sampling. The comparison cannot isolate a single cause.

In the second local Basalt run, JSON accepted 94.46% of 6,630 draft tokens, producing about 7.48 tokens per pass. Conversation produced 2.37 and prose 1.98. An acceptance percentage measures how many *proposed* tokens matched. It does not give the number committed per round.

The Ferrence runs used the same tokenized input fixtures, checked by decoding and re-encoding them. The prefill prompts had fresh prefixes and zero reused tokens. Conversation and prose used temperature 0.6 and a 1,200-token cap. JSON used greedy decoding with a cap of 8,192. Output lengths and finish reasons differed between engines. Each reported speed is the mean of three per-request rates. See [measurements](matched.json) for lengths and timing details.

## Quality and limitations

The [public assistant reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/blob/e14d1967ab5158458babf2b79c894667b6df20f5/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors) measures the target model with a known continuation. The [Basalt precision table](https://github.com/jesdga95/basalt/blob/35b7a4bb4291dcfa26a311eb4f254dc009988467/docs/precision/qwen4-35b-a3b.md) reports 93.66% top-1 agreement with BF16 at INT8 KV and speculation off. That percentage measures how often the target picks the same first-choice token as BF16. DFlash acceptance measures something different.

The [Ferrence test](../src/quality_gpu_test.rs) prefilled the unscored prefix and then fed reference tokens in blocks of eight. Each scored position used the target logits over the whole vocabulary. KL groups the reference tail into one bucket. Perplexity uses the positions where the reference includes the next token. This checks the numerical effects of changes to target prefill and linear verification. It does not measure the correctness of generated answers, branch selection or the drafter.

[Previous scores](quality-previous.txt) · [Candidate scores](quality-candidate.txt) · [Paired bootstrap](../scripts/compare_quality.py)

| Metric | Previous | Candidate | Paired 95% interval for the change |
|---|---:|---:|---:|
| Top-1 agreement | 93.7024% | 93.6776% | −0.1077 to +0.0601 percentage points |
| KL | 0.071577 | 0.071578 | −0.000679 to +0.000703 |
| Perplexity / BF16 | 1.046737 | 1.046852 | −0.000890 to +0.001100 |

The candidate score file was first measured with [1cba564](https://github.com/zeddy89/ferrence/commit/1cba564f38227da723fc89308c2054269b3ca1d7) plus the monitor, before the final FP8 load scheduling change. We included 417 conversations, 205,459 scored positions and 205,458 perplexity positions. The intervals resample whole conversations in 2,000 paired draws. All three contain zero. They do not establish numerical equivalence. Basalt's published 5,120-token cutoff, decode path and scoring procedure differ from this run. Q8 prefill exchange is lossy. A changed reduction order or verification path can change generated text even when temperature is zero.

### Repetition

On a greedy field-guide opening, the optimized build repeated 51.4% of its eight-word sequences. Excluding a pair whenever either build exceeded 25% repetition leaves 87 of the original 90 requests. Those responses improved from 446.1 to 488.3 tok/s (+9.4%).

A separate [48-response stress test](prose.jsonl) used 24 new prose openings at temperatures 0 and 0.6 with a 512-token limit. Eight previous and ten candidate replies exceeded 25% repetition. The metric counts duplicate eight-word windows after splitting on whitespace. Deliberate repetition can also raise it.

| Retained pairs | Previous tok/s | Candidate tok/s |
|---|---:|---:|
| All 48 | 332.1 | 386.3 |
| Neither reply above 25%, 33 pairs | 303.9 | 348.2 |
| Neither reply above 5%, 21 pairs | 298.2 | 335.5 |

The filters are sensitivity checks. They do not grade the responses. We left the server's sampling defaults unchanged.

## Kernel and serving checks

- The FP8 verifier preloads weights while packing BF16 pairs, pads shared memory to avoid bank conflicts and unrolls the common 16-way reduction in the original order. A separate comparison against the predecessor matched dense randomized projections bit for bit, including outliers for all widths from 2 to 8. For eight rows with rotating weights, the median projection time fell from 5.70 to 5.25 µs on the 5080 and from 6.79 to 6.10 µs on the 4080. These timings cover one operation within a verification round.
- Compute Sanitizer found zero memory errors in 28 FP8 projection cases, 12 prefill tile cases and 1,350 tree-attention rows per card. The latter matched the corresponding linear paths exactly. Other tests cover sibling isolation, forced KV spill, replay state, top-k readout and draft-ring wraparound.
- With the optimized settings, a second request arrived while 31,997 input tokens and a budget of 2,048 new tokens exceeded the 32,768-token slot cap. The first response finished all 2,048 tokens. A second test with 2,499 input and 320 output tokens exercised batching. Both short requests completed.
- The [backend matrix](../../docs/getting-started.md#backend-regression-checks) covers root HIP, dual HIP, mixed CUDA+HIP and CUDA builds plus the HIP and CUDA builds of this crate. The isolated DFlash parity test ran on AMD graphics (gfx1036, compiled specifically for this check). The existing mixed GPU suite could not run with gfx11/gfx12 binaries on that adapter. These throughput results apply to the NVIDIA pair. Full inference on a supported AMD system still needs hardware validation.

## Reproduction

From `tp2/` on an idle Linux host, set `FERRENCE_TEST_MODEL` to the NVFP4 pack and `FERRENCE_TEST_DRAFT` to the matching GGUF. Use a fresh server for each version and an empty output file for each experiment. Keep the context limit and prefix cache consistent. The [original serving example](../README.md#serve) uses the previous settings. Start the candidate with the following options.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export FERRENCE_DFLASH_TREE=1 FERRENCE_TP_HEAD_PERCENT=60 FERRENCE_PF_AR_Q8=1
cargo build --release --locked
target/release/ferrence --model "$FERRENCE_TEST_MODEL" --dflash "$FERRENCE_TEST_DRAFT" \
  --draft-vocab 65536 --tp 2 --tp-bf16 --max-slots 8 --kv-quant q8 \
  --max-ctx 1048576 --max-batch 2048 --verify-m auto --adapt-gamma 1.15 \
  --prefix-cache-mb 24576 --served-model-name Qwen4-35B-A3B-NVFP4 \
  --serve 127.0.0.1:18093
```

In a second terminal run the suites for each build with its own label. The runner appends hashes and counters without saving generated text.

```bash
label=candidate
for suite in main holdout chat unseen long; do
  python3 scripts/bench_dflash.py --label "$label-$suite" --suite "$suite" \
    --reps 3 --tokens 256 --output target/local.jsonl
done

python3 scripts/compare_dflash.py benchmarks/verification.jsonl previous candidate --suites main holdout chat --details
python3 scripts/compare_dflash.py benchmarks/verification.jsonl previous candidate --suites unseen
python3 scripts/compare_dflash.py benchmarks/verification.jsonl previous candidate --suites long
python3 scripts/compare_dflash.py benchmarks/prose.jsonl previous candidate --max-repeat 0.25
python3 scripts/compare_quality.py benchmarks/quality-previous.txt benchmarks/quality-candidate.txt
```

The prose stress test runs separately, starting a fresh server for each build and using `--suite prose --tokens 512 --reps 1` with the corresponding `--label previous-prose` or `--label candidate-prose`.

For the GPU checks stop competing workloads first. Set `FERRENCE_TEST_REFERENCE` to the reference file above (SHA-256 `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`). The baseline used the same test module added to a temporary copy of the previous revision, `mod quality_gpu_test;` under `#[cfg(test)]` in `src/main.rs`, a batch of 512 and no new tuning variables.

```bash
export FERRENCE_TEST_SET=all FERRENCE_TEST_BATCH=2048
cargo test --release --locked tp2_quality_reference -- --ignored --nocapture --test-threads=1
for test in tree_gpu_sibling_isolation rollback_layers_match_separate_kernels verify_readout_matches_separate_topk; do
  FERRENCE_KV_VRAM_CTX=128 cargo test --release --locked "$test" -- --ignored --test-threads=1
done
cargo test --release --locked large_batch_draft_ring -- --ignored --test-threads=1

flags=(-O3 --use_fast_math -std=c++17 -Icuda -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120a,code=sm_120a)
for test in fp8_down fp4_unpack prefill_tiles tp_prefill; do
  nvcc "${flags[@]}" "scripts/test_$test.cu" -o "target/test_$test"
done
nvcc "${flags[@]}" scripts/test_tree_attention.cu cuda/qwen4_ops.cu -o target/test_tree_attention
for device in 0 1; do
  for test in fp8_down fp4_unpack prefill_tiles tree_attention; do
    compute-sanitizer --tool memcheck --error-exitcode 1 "target/test_$test" "$device"
  done
done
for bits in 0 1; do
  for stripes in 2 4 8 16; do
    FERRENCE_PF_AR_Q8="$bits" FERRENCE_PF_STRIPES="$stripes" target/test_tp_prefill
  done
done
```

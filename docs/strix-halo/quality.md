# Quality checks on the Radeon 8060S

[Performance](README.md) · [Reproduction](reproduce.md#numerical-controls) · [Matched requests](results/README.md)

The throughput comparison uses the original master executable. The numerical tests need a test binary, so the baseline here adds the native HIP test-linkage fix. The candidate replaces atomic addition in expert prefill with a sum in router order. Floating-point addition depends on order. This affects some predictions even with the same input tokens. The tests below measure how often that happens and whether the supplied continuations become less likely.

## Edit formatting

The [saved reply check](reproduce.md#matched-http-requests) verified 252 hashes and task checks, including warm-ups. Each edit appeared 12 times per build. The benchmark's `whole_edit` test checks for the entire edited passage as a substring. An exact file check is stricter. Here the comparator ignores only newlines at the edges of the visible answer.

| Request | Complete passage, master → candidate | Exact file | One code fence only | Additional text |
|---|---:|---:|---:|---:|
| Change one multiplier in 23 lines of Python | 12 → 12 | 1 → 4 | 11 → 8 | 0 → 0 |
| Correct 24 struct definitions | 12 → 12 | 0 → 0 | 0 → 0 | 12 → 12 |

All Python file edits stopped within budget. Every struct revision used the full 512 tokens. The extra output included explanations and repeated code. Across revisions, the median fraction of repeated eight-word sequences was 15.7% on master and 13.6% on the candidate. For the separate TOML task, the check strips surrounding whitespace and requires the entire file to match. All 24 answers passed.

## Scoring the same continuations

The [small set](../../scripts/strix-quality.jsonl) contains 16 synthetic examples with 1,164 target tokens in total. The [larger set](../../scripts/strix_source_examples.py) uses 42 excerpts from the same 21 files of master, split into 3,577 Rust tokens and 2,029 documentation tokens. Neither is a representative sample of user requests. The runner feeds the supplied tokens back to the model. This prevents a different choice early in a reply from changing the rest of the test.

Scores use full-vocabulary log probabilities. Lower negative log likelihood (NLL) in nats per token is better. A hit means the supplied next token had the highest logit. For each set and model, the last column compares two counts of changed top predictions. The first averages every pair of baseline passes. The second compares the candidate with each baseline pass.

| Set | Weights | Baseline passes | Baseline mean NLL [range] | Candidate NLL | Change | Mean hits | Changed predictions |
|---|---|---:|---:|---:|---:|---:|---:|
| Small | Q4 | 6 | 0.959845 [0.956086, 0.963624] | 0.964460 | +0.004614 | 878.0 → 878 | 30.0 / 33.5 |
| Small | Q5 | 6 | 0.957667 [0.950511, 0.961690] | 0.959788 | +0.002122 | 878.5 → 879 | 34.7 / 36.2 |
| Small | Q8 | 6 | 0.961597 [0.958473, 0.965205] | 0.958341 | −0.003255 | 877.0 → 878 | 32.3 / 34.8 |
| Code and docs | Q4 | 2 | 0.985664 [0.984942, 0.986386] | 0.983427 | −0.002237 | 4,361.0 → 4,366 | 147.0 / 155.5 |
| Code and docs | Q5 | 2 | 0.986998 [0.985347, 0.988648] | 0.983450 | −0.003548 | 4,372.5 → 4,380 | 166.0 / 154.0 |
| Code and docs | Q8 | 2 | 0.984280 [0.984253, 0.984308] | 0.983284 | −0.000996 | 4,351.5 → 4,367 | 161.0 / 169.0 |

The small Q4 increase is above all six measured baseline losses. On the larger set the mean changed in the opposite direction. On that set alone the changes for Rust and documentation respectively were −0.00190 and −0.00284 on Q4, −0.00440 and −0.00204 on Q5, and +0.00125 and −0.00496 on Q8. A lower average over these examples cannot demonstrate generally better text generation.

The [score comparator](../../scripts/compare_strix_scores.py) averages baseline loss per position, then resamples matched examples, keeping the two excerpts of each file together. It draws 2,000 bootstrap replicates with seed 18 and computes a token-weighted difference each time. The following are paired 95% percentile intervals for the change in NLL. They describe sensitivity to the sampled examples and condition on the observed model runs. They do not define a quality equivalence margin.

| Weights | 16 examples | 21 files |
|---|---:|---:|
| Q4 | [−0.001727, +0.011618] | [−0.006247, +0.002197] |
| Q5 | [−0.002725, +0.006723] | [−0.007741, +0.000102] |
| Q8 | [−0.010439, +0.003716] | [−0.005578, +0.003730] |

All six intervals include zero. The widest upper bound is on the small Q4 set. The small-set outcome motivated the larger comparison. Treat these as checks for regressions, with no claim that a quantized model became more accurate.

For both sets on all three models, the candidate and the [ordered control](reproduce.md#numerical-controls) produced byte-identical score files. This comparison includes the example, token position, supplied token, top prediction and loss printed to 12 decimal places. The separate full-logit replay checks the actual FP32 bit patterns. It also includes speculative rejections and state recovery, which this fixed-text test does not exercise.

## Assistant tokens against BF16

The [public Basalt reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/blob/e14d1967ab5158458babf2b79c894667b6df20f5/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors) contains BF16 predictions on assistant text. For a first comparison I took every fifth conversation starting at zero. This gave **84 conversations with 45,424 scored assistant positions** on each quant. Every next token was present in the reference shortlist. Two of the 84 conversations exceeded 8,000 tokens.

The [test](reproduce.md#public-assistant-reference) prefills the initial context before the first scored prediction. It then feeds the same supplied tokens to both builds in groups of eight, including intermediate user turns. The drafter is off. Each position contributes once, so a long answer has more weight. Higher agreement and lower KL divergence indicate closer predictions to BF16. A perplexity ratio of 1 means equal average log loss.

| Weights | First-choice agreement, % | KL, nats | Perplexity / BF16 |
|---|---:|---:|---:|
| Q4 | 95.4517 → 95.4121 | 0.041367 → 0.040817 | 1.022857 → 1.021389 |
| Q5 | 95.8568 → 95.9141 | 0.034118 → 0.034210 | 1.013997 → 1.014074 |
| Q8 | 96.2333 → 96.2047 | 0.028477 → 0.029120 | 1.008704 → 1.009277 |

Agreement uses the first listed reference token even when the top probability is tied. KL combines all tokens outside the stored list into one bucket. The measured probabilities use a full-vocabulary normalization. Each cell below gives the candidate minus the baseline and a paired 95% bootstrap interval from resampling whole conversations. Agreement changes are in percentage points.

| Weights | Agreement change, pp | KL change, nats | Ratio change |
|---|---:|---:|---:|
| Q4 | −0.0396 [−0.1920, +0.1062] | −0.000550 [−0.001864, +0.000770] | −0.001467 [−0.003433, +0.000431] |
| Q5 | +0.0572 [−0.0799, +0.1961] | +0.000092 [−0.000818, +0.001022] | +0.000077 [−0.001946, +0.002086] |
| Q8 | −0.0286 [−0.1750, +0.1177] | +0.000643 [−0.000301, +0.001644] | +0.000573 [−0.001476, +0.002640] |

All nine intervals include zero. The screen has one pass per build, with the candidate first for Q5 and master first for Q4 and Q8. It cannot separate small quality shifts from run-to-run variation. Agreement under teacher forcing also cannot test whether a free-running response follows instructions or finishes within budget.

## Replaying identical token blocks

The [baseline self-comparison](reproduce.md#baseline-self-comparison) runs the original atomic prefill twice, A and B. The first two prompts use six and seven tokens. They bypass grouped prefill. **All 237 verifier rows** across these two prompts matched byte for byte for A, B and the candidate on every quant. The prompt prediction, draft IDs and confidence bits matched too.

The next two prompts have 1,117 and 2,533 tokens. They force grouped prefill. Every one of their 261 logit rows differed in every comparison below. All 357 draft confidence values differed at the bit level as well. The table counts how many predictions actually changed. "First" compares the first predicted token on each prompt. The other counts come from verifying the fixed blocks, independent of which tokens the model preferred. The last column gives the largest absolute change in any target logit.

| Weights | Pair | First / 2 | Changed top predictions / 261 | Changed draft IDs / 357 | Max absolute error |
|---|---|---:|---:|---:|---:|
| Q4 | Baseline A / B | 0 | 26 + 19 = 45 | 168 | 8.591 |
| Q4 | Baseline A / candidate | 1 | 27 + 13 = 40 | 199 | 7.994 |
| Q4 | Baseline B / candidate | 1 | 28 + 19 = 47 | 193 | 5.303 |
| Q5 | Baseline A / B | 1 | 21 + 22 = 43 | 152 | 5.726 |
| Q5 | Baseline A / candidate | 1 | 26 + 24 = 50 | 140 | 5.134 |
| Q5 | Baseline B / candidate | 0 | 16 + 24 = 40 | 154 | 5.095 |
| Q8 | Baseline A / B | 0 | 18 + 20 = 38 | 139 | 4.247 |
| Q8 | Baseline A / candidate | 0 | 20 + 17 = 37 | 121 | 3.849 |
| Q8 | Baseline B / candidate | 0 | 18 + 18 = 36 | 150 | 4.614 |

These comparisons **fail** a strict absolute tolerance of 0.001. Repeating the unmodified arithmetic can fail it by a similar amount. The first prediction changed on the 1,117-token input for Q4 between candidate and both baseline passes, and for Q5 between the baseline passes themselves. Do not use the ordered results to claim token identity with master.

### Expert reduction in isolation

The [prefill kernel test](../../scripts/test_strix_prefill.hip) compares the individual weighted results for each route with the original WMMA projection, before any summation. All of those FP32 values matched exactly. The test then compares the router-ordered sum with the original atomic sum over 97 rows and 2,048 columns, including duplicate experts and masked routes. In the release retest the largest absolute differences were 1.19e-7 for Q5_K down weights, 2.38e-7 for Q6_K and 1.19e-7 for Q8_0. These are individual operator errors. Later normalization, quantization and expert selection can amplify a small difference, as the full-model self-comparison shows.

### Ordered replay hashes

Restoring a fixed addition order and synchronizing the workspace clears made it possible to check later kernel changes exactly. For the ordinary, long and spill traces, the candidate and ordered control produced identical SHA-256 digests. The wide trace compares eager and graphed target verification in the candidate. Every verified row has 248,320 finite FP32 logits and the reported token is a maximum.

| Test | Rows | SHA-256 |
|---|---:|---|
| Q4 | 498 | `63e3e738dd1fd92289d170a83c9362a186a38c34c3bdb392a6ad252e6b0ca745` |
| Q5 | 498 | `b470f30d431e3c0d242634e6615fe9980a2269a6fcca2865c1ac3ecb70da700d` |
| Q8 | 498 | `23f82a4ca6d882bc03a315c8c1db010474d83da0301ab097269fe86371b27864` |
| Long Q5 | 756 | `7825d7ce6a1a3880d2b5b41b838fda06c4135a477fe6b1e00d5696108296efe0` |
| Spill Q5 | 756 | `58c519812c7ad3ee2e0f0276dabb13607997498aeb5edf0a225d2872cc7867a6` |
| Wide Q5 | 768 | `d3541c030f293ec3b0177398f9ec53074adf3ea4295f5eacd12101db7191dbef` |

A [second control](reproduce.md#isolating-prefill) kept the original drafter, ring and attention code and backported just the prefill path and its build switch onto the testable baseline. Q4, Q5, Q8 and long Q5 all matched the hashes above. This narrows the source of the differences with unmodified master. Both controls share the ordered prefill implementation.

An [independent reference](reproduce.md#original-kernels-in-router-order) used the testable baseline without any of the optimized kernels. It kept the original CSR builder, original down projection and atomic additions. In each of eight passes it zeroed every routing weight except the one for the selected slot. With distinct experts, each output then gets one effective addition per pass, in router order. The ordinary traces for Q4, Q5 and Q8 matched exactly across all 1,494 rows, including the first tokens and draft IDs and confidences. This shows that the optimized code reproduces a specific addition order for those inputs. It does not promise identical text from an unconstrained atomic run or a different verification schedule.

The spill run keeps the first 262,144 KV positions on the device and maps the rest of a 327,680-token context in host RAM. Both logs confirmed this split. Of the 756 rows, 123 follow a 267,457-token prompt, so these check verification, rollback and continued decoding after both prefill and the KV boundary. The first 633 follow the same five shorter prompts as the long run, at a different batch size. The two 750,931,128-byte spill traces matched in full.

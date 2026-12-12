# Quality checks on the Radeon 8060S

[Performance](README.md) · [Reproduction](reproduce.md#numerical-controls) · [Matched requests](results/README.md)

The throughput comparison uses the original master executable. The numerical tests need a test binary, so the baseline here adds the native HIP test-linkage fix. The candidate replaces atomic addition in expert prefill with a sum in router order. Floating-point addition depends on order. This affects some predictions even with the same input tokens. The tests below measure how often that happens and whether the supplied continuations become less likely.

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

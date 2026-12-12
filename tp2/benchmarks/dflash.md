# DFlash2 yield and decode speed

A short repeated phrase is often a poor guide to what comes next. Previously a match of four tokens in greedy mode or six in sampled mode could bypass DFlash2. The new TP2 NVFP4 default requires 32 matching tokens. The server checks up to 16 previous occurrences, compares up to 64 tokens, and prefers a recent match when lengths tie. The target still verifies every proposal.

In sampled auto mode, each decision to verify another row uses only the confidences available before drawing that row. This avoids making inclusion depend on a later guess conditioned on the current draw. The rule estimates the extra work per row from measured short-context timings on the test GPUs. Greedy neural proposals retain the existing adaptive selector. Prompt and first-token shortlist updates now share one transfer to avoid reusing pinned staging buffers while an upload is pending.

The server also buffers partial UTF-8 characters per request. This fixes a case where a mathematical symbol split across tokens was emitted as replacement characters. This change affects text rendering only.

## Single-user results

[Raw synthetic measurements](dflash.jsonl) · [Prompts and client](../scripts/bench_dflash.py) · [Comparison script](../scripts/compare_dflash.py)

| Workload | Requests per build | Committed tokens per round | Decode tok/s | Speed change |
|---|---:|---:|---:|---:|
| Main | 36 | 4.29 → 4.61 | 500.5 → 537.2 | +7.3% |
| Holdout | 36 | 3.79 → 4.03 | 450.4 → 477.5 | +6.0% |
| Chat settings | 18 | 2.58 → 2.55 | 296.4 → 300.9 | +1.5% |
| **All** | **90** | **3.58 → 3.75** | **418.9 → 441.5** | **+5.4%** |
| Coding subset | 30 | 5.24 → 5.89 | 594.3 → 654.8 | +10.2% |

Coding includes the Python cache, Python cleanup edit, Rust ring buffer, Python validation edit and SQL query. The two edits reached **7.73** and **7.13** committed tokens per round respectively. Gains vary by prompt. The integer-pairs math task slowed from 555.7 to 541.6 tok/s, and chat throughput improved slightly even as the average number committed per round fell.

Each run used one request at a time, a 256-token output limit, three repetitions and a separate warmup for each suite. The main and holdout suites each contain six prompts at temperatures 0 and 0.6 with top-p 0.95. The chat suite uses six formatted prompts at temperature 0.7 with top-p 0.8 and a presence penalty of 1.5. All use top-k 20 and the completions endpoint. The test used an RTX 5080 and RTX 4080, CUDA 13.4, Qwen4-35B-A3B NVFP4, the external Q8_0 DFlash2 model, a 98,304-token draft vocabulary, adaptive verification, gamma 1.15 and the [documented launch settings](../README.md#serve). GPU clocks were unlocked. The baseline ran first. The final run followed the UTF-8 fix.

Yield is total committed tokens divided by total verification rounds, including corrections, bonuses and any committed stop tokens. Decode speed is output tokens after the first divided by total decode seconds, pooled over requests. Warmups are excluded. The new policy used 45 copy rounds out of 5,823, compared with 642 out of 5,962 previously. More tokens per round only help when they justify the extra verification cost.

## Limitations and controls

Changing the draft path changes verification shapes and, for sampling, the order of random draws. **16 of 36 greedy response hashes matched** between the two builds. Output lengths also varied. The target weights, target sampler and verification checks were unchanged. These are performance tests and do not establish equivalent answer quality. As a repetition check, the maximum fraction of repeated eight-word sequences was 9.2% before and 7.6% after.

In a separate diagnostic, forcing width eight reached 5.22 tokens per round on the main set, but one prose completion repeated 75% of its eight-word sequences. That configuration also slowed down on holdout and chat. It was rejected.

The final release passed 20 Rust tests, including the sampling distribution, suffix matching, and split UTF-8 tests. In a separate check of 12 greedy continuations, seven matched exactly. In one 17,107-token prompt check, cold prefill was 7,255 tok/s before and 7,252 tok/s after. Extending that prompt by 16 uncached tokens took 59.0 and 58.5 ms respectively. These single observations are a regression check.

An experimental replay of 12 fixed greedy continuations tested whether gains persisted on the same text. With adaptive verification, the 32-token threshold and a 49,152-token draft vocabulary, replay rose from 4.05 to 4.27 tokens per round and 493.6 to 521.7 tok/s. Forcing width eight with a 10-token match requirement yielded 470.6 tok/s. Replay forced the next reference token on a mismatch and therefore cannot check output parity. The replay-only code is excluded from the server. The table above reports ordinary generations with the original vocabulary size.

An exploratory 90-request comparison before the UTF-8 fix found that reducing `--draft-vocab` from 98,304 to 49,152 raised overall throughput from 441.9 to 449.0 tok/s. The coding yield stayed at 5.89. This small difference on English prompts does not establish a benefit for rare tokens or other languages. The documented run keeps the original vocabulary.

## Reproduction

To summarize the included runs from the repository root, run

```bash
cd tp2
python3 scripts/compare_dflash.py benchmarks/dflash.jsonl previous tuned
```

To collect new results, build the [previous revision](https://github.com/zeddy89/ferrence/commit/1109e93df0eaa92afc72cb9f8eacef5442277ba7) and the current revision. Use identical [server flags](../README.md#serve) and a fresh server process per build. Keep the GPUs free of other clients. Run the following from the current `tp2/` directory in a separate terminal with the tuned server running. Use a new output file, then repeat with `name=previous` and the previous server on the same port. The client appends hashes and timing data without recording generated text.

```bash
name=tuned
for suite in main holdout chat; do
  python3 scripts/bench_dflash.py --url http://127.0.0.1:8080 \
    --label "$name-$suite" --suite "$suite" --tokens 256 --reps 3 --output repeat.jsonl
done
# After both runs
python3 scripts/compare_dflash.py repeat.jsonl previous tuned
```

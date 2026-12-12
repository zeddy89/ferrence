# Reproduce the Strix Halo measurements

See [the results](README.md) and [experiment log](experiments.md).

Use a Linux host with a single idle Radeon 8060S visible to ROCm. These commands create disposable source trees and use separate Cargo output directories. They leave other checkouts, serving ports and clock settings alone. Run from the candidate checkout with the PR history available. Use a filesystem with space for six release builds and at least 10 GB for traces. Keep the environment in a single Bash session. Set `Q4`, `Q5` and `Q8` to the absolute paths of the first GGUF shards and `DRAFT` to the absolute path of the Q8_0 drafter.

```bash
set -euo pipefail
export HIP_ARCH=gfx1151 ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
unset FERRENCE_STATIC_TMS FERRENCE_COPY_M16 FERRENCE_NO_COPY_DRAFT
unset FERRENCE_KV_VRAM_CTX FERRENCE_PREFETCH_PLE FERRENCE_NO_BATCHED_RECOVERY
unset FERRENCE_NO_ASYNC_DRAFT FERRENCE_WMMA_M FERRENCE_NO_QSA
unset STRIX_LONG_REPLAY STRIX_WIDE_REPLAY STRIX_FULL_TAPS STRIX_EAGER STRIX_CHECKPOINT_REPLAY
export PATH=/opt/rocm/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib
root=$PWD
out=$(mktemp -d)
echo "$out"
unset CARGO_TARGET_DIR
flags=(--locked --release --no-default-features --features hip)
for entry in base=4de697f testbase=3f36fa9 ordered=0d12f5b preperf=b997c63 perf=4d61b66 latest=HEAD
do
    dest="$out/${entry%=*}.src"
    mkdir "$dest"
    git archive "${entry#*=}" | tar -xf - -C "$dest"
    if [[ $entry == ordered=* ]]; then
        # Backport the workspace synchronization change by itself.
        git diff -U2 ec1ef1d^ ec1ef1d -- cuda/prefill_blas_impl.cuh |
            (cd "$dest" && patch -p1 -F0)
    fi
    (cd "$dest" && cargo build "${flags[@]}")
    cp "$dest/target/release/ferrence" "$out/${entry%=*}"
done
"$out/perf" --probe
(cd "$out/latest.src" && bash scripts/test_strix.sh)
```

The primary tables label the original candidate `perf`. Commit `4d61b66` contains its production code from `d293e94` plus the expanded test suite. The `latest` build includes subsequent changes. Use separate result paths for those comparisons. Check the probe for the 8060S before proceeding. The [model hashes](results/models.sha256) use basenames so they can be checked with `sha256sum -c` in a directory containing the two shards per target and the drafter. The single-device HIP path uses both pipeline stages on this APU. Stock ROCm is the primary runtime. Record any environment overrides and check that the same runtime actually loaded for each pair. For a new run use an empty output directory. Benchmark logs and reply files are created exclusively.

The executable SHA-256 identifies the measured file on that machine. A clean rebuild of the same production code produced a different file hash. The host `.text` and `.rodata` sections and all four GPU `.text` sections matched byte for byte. The GPU images differed in symbol and hash tables, with one different `__hip_cuid_` identifier in each. Check the source revision, compilation flags and [logit hashes](quality.md#ordered-replay-hashes) separately. Use fresh build directories even when comparing two nearby revisions.

To reproduce individual changes after the main comparison, use the named revisions in the follow-up sections. The helper builds each revision once in the disposable directory.

```bash
build_variant() {
    local label=$1 revision=$2
    local dest="$out/$label.src"
    mkdir "$dest"
    git archive "$revision" | tar -xf - -C "$dest"
    (cd "$dest" && cargo build "${flags[@]}")
    cp "$dest/target/release/ferrence" "$out/$label"
}
```

## Matched HTTP requests

```bash
common=(--dflash "$DRAFT" --kv q8 --vocab 98304 --verify auto --gamma 1.15
        --ctx 65536 --batch 512 --cache-mb 0 --prime-ple --tokens 512
        --reps 2 --rows 720 --cases code,rust,chat,brief,fix,invoice,patch,edit,revision,long)
for quant in Q5 Q4 Q8
do
    for order in ab ba
    do
        pair=(base perf)
        if [[ $order == ba ]]; then pair=(perf base); fi
        result="$out/$quant-$order"
        python3 scripts/bench_strix.py --model "${!quant}" "${common[@]}" \
            --output "$result.jsonl" --replies "$result-replies.jsonl" \
            "$out/${pair[0]}" "$out/${pair[1]}"
    done
    python3 scripts/compare_strix.py --check-replies --allow-drift "$out/$quant-ab.jsonl" "$out/$quant-ba.jsonl"
done
```

Each server gets one 1,121-token warm-up before measured requests. The harness starts a fresh server on loopback port 18064 and checks the device, health, request count, cache and DFlash counters. `--prime-ple` touches pages in the second shard before the warm-up to reduce first-touch disk stalls. Check `major_faults` to see whether any were still evicted. It is specific to these two-shard models. For a cold run replace that option with `--cold-reflink DIR`, where DIR is on the same copy-on-write filesystem as the GGUFs. The latter uses private inodes and leaves the system page cache in place. Avoid combining the two options when measuring initial disk faults. Use `--cache-mb 4096` to add a prefix extension, an unrelated request and a full restore. Omit `--dflash` to run the autoregressive control.

The prompt hash includes the full request. Only the inventory changes between repetitions, with a matching report number for each pair. `chat` uses the default reasoning behavior and `brief` disables thinking on the same dialogue. Compare each pair of executables and each configuration separately. By default the comparator requires identical reply hashes, lengths and stop reasons, including warm-ups. `--allow-drift` reports live differences while still checking the inputs, configuration, retrieval, counters and run completeness.

The optional `--check-replies` reads each `<stem>-replies.jsonl` alongside its metrics, verifies the hashes, recalculates all task checks and counts edit formats. It classifies each visible edit after stripping boundary newlines as plain, contained in one Markdown code block, accompanied by extra text, or incomplete. Keep reply files private. The published metrics contain digests and checks, so omit this option when using only those files.

For clock and temperature sampling, set `GPU` to the sysfs device directory of the measured card (for example `/sys/class/drm/card1/device`). Check the card assignment locally. In the loop above, prefix each benchmark command with `python3 scripts/strix_telemetry.py "$GPU" "$result.csv"`. Keep the CSV next to its corresponding JSONL with the same stem. Use these readings to check for changes in temperature, power or clock distribution. The wrapper reads the system state and leaves the performance policy alone.

For the repeatability check, repeat the master-first arm with the fixed timing table. Keep the automatic width selection.

```bash
for quant in Q8 Q4 Q5
do
    stem="$out/static-$quant"
    FERRENCE_STATIC_TMS=1 python3 scripts/bench_strix.py --model "${!quant}" "${common[@]}" \
        --output "$stem.jsonl" --replies "$stem-replies.jsonl" "$out/base" "$out/perf"
    python3 scripts/compare_strix.py --check-replies --allow-drift --details "$stem.jsonl"
done
```

### Additional controls

```bash
q5_run() {
    local stem=$1 left=$2 right=$3
    shift 3
    python3 scripts/bench_strix.py --model "$Q5" --prime-ple --reps 1 \
        --output "$out/$stem.jsonl" --replies "$out/$stem-replies.jsonl" \
        "$@" "$out/$left" "$out/$right"
}
focus=(--dflash "$DRAFT" --tokens 256 --rows 720 --cases code,chat,edit,long)
for quant in Q5 Q4 Q8
do
    # Same token grouping, no copies, same ordered prefill arithmetic.
    stem="$out/fixed-$quant"
    FERRENCE_STATIC_TMS=1 FERRENCE_NO_COPY_DRAFT=1 python3 scripts/bench_strix.py \
        --model "${!quant}" --dflash "$DRAFT" --verify 8 --tokens 384 --rows 720 \
        --prime-ple --reps 1 --cases code,rust,chat,brief,fix,invoice,patch,edit,revision,long \
        --output "$stem.jsonl" "$out/ordered" "$out/perf"
    python3 scripts/compare_strix.py --baseline ordered "$stem.jsonl"

    # Short prompts bypass the grouped prefill path on both releases.
    stem="$out/short-$quant"
    FERRENCE_STATIC_TMS=1 FERRENCE_NO_COPY_DRAFT=1 python3 scripts/bench_strix.py \
        --model "${!quant}" --dflash "$DRAFT" --verify 8 --tokens 320 --prime-ple --reps 2 \
        --cases tiny,query,hello,story --output "$stem.jsonl" "$out/base" "$out/perf"
    python3 scripts/compare_strix.py --allow-drift "$stem.jsonl"
done
FERRENCE_STATIC_TMS=1 FERRENCE_NO_COPY_DRAFT=1 q5_run fixed-base base perf \
    --dflash "$DRAFT" --verify 8 --tokens 384 --rows 720 \
    --cases code,rust,chat,brief,fix,invoice,patch,edit,revision,long

FERRENCE_STATIC_TMS=1 q5_run eager base perf "${focus[@]}" --no-graphs
FERRENCE_STATIC_TMS=1 q5_run cached base perf "${focus[@]}" --cache-mb 4096
FERRENCE_STATIC_TMS=1 q5_run fp16 base perf "${focus[@]}" --kv f16
FERRENCE_STATIC_TMS=1 FERRENCE_KV_VRAM_CTX=4096 \
    q5_run spill base perf "${focus[@]}"
q5_run ar base perf --tokens 160 --rows 720 --cases code,chat,edit,long
FERRENCE_STATIC_TMS=1 q5_run fullvoc base perf "${focus[@]}" --vocab 0
FERRENCE_STATIC_TMS=1 q5_run sample base perf --dflash "$DRAFT" \
    --cases sample,fix,invoice,brief --tokens 256
q5_run answers5 base perf --dflash "$DRAFT" --cases rust,chat,brief --tokens 4096

for wide in 0 1
do
    FERRENCE_STATIC_TMS=1 FERRENCE_COPY_M16=$wide python3 scripts/bench_strix.py \
        --model "$Q5" --dflash "$DRAFT" --tokens 512 --rows 720 --prime-ple --reps 1 \
        --cases code,chat,edit,patch,revision,long --output "$out/wide-$wide.jsonl" "$out/perf"
done

FERRENCE_STATIC_TMS=1 q5_run cap40long preperf perf --dflash "$DRAFT" \
    --ctx 524288 --batch 1536 --cases long --tokens 256 --rows 20000
FERRENCE_STATIC_TMS=1 q5_run million base perf --dflash "$DRAFT" \
    --ctx 1048576 --batch 1536 --cases long --tokens 256 --rows 40400
```

The first loop compares the ordered control with the candidate, then master with the candidate on four very short prompts. The latter still has a longer warm-up. Check the per-case counts to distinguish the warm-up from the measured replies. `preperf` is the control immediately before the final tile size change. Use `python3 scripts/compare_strix.py --baseline preperf "$out/cap40long.jsonl"` for that pair.

The last test needs room for the extra KV and takes considerably longer than the short suite. The ordinary KV placement uses the engine's default spill threshold. A single retrieval is a functional check. Look at the actual prompt count and passphrase as well as throughput. The full-vocabulary run keeps the Q8_0 drafter. The sampling control uses temperature 0.6 only for the first case and the usual greedy setting for the others. The two wide runs intentionally change the setting on a single executable, so inspect their per-request records separately. Prefix restore has a separate `restore_ms` field. A cached token never counts as a new prefill token.

For the boundary regression, run a single candidate with `--model "$Q5" --dflash "$DRAFT" --ctx 2048 --verify 8 --cases boundary --reps 10 --tokens 10`. Check the output counts 1 through 10, a length stop and a prompt plus generation total of 2,048. Earlier builds can stop after one token. The CLI equivalent requests twelve tokens with seven positions left. Test both with and without a drafter.

```bash
ids=$(python3 -c 'print(",".join(["760"]*2041))')
for mode in ar df
do
    extra=()
    if [[ $mode == df ]]; then extra=(--dflash "$DRAFT"); fi
    "$out/perf" --model "$Q5" "${extra[@]}" --kv-quant q8 --max-ctx 2048 --max-batch 512 \
        --draft-vocab 98304 --verify-m 8 --adapt-gamma 1.15 --max-tokens 12 --token-ids "$ids"
done
```

### Streaming latency

Use the same two test suites with streaming enabled. A loopback client requests usage, measures text arrival and reconstructs the complete reply for hashing. The first run fixes M=8, disables copying and uses the ordered control. The second runs live adaptation against unmodified master. The verifier's wall timing and the client's stream gaps measure different things.

```bash
FERRENCE_STATIC_TMS=1 FERRENCE_NO_COPY_DRAFT=1 q5_run sse-fixed ordered perf \
    --dflash "$DRAFT" --tokens 384 --rows 720 --verify 8 --stream \
    --cases code,rust,chat,brief,fix,invoice,patch,edit,revision,long
q5_run sse-live base perf --dflash "$DRAFT" --tokens 512 --rows 720 --stream \
    --cases code,chat,brief,edit,long
python3 scripts/compare_strix.py --check-replies --details --baseline ordered "$out/sse-fixed.jsonl"
python3 scripts/compare_strix.py --check-replies --details --allow-drift "$out/sse-live.jsonl"
```

The harness also accepts `--temperature` to override all measured cases while leaving warm-up greedy. With a prefix cache it records Linux process RSS after each reply, anonymous RSS, the high-water mark, and the engine's reported cache entries and MiB. Process RSS can include file-backed embeddings. Use the GPU counters separately for device allocations.

### Additional prompts

Use a separate pair of runs for four programming prompts, three conversations and a longer document. The `_brief` suffix requests an answer with thinking disabled. The ledger puts three synthetic codes at 10%, 50% and 90% of the rows and asks for them in a different order. `retrieved` counts distinct hits. `ordered_codes` also checks their order and excludes extra text.

```bash
additional=(--dflash "$DRAFT" --tokens 896 --rows 1400
    --cases parser_brief,go_brief,debug,sql,travel_brief,book_brief,french_brief,lookup)
q5_run other-q5-ab base perf "${additional[@]}"
q5_run other-q5-ba perf base "${additional[@]}"
python3 scripts/compare_strix.py --allow-drift "$out"/other-q5-{ab,ba}.jsonl
```

Three other cases (`expand`, `shrink`, `route`) change an identifier or path repeated in 22 lines. Use `--cases code,chat,brief,edit,revision,patch,expand,shrink,route,long --tokens 512 --rows 720` with `FERRENCE_STATIC_TMS=1`. Check both `exact_lines` and `whole_edit`. The second requires all lines in the right order as one continuous span. No generated code runs in any of these tests.

### Retrieval past the KV split

Use a 9,600-row ledger with one code near the beginning, a second near the midpoint and a third near the end. The requested order differs from the order in the input. The matching rule compares the whole whitespace-split answer with the three expected codes. The adaptive policy uses a fixed timing table here.

```bash
for quant in Q5 Q4 Q8
do
    pair=(perf base)
    if [[ $quant == Q4 ]]; then pair=(base perf); fi
    result="$out/deep-$quant"
    FERRENCE_STATIC_TMS=1 python3 scripts/bench_strix.py --model "${!quant}" --dflash "$DRAFT" \
        --cases lookup --tokens 256 --reps 1 --rows 9600 --batch 1536 --ctx 393216 --prime-ple \
        --output "$result.jsonl" --replies "$result-replies.jsonl" \
        "$out/${pair[0]}" "$out/${pair[1]}"
done
python3 scripts/compare_strix.py --check-replies --allow-drift "$out"/deep-Q{4,5,8}.jsonl
```

## Numerical controls

The unmodified master uses floating-point atomic additions in sparse expert prefill. Arrival order can change the result even across runs of the same executable. `testbase` contains the native HIP test-linkage fix only. `ordered` includes the early prompt-state, ring and copy-bound fixes plus a reduction in router order. The synchronization patch orders its new workspace clears on the consuming stream. Without that patch the first prefill could overwrite freshly computed routing positions. Use the latter to isolate numerical drift in subsequent optimizations. The helper modules below are compiled only for tests.

```bash
for build in testbase ordered
do
    src="$out/$build.src/src"
    cp src/strix_quality.rs src/strix_reference.rs "$src/"
    printf '\n#[cfg(test)]\nmod strix_quality;\n' >> "$src/main.rs"
done
cp "$out/perf.src/src/strix_replay.rs" "$out/ordered.src/src/"
printf '\n#[cfg(test)]\nmod strix_replay;\n' >> "$out/ordered.src/src/main.rs"

run_test() {
    local build=$1 test=$2
    (cd "$out/$build.src" && cargo test "${flags[@]}" -- \
        "$test" --exact --ignored --nocapture --test-threads=1)
}
export STRIX_DRAFT="$DRAFT" STRIX_EXAMPLES="$root/scripts/strix-quality.jsonl"
for quant in Q5 Q4 Q8
do
    export STRIX_MODEL="${!quant}"
    for label in testbase-a testbase-b ordered perf
    do
        STRIX_SCORES="$out/$quant-$label.scores" \
            run_test "${label%-?}" strix_quality::score_continuations
    done
    cmp "$out/$quant-ordered.scores" "$out/$quant-perf.scores"
    for build in ordered perf
    do
        STRIX_TRACE="$out/$quant-$build.ref" \
            run_test "$build" strix_replay::replay_logits
    done
    cmp "$out/$quant-ordered.ref" "$out/$quant-perf.ref"
done
```

Scores contain example name, position, supplied token, target argmax and negative log probability in nats. The fixed text test computes a full FP64 softmax on the CPU over target logits. It uses the target graphs with eight inputs and feeds back the supplied text. The replay test instead cycles through widths 2 to 8 with partial and full commits. It saves the first output, seven draft IDs and confidences per round, every verified argmax and all 248,320 FP32 logits for every row, including rejected rows. The ordinary replay uses about 495 MB per file.

```bash
export STRIX_MODEL="$Q5"
STRIX_LONG_REPLAY=1 STRIX_FULL_TAPS=1 STRIX_TRACE="$out/long-ordered.ref" \
    run_test ordered strix_replay::replay_logits
STRIX_LONG_REPLAY=1 STRIX_TRACE="$out/long-perf.ref" \
    run_test perf strix_replay::replay_logits
cmp "$out/long-ordered.ref" "$out/long-perf.ref"
for build in ordered perf
do
    taps=0
    if [[ $build == ordered ]]; then taps=1; fi
    FERRENCE_KV_VRAM_CTX=262144 STRIX_LONG_REPLAY=spill STRIX_FULL_TAPS="$taps" \
        STRIX_TRACE="$out/spill-$build.ref" run_test "$build" strix_replay::replay_logits
done
cmp "$out/spill-ordered.ref" "$out/spill-perf.ref"
for eager in 0 1
do
    STRIX_WIDE_REPLAY=1 STRIX_EAGER="$eager" STRIX_TRACE="$out/wide-$eager.ref" \
        run_test perf strix_replay::replay_logits
done
cmp "$out/wide-0.ref" "$out/wide-1.ref"
```

The long replay uses 3,072-token batches and contexts through 36,947. It crosses the drafter ring and hierarchical selection thresholds. The spill replay uses 1,536-token batches through 267,457 tokens. Confirm the tiered KV message reports 262,144 resident rows. Both controls request the full draft history. The wide test alternates 16 and 8 rows across six prompts. It grows prefill scratch after graph capture, then returns to the starting length. `STRIX_EAGER=1` disables target graphs in the replay while keeping the drafter graph.

### DFlash2 without graphs

For the original `perf` build the wide test kept the drafter graph. At `654e73e`, the replay's eager setting applies to both components. Copy the new test into the original optimized source to measure the previous eager drafter under the same conditions. Perform the earlier controls before this replacement.

```bash
build_variant eag1 654e73e
FERRENCE_STATIC_TMS=1 q5_run eagnew perf eag1 "${focus[@]}" --no-graphs
python3 scripts/compare_strix.py --baseline perf --allow-drift --check-replies "$out/eagnew.jsonl"
cp "$out/eag1.src/src/strix_replay.rs" "$out/perf.src/src/"
STRIX_MODEL="$Q5" STRIX_EAGER=1 STRIX_TRACE="$out/old-eager.ref" \
    run_test perf strix_replay::replay_logits
python3 scripts/compare_strix_scores.py --replay "$out/old-eager.ref" "$out/Q5-perf.ref"
for quant in Q5 Q4 Q8
do
    STRIX_MODEL="${!quant}" STRIX_EAGER=1 STRIX_TRACE="$out/$quant-eager.ref" \
        run_test eag1 strix_replay::replay_logits
    cmp "$out/$quant-eager.ref" "$out/$quant-perf.ref"
done
STRIX_MODEL="$Q5" STRIX_TRACE="$out/new-graphs.ref" run_test eag1 strix_replay::replay_logits
cmp "$out/new-graphs.ref" "$out/Q5-perf.ref"
```

### Autoregressive decoding

Leave DFlash2 off. Run both orders. `ar1` was timed on the `perf` source with the joined decode graph in `de34bd0`. That revision also includes the eager drafter change, which is inactive here. Its graph path uses the existing full-row readback helper when a caller requests logits.

```bash
build_variant ar1 de34bd0
for name in arjoined arjoined-b
do
    pair=(perf ar1)
    if [[ $name == arjoined-b ]]; then pair=(ar1 perf); fi
    python3 scripts/bench_strix.py --model "$Q5" --cases code,chat,edit,long \
        --tokens 256 --rows 720 --prime-ple --reps 1 \
        --output "$out/$name.jsonl" --replies "$out/$name-replies.jsonl" \
        "$out/${pair[0]}" "$out/${pair[1]}"
done
python3 scripts/compare_strix.py --baseline perf --check-replies --details \
    "$out/arjoined.jsonl" "$out/arjoined-b.jsonl"
for build in perf ar1
do
    src="$out/$build.src/src"
    mkdir -p "$src/engine"
    cp scripts/strix_decode.rs "$src/engine/"
    printf '\n#[cfg(test)]\nmod strix_decode;\n' >> "$src/engine.rs"
    for logits in 0 1
    do
        STRIX_MODEL="$Q5" STRIX_AR_LOGITS=$logits STRIX_TRACE="$out/$build-$logits.ar" \
            run_test "$build" engine::strix_decode::decode_rows
        cmp "$out/perf-0.ar" "$out/$build-$logits.ar"
    done
done
FERRENCE_KV_VRAM_CTX=4096 STRIX_MODEL="$Q5" STRIX_AR_LOGITS=1 STRIX_TRACE="$out/spill.ar" \
    run_test ar1 engine::strix_decode::decode_rows
cmp "$out/perf-0.ar" "$out/spill.ar"
```

### Replaying the adaptive decisions

For a comparison at identical decode work, record one sequence on the candidate and replay it on both builds. This test uses actual drafter and target inference and the fixed timing table to choose M. It uses the same five workloads in every pass, with a 384-token limit and no prompt copying. The second pass checks that the ordered control reproduces the candidate's target and draft predictions. The last four passes measure performance in both orders. Use the numerical control builds and `run_test` above.

```bash
python3 scripts/strix_schedule.py --inputs > "$out/schedule-inputs.jsonl"
for build in testbase ordered perf
do
    src="$out/$build.src/src"
    if [[ $build == testbase ]]; then
        sed 's/!df.needs_prefill_taps(remaining)/false/' scripts/strix_schedule.rs > "$src/strix_schedule.rs"
    else
        cp scripts/strix_schedule.rs "$src/"
    fi
    printf '\n#[cfg(test)]\n#[path = "strix_schedule.rs"]\nmod schedule;\n' >> "$src/server.rs"
done
for quant in Q5 Q4 Q8
do
    export STRIX_MODEL="${!quant}" STRIX_SCHEDULE="$out/$quant-steps.json"
    rows="$out/$quant-steps.jsonl"
    for pass in record ordered testbase-a perf-a perf-b testbase-b
    do
        (
            unset STRIX_REQUESTS STRIX_ALLOW_ATOMICS
            build=${pass%-?}
            if [[ $pass == record ]]; then
                export STRIX_REQUESTS="$out/schedule-inputs.jsonl"
                build=perf
            fi
            if [[ $build == testbase ]]; then export STRIX_ALLOW_ATOMICS=1; fi
            run_test "$build" server::schedule::matched_rounds
        ) > "$out/$quant-$pass.log" 2>&1
        sed -n 's/^.*SCHEDULE \({.*}\)$/\1/p' "$out/$quant-$pass.log" >> "$rows"
        sha256sum "$STRIX_SCHEDULE"
    done
    python3 scripts/strix_schedule.py --results "$rows"
done
```

Check that the schedule hash stays constant across passes of each model. The file stores the prompt, first prediction, seven draft IDs and confidence bits per step, target predictions and commit lengths. Keep it local if it contains private prompts or generated text. Each replay runs the neural drafter, supplies the recorded tokens to the verifier and feeds back the recorded prefix, even when predictions change. The parser rejects changes in token counts, verification widths or aggregate recovery work, and any prediction or confidence changes on the ordered builds. Baseline changes are counted separately. Report committed positions including a possible verified stop. Exclude the first output supplied by prompt processing and the warm-up.

### Draft candidate coverage

Run the test on the candidate after defining `run_test` and exporting the example and draft paths above. It reads candidate IDs back to the CPU every round, so use [these observations](experiments.md#how-much-could-a-different-dflash2-policy-recover) only for coverage. Each output line gives a case name, start count, actual committed tokens, tokens covered by seven proposals, tokens possible with ideal ranking, first mismatches missing from the 16 candidates and the subset beyond the shortlist.

```bash
for quant in Q4 Q5 Q8
do
    export STRIX_MODEL="${!quant}"
    run_test perf dflash::coverage::candidate_coverage | tee "$out/$quant-coverage.log"
    awk '/^COVERAGE / {n+=$3; a+=$4; b+=$5; c+=$6; d+=$7; e+=$8; cases++}
         END {if (cases!=16 || !n) exit 1; print n,a/n,b/n,c/n,d,e}' "$out/$quant-coverage.log"
done
```

### Repeated continuation scores

The second set uses two cuts from each of the 21 Rust and Markdown files selected in the base revision. The SHA-256 of the 42-line input here was `7473b89035035c3729df68821b8982cc6b5f8ca617a129a4a42fff221a4d782b`. Use the same file on both sides. The comparator checks names, token positions and supplied tokens. It does not record the input prefixes.

```bash
# Four more baseline passes through the same 16 examples.
for n in 1 2 3 4
do
    cat scripts/strix-quality.jsonl
done > "$out/four.jsonl"

python3 scripts/strix_source_examples.py "$out/base.src" > "$out/source.jsonl"
cat "$out/source.jsonl" "$out/source.jsonl" > "$out/twice.jsonl"
for quant in Q5 Q4 Q8
do
    export STRIX_MODEL="${!quant}"
    STRIX_EXAMPLES="$out/four.jsonl" STRIX_SCORES="$out/$quant-extra.scores" \
        run_test testbase strix_quality::score_continuations
    python3 scripts/compare_strix_scores.py "$out/$quant-perf.scores" \
        "$out/$quant-testbase-a.scores" "$out/$quant-testbase-b.scores" "$out/$quant-extra.scores"

    STRIX_EXAMPLES="$out/twice.jsonl" STRIX_SCORES="$out/$quant-base-text.scores" \
        run_test testbase strix_quality::score_continuations
    for label in ordered perf
    do
        STRIX_EXAMPLES="$out/source.jsonl" STRIX_SCORES="$out/$quant-$label-text.scores" \
            run_test "$label" strix_quality::score_continuations
    done
    cmp "$out/$quant-ordered-text.scores" "$out/$quant-perf-text.scores"
    python3 scripts/compare_strix_scores.py "$out/$quant-perf-text.scores" "$out/$quant-base-text.scores"
done
```

### Public assistant reference

For a separate target quality comparison, use the [Basalt Qwen4-35B-A3B assistant reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/blob/e14d1967ab5158458babf2b79c894667b6df20f5/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors). Only the aggregate metrics for each conversation need to be retained. The script uses the same definitions and bootstrap seed as the TP2 comparison.

```bash
export STRIX_REFERENCE="$out/assistant.safetensors"
curl -fL --proto '=https' -o "$STRIX_REFERENCE" \
    'https://huggingface.co/datasets/jesdga/basalt-quality-v2/resolve/e14d1967ab5158458babf2b79c894667b6df20f5/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors'
echo "6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957  $STRIX_REFERENCE" | sha256sum -c -
export STRIX_STRIDE=5
for quant in Q4 Q5 Q8
do
    export STRIX_MODEL="${!quant}"
    pair=(testbase perf)
    if [[ $quant == Q5 ]]; then pair=(perf testbase); fi
    for build in "${pair[@]}"
    do
        run_test "$build" strix_quality::reference::assistant_reference |
            grep '^QUALITY ' > "$out/$quant-assistant-$build.txt"
    done
    python3 scripts/compare_strix_scores.py --assistant \
        "$out/$quant-assistant-perf.txt" "$out/$quant-assistant-testbase.txt"
done
```

Starting at conversation zero, score every fifth conversation at a 36,864-token context limit with batch 512. This includes 84 conversations, two of them with more than 8,000 tokens. Set `STRIX_STRIDE=1` for a separate full pass. Prefill the prefix before the first assistant prediction and feed the supplied tokens in groups of eight thereafter. A single trailing input is padded to two. Only rows predicting an assistant token count. No drafter runs during this check.

Top-1 agreement uses the first reference ID. KL divergence uses the BF16 log probabilities of each stored ID and one combined bucket for the remaining probability mass. The denominator for the perplexity ratio includes only positions where the next token has a stored BF16 probability. Normalization of the measured logits uses the full vocabulary. For each metric the comparator draws 2,000 paired samples of whole conversations with replacement and reports the 2.5th and 97.5th percentiles of the difference. These intervals describe this sample and do not capture every source of run-to-run variation.

### Baseline self-comparison

The baseline has no method for skipping expired drafter taps. Always collect all taps in the test shim. Only use the ordinary 512-batch replay on this build. The first two prompts stay below the grouped expert prefill threshold. The trace prints the cumulative file length after each prompt. Compare the full file for the ordered control and the first two prompts for the atomic baseline. Later prompts exercise the variable summation order.

```bash
sed 's/!df.needs_prefill_taps(remaining)/false/' "$out/perf.src/src/strix_replay.rs" > "$out/testbase.src/src/strix_replay.rs"
printf '\n#[cfg(test)]\nmod strix_replay;\n' >> "$out/testbase.src/src/main.rs"
for quant in Q5 Q4 Q8
do
    export STRIX_MODEL="${!quant}"
    for pass in a b
    do
        STRIX_FULL_TAPS=1 STRIX_TRACE="$out/$quant-$pass.ref" run_test testbase strix_replay::replay_logits
        # Full bytes of the first two prompts with this exact vocabulary.
        cmp -n 235411004 "$out/$quant-$pass.ref" "$out/$quant-perf.ref"
    done
    sha256sum "$out/$quant-"{a,b,ordered,perf}.ref
    python3 scripts/compare_strix_scores.py --replay "$out/$quant-b.ref" "$out/$quant-a.ref"
    python3 scripts/compare_strix_scores.py --replay "$out/$quant-perf.ref" "$out/$quant-a.ref"
    python3 scripts/compare_strix_scores.py --replay "$out/$quant-perf.ref" "$out/$quant-b.ref"
done
```

### Isolating prefill

For a second ordered comparison start with `testbase`. Bring in only the native build switch and prefill files from `0d12f5b` plus the routing workspace synchronization from `ec1ef1d`. This keeps the original drafter, ring, verifier, recovery, attention and dispatch code. As in the self-comparison, record all prefill taps.

```bash
dest="$out/strict.src"
mkdir "$dest"
git archive 3f36fa9 | tar -xf - -C "$dest"
git archive 0d12f5b build.rs cuda/prefill_blas_impl.cuh hip/prefill_strix.cuh hip/prefill_wmma.cuh |
    tar -xf - -C "$dest"
git diff -U2 ec1ef1d^ ec1ef1d -- cuda/prefill_blas_impl.cuh |
    (cd "$dest" && patch -p1 -F0)
cp "$out/testbase.src/src/strix_replay.rs" "$dest/src/"
printf '\n#[cfg(test)]\nmod strix_replay;\n' >> "$dest/src/main.rs"
for quant in Q4 Q5 Q8
do
    STRIX_MODEL="${!quant}" STRIX_FULL_TAPS=1 STRIX_TRACE="$out/$quant-strict.ref" \
        run_test strict strix_replay::replay_logits
    cmp "$out/$quant-perf.ref" "$out/$quant-strict.ref"
done
STRIX_MODEL="$Q5" STRIX_FULL_TAPS=1 STRIX_LONG_REPLAY=1 STRIX_TRACE="$out/long-strict.ref" \
    run_test strict strix_replay::replay_logits
cmp "$out/long-perf.ref" "$out/long-strict.ref"
```

### Original kernels in router order

The two ordered controls above use the new prefill implementation. For an independent check use the original WMMA down projection and the original atomic additions. The [test patch](../../scripts/strix_order_reference.patch) runs a separate pass for each router slot. It assumes distinct top-eight expert IDs. The model has 256 experts, and the baseline reserves 512 buckets. The other 256 buckets have no rows. It deliberately computes the projection eight times. Apply it to a fresh test build only.

```bash
dest="$out/serial.src"
mkdir "$dest"
git archive 3f36fa9 | tar -xf - -C "$dest"
(cd "$dest" && patch -p1 -F0) < scripts/strix_order_reference.patch
git show ed68c0b:src/strix_replay.rs | sed 's/!df.needs_prefill_taps(remaining)/false/' > "$dest/src/strix_replay.rs"
printf '\n#[cfg(test)]\nmod strix_replay;\n' >> "$dest/src/main.rs"
for quant in Q4 Q5 Q8
do
    STRIX_MODEL="${!quant}" STRIX_FULL_TAPS=1 STRIX_TRACE="$out/$quant-serial.ref" \
        run_test serial strix_replay::replay_logits
    cmp "$out/$quant-perf.ref" "$out/$quant-serial.ref"
done
```

### Expert tiles in shared memory

The isolated `pad1` test used the change to `hip/prefill_strix.cuh` from `9c8baa7` on top of `perf`. For a reproduction with that revision directly, keep graphs and DFlash2 on so the changes to eager draft and autoregressive execution remain inactive.

```bash
build_variant pad1 9c8baa7
for quant in Q4 Q8 Q5
do
    pair=(perf pad1)
    if [[ $quant == Q8 ]]; then pair=(pad1 perf); fi
    name="pad-$quant"
    FERRENCE_STATIC_TMS=1 python3 scripts/bench_strix.py --model "${!quant}" --dflash "$DRAFT" \
        --cases code,chat,edit,long --tokens 256 --reps 1 --rows 720 --prime-ple \
        --replies "$out/$name-replies.jsonl" --output "$out/$name.jsonl" \
        "$out/${pair[0]}" "$out/${pair[1]}"
    python3 scripts/compare_strix.py --baseline perf --check-replies "$out/$name.jsonl"
    STRIX_MODEL="${!quant}" STRIX_TRACE="$out/$quant-pad1.ref" run_test pad1 strix_replay::replay_logits
    cmp "$out/$quant-perf.ref" "$out/$quant-pad1.ref"
done
```

### Prompt batch size

The built-in prompt test uses a fixed repeating token sequence, a 256-token warm-up and three measurements with a state reset before each. These are synthetic target prefill numbers. Compare them with HTTP prefill separately.

```bash
for quant in Q5 Q8 Q4
do
    sizes=(512 1536)
    if [[ $quant == Q5 ]]; then sizes+=(256 1024 2048); fi
    i=0
    for batch in "${sizes[@]}"
    do
        pair=(base perf)
        if (( i % 2 )); then pair=(perf base); fi
        for build in "${pair[@]}"
        do
            "$out/$build" --model "${!quant}" --kv-quant q8 --max-ctx 65536 \
                --max-batch "$batch" --bench-prefill 6144,8192
        done
        ((i+=1))
    done
done
```

## Latency and counters

```bash
export FERRENCE_REPLAY_M8_ONLY=1
for quant in Q5 Q4 Q8
do
    pair=(base perf)
    if [[ $quant == Q4 ]]; then pair=(perf base); fi
    for build in "${pair[@]}"
    do
        "$out/$build" --model "${!quant}" --kv-quant q8 --max-ctx 65536 --max-batch 512 \
            --draft-vocab 98304 --verify-m auto --adapt-gamma 1.15 \
            --bench-replay --replay-ctx 512 --replay-rounds 320
    done
done
replay=(--model "$Q5" --kv-quant q8 --max-ctx 65536 --max-batch 512
        --draft-vocab 98304 --verify-m auto --adapt-gamma 1.15 --bench-replay --replay-ctx 512)
for build in base perf
do
    rocprofv3 --kernel-trace --memory-copy-trace --stats -f csv \
        -d "$out/time-$build" -- "$out/$build" "${replay[@]}" --replay-rounds 16
    python3 scripts/profile_strix.py "$out/time-$build"/*/*kernel_trace.csv
    rocprofv3 --pmc GCEA_RDRAM_SIZE_REQ_sum GCEA_WDRAM_SIZE_REQ_sum \
        -f csv -d "$out/counters-$build" -- "$out/$build" "${replay[@]}" --replay-rounds 6
    python3 scripts/profile_strix.py "$out/counters-$build"/*/*counter_collection.csv --rounds 6
    rocprofv3 --pmc MemUnitBusy LDSBankConflict SQ_BUSY_CYCLES SQ_VALU_STARVE \
        -f csv -d "$out/mem-$build" -- "$out/$build" "${replay[@]}" --replay-rounds 6
    python3 scripts/profile_strix.py "$out/mem-$build"/*/*counter_collection.csv
done
```

For the copy reference, compile the repository microbenchmark against the clean baseline. Its static headings describe another GPU. The device line and single-device visibility determine where it actually runs. Pass the archive with a library search directory and name. Giving hipcc a literal archive after a HIP source made this driver parse the archive as source.

```bash
(
    cd "$out/base.src"
    mapfile -t libs < <(find target/release/build -name libferrence_hip.a -type f)
    test "${#libs[@]}" = 1
    hipcc --offload-arch=gfx1151 -std=c++20 -O3 -I. scripts/microbench_r9700.hip \
        -L"${libs[0]%/*}" -lferrence_hip -o "$out/copy"
    "$out/copy"
)
```

Use separate invocations for timings and hardware counters. The latter serialize work here. Replay commits four of eight inputs per round without a drafter. Time between successive embedding kernels includes the preceding recovery and any host, transfer or scheduling gaps. Summing kernel times can double-count overlap between streams. The profile script also reports time outside the union of all kernel intervals. The timing command skips four warm-up rounds and uses 15 complete intervals from the remaining 16. The counter command includes four warm-ups and six measured rounds when reporting traffic per step. It sums the read and write requests of the same named projection kernels on both builds. When profiling a different model or context, check its kernel names and the round count before interpreting these totals. The built-in rollback timer measures asynchronous submission, so use whole intervals when judging a recovery change.

### Working set at fixed arithmetic

Run on the 8060S using the pinned `perf` source and its matching HIP archive. This test bypasses the router, keeps 52 groups active and changes the number of distinct addresses for identical weights. A missing, nonfinite or changed output aborts the process. To collect the [address sweep](results/README.md#weight-reuse-at-fixed-work) in the same format as the published CSV, run from the repository root.

```bash
(
    set -euo pipefail
    src="$out/perf.src"
    mapfile -t libs < <(find "$src/target/release/build" -name libferrence_hip.a -type f)
    test "${#libs[@]}" -eq 1
    hipcc --offload-arch=gfx1151 -std=c++17 -O3 -ffast-math \
        -ffunction-sections -fdata-sections -Wl,--gc-sections \
        -I"$src" -I"$src/cuda" -I"$src/hip" scripts/strix_working_set.hip \
        -L"${libs[0]%/*}" -lferrence_hip -o "$out/working-set"
    echo 'run,type,phase,address_count,weight_MiB,median_us' > "$out/working-set.csv"
    for pass in 1 2 3
    do
        "$out/working-set" | awk -v pass="$pass" 'NR>1 {print pass,$0}' | \
            tr ' ' ',' >> "$out/working-set.csv"
    done
    test "$(wc -l < "$out/working-set.csv")" -eq 307
)
```

### Adaptive decode trace

Keep the drafter enabled for a separate profile with two CLI repetitions. The prompt is six tokens with this tokenizer. Keep the four spaces after the newline.

```bash
unset FERRENCE_REPLAY_M8_ONLY
for build in base perf
do
    PYTHONPATH=scripts python3 - "$out" "$build" "$Q5" "$DRAFT" <<'PY'
import subprocess
import sys
from bench_strix import prime_ple

out, build, model, draft = sys.argv[1:]
with prime_ple(model):
    subprocess.run([
        "rocprofv3", "--kernel-trace", "--memory-copy-trace", "--stats",
        "-f", "csv", "-d", f"{out}/adaptive-{build}", "--", f"{out}/{build}",
        "--model", model, "--dflash", draft, "--max-ctx", "65536", "--max-batch", "512",
        "--kv-quant", "q8", "--draft-vocab", "98304", "--adapt-gamma", "1.15",
        "--verify-m", "auto", "--max-tokens", "192", "--reps", "2",
        "--prompt", "def fibonacci(n):\n    ",
    ], check=True)
PY
    python3 scripts/profile_strix.py --draft "$out/adaptive-$build"/*/*kernel_trace.csv
done
```

Check that the width lists match before treating this as a cost comparison on the same sequence of shapes. The script uses one workgroup per row in `k_argmax_p2` to infer verification width. It requires one target verification for each complete draft interval in the last repetition and treats single-row samples as prompt boundaries. Use it only on this two-repeat CLI workload.

### Optional runtime comparison

If the alternate HIP runtime is already installed, set `HRX` to the directory containing its `libamdhip64.so`. This changes the search path for just the measured process. The stock Q5 controls use the same 512-token budget and the six cases from the wide comparison. The JSONL records include the SHA-256 of loaded runtime libraries.

```bash
FERRENCE_STATIC_TMS=1 LD_LIBRARY_PATH="$HRX:/opt/rocm/lib" \
    q5_run althrx base perf --dflash "$DRAFT" \
        --cases code,chat,edit,patch,revision,long --tokens 512
STRIX_MODEL="$Q5" STRIX_TRACE="$out/alternate.ref" LD_LIBRARY_PATH="$HRX:/opt/rocm/lib" \
    run_test perf strix_replay::replay_logits
cmp "$out/Q5-perf.ref" "$out/alternate.ref"
```

### Other backends

Use a separate archive for the compatibility builds. The host must have both toolchains for the full matrix. This checks release and test linkage, CPU-only tests and the placement algorithm in both hybrid builds. GPU-specific tests for NVIDIA require a separate machine with an NVIDIA device.

```bash
mkdir "$out/matrix"
git archive HEAD | tar -xf - -C "$out/matrix"
(
    cd "$out/matrix"
    export PATH=/usr/local/cuda/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/opt/rocm/lib
    export HIP_HOT_ARCH=gfx1201 HIP_COLD_ARCH=gfx1151 HIP_ARCH=gfx1151,gfx1201
    for feature in cuda hybrid hip-hybrid hip
    do
        args=(--locked --release --no-default-features --features "$feature")
        cargo build "${args[@]}"
        cargo test "${args[@]}" --no-run
        cargo test "${args[@]}" -- --skip engine::qsa_tests --skip engine::hip_moe_tests \
            --skip engine::strix::tests --skip hybrid::tests --test-threads=1
        if [[ $feature == *hybrid ]]
        then
            cargo test "${args[@]}" -- --exact hybrid::tests::test_variable_layer_nhot_equalizes_and_respects_budget
        fi
    done
)
```

For a synthetic hybrid test on the APU alone, keep only the 8060S visible and compile both halves for its architecture. Run the tests serially. This exercises the cold expert path, rebalance and DMA state tests with both device selectors pointing to the same physical device.

```bash
(
    cd "$out/matrix"
    export HIP_HOT_ARCH=gfx1151 HIP_COLD_ARCH=gfx1151 HIP_ARCH=gfx1151
    cargo test --locked --release --no-default-features --features hip-hybrid -- --test-threads=1
)
```

For the physical R9700 and 8060S check, use both devices only if idle and with enough memory available. The synthetic tests normally hardcode the hot GPU at zero, which is the integrated GPU on this host. The following changes the two rebalance fixtures in a disposable archive to use the production device selector. It also checks the placements before allocating the test data.

```bash
mkdir "$out/dual"
git archive 4d61b66 | tar -xf - -C "$out/dual"
(
    cd "$out/dual"
    export ROCR_VISIBLE_DEVICES=0,1 HIP_HOT_ARCH=gfx1201 HIP_COLD_ARCH=gfx1151
    unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES FERRENCE_HOT_GPU FERRENCE_COLD_GPU
    python3 - <<'PY'
from pathlib import Path
p=Path("src/hybrid.rs")
s=p.read_text()
assert s.count("let cuda_dev: c_int = 0;")>=2
s=s.replace("let cuda_dev: c_int = 0;",'''let (cuda_dev, cold, hot_name, cold_name) = super::select_hybrid_devices().unwrap();
        assert_ne!(cuda_dev, cold);
        assert!(cold_name.contains("8060S") && hot_name.contains("9700"));''',2)
p.write_text(s)
PY
    cargo test --locked --release --no-default-features --features hip-hybrid -- \
        hybrid::tests::test_rebalance_ --test-threads=1 --nocapture
)
```

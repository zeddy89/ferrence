#!/usr/bin/env python3
"""Compare paired single-user HIP measurements, including any output drift.

Each file must contain two consecutive runs, in either order. The default
requires exact reply hashes, stop reasons and output lengths. Pass --allow-drift
for live runs where the baseline itself varies. Mismatches are always counted.
"""

import argparse
import collections
import json
import math
import re
from pathlib import Path
import statistics

from bench_strix import RENAMES, digest, edited_text, quality, visible_text


SETTINGS = ("draft", "vocab", "ctx", "batch", "cache_mb", "verify", "gamma",
            "graphs", "static", "copy", "schema", "kv", "runtime", "flags", "cases", "repetitions")

OPTIONAL_SETTINGS = ("cold_reflink", "prime_ple", "stream")


def validate_run(path, run):
    first = run[0]
    constant = ("binary", "build", "model", *SETTINGS)
    if any(any(r.get(k) != first.get(k) for k in (*constant, *OPTIONAL_SETTINGS)) for r in run):
        raise ValueError(f"{path} changed configuration within a run")
    if first.get("schema") == 2:
        if not first.get("runtime") or any(k not in first for k in constant):
            raise ValueError(f"{path} missing benchmark metadata")
        names = list(first["cases"])
        if first["cache_mb"] and "long" in names:
            i = names.index("long") + 1
            names[i:i] = ["extend", "switch", "restore"]
        expected = [(-1, "warmup")] + [(i, case) for i in range(first["repetitions"]) for case in names]
        if [(r["rep"], r["case"]) for r in run] != expected or len(expected) < 2:
            raise ValueError(f"{path} incomplete workload")
    for i, rec in enumerate(run):
        if not all(f in rec and math.isfinite(rec[f]) and rec[f] >= 0
                   for f in ("decode", "prefill", "prompt_ms", "wall_s", "restore_ms", "accept")):
            raise ValueError(f"{path} row {i} has invalid timings or acceptance")
        for key in ("rss_kib", "anon_kib", "peak_rss_kib", "cache_entries", "cache_used_mib"):
            if key in rec and (not math.isfinite(rec[key]) or rec[key] < 0):
                raise ValueError(f"{path} row {i} invalid {key}")
        if rec.get("cache_used_mib", 0) > rec.get("cache_mb", 0):
            raise ValueError(f"{path} row {i} exceeds the cache budget")
        if rec.get("stream"):
            keys = ("first_ms", "gap_p95_ms", "max_gap_ms")
            limit = rec["wall_s"] * 1000
            visible = rec.get("first_visible_ms")
            if (any(k not in rec or not 0 <= rec[k] <= limit for k in keys)
                    or "first_visible_ms" not in rec
                    or (visible is not None and not rec["first_ms"] <= visible <= limit)
                    or rec["gap_p95_ms"] > rec["max_gap_ms"]
                    or rec.get("events", 0) < 1
                    or (rec["events"] == 1 and rec["max_gap_ms"])):
                raise ValueError(f"{path} row {i} invalid streaming measurements")
        n = rec["output"]
        if (n < 1 or n > rec.get("limit", n) or not 0 <= rec["cached"] <= rec["prompt"]
                or rec["wall_s"] == 0 or (n > 1 and not rec["decode"])):
            raise ValueError(f"{path} row {i} invalid token counts or missing timing")
        if not math.isclose(rec["prefill"] * rec["prompt_ms"], 1000 * (rec["prompt"] - rec["cached"])):
            raise ValueError(f"{path} row {i} inconsistent prefill rate")
        if rec["case"] in ("long", "restore") and rec.get("recall") is not True:
            raise ValueError(f"{path} row {i} failed retrieval on {rec['binary']}")
        if rec["draft"]:
            hist = rec["m2_to_8"]
            wide = rec["rounds"] - sum(hist)
            # The prefix supplies the first output. A verified EOS counts as
            # a commit but is excluded from the API completion token count.
            capacity = sum(m * count for m, count in enumerate(hist, 2)) + 16 * wide
            eos = int(rec["finish"] == "stop")
            if (len(hist) != 7 or min(hist) < 0 or wide < 0
                    or (wide and rec.get("flags", {}).get("FERRENCE_COPY_M16") != "1")
                    or not n - 1 <= rec["commits"] <= n - 1 + eos
                    or not rec["rounds"] <= rec["commits"] <= capacity
                    or not 0 <= rec["copies"] <= rec["rounds"]
                    or not math.isclose(rec["accept"] * rec["rounds"], rec["commits"])):
                raise ValueError(f"{path} row {i} inconsistent DFlash counters")


def pairs(path, baseline):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    if any("reply" in r for r in rows):
        raise ValueError(f"{path} contains saved replies. Pass the metrics files with --check-replies.")
    runs = [[r for r in rows if r["run"] == i] for i in range(2)]
    if not runs[0] or len(runs[0]) != len(runs[1]) or len(rows) != 2 * len(runs[0]):
        raise ValueError(f"{path} needs two complete runs of the same length")
    for run in runs:
        validate_run(path, run)
    if runs[0][0]["build"] == runs[1][0]["build"]:
        raise ValueError(f"{path} identical executable hashes")
    if runs[1][0]["binary"] == baseline:
        runs.reverse()
    if runs[0][0]["binary"] != baseline or runs[1][0]["binary"] == baseline:
        raise ValueError(f"{path} needs exactly one run of {baseline}")
    for i, (a, b) in enumerate(zip(*runs)):
        for field in (*SETTINGS, *OPTIONAL_SETTINGS, "case", "rep", "request", "model", "limit", "temp", "mode", "cached", "prompt"):
            if a.get(field) != b.get(field):
                raise ValueError(f"{path} row {i} differs in {field}: {a.get(field)} vs {b.get(field)}")
        yield a, b


def rates(rows):
    tokens = sum(r["output"] - 1 for r in rows)
    seconds = sum((r["output"] - 1) / r["decode"] for r in rows if r["decode"])
    commits = sum(r["commits"] for r in rows)
    rounds = sum(r["rounds"] for r in rows)
    proposed = sum(sum((m - 1) * count for m, count in enumerate(r["m2_to_8"], 2))
                   + 15 * (r["rounds"] - sum(r["m2_to_8"])) for r in rows)
    return (tokens / seconds if seconds else 0,
            commits / rounds if rounds else 0,
            statistics.median(r["prefill"] for r in rows),
            statistics.median(r["prompt_ms"] for r in rows),
            100 * (commits - rounds) / proposed if proposed else 0,
            statistics.median(r["wall_s"] for r in rows))


def matches(a, b):
    return all(a[f] == b[f] for f in ("sha256", "finish", "output"))


def repeat_matches(rows):
    """All unordered pairs of repeats of the same request on one build."""
    counts = collections.Counter()
    exact = collections.Counter()
    same = total = 0
    for r in rows:
        prompt = (r["model"], r["request"], r["cached"], r.get("limit"), r.get("temp"))
        result = (prompt, r["sha256"], r["finish"], r["output"])
        total += counts[prompt]
        same += exact[result]
        counts[prompt] += 1
        exact[result] += 1
    return same, total


def details(model, group):
    left, right = map(list, zip(*group))
    print(f"{model} measured requests per build {len(group)}")
    for rows in (left, right):
        same, n = repeat_matches(rows)
        wall = sum(r["wall_s"] for r in rows)
        rounds = sum(r["rounds"] for r in rows)
        elapsed = sum((r["output"] - 1) / r["decode"] for r in rows if r["decode"])
        per_round = f"{elapsed * 1000 / rounds:.2f} ms/round" if rounds else "no rounds"
        repeated = f"{same}/{n} exact repeat pairs" if n else "no repeat pairs"
        prompt = sum(r["prompt_ms"] for r in rows) / 1000
        count = sum(r["prompt"] - r["cached"] for r in rows)
        print(f"  {rows[0]['binary']} wall {wall:.2f} s, {per_round}, {repeated}, "
              f"prompt {prompt:.2f} s ({count:,} uncached tokens)")

        if rows[0].get("stream"):
            first = statistics.median(r["first_ms"] for r in rows)
            p95 = statistics.median(r["gap_p95_ms"] for r in rows)
            largest = max(r["max_gap_ms"] for r in rows)
            visible = sum(r["first_visible_ms"] is not None for r in rows)
            print(f"    Median first output {first:.1f} ms, median p95 event gap {p95:.2f} ms, "
                  f"largest gap {largest:.2f} ms, visible text {visible}/{len(rows)}")
        if all("anon_kib" in r for r in rows):
            peak = max(r["anon_kib"] for r in rows) / 1024
            print(f"    Largest post-request anonymous RSS {peak:.1f} MiB")

    changes = [100 * (b["decode"] / a["decode"] - 1) for a, b in group if a["decode"] and b["decode"]]
    if changes:
        print(f"  Faster on {sum(c > 0 for c in changes)}/{len(changes)} pairs, "
              f"median per-request change {statistics.median(changes):+.1f}%")
    edits = {"edit", "patch", "revision", *RENAMES}
    for label, subset in (("Excluding edits", [(a, b) for a, b in group if a["case"] not in edits]),
                          ("Exact only", [(a, b) for a, b in group if matches(a, b)])):
        if 0 < len(subset) < len(group):
            a, b = (rates(rows)[0] for rows in zip(*subset))
            if a and b:
                print(f"  {label} n={len(subset)} {a:.2f} to {b:.2f} tok/s ({100 * (b / a - 1):+.1f}%)")


def edit_format(expected, reply):
    # Ignore boundary newlines only. Leading indentation is part of the edit.
    text = visible_text(reply).strip("\r\n")
    if text == expected:
        return "plain"
    block = re.fullmatch(r"```[a-zA-Z0-9_+#.-]*\r?\n(.*?)\r?\n```", text, re.S)
    if block and block[1] == expected:
        return "fenced"
    return "extra" if expected in text else "incomplete"


def check_replies(path):
    """Verify private reply files without printing any generated text."""
    saved = path.with_name(path.stem + "-replies.jsonl")
    formats = collections.defaultdict(collections.Counter)
    with path.open() as metrics, saved.open() as source:
        for i, line in enumerate(metrics, 1):
            row = json.loads(line)
            item = json.loads(next(source, "null"))
            if not item or any(row[k] != item[k] for k in ("case", "rep", "run")):
                raise ValueError(f"{saved} line {i} missing or out of order")
            reply = item["reply"]
            if row["sha256"] != digest(reply):
                raise ValueError(f"{saved} line {i} reply hash mismatch")
            for k, v in quality(row["case"], reply).items():
                if row[k] != v:
                    raise ValueError(f"{saved} line {i} mismatch in {k}")
            expected = edited_text(row["case"])
            if expected is not None:
                group = row["model"], row["binary"], row["case"]
                formats[group][edit_format(expected, reply)] += 1
        if next(source, None) is not None:
            raise ValueError(f"{saved} has extra replies")
    return formats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--baseline", default="base", help="Filename of baseline executable")
    parser.add_argument("--allow-drift", action="store_true")
    parser.add_argument("--details", action="store_true", help="Report total time, repeatability and decode subsets")
    parser.add_argument("--check-replies", action="store_true",
                        help="Read <stem>-replies.jsonl for each file, verify response hashes and report edit formatting")
    args = parser.parse_args()
    formats = collections.defaultdict(collections.Counter)
    measured = collections.defaultdict(list)
    cases = collections.defaultdict(list)
    builds, settings, workloads = set(), set(), set()
    drift = total = 0
    for path in args.paths:
        matched = list(pairs(path, args.baseline))
        if args.check_replies:
            for key, counts in check_replies(path).items():
                formats[key].update(counts)
        workloads.add(tuple((a["case"], a["rep"], a["request"], a["limit"])
                            for a, _ in matched))
        for a, b in matched:
            total += 1
            drift += not matches(a, b)
            builds.add((a["build"], b["build"]))
            settings.add(json.dumps([a.get(k) for k in (*SETTINGS, *OPTIONAL_SETTINGS)], sort_keys=True))
            if a["case"] != "warmup":
                measured[a["model"]].append((a, b))
                cases[(a["model"], a["case"])].append((a, b))
                if len(a.get("cases", [])) > 1:
                    cases[(a["model"], "all")].append((a, b))
    if len(builds) != 1:
        raise ValueError("Compare a single pair of builds per invocation")
    if len(workloads) != 1:
        raise ValueError("Do not pool different prompts or output budgets across files")
    if len(settings) != 1:
        raise ValueError("Compare a single benchmark configuration per invocation")
    print("model case n exact | decode tok/s delta | committed/round | accepted % | prefill tok/s | prompt ms | wall s")
    for (model, name), group in sorted(cases.items()):
        a, b = (rates(rows) for rows in zip(*group))
        same = sum(matches(*pair) for pair in group)
        delta = f"{100 * (b[0]/a[0]-1):+.1f}%" if a[0] else "n/a"
        print(f"{model} {name:8} {len(group):3} {same:3} | {a[0]:6.2f} {b[0]:6.2f} {delta:>7} | "
              f"{a[1]:4.2f} {b[1]:4.2f} | {a[4]:4.1f} {b[4]:4.1f} | {a[2]:6.1f} {b[2]:6.1f} | "
              f"{a[3]:7.1f} {b[3]:7.1f} | {a[5]:5.2f} {b[5]:5.2f}")
    if args.details:
        for model, group in sorted(measured.items()):
            details(model, group)
    print(f"{total-drift}/{total} exact replies, lengths and finish reasons including warmups")
    if args.check_replies:
        print(f"Verified {2 * total} saved replies including warmups")
        for key, counts in sorted(formats.items()):
            print(*key, "format", *[f"{k}={n}" for k, n in sorted(counts.items())])
    if drift and not args.allow_drift:
        raise SystemExit("Output drift detected")


if __name__ == "__main__":
    main()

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
from pathlib import Path
import statistics


def pairs(path, baseline):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    runs = [[r for r in rows if r["run"] == i] for i in range(2)]
    if not runs[0] or len(runs[0]) != len(runs[1]) or len(rows) != 2 * len(runs[0]):
        raise ValueError(f"{path} needs two complete runs of the same length")
    if any(len({r["build"] for r in run}) != 1 for run in runs):
        raise ValueError(f"{path} contains multiple binaries within one run")
    if runs[1][0]["binary"] == baseline:
        runs.reverse()
    if runs[0][0]["binary"] != baseline or runs[1][0]["binary"] == baseline:
        raise ValueError(f"{path} needs exactly one run of {baseline}")
    for i, (a, b) in enumerate(zip(*runs)):
        for field in ("case", "rep", "request", "model", "draft", "vocab", "ctx", "batch",
                      "cache_mb", "verify", "gamma", "temp", "graphs", "static", "copy",
                      "mode", "cached", "prompt"):
            if a[field] != b[field]:
                raise ValueError(f"{path} row {i} differs in {field}: {a[field]} vs {b[field]}")
        for rec in (a, b):
            if not all(math.isfinite(rec[f]) and rec[f] >= 0 for f in ("decode", "prefill", "prompt_ms", "wall_s")):
                raise ValueError(f"{path} row {i} has invalid timings")
            if rec.get("recall") is False:
                raise ValueError(f"{path} row {i} failed retrieval on {rec['binary']}")
        yield a, b


def rates(rows):
    tokens = sum(r["output"] - 1 for r in rows)
    seconds = sum((r["output"] - 1) / r["decode"] for r in rows if r["decode"])
    commits = sum(r["commits"] for r in rows)
    rounds = sum(r["rounds"] for r in rows)
    return (tokens / seconds if seconds else 0,
            commits / rounds if rounds else 0,
            statistics.median(r["prefill"] for r in rows),
            statistics.median(r["prompt_ms"] for r in rows))


def matches(a, b):
    return all(a[f] == b[f] for f in ("sha256", "finish", "output"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--baseline", default="base", help="Filename of baseline executable")
    parser.add_argument("--allow-drift", action="store_true")
    args = parser.parse_args()
    cases = collections.defaultdict(list)
    builds = set()
    drift = total = 0
    for path in args.paths:
        for a, b in pairs(path, args.baseline):
            total += 1
            drift += not matches(a, b)
            builds.add((a["build"], b["build"]))
            if a["case"] != "warmup":
                cases[(a["model"], a["case"])].append((a, b))
    if len(builds) != 1:
        raise ValueError("Compare a single pair of builds per invocation")
    print("model case n exact | decode tok/s delta | committed/round | prefill tok/s | prompt ms")
    for (model, name), group in sorted(cases.items()):
        a, b = (rates(rows) for rows in zip(*group))
        same = sum(matches(*pair) for pair in group)
        delta = f"{100 * (b[0]/a[0]-1):+.1f}%" if a[0] else "n/a"
        print(f"{model} {name:8} {len(group):3} {same:3} | {a[0]:6.2f} {b[0]:6.2f} {delta:>7} | "
              f"{a[1]:4.2f} {b[1]:4.2f} | {a[2]:6.1f} {b[2]:6.1f} | {a[3]:7.1f} {b[3]:7.1f}")
    print(f"{total-drift}/{total} exact replies, lengths and finish reasons including warmups")
    if drift and not args.allow_drift:
        raise SystemExit("Output drift detected")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Summarize paired, single-user bench_tp2.py runs; fail on any output mismatch."""
from collections import defaultdict
from statistics import median
import argparse
import json
import sys

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jsonl", nargs="+")
    p.add_argument("--baseline", default="/opt/ferrence/bin/ferrence-tp2")
    args = p.parse_args()
    pairs = defaultdict(list)
    mismatches = []
    fields = ("case", "temp", "prompt", "cached", "mode", "output", "finish", "sha256")
    for path in args.jsonl:
        with open(path) as fp:
            data = [json.loads(line) for line in fp]
        left = [r for r in data if r["binary"] == args.baseline]
        right = [r for r in data if r["binary"] != args.baseline]
        if not left or len(left) != len(right) or len(set(r["run"] for r in data)) != 2:
            p.error(f"{path} must contain two complete runs with exactly one baseline")
        for i, (a, b) in enumerate(zip(left, right)):
            diff = [key for key in fields if a[key] != b[key]]
            if diff:
                mismatches.append((path, i, a["case"], diff))
            pairs[a["case"]].append((a, b))
    print("Case       N     Decode tok/s        Prefill tok/s        Prompt ms      Wall ms")
    for case, observations in pairs.items():
        print(f"{case:8} {len(observations):3}", end="")
        for metric in ("decode", "prefill", "prompt_ms", "wall_s"):
            mult = 1000 if metric == "wall_s" else 1
            a, b = (mult * median(row[metric] for row in run) for run in zip(*observations))
            print(f" {a:7.1f} -> {b:7.1f}", end="")
        print()
    n = sum(map(len, pairs.values()))
    print(f"{n-len(mismatches)}/{n} ordered response pairs matched (includes warmup)")
    for path, idx, case, fields in mismatches:
        print(f"{path} request {idx} ({case}) differs on {', '.join(fields)}")
    sys.exit(int(bool(mismatches)))

if __name__ == "__main__":
    main()

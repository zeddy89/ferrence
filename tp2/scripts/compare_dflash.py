#!/usr/bin/env python3
"""Summarize matched DFlash experiments without assuming equal output lengths."""
from collections import defaultdict
import argparse
import json
from statistics import median

CODE = {"code", "edit", "rust", "validation", "sql"}


def stats(rows):
    commits = sum(r["commits"] for r in rows)
    rounds = sum(r["rounds"] for r in rows)
    tokens = sum(max(0, r["output"] - 1) for r in rows)
    seconds = sum((r["output"] - 1) / r["decode"] for r in rows if r["output"] > 1)
    return commits / rounds, tokens / seconds


def compare(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError("Runs must have identical nonempty suites, cases and repetitions")
    for key in before:
        a, b = before[key], after[key]
        if a["prompt"] != b["prompt"]:
            raise ValueError(f"Different prompt lengths at {key}")
    print("Group            N    Commits/round        Decode tok/s      Change")
    for title in ("main", "holdout", "chat", "coding", "all"):
        keys = [k for k in before if title == k[0] or title == "all"
                or (title == "coding" and k[1] in CODE)]
        if not keys:
            continue
        (y0, t0), (y1, t1) = (stats([run[k] for k in keys]) for run in (before, after))
        print(f"{title:12} {len(keys):5}   {y0:5.2f} -> {y1:5.2f}       "
              f"{t0:6.1f} -> {t1:6.1f}      {100*(t1/t0-1):+5.1f}%")
    greedy = [k for k in before if k[2] == 0]
    same = sum(before[k]["sha256"] == after[k]["sha256"] for k in greedy)
    print(f"Greedy text hashes matching: {same}/{len(greedy)}")
    for run in (before, after):
        repeat = [r["repeat_8gram"] for r in run.values()]
        print(f"Repeated word 8-grams: median {median(repeat):.1%}, max {max(repeat):.1%}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jsonl")
    p.add_argument("before")
    p.add_argument("after")
    args = p.parse_args()
    runs = defaultdict(dict)
    with open(args.jsonl, encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if not r["rep"]:
                continue
            name, suite = r["label"].rsplit("-", 1)
            key = (suite, r["case"], r["temp"], r["rep"])
            if key in runs[name]:
                p.error(f"Duplicate {name} {key}")
            runs[name][key] = r
    compare(runs[args.before], runs[args.after])


if __name__ == "__main__":
    main()

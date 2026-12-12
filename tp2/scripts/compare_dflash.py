#!/usr/bin/env python3
"""Summarize matched DFlash experiments without assuming equal output lengths."""
from collections import defaultdict
import argparse
import json
from math import isfinite
from statistics import median, quantiles

from dflash_prompts import CODING

CODE = {"code", "edit", "rust", "validation", "sql"} | set(CODING)


def stats(rows):
    if not rows or any(r["rounds"] <= 0 or r["output"] < 2 or not isfinite(r["decode"])
                       or r["decode"] <= 0 for r in rows):
        raise ValueError("Each measured reply must have at least one timed decode step")
    commits = sum(r["commits"] for r in rows)
    rounds = sum(r["rounds"] for r in rows)
    tokens = sum(max(0, r["output"] - 1) for r in rows)
    seconds = sum((r["output"] - 1) / r["decode"] for r in rows if r["output"] > 1)
    return commits / rounds, tokens / seconds


def percentile10(values):
    return quantiles(values, n=10, method="inclusive")[0] if len(values) > 1 else values[0]


def tail(rows):
    # Weight requests equally here, including short replies. The main table
    # still uses the pooled token, round and elapsed-time totals.
    if not rows or any(r["rounds"] <= 0 for r in rows):
        raise ValueError("Per-request statistics require at least one round per reply")
    yields = [r["commits"] / r["rounds"] for r in rows]
    speeds = [r["decode"] for r in rows]
    return percentile10(yields), median(yields), percentile10(speeds), median(speeds)


def validate(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError("Runs must have identical nonempty suites, cases and repetitions")
    for key in before:
        a, b = before[key], after[key]
        # Older runs recorded token lengths only. Don't silently mix new
        # settings or prompts if both runs provide more detailed metadata.
        for field in ("prompt", "prompt_hash", "max_tokens", "top_k", "top_p", "presence"):
            if field in a and field in b and a[field] != b[field]:
                raise ValueError(f"Different {field} at {key}")


def select_pairs(before, after, max_repeat):
    """Drop both sides of a pair if either exceeds the repetition threshold."""
    validate(before, after)
    if not 0 <= max_repeat <= 1:
        raise ValueError("Repetition threshold must be between 0 and 1")
    kept = []
    for key in before:
        for run in (before, after):
            if not 0 <= run[key].get("repeat_8gram", -1) <= 1:
                raise ValueError(f"Missing or invalid repeat_8gram at {key}")
        if max(before[key]["repeat_8gram"], after[key]["repeat_8gram"]) <= max_repeat:
            kept.append(key)
    if not kept:
        raise ValueError("No pairs left after filtering")
    return tuple({k: run[k] for k in kept} for run in (before, after))


def overview(runs):
    if not runs:
        raise ValueError("No measured requests")

    def column(pair):
        if pair is None:
            return "      -      "
        return f"{pair[0]:5.2f} / {pair[1]:5.1f}"

    first = next(iter(runs.values()))
    for rows in runs.values():
        validate(first, rows)
    print("Rates are pooled commits/round and tok/s. P10 is by request.")
    print("Run                 N         All           Coding           Chat         P10       Max repeat")
    for name, run in runs.items():
        rows = list(run.values())
        coding = [r for key, r in run.items() if key[1] in CODE]
        chat = [r for key, r in run.items() if key[0] == "chat" or r.get("group") == "chat"]
        groups = [stats(g) if g else None for g in (rows, coding, chat)]
        p10, _, speed, _ = tail(rows)
        groups.append((p10, speed))
        columns = [column(pair) for pair in groups]
        repeat = max(r["repeat_8gram"] for r in rows)
        print(f"{name:16} {len(rows):4}   " + "  ".join(columns) + f"    {repeat:5.1%}")


def compare(before, after, details=False):
    validate(before, after)
    print("Group            N    Commits/round        Decode tok/s      Change")
    groups = list(dict.fromkeys(key[0] for key in before))
    if "unseen" in groups and "chat" not in groups:
        groups.append("chat")
    groups.extend(("coding", "all"))
    for title in groups:
        keys = [k for k in before if title == k[0] or title == "all"
                or (title == "coding" and k[1] in CODE)
                or (title == "chat" and before[k].get("group") == "chat")]
        if not keys:
            continue
        (y0, t0), (y1, t1) = (stats([run[k] for k in keys]) for run in (before, after))
        print(f"{title:12} {len(keys):5}   {y0:5.2f} -> {y1:5.2f}       "
              f"{t0:6.1f} -> {t1:6.1f}      {100*(t1/t0-1):+5.1f}%")
        if details:
            a, b = (tail([run[k] for k in keys]) for run in (before, after))
            for idx, name in enumerate(("p10", "median")):
                print(f"  {name:15}   {a[idx]:5.2f} -> {b[idx]:5.2f}       "
                      f"{a[idx+2]:6.1f} -> {b[idx+2]:6.1f}")
    if details:
        print("Case             N    Commits/round        Decode tok/s      Change")
        for case in sorted({k[1] for k in before}):
            keys = [k for k in before if k[1] == case]
            (y0, t0), (y1, t1) = (stats([run[k] for k in keys]) for run in (before, after))
            print(f"{case:12} {len(keys):5}   {y0:5.2f} -> {y1:5.2f}       "
                  f"{t0:6.1f} -> {t1:6.1f}      {100*(t1/t0-1):+5.1f}%")
    greedy = [k for k in before if k[2] == 0]
    same = sum(before[k]["sha256"] == after[k]["sha256"] for k in greedy)
    print(f"Greedy text hashes matching: {same}/{len(greedy)}")
    for run in (before, after):
        repeat = [r["repeat_8gram"] for r in run.values()]
        print(f"Repeated word 8-grams: median {median(repeat):.1%}, max {max(repeat):.1%}")
        if details:
            long = [r for key, r in run.items() if key[0] == "long"]
            cold = [r for r in long if not r["cached"] and r.get("prompt_ms", 0) > 0]
            if cold:
                rate = 1000 * sum(r["prompt"] for r in cold) / sum(r["prompt_ms"] for r in cold)
                print(f"Cold prefill: {rate:.1f} tok/s over {len(cold)} requests")
            checks = [r["retrieved"] for r in long if "retrieved" in r]
            if checks:
                print(f"Tracking code found: {sum(checks)}/{len(checks)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jsonl")
    p.add_argument("before", nargs="?")
    p.add_argument("after", nargs="?")
    p.add_argument("--overview", action="store_true", help="Show all matched runs in one table")
    p.add_argument("--details", action="store_true", help="Show per-request p10, median and each case")
    p.add_argument("--suites", nargs="+", help="Restrict analysis to named suites")
    p.add_argument("--max-repeat", type=float,
                   help="Only retain pairs where neither repeated 8-gram fraction exceeds this value")
    args = p.parse_args()
    if args.overview and (args.before or args.after or args.details or args.max_repeat is not None):
        p.error("Use --overview alone or specify two runs with optional --details")
    if not args.overview and not (args.before and args.after):
        p.error("Specify the two run labels to compare or use --overview")
    runs = defaultdict(dict)
    with open(args.jsonl, encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if not r["rep"]:
                continue
            name, suite = r["label"].rsplit("-", 1)
            if args.suites and suite not in args.suites:
                continue
            key = (suite, r["case"], r["temp"], r["rep"])
            if key in runs[name]:
                p.error(f"Duplicate {name} {key}")
            runs[name][key] = r
    if args.suites:
        found = {k[0] for run in runs.values() for k in run}
        missing = set(args.suites) - found
        if missing:
            p.error(f"Missing suites: {sorted(missing)}")
    try:
        if args.overview:
            overview(runs)
        else:
            before, after = runs[args.before], runs[args.after]
            if args.max_repeat is not None:
                total = len(before)
                before, after = select_pairs(before, after, args.max_repeat)
                print(f"Retained {len(before)}/{total} pairs with repetition <= {args.max_repeat:.1%}")
            compare(before, after, args.details)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()

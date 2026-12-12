#!/usr/bin/env python3
"""Summarize a rocprofv3 CSV from the single-user HIP replay benchmark.

Pass one kernel trace with FERRENCE_REPLAY_M8_ONLY=1, or a counter collection
from a separate run. Counter collection serializes launches on this platform.
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def name(row):
    return row["Kernel_Name"].split("(", 1)[0].removeprefix("void ")


def timestamps(row):
    return int(row["Start_Timestamp"]), int(row["End_Timestamp"])


def trace(rows, batches, rounds):
    rows.sort(key=timestamps)
    marks = [i for i, r in enumerate(rows) if "embed_lookup" in name(r)]
    if len(marks) != batches + 4 + rounds or rounds < 2:
        raise ValueError("Check prefill batches, replay rounds, and FERRENCE_REPLAY_M8_ONLY=1")
    # The last launch has no subsequent embedding to delimit its end.
    for label, start, end in (("prefill", 0, batches), ("M8", batches + 4, len(marks) - 1)):
        count = end - start
        lo, hi = marks[start], marks[end]
        begin = timestamps(rows[lo])[0]
        stop = timestamps(rows[hi])[0]
        cursor = begin
        covered = 0
        costs = Counter()
        for r in rows[lo:hi]:
            left, right = timestamps(r)
            right = min(right, stop)
            covered += max(0, right - max(cursor, left))
            cursor = max(cursor, right)
            costs[name(r)] += right - left
        scale = count * 1e6
        print(f"{label} n={count} launches={(hi-lo)/count:.1f} elapsed={(stop-begin)/scale:.3f} "
              f"kernel_sum={sum(costs.values())/scale:.3f} "
              f"no_kernel={(stop-begin-covered)/scale:.3f} ms per step")
        for k, ns in costs.most_common(12):
            print(f"{ns/scale:7.3f} ms  {k}")


def counters(rows):
    # Empirical request units on gfx1151, calibrated with a 256 MiB copy.
    # This measures requests at the counter, including effects of caching.
    keys = ("GCEA_RDRAM_SIZE_REQ_sum", "GCEA_WDRAM_SIZE_REQ_sum")
    dispatch = defaultdict(dict)
    for r in rows:
        if r["Counter_Name"] in keys:
            k = (r["Agent_Id"], r["Dispatch_Id"], name(r), *timestamps(r))
            dispatch[k][r["Counter_Name"]] = float(r["Counter_Value"])
    if not dispatch or any(len(v) != 2 for v in dispatch.values()):
        raise ValueError(f"Need both counters per dispatch, {keys}")
    rates = defaultdict(list)
    for (_, _, kernel, start, end), counts in dispatch.items():
        if end <= start:
            raise ValueError("Invalid kernel duration")
        rates[kernel].append(32 * sum(counts.values()) / (end - start))
    for kernel, vals in sorted(rates.items()):
        print(f"{median(vals):7.1f} GB/s  n={len(vals):5d}  {kernel}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--batches", type=int, default=1, help="Number of prompt batches")
    args = parser.parse_args()
    with args.file.open() as file:
        rows = list(csv.DictReader(file))
    if not rows or args.batches < 1:
        parser.error("Need a nonempty trace and at least one prompt batch")
    if "Counter_Name" in rows[0]:
        counters(rows)
    else:
        trace(rows, args.batches, args.rounds)


if __name__ == "__main__":
    main()

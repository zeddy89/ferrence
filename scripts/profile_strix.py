#!/usr/bin/env python3
"""Summarize a rocprofv3 CSV from the single-user HIP replay benchmark.

Pass one kernel trace with FERRENCE_REPLAY_M8_ONLY=1, or a counter collection
from a separate run. Use --draft for the two-repeat adaptive CLI trace.
Counter collection serializes launches on this platform.
"""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def name(row):
    return row["Kernel_Name"].split("(", 1)[0].removeprefix("void ")


def projection(kernel):
    # A common subset of high-traffic verifier kernels in all three
    # weight formats. Exclude WMMA prefill and split-K reductions.
    return kernel.startswith(("k_moe_gate_up_grouped", "k_moe_down_grouped",
                              "k_gemm_dp4a_tile<8,", "k_gemm_dp4a_tile_splitk<8,",
                              "k_q6k_direct_xsum_tpl<8>"))


def prefill_group(kernel):
    # These WMMA projections occur only in the prompt phase of the
    # documented M8 replay. The Strix down projection has Down=true.
    if kernel.startswith("k_strix_expert_projection<"):
        return "Prefill down" if kernel.endswith(", true>") else "Prefill gate/up"
    if kernel.startswith("k_hip_moe_wmma_proj<"):
        return "Prefill gate/up"
    if kernel.startswith("k_hip_moe_wmma_dn<"):
        return "Prefill down"
    if kernel in ("k_hip_wmma_dense_f16_64x64", "k_strix_gemm_f16"):
        return "Prefill dense FP16"
    return None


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
        if label == "M8":
            elapsed = sum(ns for k, ns in costs.items() if projection(k))
            print(f"Selected projections {elapsed/scale:.3f} ms per step, "
                  f"{100*elapsed/(stop-begin):.1f}% of elapsed time")
        if label == "prefill":
            launches = Counter(name(r) for r in rows[lo:hi])
            groups = Counter()
            totals = Counter()
            for k, ns in costs.items():
                if group := prefill_group(k):
                    groups[group] += ns
                    totals[group] += launches[k]
            for group, ns in sorted(groups.items()):
                print(f"{group} {ns/1e6:.3f} ms total n={totals[group]}")
        for k, ns in costs.most_common(12):
            print(f"{ns/scale:7.3f} ms  {k}")


def draft_trace(rows):
    """Last CLI repetition, from each drafter embedding to the next."""
    rows.sort(key=timestamps)
    widths = {}
    for i, r in enumerate(rows):
        if name(r) == "k_argmax_p2":
            blocks, remainder = divmod(int(r["Grid_Size_X"]), int(r["Workgroup_Size_X"]))
            if remainder or not 1 <= blocks <= 8:
                raise ValueError("Unexpected verifier grid")
            widths[i] = blocks
    # In this workload only the initial target prefill samples one token.
    prompts = [i for i, width in widths.items() if width == 1]
    if len(prompts) != 2:
        raise ValueError("Expected two single-batch CLI repetitions")
    marks = [i for i, r in enumerate(rows)
             if i > prompts[-1] and name(r) == "k_embed_lookup_plain"]
    if len(marks) < 2:
        raise ValueError("No complete DFlash2 intervals")
    sequence = []
    totals = Counter()
    for lo, hi in zip(marks, marks[1:]):
        verify = [i for i in range(lo, hi) if name(rows[i]) == "k_embed_lookup_hc"]
        sample = [i for i in range(lo, hi) if i in widths]
        if len(verify) != 1 or len(sample) != 1 or verify[0] >= sample[0]:
            raise ValueError("Need one target verification per draft")
        sequence.append(widths[sample[0]])
        cursor = timestamps(rows[lo])[0]
        stop = timestamps(rows[hi])[0]
        totals["elapsed"] += stop - cursor
        for i in range(lo, hi):
            start, end = timestamps(rows[i])
            if end < start:
                raise ValueError("Invalid dispatch interval")
            # Assign overlap to the first dispatch. Clip to this step.
            ns = max(0, min(end, stop) - max(cursor, start))
            cursor = max(cursor, end)
            if i < verify[0]:
                totals["draft"] += ns
                if any(part in name(rows[i]) for part in ("top16", "topk16", "selector_walk")):
                    totals["selector"] += ns
            elif i <= sample[0]:
                totals["target"] += ns
            else:
                totals["after_target"] += ns
    totals["no_kernel"] = totals["elapsed"] - sum(totals[k] for k in ("draft", "target", "after_target"))
    count = len(sequence)
    print("Verification widths", *sequence)
    print(f"n={count} launches={(marks[-1]-marks[0])/count:.2f}",
          *(f"{k}={totals[k]/(count*1e6):.4f}" for k in
            ("elapsed", "draft", "selector", "target", "after_target", "no_kernel")), "ms per step")


def collect(rows, keys):
    dispatch = defaultdict(dict)
    for r in rows:
        field = r["Counter_Name"]
        if field in keys:
            k = (r["Agent_Id"], r["Dispatch_Id"], name(r), *timestamps(r))
            value = float(r["Counter_Value"])
            if not math.isfinite(value) or value < 0 or field in dispatch[k]:
                raise ValueError(f"Invalid or repeated {field}")
            dispatch[k][field] = value
    if not dispatch or any(len(v) != len(keys) for v in dispatch.values()):
        raise ValueError(f"Need all counters per dispatch, {keys}")
    if len({k[0] for k in dispatch}) != 1:
        raise ValueError("Expose one device for counter collection")
    for (_, _, kernel, start, end), counts in dispatch.items():
        if end <= start:
            raise ValueError("Invalid kernel duration")
        yield kernel, end - start, counts


def utilization(rows):
    # The SDK reports percentages per dispatch. Use the observed duration
    # when combining them, so a small split-K launch gets less weight.
    keys = ("MemUnitBusy", "LDSBankConflict")
    by_kernel = defaultdict(list)
    for kernel, ns, counts in collect(rows, keys):
        if projection(kernel):
            by_kernel["Selected projections"].append((ns, counts))
        if group := prefill_group(kernel):
            by_kernel[group].append((ns, counts))
        by_kernel[kernel].append((ns, counts))
    if "Selected projections" not in by_kernel:
        raise ValueError("No M8 projection kernels found")
    print("Memory unit busy, LDS bank conflict, count and kernel")
    for k, samples in sorted(by_kernel.items()):
        total = sum(t for t, v in samples)
        busy, conflict = (sum(v[key] * t for t, v in samples) / total for key in keys)
        print(f"{busy:6.2f}% {conflict:6.2f}%  n={len(samples):5d}  {k}")


def counters(rows, rounds=None):
    # Empirical request units on gfx1151, calibrated with a 256 MiB copy.
    # This measures requests at the counter, including effects of caching.
    keys = ("GCEA_RDRAM_SIZE_REQ_sum", "GCEA_WDRAM_SIZE_REQ_sum")
    rates = defaultdict(list)
    groups = defaultdict(Counter)
    requested = duration = 0
    for kernel, ns, counts in collect(rows, keys):
        size = 32 * sum(counts.values())
        rates[kernel].append(size / ns)
        if group := prefill_group(kernel):
            groups[group].update(counts)
            groups[group]["n"] += 1
        if projection(kernel):
            requested += size
            duration += ns
    if duration and rounds:
        # Unlike the time trace, this includes all four warm-ups and
        # the last round. Count both reads and writes in decimal GB.
        print(f"Selected projections {requested / (1e9 * (rounds + 4)):.3f} GB per step, "
              f"{requested / duration:.1f} GB/s")
    for group, totals in sorted(groups.items()):
        read, write = (totals[k] * 32 / 1e9 for k in keys)
        print(f"{group} read={read:.3f} GB write={write:.3f} GB total={read+write:.3f} GB n={totals['n']}")
    for kernel, vals in sorted(rates.items()):
        print(f"{median(vals):7.1f} GB/s  n={len(vals):5d}  {kernel}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--rounds", type=int,
                        help="Measured M8 rounds (default 16 for traces, required for bytes per step)")
    parser.add_argument("--batches", type=int, default=1, help="Number of prompt batches")
    parser.add_argument("--draft", action="store_true",
                        help="Profile the second CLI repetition with DFlash2, M=2 to 8")
    args = parser.parse_args()
    with args.file.open() as file:
        rows = list(csv.DictReader(file))
    if not rows or args.batches < 1 or (args.rounds is not None and args.rounds < 1):
        parser.error("Need a nonempty trace and at least one prompt batch")
    if args.draft:
        if "Counter_Name" in rows[0] or args.rounds is not None or args.batches != 1:
            parser.error("Use --draft with a two-repeat CLI kernel trace and one prompt batch")
        draft_trace(rows)
    elif "Counter_Name" in rows[0]:
        if any(r["Counter_Name"] == "MemUnitBusy" for r in rows):
            utilization(rows)
        else:
            counters(rows, args.rounds)
    else:
        trace(rows, args.batches, args.rounds or 16)


if __name__ == "__main__":
    main()

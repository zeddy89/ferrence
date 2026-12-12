"""Generate the short schedule benchmark input or summarize its six passes.

Run with --inputs once. Pass the 36 concatenated SCHEDULE records without
their prefix to compare the aligned baseline and candidate replays.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

from bench_strix import requests_for


CASES = ["warmup", "code", "chat", "brief", "edit", "long"]


def inputs():
    spec = SimpleNamespace(cases=["tiny", *CASES[1:]], tokens=384, cache_mb=0, rows=720)
    for name, body, n, temp in requests_for(spec, 0):
        yield dict(name="warmup" if name == "tiny" else name,
                   body=dict(body, model="strix", temperature=temp, top_k=20, top_p=0.95,
                             max_tokens=64 if name == "tiny" else n, stream=False))


def summarize(rows):
    # Capture, ordered control, then baseline / candidate / candidate / baseline.
    size = len(CASES)
    if len(rows) != 6 * size:
        raise ValueError("Need six complete passes, each including warm-up")
    for i, r in enumerate(rows):
        index = i % size
        hist = r["m2_to_8"]
        fields = ("prompt", "commits", "rounds", "m2_to_8")
        if r["name"] != CASES[index] or any(r[k] != rows[index][k] for k in fields):
            raise ValueError(f"Mismatched workload on row {i+1}")
        capacity = sum(n * m for m, n in enumerate(hist, 2))
        if (len(hist) != 7 or min(hist) < 0 or sum(hist) != r["rounds"]
                or not 0 < r["rounds"] <= r["commits"] <= capacity
                or r["prompt"] <= 0
                or not all(math.isfinite(r[k]) and r[k] > 0 for k in ("decode_s", "prefill_s"))):
            raise ValueError(f"Invalid work or timing on row {i+1}")
        if (r["draft_differences"] or r["target_differences"]) and i // size not in (2, 5):
            raise ValueError(f"Unexpected prediction drift on row {i+1}")
    for name, passes in (("baseline", (2, 5)), ("candidate", (3, 4))):
        selected = [r for i, r in enumerate(rows) if i // size in passes and i % size]
        rounds = sum(r["rounds"] for r in selected)
        tokens = sum(r["commits"] for r in selected)
        seconds = sum(r["decode_s"] for r in selected)
        long = [r for r in selected if r["name"] == "long"]
        prompt_rate = sum(r["prompt"] for r in long) / sum(r["prefill_s"] for r in long)
        print(f"{name} {rounds} rounds {tokens} commits {1000*seconds/rounds:.3f} ms/round "
              f"{tokens/seconds:.2f} commits/s long prefill {prompt_rate:.1f} tok/s",
              *(f"{key}={sum(r[key] for r in selected)}" for key in
                ("major_faults", "target_differences", "draft_differences")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--inputs", action="store_true")
    command.add_argument("--results", type=Path)
    args = parser.parse_args()
    if args.inputs:
        for request in inputs():
            print(json.dumps(request))
    else:
        summarize([json.loads(line) for line in args.results.read_text().splitlines()])

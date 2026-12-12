"""Summarize teacher-forced Strix scores from one immutable example set.

The first file is a single candidate pass. Each baseline file may contain
one or more complete passes. Always compare the same tokenizer and prompts.
Use --assistant with two files of per-conversation QUALITY rows instead.
"""

import argparse
from itertools import combinations
import math
from pathlib import Path
from statistics import mean


def read_scores(path):
    result = []
    with path.open() as stream:
        for line in stream:
            name, position, expected, argmax, nll = line.split()
            row = name, int(position), int(expected), int(argmax), float(nll)
            if min(row[1:]) < 0 or not math.isfinite(row[4]):
                raise ValueError(f"Invalid score in {path}")
            result.append(row)
    if not result:
        raise ValueError(f"Empty score file {path}")
    return result


def compare(candidate, baseline):
    reference = read_scores(candidate)
    n = len(reference)
    positions = {}
    for name, i, *_ in reference:
        if i != positions.get(name, 0):
            raise ValueError(f"Missing or repeated position for {name} in {candidate}")
        positions[name] = i + 1

    runs = []
    for path in baseline:
        rows = read_scores(path)
        for start in range(0, len(rows), n):
            group = rows[start:start + n]
            if len(group) != n or any(a[:3] != b[:3] for a, b in zip(reference, group)):
                raise ValueError(f"Different example, position or supplied token in {path}")
            runs.append(group)

    def changes(a, b):
        return sum(x[3] != y[3] for x, y in zip(a, b))

    def summarize(rows):
        return mean(r[4] for r in rows), sum(r[2] == r[3] for r in rows)

    losses, hits = zip(*(summarize(run) for run in runs))
    loss, hit = summarize(reference)
    print(f"{len(positions)} examples, {n} tokens, {len(runs)} baseline passes")
    print(f"Baseline   NLL {mean(losses):.6f} [{min(losses):.6f}, {max(losses):.6f}]  "
          f"hits {mean(hits):.2f} [{min(hits)}, {max(hits)}]")
    print(f"Candidate  NLL {loss:.6f} ({loss - mean(losses):+.6f})  hits {hit}")
    if len(runs) > 1:
        print(f"Mean argmax differences among baseline passes "
              f"{mean(changes(a, b) for a, b in combinations(runs, 2)):.2f}")
    print(f"Mean argmax differences from candidate "
          f"{mean(changes(run, reference) for run in runs):.2f}")


def assistant_rows(path):
    rows = {}
    with path.open() as stream:
        for line in stream:
            tag, conv, n, matches, kl, covered, loss = line.split()
            conv, n, matches, covered = map(int, (conv, n, matches, covered))
            kl, loss = float(kl), float(loss)
            if (tag != "QUALITY" or conv in rows or conv < 0 or not 0 < covered <= n
                    or not 0 <= matches <= n or not math.isfinite(kl + loss)):
                raise ValueError(f"Invalid conversation {conv} in {path}")
            rows[conv] = n, covered, matches, kl, loss
    if not rows:
        raise ValueError(f"Empty score file {path}")
    return rows


def assistant(candidate, baseline):
    import random
    from statistics import quantiles

    old, new = assistant_rows(baseline), assistant_rows(candidate)
    ids = sorted(old)
    if old.keys() != new.keys() or any(old[i][:2] != new[i][:2] for i in ids):
        raise ValueError("Different conversations or assistant target counts")

    def summary(data, sample):
        n, covered, matches, kl, excess = map(sum, zip(*(data[i] for i in sample)))
        return 100 * matches / n, kl / n, math.exp(excess / covered)

    # Resample complete matched conversations so that a long answer's
    # neighboring tokens need not be treated as independent observations.
    print(f"{len(ids)} conversations, {sum(old[i][0] for i in ids)} scored tokens, "
          f"{sum(old[i][1] for i in ids)} with reference loss")
    rng = random.Random(18)
    changes = [[], [], []]
    for _ in range(2000):
        draw = rng.choices(ids, k=len(ids))
        for deltas, a, b in zip(changes, summary(old, draw), summary(new, draw)):
            deltas.append(b - a)
    print("metric           baseline   candidate      change    paired 95% interval")
    for label, a, b, diffs in zip(("Top-1 (%)", "KL", "PPL / BF16"),
                                   summary(old, ids), summary(new, ids), changes):
        cuts = quantiles(diffs, n=40, method="inclusive")
        print(f"{label:12}  {a:10.6f}  {b:10.6f}  {b-a:+10.6f}  "
              f"[{cuts[0]:+.6f}, {cuts[-1]:+.6f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assistant", action="store_true", help="Compare BF16 assistant reference results")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", nargs="+", type=Path)
    args = parser.parse_args()
    if args.assistant:
        if len(args.baseline) != 1:
            parser.error("--assistant requires one candidate and one baseline")
        assistant(args.candidate, args.baseline[0])
    else:
        compare(args.candidate, args.baseline)

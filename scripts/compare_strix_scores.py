"""Summarize teacher-forced Strix scores from one immutable example set.

The first file is a single candidate pass. Each baseline file may contain
one or more complete passes. Always compare the same tokenizer and prompts.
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", nargs="+", type=Path)
    args = parser.parse_args()
    compare(args.candidate, args.baseline)

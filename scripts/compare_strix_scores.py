"""Summarize teacher-forced Strix scores from one immutable example set.

The first file is a single candidate pass. Each baseline file may contain
one or more complete passes. Always compare the same tokenizer and prompts.
Use --assistant with two files of per-conversation QUALITY rows instead.
Use --replay for two ordinary fixed-input binary traces.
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


def nll_interval(reference, runs):
    """Bootstrap fixed continuations, keeping both excerpts of each source file together."""
    import random
    import re
    from statistics import quantiles

    groups = {}
    for i, (name, *_, loss) in enumerate(reference):
        key = re.sub(r"(\.(?:rs|md))-[12]$", r"\1", name)
        n, total = groups.get(key, (0, 0.0))
        groups[key] = n + 1, total + loss - mean(run[i][4] for run in runs)
    if len(groups) < 2:
        return None
    rng = random.Random(18)
    samples = []
    pairs = list(groups.values())
    for _ in range(2000):
        draw = rng.choices(pairs, k=len(pairs))
        count, total = map(sum, zip(*draw))
        samples.append(total / count)
    cuts = quantiles(samples, n=40, method="inclusive")
    return len(groups), cuts[0], cuts[-1]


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
    interval = nll_interval(reference, runs)
    if interval:
        count, low, high = interval
        print(f"Paired NLL change over {count} groups, 95% interval [{low:+.6f}, {high:+.6f}]")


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


def replay_widths(i):
    # The normal 80-token schedule in src/strix_replay.rs. Only the
    # committed prefix advances the input, including the last short round.
    pos = step = 0
    while pos < 80:
        width = 2 + (step * 5 + step // 7 * 3 + i * 5) % 7
        yield width
        pos += width if step % 3 == 2 else 1 + (step // 3 + step * 3) % (width - 1)
        step += 1


def replay(candidate, baseline, vocab=248320):
    """Diagnose drift in an ordinary Qwen4 replay. Use cmp for strict parity."""
    import struct

    prompts = (6, 7, 1117, 2533)
    sizes = [list(replay_widths(i)) for i in range(len(prompts))]
    size = 4 * sum(1 + 14 * len(group) + (vocab + 1) * sum(group) for group in sizes)
    if any(p.stat().st_size != size for p in (candidate, baseline)):
        raise ValueError(f"Expected {size} bytes for each regular replay")
    logits = struct.Struct(f"<{vocab}f")
    proposal = struct.Struct("<14I")  # preserve the exact bits of confidences
    with candidate.open("rb") as a, baseline.open("rb") as b:
        for prompt, widths in zip(prompts, sizes):
            first = a.read(4) != b.read(4)
            draft = confidence = top = different = 0
            peak = 0.0
            for m in widths:
                x, y = (proposal.unpack(f.read(proposal.size)) for f in (a, b))
                draft += sum(i != j for i, j in zip(x[:7], y[:7]))
                confidence += sum(i != j for i, j in zip(x[7:], y[7:]))
                for _ in range(m):
                    top += a.read(4) != b.read(4)
                    left, right = a.read(logits.size), b.read(logits.size)
                    if left == right:
                        continue
                    different += 1
                    for u, v in zip(logits.unpack(left), logits.unpack(right)):
                        delta = abs(u - v)
                        if not math.isfinite(delta):
                            raise ValueError("Non-finite logit difference")
                        if delta > peak:
                            peak = delta
            print(f"prompt={prompt} first_diff={int(first)} target_diff={top}/{sum(widths)} "
                  f"draft_diff={draft}/{7*len(widths)} conf_diff={confidence} "
                  f"unequal_rows={different} max_abs={peak:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="Summarize logit differences by prompt")
    mode.add_argument("--assistant", action="store_true", help="Compare BF16 assistant reference results")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", nargs="+", type=Path)
    args = parser.parse_args()
    if args.assistant or args.replay:
        if len(args.baseline) != 1:
            parser.error("These comparisons require one candidate and one baseline")
        (assistant if args.assistant else replay)(args.candidate, args.baseline[0])
    else:
        compare(args.candidate, args.baseline)

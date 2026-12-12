"""Compare offline TP2 BF16 reference runs by resampling entire conversations."""
import argparse
import math
import random
import statistics
from pathlib import Path


def load(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith("QUALITY "):
            continue
        _, idx, n, hits, kl, targets, loss = line.split()
        idx, n, hits, targets = map(int, (idx, n, hits, targets))
        kl, loss = float(kl), float(loss)
        if (idx in rows or idx < 0 or n <= 0 or not 0 <= hits <= n
                or not 0 < targets <= n or not math.isfinite(kl + loss)):
            raise ValueError(f"invalid or duplicate record {idx} in {path}")
        rows[idx] = n, hits, kl, targets, loss
    if not rows:
        raise ValueError(f"no QUALITY records in {path}")
    return rows


def stats(rows):
    n, hits, kl, targets, loss = map(sum, zip(*rows))
    return 100 * hits / n, kl / n, math.exp(loss / targets)


def compare(before, after, samples=2000):
    if not before or before.keys() != after.keys() or any(
        before[k][::3] != after[k][::3] for k in before
    ):
        raise ValueError("pair runs from the same reference, context limit and subset")
    keys = sorted(before)
    a = [before[i] for i in keys]
    b = [after[i] for i in keys]
    print(f"{len(keys)} conversations, {sum(r[0] for r in a)} top-1 and KL rows, "
          f"{sum(r[3] for r in a)} perplexity rows")
    rng = random.Random(18)
    deltas = [[], [], []]
    for _ in range(samples):
        idx = rng.choices(range(len(a)), k=len(a))
        old = stats(a[i] for i in idx)
        new = stats(b[i] for i in idx)
        for bucket, x, y in zip(deltas, old, new):
            bucket.append(y - x)
    print("metric          baseline   candidate      change    paired 95% interval")
    for label, x, y, bucket in zip(("Top-1 (%)", "KL", "PPL ratio"), stats(a), stats(b), deltas):
        pct = statistics.quantiles(bucket, n=40, method="inclusive")
        print(f"{label:12}  {x:10.6f}  {y:10.6f}  {y-x:+10.6f}  "
              f"[{pct[0]:+.6f}, {pct[-1]:+.6f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    compare(load(args.baseline), load(args.candidate))

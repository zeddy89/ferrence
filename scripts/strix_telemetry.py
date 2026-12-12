#!/usr/bin/env python3
"""Read AMD sysfs once per second during a bench_strix.py run.

Pass the card's sysfs device directory, a new .csv path, then the complete
benchmark command. Use the same stem for its .jsonl output. The rows column
tracks progress through that file, including warm-ups and both binaries.
"""
import csv
import subprocess
import sys
import time
from pathlib import Path

if len(sys.argv) < 4 or Path(sys.argv[2]).suffix != ".csv":
    sys.exit("Usage: strix_telemetry.py DEVICE OUTPUT.csv COMMAND [ARGS...]")

root = Path(sys.argv[1])
monitor = next((root / "hwmon").glob("hwmon*"), None)
if monitor is None:
    sys.exit(f"No hwmon device below {root}")
samples = [
    ("busy_percent", root / "gpu_busy_percent", 1),
    ("frequency_mhz", monitor / "freq1_input", 1e6),
    ("memory_mhz", monitor / "freq2_input", 1e6),
    ("temperature_c", monitor / "temp1_input", 1000),
    ("avg_power_w", monitor / "power1_average", 1e6),
    ("vram_gib", root / "mem_info_vram_used", 2**30),
    ("gtt_gib", root / "mem_info_gtt_used", 2**30),
]


def read(path, divisor):
    try:
        return round(int(path.read_text()) / divisor, 3)
    except (OSError, ValueError):
        return ""


with open(sys.argv[2], "x", newline="") as out:
    w = csv.writer(out)
    w.writerow(["timestamp", "rows", *[s[0] for s in samples]])
    with subprocess.Popen(sys.argv[3:]) as child:
        while child.poll() is None:
            results = Path(sys.argv[2]).with_suffix(".jsonl")
            rows = -1
            if results.is_file():
                rows = results.read_bytes().count(b"\n")
            w.writerow([round(time.time(), 3), rows, *[read(p, d) for _, p, d in samples]])
            out.flush()
            try:
                child.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
    sys.exit(child.returncode)

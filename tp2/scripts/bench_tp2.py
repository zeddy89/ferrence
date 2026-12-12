#!/usr/bin/env python3
"""Compare TP2 executables on one otherwise idle machine. No service management.

Each executable starts on loopback with identical settings. Run in an empty
directory or choose a new --output file. The JSONL contains hashes, not text.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.request import Request, urlopen


def call(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=90) as response:
        return json.load(response)


def workload(args, ask):
    ask("warmup", "Warm up the engine. " + "A short example of Python code. " * 160, 48)
    prompts = {
        "code": "Write a complete Python implementation of a red-black tree with insertion, deletion and unit tests.\n\n```python\n",
        "prose": "An illustrated field guide to the birds of the Great Lakes\n\nChapter 1. Shorebirds\n\n",
        "math": "Solve the following with detailed steps and verify the answer. Find all integers x, y such that x^2 + 3*y^2 = 2028.\n\nSolution:\n",
    }
    for i in range(args.reps):
        for name, prompt in prompts.items():
            ask(name, prompt, args.tokens)
    sizes = [args.rows] * args.reps
    if args.long_rows:
        sizes.append(args.long_rows)
    for i, size in enumerate(sizes):
        tag = "long_" if i == args.reps else ""
        body = "".join(f"Row {j}: apples {(j*47)%200}, oranges {(j*31)%300}, pears {(j*7)%70}.\n"
                       for j in range(size))
        prompt = f"Inventory report {i}.\n" + body + "\nWrite an analysis of the inventory and a Python validation script.\n\n"
        out = ask(tag + "cold", prompt, args.tokens)
        # Extend the exact live state, then rewind to the checkpoint preceding
        # the original final token. A different request forces a full restore.
        follow = prompt + out + "\n\nNow check the first three rows in detail and explain each step.\n"
        ask(tag + "append", follow, 48)
        ask(tag + "rewind", prompt, 48)
        ask(tag + "switch", "Give one synonym for 'glad'.\n", 8)
        ask(tag + "restore", follow, 48)
    if args.sample:
        for i in range(args.reps):
            ask("sample", prompts["code"], args.tokens, 0.6)


def run(args, exe, run_id, output):
    addr = f"127.0.0.1:{args.port}"
    base = "http://" + addr
    command = [str(Path(exe).resolve()), "--model", args.model, "--dflash", args.dflash,
               "--draft-vocab", "98304", "--tp", "2", "--tp-bf16", "--max-slots", "8",
               "--kv-quant", "q8", "--max-ctx", str(args.ctx), "--max-batch", "512",
               "--verify-m", args.verify, "--adapt-gamma", "1.15", "--prefix-cache-mb", "24576",
               "--served-model-name", "Qwen4-35B-A3B-NVFP4", "--serve", addr]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    log_path = str(args.output) + f".{run_id}.log"
    with open(log_path, "x") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited, see {log_path}")
                try:
                    call(base + "/v1/models")
                    break
                except OSError:
                    time.sleep(0.2)
            else:
                raise RuntimeError("server startup timed out")
            old = call(base + "/api/metrics")

            def ask(name, prompt, n, temp=0.0):
                nonlocal old
                req = dict(model="Qwen4-35B-A3B-NVFP4", prompt=prompt, temperature=temp,
                           top_k=20, top_p=0.95, max_tokens=n, stream=False)
                start = time.perf_counter()
                resp = call(base + "/v1/completions", req)
                wall = time.perf_counter() - start
                metrics = call(base + "/api/metrics")
                assert metrics["requests_served"] == old["requests_served"] + 1
                text = resp["choices"][0]["text"]
                t, u = resp["timings"], resp["usage"]
                new = u["prompt_tokens"] - t["cached_tokens"]
                cache = next((k for k in ("hits_live", "hits_ckpt_fast", "hits_ckpt_full", "misses")
                              if metrics["prefix_cache"][k] > old["prefix_cache"][k]), "unknown")
                record = dict(run=run_id, binary=exe, case=name, temp=temp, wall_s=wall,
                              prompt=u["prompt_tokens"], cached=t["cached_tokens"], mode=cache,
                              output=u["completion_tokens"], finish=resp["choices"][0]["finish_reason"],
                              decode=t["predicted_per_second"], prompt_ms=t["prompt_ms"],
                              prefill=1000 * new / t["prompt_ms"], restore_ms=t["cache_restore_ms"],
                              rounds=metrics["dflash"]["total_rounds"] - old["dflash"]["total_rounds"],
                              sha256=hashlib.sha256(text.encode()).hexdigest())
                old = metrics
                print(json.dumps(record), file=output, flush=True)
                print(f"{run_id} {name:8} {new:5} new {cache:14} {t['prompt_ms']:7.1f} ms "
                      f"{record['prefill']:5.0f} pp {record['decode']:6.1f} tg {record['sha256'][:10]}", flush=True)
                return text

            workload(args, ask)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", nargs="+")
    p.add_argument("--model", required=True)
    p.add_argument("--dflash", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--port", type=int, default=18089)
    p.add_argument("--ctx", type=int, default=1048576)
    p.add_argument("--rows", type=int, default=720)
    p.add_argument("--long-rows", type=int, default=0)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--tokens", type=int, default=192)
    p.add_argument("--verify", default="auto")
    p.add_argument("--sample", action="store_true")
    args = p.parse_args()
    with socket.socket() as sock:
        # A preceding run may still have loopback connections in TIME_WAIT.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    with open(args.output, "x") as output:
        for idx, exe in enumerate(args.binary):
            run(args, exe, idx, output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse, concurrent.futures, hashlib, json, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

DEFAULT_LEDGER = Path(__file__).resolve().parents[1] / "benchmarks" / "ledger_hybrid.local.jsonl"

PROMPTS = [
    ("code", "Write a complete, dependency-free Python module with CLI that downloads a file from a URL with streaming progress and SHA-256 verification."),
    ("sys",  "Explain in detail how PCIe atomic operations, BAR mappings, IOMMU translation, and DMA bounce buffers work on Linux with dual GPUs."),
    ("math", "Derive the closed-form solution for the sum of squares 1^2 + 2^2 + ... + n^2 using telescoping sums and verify it for n=100."),
]

def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode())

def run_chat(base, model, prompt, max_tokens=256, temp=0.0):
    t0 = time.perf_counter()
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temp,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        body = json.loads(r.read().decode())
    wall = time.perf_counter() - t0
    txt = (body["choices"][0]["message"].get("content") or "")
    return {
        "pt": body["usage"]["prompt_tokens"],
        "ct": body["usage"]["completion_tokens"],
        "tps": body.get("timings", {}).get("predicted_per_second", 0.0),
        "pre_ms": body.get("timings", {}).get("prompt_ms", 0.0),
        "wall": wall,
        "sha": hashlib.sha256(txt.encode()).hexdigest()[:16],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b-uncensored-q8")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--c2", action="store_true")
    ap.add_argument("--ledger", default=DEFAULT_LEDGER, help="Append results to this file (default: %(default)s)")
    args = ap.parse_args()

    # Warmup
    _ = run_chat(args.base, args.model, PROMPTS[0][1], max_tokens=96)
    m0 = get_json(args.base + "/api/metrics")

    c1_tps = []
    per_prompt = {}
    shas = {}
    for rep in range(args.reps):
        for name, p in PROMPTS:
            r = run_chat(args.base, args.model, p, max_tokens=args.max_tokens)
            c1_tps.append(r["tps"])
            per_prompt.setdefault(name, []).append(round(r["tps"], 2))
            shas.setdefault(name, []).append(r["sha"])

    m1 = get_json(args.base + "/api/metrics")
    c2_agg = 0.0
    c2_wall = 0.0
    if args.c2:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(run_chat, args.base, args.model, PROMPTS[0][1] + " Include full type annotations.", args.max_tokens)
            f2 = ex.submit(run_chat, args.base, args.model, PROMPTS[1][1] + " Include concrete PCIe config register examples.", args.max_tokens)
            r1, r2 = f1.result(), f2.result()
        c2_wall = time.perf_counter() - t0
        c2_agg = (r1["ct"] + r2["ct"]) / c2_wall

    vram = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,power.draw", "--format=csv,noheader"]).decode().strip()
    d_rounds = m1["dflash"]["total_rounds"] - m0["dflash"]["total_rounds"]
    d_commits = m1["dflash"]["total_commits"] - m0["dflash"]["total_commits"]
    acc_delta = (d_commits / d_rounds) if d_rounds > 0 else 0.0
    mh_delta = [m1["dflash"]["m_hist"][i] - m0["dflash"]["m_hist"][i] for i in range(9)]

    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tag": args.tag,
        "model": args.model,
        "c1_median_tps": round(statistics.median(c1_tps), 2),
        "c1_mean_tps": round(statistics.mean(c1_tps), 2),
        "per_prompt": per_prompt,
        "shas": {k: sorted(set(v)) for k, v in shas.items()},
        "c2_agg_tps": round(c2_agg, 2),
        "c2_wall_s": round(c2_wall, 2),
        "acc_delta": round(acc_delta, 3),
        "m_hist_delta": mh_delta[2:9],
        "draft_ms": round(m1["dflash"]["last_draft_ms"], 2),
        "verify_ms": round(m1["dflash"]["last_verify_ms"], 2),
        "ev_tx_ms": round(m1["hybrid"]["ev_tx_ms"], 2),
        "hip_cold_ms": round(m1["hybrid"]["hip_cold_ms"], 2),
        "hot_per_layer": m1["hybrid"]["hot_per_layer"],
        "experts_per_layer": m1["hybrid"]["experts_per_layer"],
        "hot_hit_pct": round(m1["hybrid"]["hot_hit_pct"], 2),
        "vram": vram,
    }
    with open(args.ledger, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=2))

if __name__ == "__main__":
    main()

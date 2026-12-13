#!/usr/bin/env python3
"""Noise-controlled pure-HIP Q8_0 decode + prefill benchmark on Strix Halo 8060S."""
import json, sys, time, urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8080"
LEDGER = Path(__file__).resolve().parents[1] / "benchmarks" / "ledger_hip_q8.local.jsonl"

def post(path, body, timeout=300):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def get(path, timeout=30):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode())

def run_req(model, prompt, temp, max_tok):
    t0 = time.monotonic()
    resp = post("/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "max_tokens": max_tok,
    })
    dt = time.monotonic() - t0
    m = get("/api/metrics")
    lr = m["recent_requests"][0]
    return lr, dt, resp["choices"][0]["message"].get("content", "")

def bench(label, model="qwen4-35b-a3b-uncensored-q8"):
    # Warmup
    run_req(model, "Reply with OK.", 0.0, 4)

    # 1) Short decode T=0.0 (3 runs -> median)
    t0_runs = []
    for k in range(3):
        lr, _, _ = run_req(model, f"Run {k}: Write a clean Rust B-tree node split function with full comments and no shortcuts.", 0.0, 256)
        t0_runs.append((lr["decode_tps"], lr["dflash_accept"], lr["prefill_tps"]))
    t0_med = sorted(t0_runs, key=lambda x: x[0])[1]

    # 2) Short decode T=1.0 (3 runs -> median)
    t1_runs = []
    for k in range(3):
        lr, _, _ = run_req(model, f"Run {k}: Explain how Linux io_uring submission and completion queues work in detail.", 1.0, 256)
        t1_runs.append((lr["decode_tps"], lr["dflash_accept"]))
    t1_med = sorted(t1_runs, key=lambda x: x[0])[1]

    # 3) Cold 2K prefill + decode (unique nonce so prefix cache never hits)
    nonce = f"NONCE_{int(time.time()*1000)}"
    lines = [f"// {nonce} line {i:04d}: fn step_{i}(x: &[f32], y: &mut [f32]) -> f32 {{ let mut s = 0.0; for j in 0..x.len() {{ s += x[j] * {(i%17)+1}.0; y[j] = s; }} s }}" for i in range(60)]
    p2k = "\n".join(lines) + "\nSummarize what these functions compute in 2 sentences."
    lr_2k, _, _ = run_req(model, p2k, 0.0, 128)

    # 4) Cold 4K prefill + decode
    lines4 = [f"// {nonce}_B line {i:04d}: fn kernel_{i}(a: &[i32], b: &mut [i32]) -> i64 {{ let mut acc = 0i64; for k in 0..a.len() {{ acc += (a[k] as i64) * {(i%23)+1}; b[k] = acc as i32; }} acc }}" for i in range(120)]
    p4k = "\n".join(lines4) + "\nSummarize what these kernels compute in 2 sentences."
    lr_4k, _, _ = run_req(model, p4k, 0.0, 128)

    rec = {
        "label": label,
        "model": model,
        "short_t0_tps": round(t0_med[0], 2),
        "short_t0_acc": round(t0_med[1], 2),
        "short_t0_all": [round(x[0], 2) for x in t0_runs],
        "short_t1_tps": round(t1_med[0], 2),
        "short_t1_acc": round(t1_med[1], 2),
        "short_t1_all": [round(x[0], 2) for x in t1_runs],
        "pre2k_ptok": lr_2k["prompt_tokens"],
        "pre2k_tps": round(lr_2k["prefill_tps"], 1),
        "pre2k_dec_tps": round(lr_2k["decode_tps"], 2),
        "pre4k_ptok": lr_4k["prompt_tokens"],
        "pre4k_tps": round(lr_4k["prefill_tps"], 1),
        "pre4k_dec_tps": round(lr_4k["decode_tps"], 2),
    }
    with LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"=== [{label}] {model} (PURE HIP 8060S) ===")
    print(f"  SHORT T=0.0 : {rec['short_t0_tps']:6.2f} tok/s (acc={rec['short_t0_acc']}) runs={rec['short_t0_all']}")
    print(f"  SHORT T=1.0 : {rec['short_t1_tps']:6.2f} tok/s (acc={rec['short_t1_acc']}) runs={rec['short_t1_all']}")
    print(f"  PREFILL ~2K : {rec['pre2k_tps']:7.1f} tok/s ({rec['pre2k_ptok']} tok) | dec={rec['pre2k_dec_tps']:.2f} tok/s")
    print(f"  PREFILL ~4K : {rec['pre4k_tps']:7.1f} tok/s ({rec['pre4k_ptok']} tok) | dec={rec['pre4k_dec_tps']:.2f} tok/s")

if __name__ == "__main__":
    bench(sys.argv[1] if len(sys.argv) > 1 else "baseline")

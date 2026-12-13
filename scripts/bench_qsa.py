#!/usr/bin/env python3
"""Noise-controlled short + 61K long-context QSA benchmark for Ferrence (Q8_0 & BF16)."""
import json, subprocess, sys, urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8080"
LEDGER = Path(__file__).resolve().parents[1] / "benchmarks" / "ledger_qsa.local.jsonl"

def post(path, body, timeout=300):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def get(path, timeout=30):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode())

def make_long_ctx(n_lines, needle_tag="OMEGA-4927"):
    rows = []
    for i in range(n_lines):
        if i == n_lines // 2:
            rows.append(f"// IMPORTANT_NEEDLE_KEY={needle_tag} at line {i} for verification.")
        rows.append(
            f"// module_{i%37:02d}.rs:{i:04d} | worker={(i*7)%19:02d} req=r{i:05d} "
            f"fn process_batch_{i}(buf: &mut [f32], stride: usize) -> usize {{ let acc = buf.iter().sum::<f32>(); (acc as usize) ^ {i*2654435761 & 0xffff} }}"
        )
    return "\n".join(rows)

def bench_model(model_id, label):
    post("/api/models/load", {"model": model_id, "wait": True})
    post("/api/tune", {"no_rebalance": True, "verify_m": "auto", "adapt_gamma": 1.30})
    vram = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader"]).decode().strip()

    # Warmup
    post("/v1/chat/completions", {
        "model": model_id, "temperature": 0.0, "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Say OK."}],
    })

    # 1) Short context code_merge (greedy T=0.0)
    post("/v1/chat/completions", {
        "model": model_id, "temperature": 0.0, "max_tokens": 192,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "Write a concise, accurate Rust function `fn merge_sorted(a: &[i32], b: &[i32]) -> Vec<i32>` with a brief 2-sentence explanation of its time and space complexity."}],
    })
    m_short = get("/api/metrics")
    lr_short = m_short["last_request"]

    # 2) ~61K context cold prefill + needle recall + T=0.0 decode
    ctx60 = make_long_ctx(850, "OMEGA-4927")
    r_60k_t0 = post("/v1/chat/completions", {
        "model": model_id, "temperature": 0.0, "max_tokens": 192,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": "You are a precise Rust engineer."},
            {"role": "user", "content": ctx60 + "\n\nFirst, state the exact IMPORTANT_NEEDLE_KEY value from the file above. Then write a clean Rust thread-safe bounded ring buffer struct with push/pop."},
        ],
    })
    m_60k_t0 = get("/api/metrics")
    lr_60k_t0 = m_60k_t0["last_request"]
    txt_t0 = r_60k_t0["choices"][0]["message"]["content"]
    needle_ok = ("OMEGA-4927" in txt_t0)

    # 3) ~61K context WARM follow-up at T=1.0
    post("/v1/chat/completions", {
        "model": model_id, "temperature": 1.0, "max_tokens": 192,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": "You are a precise Rust engineer."},
            {"role": "user", "content": ctx60 + "\n\nFirst, state the exact IMPORTANT_NEEDLE_KEY value from the file above. Then write a clean Rust thread-safe bounded ring buffer struct with push/pop."},
            {"role": "assistant", "content": txt_t0},
            {"role": "user", "content": "Now write a clean Rust binary search function with lower_bound and upper_bound helpers plus 3 unit tests."},
        ],
    })
    m_60k_t1 = get("/api/metrics")
    lr_60k_t1 = m_60k_t1["last_request"]

    rec = {
        "label": label,
        "model": model_id,
        "vram": vram,
        "short_t0_tps": round(lr_short["decode_tps"], 2),
        "short_ev_tx_ms": round(m_short["hybrid"]["ev_tx_ms"], 2),
        "short_hip_ms": round(m_short["hybrid"]["hip_cold_ms"], 2),
        "ctx60k_ptok": lr_60k_t0["prompt_tokens"],
        "ctx60k_pre_s": round(lr_60k_t0["prefill_s"], 2),
        "ctx60k_pre_tps": round(lr_60k_t0["prefill_tps"], 1),
        "ctx60k_t0_tps": round(lr_60k_t0["decode_tps"], 2),
        "ctx60k_t0_acc": round(lr_60k_t0["dflash_accept"], 2),
        "ctx60k_ev_tx_ms": round(m_60k_t0["hybrid"]["ev_tx_ms"], 2),
        "ctx60k_hip_ms": round(m_60k_t0["hybrid"]["hip_cold_ms"], 2),
        "needle_ok": needle_ok,
        "ctx60k_t1_tps": round(lr_60k_t1["decode_tps"], 2),
        "ctx60k_t1_acc": round(lr_60k_t1["dflash_accept"], 2),
        "ctx60k_t1_ev_tx_ms": round(m_60k_t1["hybrid"]["ev_tx_ms"], 2),
        "ctx60k_t1_hip_ms": round(m_60k_t1["hybrid"]["hip_cold_ms"], 2),
    }
    with LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"=== [{label}] {model_id} | VRAM={vram} ===")
    print(f"  SHORT (T=0.0): {rec['short_t0_tps']:6.2f} tok/s | ev_tx={rec['short_ev_tx_ms']}ms hip={rec['short_hip_ms']}ms")
    print(f"  61K   (T=0.0): {rec['ctx60k_t0_tps']:6.2f} tok/s (acc={rec['ctx60k_t0_acc']}) | pre={rec['ctx60k_pre_tps']} tok/s ({rec['ctx60k_pre_s']}s) | ev_tx={rec['ctx60k_ev_tx_ms']}ms hip={rec['ctx60k_hip_ms']}ms | needle={needle_ok}")
    print(f"  61K   (T=1.0): {rec['ctx60k_t1_tps']:6.2f} tok/s (acc={rec['ctx60k_t1_acc']}) | ev_tx={rec['ctx60k_t1_ev_tx_ms']}ms hip={rec['ctx60k_t1_hip_ms']}ms")

if __name__ == "__main__":
    lbl = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    models = sys.argv[2:] if len(sys.argv) > 2 else ["qwen4-35b-a3b-uncensored-q8", "qwen4-35b-a3b-bf16"]
    for m in models:
        bench_model(m, f"{lbl}_{m}")

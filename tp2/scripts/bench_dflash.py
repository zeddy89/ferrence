#!/usr/bin/env python3
"""Measure DFlash on an idle TP2 server. Append hashes and counters to JSONL."""
import argparse
import hashlib
import json
import time
from urllib.request import Request, urlopen

from dflash_prompts import CODING, CONVERSATION, PROSE

FIELDS = ("name", "city", "state", "country", "email", "phone", "team", "role", "office")
SOURCE = "".join(
    f"    if '{key}' in row:\n        result['{key}'] = row['{key}'].strip()\n"
    for key in FIELDS
)
CASES = {
    "code": (
        "Implement a bounded LRU cache with expiration, thread safety and unit tests.\n"
        "\n```python\nfrom collections import OrderedDict\n"
    ),
    "edit": (
        "Return the entire function unchanged except for replacing strip() with rstrip().\n"
        f"\n```python\ndef clean(row):\n    result = {{}}\n{SOURCE}    return result\n```\n"
        "\n```python\ndef clean(row):\n    result = {}\n"
    ),
    "json": (
        "List 25 fictional library books as a JSON array in this format.\n"
        '[\n  {"id": 1, "title": "The Green Lake", "pages": 317, "available": true},\n  {'
    ),
    "math": (
        "Find all integer pairs (x,y) with x^2 + 3y^2 = 2028. Prove completeness "
        "and verify each solution.\n\nSolution:\n"
    ),
    "prose": "A field guide to coastal forests of the Pacific Northwest\n\nChapter 1. The canopy\n\n",
    "tools": (
        "Call the inventory tool for each warehouse from 001 to 030, one call per line.\n"
        + "".join(
            f'<tool_call>{{"name":"inventory","arguments":{{"warehouse":"{i:03d}",'
            '"include_reserved":true}}</tool_call>\n'
            for i in range(1, 4)
        )
    ),
}

CHECKS = "".join(
    f"    if values['{key}'] < 0:\n        errors.append('{key} must be nonnegative')\n"
    for key in ("height", "width", "depth", "mass", "volume", "price", "quantity", "tax")
)
HOLDOUT = {
    "rust": (
        "Implement a generic ring buffer in Rust with push, pop, iteration, and tests.\n"
        "\n```rust\npub struct RingBuffer<T> {\n"
    ),
    "validation": (
        "Rewrite this function using values.get(key, 0) for every lookup. Preserve all messages "
        "and the order of checks.\n\n```python\ndef validate(values):\n    errors = []\n"
        f"{CHECKS}    return errors\n```\n\n```python\ndef validate(values):\n    errors = []\n"
    ),
    "probability": (
        "A fair die is rolled until two consecutive rolls sum to 7. Derive the expected "
        "number of rolls and the variance, showing every step.\n\nDerivation:\n"
    ),
    "sql": (
        "Given events(user_id, event_time, event_type), write a PostgreSQL query for weekly "
        "signup cohorts and their retention in weeks 1 through 8. Include inactive cohorts "
        "and explain the window boundaries.\n\n```sql\nWITH "
    ),
    "story": (
        "A short story about a lighthouse keeper who receives letters from the future.\n\n"
        "The first envelope arrived on a Thursday, tucked under the brass latch. "
    ),
    "schema": (
        "Write a JSON Schema for a create_booking tool with nested passenger details, "
        "destinations, travel dates, seat preferences and optional luggage. Include property "
        'descriptions and required fields.\n\n```json\n{\n  "type": "object",\n  "properties": {\n'
    ),
}
CHAT = {
    "explain": "How does a bicycle derailleur shift gears? Explain it to a curious beginner.",
    "debug": "Why does Python's def add(x, xs=[]): xs.append(x); return xs keep old values? Show a fix and tests.",
    "plan": "Plan a two-day neighborhood book swap with six volunteers. Include a schedule and a rain plan.",
    "compare": "Compare hash maps and balanced search trees for an in-memory index. Give worked examples.",
    "draft": "Draft a friendly email inviting new members to a community garden and explaining the weekly chores.",
    "format": "Return a JSON array of ten imaginary planets, each with a name, climate, moon count and short description.",
}


def ledger(size):
    return "".join(
        f"Row {i}: apples {i*47 % 200}, oranges {i*31 % 300}, pears {i*7 % 70}.\n"
        for i in range(size)
    )


# These have distinct prefixes. Record the cache hit length even on a fresh
# run, since repeated requests can reuse most of their input.
LONG = {
    "inventory": (
        "Inventory report 0.\n" + ledger(720)
        + "\nWrite an analysis of the inventory and a Python validation script.\n\n"
    ),
    "audit": (
        "Weekly produce audit.\n" + ledger(2048)
        + "\nWrite SQL for finding anomalous values in this table and explain how "
          "you would detect data entry mistakes.\n\n```sql\n"
    ),
    "retrieve": (
        "Read this inventory.\n" + ledger(162)
        + "The warehouse tracking code is LARK-87345.\n" + ledger(1440)
        + "\nStart with the warehouse tracking code. Then explain in detail how "
          "to prevent duplicate records when importing this data.\n\nThe tracking code is "
    ),
}
SUITES = {
    "main": (CASES, (0.0, 0.6)),
    "holdout": (HOLDOUT, (0.0, 0.6)),
    "greedy": ({**CASES, **HOLDOUT}, (0.0,)),
    "chat": (CHAT, (0.7,)),
    "chat_no_pp": (CHAT, (0.7,)),
    "chat_greedy": (CHAT, (0.0,)),
    "chat_standard": (CHAT, (0.6,)),
    "long": (LONG, (0.0, 0.6)),
    "prose": (PROSE, (0.0, 0.6)),
    "unseen": ({**CODING, **CONVERSATION}, (0.7,)),
}


def check_branches(text):
    try:
        items = json.loads(text)
        return (
            isinstance(items, list)
            and len(items) == 5
            and len({r["city"] for r in items}) == 5
            and all(set(r) == {"id", "city", "open"} and type(r["open"]) is bool
                    and type(r["id"]) is int and r["id"] == i + 1 for i, r in enumerate(items))
        )
    except (ValueError, KeyError, TypeError):
        return False


def repeat_8gram(text):
    words = text.split()
    total = len(words) - 7
    if total <= 0:
        return 0.0
    distinct = {tuple(words[i:i + 8]) for i in range(total)}
    return 1 - len(distinct) / total


def call(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=90) as response:
        return json.load(response)


def measure(args, case, prompt, temp, rep, tokens, expected):
    metrics = args.url + "/api/metrics"
    before = call(metrics)
    served = before["requests_served"]
    if before["active"] or before["queue_depth"] or (expected is not None and expected != served):
        raise RuntimeError("Other requests detected. Run on an idle server.")
    if not before["dflash"]["enabled"]:
        raise RuntimeError("DFlash is disabled")

    payload = dict(model="Qwen4-35B-A3B-NVFP4", prompt=prompt, temperature=temp,
                   top_k=20, top_p=0.95, max_tokens=tokens, stream=False)
    if (args.suite.startswith("chat") or args.suite == "unseen") and case != "warmup":
        # Match render_qwen4_chat with thinking disabled using the same completions endpoint.
        payload["prompt"] = (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        payload.update(top_p=0.95 if args.suite == "chat_standard" else 0.80,
                       presence_penalty=1.5 if args.suite in ("chat", "unseen") else 0.0)
    start = time.perf_counter()
    response = call(args.url + "/v1/completions", payload)
    wall = time.perf_counter() - start
    after = call(metrics)
    if after["requests_served"] != served + 1 or after["queue_depth"] or after["active"]:
        raise RuntimeError("Concurrent request or counter reset during benchmark")

    old, new = before["dflash"], after["dflash"]
    hist = [n - o for n, o in zip(new["m_hist"], old["m_hist"])]
    choice = response["choices"][0]
    usage, timing = response["usage"], response["timings"]
    row = dict(
        case=case, rep=rep, label=args.label, temp=temp,
        top_p=payload["top_p"], top_k=payload["top_k"], presence=payload.get("presence_penalty", 0.0),
        max_tokens=tokens, prompt_ms=timing["prompt_ms"],
        prompt_hash=hashlib.sha256(payload["prompt"].encode()).hexdigest(),
        decode=timing["predicted_per_second"], wall_s=wall,
        prompt=usage["prompt_tokens"], cached=timing["cached_tokens"],
        output=usage["completion_tokens"], finish=choice["finish_reason"],
        sha256=hashlib.sha256(choice["text"].encode()).hexdigest(),
        repeat_8gram=repeat_8gram(choice["text"]),
        rounds=new["total_rounds"] - old["total_rounds"],
        commits=new["total_commits"] - old["total_commits"],
        copies=new["copy_draft_hits"] - old["copy_draft_hits"],
        width_sum=sum(m * count for m, count in enumerate(hist)),
    )
    if "copy_commits" in new:
        row["copy_commits"] = new["copy_commits"] - old["copy_commits"]
    if case == "retrieve":
        row["retrieved"] = "LARK-87345" in choice["text"][:64]
    if args.suite == "unseen" and rep:
        text = choice["text"]
        row["group"] = "coding" if case in CODING else "chat"
        row["valid_text"] = bool(text.strip()) and "\ufffd" not in text
        if case == "jsoncheck":
            row["correct"] = check_branches(text)
        elif case == "numbers":
            row["correct"] = text.lstrip("#* \n").startswith("980")
    return row, served + 1


def report(name, rows):
    rounds = sum(r["rounds"] for r in rows)
    commits = sum(r["commits"] for r in rows)
    copies = sum(r["copies"] for r in rows)
    # TP2 emits the first token during prefill. Reconstruct total decode time.
    tokens = sum(max(0, r["output"] - 1) for r in rows)
    seconds = sum((r["output"] - 1) / r["decode"] for r in rows if r["decode"] > 0)
    rate = tokens / seconds if seconds else 0
    print(f"{name:20} {rate:7.1f} tok/s  {commits / rounds if rounds else 0:5.2f} "
          f"commits/round  {copies}/{rounds} copy rounds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18093")
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--suite", choices=SUITES, default="main")
    args = parser.parse_args()
    if args.tokens < 2 or args.reps < 1:
        parser.error("--tokens must be at least 2 and --reps must be positive")
    args.url = args.url.rstrip("/")
    cases, temperatures = SUITES[args.suite]
    rows = []
    expected = None
    with open(args.output, "a", encoding="utf-8") as output:
        def run(case, prompt, temp, rep, tokens):
            nonlocal expected
            row, expected = measure(args, case, prompt, temp, rep, tokens, expected)
            print(json.dumps(row), file=output, flush=True)
            report(f"{case} {rep} T={temp}", [row])
            return row

        run("warmup", "Write a Python parser for CSV files.\n\n```python\n", 0.0, 0, 48)
        for rep in range(1, args.reps + 1):
            for temp in temperatures:
                for case, prompt in cases.items():
                    rows.append(run(case, prompt, temp, rep, args.tokens))
    for temp in temperatures:
        report(f"{args.label} T={temp}", [r for r in rows if r["temp"] == temp])
    report(f"{args.label} overall", rows)


if __name__ == "__main__":
    main()

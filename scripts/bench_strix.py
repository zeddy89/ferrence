#!/usr/bin/env python3
"""Run one request at a time on an isolated, single-8060S HIP server.

Each binary gets a fresh process. Prompts and replies are hashed locally.
Run scripts/compare_strix.py on the resulting JSONL to check paired results.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
from urllib.request import ProxyHandler, Request, build_opener


# Keep all benchmark traffic on the loopback interface, even on proxy hosts.
OPENER = build_opener(ProxyHandler({}))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def call(base, path, payload=None, timeout=900):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=timeout) as response:
        return json.load(response)


def fingerprint(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def runtime_id(pid):
    # Identify the actual loaded HIP runtime. libhrx and stock ROCm can
    # present the same soname and produce different graph timings.
    libraries = set()
    with Path(f"/proc/{pid}/maps").open() as mappings:
        for entry in mappings:
            fields = entry.split(maxsplit=5)
            if len(fields) == 6 and fields[5].startswith("/"):
                path = Path(fields[5].strip())
                if path.name.startswith(("libamdhip64.so", "libhrx.so")):
                    libraries.add(path)
    if not libraries:
        raise RuntimeError("No HIP runtime mapped in the benchmark server")
    return sorted(fingerprint(lib) for lib in libraries)


def faults(pid):
    # /proc/PID/stat fields 10 and 12, ignoring whitespace in the command name.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[7]), int(fields[9])


def process_memory(status):
    """Linux process counters in KiB, sampled after a response has completed."""
    names = {"VmRSS:": "rss_kib", "RssAnon:": "anon_kib", "VmHWM:": "peak_rss_kib"}
    sizes = {}
    for line in status.splitlines():
        fields = line.split()
        if fields and fields[0] in names:
            if len(fields) != 3 or fields[2] != "kB":
                raise ValueError("Unexpected /proc memory unit")
            sizes[names[fields[0]]] = int(fields[1])
    return sizes


def manifest():
    # A mostly verbatim configuration edit with a single non-repeating change.
    lines = ["[build]", 'name = "atlas"', "jobs = 4", ""]
    for task in ("fetch", "parse", "validate", "aggregate", "publish", "archive"):
        lines.extend([f"[tasks.{task}]", f'command = "make {task}"',
                      "timeout_sec = 120", "enabled = true", ""])
    return "\n".join(lines)


# The inventory asks about one item. This independent check needs three
# items at different depths, requested out of order.
DISPATCH = (("Alder", "CLOVER-8674"), ("Hazel", "WILLOW-3192"), ("Cedar", "CYPRESS-5601"))


# Verified edits with more than one token on one side of the change.
RENAMES = {
    "expand": ("config", "tenant_config_v2", '    out["{:02}"] = config.lookup("section_{:02}")'),
    "shrink": ("active_request_context", "ctx", "    emit_{:02}(active_request_context, records[{:d}])"),
    "route": ("/api/", "/public/api/v2/", '  "/api/section/{:02}": "handler_{:02}",'),
}


def rename_input(name):
    _, _, fmt = RENAMES[name]
    return "\n".join(fmt.format(i, i) for i in range(1, 23))


def ledger(rows, rep):
    if rows < 10:
        raise ValueError("Use at least 10 rows for lookup")
    entries = [f"Shipment {i}: depot {(i*637+rep)%127}, crates {(i*37)%59}, "
               f"distance {(i*173)%1309} km, rate {(i*97)%199} cents.\n" for i in range(rows)]
    for (item, code), depth in zip(DISPATCH, (1, 5, 9)):
        entries[depth * rows // 10] = f"Priority shipment to {item}. Receipt code {code}.\n"
    return ("Shipping report.\n" + "".join(entries) +
            "\nGive the three priority shipment receipt codes for Cedar, Alder and Hazel in "
            "that order. Write just the three codes separated by spaces.")


def edited_text(name):
    if name in RENAMES:
        old, new, _ = RENAMES[name]
        return rename_input(name).replace(old, new)
    if name == "edit":
        lines = [f"def transform_{i:02}(x): return x * {97 if i == 11 else 2*i+1} + {i}"
                 for i in range(1, 24)]
    elif name == "revision":
        lines = [f"struct Tile{i} {{ int size; string colour; float weight; }};" for i in range(24)]
    else:
        return None
    return "\n".join(lines)


def visible_text(reply):
    return reply if isinstance(reply, str) else reply.get("content") or ""


def quality(name, reply):
    text = visible_text(reply)
    words = text.split()
    count = max(0, len(words) - 7)
    distinct = len({tuple(words[i:i + 8]) for i in range(count)})
    checks = dict(nonempty=bool(words), invalid_utf8="\ufffd" in text,
                  repeated_8grams=1 - distinct / count if count else 0.0)
    if name in ("long", "restore"):
        checks["recall"] = "JUNIPER-4176" in text
    if name == "lookup":
        codes = [DISPATCH[i][1] for i in (2, 0, 1)]
        checks["retrieved"] = sum(code in text for code in codes)
        checks["ordered_codes"] = text.split() == codes
    if name == "invoice":
        try:
            checks["invoice_ok"] = json.loads(text) == {"paid": ["B2", "C3"], "total_cents": 1125}
        except ValueError:
            checks["invoice_ok"] = False
    if name == "fix":
        checks["repair_ok"] = text.strip() == "for i in range(len(values) - 1, -1, -1):"
    if name == "patch":
        before = '[tasks.aggregate]\ncommand = "make aggregate"\ntimeout_sec = 120'
        expected = manifest().replace(before, before.replace("120", "360"))
        checks["patch_ok"] = text.strip() == expected.strip()
    expected = edited_text(name)
    if expected is not None:
        returned = set(text.splitlines())
        checks["exact_lines"] = sum(line in returned for line in expected.splitlines())
        checks["whole_edit"] = expected in text
    return checks


def chat(*turns):
    return {"messages": [
        {"role": "user" if i % 2 == 0 else "assistant", "content": content}
        for i, content in enumerate(turns)
    ]}


def requests_for(args, rep):
    override = getattr(args, "temperature", None)
    for name, body, limit, temp in case_inputs(args, rep):
        yield name, body, limit, temp if override is None else override


def case_inputs(args, rep):
    code = "Write a complete Python implementation of a red-black tree with insertion, deletion and unit tests.\n\n```python\n"
    cases = {
        "code": {"prompt": code},
        "rust": chat("Implement Levenshtein distance for Unicode strings in Rust. Include unit tests and explain the space complexity."),
        "chat": chat("I want to start a small balcony garden. What should I think about?",
                     "Which direction does your balcony face, and what would you like to grow?",
                     "It faces east in Chicago. I cook a lot of Thai food. Can we plan my first month on a tight budget?"),
        "math": {"prompt": "Solve the following with detailed steps and verify the answer. Find all integers x, y such that x^2 + 3*y^2 = 2028.\n\nSolution:\n"},
        "edit": chat("Return only the following code with the multiplier on line 11 changed to 97. Preserve every other line exactly.\n\n" +
                     "".join(f"def transform_{i:02}(x): return x * {2*i+1} + {i}\n" for i in range(1, 24))),
        "parser": chat("Write a Python function parse_duration(s) handling combinations like 2h12m and "
                       "450ms using an integer millisecond result. Return code only."),
        "go": chat("Implement a nonrecursive merge of two sorted linked lists in Go. Only supply the "
                   "types, the function and three small test cases."),
        "travel": chat("I have five days for a family train trip in southern Germany. What would you suggest?",
                       "How old are your kids and where do you arrive?",
                       "Munich, ages four and nine. We need a backup for rainy days. Give us a relaxed plan."),
        "book": chat("I manage a small independent bookstore and need a short email to regulars about "
                     "a reading group for science fiction. Make it personal, lively and clear."),
        "debug": {"prompt": "Explain this Rust borrow-checker error and show two fixes with trade-offs.\n"
                             "fn insert(v: &mut Vec<usize>) { let first = &v[0]; v.push(9); println!(\"{}\", first); }\n"},
        "sample": {"prompt": code},
        "tiny": {"prompt": "def fibonacci(n):\n    "},
        # Short raw prompts stay below the grouped MoE prefill threshold.
        "query": {"prompt": "SELECT date, sum(total) FROM orders\n"},
        "hello": {"prompt": "User: How can I grow mint?\nAssistant:"},
        "story": {"prompt": "My favorite time of the day is"},
        "sql": {"prompt": "Write an annotated SQL query computing a seven-day rolling average "
                           "of daily revenue for a bookstore, by category. Include days with no sales.\n\nSQL:\n"},
        "revision": {"prompt": 'Find each misspelling of "color" in this list of structs and replace '
                               'it with "colour", then print the entire corrected list verbatim.\n' +
                               "".join(f"struct Tile{i} {{ int size; string color; float weight; }};\n"
                                       for i in range(24)) + "\nCorrected list:\n"},
        "french": chat("En français, explique le fonctionnement du cycle de l’eau à un enfant de neuf ans. "
                       "Propose deux expériences faciles."),
    }
    # Exercise visible answers even under short output caps. The ordinary
    # chat case retains the server's default reasoning behavior.
    direct = {"chat_template_kwargs": {"enable_thinking": False}}
    cases["brief"] = dict(cases["chat"], **direct)
    cases["patch"] = dict(chat(
        "In this TOML file, change only the timeout_sec for the aggregate task to 360. "
        "Return the entire file exactly, with no markdown or commentary.\n\n" + manifest()), **direct)
    cases["invoice"] = dict(chat(
        "Paid invoices are B2 for $7.50 and C3 for $3.75. A1 for $14.00 is unpaid. "
        'Return only a JSON object with keys "paid" (a sorted array of paid IDs) and '
        '"total_cents" (an integer for the paid invoices).'), **direct)
    cases["fix"] = dict(chat(
        "This Python loop should visit every index in reverse, including zero. "
        "Correct just the stop argument. Return only the corrected line, without markdown.\n"
        "for i in range(len(values) - 1, 0, -1):"), **direct)
    for name in ("parser", "go", "travel", "book", "french"):
        cases[name + "_brief"] = dict(cases[name], **direct)
    for name in args.cases:
        if name in RENAMES:
            old, new, _ = RENAMES[name]
            ask = (f"Replace each occurrence of {old!r} with {new!r} in this excerpt. "
                   "Preserve everything else including indentation. Return all lines of "
                   "the updated excerpt in a single code block.\n\n" + rename_input(name))
            yield name, dict(chat(ask), **direct), args.tokens, 0
        elif name == "lookup":
            yield name, dict(chat(ledger(args.rows, rep)), **direct), args.tokens, 0
        elif name == "boundary":
            # For this Qwen tokenizer each " A" is one token. Exercise the
            # last 1..10 positions with --reps 10 --tokens 10 --ctx 2048.
            room = 1 + rep % 10
            yield name, {"prompt": " A" * (args.ctx - room)}, min(room, args.tokens), 0
        elif name in ("long", "resume", "branch"):
            rows = [f"Row {j}: apples {(j*47)%200}, oranges {(j*31)%300}, pears {(j*7)%70}.\n"
                    for j in range(args.rows)]
            rows.insert(args.rows // 3, "The audit passphrase is JUNIPER-4176.\n")
            prompt = (f"Inventory report {rep}.\n" + "".join(rows) +
                      "\nRepeat the audit passphrase first, then write a Python validation script for the inventory.\n\nAudit passphrase: ")
            extended = prompt + "JUNIPER-4176.\nNow check the first three rows in detail.\n"
            if name == "resume":
                # Revisit the extension after the switch and the full restore.
                yield name, {"prompt": extended}, 48, 0
                continue
            if name == "branch":
                alternate = prompt + "JUNIPER-4176.\nCheck the last five rows instead.\n"
                yield name, {"prompt": alternate}, 48, 0
                continue
            yield name, {"prompt": prompt}, args.tokens, 0
            if args.cache_mb:
                # Fixed input on both sides even if a previous generation differs.
                yield "extend", {"prompt": extended}, 48, 0
                yield "switch", {"prompt": "Give one synonym for 'glad'.\n"}, 8, 0
                yield "restore", {"prompt": prompt}, 48, 0
        else:
            yield name, cases[name], args.tokens, 0.6 if name == "sample" else 0


def stream_reply(lines, chat, start):
    """Join Ferrence's single-choice text stream. Ignore metadata when timing output."""
    text, reasoning, received = [], [], []
    first_visible = usage = finish = timings = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        stamp = (time.perf_counter() - start) * 1000
        msg = line[5:].strip()
        if msg == b"[DONE]":
            break
        event = json.loads(msg)
        if not event["choices"]:
            usage = event["usage"]
            continue
        choice, = event["choices"]
        if choice["finish_reason"] is not None:
            finish, timings = choice["finish_reason"], event["timings"]
        delta = choice["delta"] if chat else {"content": choice["text"]}
        if "tool_calls" in delta:
            raise ValueError("Streaming benchmark expects text only")
        word, thought = delta.get("content") or "", delta.get("reasoning_content") or ""
        if word or thought:
            received.append(stamp)
        if word:
            text.append(word)
            if first_visible is None:
                first_visible = stamp
        if thought:
            reasoning.append(thought)
    else:
        raise ValueError("Missing stream terminator")
    if usage is None or timings is None or not received:
        raise ValueError("Missing stream usage, timing or text")
    answer = {"finish_reason": finish}
    if chat:
        answer["message"] = dict(role="assistant", content="".join(text))
        if reasoning:
            answer["message"]["reasoning_content"] = "".join(reasoning)
    else:
        answer["text"] = "".join(text)
    gaps = sorted(b - a for a, b in zip(received, received[1:])) or [0]
    latency = dict(events=len(received), first_ms=received[0], first_visible_ms=first_visible,
                   gap_p95_ms=gaps[(95 * len(gaps) - 1) // 100], max_gap_ms=gaps[-1])
    return dict(choices=[answer], timings=timings, usage=usage), latency


def measure(base, config, old, name, body, n, temp, rep, pid):
    payload = dict(body, model="strix", temperature=temp, top_k=20, top_p=0.95,
                   max_tokens=n, stream=config.get("stream", False))
    if payload["stream"]:
        payload["stream_options"] = {"include_usage": True}
    path = "/v1/chat/completions" if "messages" in body else "/v1/completions"
    minor, major = faults(pid)
    start = time.perf_counter()
    # A million-token prompt can take more than 15 minutes to ingest.
    timeout = max(900, config["ctx"] // 160)
    latency = {}
    if payload["stream"]:
        req = Request(base + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with OPENER.open(req, timeout=timeout) as response:
            resp, latency = stream_reply(response, "messages" in body, start)
    else:
        resp = call(base, path, payload, timeout=timeout)
    wall = time.perf_counter() - start
    minor_now, major_now = faults(pid)
    now = call(base, "/api/metrics")
    if now["requests_served"] != old["requests_served"] + 1:
        raise RuntimeError("Unexpected traffic on the benchmark server")
    last = now["recent_requests"][0]
    choice, timing, usage = resp["choices"][0], resp["timings"], resp["usage"]
    reply = choice.get("text", choice.get("message"))
    prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
    cached = timing["cached_tokens"]
    if (prompt, cached, output) != (last["prompt_tokens"], last["cached_tokens"], last["output_tokens"]):
        raise RuntimeError("Unmatched telemetry")
    if prompt + n > config["ctx"] or output < 1 or reply is None:
        raise RuntimeError(f"Invalid completion for {name}, check context and server log")
    mode = next((k for k in ("hits_live", "hits_ckpt_fast", "hits_ckpt_full", "misses")
                 if now["prefix_cache"][k] > old["prefix_cache"][k]), "unknown")
    df, prev = now["dflash"], old["dflash"]
    hist = [x - y for x, y in zip(df["m_hist"][2:], prev["m_hist"][2:])]
    rounds = df["total_rounds"] - prev["total_rounds"]
    commits = df["total_commits"] - prev["total_commits"]
    pre_ms = timing["prompt_ms"]
    rec = dict(config, case=name, rep=rep, temp=temp, request=digest(payload), sha256=digest(reply),
               finish=choice["finish_reason"], prompt=prompt, output=output, cached=cached, mode=mode,
               minor_faults=minor_now - minor, major_faults=major_now - major,
               wall_s=wall, limit=n, prompt_ms=pre_ms, restore_ms=timing["cache_restore_ms"],
               prefill=1000 * (prompt - cached) / pre_ms if pre_ms else 0,
               decode=timing["predicted_per_second"], rounds=rounds, commits=commits,
               accept=last["dflash_accept"], copies=last["copy_hits"], m2_to_8=hist)
    if sum(hist) != rounds:
        # The server's histogram only includes M=2..8. Wider copy rounds use M=16.
        if os.getenv("FERRENCE_COPY_M16") != "1" or rounds < sum(hist):
            raise RuntimeError("DFlash round totals and size histogram disagree")
    if config["cache_mb"]:
        rec.update(process_memory(Path(f"/proc/{pid}/status").read_text()))
        cache = now["prefix_cache"]
        rec.update(cache_entries=cache["entries"], cache_used_mib=cache["used_mb"])
    rec.update(quality(name, reply))
    rec.update(latency)
    return now, rec, reply


def private_model(model, directory):
    """Give every run new inodes without flushing the machine's shared caches."""
    first = Path(model).absolute()
    names = [first]
    split = re.fullmatch(r"(.*)-00001-of-([0-9]{5})\.gguf", first.name)
    if split:
        total = int(split[2])
        if not total:
            raise ValueError("Invalid GGUF shard count")
        names = [first.with_name(f"{split[1]}-{i:05}-of-{split[2]}.gguf")
                 for i in range(1, total + 1)]
    for name in names:
        # Require copy-on-write support. Never fall back to copying large weights.
        subprocess.run(["cp", "--reflink=always", "--", name, directory], check=True)
    return Path(directory) / first.name


def prime_ple(model):
    """Read the standalone PLE shard in both builds, outside all request timers."""
    path = Path(model)
    suffix = "-00001-of-00002.gguf"
    if not path.name.endswith(suffix):
        raise ValueError("--prime-ple requires a two-shard GGUF")
    shard = path.with_name(path.name[:-len(suffix)] + "-00002-of-00002.gguf")
    with shard.open("rb") as stream:
        header = stream.read(4096)
        if (header[:4] != b"GGUF" or int.from_bytes(header[8:16], "little") != 1
                or b"per_layer_token_embd.weight" not in header):
            raise ValueError("Expected a single PLE tensor in the second shard")
        # Keep the same PLE pages mapped across requests. A sequential
        # read alone can evict the first pages while priming a 20 GiB shard.
        pages = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        _ = pages[::mmap.PAGESIZE]
        return pages


def run(args, exe, run_id, output, replies):
    exe = Path(exe).resolve()
    probe = subprocess.check_output([exe, "--probe"], text=True)
    if probe.count("  GPU ") != 1 or "8060S" not in probe:
        raise RuntimeError(f"Expose only the 8060S with ROCR_VISIBLE_DEVICES. Probe returned\n{probe}")
    addr = f"127.0.0.1:{args.port}"
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    base = "http://" + addr
    cmd = [exe, "--model", args.model, "--draft-vocab", str(args.vocab),
           "--kv-quant", args.kv, "--max-ctx", str(args.ctx), "--max-batch", str(args.batch),
           "--verify-m", args.verify, "--adapt-gamma", str(args.gamma),
           "--prefix-cache-mb", str(args.cache_mb), "--served-model-name", "strix", "--serve", addr]
    if args.dflash:
        cmd += ["--dflash", args.dflash]
    if args.no_graphs:
        cmd.append("--no-graphs")
    config = dict(run=run_id, binary=exe.name, build=fingerprint(exe),
                  schema=2, kv=args.kv, cases=args.cases, repetitions=args.reps,
                  flags={key: os.environ[key] for key in (
                      "FERRENCE_NO_ASYNC_DRAFT", "FERRENCE_COPY_M16", "FERRENCE_KV_VRAM_CTX",
                      "FERRENCE_NO_QSA", "FERRENCE_WMMA_M",
                      "FERRENCE_NO_BATCHED_RECOVERY", "FERRENCE_PREFETCH_PLE") if key in os.environ},
                  model=Path(args.model).name, draft=Path(args.dflash).name if args.dflash else None,
                  vocab=args.vocab, ctx=args.ctx, batch=args.batch, cache_mb=args.cache_mb,
                  verify=args.verify, gamma=args.gamma, graphs=not args.no_graphs,
                  static=os.getenv("FERRENCE_STATIC_TMS") == "1",
                  copy=os.getenv("FERRENCE_NO_COPY_DRAFT") != "1")
    log_path = f"{args.output}.{run_id}.log"
    if args.stream:
        config["stream"] = True
    config["cold_reflink"] = args.cold_reflink is not None
    config["prime_ple"] = args.prime_ple
    with ExitStack() as stack:
        log = stack.enter_context(open(log_path, "x"))
        if args.cold_reflink is not None:
            tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=args.cold_reflink))
            cmd[cmd.index("--model") + 1] = private_model(args.model, tmp)
        begin = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited, see {log_path}")
                try:
                    health = call(base, "/health")
                    if health["status"] == "ok":
                        if health["mode"] != "HIP" or health["dflash2"] != bool(args.dflash):
                            raise RuntimeError(f"Unexpected backend or drafter: {health}")
                        break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError(f"Startup timed out, see {log_path}")
            config["startup_s"] = time.monotonic() - begin
            config["runtime"] = runtime_id(proc.pid)
            if args.prime_ple:
                start = time.monotonic()
                stack.enter_context(prime_ple(cmd[cmd.index("--model") + 1]))
                config["prime_s"] = time.monotonic() - start
            old = call(base, "/api/metrics")
            for rep in range(-1, args.reps):
                cases = requests_for(args, rep) if rep >= 0 else [
                    ("warmup", {"prompt": "A short example of Python code. " * 160}, 48, 0)]
                for case in cases:
                    old, rec, reply = measure(base, config, old, *case, rep, proc.pid)
                    if replies is not None:
                        json.dump(dict(run=run_id, rep=rep, case=rec["case"], reply=reply), replies)
                        print(file=replies, flush=True)
                    print(json.dumps(rec, sort_keys=True), file=output, flush=True)
                    print(f"{exe.name} {rep:2d} {rec['case']:8} {rec['prompt']:6} "
                          f"{rec['mode']:14} {rec['prefill']:6.1f} pp {rec['decode']:6.2f} tg "
                          f"{rec['accept']:.2f} commits/round {rec['sha256'][:12]}", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="+")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prime-ple", action="store_true",
                        help="Warm the second GGUF shard after server startup. "
                             "Requires a standalone PLE shard and enough available RAM")
    parser.add_argument("--cold-reflink", metavar="DIR",
                        help="Start each target from a private cold GGUF clone in DIR. "
                             "Requires GNU cp and a shared reflink-capable filesystem")
    parser.add_argument("--dflash", help="Omit for autoregressive decoding")
    parser.add_argument("--output", required=True)
    parser.add_argument("--replies", help="Optional new JSONL file for inspecting synthetic replies")
    parser.add_argument("--port", type=int, default=18064)
    parser.add_argument("--kv", choices=["q8", "f16"], default="q8")
    parser.add_argument("--ctx", type=int, default=65536)
    parser.add_argument("--rows", type=int, default=720)
    parser.add_argument("--cases", type=lambda s: s.split(","), default="code,chat,edit,long")
    parser.add_argument("--cache-mb", type=int, default=0)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--verify", default="auto")
    parser.add_argument("--gamma", type=float, default=1.15)
    parser.add_argument("--vocab", type=int, default=98304)
    parser.add_argument("--stream", action="store_true", help="Measure time to the first output and gaps in the SSE stream")
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument("--temperature", type=float,
                        help="Override the temperature on all measured requests (warm-up stays greedy)")
    args = parser.parse_args()
    if args.temperature is not None and (not math.isfinite(args.temperature) or args.temperature < 0):
        parser.error("Use a finite, nonnegative temperature")
    if args.dflash and args.vocab != 0 and args.vocab < 16:
        parser.error("Use --vocab 0 for full or >= 16 for a DFlash2 shortlist")
    if args.verify not in ("auto", "2", "3", "4", "5", "6", "7", "8"):
        parser.error("Use --verify auto or 2..8")
    if min(args.rows, args.reps, args.tokens, args.ctx) < 1 or args.batch < 16 or args.cache_mb < 0:
        parser.error("Use positive lengths and repetitions, batch >= 16 and a nonnegative cache budget")
    if len(args.cases) != len(set(args.cases)):
        parser.error("Each case must be unique")
    for extra in ("resume", "branch"):
        if extra in args.cases and (not args.cache_mb or "long" not in args.cases[:args.cases.index(extra)]):
            parser.error(f"{extra} requires a cache and an earlier long request")
    try:
        list(requests_for(args, 0))
    except KeyError as exc:
        parser.error(f"Unknown case {exc}")
    # Fail before loading any model if an incremental build reused the old executable.
    if len({fingerprint(Path(exe)) for exe in args.binary}) != len(args.binary):
        parser.error("Repeated executable hash. Check builds or use --reps to measure one binary")
    if len({Path(exe).name for exe in args.binary}) != len(args.binary):
        parser.error("Use a unique filename for each executable")
    with ExitStack() as stack:
        out = stack.enter_context(open(args.output, "x"))
        replies = stack.enter_context(open(args.replies, "x")) if args.replies else None
        for run_id, exe in enumerate(args.binary):
            run(args, exe, run_id, out, replies)


if __name__ == "__main__":
    main()

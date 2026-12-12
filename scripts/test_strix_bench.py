"""CPU-only regression tests for the isolated live benchmark and comparator."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench_strix import (RENAMES, digest, manifest, prime_ple, process_memory, quality,
                         rename_input, requests_for, stream_reply)
from strix_schedule import CASES, summarize
from profile_strix import counters, draft_trace, trace, utilization
from compare_strix_scores import assistant, compare as compare_scores, replay, replay_widths
from compare_strix import check_replies, edit_format, main as compare, matches, pairs, rates, repeat_matches


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "result.jsonl"
        self.rows = []
        for run, name in enumerate(["candidate", "base"]):
            for rep, case in ((-1, "warmup"), (0, "code")):
                self.rows.append(dict(
                    run=run, binary=name, build=name, model="q5", draft="q8", vocab=98304,
                    schema=2, runtime=["runtime"], flags={}, kv="q8", cases=["code"], repetitions=1,
                    ctx=65536, batch=512, cache_mb=0, verify="auto", gamma=1.15, temp=0,
                    static=False, graphs=True, copy=True, request=case, case=case, rep=rep,
                    sha256="reply", mode="misses", finish="length", prompt=20, limit=9,
                    output=9, cached=0, decode=50 + run, prefill=100, accept=4,
                    copies=0, commits=8, rounds=2, m2_to_8=[0, 0, 0, 2, 0, 0, 0],
                    prompt_ms=200, restore_ms=0, wall_s=0.4))

    def read(self):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        return list(pairs(self.path, "base"))

    def test_repeatability_same_request_only(self):
        row = self.rows[1]
        repeats = [row, dict(row, rep=2), dict(row, sha256="other"), dict(row, rep=3)]
        self.assertEqual(repeat_matches(repeats), (3, 6))
        for change in (dict(request="new"), dict(cached=10), dict(temp=.2), dict(limit=8)):
            self.assertEqual(repeat_matches([row, dict(row, **change)]), (0, 0))
        for change in (dict(finish="stop"), dict(output=8)):
            self.assertEqual(repeat_matches([row, dict(row, **change)]), (0, 1))

    def test_measured_details_exclude_warmups(self):
        self.read()
        with patch("sys.argv", ["compare_strix.py", "--details", str(self.path)]):
            with patch("sys.stdout", new_callable=io.StringIO) as out:
                compare()
        self.assertIn("base wall 0.40 s, 78.43 ms/round, no repeat pairs", out.getvalue())
        self.assertEqual(out.getvalue().count("prompt 0.20 s (20 uncached tokens)"), 2)

    def test_logit_replay_differences(self):
        import struct

        trace = bytearray()
        for i in range(4):
            trace.extend(bytes(4))
            for width in replay_widths(i):
                trace.extend(bytes(4 * (14 + width * 5)))
        self.assertEqual([sum(replay_widths(i)) for i in range(4)], [118, 119, 134, 127])
        self.path.write_bytes(trace)
        other = self.path.with_name("updated.ref")
        # Change the first token, one draft, a confidence, one argmax and one logit.
        for index in (0, 1, 8, 15, 17):
            struct.pack_into("<f", trace, 4 * index, -0.75)
        other.write_bytes(trace)
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            replay(other, self.path, vocab=4)
        rows = output.getvalue().splitlines()
        self.assertIn("first_diff=1 target_diff=1/118 draft_diff=1/", rows[0])
        self.assertIn("conf_diff=1 unequal_rows=1 max_abs=0.75", rows[0])
        self.assertTrue(all("unequal_rows=0 max_abs=0" in r for r in rows[1:]))
        other.write_bytes(trace[:-1])
        with self.assertRaisesRegex(ValueError, "regular replay"):
            replay(other, self.path, vocab=4)

    def test_assistant_reference(self):
        base = self.path.with_name("before.txt")
        base.write_text("QUALITY 0 3 2 0.2 3 0.1\nQUALITY 5 2 2 0.05 1 0.03\n")
        self.path.write_text("QUALITY 5 2 1 0.10 1 0.04\nQUALITY 0 3 3 0.2 3 0.2\n")
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            assistant(self.path, base)
        self.assertIn("5 scored tokens, 4 with reference loss", output.getvalue())
        self.assertIn("80.000000", output.getvalue())
        self.assertIn("+0.010000", output.getvalue())
        for bad in ("QUALITY 0 3 2 nan 3 0.1", "QUALITY 0 3 2 0 3 0",
                    "QUALITY 0 4 4 0 3 0\nQUALITY 5 2 2 0 1 0", "QUALITY 0 3 2 0 3 0\n" * 2):
            self.path.write_text(bad)
            with self.assertRaises(ValueError):
                assistant(self.path, base)

    def test_paired_loss_groups_source_excerpts(self):
        base = self.path.with_name("before.scores")
        base.write_text("a.rs-1 0 8 8 1\na.rs-2 0 7 5 2\nb.md-1 0 9 5 1\n"
                        "a.rs-1 0 8 8 3\na.rs-2 0 7 5 2\nb.md-1 0 9 5 1\n")
        self.path.write_text("a.rs-1 0 8 8 0\na.rs-2 0 7 5 3\nb.md-1 0 9 5 2\n")
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            compare_scores(self.path, [base])
        self.assertIn("2 groups, 95% interval [-0.500000, +1.000000]", output.getvalue())

    def test_score_repeats_and_alignment(self):
        base = self.path.with_name("base.scores")
        first = "code 0 13 13 0.2\ncode 1 18 19 0.8\n"
        second = "code 0 13 13 0.4\ncode 1 18 18 0.6\n"
        self.path.write_text(first)
        base.write_text(first + second)
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            compare_scores(self.path, [base])
        self.assertIn("2 baseline passes", output.getvalue())
        self.assertIn("hits 1.50", output.getvalue())
        self.assertIn("from candidate 0.50", output.getvalue())
        for wrong in (second.splitlines()[0], second.replace("1 18", "1 21"),
                      second.replace("code", "chat"), second.replace("0.4", "nan")):
            base.write_text(first + wrong)
            with self.assertRaises(ValueError):
                compare_scores(self.path, [base])

    def test_profile_intervals_include_gaps_without_double_counting_overlap(self):
        # One prefill, four warm-ups and two measured rounds. The second
        # measured round closes the first, then has no closing timestamp.
        rows = [dict(Kernel_Name="embed_lookup", Start_Timestamp=i * 10**7,
                     End_Timestamp=i * 10**7 + 4 * 10**6) for i in range(7)]
        rows += [dict(Kernel_Name="background", Start_Timestamp=52_000_000,
                      End_Timestamp=58_000_000)]
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            trace(rows, 1, 2)
        self.assertIn("M8 n=1 launches=2.0 elapsed=10.000 kernel_sum=10.000 no_kernel=2.000",
                      output.getvalue())
        with self.assertRaises(ValueError):
            trace(rows, 1, 3)

    def test_adaptive_trace_uses_last_repeat_and_handles_overlap(self):
        def kernel(name, start, end, m=1):
            return dict(Kernel_Name=name, Start_Timestamp=start * 10**6, End_Timestamp=end * 10**6,
                        Grid_Size_X=m * 64, Workgroup_Size_X=64)

        rows = [kernel("k_argmax_p2", 0, 1), kernel("k_embed_lookup_plain", 1, 2),
                kernel("k_argmax_p2", 3, 4, 5), kernel("k_argmax_p2", 10, 11),
                kernel("k_embed_lookup_plain", 12, 13), kernel("k_topk16_stage2", 13, 15),
                kernel("k_embed_lookup_hc", 14, 18), kernel("k_argmax_p2", 18, 19, 3),
                kernel("recovery", 20, 22), kernel("k_embed_lookup_plain", 21, 22)]
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            draft_trace(rows[::-1])
        self.assertIn("Verification widths 3\nn=1 launches=5.00 elapsed=9.0000 draft=3.0000 "
                      "selector=2.0000 target=4.0000 after_target=1.0000 no_kernel=1.0000",
                      output.getvalue())
        for missing in (0, 4, 6, 7, 9):
            with self.assertRaises(ValueError):
                draft_trace(rows[:missing] + rows[missing+1:])

    def test_schedule_rejects_drift_and_counts_only_measured_work(self):
        rows = [dict(name=case, prompt=128, commits=2, rounds=1, m2_to_8=[1, 0, 0, 0, 0, 0, 0],
                     decode_s=1, prefill_s=1, draft_differences=0, target_differences=0,
                     major_faults=0) for _ in range(6) for case in CASES]
        rows[2 * len(CASES) + 1]["target_differences"] = 1
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            summarize(rows)
        self.assertIn("baseline 10 rounds 20 commits", output.getvalue())
        self.assertIn("target_differences=1", output.getvalue())
        with self.assertRaises(ValueError):
            summarize(rows[1:])
        for error in (dict(name="edit"), dict(m2_to_8=[0, 1, 0, 0, 0, 0, 0]),
                      dict(draft_differences=1), dict(decode_s=float("nan"))):
            with self.assertRaises(ValueError):
                summarize(rows[:7] + [dict(rows[7], **error)] + rows[8:])

    def test_temperature_preserves_prompts_and_overrides_even_greedy(self):
        args = SimpleNamespace(cases=["brief", "sample", "edit"], tokens=128, rows=32)
        default = list(requests_for(args, 0))
        self.assertEqual([r[3] for r in default], [0, 0.6, 0])
        for temperature in (0, 0.7):
            args.temperature = temperature
            self.assertEqual(list(requests_for(args, 0)),
                             [(*r[:3], temperature) for r in default])

    def test_profile_counter_pairing(self):
        rows = [dict(Kernel_Name="copy(float*)", Agent_Id="0", Dispatch_Id="1",
                     Start_Timestamp=0, End_Timestamp=32, Counter_Value=100,
                     Counter_Name=f"GCEA_{rw}DRAM_SIZE_REQ_sum") for rw in "RW"]
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            counters(rows)
        self.assertIn("200.0 GB/s", output.getvalue())
        for r in rows:
            r.update(Kernel_Name="k_moe_gate_up_grouped_dp4a<13>()", Counter_Value=156250000)
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            counters(rows, 6)
        self.assertIn("1.000 GB per step", output.getvalue())
        rows[1]["Dispatch_Id"] = "2"
        with self.assertRaises(ValueError):
            counters(rows)

    def test_profile_prefill_groups(self):
        names = ["k_strix_expert_projection<13, false, false>",
                 "k_strix_expert_projection<13, true, false>",
                 "k_strix_expert_projection<14, false, true>",
                 "k_strix_gemm_f16", "k_hip_wmma_dense_f16_64x64",
                 "k_hip_moe_wmma_proj<13, true>", "k_hip_moe_wmma_dn<14>",
                 "k_hip_wmma_dense_bf16", "k_q6k_direct_xsum_tpl<8>"]
        rows = [dict(Kernel_Name=k, Agent_Id="0", Dispatch_Id=i, Start_Timestamp=0,
                     End_Timestamp=10, Counter_Value=1_000_000 if rw == "R" else 250_000,
                     Counter_Name=f"GCEA_{rw}DRAM_SIZE_REQ_sum")
                for i, k in enumerate(names) for rw in "RW"]
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            counters(rows)
        self.assertIn("Prefill gate/up read=0.096 GB write=0.024 GB total=0.120 GB n=3", output.getvalue())
        self.assertIn("Prefill down read=0.064 GB write=0.016 GB total=0.080 GB n=2", output.getvalue())
        self.assertIn("Prefill dense FP16 read=0.064 GB write=0.016 GB total=0.080 GB n=2", output.getvalue())

    def test_profile_utilization(self):
        rows = []
        for i, duration, mem, lds in [(0, 1, 60, 10), (1, 3, 80, 50)]:
            for key, val in [("MemUnitBusy", mem), ("LDSBankConflict", lds)]:
                rows.append(dict(Kernel_Name="k_q6k_direct_xsum_tpl<8>()", Agent_Id="0",
                                 Dispatch_Id=i, Start_Timestamp=0, End_Timestamp=duration,
                                 Counter_Name=key, Counter_Value=val))
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            utilization(rows)
        self.assertIn("75.00%  40.00%  n=    2  Selected projections", out.getvalue())
        for invalid in (rows[:-1], rows + rows[:1], rows[:-1] + [dict(rows[-1], Counter_Value="nan")],
                        rows[:2] + [dict(r, Agent_Id="1") for r in rows[2:]]):
            with self.assertRaises(ValueError):
                utilization(invalid)

    def test_stream_events(self):
        def events(*items):
            lines = [b"data: " + json.dumps(t).encode() + b"\n" for t in items]
            return [*lines, b"data: [DONE]\n"]

        def part(delta):
            return dict(choices=[dict(finish_reason=None, delta=delta)])

        end = dict(choices=[dict(finish_reason="length", delta={})], timings=dict(prompt_ms=12))
        usage = dict(choices=[], usage=dict(completion_tokens=4))
        stream = events(part(dict(role="assistant")), part(dict(reasoning_content="think")),
                        part(dict(content="été")), part(dict(content="!")), end, usage)
        with patch("time.perf_counter", side_effect=[0, 0.015, 0.04, 0.075, 0.08, 0.09, 0.1]):
            response, latency = stream_reply(stream, True, 0)
        self.assertEqual(response["choices"][0]["message"],
                         dict(role="assistant", content="été!", reasoning_content="think"))
        self.assertEqual(latency, dict(first_ms=15, first_visible_ms=40, events=3,
                                       gap_p95_ms=35, max_gap_ms=35))
        for malformed in (stream[:-1], stream[:-3] + stream[-1:], events(end, usage),
                          events(part(dict(tool_calls=[])), end, usage)):
            with self.assertRaises(ValueError):
                stream_reply(malformed, True, 0)

    def test_stream_single_output(self):
        parts = [dict(choices=[dict(finish_reason=None, text="hi")]),
                 dict(choices=[dict(finish_reason="stop", text="")], timings={}),
                 dict(choices=[], usage={})]
        rows = [b"data: " + json.dumps(p).encode() for p in parts] + [b"data: [DONE]"]
        response, t = stream_reply(rows, False, 0)
        self.assertEqual(response["choices"][0], dict(finish_reason="stop", text="hi"))
        self.assertEqual(t["events"], 1)
        self.assertEqual(t["gap_p95_ms"], 0)

    def test_stream_mismatch(self):
        metrics = dict(stream=True, events=1, first_ms=40, first_visible_ms=None,
                       gap_p95_ms=0, max_gap_ms=0)
        with self.assertRaises(ValueError):
            for r in self.rows[:2]:
                r.update(metrics)
            self.read()
        for r in self.rows[2:]:
            r.update(metrics)
        self.read()
        self.rows[2]["first_visible_ms"] = 10
        with self.assertRaisesRegex(ValueError, "invalid streaming"):
            self.read()

    def test_resident_memory(self):
        fields = "Name: test\nVmRSS: 1234 kB\nRssAnon: 420 kB\nVmHWM: 4000 kB\n"
        self.assertEqual(process_memory(fields), dict(rss_kib=1234, anon_kib=420, peak_rss_kib=4000))
        with self.assertRaises(ValueError):
            process_memory("VmRSS: 19 GB")

    def test_cache_measurements(self):
        for rec in self.rows:
            rec.update(cache_mb=1024, cache_used_mib=1.5, cache_entries=2, anon_kib=400)
        self.read()
        self.rows[0]["cache_used_mib"] = 1025
        with self.assertRaisesRegex(ValueError, "cache budget"):
            self.read()
        self.rows[0].update(cache_used_mib=0, anon_kib=-1)
        with self.assertRaisesRegex(ValueError, "anon_kib"):
            self.read()

    def test_multiple_candidate_passes(self):
        self.path.write_text("test 0 10 12 1.0\n" * 2)
        with self.assertRaisesRegex(ValueError, "repeated position"):
            compare_scores(self.path, [self.path])

    def test_reverse_order_and_output_drift(self):
        self.rows[1]["sha256"] = "other"
        a, b = self.read()[1]
        self.assertEqual(a["binary"], "base")
        self.assertFalse(matches(a, b))
        self.assertEqual(rates([b]), (50, 4, 100, 200, 75, 0.4))

    def test_verified_eos_and_histogram_capacity(self):
        self.rows[1].update(finish="stop", output=8, commits=8)
        self.read()
        self.rows[1]["finish"] = "length"
        with self.assertRaisesRegex(ValueError, "DFlash counters"):
            self.read()
        self.rows[1].update(output=9, m2_to_8=[2, 0, 0, 0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "DFlash counters"):
            self.read()

    def test_cold_and_ordinary_must_not_be_paired(self):
        for row in self.rows[:2]:
            row.update(cold_reflink=True)
        with self.assertRaisesRegex(ValueError, "cold_reflink"):
            self.read()

    def test_pooled_runs_need_the_same_requests(self):
        self.read()
        other = self.path.with_name("second.jsonl")
        for row in self.rows:
            if row["case"] != "warmup":
                row["request"] = "different workload"
        other.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        with patch("sys.argv", ["compare_strix.py", str(self.path), str(other)]):
            with self.assertRaisesRegex(ValueError, "pool different prompts"):
                compare()

    def test_stale_build(self):
        for row in self.rows:
            row["build"] = "same"
        with self.assertRaisesRegex(ValueError, "identical executable"):
            self.read()

    def test_missing_both_requests(self):
        self.rows = self.rows[::2]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.read()

    def test_metrics_input(self):
        self.rows[0]["reply"] = "file with replies"
        with self.assertRaisesRegex(ValueError, "saved replies"):
            self.read()
        del self.rows[0]["reply"]
        self.rows[0]["prefill"] = 99
        with self.assertRaisesRegex(ValueError, "prefill rate"):
            self.read()
        del self.rows[0]["prefill"]
        with self.assertRaisesRegex(ValueError, "timings"):
            self.read()

    def test_mismatch(self):
        for key, value in (("request", "wrong"), ("runtime", ["other"]), ("batch", 128),
                           ("kv", "f16"), ("cached", 8), ("temp", 0.8), ("flags", {"tuned": "1"}),
                           ("decode", 0), ("rounds", 5), ("accept", 2), ("wall_s", float("nan"))):
            with self.subTest(key=key):
                old = self.rows[1][key]
                self.rows[1][key] = value
                with self.assertRaises(ValueError):
                    self.read()
                self.rows[1][key] = old

    def test_priming_requires_standalone_ple(self):
        with self.assertRaisesRegex(ValueError, "two-shard"):
            prime_ple(self.path)
        first = self.path.with_name("weights-00001-of-00002.gguf")
        second = first.with_name("weights-00002-of-00002.gguf")
        second.write_bytes(b"GGUF" + bytes(32))
        with self.assertRaisesRegex(ValueError, "single PLE"):
            prime_ple(first)
        second.write_bytes(b"GGUF" + bytes(4) + (1).to_bytes(8, "little") +
                           b"per_layer_token_embd.weight" + bytes(8192))
        with prime_ple(first) as pages:
            self.assertEqual(pages[:4], b"GGUF")
            with self.assertRaises(TypeError):
                pages[0] = 0

    def test_boundary(self):
        args = SimpleNamespace(cases=["boundary"], tokens=10, ctx=2048)
        for rep in range(10):
            [(name, request, limit, temp)] = list(requests_for(args, rep))
            self.assertEqual((name, limit, temp), ("boundary", rep + 1, 0))
            self.assertEqual(request["prompt"], " A" * (args.ctx - limit))

    def test_cold_and_cached_workloads(self):
        args = SimpleNamespace(cases=["long"], rows=16, cache_mb=1024, tokens=64)
        cases = list(requests_for(args, 1))
        self.assertEqual([r[0] for r in cases], ["long", "extend", "switch", "restore"])
        self.assertIn("JUNIPER-4176", cases[0][1]["prompt"])
        self.assertTrue(cases[1][1]["prompt"].startswith(cases[0][1]["prompt"]))
        self.assertEqual(cases[0][1], cases[3][1])
        self.assertNotEqual(cases[0][1], next(requests_for(args, 2))[1])

    def test_cached_branch(self):
        args = SimpleNamespace(cases=["long", "resume", "branch"], rows=16, cache_mb=1024, tokens=64)
        cases = list(requests_for(args, 1))
        self.assertEqual([r[0] for r in cases], ["long", "extend", "switch", "restore", "resume", "branch"])
        self.assertEqual(cases[1][1:], cases[4][1:])
        self.assertTrue(cases[5][1]["prompt"].startswith(cases[0][1]["prompt"]))
        self.assertNotEqual(cases[5][1], cases[1][1])

    def test_renames(self):
        for name, (old, new, _) in RENAMES.items():
            source = rename_input(name)
            self.assertEqual(source.count(old), 22)
            target = source.replace(old, new)
            self.assertFalse(quality(name, source)["whole_edit"])
            self.assertFalse(quality(name, source.replace(old, new, 21))["whole_edit"])
            checked = quality(name, "```\n" + target + "\n```")
            self.assertTrue(checked["whole_edit"])
            self.assertEqual(checked["exact_lines"], 22)

    def test_long_dispatch_lookup(self):
        args = SimpleNamespace(cases=["lookup", "go", "go_brief"], rows=20, tokens=128)
        lookup, original, short = list(requests_for(args, 0))
        text = lookup[1]["messages"][0]["content"]
        self.assertLess(text.index("CLOVER-8674"), text.index("WILLOW-3192"))
        self.assertLess(text.index("WILLOW-3192"), text.index("CYPRESS-5601"))
        self.assertNotEqual(lookup[1], next(requests_for(args, 1))[1])
        self.assertEqual(short[1]["messages"], original[1]["messages"])
        for row in lookup, short:
            self.assertFalse(row[1]["chat_template_kwargs"]["enable_thinking"])
        expected = "CYPRESS-5601 CLOVER-8674 WILLOW-3192"
        self.assertTrue(quality("lookup", {"content": expected})["ordered_codes"])
        reversed_codes = quality("lookup", " ".join(reversed(expected.split())))
        self.assertFalse(reversed_codes["ordered_codes"])
        self.assertEqual(reversed_codes["retrieved"], 3)
        self.assertEqual(quality("lookup", "CLOVER-8674 CLOVER-8674")["retrieved"], 1)

    def test_complete_edit_with_extra_text(self):
        expected = "    x\n    y"
        self.assertEqual(edit_format(expected, expected + "\n"), "plain")
        self.assertEqual(edit_format(expected, {"content": "```py\n" + expected + "\n```"}), "fenced")
        self.assertEqual(edit_format(expected, expected + "\n    x"), "extra")
        self.assertEqual(edit_format(expected, expected.lstrip()), "incomplete")

    def test_verify_private_replies(self):
        reply = {"content": "a", "reasoning": "b"}
        row = dict(case="code", rep=0, run=1)
        record = dict(row, sha256=digest(reply), **quality("code", reply))
        self.path.write_text(json.dumps(record) + "\n")
        path = self.path.with_name("result-replies.jsonl")
        item = json.dumps(dict(row, reply=reply)) + "\n"
        path.write_text(item)
        self.assertEqual(check_replies(self.path), {})
        for text in ("", item * 2, item.replace('"b"', '"c"')):
            path.write_text(text)
            with self.assertRaises(ValueError):
                check_replies(self.path)
        path.write_text(item)
        self.path.write_text(json.dumps(dict(record, nonempty=False)) + "\n")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            check_replies(self.path)

    def test_direct_replies(self):
        args = SimpleNamespace(cases=["chat", "brief", "invoice", "fix"], tokens=64)
        chat, brief, invoice, fix = list(requests_for(args, 0))
        self.assertEqual(chat[1]["messages"], brief[1]["messages"])
        for row in brief, invoice, fix:
            self.assertFalse(row[1]["chat_template_kwargs"]["enable_thinking"])
        self.assertTrue(quality("invoice", '{"total_cents":1125,"paid":["B2","C3"]}')["invoice_ok"])
        self.assertFalse(quality("invoice", "invalid")["invoice_ok"])
        self.assertTrue(quality("fix", "for i in range(len(values) - 1, -1, -1):")["repair_ok"])
        self.assertFalse(quality("fix", "for i in range(len(values) - 1, 0, -1):")["repair_ok"])

    def test_manifest_patch(self):
        before = manifest()
        target = before.replace('command = "make aggregate"\ntimeout_sec = 120',
                                'command = "make aggregate"\ntimeout_sec = 360')
        self.assertFalse(quality("patch", before)["patch_ok"])
        self.assertFalse(quality("patch", target.replace("120", "360"))["patch_ok"])
        self.assertTrue(quality("patch", target)["patch_ok"])

    def test_task_checks(self):
        changed = "\n".join(f"struct Tile{i} {{ int size; string colour; float weight; }};"
                            for i in range(24))
        self.assertTrue(quality("revision", changed)["whole_edit"])
        wrong = quality("revision", changed.replace("colour", "color", 1))
        self.assertFalse(wrong["whole_edit"])
        self.assertEqual(wrong["exact_lines"], 23)
        self.assertTrue(quality("restore", "JUNIPER-4176")["recall"])
        self.assertFalse(quality("chat", {"content": ""})["nonempty"])
        self.assertTrue(quality("chat", {"content": "oops\ufffd"})["invalid_utf8"])
        self.assertGreater(quality("code", "some text " * 40)["repeated_8grams"], 0.9)

    def test_all_pools_measured_tokens_only(self):
        for r in self.rows:
            r["cases"] = ["code", "chat"]
            if r["rep"] == -1:
                r["decode"] = 1000
        for r in self.rows[1::2]:
            self.rows.append(dict(r, case="chat", request="chat", decode=25))
        self.read()
        with patch("sys.argv", ["compare_strix.py", str(self.path)]):
            with patch("sys.stdout", new_callable=io.StringIO) as text:
                compare()
        pooled = next(s for s in text.getvalue().splitlines() if s.startswith("q5 all "))
        self.assertEqual(pooled.split("|")[0].split(), ["q5", "all", "2", "2"])
        self.assertEqual(pooled.split("|")[1].split()[1], "33.33")

    def test_pooled_time_excludes_first_tokens(self):
        row = self.rows[1]
        slower = dict(row, decode=25, output=5, commits=4, rounds=1, m2_to_8=[0, 0, 0, 1, 0, 0, 0])
        self.assertAlmostEqual(rates([row, slower])[0], 12 / (8 / 50 + 4 / 25))


if __name__ == "__main__":
    unittest.main()

"""CPU checks for the DFlash experiment utilities. Run with python3 scripts/test_dflash.py."""
import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import compare_quality

from compare_dflash import overview, select_pairs, stats, tail, validate
from bench_dflash import check_branches

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "conversion tests need NumPy")
class Converter(unittest.TestCase):
    def test_zero_block_and_signed_halfway_cases(self):
        from convert_dflash import q8_0
        x = np.zeros(64, dtype="<f4")
        x[:5] = [127., -127., 0.5, -0.5, 0.]
        data = q8_0(x)
        self.assertEqual(data[:2], b"\0<")
        self.assertEqual(list(np.frombuffer(data[2:7], dtype="i1")), [127, -127, 1, -1, 0])
        self.assertEqual(data[34:], bytes(34))

    def test_incompatible_config(self):
        from convert_dflash import CONFIG, DRAFT, validate_config
        cfg = dict(CONFIG, dflash_config=dict(DRAFT), rope_theta=10000000)
        validate_config(cfg)
        cfg["dflash_config"]["block_size"] = 16
        with self.assertRaisesRegex(ValueError, "block_size"):
            validate_config(cfg)


class ReferenceComparison(unittest.TestCase):
    def test_reference_weights_and_pairing(self):
        r = {0: (1, 0, 1., 1, 0.), 7: (9, 8, 2., 8, 0.)}
        self.assertEqual(compare_quality.stats(r.values()), (80., 0.3, 1.))
        with redirect_stdout(StringIO()) as out:
            compare_quality.compare(r, dict(reversed(list(r.items()))), samples=50)
        self.assertIn("2 conversations, 10 top-1 and KL rows, 9 perplexity rows", out.getvalue())
        self.assertEqual(out.getvalue().count("[+0.000000, +0.000000]"), 3)
        for changed in ({0: r[0]}, {**r, 7: (9, 8, 2., 9, 0.)}, {**r, 7: (8, 8, 2., 8, 0.)}):
            self.assertRaises(ValueError, compare_quality.compare, r, changed)

    def test_rejects_invalid_records(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample"
            good = "QUALITY 0 2 1 1 2 -1\n"
            path.write_text("unrelated log entry\n" + good)
            self.assertEqual(compare_quality.load(path), {0: (2, 1, 1., 2, -1.)})
            for bad in ("", good * 2, "QUALITY 1 3 1 nan 1 2", "QUALITY 0 3 1 1 0 0"):
                path.write_text(bad)
                self.assertRaises(ValueError, compare_quality.load, path)


class Measurements(unittest.TestCase):
    def setUp(self):
        self.first = dict(prompt=24, rounds=1, output=3, commits=2, decode=10, repeat_8gram=0)
        self.second = dict(prompt=42, rounds=2, output=9, commits=8, decode=20, repeat_8gram=0)
        self.run = {("main", "code", 0, 1): self.first, ("chat", "debug", 0.7, 1): self.second}

    def test_totals_and_request_percentiles_use_different_weights(self):
        rows = [self.first, self.second]
        y, speed = stats(rows)
        self.assertAlmostEqual(y, 10 / 3)
        self.assertAlmostEqual(speed, 10 / 0.6)
        self.assertEqual(tail(rows), (2.2, 3, 11, 15))
        self.assertEqual(tail([self.first]), (2, 2, 10, 10))

    def test_matches_prompt_and_settings(self):
        key = next(iter(self.run))
        self.assertRaises(ValueError, validate, self.run, {key: self.first})
        for field in ("prompt_hash", "max_tokens", "presence", "top_k", "top_p", "prompt"):
            a = {key: {**self.first, field: 1}}
            b = {key: {**self.first, field: 2}}
            self.assertRaisesRegex(ValueError, field, validate, a, b)

    def test_filters_pairs_symmetrically_and_checks_inputs_first(self):
        first, second = self.run
        variant = {first: dict(self.first, repeat_8gram=.26), second: dict(self.second, repeat_8gram=.25)}
        for a, b in [(self.run, variant), (variant, self.run)]:
            left, right = select_pairs(a, b, .25)
            self.assertEqual(list(left), [second])
            self.assertEqual(left.keys(), right.keys())
        self.assertRaises(ValueError, select_pairs, self.run, variant, .2)
        self.assertRaises(ValueError, select_pairs, self.run, variant, float("nan"))
        variant[first]["prompt"] = 55
        self.assertRaisesRegex(ValueError, "prompt", select_pairs, self.run, variant, .25)

    def test_rejects_invalid_decode_rates(self):
        for rate in [0.0, -1.0, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                stats([dict(self.first, decode=rate)])

    def test_overview_with_only_chat(self):
        with redirect_stdout(StringIO()) as out:
            overview({"baseline": {("chat", "debug", 0.7, 1): self.second}})
        self.assertIn("baseline", out.getvalue())
        self.assertIn("4.00", out.getvalue())

    def test_raw_json_check(self):
        rows = [dict(id=i, city=f"city{i}", open=True) for i in range(1, 6)]
        self.assertTrue(check_branches(json.dumps(rows)))
        self.assertFalse(check_branches("```json\n" + json.dumps(rows) + "\n```"))
        self.assertFalse(check_branches(json.dumps(rows[1:])))
        rows[0]["open"] = 1
        self.assertFalse(check_branches(json.dumps(rows)))


if __name__ == "__main__":
    unittest.main()

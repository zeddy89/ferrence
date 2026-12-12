"""CPU checks for the DFlash experiment utilities. Run with python3 scripts/test_dflash.py."""
import unittest
import json
from contextlib import redirect_stdout
from io import StringIO

from compare_dflash import overview, stats, tail, validate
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

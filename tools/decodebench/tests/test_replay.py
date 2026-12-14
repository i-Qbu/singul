"""Trace files: durations, events, and CSV."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decodebench.errors import UsageError  # noqa: E402
from decodebench.metrics import percentile  # noqa: E402
from decodebench.replay import load_trace, prepare_trace  # noqa: E402


class ReplayTests(unittest.TestCase):
    def test_durations_with_ttft_and_warmup(self):
        obj = {
            "mode": "durations_ms",
            "ttft_ms": 250,
            "warmup_tokens": 1,
            "decode_ms": [20, 20, 20, 20],
        }
        prepared = prepare_trace(obj, warmup=1, window_s=1.0, step_s=0.01)
        self.assertAlmostEqual(prepared.ttft_ms, 250.0)
        self.assertEqual(prepared.warmup_tokens, 1)
        self.assertEqual(prepared.scored_tokens, 3)
        self.assertAlmostEqual(prepared.decode_tok_s, 50.0)

    def test_durations_without_prefill_start_at_zero(self):
        obj = {"decode_ms": [1000, 1000]}
        prepared = prepare_trace(obj, warmup=0, window_s=1.0, step_s=1.0)
        self.assertIsNone(prepared.ttft_ms)
        self.assertEqual(prepared.scored_tokens, 2)
        self.assertEqual([window.tokens for window in prepared.windows], [1, 1])
        self.assertAlmostEqual(prepared.decode_tok_s, 1.0)

    def test_events_and_csv_round_trip(self):
        events = {
            "events": [
                {"t_s": 0.0, "kind": "request"},
                {"t_s": 0.2, "kind": "token"},
                {"t_s": 0.3, "kind": "token"},
            ]
        }
        prepared = prepare_trace(events, warmup=0, window_s=1.0, step_s=0.01)
        self.assertAlmostEqual(prepared.ttft_ms, 200.0)
        self.assertEqual(prepared.scored_tokens, 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.csv"
            path.write_text(
                "t_s,kind\n0,request\n0.2,token\n0.3,token\n",
                encoding="utf-8",
            )
            loaded = load_trace(path)
            again = prepare_trace(loaded, warmup=0, window_s=1.0, step_s=0.01)
        self.assertEqual(again.scored_tokens, prepared.scored_tokens)
        self.assertAlmostEqual(again.ttft_ms, prepared.ttft_ms)

    def test_unsorted_events_fail(self):
        obj = {"events": [{"t_s": 1.0, "kind": "token"}, {"t_s": 0.5, "kind": "token"}]}
        with self.assertRaises(UsageError):
            prepare_trace(obj, warmup=0, window_s=1.0, step_s=0.01)

    def test_shipped_synthetic_trace_shows_a_slow_tail(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "synthetic_trace.json"
        obj = load_trace(path)
        prepared = prepare_trace(obj, warmup=obj["warmup_tokens"], window_s=1.0, step_s=0.01)
        rates = [window.tok_s for window in prepared.windows]
        self.assertAlmostEqual(percentile(rates, 5), 19.0)
        self.assertAlmostEqual(percentile(rates, 50), 50.0)
        self.assertLess(percentile(rates, 5), percentile(rates, 50))
        self.assertIn("Not a hardware measurement", obj["label"])
        summary = path.parent / "synthetic-out" / "summary.md"
        text = summary.read_text(encoding="utf-8")
        self.assertIn("Not a hardware measurement", text)
        self.assertIn("| 1 s window tok/s p05 (slow tail) | 19.00 |", text)
        self.assertIn("700.00 ms", text)

    def test_json_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.json"
            path.write_text(json.dumps({"decode_ms": [10, 10], "label": "synthetic"}), encoding="utf-8")
            obj = load_trace(path)
        self.assertEqual(obj["label"], "synthetic")


if __name__ == "__main__":
    unittest.main()

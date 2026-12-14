"""Headline reduction across repeats."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decodebench.report import headline_from_runs, render_markdown  # noqa: E402


def _run(index: int, p05: float, p50: float, scored: int) -> dict:
    return {
        "index": index,
        "ttft_ms": 100.0,
        "scored_tokens": scored,
        "decode_tok_s": p50,
        "itl_ms": {"p50": 20.0, "p95": 30.0, "mean": 22.0},
        "windows": {
            "count": 10,
            "min_tok_s": p05,
            "max_tok_s": p50,
            "mean_tok_s": p50,
            "p05_tok_s": p05,
            "p50_tok_s": p50,
            "p95_tok_s": p50,
            "tail_gap_tok_s": p50 - p05,
            "histogram": [],
        },
        "notes": [],
        "gpu": None,
    }


class HeadlineTests(unittest.TestCase):
    def test_median_of_slow_tail(self):
        runs = [_run(1, 8, 50, 100), _run(2, 10, 50, 100), _run(3, 12, 48, 100)]
        head = headline_from_runs(runs)
        self.assertEqual(head["window_p05_tok_s"], 10)
        self.assertEqual(head["repeats"], 3)
        self.assertEqual(head["scored_tokens"], 100)
        text = render_markdown(
            {
                "version": "0.1.0",
                "label": None,
                "params": {"window_s": 1, "step_s": 0.01, "warmup_tokens": 0},
                "headline": head,
                "runs": runs,
                "prompt": None,
                "prompt_chars": None,
                "source": "replay",
                "model": None,
                "endpoint": None,
                "python": "3.12.3",
                "os": {"system": "Linux", "release": "test", "machine": "x86_64"},
                "created_utc": "2026-01-01T00:00:00Z",
                "notes": [],
            }
        )
        self.assertIn("10.00", text)
        self.assertIn("median", text)


if __name__ == "__main__":
    unittest.main()

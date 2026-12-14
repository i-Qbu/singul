"""Windowed tok/s and percentile definitions, with no GPU and no network."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decodebench.metrics import (  # noqa: E402
    histogram,
    percentile,
    prepare_from_boundary,
    prepare_from_request,
    rolling_windows,
)


def _naive(boundary, scored, window, step):
    rates = []
    start = boundary
    t_end = scored[-1]
    while start + window <= t_end:
        end = start + window
        count = sum(1 for stamp in scored if start < stamp <= end)
        rates.append(count / (window / 1_000_000_000))
        start += step
    return rates


class PercentileTests(unittest.TestCase):
    def test_type7_matches_known_values(self):
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(percentile([1, 2, 3, 4], 0), 1)
        self.assertEqual(percentile([1, 2, 3, 4], 100), 4)
        self.assertAlmostEqual(percentile([0, 2, 10], 5), 0.2)
        self.assertAlmostEqual(percentile([0, 2, 10], 50), 2.0)
        self.assertAlmostEqual(percentile([0, 2, 10], 95), 9.2)
        self.assertEqual(percentile([7], 5), 7)
        self.assertEqual(percentile([7], 95), 7)

    def test_empty_and_range(self):
        with self.assertRaises(ValueError):
            percentile([], 50)
        with self.assertRaises(ValueError):
            percentile([1], -1)
        with self.assertRaises(ValueError):
            percentile([1], 101)


class WindowTests(unittest.TestCase):
    def test_stall_is_hand_counted(self):
        # 1 s windows, 1 s step. Two early tokens, an empty second, then 10 tokens.
        scored = [100_000_000, 200_000_000]
        scored += [2_100_000_000 + i * 100_000_000 for i in range(10)]
        windows = rolling_windows(0, scored, 1_000_000_000, 1_000_000_000)
        self.assertEqual([item.tokens for item in windows], [2, 0, 10])
        rates = [item.tok_s for item in windows]
        self.assertEqual(rates, [2.0, 0.0, 10.0])
        self.assertAlmostEqual(percentile(rates, 5), 0.2)
        self.assertAlmostEqual(percentile(rates, 50), 2.0)
        self.assertAlmostEqual(percentile(rates, 95), 9.2)
        self.assertLess(percentile(rates, 5), percentile(rates, 50))

    def test_steady_100ms_is_10_per_window(self):
        scored = [100_000_000 * i for i in range(1, 21)]  # 0.1 s .. 2.0 s
        windows = rolling_windows(0, scored, 1_000_000_000, 500_000_000)
        self.assertGreaterEqual(len(windows), 2)
        self.assertTrue(all(item.tokens == 10 for item in windows))
        self.assertTrue(all(item.tok_s == 10 for item in windows))

    def test_partial_tail_is_dropped(self):
        scored = [100_000_000 * i for i in range(1, 13)]  # through 1.2 s
        windows = rolling_windows(0, scored, 1_000_000_000, 1_000_000_000)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].tokens, 10)
        prepared = prepare_from_boundary(0, scored, None, 0, 1.0, 1.0)
        self.assertAlmostEqual(prepared.decode_tok_s, 10.0)
        self.assertEqual(len(prepared.windows), 1)

    def test_edges_are_left_exclusive_and_right_inclusive(self):
        scored = [0, 1_000_000_000, 2_000_000_000]
        windows = rolling_windows(0, scored, 1_000_000_000, 1_000_000_000)
        self.assertEqual([item.tokens for item in windows], [1, 1])

    def test_two_pointer_matches_naive_scan(self):
        gaps = [50_000_000] * 30 + [400_000_000] + [50_000_000] * 40
        scored = []
        cursor = 0
        for gap in gaps:
            cursor += gap
            scored.append(cursor)
        window = 1_000_000_000
        step = 10_000_000
        got = rolling_windows(0, scored, window, step)
        naive = _naive(0, scored, window, step)
        self.assertEqual([item.tok_s for item in got], naive)
        self.assertGreater(len(got), 10)
        rates = [item.tok_s for item in got]
        self.assertLess(percentile(rates, 5), percentile(rates, 50))

    def test_rejects_short_step_and_backwards_time(self):
        with self.assertRaises(ValueError):
            rolling_windows(0, [2_000_000_000], 1_000_000_000, 500_000)
        with self.assertRaises(ValueError):
            rolling_windows(0, [2_000_000_000], 1_000_000_000, 2_000_000_000)
        with self.assertRaises(ValueError):
            rolling_windows(0, [200, 100], 1_000_000_000, 1_000_000_000)


class PrepareTests(unittest.TestCase):
    def test_warmup_moves_the_boundary(self):
        # Prefill at 250 ms, five decode tokens every 20 ms, drop the first two.
        tokens = [250_000_000, 270_000_000, 290_000_000, 310_000_000, 330_000_000, 350_000_000]
        prepared = prepare_from_request(tokens, None, 2, 1.0, 0.01)
        self.assertEqual(prepared.prefill_tokens, 1)
        self.assertEqual(prepared.warmup_tokens, 2)
        self.assertEqual(prepared.scored_tokens, 3)
        self.assertEqual(prepared.boundary_ns, 290_000_000)
        self.assertEqual(prepared.scored_ns, (310_000_000, 330_000_000, 350_000_000))
        self.assertEqual(prepared.itl_ns, (20_000_000, 20_000_000, 20_000_000))
        self.assertAlmostEqual(prepared.decode_tok_s, 50.0)
        self.assertAlmostEqual(prepared.ttft_ms, 250.0)
        self.assertEqual(prepared.windows, ())
        self.assertTrue(any("No full window" in note for note in prepared.notes))

    def test_first_chunk_is_not_decode(self):
        prepared = prepare_from_request([100_000_000], None, 0, 1.0, 0.01)
        self.assertEqual(prepared.scored_tokens, 0)
        self.assertAlmostEqual(prepared.ttft_ms, 100.0)
        self.assertIsNone(prepared.decode_tok_s)

    def test_histogram_of_a_constant_rate(self):
        bins = histogram([5.0, 5.0, 5.0])
        self.assertEqual(bins, [{"lo": 5.0, "hi": 5.0, "count": 3}])


if __name__ == "__main__":
    unittest.main()

# decodebench 0.1.0

> Synthetic example. Not a hardware measurement.

Single-stream decode. Rolling windows of 1 s, step 0.01 s. **p05 is the slow tail** of window tok/s (Hyndman–Fan type 7).

## Result

| Metric | Value |
|---|---:|
| 1 s window tok/s p05 (slow tail) | 19.00 |
| 1 s window tok/s p50 | 50.00 |
| 1 s window tok/s p95 | 50.00 |
| 1 s window tok/s min / mean / max | 16.00 / 46.10 / 50.00 |
| Tail gap (p50 - p05) tok/s | 31.00 |
| Overall decode tok/s | 46.49 |
| Inter-token latency p50 / p95 | 20.00 / 20.00 ms |
| Inter-token latency min / mean / max | 20.00 / 21.51 / 700.00 ms |
| Time to first token | 250.00 ms |
| Scored decode tokens | 451 |
| Full windows | 871 |

## Window histogram

```text
   16.00 -    20.25  ##                                50
   20.25 -    24.50  #                                 16
   24.50 -    28.75  #                                 16
   28.75 -    33.00  #                                 16
   33.00 -    37.25  #                                 20
   37.25 -    41.50  #                                 16
   41.50 -    45.75  #                                 16
   45.75 -    50.00  ################################  721
```

## GPU

GPU telemetry was not collected.

## Method

- A scored token at time t is inside a window when `start < t <= start + window`.
- The first window starts at the boundary: the end of warmup, or the first streamed chunk when warmup is 0. That first chunk is time-to-first-token and is not a decode sample.
- Later windows start every step. A window is kept only when it ends at or before the last scored token, so partial windows are dropped and every rate uses the full window length.
- One SSE event that contains new text counts as one token. Inter-token latency is the gap between scored completions, including the gap from the boundary.
- Percentiles are Hyndman–Fan type 7 (NumPy's default percentile).

## Environment

- Source: replay
- Model: example
- Endpoint: (not set)
- Window: 1 s, step 0.01 s, warmup tokens: 8
- Python: 3.12.3
- OS: Linux 6.12.115+ x86_64
- Created (UTC): 2026-12-14T09:03:21Z

## Notes

- none

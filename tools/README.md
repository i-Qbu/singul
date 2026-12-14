# Tools

Small, dependency-light tools used to compare two runs of the same model on identical inputs (teacher forcing). Comments are in Japanese.

| Tool | Input | Output |
|---|---|---|
| `kl_raw.cpp` | Two raw files of full-vocabulary logits (headerless float32, one row of 129,280 values per position) | One JSON line: number of rows, KL(baseline‖candidate) mean / median / max, top-1 agreement count, Σmin(p,q) mean / median, counts of baseline top-1 within candidate top-2/3/5. Optional per-row TSV. |
| `kl_agg.py` | Two `KQLOG001` files (header `KQLOG001`, vocab size, then per record `case, pos, seg, next_token` + float32 logits) | KL, top-1 agreement, NLL difference, Σmin, rank coverage, run lengths of Σmin ≥ 0.999, grouped by segment and by baseline top-1 probability band, with case-level bootstrap 95% intervals (10,000 resamples, seed 0). Requires NumPy. |

Build: `g++ -O2 -std=c++17 -o kl_raw kl_raw.cpp`

Both compute log-softmax in float64 and break top-1 ties by the smaller token ID.

## decodebench

[`decodebench/`](decodebench/) is a standalone single-stream decode benchmark. It talks to an OpenAI-compatible streaming server (or replays a timestamp trace), reports 1-second-window tok/s percentiles (p05 is the slow tail), and optionally samples nvidia-smi power, temperature, clocks, and VRAM. It does not import the rest of this repository. See [decodebench/README.md](decodebench/README.md).

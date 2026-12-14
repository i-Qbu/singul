# decodebench

Measure **single-stream** LLM decode (one conversation, batch 1) against an OpenAI-compatible server, or from a timestamp trace you already recorded. The summary is meant to be pasted into an issue or a README.

The number to compare is **1-second-window tok/s p05**, the slow tail. A mean hides a stall. A 1-second window stepped every 10 ms does not. That is the same window, step, and slow-side 5% used in this repository's public notes ([findings, 2026-12-14](../../docs/research/findings-2026-12-14.md)). The Python package does not import the rest of the repository, so this directory can be copied out and published on its own.

It is aimed at people running local servers on older NVIDIA datacenter GPUs (Tesla P40, P100, and similar cards): clocks, power, and one slow second matter more there than a single average.

Python 3.9 or newer. The standard library only. No GPU is required to replay a trace or to run the tests.

## Install

From this directory:

```bash
cd tools/decodebench
python3 -m decodebench --help
```

Optional, if you want a `decodebench` command on `PATH`:

```bash
python3 -m pip install -e tools/decodebench
```

## Measure a local server

Start a server that streams tokens. On Pascal (compute capability 6.1, which includes the Tesla P40) the practical choice is [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`. The binary name depends on that build. Bind it to localhost and pick a context that fits in VRAM:

```bash
llama-server -m MODEL.gguf -ngl 99 --host 127.0.0.1 --port 8080 -c 2048
```

Then, from `tools/decodebench`:

```bash
python3 -m decodebench run \
  --base-url http://127.0.0.1:8080/v1 \
  --model local \
  --prompt-file prompt.txt \
  --max-tokens 256 \
  --warmup-tokens 16 \
  --temperature 0 \
  --out results/run1
```

Open `results/run1/summary.md`. If it says no full window fit, the scored decode was shorter than `--window` (default 1 second). Raise `--max-tokens` until generation lasts longer than one window after warmup.

`--api chat` (the default) calls `/v1/chat/completions`. `--api completions` calls `/v1/completions`. `--api native` calls llama.cpp's `/completion` on the server root (a `/v1` suffix on `--base-url` is stripped). `--system` is sent only with `--api chat`.

A repeatable comparison uses temperature 0. Three runs, summarized by the median of each run's own p05:

```bash
python3 -m decodebench run \
  --base-url http://127.0.0.1:8080/v1 \
  --model local \
  --prompt-file prompt.txt \
  --max-tokens 256 \
  --warmup-tokens 16 \
  --temperature 0 \
  --repeats 3 \
  --pause 2 \
  --out results/repeat
```

llama.cpp can reuse a prompt cache and make the second run look faster. To ask for a cold prompt, pass `--extra-json '{"cache_prompt": false}'`. If the server answers HTTP 400, it does not know that field; drop the flag. `--usage` asks for `stream_options.include_usage`, which some older servers also reject.

Other jobs on the box move p05. Read it together with the GPU table: if the SM clock falls during the run, the summary says so.

### API keys

The key is read from `--api-key` or the `DECODEBENCH_API_KEY` environment variable. It is sent as a bearer token and is not written to the summary, JSON, or CSV. `OPENAI_API_KEY` is ignored on purpose, so a cloud key is not attached to a local server by accident. Prefer the environment variable over `--api-key` when the shell records history.

Userinfo and query strings on `--base-url` are stripped before the URL is stored.

## Replay a trace

If you already time tokens inside your own runner, write a small JSON file and reuse the same window math. No server and no GPU:

```bash
python3 -m decodebench replay examples/synthetic_trace.json --out /tmp/decodebench-example
```

Duration trace, with time-to-first-token. `decode_ms` values are the gaps after that first chunk. `warmup_tokens` drops that many decode gaps before scoring:

```json
{
  "mode": "durations_ms",
  "ttft_ms": 250,
  "warmup_tokens": 8,
  "decode_ms": [20.0, 20.0, 700.0, 20.0]
}
```

Duration trace with no prefill sample. Time 0 is the boundary, and every entry is a decode gap (use this for a core-time series from your own timer):

```json
{"mode": "durations_ms", "decode_ms": [12.5, 13.1, 40.0]}
```

Event trace. With a `request` event, the first `token` is time-to-first-token. Without one, the first token only opens the measured region and is not scored. CSV uses the header `t_s,kind`.

```json
{"events": [{"t_s": 0, "kind": "request"}, {"t_s": 0.25, "kind": "token"}, {"t_s": 0.27, "kind": "token"}]}
```

```csv
t_s,kind
0,request
0.25,token
0.27,token
```

## Output

| File | Contents |
|---|---|
| `summary.md` | Shareable report. p05 is the first row. |
| `results.json` | The same figures, plus per-run detail when you repeat. |
| `tokens.csv` | Each chunk: phase (`prefill`, `warmup`, `scored`), time, gap, character count. |
| `windows.csv` | Every full window: start, end, tokens, tok/s. |
| `gpu.csv` | nvidia-smi samples. Header only when telemetry was skipped. |

`--no-save-prompt` keeps the prompt length and omits the text. The prompt is included by default so someone else can rerun the case. Generated text is never stored, only its length.

Exit codes: `0` scored decode was recorded, `2` bad arguments or trace, `3` the server failed, `4` nothing was scored (a summary is still written), `5` `--require-gpu` found no samples.

## How the slow tail is counted

1. The first streamed text chunk is time-to-first-token. It is not a decode sample.
2. The next `--warmup-tokens` chunks are generated and then excluded. The boundary is the last excluded chunk (the first chunk, when warmup is 0).
3. A scored completion at time `t` falls in a window when `start < t <= start + window`.
4. The first window starts at the boundary. The next starts one `--step` later (default 10 ms). The window length defaults to 1 second.
5. A window is kept only when it ends at or before the last scored token. Every rate uses the full window length. A partial last second is dropped.
6. Throughput is `tokens in the window / window seconds`. An empty window is 0 tok/s and pulls the tail down.
7. p05, p50, and p95 use Hyndman–Fan type 7, the same definition as NumPy's default `percentile`. **p05 is the slow tail of window tok/s.** p95 is the fast side. Inter-token latency is the opposite direction: its p95 is a slow token.

One SSE event that contains new text counts as one token. llama.cpp server and vLLM send one token per event, so the unit matches tokens there. If the server reports `completion_tokens` and it disagrees with the chunk count, the summary says so and the rates follow the chunks.

The same functions are importable for a harness you already have:

```python
from decodebench.metrics import percentile, prepare_from_boundary, rolling_windows
```

## Example output

**Synthetic. Not a hardware measurement.** The command is:

```bash
cd tools/decodebench
python3 -m decodebench replay examples/synthetic_trace.json --out /tmp/decodebench-example
```

The trace is 50 tok/s (a token every 20 ms) with a single 700 ms stall, after 250 ms to the first chunk and 8 warmup tokens. The committed report is [examples/synthetic-out/summary.md](examples/synthetic-out/summary.md). Its result table:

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

Overall tok/s only falls from 50 to 46.49, and inter-token p95 stays at 20 ms, because one slow gap is a single sample. The 1-second windows that overlap the stall drop to 16–19 tok/s, so **p05 is 19**. That is the stall a mean misses.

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

GPU telemetry was not collected for this replay. On a live run the GPU section is a table of temperature, power, SM clock, memory clock, VRAM, and utilization, one row per GPU `nvidia-smi` lists. The environment lines in the committed file (Python version, OS, UTC time) are whatever machine rendered it. They are not a timing result.

`examples/make_synthetic_trace.py` rewrites the trace. It does not contact a GPU.

## GPU telemetry

During `run`, decodebench samples `nvidia-smi` (default every 0.5 s) for temperature, power, SM clock, memory clock, utilization, and VRAM. The query shrinks until the driver accepts it, which matters on older datacenter cards. `[N/A]` and `[Not Supported]` become empty cells. A missing `nvidia-smi` does not fail the run; the summary records why. `--require-gpu` fails instead. `--no-gpu` skips the call. `--nvidia-smi` points at another binary, which is how the tests substitute a fake.

## Tests

No GPU and no network:

```bash
cd tools/decodebench
python3 -m unittest discover -s tests -v
```

GitHub Actions runs that command on Python 3.9 and 3.12.

## Limits

The tool times a stream. It does not start the server, choose a model, or score answer quality. Move this directory out when you want a separate repository: `pyproject.toml` and `LICENSE` already live here.

## License

MIT. The text is in [LICENSE](LICENSE), the same license as the rest of this repository. Copyright 2026 Singul contributors.

## 日本語

decodebench は、1 本の生成（バッチ 1）のデコード速度を測るコマンドです。OpenAI 互換のストリーミングサーバ（llama.cpp の `llama-server` など）に投げ、1 秒の窓を 10 ms ずつずらして tok/s を数えます。**p05 は遅い側の 5%** です。平均 tok/s では見えない停滞を、古いデータセンター GPU（Tesla P40 や P100 など）で比べるための数字です。

GPU がなくても、保存した時刻列の再生とテストは動きます。

```bash
cd tools/decodebench
python3 -m unittest discover -s tests -v
python3 -m decodebench replay examples/synthetic_trace.json --out /tmp/decodebench-example
```

サーバで測る例は上の英語セクションと同じです。`summary.md` を共有できます。API キーは出力に書きません。上の表は合成データで、GPU 実測ではありません。

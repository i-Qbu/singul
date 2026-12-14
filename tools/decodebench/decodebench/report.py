"""JSON, CSV, and a markdown summary that can be pasted into an issue."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from decodebench import __version__
from decodebench.metrics import Prepared, histogram, percentile
from decodebench.nvidia_smi import GpuSample, aggregate


def _dist(values: list[float], *, with_p05: bool) -> dict:
    if not values:
        out = {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "p50": None,
            "p95": None,
        }
        if with_p05:
            out["p05"] = None
            out["tail_gap"] = None
        return out
    out = {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
    }
    if with_p05:
        out["p05"] = percentile(values, 5)
        out["tail_gap"] = out["p50"] - out["p05"]
    return out


def _median(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return percentile(present, 50)


def gpu_block(
    samples: list[GpuSample],
    static_rows: list[dict],
    fields: list[str],
    error: str | None,
) -> dict | None:
    if not samples and error is None and not fields:
        return None
    devices = aggregate(samples, static_rows)
    notes: list[str] = []
    if error and not samples:
        notes.append(error)
    elif error:
        notes.append(f"A later nvidia-smi sample failed: {error}")
    if devices and all(device["power_w"]["mean"] is None for device in devices):
        notes.append("nvidia-smi did not report power draw for these GPUs.")
    for device in devices:
        sm = device["sm_mhz"]
        if (
            sm["min"] is not None
            and sm["max"] not in (None, 0)
            and sm["min"] < 0.9 * sm["max"]
        ):
            notes.append(
                f"GPU {device['index']} SM clock ranged from "
                f"{sm['min']:.0f} to {sm['max']:.0f} MHz."
            )
    return {
        "query_fields": fields,
        "devices": devices,
        "notes": notes,
    }


def build_run(
    prepared: Prepared,
    *,
    index: int,
    gpu: dict | None,
    server_completion_tokens: int | None,
    stopped: str,
    extra_notes: list[str],
) -> dict:
    itl_ms = [gap / 1_000_000 for gap in prepared.itl_ns]
    rates = [window.tok_s for window in prepared.windows]
    notes = list(prepared.notes) + list(extra_notes)
    observed = len(prepared.points)
    if (
        stopped == "done"
        and server_completion_tokens is not None
        and server_completion_tokens != observed
    ):
        notes.append(
            f"Server completion_tokens={server_completion_tokens} but "
            f"{observed} text chunks were timed. Rates follow text chunks: "
            "one SSE event with new text counts as one token."
        )
    if stopped == "max_tokens":
        notes.append("Stopped reading at --max-tokens. The server may still be generating.")
    if stopped == "max_seconds":
        notes.append("Stopped reading at --max-seconds. The server may still be generating.")
    if gpu is not None:
        notes.extend(gpu["notes"])
    return {
        "index": index,
        "ttft_ms": prepared.ttft_ms,
        "scored_tokens": prepared.scored_tokens,
        "warmup_tokens": prepared.warmup_tokens,
        "prefill_tokens": prepared.prefill_tokens,
        "observed_chunks": observed,
        "server_completion_tokens": server_completion_tokens,
        "duration_s": prepared.duration_s,
        "decode_tok_s": prepared.decode_tok_s,
        "itl_ms": _dist(itl_ms, with_p05=False),
        "windows": {
            "window_s": None,  # filled by caller via attach_window_params
            **_window_stats(rates),
        },
        "gpu": None if gpu is None else {"query_fields": gpu["query_fields"], "devices": gpu["devices"]},
        "stopped": stopped,
        "notes": notes,
    }


def _window_stats(rates: list[float]) -> dict:
    stats = _dist(rates, with_p05=True)
    return {
        "count": stats["count"],
        "min_tok_s": stats["min"],
        "max_tok_s": stats["max"],
        "mean_tok_s": stats["mean"],
        "p05_tok_s": stats["p05"],
        "p50_tok_s": stats["p50"],
        "p95_tok_s": stats["p95"],
        "tail_gap_tok_s": stats["tail_gap"],
        "histogram": histogram(rates),
    }


def attach_window(run: dict, window_s: float, step_s: float) -> None:
    run["windows"]["window_s"] = window_s
    run["windows"]["step_s"] = step_s


def headline_from_runs(runs: list[dict]) -> dict:
    """Single-run headline is that run. Several runs use the median of each stat."""

    def grab(name: str, run: dict):
        if name == "window_p05_tok_s":
            return run["windows"]["p05_tok_s"]
        if name == "window_p50_tok_s":
            return run["windows"]["p50_tok_s"]
        if name == "window_p95_tok_s":
            return run["windows"]["p95_tok_s"]
        if name == "window_min_tok_s":
            return run["windows"]["min_tok_s"]
        if name == "window_mean_tok_s":
            return run["windows"]["mean_tok_s"]
        if name == "window_max_tok_s":
            return run["windows"]["max_tok_s"]
        if name == "tail_gap_tok_s":
            return run["windows"]["tail_gap_tok_s"]
        if name == "itl_p50_ms":
            return run["itl_ms"]["p50"]
        if name == "itl_p95_ms":
            return run["itl_ms"]["p95"]
        if name == "itl_mean_ms":
            return run["itl_ms"]["mean"]
        if name == "itl_min_ms":
            return run["itl_ms"].get("min")
        if name == "itl_max_ms":
            return run["itl_ms"].get("max")
        if name == "window_count":
            return run["windows"]["count"]
        return run[name]

    keys = [
        "decode_tok_s",
        "window_p05_tok_s",
        "window_p50_tok_s",
        "window_p95_tok_s",
        "window_min_tok_s",
        "window_mean_tok_s",
        "window_max_tok_s",
        "tail_gap_tok_s",
        "itl_p50_ms",
        "itl_p95_ms",
        "itl_mean_ms",
        "itl_min_ms",
        "itl_max_ms",
        "ttft_ms",
        "scored_tokens",
        "window_count",
    ]
    if len(runs) == 1:
        values = {key: grab(key, runs[0]) for key in keys}
    else:
        values = {key: _median([grab(key, run) for run in runs]) for key in keys}
        counts = [run["scored_tokens"] for run in runs]
        if len(set(counts)) > 1:
            values["scored_tokens"] = min(counts)
    values["repeats"] = len(runs)
    return values


def build_document(
    *,
    runs: list[dict],
    label: str | None,
    source: str,
    endpoint: str | None,
    model: str | None,
    prompt: str | None,
    prompt_chars: int | None,
    params: dict,
    os_info: dict,
    python_version: str,
    notes: list[str],
) -> dict:
    head = headline_from_runs(runs) if runs else {"repeats": 0}
    if len(runs) > 1:
        notes = [
            "Headline figures are the median across repeats of each run's own statistic, "
            "not a percentile of pooled windows.",
            *notes,
        ]
        counts = [run["scored_tokens"] for run in runs]
        if len(set(counts)) > 1:
            notes.append(
                "Scored token counts differ across repeats; the headline count is the minimum."
            )
    return {
        "tool": "decodebench",
        "version": __version__,
        "label": label,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source,
        "endpoint": endpoint,
        "model": model,
        "prompt": prompt,
        "prompt_chars": len(prompt) if prompt is not None else prompt_chars,
        "python": python_version,
        "os": os_info,
        "params": params,
        "headline": head,
        "runs": runs,
        "notes": notes,
    }


def render_markdown(doc: dict) -> str:
    lines: list[str] = [f"# decodebench {doc['version']}", ""]
    if doc.get("label"):
        lines.append(f"> {doc['label']}")
        lines.append("")
    params = doc["params"]
    lines.append(
        "Single-stream decode. Rolling windows of "
        f"{_fmt_s(params.get('window_s'))} s, step {_fmt_s(params.get('step_s'))} s. "
        "**p05 is the slow tail** of window tok/s (Hyndman–Fan type 7)."
    )
    lines.append("")
    if doc["headline"].get("repeats", 0) > 1:
        lines.append(
            f"Headline is the median of {doc['headline']['repeats']} repeats."
        )
        lines.append("")
    lines.append("## Result")
    lines.append("")
    lines.extend(_result_table(doc["headline"]))
    lines.append("")
    if not doc["runs"]:
        lines.append("No text chunks were timed.")
        lines.append("")
    elif len(doc["runs"]) == 1:
        hist = doc["runs"][0]["windows"].get("histogram") or []
        if hist:
            lines.append("## Window histogram")
            lines.append("")
            lines.append("```text")
            lines.append(_format_hist(hist))
            lines.append("```")
            lines.append("")
        lines.append("## GPU")
        lines.append("")
        lines.extend(_gpu_lines(doc["runs"][0].get("gpu")))
    else:
        lines.append("## Repeats")
        lines.append("")
        lines.append("| Run | tok/s | window p05 | window p50 | window p95 | ITL p95 ms | TTFT ms | scored |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for run in doc["runs"]:
            win = run["windows"]
            lines.append(
                "| {index} | {tok} | {p05} | {p50} | {p95} | {itl} | {ttft} | {n} |".format(
                    index=run["index"],
                    tok=_fmt_tok(run["decode_tok_s"]),
                    p05=_fmt_tok(win["p05_tok_s"]),
                    p50=_fmt_tok(win["p50_tok_s"]),
                    p95=_fmt_tok(win["p95_tok_s"]),
                    itl=_fmt_ms(run["itl_ms"]["p95"]),
                    ttft=_fmt_ms(run["ttft_ms"]),
                    n=_fmt_count(run["scored_tokens"]),
                )
            )
        lines.append("")
        for run in doc["runs"]:
            lines.append(f"### Run {run['index']} GPU")
            lines.append("")
            lines.extend(_gpu_lines(run.get("gpu")))
    if doc.get("prompt"):
        lines.append("## Prompt")
        lines.append("")
        fence = "~~~~" if "```" in doc["prompt"] else "```text"
        close = "~~~~" if fence == "~~~~" else "```"
        lines.append(fence)
        lines.append(doc["prompt"])
        lines.append(close)
        lines.append("")
    elif doc.get("prompt_chars") is not None:
        lines.append(f"Prompt: {doc['prompt_chars']} characters (text omitted).")
        lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(
        "- A scored token at time t is inside a window when `start < t <= start + window`."
    )
    lines.append(
        "- The first window starts at the boundary: the end of warmup, or the first "
        "streamed chunk when warmup is 0. That first chunk is time-to-first-token and "
        "is not a decode sample."
    )
    lines.append(
        "- Later windows start every step. A window is kept only when it ends at or "
        "before the last scored token, so partial windows are dropped and every rate "
        "uses the full window length."
    )
    lines.append(
        "- One SSE event that contains new text counts as one token. Inter-token "
        "latency is the gap between scored completions, including the gap from the boundary."
    )
    lines.append("- Percentiles are Hyndman–Fan type 7 (NumPy's default percentile).")
    lines.append("")
    lines.append("## Environment")
    lines.append("")
    os_info = doc.get("os") or {}
    lines.append(f"- Source: {doc.get('source')}")
    lines.append(f"- Model: {doc.get('model') or '(not set)'}")
    lines.append(f"- Endpoint: {doc.get('endpoint') or '(not set)'}")
    lines.append(
        "- Window: {w} s, step {s} s, warmup tokens: {warm}".format(
            w=_fmt_s(params.get("window_s")),
            s=_fmt_s(params.get("step_s")),
            warm=params.get("warmup_tokens"),
        )
    )
    if params.get("temperature") is not None:
        lines.append(f"- Temperature: {params.get('temperature')}")
    if params.get("max_tokens") is not None:
        lines.append(f"- Max tokens: {params.get('max_tokens')}")
    if params.get("api"):
        lines.append(f"- API: {params.get('api')}")
    lines.append(f"- Python: {doc.get('python')}")
    lines.append(
        f"- OS: {os_info.get('system')} {os_info.get('release')} {os_info.get('machine')}"
    )
    lines.append(f"- Created (UTC): {doc.get('created_utc')}")
    lines.append("")
    notes = list(doc.get("notes") or [])
    for run in doc["runs"]:
        for note in run.get("notes") or []:
            if note not in notes:
                notes.append(note)
    lines.append("## Notes")
    lines.append("")
    if notes:
        for note in notes:
            lines.append(f"- {note}")
    else:
        lines.append("- none")
    lines.append("")
    return "\n".join(lines)


def _result_table(head: dict) -> list[str]:
    rows = [
        ("1 s window tok/s p05 (slow tail)", _fmt_tok(head.get("window_p05_tok_s"))),
        ("1 s window tok/s p50", _fmt_tok(head.get("window_p50_tok_s"))),
        ("1 s window tok/s p95", _fmt_tok(head.get("window_p95_tok_s"))),
        (
            "1 s window tok/s min / mean / max",
            " / ".join(
                _fmt_tok(head.get(key))
                for key in ("window_min_tok_s", "window_mean_tok_s", "window_max_tok_s")
            ),
        ),
        ("Tail gap (p50 - p05) tok/s", _fmt_tok(head.get("tail_gap_tok_s"))),
        ("Overall decode tok/s", _fmt_tok(head.get("decode_tok_s"))),
        (
            "Inter-token latency p50 / p95",
            f"{_fmt_ms(head.get('itl_p50_ms'))} / {_fmt_ms(head.get('itl_p95_ms'))} ms",
        ),
        (
            "Inter-token latency min / mean / max",
            f"{_fmt_ms(head.get('itl_min_ms'))} / {_fmt_ms(head.get('itl_mean_ms'))} / {_fmt_ms(head.get('itl_max_ms'))} ms",
        ),
        ("Time to first token", f"{_fmt_ms(head.get('ttft_ms'))} ms"),
        ("Scored decode tokens", _fmt_count(head.get("scored_tokens"))),
        ("Full windows", _fmt_count(head.get("window_count"))),
    ]
    lines = ["| Metric | Value |", "|---|---:|"]
    for name, value in rows:
        lines.append(f"| {name} | {value} |")
    return lines


def _gpu_lines(gpu: dict | None) -> list[str]:
    if not gpu or not gpu.get("devices"):
        return ["GPU telemetry was not collected.", ""]
    lines = [
        (
            "| GPU | Name | Samples | Temp C min/mean/max | Power W min/mean/max | "
            "SM MHz min/mean/max | Mem clock MHz mean | VRAM MiB max/total | GPU util % mean |"
        ),
        "|---:|---|---:|---|---|---|---:|---|---:|",
    ]
    extras: list[str] = []
    for device in gpu["devices"]:
        lines.append(
            "| {index} | {name} | {samples} | {temp} | {power} | {sm} | {mem} | {vram} | {util} |".format(
                index=device["index"],
                name=(device["name"] or "(unnamed)").replace("|", "/").replace("\n", " "),
                samples=device["samples"],
                temp=_fmt_triple(device["temp_c"]),
                power=_fmt_triple(device["power_w"]),
                sm=_fmt_triple(device["sm_mhz"]),
                mem=_fmt_num(device["mem_mhz"]["mean"]),
                vram=f"{_fmt_num(device['mem_used_mib']['max'])} / {_fmt_num(device['mem_total_mib'])}",
                util=_fmt_num(device["util_gpu_pct"]["mean"]),
            )
        )
        bits = []
        if device.get("driver_version"):
            bits.append(f"driver {device['driver_version']}")
        if device.get("compute_cap"):
            bits.append(f"compute capability {device['compute_cap']}")
        if device.get("pstates"):
            bits.append("pstates " + ",".join(device["pstates"]))
        if bits:
            extras.append(f"GPU {device['index']}: " + "; ".join(bits) + ".")
    lines.append("")
    lines.extend(extras)
    if extras:
        lines.append("")
    return lines


def _format_hist(bins: list[dict]) -> str:
    peak = max(int(item["count"]) for item in bins) or 1
    width = 32
    lines = []
    for item in bins:
        count = int(item["count"])
        bars = int(round(width * count / peak))
        if count and bars == 0:
            bars = 1
        lines.append(
            f"{item['lo']:8.2f} - {item['hi']:8.2f}  {'#' * bars:<{width}}  {count}"
        )
    return "\n".join(lines)


def _fmt_tok(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2f}"


def _fmt_ms(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.2f}"


def _fmt_s(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}".rstrip("0").rstrip(".")


def _fmt_count(value) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.2f}"


def _fmt_num(value) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.1f}"


def _fmt_triple(stats: dict) -> str:
    return " / ".join(_fmt_num(stats.get(key)) for key in ("min", "mean", "max"))


def one_line(head: dict) -> str:
    return (
        f"1s-window p05 {_fmt_tok(head.get('window_p05_tok_s'))} tok/s | "
        f"p50 {_fmt_tok(head.get('window_p50_tok_s'))} tok/s | "
        f"overall {_fmt_tok(head.get('decode_tok_s'))} tok/s | "
        f"scored {_fmt_count(head.get('scored_tokens'))} | "
        f"ttft {_fmt_ms(head.get('ttft_ms'))} ms"
    )


def write_document(out_dir: Path, doc: dict, markdown: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "summary.md").write_text(markdown, encoding="utf-8")


def write_tokens(path: Path, rows: list[tuple]) -> None:
    _write_csv(
        path,
        ["run", "index", "phase", "t_s", "dt_ms", "chars"],
        rows,
    )


def write_windows(path: Path, rows: list[tuple]) -> None:
    _write_csv(
        path,
        ["run", "index", "start_s", "end_s", "tokens", "tok_s"],
        rows,
    )


def write_gpu(path: Path, rows: list[tuple]) -> None:
    _write_csv(
        path,
        [
            "run",
            "t_s",
            "gpu_index",
            "name",
            "temp_c",
            "power_w",
            "sm_mhz",
            "mem_mhz",
            "util_gpu_pct",
            "util_mem_pct",
            "mem_used_mib",
            "mem_total_mib",
            "pstate",
        ],
        rows,
    )


def _write_csv(path: Path, header: list[str], rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow(["" if cell is None else cell for cell in row])


def token_csv_rows(run_index: int, prepared: Prepared) -> list[tuple]:
    rows = []
    for point in prepared.points:
        rows.append(
            (
                run_index,
                point.index,
                point.phase,
                f"{point.t_s:.9f}",
                f"{point.dt_ms:.6f}",
                "" if point.chars is None else point.chars,
            )
        )
    return rows


def window_csv_rows(run_index: int, prepared: Prepared) -> list[tuple]:
    rows = []
    for window in prepared.windows:
        rows.append(
            (
                run_index,
                window.index,
                f"{window.start_ns / 1_000_000_000:.9f}",
                f"{window.end_ns / 1_000_000_000:.9f}",
                window.tokens,
                f"{window.tok_s:.6f}",
            )
        )
    return rows


def gpu_csv_rows(run_index: int, samples: list[GpuSample]) -> list[tuple]:
    rows = []
    for sample in samples:
        rows.append(
            (
                run_index,
                f"{sample.t_ns / 1_000_000_000:.9f}",
                sample.index,
                sample.name,
                _blank_num(sample.temp_c),
                _blank_num(sample.power_w),
                _blank_num(sample.sm_mhz),
                _blank_num(sample.mem_mhz),
                _blank_num(sample.util_gpu_pct),
                _blank_num(sample.util_mem_pct),
                _blank_num(sample.mem_used_mib),
                _blank_num(sample.mem_total_mib),
                sample.pstate or "",
            )
        )
    return rows


def _blank_num(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6g}"

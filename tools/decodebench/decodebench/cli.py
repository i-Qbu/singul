"""Command line. ``python -m decodebench``."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

from decodebench import __version__
from decodebench.errors import (
    EndpointError,
    GpuRequiredError,
    NoTokensError,
    UsageError,
)
from decodebench.metrics import prepare_from_request
from decodebench.nvidia_smi import GpuSampler
from decodebench.openai_stream import build_body, endpoint_url, stream_request
from decodebench.redact import public_url
from decodebench.replay import (
    load_trace,
    prepare_trace,
    trace_label,
    trace_model,
    trace_prompt,
    trace_warmup,
)
from decodebench.report import (
    attach_window,
    build_document,
    build_run,
    gpu_block,
    gpu_csv_rows,
    one_line,
    render_markdown,
    token_csv_rows,
    window_csv_rows,
    write_document,
    write_gpu,
    write_tokens,
    write_windows,
)

DEFAULT_PROMPT = (
    "Write three short sentences about how memory bandwidth limits "
    "single-stream token generation on an older datacenter GPU."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="decodebench",
        description=(
            "Measure single-stream LLM decode. Reports tok/s, inter-token latency, "
            "and the slow tail (p05) of rolling 1-second windows."
        ),
    )
    parser.add_argument("--version", action="version", version=f"decodebench {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", required=True, type=Path, help="directory for JSON, CSV, and summary.md")
    common.add_argument("--force", action="store_true", help="write into a non-empty output directory")
    common.add_argument("--window", type=float, default=1.0, help="window length in seconds (default 1)")
    common.add_argument("--step", type=float, default=0.01, help="window step in seconds (default 0.01)")
    common.add_argument(
        "--warmup-tokens",
        type=int,
        default=None,
        help="decode tokens to exclude before scoring (default 0, or the trace file's value)",
    )
    common.add_argument("--label", default=None, help="line shown at the top of the summary")
    common.add_argument(
        "--no-save-prompt",
        action="store_true",
        help="store the prompt length but not the prompt text",
    )

    run = sub.add_parser("run", parents=[common], help="time an OpenAI-compatible streaming server")
    run.add_argument("--base-url", required=True, help="server root or /v1 prefix, for example http://127.0.0.1:8080/v1")
    run.add_argument("--model", default=None, help="model name sent to chat and completions APIs")
    run.add_argument("--api", choices=("chat", "completions", "native"), default="chat")
    run.add_argument("--prompt", default=None, help="user prompt (default is a short built-in sentence)")
    run.add_argument("--prompt-file", type=Path, default=None, help="read the user prompt from this file")
    run.add_argument("--system", default=None, help="system message, chat API only")
    run.add_argument("--max-tokens", type=int, default=128)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--timeout", type=float, default=300.0, help="socket timeout in seconds, per read")
    run.add_argument("--max-seconds", type=float, default=None, help="stop reading this many seconds after the first chunk")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--pause", type=float, default=0.0, help="seconds to sleep between repeats")
    run.add_argument(
        "--api-key",
        default=None,
        help="bearer token; prefer the DECODEBENCH_API_KEY environment variable so it stays off the command line",
    )
    run.add_argument(
        "--extra-json",
        default=None,
        help="JSON object merged into the request body (stream is forced on)",
    )
    run.add_argument("--usage", action="store_true", help="send stream_options.include_usage (some older servers reject it)")
    run.add_argument("--content-only", action="store_true", help="do not count reasoning-only stream chunks")
    run.add_argument("--nvidia-smi", default="nvidia-smi", help="nvidia-smi executable to sample")
    run.add_argument("--gpu-interval", type=float, default=0.5, help="seconds between GPU samples")
    run.add_argument("--no-gpu", action="store_true", help="do not call nvidia-smi")
    run.add_argument("--require-gpu", action="store_true", help="fail if nvidia-smi returns no samples")
    run.add_argument("--quiet", action="store_true", help="no progress lines on stderr")

    replay = sub.add_parser("replay", parents=[common], help="compute the same statistics from a saved trace")
    replay.add_argument("trace", type=Path, help="JSON or CSV trace")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "run":
            return cmd_run(args)
        if args.cmd == "replay":
            return cmd_replay(args)
    except UsageError as exc:
        print(f"decodebench: {exc}", file=sys.stderr)
        return 2
    except EndpointError as exc:
        print(f"decodebench: {exc}", file=sys.stderr)
        return 3
    except NoTokensError as exc:
        print(f"decodebench: {exc}", file=sys.stderr)
        return 4
    except GpuRequiredError as exc:
        print(f"decodebench: {exc}", file=sys.stderr)
        return 5
    print("decodebench: unknown command", file=sys.stderr)
    return 2


def _check_common(args) -> tuple[float, float, int | None]:
    if args.window <= 0 or args.step <= 0:
        raise UsageError("--window and --step must be positive")
    if args.step < 0.001:
        raise UsageError("--step must be at least 0.001 s")
    if args.step > args.window:
        raise UsageError("--step must be less than or equal to --window")
    if args.window > 3600:
        raise UsageError("--window must be at most 3600 s")
    warmup = args.warmup_tokens
    if warmup is not None and warmup < 0:
        raise UsageError("--warmup-tokens must be >= 0")
    _prepare_out(args.out, args.force)
    return args.window, args.step, warmup


def _prepare_out(path: Path, force: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    existing = [item for item in path.iterdir()]
    if existing and not force:
        raise UsageError(
            "output directory is not empty (pass --force to overwrite decodebench files)"
        )


def _os_info() -> dict:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
    }


def _read_prompt(args) -> str:
    if args.prompt and args.prompt_file:
        raise UsageError("pass only one of --prompt and --prompt-file")
    if args.prompt_file:
        try:
            return args.prompt_file.read_text(encoding="utf-8")
        except OSError as exc:
            raise UsageError(f"cannot read prompt file {args.prompt_file.name}") from exc
    if args.prompt is not None:
        return args.prompt
    return DEFAULT_PROMPT


def _api_key(args) -> str | None:
    if args.api_key:
        return args.api_key
    return os.environ.get("DECODEBENCH_API_KEY") or None


def _extra(raw: str | None) -> dict | None:
    if raw is None:
        return None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise UsageError("--extra-json is not valid JSON") from exc
    if not isinstance(obj, dict):
        raise UsageError("--extra-json must be a JSON object")
    return obj


def cmd_replay(args) -> int:
    window_s, step_s, warmup_override = _check_common(args)
    obj = load_trace(args.trace)
    warmup = trace_warmup(obj, warmup_override)
    prepared = prepare_trace(obj, warmup=warmup, window_s=window_s, step_s=step_s)
    run = build_run(
        prepared,
        index=1,
        gpu=None,
        server_completion_tokens=None,
        stopped="replay",
        extra_notes=[],
    )
    attach_window(run, window_s, step_s)
    label = args.label if args.label is not None else trace_label(obj)
    raw_prompt = trace_prompt(obj)
    doc = build_document(
        runs=[run],
        label=label,
        source="replay",
        endpoint=None,
        model=trace_model(obj),
        prompt=None if args.no_save_prompt else raw_prompt,
        prompt_chars=None if raw_prompt is None else len(raw_prompt),
        params={
            "window_s": window_s,
            "step_s": step_s,
            "warmup_tokens": warmup,
            "temperature": None,
            "max_tokens": None,
            "api": None,
        },
        os_info=_os_info(),
        python_version=platform.python_version(),
        notes=[],
    )
    text = render_markdown(doc)
    write_document(args.out, doc, text)
    write_tokens(args.out / "tokens.csv", token_csv_rows(1, prepared))
    write_windows(args.out / "windows.csv", window_csv_rows(1, prepared))
    write_gpu(args.out / "gpu.csv", [])
    print(one_line(doc["headline"]))
    print(f"wrote {args.out / 'summary.md'}")
    if prepared.scored_tokens == 0:
        return 4
    return 0


def cmd_run(args) -> int:
    window_s, step_s, warmup_arg = _check_common(args)
    warmup = 0 if warmup_arg is None else warmup_arg
    if args.max_tokens < 1:
        raise UsageError("--max-tokens must be >= 1")
    if args.repeats < 1 or args.repeats > 100:
        raise UsageError("--repeats must be from 1 to 100")
    if args.pause < 0:
        raise UsageError("--pause must be >= 0")
    if args.timeout <= 0:
        raise UsageError("--timeout must be positive")
    if args.max_seconds is not None and args.max_seconds <= 0:
        raise UsageError("--max-seconds must be positive")
    if args.gpu_interval < 0.1:
        raise UsageError("--gpu-interval must be at least 0.1 s")
    if args.no_gpu and args.require_gpu:
        raise UsageError("pass only one of --no-gpu and --require-gpu")
    prompt = _read_prompt(args)
    extra = _extra(args.extra_json)
    url = endpoint_url(args.base_url, args.api)
    body = build_body(
        api=args.api,
        model=args.model,
        prompt=prompt,
        system=args.system,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        seed=args.seed,
        extra=extra,
        include_usage=args.usage,
    )
    api_key = _api_key(args)
    shown = public_url(url)
    runs = []
    token_rows = []
    window_rows = []
    gpu_rows = []
    any_gpu = False
    for index in range(1, args.repeats + 1):
        prepared, run, samples = _one_http(
            args,
            url=url,
            body=body,
            api_key=api_key,
            warmup=warmup,
            window_s=window_s,
            step_s=step_s,
            index=index,
        )
        gpu_info = run.get("gpu") or {}
        if gpu_info.get("devices"):
            any_gpu = True
        runs.append(run)
        token_rows.extend(token_csv_rows(index, prepared))
        window_rows.extend(window_csv_rows(index, prepared))
        gpu_rows.extend(samples)
        if index != args.repeats and args.pause:
            time.sleep(args.pause)
    if args.require_gpu and not any_gpu:
        raise GpuRequiredError("nvidia-smi returned no samples")
    doc = build_document(
        runs=runs,
        label=args.label,
        source=f"openai-{args.api}" if args.api != "native" else "llama-native",
        endpoint=shown,
        model=args.model,
        prompt=None if args.no_save_prompt else prompt,
        prompt_chars=len(prompt),
        params={
            "window_s": window_s,
            "step_s": step_s,
            "warmup_tokens": warmup,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "api": args.api,
            "repeats": args.repeats,
        },
        os_info=_os_info(),
        python_version=platform.python_version(),
        notes=[],
    )
    text = render_markdown(doc)
    write_document(args.out, doc, text)
    write_tokens(args.out / "tokens.csv", token_rows)
    write_windows(args.out / "windows.csv", window_rows)
    write_gpu(args.out / "gpu.csv", gpu_rows)
    print(one_line(doc["headline"]))
    print(f"wrote {args.out / 'summary.md'}")
    if all(run["scored_tokens"] == 0 for run in runs):
        return 4
    return 0


def _one_http(args, *, url, body, api_key, warmup, window_s, step_s, index):
    t0 = time.perf_counter()
    sampler: GpuSampler | None = None
    started = False
    gpu = None
    samples: list = []
    if not args.no_gpu:
        sampler = GpuSampler(binary=args.nvidia_smi, interval_s=args.gpu_interval)
        started = sampler.start(t0)
        if not started and args.require_gpu:
            sampler.stop()
            raise GpuRequiredError(sampler.error or "nvidia-smi returned no samples")
    last_beat = t0

    def on_chunk(count: int, now: float) -> None:
        nonlocal last_beat
        if args.quiet:
            return
        if now - last_beat >= 5:
            print(f"decodebench: {count} text chunks", file=sys.stderr)
            last_beat = now

    try:
        result = stream_request(
            url=url,
            body=body,
            api_key=api_key,
            timeout_s=args.timeout,
            t0=t0,
            max_chunks=args.max_tokens,
            max_seconds=args.max_seconds,
            content_only=args.content_only,
            on_chunk=on_chunk,
        )
    finally:
        if sampler is not None:
            sampler.stop()
            taken, static_rows, fields, error = sampler.snapshot()
            samples = gpu_csv_rows(index, taken)
            if started:
                gpu = gpu_block(taken, static_rows, fields, error)
            elif error:
                gpu = gpu_block([], [], [], error)
    if not result.chunks:
        raise NoTokensError("the stream contained no text chunks")
    prepared = prepare_from_request(
        [chunk.t_ns for chunk in result.chunks],
        [chunk.chars for chunk in result.chunks],
        warmup,
        window_s,
        step_s,
    )
    run = build_run(
        prepared,
        index=index,
        gpu=gpu,
        server_completion_tokens=result.completion_tokens,
        stopped=result.stopped,
        extra_notes=[],
    )
    attach_window(run, window_s, step_s)
    return prepared, run, samples

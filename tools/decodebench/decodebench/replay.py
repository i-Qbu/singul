"""Load a timestamp trace and turn it into a measured timeline.

Two JSON shapes are accepted, plus a CSV of events.

Duration trace (no separate prefill clock). ``decode_ms`` entries are the
gaps between decode tokens, starting from time 0:

    {"mode": "durations_ms", "decode_ms": [20, 20, 700, 20], "warmup_tokens": 0}

Duration trace with time-to-first-token. The first generated chunk arrives
at ``ttft_ms`` and is not a decode sample. Each ``decode_ms`` value is the
gap to the next chunk:

    {"mode": "durations_ms", "ttft_ms": 250, "decode_ms": [20, 20], "warmup_tokens": 8}

Event trace. With a request event, the first token is time-to-first-token.
Without one, the first token only opens the measured region and is not scored:

    {"events": [{"t_s": 0, "kind": "request"}, {"t_s": 0.25, "kind": "token"}]}

CSV uses the same event kinds and a header ``t_s,kind``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from decodebench.errors import UsageError
from decodebench.metrics import Prepared, prepare_from_boundary, prepare_from_request, seconds_to_ns


def load_trace(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise UsageError(f"cannot read trace file {path.name}") from exc
    if path.suffix.lower() == ".csv":
        return {"events": _parse_csv(text), "_name": path.name}
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise UsageError(f"trace file {path.name} is not JSON or CSV") from exc
    if not isinstance(obj, dict):
        raise UsageError(f"trace file {path.name} must be a JSON object")
    obj["_name"] = path.name
    return obj


def _parse_csv(text: str) -> list[dict]:
    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None or "t_s" not in reader.fieldnames or "kind" not in reader.fieldnames:
        raise UsageError("CSV trace needs a header row with t_s and kind")
    events = []
    for row in reader:
        if not row.get("kind"):
            continue
        try:
            t_s = float(row["t_s"])
        except (TypeError, ValueError) as exc:
            raise UsageError("CSV trace has a non-numeric t_s") from exc
        events.append({"t_s": t_s, "kind": row["kind"].strip()})
    return events


def trace_warmup(obj: dict, override: int | None) -> int:
    if override is not None:
        return override
    raw = obj.get("warmup_tokens", 0)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise UsageError("warmup_tokens in the trace must be an integer >= 0")
    return raw


def trace_label(obj: dict) -> str | None:
    label = obj.get("label")
    if label is None:
        return None
    if not isinstance(label, str):
        raise UsageError("label in the trace must be a string")
    return label


def trace_prompt(obj: dict) -> str | None:
    prompt = obj.get("prompt")
    if prompt is None:
        return None
    if not isinstance(prompt, str):
        raise UsageError("prompt in the trace must be a string")
    return prompt


def trace_model(obj: dict) -> str | None:
    model = obj.get("model")
    if model is None:
        return None
    if not isinstance(model, str):
        raise UsageError("model in the trace must be a string")
    return model


def prepare_trace(obj: dict, *, warmup: int, window_s: float, step_s: float) -> Prepared:
    if "decode_ms" in obj or obj.get("mode") == "durations_ms":
        return _from_durations(obj, warmup=warmup, window_s=window_s, step_s=step_s)
    if "events" in obj:
        return _from_events(obj, warmup=warmup, window_s=window_s, step_s=step_s)
    raise UsageError("trace needs a decode_ms array or an events array")


def _as_float_list(raw: object, name: str) -> list[float]:
    if not isinstance(raw, list) or not raw:
        raise UsageError(f"{name} must be a non-empty list of numbers")
    values: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise UsageError(f"{name} must contain only numbers")
        number = float(item)
        if number < 0:
            raise UsageError(f"{name} values must be >= 0")
        values.append(number)
    return values


def _from_durations(obj: dict, *, warmup: int, window_s: float, step_s: float) -> Prepared:
    gaps_ms = _as_float_list(obj.get("decode_ms"), "decode_ms")
    ttft = obj.get("ttft_ms")
    if ttft is None:
        cursor = 0
        decode_ns: list[int] = []
        for gap in gaps_ms:
            cursor += seconds_to_ns(gap / 1000.0)
            decode_ns.append(cursor)
        return prepare_from_boundary(0, decode_ns, None, warmup, window_s, step_s)
    if isinstance(ttft, bool) or not isinstance(ttft, (int, float)) or float(ttft) < 0:
        raise UsageError("ttft_ms must be a number >= 0")
    prefill = seconds_to_ns(float(ttft) / 1000.0)
    cursor = prefill
    tokens = [prefill]
    for gap in gaps_ms:
        cursor += seconds_to_ns(gap / 1000.0)
        tokens.append(cursor)
    return prepare_from_request(tokens, None, warmup, window_s, step_s)


def _from_events(obj: dict, *, warmup: int, window_s: float, step_s: float) -> Prepared:
    raw = obj.get("events")
    if not isinstance(raw, list) or not raw:
        raise UsageError("events must be a non-empty list")
    parsed: list[tuple[int, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise UsageError("each event must be an object with t_s and kind")
        kind = item.get("kind")
        if kind not in ("request", "token"):
            raise UsageError("event kind must be request or token")
        t_s = item.get("t_s", item.get("t"))
        if isinstance(t_s, bool) or not isinstance(t_s, (int, float)):
            raise UsageError("event t_s must be a number")
        parsed.append((seconds_to_ns(float(t_s)), kind))
    for earlier, later in zip(parsed, parsed[1:]):
        if later[0] < earlier[0]:
            raise UsageError("events must be sorted by t_s")
    requests = [stamp for stamp, kind in parsed if kind == "request"]
    tokens = [stamp for stamp, kind in parsed if kind == "token"]
    if len(requests) > 1:
        raise UsageError("at most one request event is allowed")
    if requests and parsed[0][1] != "request":
        raise UsageError("the request event must be first")
    if not tokens:
        raise UsageError("trace has no token events")
    if requests:
        origin = requests[0]
        relative = [stamp - origin for stamp in tokens]
        if any(stamp < 0 for stamp in relative):
            raise UsageError("a token event is earlier than the request")
        return prepare_from_request(relative, None, warmup, window_s, step_s)
    boundary = tokens[0]
    decode = [stamp - boundary for stamp in tokens[1:]]
    return prepare_from_boundary(0, decode, None, warmup, window_s, step_s)

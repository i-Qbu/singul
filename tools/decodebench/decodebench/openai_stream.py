"""Stream an OpenAI-compatible chat or completions response, or llama.cpp's native API.

One SSE event that contains new text counts as one token. Servers that emit
one token per event (llama.cpp server, vLLM, and most local OpenAI shims)
therefore line up with tokenizer tokens. Servers that batch or split tokens
will not; the report notes a mismatch when the server sends a completion count.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable

from decodebench import __version__
from decodebench.errors import EndpointError, UsageError
from decodebench.metrics import NS
from decodebench.redact import public_url, scrub


@dataclass(frozen=True)
class Chunk:
    t_ns: int
    chars: int


@dataclass(frozen=True)
class StreamResult:
    chunks: tuple[Chunk, ...]
    completion_tokens: int | None
    stopped: str


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise EndpointError(f"refusing HTTP redirect ({code})")


def endpoint_url(base: str, api: str) -> str:
    """Join a base URL with the path for ``api`` (chat, completions, native)."""
    cleaned = public_url(base).rstrip("/")
    if api == "chat":
        if cleaned.endswith("/chat/completions"):
            return cleaned
        if cleaned.endswith("/completions"):
            raise UsageError("--base-url already ends with /completions; use --api completions")
        return cleaned + "/chat/completions"
    if api == "completions":
        if cleaned.endswith("/chat/completions"):
            raise UsageError("--base-url already ends with /chat/completions; use --api chat")
        if cleaned.endswith("/completions"):
            return cleaned
        return cleaned + "/completions"
    if api == "native":
        if cleaned.endswith("/completion"):
            return cleaned
        if cleaned.endswith("/v1"):
            cleaned = cleaned[: -len("/v1")]
        return cleaned + "/completion"
    raise UsageError(f"unknown api {api!r}")


def build_body(
    *,
    api: str,
    model: str | None,
    prompt: str,
    system: str | None,
    max_tokens: int,
    temperature: float,
    seed: int | None,
    extra: dict | None,
    include_usage: bool,
) -> dict:
    if api in ("completions", "native") and system:
        raise UsageError("--system is only sent with --api chat")
    if api == "chat":
        if not model:
            raise UsageError("--model is required for --api chat")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if include_usage:
            body["stream_options"] = {"include_usage": True}
    elif api == "completions":
        if not model:
            raise UsageError("--model is required for --api completions")
        body = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
    elif api == "native":
        body = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
    else:
        raise UsageError(f"unknown api {api!r}")
    if seed is not None:
        body["seed"] = seed
    if extra:
        body.update(extra)
    body["stream"] = True
    return body


def extract_text(obj: object, content_only: bool) -> str | None:
    if not isinstance(obj, dict):
        return None
    parts: list[str] = []
    choices = obj.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str) and content:
                    parts.append(content)
                if not content_only:
                    for key in ("reasoning_content", "reasoning"):
                        reasoning = delta.get(key)
                        if isinstance(reasoning, str) and reasoning:
                            parts.append(reasoning)
            text = choice.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
    elif isinstance(obj.get("content"), str) and obj.get("content"):
        parts.append(obj["content"])
    if not parts:
        return None
    return "".join(parts)


def extract_completion_tokens(obj: object) -> int | None:
    """Server-reported generated-token count, if this event carries one."""
    if not isinstance(obj, dict):
        return None
    usage = obj.get("usage")
    if isinstance(usage, dict):
        for key in ("completion_tokens", "tokens_predicted"):
            value = usage.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    value = obj.get("tokens_predicted")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def iter_sse_payloads(resp):
    """Yield ``(perf_counter, payload)`` as each SSE event arrives.

    Closing the generator stops reading, which lets the caller close the socket
    before the server finishes a long generation.
    """
    data_lines: list[str] = []
    while True:
        raw = resp.readline()
        if not raw:
            if data_lines:
                yield time.perf_counter(), "\n".join(data_lines)
            return
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if line == "":
            if data_lines:
                yield time.perf_counter(), "\n".join(data_lines)
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
            continue
        if line.startswith("{") and not data_lines:
            yield time.perf_counter(), line


def chunks_from_events(
    events: list[tuple[float, str]],
    *,
    t0: float,
    max_chunks: int,
    max_seconds: float | None,
    content_only: bool,
    on_chunk: Callable[[int, float], None] | None = None,
) -> StreamResult:
    chunks: list[Chunk] = []
    completion_tokens: int | None = None
    stopped = "eof"
    first_t: float | None = None
    for t_perf, data in events:
        if data.strip() == "[DONE]":
            stopped = "done"
            break
        try:
            obj = json.loads(data)
        except json.JSONDecodeError as exc:
            preview = data[:120]
            raise EndpointError(f"stream event is not JSON: {preview!r}") from exc
        reported = extract_completion_tokens(obj)
        if reported is not None:
            completion_tokens = reported
        text = extract_text(obj, content_only=content_only)
        if text is None:
            continue
        chunks.append(Chunk(t_ns=int(round((t_perf - t0) * NS)), chars=len(text)))
        if on_chunk is not None:
            on_chunk(len(chunks), t_perf)
        if first_t is None:
            first_t = t_perf
        if len(chunks) >= max_chunks:
            stopped = "max_tokens"
            break
        if (
            max_seconds is not None
            and first_t is not None
            and (t_perf - first_t) >= max_seconds
        ):
            stopped = "max_seconds"
            break
    return StreamResult(tuple(chunks), completion_tokens, stopped)


def stream_request(
    *,
    url: str,
    body: dict,
    api_key: str | None,
    timeout_s: float,
    t0: float,
    max_chunks: int,
    max_seconds: float | None,
    content_only: bool,
    on_chunk: Callable[[int, float], None] | None = None,
) -> StreamResult:
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "User-Agent": f"decodebench/{__version__}",
    }
    secrets: list[str] = []
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        secrets.append(api_key)
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    opener = urllib.request.build_opener(_NoRedirect)
    shown = public_url(url)
    try:
        with opener.open(request, timeout=timeout_s) as resp:
            events = iter_sse_payloads(resp)
            try:
                return chunks_from_events(
                    events,
                    t0=t0,
                    max_chunks=max_chunks,
                    max_seconds=max_seconds,
                    content_only=content_only,
                    on_chunk=on_chunk,
                )
            finally:
                events.close()
    except EndpointError:
        raise
    except urllib.error.HTTPError as exc:
        raw = exc.read(500).decode("utf-8", "replace")
        detail = scrub(raw, secrets).strip()
        raise EndpointError(f"HTTP {exc.code} from {shown}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        reason = getattr(exc, "reason", exc)
        raise EndpointError(f"request to {shown} failed: {reason}") from exc

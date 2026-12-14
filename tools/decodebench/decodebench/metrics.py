"""Rolling 1-second decode throughput and per-token latency.

The measured region is a half-open interval on the left and closed on the
right: a token completion at time t is inside a window when

    start < t <= start + window.

Windows start at the boundary (end of prefill, or end of warmup) and advance
by ``step``. A window is kept only when it ends at or before the last scored
token, so every window has the same length and sits fully inside the trace.
Throughput is ``tokens / window_seconds``.

Percentiles use Hyndman–Fan type 7, the same definition as NumPy's default
``percentile``. p05 of window throughput is the slow tail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

NS = 1_000_000_000
MIN_STEP_NS = 1_000_000  # 1 ms
MAX_WINDOW_NS = 3600 * NS


def seconds_to_ns(value: float) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"time is not a finite number: {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"time is not a finite number: {value!r}")
    return int(round(number * NS))


def percentile(values: Sequence[float], p: float) -> float:
    """Hyndman–Fan type 7 percentile. ``p`` is in [0, 100]."""
    if not values:
        raise ValueError("percentile of an empty sample")
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError(f"percentile out of range: {p!r}")
    prob = float(p)
    if not math.isfinite(prob) or prob < 0 or prob > 100:
        raise ValueError(f"percentile out of range: {p!r}")
    ordered = sorted(float(v) for v in values)
    count = len(ordered)
    if count == 1:
        return ordered[0]
    rank = 1.0 + (count - 1) * (prob / 100.0)
    lower_index = math.floor(rank)
    upper_index = math.ceil(rank)
    lower_index = min(max(lower_index, 1), count)
    upper_index = min(max(upper_index, 1), count)
    lower = ordered[lower_index - 1]
    upper = ordered[upper_index - 1]
    if lower_index == upper_index:
        return lower
    return lower + (upper - lower) * (rank - lower_index)


def histogram(values: Sequence[float], bins: int = 8) -> list[dict[str, float | int]]:
    """Equal-width bins from min to max. A constant sample is one bin."""
    if bins < 1:
        raise ValueError("bins must be positive")
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if lo == hi:
        return [{"lo": lo, "hi": hi, "count": len(values)}]
    width = (hi - lo) / bins
    counts = [0] * bins
    for value in values:
        index = int((value - lo) / width)
        if index >= bins:
            index = bins - 1
        if index < 0:
            index = 0
        counts[index] += 1
    return [
        {"lo": lo + i * width, "hi": lo + (i + 1) * width, "count": counts[i]}
        for i in range(bins)
    ]


@dataclass(frozen=True)
class WindowSample:
    index: int
    start_ns: int
    end_ns: int
    tokens: int
    tok_s: float


def rolling_windows(
    boundary_ns: int,
    scored_ns: Sequence[int],
    window_ns: int,
    step_ns: int,
) -> list[WindowSample]:
    """Full windows of identical length. See the module docstring."""
    if window_ns <= 0 or step_ns <= 0:
        raise ValueError("window and step must be positive")
    if step_ns < MIN_STEP_NS:
        raise ValueError("step must be at least 1 ms")
    if window_ns < MIN_STEP_NS:
        raise ValueError("window must be at least 1 ms")
    if step_ns > window_ns:
        raise ValueError("step must be less than or equal to the window")
    if window_ns > MAX_WINDOW_NS:
        raise ValueError("window must be at most 3600 s")
    _check_order(boundary_ns, scored_ns)
    if not scored_ns:
        return []
    t_end = scored_ns[-1]
    if t_end - boundary_ns < window_ns:
        return []
    samples: list[WindowSample] = []
    start = boundary_ns
    cursor = 0
    count = len(scored_ns)
    window_s = window_ns / NS
    index = 0
    while start + window_ns <= t_end:
        end = start + window_ns
        while cursor < count and scored_ns[cursor] <= start:
            cursor += 1
        stop = cursor
        while stop < count and scored_ns[stop] <= end:
            stop += 1
        tokens = stop - cursor
        samples.append(WindowSample(index, start, end, tokens, tokens / window_s))
        index += 1
        start += step_ns
    return samples


def _check_order(boundary_ns: int, scored_ns: Sequence[int]) -> None:
    previous = boundary_ns
    for stamp in scored_ns:
        if stamp < previous:
            raise ValueError(
                "token timestamps must be non-decreasing and not before the boundary"
            )
        previous = stamp


@dataclass(frozen=True)
class TokenPoint:
    index: int
    phase: str
    t_ns: int
    dt_ns: int
    chars: int | None

    @property
    def t_s(self) -> float:
        return self.t_ns / NS

    @property
    def dt_ms(self) -> float:
        return self.dt_ns / 1_000_000


@dataclass(frozen=True)
class Prepared:
    """One measured decode region, times relative to the request or to 0."""

    ttft_ns: int | None
    points: tuple[TokenPoint, ...]
    boundary_ns: int
    scored_ns: tuple[int, ...]
    windows: tuple[WindowSample, ...]
    itl_ns: tuple[int, ...]
    duration_ns: int | None
    notes: tuple[str, ...]

    @property
    def scored_tokens(self) -> int:
        return len(self.scored_ns)

    @property
    def warmup_tokens(self) -> int:
        return sum(1 for point in self.points if point.phase == "warmup")

    @property
    def prefill_tokens(self) -> int:
        return sum(1 for point in self.points if point.phase == "prefill")

    @property
    def decode_tok_s(self) -> float | None:
        if not self.scored_ns or not self.duration_ns:
            return None
        return self.scored_tokens / (self.duration_ns / NS)

    @property
    def ttft_ms(self) -> float | None:
        if self.ttft_ns is None:
            return None
        return self.ttft_ns / 1_000_000

    @property
    def duration_s(self) -> float | None:
        if self.duration_ns is None:
            return None
        return self.duration_ns / NS


def prepare_from_request(
    token_ns: Sequence[int],
    chars: Sequence[int] | None,
    warmup: int,
    window_s: float,
    step_s: float,
) -> Prepared:
    """Time a streamed reply.

    ``token_ns`` are completion times relative to the request. The first
    chunk is time-to-first-token and is not a decode sample. Later chunks
    are decode. The first ``warmup`` decode chunks are excluded from the
    scored region.
    """
    if warmup < 0:
        raise ValueError("warmup-tokens must be >= 0")
    if not token_ns:
        raise ValueError("no tokens")
    _check_order(0, token_ns)
    if chars is not None and len(chars) != len(token_ns):
        raise ValueError("char counts do not match tokens")
    prefill_ns = token_ns[0]
    decode = list(token_ns[1:])
    notes: list[str] = []
    if warmup > len(decode):
        notes.append(
            f"warmup-tokens ({warmup}) is greater than decode tokens "
            f"({len(decode)}); nothing was scored."
        )
        warmup = len(decode)
    points = [
        TokenPoint(
            0,
            "prefill",
            prefill_ns,
            prefill_ns,
            None if chars is None else chars[0],
        )
    ]
    previous = prefill_ns
    for index, stamp in enumerate(decode):
        phase = "warmup" if index < warmup else "scored"
        points.append(
            TokenPoint(
                index + 1,
                phase,
                stamp,
                stamp - previous,
                None if chars is None else chars[index + 1],
            )
        )
        previous = stamp
    boundary = decode[warmup - 1] if warmup else prefill_ns
    scored = tuple(decode[warmup:])
    return _finish(
        points=tuple(points),
        boundary_ns=boundary,
        scored_ns=scored,
        window_s=window_s,
        step_s=step_s,
        ttft_ns=prefill_ns,
        notes=notes,
    )


def prepare_from_boundary(
    boundary_ns: int,
    decode_ns: Sequence[int],
    chars: Sequence[int] | None,
    warmup: int,
    window_s: float,
    step_s: float,
) -> Prepared:
    """Time decode tokens against an existing boundary.

    ``boundary_ns`` is the start of the measured region (not itself a
    scored token). ``decode_ns`` are later completion times. Used for a
    duration trace that has no separate prefill sample.
    """
    if warmup < 0:
        raise ValueError("warmup-tokens must be >= 0")
    _check_order(boundary_ns, decode_ns)
    if chars is not None and len(chars) != len(decode_ns):
        raise ValueError("char counts do not match tokens")
    decode = list(decode_ns)
    notes: list[str] = []
    if warmup > len(decode):
        notes.append(
            f"warmup-tokens ({warmup}) is greater than decode tokens "
            f"({len(decode)}); nothing was scored."
        )
        warmup = len(decode)
    points: list[TokenPoint] = []
    previous = boundary_ns
    for index, stamp in enumerate(decode):
        phase = "warmup" if index < warmup else "scored"
        points.append(
            TokenPoint(
                index,
                phase,
                stamp,
                stamp - previous,
                None if chars is None else chars[index],
            )
        )
        previous = stamp
    boundary = decode[warmup - 1] if warmup else boundary_ns
    scored = tuple(decode[warmup:])
    return _finish(
        points=tuple(points),
        boundary_ns=boundary,
        scored_ns=scored,
        window_s=window_s,
        step_s=step_s,
        ttft_ns=None,
        notes=notes,
    )


def _finish(
    *,
    points: tuple[TokenPoint, ...],
    boundary_ns: int,
    scored_ns: tuple[int, ...],
    window_s: float,
    step_s: float,
    ttft_ns: int | None,
    notes: list[str],
) -> Prepared:
    windows = rolling_windows(
        boundary_ns,
        scored_ns,
        seconds_to_ns(window_s),
        seconds_to_ns(step_s),
    )
    itl: list[int] = []
    previous = boundary_ns
    for stamp in scored_ns:
        itl.append(stamp - previous)
        previous = stamp
    duration = (scored_ns[-1] - boundary_ns) if scored_ns else None
    extra = list(notes)
    if not scored_ns:
        extra.append(
            "No scored decode tokens. The first text chunk is time-to-first-token "
            "and is not decode; warmup tokens are excluded."
        )
    elif duration == 0:
        extra.append(
            "Measured span is zero because every scored token shares the boundary timestamp."
        )
    elif not windows:
        extra.append(
            "No full window fit in the measured span. Generate for longer than one "
            "window after warmup, or pass a shorter --window."
        )
    return Prepared(
        ttft_ns=ttft_ns,
        points=points,
        boundary_ns=boundary_ns,
        scored_ns=scored_ns,
        windows=tuple(windows),
        itl_ns=tuple(itl),
        duration_ns=duration,
        notes=tuple(extra),
    )

"""Sample nvidia-smi while a run is in flight.

The query list shrinks until the installed driver accepts it. Pascal-era
cards and older drivers often reject newer fields, and power or clocks may
come back as N/A. Those cells are stored as null rather than failing the run.
"""

from __future__ import annotations

import csv
import io
import subprocess
import threading
import time
from dataclasses import dataclass

from decodebench.metrics import NS

# Tried in order. The first query the driver accepts is the one we sample.
SAMPLE_FIELDS = (
    [
        "index",
        "name",
        "temperature.gpu",
        "power.draw",
        "clocks.sm",
        "clocks.mem",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.total",
        "pstate",
    ],
    [
        "index",
        "name",
        "temperature.gpu",
        "power.draw",
        "clocks.sm",
        "clocks.mem",
        "memory.used",
        "memory.total",
    ],
    [
        "index",
        "name",
        "temperature.gpu",
        "power.draw",
        "clocks.gr",
        "clocks.mem",
        "memory.used",
        "memory.total",
    ],
)

STATIC_FIELDS = (
    ["index", "name", "driver_version", "memory.total", "compute_cap"],
    ["index", "name", "driver_version", "memory.total"],
)

_NA = {
    "",
    "n/a",
    "[n/a]",
    "[not supported]",
    "not supported",
}


class GpuQueryError(Exception):
    """The binary ran but this field list was rejected or unparsable."""


@dataclass(frozen=True)
class GpuSample:
    t_ns: int
    index: int
    name: str
    temp_c: float | None
    power_w: float | None
    sm_mhz: float | None
    mem_mhz: float | None
    util_gpu_pct: float | None
    util_mem_pct: float | None
    mem_used_mib: float | None
    mem_total_mib: float | None
    pstate: str | None


def parse_number(raw: str) -> float | None:
    text = raw.strip()
    if text.lower() in _NA:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_rows(text: str, fields: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cols = next(csv.reader(io.StringIO(line)))
        if len(cols) != len(fields):
            raise GpuQueryError(
                f"expected {len(fields)} columns, got {len(cols)}"
            )
        rows.append({field: col.strip() for field, col in zip(fields, cols)})
    return rows


def _query(binary: str, fields: list[str], timeout: float) -> str:
    command = [
        binary,
        "--query-gpu=" + ",".join(fields),
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(binary) from exc
    except subprocess.TimeoutExpired as exc:
        raise GpuQueryError("nvidia-smi timed out") from exc
    if completed.returncode != 0:
        err = completed.stderr.decode("utf-8", "replace").strip().splitlines()
        detail = err[-1] if err else f"exit {completed.returncode}"
        raise GpuQueryError(detail[:200])
    return completed.stdout.decode("utf-8", "replace")


def _row_to_sample(row: dict[str, str], t_ns: int) -> GpuSample:
    try:
        index = int(row["index"])
    except (KeyError, ValueError) as exc:
        raise GpuQueryError("GPU index is not an integer") from exc
    pstate = row.get("pstate") or None
    if pstate is not None and pstate.lower() in _NA:
        pstate = None
    sm = row.get("clocks.sm", row.get("clocks.gr", ""))
    return GpuSample(
        t_ns=t_ns,
        index=index,
        name=row.get("name", ""),
        temp_c=parse_number(row.get("temperature.gpu", "")),
        power_w=parse_number(row.get("power.draw", "")),
        sm_mhz=parse_number(sm),
        mem_mhz=parse_number(row.get("clocks.mem", "")),
        util_gpu_pct=parse_number(row.get("utilization.gpu", "")),
        util_mem_pct=parse_number(row.get("utilization.memory", "")),
        mem_used_mib=parse_number(row.get("memory.used", "")),
        mem_total_mib=parse_number(row.get("memory.total", "")),
        pstate=pstate,
    )


def _missing_message(binary: str) -> str:
    if binary == "nvidia-smi":
        return "nvidia-smi is not on PATH"
    return "the program passed to --nvidia-smi could not be started"


class GpuSampler:
    """Background sampler. ``start`` returns False when no query works."""

    def __init__(self, binary: str = "nvidia-smi", interval_s: float = 0.5, timeout_s: float = 5.0):
        if interval_s < 0.1:
            raise ValueError("gpu interval must be at least 0.1 s")
        self.binary = binary
        self.interval_s = interval_s
        self.timeout_s = timeout_s
        self.fields: list[str] | None = None
        self.static: list[dict[str, str]] = []
        self.samples: list[GpuSample] = []
        self.error: str | None = None
        self._t0 = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self, t0: float) -> bool:
        self._t0 = t0
        try:
            self.fields = self._probe_fields()
        except FileNotFoundError:
            self.error = _missing_message(self.binary)
            return False
        except GpuQueryError as exc:
            self.error = str(exc)
            return False
        self._read_static()
        self._sample_once()
        self._thread = threading.Thread(
            target=self._loop,
            name="decodebench-gpu",
            daemon=True,
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + self.timeout_s + 1)
        if self.fields is not None:
            self._sample_once()

    def _probe_fields(self) -> list[str]:
        last = "nvidia-smi query failed"
        for fields in SAMPLE_FIELDS:
            try:
                text = _query(self.binary, fields, self.timeout_s)
                rows = parse_rows(text, fields)
            except GpuQueryError as exc:
                last = str(exc)
                continue
            if not rows:
                raise GpuQueryError("nvidia-smi returned no GPU rows")
            return list(fields)
        raise GpuQueryError(last)

    def _read_static(self) -> None:
        for fields in STATIC_FIELDS:
            try:
                text = _query(self.binary, fields, self.timeout_s)
                self.static = parse_rows(text, fields)
                return
            except (GpuQueryError, FileNotFoundError):
                continue
        self.static = []

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample_once()

    def _sample_once(self) -> None:
        if self.fields is None:
            return
        try:
            text = _query(self.binary, self.fields, self.timeout_s)
            rows = parse_rows(text, self.fields)
            t_ns = int(round((time.perf_counter() - self._t0) * NS))
            samples = [_row_to_sample(row, t_ns) for row in rows]
        except (GpuQueryError, FileNotFoundError, OSError) as exc:
            with self._lock:
                if self.error is None:
                    self.error = str(exc)[:200]
            return
        with self._lock:
            self.samples.extend(samples)

    def snapshot(self) -> tuple[list[GpuSample], list[dict[str, str]], list[str], str | None]:
        with self._lock:
            return list(self.samples), list(self.static), list(self.fields or []), self.error


def _series(values: list[float | None]) -> dict[str, float | None]:
    present = [value for value in values if value is not None]
    if not present:
        return {"min": None, "mean": None, "max": None}
    return {
        "min": min(present),
        "mean": sum(present) / len(present),
        "max": max(present),
    }


def aggregate(samples: list[GpuSample], static_rows: list[dict[str, str]]) -> list[dict]:
    """One record per GPU index, in index order."""
    static_by_index: dict[int, dict[str, str]] = {}
    for row in static_rows:
        try:
            static_by_index[int(row["index"])] = row
        except (KeyError, ValueError):
            continue
    by_index: dict[int, list[GpuSample]] = {}
    for sample in samples:
        by_index.setdefault(sample.index, []).append(sample)
    devices = []
    for index in sorted(by_index):
        group = by_index[index]
        static = static_by_index.get(index, {})
        pstates = sorted({sample.pstate for sample in group if sample.pstate})
        mem_total = _series([sample.mem_total_mib for sample in group])["max"]
        devices.append(
            {
                "index": index,
                "name": group[0].name,
                "driver_version": static.get("driver_version") or None,
                "compute_cap": static.get("compute_cap") or None,
                "samples": len(group),
                "temp_c": _series([sample.temp_c for sample in group]),
                "power_w": _series([sample.power_w for sample in group]),
                "sm_mhz": _series([sample.sm_mhz for sample in group]),
                "mem_mhz": _series([sample.mem_mhz for sample in group]),
                "util_gpu_pct": _series([sample.util_gpu_pct for sample in group]),
                "util_mem_pct": _series([sample.util_mem_pct for sample in group]),
                "mem_used_mib": _series([sample.mem_used_mib for sample in group]),
                "mem_total_mib": mem_total,
                "pstates": pstates,
            }
        )
    return devices

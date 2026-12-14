#!/usr/bin/env python3
"""Write examples/synthetic_trace.json.

The timestamps are invented so the slow tail is visible. They are not a
measurement from any GPU.
"""

from __future__ import annotations

import json
from pathlib import Path


def build() -> dict:
    # 8 warmup tokens at 20 ms, 6 s at 20 ms (50 tok/s), one 700 ms stall,
    # then 3 s at 20 ms again.
    decode_ms = [20.0] * 8 + [20.0] * 300 + [700.0] + [20.0] * 150
    return {
        "label": "Synthetic example. Not a hardware measurement.",
        "mode": "durations_ms",
        "model": "example",
        "ttft_ms": 250,
        "warmup_tokens": 8,
        "decode_ms": decode_ms,
    }


def main() -> None:
    path = Path(__file__).resolve().parent / "synthetic_trace.json"
    path.write_text(json.dumps(build()) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()

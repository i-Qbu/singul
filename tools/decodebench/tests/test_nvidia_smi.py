"""nvidia-smi parsing and sampling with a fake binary. No GPU required."""

from __future__ import annotations

import stat
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decodebench.nvidia_smi import (  # noqa: E402
    GpuSample,
    GpuSampler,
    aggregate,
    parse_number,
    parse_rows,
)
from decodebench.report import gpu_block as report_gpu_block  # noqa: E402


FAKE = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import sys
    query = ""
    for arg in sys.argv[1:]:
        if arg.startswith("--query-gpu="):
            query = arg.split("=", 1)[1]
    fields = query.split(",") if query else []
    if "utilization.gpu" in fields or "clocks.sm" in fields:
        sys.stderr.write("Field is not valid\\n")
        sys.exit(1)
    values = {
        "index": "0",
        "name": "Tesla P40",
        "temperature.gpu": "62",
        "power.draw": "[N/A]",
        "clocks.sm": "1303",
        "clocks.gr": "1180",
        "clocks.mem": "3615",
        "memory.used": "12000",
        "memory.total": "23040",
        "pstate": "P0",
        "driver_version": "550.54",
        "compute_cap": "6.1",
    }
    print(", ".join(values.get(field, "[N/A]") for field in fields))
    """
)


class ParserTests(unittest.TestCase):
    def test_na_and_not_supported(self):
        self.assertIsNone(parse_number("[N/A]"))
        self.assertIsNone(parse_number("[Not Supported]"))
        self.assertIsNone(parse_number(""))
        self.assertEqual(parse_number("150.25"), 150.25)

    def test_multi_gpu_row(self):
        text = "\n".join(
            [
                "0, Tesla P40, 61, 150.25, 1303, 3615, 97, 22, 8192, 23040, P0",
                "1, Tesla P100-PCIE-16GB, [N/A], [Not Supported], 1189, 715, 0, 0, 0, 16384, P8",
            ]
        )
        fields = [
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
        ]
        rows = parse_rows(text, fields)
        self.assertEqual(rows[0]["name"], "Tesla P40")
        self.assertEqual(rows[1]["name"], "Tesla P100-PCIE-16GB")
        self.assertIsNone(parse_number(rows[1]["power.draw"]))
        self.assertEqual(parse_number(rows[0]["power.draw"]), 150.25)

    def test_column_mismatch_raises(self):
        from decodebench.nvidia_smi import GpuQueryError

        with self.assertRaises(GpuQueryError):
            parse_rows("0, Tesla P40", ["index", "name", "temperature.gpu"])


class AggregateTests(unittest.TestCase):
    def test_min_mean_max_and_null_power(self):
        samples = [
            GpuSample(0, 0, "Tesla P40", 60, 140, 1303, 3615, 90, 10, 10000, 23040, "P0"),
            GpuSample(500_000_000, 0, "Tesla P40", 70, None, 900, 3615, 100, 20, 11000, 23040, "P0"),
            GpuSample(0, 1, "Tesla P100", None, None, None, None, None, None, 0, 16384, "P8"),
        ]
        devices = aggregate(samples, [{"index": "0", "driver_version": "550.54", "compute_cap": "6.1"}])
        self.assertEqual([device["index"] for device in devices], [0, 1])
        p40 = devices[0]
        self.assertEqual(p40["temp_c"]["min"], 60)
        self.assertEqual(p40["temp_c"]["max"], 70)
        self.assertEqual(p40["temp_c"]["mean"], 65)
        self.assertEqual(p40["power_w"]["mean"], 140)
        self.assertEqual(p40["driver_version"], "550.54")
        self.assertEqual(p40["compute_cap"], "6.1")
        self.assertIsNone(devices[1]["power_w"]["mean"])
        block = report_gpu_block(samples, [], ["index"], None)
        self.assertTrue(any("SM clock ranged" in note for note in block["notes"]))


class SamplerTests(unittest.TestCase):
    def test_fallback_query_and_missing_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nvidia-smi"
            path.write_text(FAKE, encoding="utf-8")
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
            sampler = GpuSampler(binary=str(path), interval_s=0.1, timeout_s=5)
            self.assertTrue(sampler.start(0.0))
            self.assertNotIn("utilization.gpu", sampler.fields)
            self.assertIn("clocks.gr", sampler.fields)
            sampler.stop()
            samples, static_rows, fields, error = sampler.snapshot()
            self.assertIsNone(error)
            self.assertGreaterEqual(len(samples), 1)
            self.assertEqual(samples[0].name, "Tesla P40")
            self.assertIsNone(samples[0].power_w)
            self.assertEqual(samples[0].sm_mhz, 1180)
            self.assertEqual(static_rows[0]["compute_cap"], "6.1")
            self.assertTrue(fields)

            missing = GpuSampler(binary=str(Path(tmp) / "missing"), interval_s=0.1)
            self.assertFalse(missing.start(0.0))
            self.assertIn("could not be started", missing.error)
            self.assertNotIn(str(tmp), missing.error)


if __name__ == "__main__":
    unittest.main()

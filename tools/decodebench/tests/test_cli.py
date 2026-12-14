"""CLI against a local mock server and a fake nvidia-smi. No GPU."""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
SECRET = "super-secret-bench-key"


def _sse(parts: list[str], usage: int | None) -> bytes:
    chunks = ['data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n']
    for part in parts:
        payload = json.dumps({"choices": [{"delta": {"content": part}}]})
        chunks.append(f"data: {payload}\n\n")
    if usage is not None:
        payload = json.dumps({"choices": [], "usage": {"completion_tokens": usage}})
        chunks.append(f"data: {payload}\n\n")
    chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode()


class _Plan:
    def __init__(self):
        self.body = _sse(["He", "llo", " ", "world"], usage=99)
        self.status = 200
        self.path = None
        self.auth = None
        self.requests = 0


def _handler(plan: _Plan):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            plan.path = self.path
            plan.auth = self.headers.get("Authorization")
            plan.requests += 1
            payload = plan.body if plan.status == 200 else b'{"error":"nope"}'
            if plan.status != 200:
                payload = b'{"error":"nope"}'
            self.send_response(plan.status)
            self.send_header("Content-Type", "text/event-stream" if plan.status == 200 else "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *args):
            return

    return Handler


def _serve(plan: _Plan):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(plan))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


FAKE_GPU = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import sys
    query = ""
    for arg in sys.argv[1:]:
        if arg.startswith("--query-gpu="):
            query = arg.split("=", 1)[1]
    fields = query.split(",")
    values = {
        "index": "0",
        "name": "Tesla P40",
        "temperature.gpu": "55",
        "power.draw": "148.2",
        "clocks.sm": "1303",
        "clocks.gr": "1303",
        "clocks.mem": "3615",
        "utilization.gpu": "96",
        "utilization.memory": "30",
        "memory.used": "8192",
        "memory.total": "23040",
        "pstate": "P0",
        "driver_version": "550.54",
        "compute_cap": "6.1",
    }
    print(", ".join(values.get(field, "[N/A]") for field in fields))
    """
)


def _run(args: list[str], env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop("DECODEBENCH_API_KEY", None)
    env.pop("OPENAI_API_KEY", None)
    env["PYTHONPATH"] = str(ROOT)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "decodebench", *args],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


class CliTests(unittest.TestCase):
    def test_help(self):
        result = _run(["--help"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("p05", result.stdout)

    def test_run_hides_api_key_and_records_gpu(self):
        plan = _Plan()
        server, thread = _serve(plan)
        try:
            port = server.server_address[1]
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "out"
                gpu = Path(tmp) / "nvidia-smi"
                gpu.write_text(FAKE_GPU, encoding="utf-8")
                gpu.chmod(gpu.stat().st_mode | stat.S_IEXEC)
                result = _run(
                    [
                        "run",
                        "--base-url",
                        f"http://127.0.0.1:{port}/v1",
                        "--model",
                        "local",
                        "--prompt",
                        "hello",
                        "--max-tokens",
                        "8",
                        "--api-key",
                        SECRET,
                        "--nvidia-smi",
                        str(gpu),
                        "--no-save-prompt",
                        "--out",
                        str(out),
                        "--quiet",
                    ]
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(plan.auth, f"Bearer {SECRET}")
                self.assertEqual(plan.path, "/v1/chat/completions")
                blob = (out / "results.json").read_text(encoding="utf-8")
                summary = (out / "summary.md").read_text(encoding="utf-8")
                self.assertNotIn(SECRET, blob)
                self.assertNotIn(SECRET, summary)
                self.assertNotIn(SECRET, result.stdout)
                self.assertNotIn(SECRET, result.stderr)
                doc = json.loads(blob)
                self.assertEqual(doc["runs"][0]["observed_chunks"], 4)
                self.assertEqual(doc["runs"][0]["prefill_tokens"], 1)
                self.assertEqual(doc["runs"][0]["scored_tokens"], 3)
                self.assertIn("completion_tokens=99", " ".join(doc["runs"][0]["notes"]))
                self.assertIsNone(doc["prompt"])
                self.assertEqual(doc["prompt_chars"], len("hello"))
                self.assertEqual(doc["endpoint"], f"http://127.0.0.1:{port}/v1/chat/completions")
                self.assertEqual(doc["runs"][0]["gpu"]["devices"][0]["name"], "Tesla P40")
                self.assertIn("Tesla P40", summary)
                self.assertIn("p05", summary)
                gpu_csv = (out / "gpu.csv").read_text(encoding="utf-8")
                self.assertIn("Tesla P40", gpu_csv)
                host = socket.gethostname()
                if len(host) >= 4:
                    self.assertNotIn(host, blob)
                self.assertNotIn(str(gpu), blob)
        finally:
            server.shutdown()
            thread.join(timeout=2)
            server.server_close()

    def test_http_error_and_require_gpu(self):
        plan = _Plan()
        plan.status = 401
        server, thread = _serve(plan)
        try:
            port = server.server_address[1]
            with tempfile.TemporaryDirectory() as tmp:
                result = _run(
                    [
                        "run",
                        "--base-url",
                        f"http://user:{SECRET}@127.0.0.1:{port}/v1",
                        "--model",
                        "local",
                        "--max-tokens",
                        "4",
                        "--no-gpu",
                        "--out",
                        str(Path(tmp) / "out"),
                        "--quiet",
                    ]
                )
                self.assertEqual(result.returncode, 3, result.stdout)
                self.assertIn("HTTP 401", result.stderr)
                self.assertNotIn(SECRET, result.stderr)
                missing = _run(
                    [
                        "run",
                        "--base-url",
                        f"http://127.0.0.1:{port}/v1",
                        "--model",
                        "local",
                        "--max-tokens",
                        "4",
                        "--nvidia-smi",
                        "/no/such/nvidia-smi",
                        "--require-gpu",
                        "--out",
                        str(Path(tmp) / "gpu-out"),
                        "--quiet",
                    ]
                )
                self.assertEqual(missing.returncode, 5, missing.stderr)
                self.assertNotIn("/no/such/nvidia-smi", missing.stderr)
        finally:
            server.shutdown()
            thread.join(timeout=2)
            server.server_close()

    def test_replay_command_and_refuses_nonempty_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            trace.write_text(
                json.dumps(
                    {
                        "label": "Synthetic example. Not a hardware measurement.",
                        "ttft_ms": 100,
                        "decode_ms": [100, 100, 100],
                        "warmup_tokens": 0,
                    }
                ),
                encoding="utf-8",
            )
            out = Path(tmp) / "out"
            result = _run(["replay", str(trace), "--out", str(out)])
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = (out / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Synthetic example. Not a hardware measurement.", summary)
            self.assertIn("No full window", summary)
            again = _run(["replay", str(trace), "--out", str(out)])
            self.assertEqual(again.returncode, 2)
            forced = _run(["replay", str(trace), "--out", str(out), "--force"])
            self.assertEqual(forced.returncode, 0, forced.stderr)

    def test_missing_nvidia_does_not_fail_the_run(self):
        plan = _Plan()
        server, thread = _serve(plan)
        try:
            port = server.server_address[1]
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "out"
                result = _run(
                    [
                        "run",
                        "--base-url",
                        f"http://127.0.0.1:{port}/v1",
                        "--model",
                        "local",
                        "--max-tokens",
                        "4",
                        "--nvidia-smi",
                        "/no/such/nvidia-smi",
                        "--out",
                        str(out),
                        "--quiet",
                    ]
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                summary = (out / "summary.md").read_text(encoding="utf-8")
                self.assertIn("could not be started", summary)
        finally:
            server.shutdown()
            thread.join(timeout=2)
            server.server_close()


if __name__ == "__main__":
    unittest.main()

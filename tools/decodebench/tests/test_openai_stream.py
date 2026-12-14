"""SSE parsing and request building. No listening server in this file."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decodebench.errors import UsageError  # noqa: E402
from decodebench.openai_stream import (  # noqa: E402
    build_body,
    chunks_from_events,
    endpoint_url,
    extract_text,
    iter_sse_payloads,
)
from decodebench.redact import public_url, scrub  # noqa: E402


class FakeResp:
    def __init__(self, lines: list[bytes]):
        self._lines = list(lines)
        self.reads = 0

    def readline(self) -> bytes:
        self.reads += 1
        if not self._lines:
            return b""
        return self._lines.pop(0)


def _chat_event(text: str) -> bytes:
    payload = json.dumps({"choices": [{"delta": {"content": text}}]})
    return f"data: {payload}\n".encode()


class ExtractTests(unittest.TestCase):
    def test_ignores_role_and_empty_content(self):
        self.assertIsNone(extract_text({"choices": [{"delta": {"role": "assistant"}}]}, False))
        self.assertIsNone(extract_text({"choices": [{"delta": {"content": ""}}]}, False))
        self.assertEqual(
            extract_text({"choices": [{"delta": {"content": "Hi"}}]}, False),
            "Hi",
        )
        self.assertEqual(extract_text({"choices": [{"text": "x"}]}, False), "x")
        self.assertEqual(extract_text({"content": "native"}, False), "native")
        self.assertIsNone(extract_text({"content": "think", "choices": []}, False))

    def test_reasoning_is_optional(self):
        obj = {"choices": [{"delta": {"reasoning_content": "hmm"}}]}
        self.assertEqual(extract_text(obj, content_only=False), "hmm")
        self.assertIsNone(extract_text(obj, content_only=True))


class StreamTests(unittest.TestCase):
    def test_counts_text_events_and_stops_early(self):
        lines = [
            b": keep-alive\n",
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
            b"\n",
            _chat_event("A"),
            b"\n",
            _chat_event("B"),
            b"\n",
            _chat_event("C"),
            b"\n",
            b"data: [DONE]\n",
            b"\n",
            _chat_event("D"),
            b"\n",
        ]
        resp = FakeResp(lines)
        events = iter_sse_payloads(resp)
        result = chunks_from_events(
            events,
            t0=0.0,
            max_chunks=2,
            max_seconds=None,
            content_only=False,
        )
        events.close()
        self.assertEqual(len(result.chunks), 2)
        self.assertEqual(result.stopped, "max_tokens")
        self.assertLess(resp.reads, len(lines))
        self.assertEqual(result.chunks[0].chars, 1)

    def test_usage_and_done(self):
        usage = json.dumps({"choices": [], "usage": {"completion_tokens": 4}})
        lines = [
            _chat_event("A"),
            b"\n",
            f"data: {usage}\n".encode(),
            b"\n",
            b"data: [DONE]\n",
            b"\n",
        ]
        result = chunks_from_events(
            iter_sse_payloads(FakeResp(lines)),
            t0=0.0,
            max_chunks=10,
            max_seconds=None,
            content_only=False,
        )
        self.assertEqual(len(result.chunks), 1)
        self.assertEqual(result.completion_tokens, 4)
        self.assertEqual(result.stopped, "done")

    def test_native_json_line(self):
        lines = [
            b'{"content":" Hello","tokens_predicted":1,"stop":false}\n',
            b'{"content":"","tokens_predicted":2,"stop":true}\n',
        ]
        result = chunks_from_events(
            iter_sse_payloads(FakeResp(lines)),
            t0=0.0,
            max_chunks=10,
            max_seconds=None,
            content_only=False,
        )
        self.assertEqual(len(result.chunks), 1)
        self.assertEqual(result.chunks[0].chars, len(" Hello"))
        self.assertEqual(result.completion_tokens, 2)


class RequestShapeTests(unittest.TestCase):
    def test_urls_and_body(self):
        self.assertEqual(
            endpoint_url("http://127.0.0.1:8080/v1", "chat"),
            "http://127.0.0.1:8080/v1/chat/completions",
        )
        self.assertEqual(
            endpoint_url("http://127.0.0.1:8080/v1/", "native"),
            "http://127.0.0.1:8080/completion",
        )
        body = build_body(
            api="chat",
            model="local",
            prompt="hi",
            system=None,
            max_tokens=8,
            temperature=0,
            seed=None,
            extra={"cache_prompt": False, "stream": False},
            include_usage=False,
        )
        self.assertTrue(body["stream"])
        self.assertFalse(body["cache_prompt"])
        self.assertNotIn("stream_options", body)
        with self.assertRaises(UsageError):
            build_body(
                api="native",
                model=None,
                prompt="hi",
                system="sys",
                max_tokens=8,
                temperature=0,
                seed=None,
                extra=None,
                include_usage=False,
            )

    def test_redaction(self):
        shown = public_url("http://user:super-secret-token@127.0.0.1:8080/v1?api_key=super-secret-token")
        self.assertEqual(shown, "http://127.0.0.1:8080/v1")
        self.assertNotIn("secret", shown)
        self.assertEqual(
            public_url("http://[::1]:8080/v1"),
            "http://[::1]:8080/v1",
        )
        self.assertEqual(scrub("key super-secret-token leaked", ["super-secret-token"]), "key [redacted] leaked")


if __name__ == "__main__":
    unittest.main()

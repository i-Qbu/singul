"""Strip secrets and host credentials before anything is stored or printed."""

from __future__ import annotations

import urllib.parse

from decodebench.errors import UsageError


def public_url(url: str) -> str:
    """Return scheme, host, port, and path. Drop userinfo and query."""
    parts = urllib.parse.urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise UsageError("endpoint must be an http or https URL with a host")
    host = parts.hostname
    if ":" in host:
        host = f"[{host}]"
    netloc = host if parts.port is None else f"{host}:{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path or "", "", ""))


def scrub(text: str, secrets: list[str]) -> str:
    """Replace exact secret strings. Short values are left alone."""
    out = text
    for secret in secrets:
        if secret and len(secret) >= 8:
            out = out.replace(secret, "[redacted]")
    return out

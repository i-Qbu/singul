"""The tool must stay free of host identity and of this repo's private notes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]

BANNED = (
    "IDEA-16",
    "second-order",
    "second order",
    "/home/",
    "gethostname",
    "platform.node",
    "bit-diff",
    "kl_agg",
)


class PrivacyTests(unittest.TestCase):
    def test_package_and_readme_stay_generic(self):
        files = list((ROOT / "decodebench").rglob("*.py"))
        readme = ROOT / "README.md"
        if readme.exists():
            files.append(readme)
        examples = ROOT / "examples"
        if examples.exists():
            files.extend(path for path in examples.rglob("*") if path.is_file())
        for path in files:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            for banned in BANNED:
                self.assertNotIn(banned, text, f"{banned} in {path.name}")
            self.assertNotIn("import singul", text.lower())


if __name__ == "__main__":
    unittest.main()

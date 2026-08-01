#!/usr/bin/env python3
"""
Run the voice (STT / TTS / streaming) test suite.

Usage (from repo root or package root):

  python agi_agents_package/tests/run_voice_tests.py
  python agi_agents_package/tests/run_voice_tests.py -v

Live API tests (optional):

  RUN_LIVE_AUDIO_TESTS=1 OPENAI_API_KEY=sk-... \\
    python agi_agents_package/tests/run_voice_tests.py --live
"""

from __future__ import annotations

import argparse
import os
import sys
import unittest
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
_PKG_ROOT = _TESTS_DIR.parent
_REPO_ROOT = _PKG_ROOT.parent

for p in (_PKG_ROOT, _REPO_ROOT, str(_TESTS_DIR)):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run agi-agents voice tests")
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose unittest output")
    parser.add_argument(
        "--live",
        action="store_true",
        help="also enable live API tests (requires OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--pattern",
        default="test_audio*.py test_agents_voice*.py",
        help="unittest discovery pattern(s), space-separated",
    )
    args = parser.parse_args(argv)

    if args.live:
        os.environ["RUN_LIVE_AUDIO_TESTS"] = "1"
        if not os.getenv("OPENAI_API_KEY"):
            print("ERROR: --live requires OPENAI_API_KEY", file=sys.stderr)
            return 2

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    patterns = args.pattern.split()
    for pattern in patterns:
        discovered = loader.discover(
            start_dir=str(_TESTS_DIR),
            pattern=pattern,
            top_level_dir=str(_PKG_ROOT),
        )
        suite.addTests(discovered)

    verbosity = 2 if args.verbose else 1
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    print()
    print(
        f"Ran {result.testsRun} tests  "
        f"failures={len(result.failures)}  "
        f"errors={len(result.errors)}  "
        f"skipped={len(result.skipped)}"
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

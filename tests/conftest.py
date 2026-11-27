# SPDX-License-Identifier: MIT
"""Test tiers, markers and selection shared by the whole suite.

Tiers are chosen with the PYSTAT_TIER environment variable (set by tools/test.py):

- ``quick`` (default): tests without the ``deep`` or ``external`` marker.
- ``deep``: quick plus ``deep`` tests; hypothesis runs ten times more examples, unseeded.
- ``all``: deep plus ``external`` tests (R or downloaded data).

``serial`` marks tests that must not share the machine with other test processes.
"""

import fnmatch
import os
import pathlib
import sys

import hypothesis
import pytest

TIER = os.environ.get("PYSTAT_TIER", "quick")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

hypothesis.settings.register_profile("quick", max_examples=100, derandomize=True, deadline=None)
hypothesis.settings.register_profile("deep", max_examples=1000, deadline=None)
hypothesis.settings.load_profile("quick" if TIER == "quick" else "deep")


def pytest_configure(config: pytest.Config) -> None:
    if TIER not in ("quick", "deep", "all"):
        raise pytest.UsageError(f"PYSTAT_TIER must be quick, deep or all, got {TIER!r}")
    config.addinivalue_line("markers", "deep: slow or exhaustive test, run in the deep tier")
    config.addinivalue_line("markers", "external: needs R or downloaded data, run in tier all")
    config.addinivalue_line("markers", "serial: must run alone, after the parallel stage")


def _selected(item: pytest.Item, patterns: list[str]) -> bool:
    if "external" in item.keywords and TIER != "all":
        return False
    if "deep" in item.keywords and TIER == "quick":
        return False
    if not patterns:
        return True
    for pattern in patterns:
        if any(c in pattern for c in "*?"):
            if fnmatch.fnmatchcase(item.nodeid, pattern):
                return True
        elif pattern in item.nodeid:
            return True
    return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    patterns = [p for p in os.environ.get("PYSTAT_MATCH", "").split("\x1f") if p]
    keep = [item for item in items if _selected(item, patterns)]
    dropped = [item for item in items if not _selected(item, patterns)]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = keep


def examples(n: int) -> int:
    """Return `n` in the quick tier and ten times `n` otherwise."""
    return n if TIER == "quick" else 10 * n

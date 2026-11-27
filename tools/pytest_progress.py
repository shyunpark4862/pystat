# SPDX-License-Identifier: MIT
"""A pytest plugin that draws one pystat progress bar for the whole run.

Loaded by tools/test.py with ``-p pytest_progress``. With pytest-xdist the bar is drawn by the
controlling process only.
"""

import pytest

from pystat.tqdm import Bar

_state: dict[str, object] = {"bar": None, "total": 0}


def _bar(config: pytest.Config) -> Bar | None:
    if hasattr(config, "workerinput"):
        return None
    bar = _state["bar"]
    return bar if isinstance(bar, Bar) else None


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    # Runs after every deselection, so the count is the number of tests that will run.
    is_controller = not hasattr(config, "workerinput")
    uses_workers = getattr(config.option, "numprocesses", None) not in (None, 0)
    if is_controller and not uses_workers and _state["bar"] is None and items:
        _state["bar"] = Bar(len(items), desc="tests", unit="test")


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node: object, ids: list[str]) -> None:
    if _state["bar"] is None and ids:
        _state["bar"] = Bar(len(ids), desc="tests", unit="test")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    bar = _state["bar"]
    if not isinstance(bar, Bar):
        return
    finished = report.when == "call" or (report.when == "setup" and not report.passed)
    if finished:
        bar.update()


def pytest_sessionfinish(session: pytest.Session) -> None:
    bar = _bar(session.config)
    if bar is not None:
        bar.close()

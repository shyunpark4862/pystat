# SPDX-License-Identifier: MIT
"""Progress bars."""

import io

import pytest

import pystat as pyst


def test_bar_summary_line_when_not_a_terminal():
    out = io.StringIO()
    with pyst.tqdm.Bar(total=4, desc="fit", file=out) as bar:
        for _ in range(4):
            bar.update()
    line = out.getvalue()
    assert line.count("\n") == 1
    assert line.startswith("fit: 100%|")
    assert "4/4" in line


def test_track_yields_items_unchanged():
    out = io.StringIO()
    assert list(pyst.tqdm.track(range(3), file=out)) == [0, 1, 2]
    assert "3/3" in out.getvalue()


def test_bar_unknown_total():
    out = io.StringIO()
    with pyst.tqdm.Bar(desc="read", unit="row", file=out) as bar:
        bar.update(5)
    assert "5 row" in out.getvalue()


def test_bar_rejects_negative_total():
    with pytest.raises(ValueError, match="total must be non-negative"):
        pyst.tqdm.Bar(total=-1)

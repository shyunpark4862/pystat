# SPDX-License-Identifier: MIT
"""Progress bars and the shared verbose levels."""

import io

import pytest

import pystat as pyst
from pystat._verbose import Progress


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


@pytest.mark.parametrize("level", [0, 1, 2])
def test_progress_levels(level):
    out = io.StringIO()
    with Progress("kmeans", level, total=2, file=out) as progress:
        progress.step("inertia 3.0")
        progress.step("inertia 2.5")
    text = out.getvalue()
    if level == 0:
        assert text == ""
    elif level == 1:
        assert "2/2" in text and text.count("\n") == 1
    else:
        assert text.splitlines()[1].startswith("kmeans step 2/2")
        assert text.splitlines()[1].endswith("inertia 2.5")


@pytest.mark.parametrize("bad, error", [(True, TypeError), (1.0, TypeError), (3, ValueError)])
def test_progress_rejects_bad_levels(bad, error):
    with pytest.raises(error, match="verbose must be 0, 1 or 2"):
        Progress("kmeans", bad)

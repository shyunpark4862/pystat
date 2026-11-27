# SPDX-License-Identifier: MIT
"""Warning classes, the message format and the ignore helper."""

import warnings

import pytest

import pystat as pyst
from pystat.warnings import emit


def test_hierarchy():
    for name in [
        "CastWarning",
        "ConvergenceWarning",
        "ConditioningWarning",
        "AccuracyWarning",
        "DataWarning",
    ]:
        assert issubclass(getattr(pyst.warnings, name), pyst.warnings.PystWarning)
    assert issubclass(pyst.warnings.PystWarning, UserWarning)


def test_emit_message_format():
    with pytest.warns(pyst.warnings.CastWarning) as record:
        emit(
            "astype",
            pyst.warnings.CastWarning,
            "values had a fractional part",
            3,
            1000,
            "and were truncated toward zero",
        )
    assert str(record[0].message) == (
        "astype: 3 of 1000 values had a fractional part and were truncated toward zero"
    )


def test_ignore_selected_and_all():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pyst.warnings.ignore(pyst.warnings.CastWarning):
            emit("f", pyst.warnings.CastWarning, "x", 1, 2, "y")
            emit("f", pyst.warnings.DataWarning, "x", 1, 2, "y")
        with pyst.warnings.ignore():
            emit("f", pyst.warnings.DataWarning, "x", 1, 2, "y")
    assert [w.category for w in caught] == [pyst.warnings.DataWarning]


def test_ignore_rejects_other_classes():
    with pytest.raises(TypeError, match="expected a pystat warning class"):
        with pyst.warnings.ignore(UserWarning):
            pass

# SPDX-License-Identifier: MIT
"""Warning classes and the ignore helper."""

import warnings

import pytest

import pystat as pyst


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


def test_ignore_selected_and_all():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pyst.warnings.ignore(pyst.warnings.CastWarning):
            warnings.warn("f: cast", pyst.warnings.CastWarning, stacklevel=1)
            warnings.warn("f: data", pyst.warnings.DataWarning, stacklevel=1)
        with pyst.warnings.ignore():
            warnings.warn("f: data", pyst.warnings.DataWarning, stacklevel=1)
    assert [w.category for w in caught] == [pyst.warnings.DataWarning]


def test_ignore_rejects_other_classes():
    with pytest.raises(TypeError, match="expected a pystat warning class"):
        with pyst.warnings.ignore(UserWarning):
            pass

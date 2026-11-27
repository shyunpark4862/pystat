# SPDX-License-Identifier: MIT
"""The string dtype: creation, storage, printing, casts, comparison, sorting and sets."""

import math
import warnings

import pytest
from hypothesis import given
from hypothesis import strategies as st

import pystat as pyst

TEXT = st.text(max_size=40)


def values(x):
    return [x[i] for i in range(x.size)] if x.ndim == 1 else None


@given(st.lists(TEXT, min_size=1, max_size=30))
def test_round_trip_through_arrays(items):
    a = pyst.array(items)
    assert a.dtype is pyst.string
    assert values(a) == items
    assert values(a.copy()) == items
    assert values(a[pyst.argsort(a)]) == sorted(items)


def test_views_and_copies_share_storage_safely():
    a = pyst.array(["a much longer string than twelve", "b"])
    b = a.copy()
    b[0] = "changed"
    assert a[0] == "a much longer string than twelve" and b[0] == "changed"
    v = a[::-1]
    a[1] = "another long string value here"
    assert v[0] == "another long string value here"


def test_mixing_strings_and_numbers_is_rejected():
    with pytest.raises(TypeError, match="mix strings and numbers"):
        pyst.array(["a", 1])
    with pytest.raises(TypeError):
        pyst.array(["a"]) + pyst.array(["b"])
    with pytest.raises(TypeError):
        _ = pyst.array(["a"]) == 1
    with pytest.raises(TypeError, match="only through astype"):
        pyst.array([1, 2], dtype=pyst.string)


def test_printing_quotes_like_python():
    assert repr(pyst.array(["a", "it's"])) == "pyst.array([   'a', \"it's\"], dtype=string)"
    assert "'\\n'" in repr(pyst.array(["\n"]))


def test_casts_follow_the_documented_rules():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f = pyst.array(["1.5", "x", " -inf "]).astype(pyst.float64)
        i = pyst.array(["3", "1e9", "-7"]).astype(pyst.int32)
        z = pyst.array(["1+2j", "(3-4J)", "2j", "5"]).astype(pyst.complex128)
        b = pyst.array(["True", "false", "no"]).astype(pyst.bool)
    assert f[0] == 1.5 and math.isnan(f[1]) and f[2] == -math.inf
    assert values(i) == [3, 0, -7]
    assert values(z) == [1 + 2j, 3 - 4j, 2j, 5 + 0j]
    assert values(b) == [True, False, False]
    assert len(caught) == 3
    assert values(pyst.array([0.1, 1e20]).astype(pyst.string)) == ["0.1", "1e+20"]
    assert values(pyst.array([1 + 2j]).astype(pyst.string)) == ["(1+2j)"]
    assert values(pyst.array([True]).astype(pyst.string)) == ["True"]


def test_comparison_is_code_point_order():
    a = pyst.array(["b", "a", "가", "Z"])
    assert values(a < "b") == [False, True, False, True]
    assert values(pyst.sort(a)) == ["Z", "a", "b", "가"]


def test_sets_and_search():
    s = pyst.array(["pear", "apple", "fig", "apple"])
    assert values(pyst.unique(s)) == ["apple", "fig", "pear"]
    assert values(pyst.isin(s, pyst.array(["fig", "kiwi"]))) == [False, False, True, False]
    assert values(pyst.set_union(s, pyst.array(["kiwi"]))) == ["apple", "fig", "kiwi", "pear"]
    assert values(pyst.set_intersection(s, pyst.array(["fig", "pear", "x"]))) == ["fig", "pear"]
    assert values(pyst.set_difference(s, pyst.array(["apple"]))) == ["fig", "pear"]
    assert values(pyst.searchsorted(pyst.array(["a", "c", "e"]), pyst.array(["b", "e"]))) == [1, 2]
    h = pyst.hash_values(s)
    assert h[1] == h[3] and h[0] != h[1]


def test_where_concat_and_full():
    a = pyst.where(pyst.array([True, False]), pyst.array(["first long string......"]), "second")
    assert values(a) == ["first long string......", "second"]
    assert values(
        pyst.concat([pyst.array(["x"]), pyst.array(["y long string beyond twelve"])])
    ) == [
        "x",
        "y long string beyond twelve",
    ]
    assert values(pyst.full((2,), "hi")) == ["hi", "hi"]
    assert values(pyst.zeros(2, dtype=pyst.string)) == ["", ""]

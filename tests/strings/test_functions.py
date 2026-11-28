# SPDX-License-Identifier: MIT
"""pystat.strings: element-wise text functions with Unicode semantics from utf8proc."""

import unicodedata

import pytest
from hypothesis import given
from hypothesis import strategies as st

import pystat as pyst

S = pyst.strings
TEXT = st.text(max_size=30)


def values(x):
    return [x[i] for i in range(x.size)]


@given(st.lists(TEXT, min_size=1, max_size=10))
def test_length_counts_code_points(items):
    assert values(S.length(pyst.array(items))) == [len(t) for t in items]
    assert values(S.length(pyst.array(items), unit="bytes")) == [len(t.encode()) for t in items]


@given(st.lists(TEXT, min_size=1, max_size=10), st.sampled_from(["NFC", "NFD", "NFKC", "NFKD"]))
def test_normalize_matches_unicode_forms(items, form):
    got = values(S.normalize(pyst.array(items), form=form))
    assert got == [unicodedata.normalize(form, t) for t in items]


def test_case_functions():
    x = pyst.array(["Straße", "ÉCOLE"])
    assert values(S.lower(x)) == ["straße", "école"]
    assert values(S.lower(x, fold=True)) == ["strasse", "école"]
    assert values(S.upper(pyst.array(["abc"]))) == ["ABC"]


def test_strip_and_pad():
    assert values(S.strip(pyst.array(["　 a \t"]))) == ["a"]
    assert values(S.strip(pyst.array(["xxaxx"]), chars="x", side="right")) == ["xxa"]
    assert values(S.pad(pyst.array(["ab", "가"]), 4, value="*")) == ["**ab", "***가"]
    with pytest.raises(ValueError, match="one character"):
        S.pad(pyst.array(["a"]), 3, value="ab")


def test_search_functions():
    x = pyst.array(["banana", "가나다나"])
    assert values(S.contains(x, "na")) == [True, False]
    assert values(S.count(x, "na")) == [2, 0]
    assert values(S.find(x, "a")) == [1, -1]
    assert values(S.find(pyst.array(["가나다나"]), "나", from_end=True)) == [3]
    assert values(S.starts_with(x, pyst.array(["ba", "다"]))) == [True, False]


def test_replace_slice_concat():
    x = pyst.array(["a-b-c"])
    assert values(S.replace(x, "-", "+")) == ["a+b+c"]
    assert values(S.replace(x, "-", "+", max_replacements=1)) == ["a+b-c"]
    assert values(S.slice(pyst.array(["한국어텍스트"]), start=1, stop=-1)) == ["국어텍스"]
    assert values(S.concat((pyst.array(["a", "b"]), "x"), separator="/")) == ["a/x", "b/x"]
    assert S.upper("abc") == "ABC"


def test_split_and_join_are_inverse():
    x = pyst.array(["a b  c", "", "d"])
    parts, offsets = S.split(x)
    assert values(parts) == ["a", "b", "c", "d"] and values(offsets) == [0, 3, 3, 4]
    assert values(S.join(parts, offsets, separator=" ")) == ["a b c", "", "d"]
    parts, offsets = S.split(pyst.array(["a,,b"]), separator=",")
    assert values(parts) == ["a", "", "b"]
    parts, _ = S.split(pyst.array(["a,b,c"]), separator=",", max_splits=1)
    assert values(parts) == ["a", "b,c"]

# SPDX-License-Identifier: MIT
"""The string dtype: creation, storage, printing, casts, comparison, sorting and sets."""

import math
import warnings

import numpy as np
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
    assert repr(pyst.array(["a", "it's"])) == "pyst.array([   'a', \"it's\"])"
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
    h = pyst.hash_values((s,))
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


def tricky_strings(n, seed=0):
    # Shared prefixes of every length, embedded and trailing NUL characters, long equal strings,
    # and enough elements to take the bucketed and partitioned paths.
    rng = np.random.default_rng(seed)
    pieces = ["", "\x00", "a", "a\x00", "ab", "abcdefgh", "abcdefghi", "é", "한국", "z" * 40]
    out = []
    for _ in range(n):
        k = rng.integers(1, 4)
        out.append("".join(pieces[j] for j in rng.integers(0, len(pieces), k)))
    return out


@pytest.mark.parametrize("n", [50, 40_000])
def test_sorting_and_distinct_values_of_many_strings(n):
    items = tricky_strings(n)
    x = pyst.array(items)
    order = sorted(range(n), key=lambda i: (items[i], i))
    assert values(pyst.argsort(x)) == order
    assert values(pyst.sort(x)) == sorted(items)
    first = list(dict.fromkeys(items))
    u, idx, inv, cnt = pyst.unique(
        x, order="first", return_indices=True, return_inverse=True, return_counts=True
    )
    assert values(u) == first
    assert values(idx) == [items.index(t) for t in first]
    assert values(inv) == [first.index(t) for t in items]
    assert values(cnt) == [items.count(t) for t in first]
    srt = sorted(first)
    u, inv = pyst.unique(x, return_inverse=True)
    assert values(u) == srt and values(inv) == [srt.index(t) for t in items]
    vocab = pyst.array(["a", "\x00", "abcdefghi", "z" * 40, "missing"])
    assert values(pyst.isin(x, vocab)) == [t in values(vocab) for t in items]
    assert values(pyst.searchsorted(pyst.sort(x), pyst.array(["a", "b"]))) == [
        sum(t < "a" for t in items),
        sum(t < "b" for t in items),
    ]


@pytest.mark.parametrize("n", [1, 10, 64, 65, 300])
def test_string_keys_rank_with_ties(n):
    # Up to 64 strings are ranked on the stack, more through the general sort.
    items = tricky_strings(n, seed=n)
    second = [i % 3 for i in range(n)]
    order = sorted(range(n), key=lambda i: (items[i], second[i], i))
    keys = (pyst.array(items), pyst.asarray(np.array(second)))
    assert values(pyst.lexical_argsort(keys)) == order
    k = n // 2
    assert values(pyst.partition(pyst.array(items), k))[k] == sorted(items)[k]


def test_comparisons_of_many_strings():
    items = tricky_strings(20_000, seed=1)
    others = tricky_strings(20_000, seed=2)
    x, y = pyst.array(items), pyst.array(others)
    for scalar in ["a", "ab", "abcdefghi", "z" * 40, "a\x00", ""]:
        assert values(x == scalar) == [t == scalar for t in items]
        assert values(x != scalar) == [t != scalar for t in items]
        assert values(x < scalar) == [t < scalar for t in items]
        assert values(scalar <= x) == [scalar <= t for t in items]
    assert values(x == y) == [p == q for p, q in zip(items, others, strict=True)]
    assert values(x > y) == [p > q for p, q in zip(items, others, strict=True)]
    # Pairs with equal heads (length and first four bytes), short and long, every third equal.
    rng = np.random.default_rng(3)
    parts = ["a", "abcd", "abcdefghijkl", "abcdefghijklm", "abcdXfghijklm", "é", "한국어텍스트"]
    a = ["".join(parts[i] for i in row) for row in rng.integers(0, len(parts), (5001, 2)).tolist()]
    b = ["".join(parts[i] for i in row) for row in rng.integers(0, len(parts), (5001, 2)).tolist()]
    b[::3] = a[::3]
    assert values(pyst.array(a) == pyst.array(b)) == [p == q for p, q in zip(a, b, strict=True)]
    assert values(pyst.array(a) != pyst.array(b)) == [p != q for p, q in zip(a, b, strict=True)]
    assert values(pyst.strings.length(pyst.array(a))) == [len(t) for t in a]
    assert values(x[::-1] >= y[::2].reshape((2, -1))[0].reshape(-1)[:1]) == [
        t >= others[0] for t in items[::-1]
    ]


def test_set_functions_of_strings_match_python_sets():
    rng = np.random.default_rng(4)
    words = ["a", "b", "ab", "abcdefghijklm", "abcdefghijklmn", "é", "한국어텍스트데이터", ""]
    key = str.encode
    for n, m in ((0, 5), (5, 0), (1, 1), (10, 30), (1000, 700), (20000, 30000)):
        a = ["".join(words[i] for i in row) for row in rng.integers(0, len(words), (n, 3)).tolist()]
        b = ["".join(words[i] for i in row) for row in rng.integers(0, len(words), (m, 3)).tolist()]
        x, y = pyst.array(a + ["x"])[:n], pyst.array(b + ["x"])[:m]
        common = sorted(set(a) & set(b), key=key)
        values_, a_index, b_index = pyst.set_intersection(x, y, return_indices=True)
        assert values(values_) == common
        assert np.asarray(a_index).tolist() == [a.index(s) for s in common]
        assert np.asarray(b_index).tolist() == [b.index(s) for s in common]
        assert values(pyst.set_difference(x, y)) == sorted(set(a) - set(b), key=key)
        assert values(pyst.set_union(x, y)) == sorted(set(a) | set(b), key=key)


def test_isin_of_short_and_long_vocabularies():
    rng = np.random.default_rng(5)
    words = ["a", "ab", "abc", "abcdefghijkl", "abcdefghijklm", "é", "한국어", "x" * 12, ""]
    texts = ["".join(words[i] for i in row) for row in rng.integers(0, 9, (20000, 2)).tolist()]
    for size in (0, 1, 3, 9, 40, 400):
        vocabulary = ["".join(words[i] for i in row) for row in rng.integers(0, 9, (size, 2))]
        for chosen in (vocabulary, [v for v in vocabulary if len(v.encode()) <= 12]):
            got = values(pyst.isin(pyst.array(texts), pyst.array(chosen + ["q"])[: len(chosen)]))
            assert got == [t in set(chosen) for t in texts]


def test_integer_text_reads_as_python_int():
    rng = np.random.default_rng(6)
    texts = [str(v) for v in rng.integers(-(10**18), 10**18, 3000).tolist()]
    for n in range(1, 21):
        texts += ["9" * n, "-" + "9" * n, "+" + "0" * n + "7", "1" * n + "x", "x" + "1" * n]
    texts += ["", "-", "+", "+-5", " 12", "12 ", "1_000", "١٢", "9223372036854775807"]
    texts += ["-9223372036854775808", "9223372036854775808", "00000000000000000000000000001"]

    def expected(t):
        body = t.strip()
        body = body[1:] if body.startswith("+") else body
        digits = body[1:] if body.startswith("-") else body
        if not digits or not all("0" <= c <= "9" for c in digits):
            return 0
        v = int(body)
        return v if -(2**63) <= v < 2**63 else 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = pyst.array(texts).astype(pyst.int64)
        small = pyst.array(texts).astype(pyst.int32)
    assert values(got) == [expected(t) for t in texts]
    assert values(small) == [v if -(2**31) <= v < 2**31 else 0 for v in map(expected, texts)]


def test_decimal_text_reads_correctly_rounded():
    rng = np.random.default_rng(4)
    texts = [repr(v) for v in rng.uniform(-1e6, 1e6, 2000).tolist()]
    scaled = rng.standard_normal(1000) * 10.0 ** rng.integers(-300, 300, 1000)
    texts += [repr(v) for v in scaled.tolist()]
    for _ in range(3000):
        digits = "".join(str(d) for d in rng.integers(0, 10, rng.integers(1, 20)))
        point = int(rng.integers(0, len(digits) + 1))
        texts.append(f"{digits[:point]}.{digits[point:]}e{int(rng.integers(-320, 310))}")
    texts += ["9007199254740993", "2.2250738585072014e-308", "1.7976931348623157e308", "-0.0"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = pyst.array(texts).astype(pyst.float64)
    for t, g in zip(texts, values(got), strict=True):
        ref = float(t)
        if math.isfinite(ref) and (ref == 0 or abs(ref) >= 2.2250738585072014e-308):
            assert math.copysign(1, g) == math.copysign(1, ref) and g == ref, t


def test_number_text_layout_does_not_depend_on_threads():
    before = pyst.get_num_threads()
    numbers = pyst.asarray(np.random.default_rng(5).uniform(-1e6, 1e6, 50_000)).copy()
    layouts = []
    for t in (1, 3, 10):
        pyst.set_num_threads(t)
        layouts.append(pyst._core.strings._layout(numbers.astype(pyst.string)))
    pyst.set_num_threads(before)
    assert layouts[1] == layouts[0] and layouts[2] == layouts[0]
    text = numbers.astype(pyst.string)
    assert [text[i] for i in range(0, 50_000, 997)] == [
        repr(numbers[i]) for i in range(0, 50_000, 997)
    ]


def test_float_text_is_the_shortest_round_trip():
    rng = np.random.default_rng(6)
    bits = rng.integers(0, 2**63, 20_000, dtype=np.uint64) | (
        rng.integers(0, 2, 20_000, dtype=np.uint64) << np.uint64(63)
    )
    numbers = bits.view(np.float64)
    numbers = numbers[np.isfinite(numbers)]
    extra = [2.0**k for k in range(-1074, 1024, 7)] + [10.0**k for k in range(-320, 309, 3)]
    extra += [5e-324, 1e16, 1e15, 0.0001, 123456789.0, -0.0]
    values_ = numbers.tolist() + extra
    text = pyst.asarray(np.array(values_)).copy().astype(pyst.string)
    assert [text[i] for i in range(text.size)] == [repr(v) for v in values_]


def test_concat_adopts_heaps_and_keeps_strings():
    a = pyst.array([f"first heap string number {k}" for k in range(1000)])
    b = pyst.array([f"second heap string number {k}" for k in range(1000)] + ["short"])
    joined = pyst.concat([a, b, a[::-1]])
    assert values(joined) == values(a) + values(b) + values(a)[::-1]
    big = pyst.array(["x" * 100] * 1000)
    small = pyst.concat([big[:1], b[:2]])
    assert values(small) == ["x" * 100] + values(b)[:2]

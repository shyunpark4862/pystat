# SPDX-License-Identifier: MIT
"""pystat.strings: element-wise text functions with Unicode semantics from utf8proc."""

import threading
import unicodedata

import numpy as np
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


@pytest.mark.parametrize("form", ["NFD", "NFKD"])
def test_decomposition_reorders_combining_marks(form):
    # Marks out of canonical order across code points (ạ́, ệ after a mark), within
    # one decomposition and after wide code points take the reordering path; the rest map code
    # point by code point.
    items = [
        "ạ́",
        "́ệ",
        "ệ̣",
        "ﬁ한국어 ǅ",
        "x\U0001d15ẹ́",
        "Ạ̊",
        "ᾅ̓",
        "plain ascii",
    ]
    assert values(S.normalize(pyst.array(items), form=form)) == [
        unicodedata.normalize(form, t) for t in items
    ]


def test_case_functions():
    x = pyst.array(["Straße", "ÉCOLE"])
    assert values(S.lower(x)) == ["straße", "école"]
    assert values(S.lower(x, fold=True)) == ["strasse", "école"]
    assert values(S.upper(pyst.array(["abc"]))) == ["ABC"]


def test_folding_works_code_point_by_code_point():
    points = [chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000]
    folded = values(S.lower(pyst.array(points), fold=True))
    # Folds to several code points, and one to three times its UTF-8 length.
    assert folded[0xDF] == "ss" and folded[0x390] == "ΐ"
    rng = np.random.default_rng(8)
    picks = rng.integers(0, len(points), (500, 30))
    texts = ["".join(points[i] for i in row) for row in picks.tolist()]
    got = values(S.lower(pyst.array(texts), fold=True))
    assert got == ["".join(folded[i] for i in row) for row in picks.tolist()]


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


@pytest.mark.parametrize("pattern", ["qzx", "aq", "q가", "the"])
def test_search_in_long_texts_at_every_position(pattern):
    # Patterns with a rare byte are searched for by that byte alone in windows of 128 bytes; the
    # decoys hold that byte without the pattern.
    texts = []
    for n in (130, 200, 300):
        for at in range(n - len(pattern) + 1):
            text = ("ab가 q " * 60)[:at] + pattern
            texts.append(text + ("x가q " * 60)[: max(n - len(text), 0)])
    texts += [("ab가 q " * 60)[:n] for n in range(100, 300, 7)]
    x = pyst.array(texts)
    assert values(S.find(x, pattern)) == [t.find(pattern) for t in texts]
    assert values(S.contains(x, pattern)) == [pattern in t for t in texts]
    assert values(S.count(x, pattern)) == [t.count(pattern) for t in texts]


NUMERIC_RESULTS = [
    ("length", lambda x, **o: S.length(x, **o), pyst.int64),
    ("length", lambda x, **o: S.length(x, unit="bytes", **o), pyst.int64),
    ("contains", lambda x, **o: S.contains(x, "e", **o), pyst.bool),
    ("starts_with", lambda x, **o: S.starts_with(x, "th", **o), pyst.bool),
    ("starts_with", lambda x, **o: S.starts_with(x, "München", **o), pyst.bool),
    ("ends_with", lambda x, **o: S.ends_with(x, "end ", **o), pyst.bool),
    ("ends_with", lambda x, **o: S.ends_with(x, pyst.array(["x"]), **o), pyst.bool),
    ("count", lambda x, **o: S.count(x, "a", **o), pyst.int64),
    ("find", lambda x, **o: S.find(x, "ß", **o), pyst.int64),
    ("find", lambda x, **o: S.find(x, "a", from_end=True, **o), pyst.int64),
]


@pytest.mark.parametrize("case", NUMERIC_RESULTS, ids=[c[0] for c in NUMERIC_RESULTS])
def test_numeric_results_take_out(case):
    name, call, dtype = case
    # More elements than one parallel block, so that several blocks write into out.
    x = pyst.array(corpus(5000))
    expected = call(x).to_numpy()
    out = pyst.zeros((5000,), dtype=dtype)
    assert call(x, out=out) is out
    assert out.to_numpy().tobytes() == expected.tobytes()
    wide = pyst.zeros((2, 5000), dtype=dtype)
    column = wide.T[:, 1]
    assert call(x, out=column) is column
    assert wide.to_numpy()[1].tobytes() == expected.tobytes() and not wide.to_numpy()[0].any()
    # The inputs are strings and out is numeric, so an out never shares memory with an input.
    with pytest.raises(ValueError, match=f"^{name}: out must have the result's shape and dtype"):
        call(x, out=pyst.zeros((4999,), dtype=dtype))
    other = pyst.int32 if dtype == pyst.int64 else pyst.uint8
    with pytest.raises(ValueError, match=f"^{name}: out must .* got shape \\(5000,\\) and dtype"):
        call(x, out=pyst.zeros((5000,), dtype=other))
    with pytest.raises(TypeError, match=f"^{name}: out must be a pystat.ndarray"):
        call(x, out=[0] * 5000)
    with pytest.raises(ValueError, match="read-only|not writeable"):
        call(x, out=pyst.broadcast_to(pyst.zeros((1,), dtype=dtype), (5000,)))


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
    r = S.split(pyst.array(["a,b"]), separator=",", max_splits=0)
    assert isinstance(r, S.results.Split) and values(r.values) == ["a,b"]
    assert values(r.offsets) == [0, 1]


def test_count_limits_are_none_or_at_least_zero():
    x = pyst.array(["a-b-c"])
    assert values(S.replace(x, "-", "+", max_replacements=0)) == ["a-b-c"]
    assert values(S.replace(x, "-", "+", max_replacements=None)) == ["a+b+c"]
    with pytest.raises(ValueError, match=r"^replace: max_replacements must be at least 0"):
        S.replace(x, "-", "+", max_replacements=-1)
    # None is no limit here, not a default.
    with pytest.raises(ValueError, match=r"^split: max_splits must be at least 0.*or None$"):
        S.split(x, separator="-", max_splits=-1)


def test_too_long_results_are_rejected_before_writing():
    # Each result would exceed the 4 GiB limit of one string; the check comes before the bytes
    # are written, so these return at once without touching that much memory.
    with pytest.raises(ValueError, match="pad: a result string would be longer than 4 GiB"):
        S.pad(pyst.array(["ab"]), 2**62 + 3, value="\U0001f600")
    with pytest.raises(ValueError, match="pad: a result string would be longer than 4 GiB"):
        S.pad(pyst.array(["ab"]), 2**33)
    with pytest.raises(ValueError, match="replace: a result string"):
        S.replace(pyst.array(["a" * 2**16]), "a", "b" * (2**16 + 1))
    with pytest.raises(ValueError, match="join: a result string"):
        S.join(pyst.array([""] * (2**20 + 1)), pyst.array([0, 2**20 + 1]), separator="s" * 2**12)


@pytest.mark.parametrize(
    "call",
    [
        lambda x: S.length(x, unit=1),
        lambda x: S.normalize(x, form=None),
        lambda x: S.strip(x, side=1),
        lambda x: S.pad(x, 3, side=b"left"),
        lambda x: S.pad(x, 3, value=0),
        lambda x: S.concat([x, x], separator=1),
        lambda x: S.split(x, separator=3),
        lambda x: S.join(*S.split(x), separator=1),
    ],
)
def test_option_of_the_wrong_type_is_a_type_error(call):
    with pytest.raises(
        TypeError, match=r"^\w+: ('\w+' must be a str|expected a str for '\w+'), got \w+; pass "
    ):
        call(pyst.array(["a b"]))


def test_argument_errors_name_the_function_and_parameter():
    with pytest.raises(TypeError, match=r"^concat: 'arrays' must be"):
        S.concat([pyst.array(["a"]), 1])
    with pytest.raises(TypeError, match=r"^concat: "):
        S.concat(pyst.array(["a"]))
    with pytest.raises(TypeError, match="join: offsets must be an int64 array, got dtype int32"):
        S.join(pyst.array(["a"]), pyst.array([0, 1], dtype="int32"))
    with pytest.raises(ValueError, match="join: offsets must be one-dimensional"):
        S.join(pyst.array(["a"]), pyst.array([[0, 1]]))


def test_kernels_read_strings_assigned_while_they_run():
    # Assignment from another thread appends heap blocks after a kernel took its snapshot of the
    # input's blocks (a string this long takes a block of its own); the kernel reads strings in
    # those blocks through the heap.
    x = pyst.array([f"a string long enough for the heap {k}" for k in range(200_000)])
    long = "é" * 300_000
    stop = threading.Event()

    def assign():
        for k in range(200):
            if stop.is_set():
                return
            x[(k * 7919) % x.size] = long

    worker = threading.Thread(target=assign)
    worker.start()
    try:
        # At least one pass, also when the worker finishes before this thread runs again.
        while True:
            lengths = S.length(x)
            S.upper(x)
            if not worker.is_alive():
                break
    finally:
        stop.set()
        worker.join()
    assert set(np.unique(np.asarray(lengths))) <= {35, 36, 37, 38, 39, 40, 41, 300_000}


THREADS = (1, 3, 10)
MIXED = st.text(alphabet=st.sampled_from(list("aZ zß é\tİıǅⱥɐ한😀　́")), max_size=40)


@pytest.fixture
def threads():
    before = pyst.get_num_threads()
    yield
    pyst.set_num_threads(before)


def corpus(n, seed=0):
    rng = np.random.default_rng(seed)
    words = ["the", "Of", "ÉCOLE", "straße", "한국어", "  ", "a" * 20, "x", "München", "\tend "]
    picks = rng.integers(0, len(words), (n, 4))
    return [" ".join(words[k] for k in row[: 1 + i % 4]) for i, row in enumerate(picks)]


@given(st.lists(MIXED, min_size=1, max_size=20))
def test_ascii_and_unicode_paths_agree(items):
    # Wrapping every string in ASCII letters moves it between the inline, ASCII and decoding
    # paths; the results must change only by the wrapped letters.
    x = pyst.array(items)
    y = pyst.array(["Ab" + t + "cD" for t in items])
    assert values(S.lower(y)) == ["ab" + t + "cd" for t in values(S.lower(x))]
    assert values(S.upper(y)) == ["AB" + t + "CD" for t in values(S.upper(x))]
    assert values(S.length(y)) == [len(t) + 4 for t in items]
    assert values(S.slice(y, start=2, stop=-2)) == items
    assert values(S.find(y, "cD", from_end=True)) == [len(t) + 2 for t in items]


POSITION = st.one_of(st.none(), st.integers(-20, 20))


@given(st.lists(MIXED, min_size=1, max_size=20), POSITION, POSITION)
def test_slice_matches_python(items, start, stop):
    # Short and long arrays: from 64 strings on, kernels read the heap through a snapshot.
    for x in (pyst.array(items), pyst.array(items * (1 + 64 // len(items)))):
        expected = [t[start:stop] for t in values(x)]
        assert values(S.slice(x, start=start, stop=stop)) == expected


def test_unchanged_and_substring_results_share_input_bytes():
    x = pyst.array(["a long lower-case string", "  padded long string value  ", "ÉCOLE AND MORE"])
    lowered = ["a long lower-case string", "  padded long string value  ", "école and more"]
    assert values(S.lower(x)) == lowered
    stripped = ["a long lower-case string", "padded long string value", "ÉCOLE AND MORE"]
    assert values(S.strip(x)) == stripped
    assert values(S.slice(x, start=2)) == [t[2:] for t in values(x)]
    parts, _ = S.split(x, separator=" ")
    assert values(parts) == [p for t in values(x) for p in t.split(" ")]
    # Results stay valid after their input is gone.
    y = S.strip(pyst.array(["   " + "z" * 40 + "   "]))
    assert y[0] == "z" * 40


def test_string_results_have_the_same_layout_at_every_thread_count(threads):
    texts = corpus(60_000)
    cases = {
        "lower": lambda x: S.lower(x),
        "upper": lambda x: S.upper(x),
        "fold": lambda x: S.lower(x, fold=True),
        "normalize": lambda x: S.normalize(x, form="NFKD"),
        "strip": lambda x: S.strip(x),
        "pad": lambda x: S.pad(x, 30, value="é"),
        "slice": lambda x: S.slice(x, start=1, stop=-1),
        "replace": lambda x: S.replace(x, "a", "[ä]"),
        "concat": lambda x: S.concat([x, x], separator="|"),
        "split": lambda x: S.split(x)[0],
        "join": lambda x: S.join(*S.split(x), separator="_"),
    }
    for name, f in cases.items():
        layouts = []
        for t in THREADS:
            pyst.set_num_threads(t)
            layouts.append(pyst._core.strings._layout(f(pyst.array(texts))))
        assert layouts[1] == layouts[0] and layouts[2] == layouts[0], name
    pyst.set_num_threads(10)
    x = pyst.array(texts)
    assert values(S.length(x)) == [len(t) for t in texts]
    assert values(S.strip(x)) == [t.strip(" \t") for t in texts]
    assert values(S.count(x, "a")) == [t.count("a") for t in texts]

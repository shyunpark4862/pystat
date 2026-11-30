# SPDX-License-Identifier: MIT
"""Benchmarks of string arrays and pystat.strings.

The comparators are the two fastest widely used columnar string engines: Arrow's compute kernels
(pyarrow) and Polars. NumPy's string functions are slower than both and are not included.
"""

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
from benchkit import Case

import pystat as pyst

S = pyst.strings
SIZES = [10, 10**4, 10**6]
ARROW = "Arrow's C++ compute kernels, the reference columnar string implementation"
POLARS = "Polars' string kernels on Arrow string views, the layout pystat uses"
REASONS = {"pyarrow": ARROW, "polars": POLARS}

_WORDS = (
    "the of and to in is was for on that with as by at from his her an were are which this be "
    "statistics numerical computing library array matrix vector function benchmark string "
    "café naïve straße résumé ÉCOLE 한국어 텍스트 데이터 München Ελλάδα"
).split()


def _texts(n, seed=1):
    g = np.random.default_rng(seed)
    pool = np.array(_WORDS, dtype=object)
    counts = g.integers(1, 6, n)
    picks = g.integers(0, len(_WORDS), int(counts.sum()))
    out = []
    k = 0
    for c in counts:
        out.append(" ".join(pool[picks[k : k + c]]))
        k += c
    # A few strings with surrounding blanks, so that strip has work to do.
    for i in range(0, n, 7):
        out[i] = "  " + out[i] + " "
    return out


def _columns(n):
    texts = _texts(n)
    return {
        "list": texts,
        "pystat": pyst.array(texts),
        "pyarrow": pa.array(texts, type=pa.string()),
        "polars": pl.Series(texts, dtype=pl.String),
    }


def _case(name, ours, arrow, polars, setup=_columns, sizes=SIZES):
    impls = {"pystat": lambda d: ours(d["pystat"])}
    reasons = {}
    if arrow is not None:
        impls["pyarrow"] = lambda d: arrow(d["pyarrow"])
        reasons["pyarrow"] = ARROW
    if polars is not None:
        impls["polars"] = lambda d: polars(d["polars"])
        reasons["polars"] = POLARS
    return Case(name=name, sizes=sizes, setup=setup, impls=impls, reasons=reasons)


def _function_cases():
    return [
        _case(
            "length",
            lambda x: lambda: S.length(x),
            lambda a: lambda: pc.utf8_length(a),
            lambda s: lambda: s.str.len_chars(),
        ),
        _case(
            "length out",
            lambda x: (lambda o: lambda: S.length(x, out=o))(pyst.zeros((x.size,), dtype="int64")),
            lambda a: lambda: pc.utf8_length(a),
            lambda s: lambda: s.str.len_chars(),
        ),
        _case(
            "length bytes",
            lambda x: lambda: S.length(x, unit="bytes"),
            lambda a: lambda: pc.binary_length(a),
            lambda s: lambda: s.str.len_bytes(),
        ),
        _case(
            "lower",
            lambda x: lambda: S.lower(x),
            lambda a: lambda: pc.utf8_lower(a),
            lambda s: lambda: s.str.to_lowercase(),
        ),
        _case(
            "upper",
            lambda x: lambda: S.upper(x),
            lambda a: lambda: pc.utf8_upper(a),
            lambda s: lambda: s.str.to_uppercase(),
        ),
        _case(
            "contains",
            lambda x: lambda: S.contains(x, "at"),
            lambda a: lambda: pc.match_substring(a, "at"),
            lambda s: lambda: s.str.contains("at", literal=True),
        ),
        _case(
            "starts_with",
            lambda x: lambda: S.starts_with(x, "th"),
            lambda a: lambda: pc.starts_with(a, "th"),
            lambda s: lambda: s.str.starts_with("th"),
        ),
        _case(
            "ends_with",
            lambda x: lambda: S.ends_with(x, "ing"),
            lambda a: lambda: pc.ends_with(a, "ing"),
            lambda s: lambda: s.str.ends_with("ing"),
        ),
        _case(
            "find",
            lambda x: lambda: S.find(x, "or"),
            lambda a: lambda: pc.find_substring(a, "or"),
            lambda s: lambda: s.str.find("or", literal=True),
        ),
        _case(
            "count",
            lambda x: lambda: S.count(x, "a"),
            lambda a: lambda: pc.count_substring(a, "a"),
            lambda s: lambda: s.str.count_matches("a", literal=True),
        ),
        _case(
            "replace",
            lambda x: lambda: S.replace(x, "the", "THE"),
            lambda a: lambda: pc.replace_substring(a, "the", "THE"),
            lambda s: lambda: s.str.replace_all("the", "THE", literal=True),
        ),
        _case(
            "slice",
            lambda x: lambda: S.slice(x, start=1, stop=6),
            lambda a: lambda: pc.utf8_slice_codeunits(a, 1, 6),
            lambda s: lambda: s.str.slice(1, 5),
        ),
        _case(
            "strip",
            lambda x: lambda: S.strip(x),
            lambda a: lambda: pc.utf8_trim_whitespace(a),
            lambda s: lambda: s.str.strip_chars(),
        ),
        _case(
            "pad",
            lambda x: lambda: S.pad(x, 24),
            lambda a: lambda: pc.utf8_lpad(a, 24),
            lambda s: lambda: s.str.pad_start(24),
        ),
        _case(
            "normalize NFKD",
            lambda x: lambda: S.normalize(x, form="NFKD"),
            lambda a: lambda: pc.utf8_normalize(a, "NFKD"),
            lambda s: lambda: s.str.normalize("NFKD"),
        ),
        _case(
            "split on blank",
            lambda x: lambda: S.split(x, separator=" "),
            lambda a: lambda: pc.split_pattern(a, " "),
            lambda s: lambda: s.str.split(" "),
        ),
    ]


def _pairs(n):
    d = _columns(n)
    other = _texts(n, seed=2)
    d["pystat2"] = pyst.array(other)
    d["pyarrow2"] = pa.array(other, type=pa.string())
    d["frame"] = pl.DataFrame({"a": d["polars"], "b": pl.Series(other, dtype=pl.String)})
    parts, offsets = S.split(d["pystat"], separator=" ")
    d["parts"] = (parts, offsets)
    d["lists"] = pc.split_pattern(d["pyarrow"], " ")
    d["polars_lists"] = d["polars"].str.split(" ")
    g = np.random.default_rng(3)
    picks = g.integers(0, n, n)
    d["picks"] = (pyst.asarray(picks).copy(), pa.array(picks), pl.Series(picks))
    numbers = g.uniform(-1e6, 1e6, n)
    d["numbers"] = (pyst.asarray(numbers).copy(), pa.array(numbers), pl.Series(numbers))
    texts = [repr(v) for v in numbers.tolist()]
    d["numeric_text"] = (pyst.array(texts), pa.array(texts), pl.Series(texts))
    vocabulary = _WORDS[::2]
    d["vocabulary"] = (pyst.array(vocabulary), pa.array(vocabulary), pl.Series(vocabulary))
    return d


def _binary_cases():
    return [
        Case(
            name="concat element-wise",
            sizes=SIZES,
            setup=_pairs,
            impls={
                "pystat": lambda d: lambda: S.concat([d["pystat"], d["pystat2"]], separator="-"),
                "pyarrow": lambda d: (
                    lambda: pc.binary_join_element_wise(d["pyarrow"], d["pyarrow2"], "-")
                ),
                "polars": lambda d: (
                    lambda: d["frame"].select(pl.concat_str(["a", "b"], separator="-"))
                ),
            },
            reasons=REASONS,
        ),
        Case(
            name="join split parts",
            sizes=SIZES,
            setup=_pairs,
            impls={
                "pystat": lambda d: lambda: S.join(*d["parts"], separator=" "),
                "pyarrow": lambda d: lambda: pc.binary_join(d["lists"], " "),
                "polars": lambda d: lambda: d["polars_lists"].list.join(" "),
            },
            reasons=REASONS,
        ),
        Case(
            name="equal to scalar",
            sizes=SIZES,
            setup=_columns,
            impls={
                "pystat": lambda d: lambda: d["pystat"] == "the",
                "pyarrow": lambda d: lambda: pc.equal(d["pyarrow"], "the"),
                "polars": lambda d: lambda: d["polars"] == "the",
            },
            reasons=REASONS,
        ),
        Case(
            name="less element-wise",
            sizes=SIZES,
            setup=_pairs,
            impls={
                "pystat": lambda d: lambda: d["pystat"] < d["pystat2"],
                "pyarrow": lambda d: lambda: pc.less(d["pyarrow"], d["pyarrow2"]),
                "polars": lambda d: lambda: d["frame"].select(pl.col("a") < pl.col("b")),
            },
            reasons=REASONS,
        ),
        Case(
            name="gather",
            sizes=SIZES,
            setup=_pairs,
            impls={
                "pystat": lambda d: lambda: d["pystat"][d["picks"][0]],
                "pyarrow": lambda d: lambda: d["pyarrow"].take(d["picks"][1]),
                "polars": lambda d: lambda: d["polars"].gather(d["picks"][2]),
            },
            reasons=REASONS,
        ),
        Case(
            name="concat arrays",
            sizes=SIZES,
            setup=_pairs,
            impls={
                "pystat": lambda d: lambda: pyst.concat([d["pystat"], d["pystat2"]]),
                "pyarrow": lambda d: lambda: pa.concat_arrays([d["pyarrow"], d["pyarrow2"]]),
                "polars": lambda d: (
                    lambda: pl.concat([d["frame"]["a"], d["frame"]["b"]], rechunk=True)
                ),
            },
            reasons=REASONS,
        ),
        Case(
            name="isin vocabulary",
            sizes=SIZES,
            setup=_pairs,
            impls={
                "pystat": lambda d: lambda: pyst.isin(d["pystat"], d["vocabulary"][0]),
                "pyarrow": lambda d: lambda: pc.is_in(d["pyarrow"], value_set=d["vocabulary"][1]),
                "polars": lambda d: lambda: d["polars"].is_in(d["vocabulary"][2]),
            },
            reasons=REASONS,
        ),
    ]


def _ordering_cases():
    return [
        _case(
            "sort",
            lambda x: lambda: pyst.sort(x),
            lambda a: lambda: a.sort(),
            lambda s: lambda: s.sort(),
        ),
        _case(
            "argsort",
            lambda x: lambda: pyst.argsort(x),
            lambda a: lambda: pc.sort_indices(a),
            lambda s: lambda: s.arg_sort(),
        ),
        _case(
            "unique sorted",
            lambda x: lambda: pyst.unique(x),
            lambda a: lambda: pc.unique(a).sort(),
            lambda s: lambda: s.unique().sort(),
        ),
        _case(
            "unique first appearance",
            lambda x: lambda: pyst.unique(x, order="first"),
            lambda a: lambda: pc.unique(a),
            lambda s: lambda: s.unique(maintain_order=True),
        ),
        _case(
            "unique codes",
            lambda x: lambda: pyst.unique(x, order="first", return_inverse=True),
            lambda a: lambda: pc.dictionary_encode(a),
            lambda s: lambda: s.cast(pl.Categorical),
        ),
        _case(
            "hash",
            lambda x: lambda: pyst.hash_values((x,)),
            None,
            lambda s: lambda: s.hash(),
        ),
    ]


def _cast_cases():
    return [
        Case(
            name="array from list",
            sizes=SIZES,
            setup=_columns,
            impls={
                "pystat": lambda d: lambda: pyst.array(d["list"]),
                "pyarrow": lambda d: lambda: pa.array(d["list"], type=pa.string()),
                "polars": lambda d: lambda: pl.Series(d["list"], dtype=pl.String),
            },
            reasons=REASONS,
        ),
        Case(
            name="float64 to string",
            sizes=SIZES,
            setup=_pairs,
            impls={
                "pystat": lambda d: lambda: d["numbers"][0].astype(pyst.string),
                "pyarrow": lambda d: lambda: pc.cast(d["numbers"][1], pa.string()),
                "polars": lambda d: lambda: d["numbers"][2].cast(pl.String),
            },
            reasons=REASONS,
        ),
        Case(
            name="string to float64",
            sizes=SIZES,
            setup=_pairs,
            impls={
                "pystat": lambda d: lambda: d["numeric_text"][0].astype(pyst.float64),
                "pyarrow": lambda d: lambda: pc.cast(d["numeric_text"][1], pa.float64()),
                "polars": lambda d: lambda: d["numeric_text"][2].cast(pl.Float64),
            },
            reasons=REASONS,
        ),
    ]


def cases() -> list[Case]:
    return _function_cases() + _binary_cases() + _ordering_cases() + _cast_cases()

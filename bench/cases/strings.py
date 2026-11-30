# SPDX-License-Identifier: MIT
"""Benchmarks of string arrays and pystat.strings.

The comparators are the two fastest widely used columnar string engines, Arrow's compute kernels
(pyarrow) and Polars, and NumPy's `np.strings` functions on `StringDType` arrays, the standard
array library's variable-width strings. Each case includes those of the three that offer the
function.
"""

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
from benchkit import Case, close, same_shape_and_dtype

import pystat as pyst

S = pyst.strings
SWEEP = [10, 10**3, 10**4, 10**5, 10**6, 10**7]
# Long texts hold about 600 bytes each: 10^6 of them are already about 0.6 GB per library.
LONG_SWEEP = SWEEP[:-1]
# Sorts, searches and sets of strings stop at 10^6: at 10^7 one call takes 2 to 36 seconds.
SORT_SWEEP = SWEEP[:-1]
STRING = np.dtypes.StringDType()
ARROW = "Arrow's C++ compute kernels, the reference columnar string implementation"
POLARS = "Polars' string kernels on Arrow string views, the layout pystat uses"
NUMPY = "np.strings on StringDType arrays, the standard array library's variable-width strings"
REASONS = {"pyarrow": ARROW, "polars": POLARS, "numpy": NUMPY}
# A pattern that no text contains, so that searches scan every byte.
ABSENT = "qzx"

_WORDS = (
    "the of and to in is was for on that with as by at from his her an were are which this be "
    "statistics numerical computing library array matrix vector function benchmark string "
    "café naïve straße résumé ÉCOLE 한국어 텍스트 데이터 München Ελλάδα"
).split()


def _rng(seed):
    return np.random.default_rng(seed)


def _arrow_texts(n, seed=1, words=(1, 6)):
    """n texts of words[0] to words[1] - 1 words, built with Arrow's kernels instead of a loop."""
    g = _rng(seed)
    counts = g.integers(words[0], words[1], n)
    offsets = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(counts, out=offsets[1:])
    picks = pa.array(_WORDS).take(pa.array(g.integers(0, len(_WORDS), int(offsets[-1]))))
    texts = pc.binary_join(pa.ListArray.from_arrays(pa.array(offsets), picks), " ")
    # Every seventh string with surrounding blanks, so that strip has work to do.
    blanks = np.zeros(n, dtype=bool)
    blanks[::7] = True
    padded = pc.binary_join_element_wise("  ", texts, " ", "")
    return pc.if_else(pa.array(blanks), padded, texts)


def _frame(texts, numpy=True):
    """The same strings in each library's own array."""
    values = texts.to_pylist()
    frame = {
        "list": values,
        "pystat": pyst.array(values),
        "pyarrow": texts,
        "polars": pl.from_arrow(texts),
    }
    if numpy:
        frame["numpy"] = np.array(values, dtype=STRING)
    return frame


def _columns(n):
    return _frame(_arrow_texts(n))


def _long_columns(n):
    # About 100 to 1000 bytes per text, where substring search changes algorithm.
    return _frame(_arrow_texts(n, words=(20, 180)), numpy=False)


def _checks(compare):
    return {} if compare is None else {"compare": compare[0], "compare_reason": compare[1]}


def _case(
    name, ours, arrow, polars, numpy=None, setup=_columns, sizes=SWEEP, reasons=None, compare=None
):
    impls = {"pystat": lambda d: ours(d["pystat"])}
    given = {}
    for key, factory in (("pyarrow", arrow), ("polars", polars), ("numpy", numpy)):
        if factory is not None:
            impls[key] = lambda d, f=factory, k=key: f(d[k])
            given[key] = (reasons or {}).get(key, REASONS[key])
    return Case(name=name, sizes=sizes, setup=setup, impls=impls, reasons=given, **_checks(compare))


# Comparisons of outputs that differ in form -----------------------------------------------------


def _strings(values):
    """Any library's string column as a list of str."""
    if isinstance(values, np.ndarray):
        return values.tolist()
    if hasattr(values, "to_pylist"):
        return values.to_pylist()
    if hasattr(values, "to_list"):
        return values.to_list()
    return values.to_numpy().tolist()


def _mapped(old, new):
    """Equal strings once `old` is replaced by `new` on both sides."""

    def compare(ours, theirs):
        a = [v.replace(old, new) for v in _strings(ours)]
        b = [v.replace(old, new) for v in _strings(theirs)]
        bad = sum(x != y for x, y in zip(a, b, strict=True))
        return f"{bad} of {len(a)} strings differ" if bad else None

    return compare


def _same_strings(ours, theirs):
    """Equal lists of strings, also when empty (an empty array converts without a string dtype)."""
    a, b = _strings(ours), _strings(theirs)
    return None if a == b else f"{len(a)} strings against {len(b)}, or different strings"


def _found(ours, theirs):
    """Code-point positions against NumPy, null for -1 against Polars, and only whether the
    pattern was found against Arrow, whose positions count bytes."""
    ours = np.asarray(ours)
    if isinstance(theirs, (pa.Array, pa.ChunkedArray)):
        return close()(ours >= 0, theirs.to_numpy(zero_copy_only=False) >= 0)
    if isinstance(theirs, pl.Series):
        theirs = theirs.fill_null(-1)
    return close()(ours, np.asarray(theirs))


def _parts(drop_empty):
    """pystat's Split(values, offsets) against a list column, optionally without empty parts."""

    def compare(ours, theirs):
        values, offsets = _strings(ours.values), np.asarray(ours.offsets).tolist()
        lists = [values[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
        expected = _strings(theirs)
        if drop_empty:
            expected = [[part for part in parts if part] for parts in expected]
        bad = sum(x != y for x, y in zip(lists, expected, strict=True))
        return f"{bad} of {len(lists)} lists differ" if bad else None

    return compare


def _decoded(ours, theirs):
    """The distinct values taken at the codes reproduce the input on both sides."""
    values, codes = _strings(ours[0]), np.asarray(ours[1]).tolist()
    if isinstance(theirs, pl.Series):
        expected = _strings(theirs.cast(pl.String))
    else:
        expected = _strings(theirs.dictionary.take(theirs.indices))
    decoded = [values[c] for c in codes]
    return None if decoded == expected else "the decoded codes differ from the input"


HASH = (same_shape_and_dtype, "Polars hashes with a different function: only shapes and dtypes")


FIND_REASONS = {
    "pyarrow": ARROW + "; its positions count bytes, not code points: only the cost compares",
    "polars": POLARS + "; it gives null rather than -1 where the pattern is absent",
}
UPPER_REASONS = {
    "polars": POLARS + "; it applies the full case mappings (ß to SS), pystat the simple ones: "
    "the results differ on such characters, the cost is comparable",
    "numpy": NUMPY + "; it applies the full case mappings (ß to SS), pystat the simple ones: "
    "the results differ on such characters, the cost is comparable",
}
FOLD = (
    "; it has no full case folding, so its lower case mapping is the closest equivalent "
    "(results differ where folding does, such as ß to ss)"
)
FOLD_REASONS = {"pyarrow": ARROW + FOLD, "polars": POLARS + FOLD, "numpy": NUMPY + FOLD}
NEGATIVE_SLICE = {
    "polars": POLARS + "; its slice takes an offset and a length, so strings shorter than five "
    "code points keep four instead of all but the last: the cost is comparable",
}
CONTAINS_NUMPY = {"numpy": NUMPY + "; np.strings has no contains, so find(...) >= 0 stands in"}


def _search_cases():
    result = []
    # NumPy only on short texts: on long ones its calls at 10^6 take 4 to 7 seconds.
    for suffix, setup, sizes, pattern, numpy in (
        ("", _columns, SWEEP, "at", True),
        (" long texts", _long_columns, LONG_SWEEP, "at", False),
        (" no match long texts", _long_columns, LONG_SWEEP, ABSENT, False),
    ):
        result += [
            _case(
                "contains" + suffix,
                lambda x, p=pattern: lambda: S.contains(x, p),
                lambda a, p=pattern: lambda: pc.match_substring(a, p),
                lambda s, p=pattern: lambda: s.str.contains(p, literal=True),
                (lambda x, p=pattern: lambda: np.strings.find(x, p) >= 0) if numpy else None,
                setup,
                sizes,
                CONTAINS_NUMPY,
            ),
            _case(
                "find" + suffix,
                lambda x, p=pattern: lambda: S.find(x, p),
                lambda a, p=pattern: lambda: pc.find_substring(a, p),
                lambda s, p=pattern: lambda: s.str.find(p, literal=True),
                (lambda x, p=pattern: lambda: np.strings.find(x, p)) if numpy else None,
                setup,
                sizes,
                FIND_REASONS,
                (_found, "Polars marks absence by null and Arrow counts bytes (see the reasons)"),
            ),
            _case(
                "replace" + suffix,
                lambda x, p=pattern: lambda: S.replace(x, p, "THE"),
                lambda a, p=pattern: lambda: pc.replace_substring(a, p, "THE"),
                lambda s, p=pattern: lambda: s.str.replace_all(p, "THE", literal=True),
                (lambda x, p=pattern: lambda: np.strings.replace(x, p, "THE")) if numpy else None,
                setup,
                sizes,
            ),
        ]
    return result


def _function_cases():
    return _search_cases() + [
        _case(
            "length",
            lambda x: lambda: S.length(x),
            lambda a: lambda: pc.utf8_length(a),
            lambda s: lambda: s.str.len_chars(),
            lambda x: lambda: np.strings.str_len(x),
        ),
        _case(
            "length out",
            lambda x: (lambda o: lambda: S.length(x, out=o))(pyst.zeros((x.size,), dtype="int64")),
            lambda a: lambda: pc.utf8_length(a),
            lambda s: lambda: s.str.len_chars(),
            lambda x: (lambda o: lambda: np.strings.str_len(x, out=o))(np.empty(x.size, np.intp)),
            reasons={
                "pyarrow": ARROW + "; it has no out=, so it allocates its result",
                "polars": POLARS + "; it has no out=, so it allocates its result",
                "numpy": NUMPY + ", with out=",
            },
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
            lambda x: lambda: np.strings.lower(x),
        ),
        _case(
            "lower fold",
            lambda x: lambda: S.lower(x, fold=True),
            lambda a: lambda: pc.utf8_lower(a),
            lambda s: lambda: s.str.to_lowercase(),
            lambda x: lambda: np.strings.lower(x),
            reasons=FOLD_REASONS,
            compare=(_mapped("ß", "ss"), "the comparators keep ß, which folding maps to ss"),
        ),
        _case(
            "upper",
            lambda x: lambda: S.upper(x),
            lambda a: lambda: pc.utf8_upper(a),
            lambda s: lambda: s.str.to_uppercase(),
            lambda x: lambda: np.strings.upper(x),
            reasons=UPPER_REASONS,
            compare=(
                _mapped("ẞ", "SS"),
                "pystat's simple mapping gives ẞ where the full one gives SS",
            ),
        ),
        _case(
            "starts_with",
            lambda x: lambda: S.starts_with(x, "th"),
            lambda a: lambda: pc.starts_with(a, "th"),
            lambda s: lambda: s.str.starts_with("th"),
            lambda x: lambda: np.strings.startswith(x, "th"),
        ),
        _case(
            "ends_with",
            lambda x: lambda: S.ends_with(x, "ing"),
            lambda a: lambda: pc.ends_with(a, "ing"),
            lambda s: lambda: s.str.ends_with("ing"),
            lambda x: lambda: np.strings.endswith(x, "ing"),
        ),
        _case(
            "count",
            lambda x: lambda: S.count(x, "a"),
            lambda a: lambda: pc.count_substring(a, "a"),
            lambda s: lambda: s.str.count_matches("a", literal=True),
            lambda x: lambda: np.strings.count(x, "a"),
        ),
        _case(
            "replace first",
            lambda x: lambda: S.replace(x, "the", "THE", max_replacements=1),
            lambda a: lambda: pc.replace_substring(a, "the", "THE", max_replacements=1),
            lambda s: lambda: s.str.replace("the", "THE", literal=True, n=1),
            lambda x: lambda: np.strings.replace(x, "the", "THE", count=1),
        ),
        _case(
            "slice",
            lambda x: lambda: S.slice(x, start=1, stop=6),
            lambda a: lambda: pc.utf8_slice_codeunits(a, 1, 6),
            lambda s: lambda: s.str.slice(1, 5),
            lambda x: lambda: np.strings.slice(x, 1, 6),
        ),
        _case(
            "slice negative",
            lambda x: lambda: S.slice(x, start=-5, stop=-1),
            lambda a: lambda: pc.utf8_slice_codeunits(a, -5, -1),
            lambda s: lambda: s.str.slice(-5, 4),
            lambda x: lambda: np.strings.slice(x, -5, -1),
            reasons=NEGATIVE_SLICE,
        ),
        _case(
            "strip",
            lambda x: lambda: S.strip(x),
            lambda a: lambda: pc.utf8_trim_whitespace(a),
            lambda s: lambda: s.str.strip_chars(),
            lambda x: lambda: np.strings.strip(x),
        ),
        _case(
            "strip chars",
            lambda x: lambda: S.strip(x, chars=" th"),
            lambda a: lambda: pc.utf8_trim(a, " th"),
            lambda s: lambda: s.str.strip_chars(" th"),
            lambda x: lambda: np.strings.strip(x, " th"),
        ),
        _case(
            "pad",
            lambda x: lambda: S.pad(x, 24),
            lambda a: lambda: pc.utf8_lpad(a, 24),
            lambda s: lambda: s.str.pad_start(24),
            lambda x: lambda: np.strings.rjust(x, 24),
        ),
        _case(
            "pad right",
            lambda x: lambda: S.pad(x, 24, side="right"),
            lambda a: lambda: pc.utf8_rpad(a, 24),
            lambda s: lambda: s.str.pad_end(24),
            lambda x: lambda: np.strings.ljust(x, 24),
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
            compare=(
                _parts(drop_empty=False),
                "pystat gives the parts and offsets, the comparators list columns",
            ),
        ),
        _case(
            "split on white space",
            lambda x: lambda: S.split(x),
            lambda a: lambda: pc.utf8_split_whitespace(a),
            lambda s: lambda: s.str.extract_all(r"\S+"),
            reasons={
                "pyarrow": ARROW + "; it also yields an empty part before leading and after "
                "trailing blanks, which the comparison drops",
                "polars": POLARS + "; it has no white-space split, so extract_all of runs of "
                "non-space (a regular expression) is the closest equivalent",
            },
            compare=(
                _parts(drop_empty=True),
                "pystat gives the parts and offsets, the comparators list columns; Arrow's empty "
                "parts at leading and trailing blanks are dropped",
            ),
        ),
    ]


def _pairs(n):
    d = _columns(n)
    other = _arrow_texts(n, seed=2)
    second = _frame(other)
    for key in ("pystat", "pyarrow", "polars", "numpy"):
        d[key + "2"] = second[key]
    d["frame"] = pl.DataFrame({"a": d["polars"], "b": d["polars2"]})
    parts, offsets = S.split(d["pystat"], separator=" ")
    d["parts"] = (parts, offsets)
    d["lists"] = pc.split_pattern(d["pyarrow"], " ")
    d["polars_lists"] = d["polars"].str.split(" ")
    g = _rng(3)
    picks = g.integers(0, n, n)
    d["picks"] = (
        pyst.asarray(picks).copy(),
        pa.array(picks),
        pl.Series(picks, dtype=pl.UInt32),
        picks,
    )
    numbers = g.uniform(-1e6, 1e6, n)
    integers = g.integers(-(10**12), 10**12, n)
    for key, values in (("numbers", numbers), ("integers", integers)):
        d[key] = (pyst.asarray(values).copy(), pa.array(values), pl.Series(values), values)
        text = pc.cast(pa.array(values), pa.string())
        listed = text.to_pylist()
        d[key + "_text"] = (
            pyst.array(listed),
            text,
            pl.from_arrow(text),
            np.array(listed, dtype=STRING),
        )
    vocabulary = _WORDS[::2]
    d["vocabulary"] = (
        pyst.array(vocabulary),
        pa.array(vocabulary),
        pl.Series(vocabulary),
        np.array(vocabulary, dtype=STRING),
    )
    return d


def _pair_case(name, impls, reasons=None, sizes=SWEEP, setup=_pairs, compare=None):
    given = {k: (reasons or {}).get(k, REASONS[k]) for k in impls if k != "pystat"}
    return Case(name=name, sizes=sizes, setup=setup, impls=impls, reasons=given, **_checks(compare))


def _binary_cases():
    return [
        _pair_case(
            "concat element-wise",
            {
                "pystat": lambda d: lambda: S.concat([d["pystat"], d["pystat2"]], separator="-"),
                "pyarrow": lambda d: (
                    lambda: pc.binary_join_element_wise(d["pyarrow"], d["pyarrow2"], "-")
                ),
                "polars": lambda d: (
                    lambda: d["frame"].select(pl.concat_str(["a", "b"], separator="-")).to_series()
                ),
                "numpy": lambda d: (
                    lambda: np.strings.add(np.strings.add(d["numpy"], "-"), d["numpy2"])
                ),
            },
            {"numpy": NUMPY + "; two calls of np.strings.add, its only concatenation"},
        ),
        _pair_case(
            "join split parts",
            {
                "pystat": lambda d: lambda: S.join(*d["parts"], separator=" "),
                "pyarrow": lambda d: lambda: pc.binary_join(d["lists"], " "),
                "polars": lambda d: lambda: d["polars_lists"].list.join(" "),
            },
        ),
        _pair_case(
            "equal to scalar",
            {
                "pystat": lambda d: lambda: d["pystat"] == "the",
                "pyarrow": lambda d: lambda: pc.equal(d["pyarrow"], "the"),
                "polars": lambda d: lambda: d["polars"] == "the",
                "numpy": lambda d: lambda: d["numpy"] == "the",
            },
            setup=_columns,
        ),
        _pair_case(
            "equal element-wise",
            {
                "pystat": lambda d: lambda: d["pystat"] == d["pystat2"],
                "pyarrow": lambda d: lambda: pc.equal(d["pyarrow"], d["pyarrow2"]),
                "polars": lambda d: lambda: d["polars"] == d["polars2"],
                "numpy": lambda d: lambda: d["numpy"] == d["numpy2"],
            },
        ),
        _pair_case(
            "less element-wise",
            {
                "pystat": lambda d: lambda: d["pystat"] < d["pystat2"],
                "pyarrow": lambda d: lambda: pc.less(d["pyarrow"], d["pyarrow2"]),
                "polars": lambda d: lambda: d["polars"] < d["polars2"],
                "numpy": lambda d: lambda: d["numpy"] < d["numpy2"],
            },
        ),
        _pair_case(
            "gather",
            {
                "pystat": lambda d: lambda: d["pystat"][d["picks"][0]],
                "pyarrow": lambda d: lambda: d["pyarrow"].take(d["picks"][1]),
                "polars": lambda d: lambda: d["polars"].gather(d["picks"][2]),
                "numpy": lambda d: lambda: d["numpy"][d["picks"][3]],
            },
            {"polars": POLARS + "; UInt32 indices, its native index type"},
        ),
        _pair_case(
            "concat arrays",
            {
                "pystat": lambda d: lambda: pyst.concat([d["pystat"], d["pystat2"]]),
                "pyarrow": lambda d: lambda: pa.concat_arrays([d["pyarrow"], d["pyarrow2"]]),
                "polars": lambda d: lambda: pl.concat([d["polars"], d["polars2"]], rechunk=True),
                "numpy": lambda d: lambda: np.concatenate([d["numpy"], d["numpy2"]]),
            },
        ),
        _pair_case(
            "isin vocabulary",
            {
                "pystat": lambda d: lambda: pyst.isin(d["pystat"], d["vocabulary"][0]),
                "pyarrow": lambda d: lambda: pc.is_in(d["pyarrow"], value_set=d["vocabulary"][1]),
                "polars": lambda d: lambda: d["polars"].is_in(d["vocabulary"][2]),
                "numpy": lambda d: lambda: np.isin(d["numpy"], d["vocabulary"][3]),
            },
        ),
    ]


def _sorted_pairs(n):
    d = _pairs(n)
    ordered = pyst.sort(d["pystat"])
    d["sorted"] = (ordered, pl.Series(ordered.to_numpy().tolist()), np.sort(d["numpy"]))
    return d


def _ordering_cases():
    return [
        _case(
            "sort",
            lambda x: lambda: pyst.sort(x),
            lambda a: lambda: a.sort(),
            lambda s: lambda: s.sort(),
            lambda x: lambda: np.sort(x),
            sizes=SORT_SWEEP,
        ),
        _case(
            "argsort",
            lambda x: lambda: pyst.argsort(x),
            lambda a: lambda: pc.sort_indices(a),
            lambda s: lambda: s.arg_sort(),
            lambda x: lambda: np.argsort(x, kind="stable"),
            reasons={"numpy": NUMPY + "; the stable argsort, pystat's ordering guarantee"},
            sizes=SORT_SWEEP,
        ),
        _case(
            "unique sorted",
            lambda x: lambda: pyst.unique(x),
            lambda a: lambda: pc.unique(a).sort(),
            lambda s: lambda: s.unique().sort(),
            lambda x: lambda: np.unique(x),
            sizes=SORT_SWEEP,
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
            compare=(_decoded, "each library numbers the distinct values its own way"),
        ),
        _case(
            "hash",
            lambda x: lambda: pyst.hash_values((x,)),
            None,
            lambda s: lambda: s.hash(),
            reasons={"polars": POLARS + "; a different hash function: only the cost compares"},
            compare=HASH,
        ),
        _pair_case(
            "hash two columns",
            {
                "pystat": lambda d: lambda: pyst.hash_values((d["pystat"], d["integers"][0])),
                "polars": lambda d: (
                    lambda: pl.DataFrame({"a": d["polars"], "b": d["integers"][2]}).hash_rows()
                ),
            },
            {
                "polars": POLARS + "; DataFrame.hash_rows (the frame wraps the two columns "
                "without a copy), a different hash function: only the cost compares",
            },
            compare=HASH,
        ),
        _pair_case(
            "searchsorted",
            {
                "pystat": lambda d: lambda: pyst.searchsorted(d["sorted"][0], d["pystat2"]),
                "polars": lambda d: lambda: d["sorted"][1].search_sorted(d["polars2"]),
                "numpy": lambda d: lambda: np.searchsorted(d["sorted"][2], d["numpy2"]),
            },
            setup=_sorted_pairs,
            sizes=SORT_SWEEP,
        ),
        _pair_case(
            "lexical_argsort string and int64 keys",
            {
                "pystat": lambda d: lambda: pyst.lexical_argsort((d["pystat"], d["integers"][0])),
                "pyarrow": lambda d: (
                    lambda: pc.sort_indices(
                        pa.table({"a": d["pyarrow"], "b": d["integers"][1]}),
                        sort_keys=[("a", "ascending"), ("b", "ascending")],
                    )
                ),
                "polars": lambda d: (
                    lambda: (
                        pl.DataFrame({"a": d["polars"], "b": d["integers"][2]})
                        .select(pl.arg_sort_by("a", "b", maintain_order=True))
                        .to_series()
                    )
                ),
                "numpy": lambda d: lambda: np.lexsort((d["integers"][3], d["numpy"])),
            },
            {
                "pyarrow": ARROW + "; sort_indices of a two-column table, a stable sort",
                "polars": POLARS + "; pl.arg_sort_by with maintain_order=True, a stable sort",
            },
            sizes=SORT_SWEEP,
        ),
    ] + [
        # NumPy is left out: on StringDType, intersect1d crashes (its quicksort of two sorted
        # halves overflows the stack) and setdiff1d takes minutes at 10^6.
        _pair_case(
            f"{name} strings",
            {
                "pystat": lambda d, f=ours: lambda: f(d["pystat"], d["pystat2"]),
                "polars": lambda d, f=theirs: lambda: f(d["polars"], d["polars2"]),
            },
            {
                "polars": POLARS + "; it has no set functions, so they are composed of unique, "
                "is_in and sort"
            },
            compare=(_same_strings, "a small sweep size can give an empty result"),
            sizes=SORT_SWEEP,
        )
        for name, ours, theirs in (
            ("set_intersection", pyst.set_intersection, _polars_intersection),
            ("set_union", pyst.set_union, _polars_union),
            ("set_difference", pyst.set_difference, _polars_difference),
        )
    ]


def _polars_intersection(a, b):
    distinct = a.unique()
    return distinct.filter(distinct.is_in(b)).sort()


def _polars_union(a, b):
    return pl.concat([a, b]).unique().sort()


def _polars_difference(a, b):
    distinct = a.unique()
    return distinct.filter(~distinct.is_in(b)).sort()


def _cast_cases():
    result = [
        _pair_case(
            "array from list",
            {
                "pystat": lambda d: lambda: pyst.array(d["list"]),
                "pyarrow": lambda d: lambda: pa.array(d["list"], type=pa.string()),
                "polars": lambda d: lambda: pl.Series(d["list"], dtype=pl.String),
                "numpy": lambda d: lambda: np.array(d["list"], dtype=STRING),
            },
            setup=_columns,
        ),
    ]
    for key, label, dtypes in (
        ("numbers", "float64", (pyst.float64, pa.float64(), pl.Float64, np.float64)),
        ("integers", "int64", (pyst.int64, pa.int64(), pl.Int64, np.int64)),
    ):
        result += [
            _pair_case(
                f"{label} to string",
                {
                    "pystat": lambda d, k=key: lambda: d[k][0].astype(pyst.string),
                    "pyarrow": lambda d, k=key: lambda: pc.cast(d[k][1], pa.string()),
                    "polars": lambda d, k=key: lambda: d[k][2].cast(pl.String),
                    "numpy": lambda d, k=key: lambda: d[k][3].astype(STRING),
                },
            ),
            _pair_case(
                f"string to {label}",
                {
                    "pystat": lambda d, k=key, t=dtypes[0]: lambda: d[k + "_text"][0].astype(t),
                    "pyarrow": lambda d, k=key, t=dtypes[1]: lambda: pc.cast(d[k + "_text"][1], t),
                    "polars": lambda d, k=key, t=dtypes[2]: lambda: d[k + "_text"][2].cast(t),
                    "numpy": lambda d, k=key, t=dtypes[3]: lambda: d[k + "_text"][3].astype(t),
                },
            ),
        ]
    return result


def cases() -> list[Case]:
    return _function_cases() + _binary_cases() + _ordering_cases() + _cast_cases()

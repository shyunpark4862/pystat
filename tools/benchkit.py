# SPDX-License-Identifier: MIT
"""The case model of the benchmarks; bench/cases/<module>.py builds its cases with it.

A case's outputs are checked before it is measured (docs/process.md 5.4, rule 7): `compare` takes
the output of pystat and that of one comparator and returns None when they agree, or a short
description of the difference. `close()` is the default; `same_shape_and_dtype` serves cases whose
values cannot agree, such as random sampling.

Each size is timed on several independently drawn inputs, cycled call by call (rule 4), so that
the branch predictor cannot learn one fixed input of a small size. A setup draws its random data
from `rng(seed)`, which gives variant 0 the stream of `seed` itself and variant k > 0 an
independent stream of the same distribution; shapes and work stay the same. `inputs()` builds
the variants of one size: enough that one pass over them holds `CYCLE_BYTES` (about 64K float64
values), at least `VARIANTS` and at most `MAX_VARIANTS`, so that a predictor cannot learn the
inputs of a small size either; `Case.variants` when the case sets a number; and one when the setup
draws nothing from `rng` (the variants would be equal) or when one input holds more than
`VARIANT_BYTES`: such data is far beyond what a predictor can learn, and the cycled copies would
not fit in the L2 cache (16 MiB) that holds a single input of that size.
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass, field

Compare = Callable[[object, object], "str | None"]


def _is_sparse(value) -> bool:
    return hasattr(value, "indptr") and hasattr(value, "nnz")


def _canonical_sparse(matrix):
    """A pystat or scipy sparse matrix as a canonical scipy CSR array: duplicates summed,
    indices sorted, explicit zeros removed."""
    import numpy as np
    import scipy.sparse as sp

    if not sp.issparse(matrix):
        if matrix.format not in ("csr", "csc"):
            matrix = matrix.asformat("csr")
        build = sp.csr_array if matrix.format == "csr" else sp.csc_array
        parts = (np.asarray(matrix.data), np.asarray(matrix.indices), np.asarray(matrix.indptr))
        matrix = build(parts, shape=tuple(matrix.shape))
    result = sp.csr_array(matrix, copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    return result


def _as_numpy(value):
    """`value` as a NumPy array; tuples, and lists that are not arrays, become tuples of
    converted elements."""
    import numpy as np

    if isinstance(value, tuple):
        return tuple(_as_numpy(v) for v in value)
    try:
        array = np.asarray(value)
    except TypeError, ValueError:
        if isinstance(value, list):
            return tuple(_as_numpy(v) for v in value)
        array = np.asarray(value.to_numpy())
    if array.dtype == object and isinstance(value, list):
        return tuple(_as_numpy(v) for v in value)
    return array


def _family(dtype) -> str:
    """The dtype classes that must agree: integer width is free, floating precision is not."""
    if dtype.kind in "fc":
        return f"{dtype.kind}{dtype.itemsize}"
    return {"i": "int", "u": "int", "b": "bool"}.get(dtype.kind, "string")


def _differences(ours, theirs, family: str, rtol: float, atol: float) -> str | None:
    import numpy as np

    if family == "string":
        bad = np.asarray(
            [a != b for a, b in zip(ours.ravel().tolist(), theirs.ravel().tolist(), strict=True)]
        )
    elif family in ("int", "bool"):
        bad = np.asarray(ours != theirs)
    else:
        bad = ~np.isclose(ours, theirs, rtol=rtol, atol=atol, equal_nan=True)
    count = int(np.count_nonzero(bad))
    if count == 0:
        return None
    text = f"{count} of {ours.size} values differ"
    if family[0] in "fc":
        with np.errstate(all="ignore"):
            error = np.abs(ours - theirs) / np.abs(theirs)
        text += f", largest relative error {float(np.nanmax(np.where(bad, error, 0.0))):.3g}"
    return text


def _compare(ours, theirs, rtol: float, atol: float, values: bool) -> str | None:
    if ours is None or theirs is None:
        if ours is theirs:
            return None
        return f"output {type(ours).__name__} against {type(theirs).__name__}"
    if _is_sparse(ours) or _is_sparse(theirs):
        if not (_is_sparse(ours) and _is_sparse(theirs)):
            return "sparse output against dense output"
        a, b = _canonical_sparse(ours), _canonical_sparse(theirs)
        if a.shape != b.shape:
            return f"shape {a.shape} against {b.shape}"
        if not values:
            # Stored values of different counts: only their dtypes are compared.
            return _compare(a.data[:0], b.data[:0], rtol, atol, values)
        if a.nnz != b.nnz or (a.indptr != b.indptr).any() or (a.indices != b.indices).any():
            return f"sparsity pattern differs ({a.nnz} against {b.nnz} stored values)"
        return _compare(a.data, b.data, rtol, atol, values)
    kinds = f"{type(ours).__name__} against {type(theirs).__name__}"
    ours, theirs = _as_numpy(ours), _as_numpy(theirs)
    opaque = [a for a in (ours, theirs) if not isinstance(a, tuple) and a.dtype == object]
    if any(a.ndim == 0 for a in opaque):
        return f"output {kinds} is not an array, tuple or sparse matrix; give the case a compare"
    if isinstance(ours, tuple) or isinstance(theirs, tuple):
        if not (isinstance(ours, tuple) and isinstance(theirs, tuple)) or len(ours) != len(theirs):
            lengths = [len(a) if isinstance(a, tuple) else "array" for a in (ours, theirs)]
            return f"output structure differs: {kinds} ({lengths[0]} against {lengths[1]})"
        for i, (a, b) in enumerate(zip(ours, theirs, strict=True)):
            problem = _compare(a, b, rtol, atol, values)
            if problem is not None:
                return f"element {i}: {problem}"
        return None
    if ours.shape != theirs.shape:
        return f"shape {ours.shape} against {theirs.shape}"
    family = _family(ours.dtype)
    if family != _family(theirs.dtype):
        return f"dtype {ours.dtype} against {theirs.dtype}"
    return _differences(ours, theirs, family, rtol, atol) if values else None


def close(rtol: float = 1e-6, atol: float = 0.0) -> Compare:
    """Equal shapes and dtype classes; floating values within `rtol` and `atol` (NaN equal to
    NaN), integers, booleans and strings exactly equal. Tuples are compared element by element,
    sparse matrices by their canonical components."""

    def compare(ours, theirs):
        return _compare(ours, theirs, rtol, atol, values=True)

    return compare


def same_shape_and_dtype(ours, theirs) -> str | None:
    """Equal shapes and dtype classes only, for outputs whose values cannot agree."""
    return _compare(ours, theirs, 0.0, 0.0, values=False)


DEFAULT_COMPARE = close()

VARIANTS = 8
MAX_VARIANTS = 64
CYCLE_BYTES = 1 << 19
VARIANT_BYTES = 1 << 20

_variant = 0
_drawn = False


def rng(seed: int):
    """The NumPy generator a case's setup draws its data from: the stream of `seed` for variant 0
    and an independent stream for each later variant of the input."""
    import numpy as np

    global _drawn
    _drawn = True
    return np.random.default_rng(seed if _variant == 0 else [seed, _variant])


def footprint(value) -> int:
    """An estimate of the bytes held by an input: its arrays, sparse matrices, frames, strings,
    and the containers and objects that hold them."""
    nbytes = getattr(value, "nbytes", None)
    if isinstance(nbytes, int):
        return nbytes
    if callable(getattr(value, "estimated_size", None)):
        return int(value.estimated_size())
    if _is_sparse(value):
        return sum(footprint(getattr(value, k)) for k in ("data", "indices", "indptr"))
    dtype = getattr(value, "dtype", None)
    if isinstance(getattr(value, "size", None), int) and hasattr(dtype, "itemsize"):
        return value.size * dtype.itemsize
    if isinstance(value, (str, bytes)):
        return len(value)
    if isinstance(value, dict):
        return sum(footprint(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        # Long lists of Python objects are estimated from their first elements.
        head = value[:64]
        total = sum(footprint(v) + 8 for v in head)
        return total * len(value) // max(1, len(head))
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return sum(footprint(v) for v in vars(value).values() if not callable(v))
    return sys.getsizeof(value)


@dataclass
class Case:
    """One benchmarked function over a sweep of input sizes.

    `setup(size)` builds the input outside the timed region; it is deterministic, so that every
    implementation can be given a fresh copy of the same input. Its random data comes from
    `rng(seed)`, which makes the variants of the input that the timing cycles through (see the
    module docstring). Each implementation is a factory
    that takes that input and returns a zero-argument callable to time. The key ``"pystat"`` is
    the implementation under test; every other key is a comparator and needs a one-line reason in
    `reasons` saying why it is the right comparison.

    `compare` checks pystat's output against each comparator's (see the module docstring); None
    means the outputs are not compared. Any `compare` other than the default needs a one-line
    `compare_reason`.

    `variants` sets the number of input variants instead of the automatic one, 1 for data that
    must not vary (a fixed matrix with a known answer); it needs a one-line `variants_reason`.
    """

    name: str
    sizes: list[int]
    setup: Callable[[int], object]
    impls: dict[str, Callable[[object], Callable[[], object]]]
    reasons: dict[str, str] = field(default_factory=dict)
    compare: Compare | None = DEFAULT_COMPARE
    compare_reason: str = ""
    variants: int | None = None
    variants_reason: str = ""

    def __post_init__(self) -> None:
        if "pystat" not in self.impls:
            raise ValueError(f"case {self.name!r} has no 'pystat' implementation")
        missing = [k for k in self.impls if k != "pystat" and k not in self.reasons]
        if missing:
            raise ValueError(f"case {self.name!r}: give a reason for comparators {missing}")
        if self.compare is not DEFAULT_COMPARE and not self.compare_reason:
            raise ValueError(f"case {self.name!r}: give a compare_reason for its compare")
        if self.variants is not None and not 1 <= self.variants <= MAX_VARIANTS:
            raise ValueError(f"case {self.name!r}: variants must be from 1 to {MAX_VARIANTS}")
        if self.variants is not None and not self.variants_reason:
            raise ValueError(f"case {self.name!r}: give a variants_reason for its variants")

    def input(self, size: int, variant: int = 0) -> object:
        """The input of one size; `variant` selects the stream of `rng`."""
        global _variant
        _variant = variant
        try:
            return self.setup(size)
        finally:
            _variant = 0

    def inputs(self, size: int) -> list:
        """The variants of the input of one size that the timing cycles through."""
        global _drawn
        _drawn = False
        first = self.input(size)
        nbytes = footprint(first)
        if not _drawn or self.variants == 1 or nbytes > VARIANT_BYTES:
            return [first]
        count = self.variants or min(MAX_VARIANTS, max(VARIANTS, -(-CYCLE_BYTES // max(1, nbytes))))
        return [first] + [self.input(size, k) for k in range(1, count)]


def threads() -> int:
    """The thread count of the running condition, for comparators that take it as an argument."""
    import pystat

    return pystat.get_num_threads()


def own(a):
    """A pystat copy of a NumPy array in pystat's own aligned buffer, so layouts match."""
    import pystat

    return pystat.asarray(a).copy()

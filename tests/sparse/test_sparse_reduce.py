# SPDX-License-Identifier: MIT
"""Reductions of sparse matrices against the same reductions of the dense matrix."""

import numpy as np
import pytest

import pystat as pyst

S = pyst.sparse
FUNCTIONS = ["sum", "mean", "var", "std", "min", "max", "argmin", "argmax", "any", "all"]


def matrices():
    rng = np.random.default_rng(0)
    for shape, density in [
        ((7, 5), 0.3),
        ((1, 9), 0.5),
        ((9, 1), 0.9),
        ((6, 6), 1.0),
        ((5, 4), 0.0),
        ((0, 3), 0.5),
    ]:
        x = rng.standard_normal(shape) * (rng.random(shape) < density)
        x[x > 1.5] = np.nan
        yield f"{shape}-float64", x
        yield f"{shape}-float32", x.astype(np.float32)
        yield f"{shape}-int64", np.nan_to_num(x * 3).round().astype(np.int64)
        yield f"{shape}-bool", np.nan_to_num(x) != 0
        yield f"{shape}-complex", x + 1j * np.roll(x, 1)
    # Infinities: a column with one infinity, one with both signs, one with an infinity and a NaN.
    x = rng.standard_normal((6, 4))
    x[1, 0] = np.inf
    x[2, 1], x[4, 1] = np.inf, -np.inf
    x[0, 2], x[3, 2] = -np.inf, np.nan
    yield "infinities-float64", x
    z = np.empty(x.shape, np.complex128)
    z.real, z.imag = x, np.roll(x, 1)
    yield "infinities-complex", z


def call(f, x, **kw):
    try:
        r = getattr(pyst, f)(x, **kw)
    except (TypeError, ValueError) as e:
        return type(e)
    return r.to_numpy() if isinstance(r, pyst.ndarray) else r


@pytest.mark.parametrize(("label", "x"), list(matrices()))
@pytest.mark.parametrize("f", FUNCTIONS)
def test_matches_dense(label, x, f):
    dense = pyst.asarray(x)
    for format in ("csr", "csc"):
        a = S.from_dense(dense, format=format)
        for axis in (None, 0, 1, (0, 1)):
            for keepdims in (False, True):
                for nan in (None,) if f in ("any", "all") else ("propagate", "omit", "raise"):
                    kw = {"axis": axis, "keepdims": keepdims}
                    if nan:
                        kw["nan"] = nan
                    if f in ("var", "std"):
                        kw["ddof"] = 1
                    want, got = call(f, dense, **kw), call(f, a, **kw)
                    if isinstance(want, type):
                        assert got is want, (format, kw)
                        continue
                    assert type(got) is type(want), (format, kw)
                    w, g = np.asarray(want), np.asarray(got)
                    assert g.dtype == w.dtype and g.shape == w.shape, (format, kw)
                    # Complex parts separately: one infinite part would make the difference NaN.
                    for gp, wp in (
                        [(g.real, w.real), (g.imag, w.imag)] if g.dtype.kind == "c" else [(g, w)]
                    ):
                        assert np.allclose(gp, wp, rtol=1e-12, atol=1e-14, equal_nan=True), (
                            format,
                            kw,
                        )


def test_implicit_zeros_count_as_observations():
    a = S.from_coordinates(
        pyst.asarray(np.array([0, 0])),
        pyst.asarray(np.array([0, 3])),
        pyst.asarray(np.array([4.0, 8.0])),
        (2, 4),
    )
    assert pyst.mean(a) == 1.5
    assert pyst.mean(a, axis=1).to_numpy().tolist() == [3.0, 0.0]
    assert pyst.min(a, axis=0).to_numpy().tolist() == [0.0, 0.0, 0.0, 0.0]
    assert pyst.argmin(a, axis=1).to_numpy().tolist() == [1, 0]
    assert pyst.sum(a != 0, axis=0).to_numpy().tolist() == [1, 0, 0, 1]


def test_complex_nan_order_matches_dense():
    # Complex nan values with an infinite or finite other part, among implicit zeros: the whole
    # matrix result is the first nan in C order, for both formats.
    nan, inf = float("nan"), float("inf")
    rows = [
        [0, 1j * nan, 1j, 0],
        [nan, complex(nan, inf), 1j * inf, 0],
        [0, complex(-inf, nan), 0, complex(nan, -inf)],
    ]
    x = np.array(rows, complex)
    for k in range(x.size + 1):
        y = x.copy().ravel()
        y[:k] = np.where(np.isnan(y[:k]), 0, y[:k])
        y = y.reshape(x.shape)
        dense = pyst.asarray(y)
        for format in ("csr", "csc"):
            a = S.from_dense(dense, format=format)
            for f in ("argmax", "argmin", "max", "min"):
                for axis in (None, 0, 1):
                    want, got = call(f, dense, axis=axis), call(f, a, axis=axis)
                    w, g = np.asarray(want), np.asarray(got)
                    assert np.array_equal(g.real, w.real, equal_nan=True), (f, format, axis, k)
                    assert np.array_equal(g.imag, w.imag, equal_nan=True), (f, format, axis, k)


def test_rejected():
    a = S.random((5, 5), 0.5)
    with pytest.raises(TypeError, match="to_dense"):
        pyst.prod(a)
    with pytest.raises(TypeError, match="weights"):
        pyst.mean(a, weights=pyst.full((5, 5), 1.0))
    with pytest.raises(TypeError, match="to_dense"):
        pyst.sum(a, axis=0, out=pyst.full(5, 0.0))

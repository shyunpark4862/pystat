# SPDX-License-Identifier: MIT
"""Integer-array and mask indexing, the @ operator and einsum."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import pystat as pyst


def values(x):
    return x.to_numpy().tolist()


def test_integer_array_indexing():
    x = pyst.arange(0, 10) * 10
    assert values(x[pyst.array([1, -1, 3])]) == [10, 90, 30]
    a = pyst.arange(0, 12).reshape((3, 4))
    assert a[pyst.array([0, 2])].shape == (2, 4)
    assert values(a[pyst.array([0, 2]), pyst.array([1, 3])]) == [1, 11]
    with pytest.raises(IndexError, match="out of bounds"):
        x[pyst.array([10])]
    with pytest.raises(TypeError, match="integer or bool"):
        x[pyst.array([1.0])]


def test_index_arrays_broadcast_and_place_like_the_rule_says():
    z = pyst.zeros((3, 4, 5))
    assert z[pyst.array([0, 1]), :, pyst.array([1, 2])].shape == (2, 4)
    assert z[:, pyst.array([0, 1]), pyst.array([1, 2])].shape == (3, 2)
    a = pyst.arange(0, 12).reshape((3, 4))
    assert a[pyst.array([[0], [2]]), pyst.array([1, 3])].shape == (2, 2)


def test_boolean_masks():
    x = pyst.arange(0, 6)
    assert values(x[x > 3]) == [4, 5]
    m = pyst.arange(0, 6).reshape((2, 3))
    assert values(m[m % 2 == 0]) == [0, 2, 4]
    with pytest.raises(IndexError, match="mask shape"):
        m[pyst.array([True, False, True])]


def test_scatter_assignment():
    x = pyst.zeros(5, dtype=pyst.int64)
    x[pyst.array([0, 0, 2])] = pyst.array([7, 8, 9])
    assert values(x) == [8, 0, 9, 0, 0]  # the last repeated index wins
    x[x == 0] = -1
    assert values(x) == [8, -1, 9, -1, -1]


@given(st.integers(1, 5), st.integers(1, 5), st.integers(1, 5))
def test_matmul_matches_reference(m, k, n):
    rng = np.random.default_rng(m * 100 + k * 10 + n)
    a, b = rng.standard_normal((m, k)), rng.standard_normal((k, n))
    got = (pyst.asarray(a) @ pyst.asarray(b)).to_numpy()
    assert np.allclose(got, a @ b, rtol=1e-12, atol=1e-12)


def test_matmul_shapes_and_dtypes():
    v = pyst.arange(0, 3)
    assert v @ v == 5
    assert (pyst.full((2, 3, 4), 1.0) @ pyst.full((4,), 2.0)).shape == (2, 3)
    i = pyst.array([[2**62, 1]], dtype=pyst.int64) @ pyst.array([[4], [1]], dtype=pyst.int64)
    assert values(i) == [[1]]  # wraps like integer multiplication
    with pytest.raises(ValueError, match="inner extents differ"):
        pyst.zeros((2, 3)) @ pyst.zeros((2, 3))


def test_einsum():
    a, b = pyst.arange(0, 6.0).reshape((2, 3)), pyst.arange(0, 12.0).reshape((3, 4))
    assert values(pyst.einsum("ij,jk->ik", (a, b))) == values(a @ b)
    assert pyst.einsum("ii", (pyst.eye(3),)) == 3.0
    assert pyst.einsum("ij->ji", (a,)).shape == (3, 2)
    assert values(
        pyst.einsum("i,i", (pyst.arange(0, 3), pyst.arange(0, 3))) * 1 + pyst.zeros(1)
    ) == [5.0]
    with pytest.raises(ValueError, match="extents"):
        pyst.einsum("ij,ij", (pyst.zeros((2, 2)), pyst.zeros((2, 3))))
    # The contraction order is always optimized; there is no option for it.
    with pytest.raises(TypeError, match="unknown keyword argument 'optimize'"):
        pyst.einsum("ij,jk->ik", (a, b), optimize=True)


EINSUM_FORMS = [
    ("ij,jk->ki", [(30, 40), (40, 50)]),
    ("ij,ij->i", [(7, 9), (7, 9)]),
    ("ij,ji->ij", [(7, 9), (9, 7)]),
    ("ijk->kj", [(3, 6, 5)]),
    ("i,j->ji", [(3,), (4,)]),
    ("j,ij->i", [(40,), (30, 40)]),
    ("bij,bjk->bki", [(10, 4, 3), (10, 3, 5)]),
    ("bij,bjk->ik", [(10, 4, 3), (10, 3, 5)]),
    ("abc,cbd->ad", [(3, 4, 5), (5, 4, 6)]),
    ("ij,kl->ijkl", [(3, 4), (5, 2)]),
    ("ii->i", [(40, 40)]),
    ("ijk,jl,kl->i", [(2, 6, 7), (6, 5), (7, 5)]),
    ("ij,jk->ik", [(3, 0), (0, 5)]),
    ("ij,jk->ik", [(70, 80), (80, 90)]),
    ("ij,jk,k->i", [(30, 40), (40, 50), (50,)]),
    ("iij,jk,kl,l->i", [(3, 3, 4), (4, 5), (5, 6), (6,)]),
    ("ab,bc,cd,de,ef,fg,gh,hi,ij->aj", [(3, 2)] + [(2, 2)] * 7 + [(2, 4)]),
    ("ia,ib,ic,id,ie,if,ig,ih->i", [(5, 2)] * 8),
    ("...ij,...jk->...ik", [(5, 1, 2, 3), (4, 3, 2)]),
    ("...ij,jk", [(3, 4, 2, 3), (3, 5)]),
    ("ij...,jk...->ik...", [(2, 3, 4), (3, 5, 1)]),
    ("...ii->...i", [(4, 3, 3)]),
    ("i...,i...", [(2, 1, 3), (2, 4, 1)]),
    ("Ab...,a", [(2, 1, 3), (2,)]),
    ("...i,...i,...i->...", [(2, 1, 3), (1, 4, 3), (3,)]),
    ("a...->...", [(3, 2, 2)]),
    ("ij->...ij", [(2, 3)]),
    ("...a,...b->...ab", [(0, 2), (1, 3)]),
]


@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "uint8", "complex128"])
@pytest.mark.parametrize(("subscripts", "shapes"), EINSUM_FORMS)
def test_einsum_forms(dtype, subscripts, shapes):
    # Every plan (reductions, batched products, loops, diagonals, searched and greedy orders of
    # several operands) on row-major and transposed operands.
    g = np.random.default_rng(len(subscripts))
    ops = []
    for s in shapes:
        a = g.integers(0 if dtype == "uint8" else -3, 4, s).astype(dtype)
        if dtype == "complex128":
            a = a + 1j * g.integers(-3, 4, s)
        ops.append(a)
    wide = "complex128" if dtype == "complex128" else "float64" if "float" in dtype else "int64"
    want = np.einsum(subscripts, *[o.astype(wide) for o in ops])
    for flipped in (False, True):
        given = [
            pyst.asarray(np.ascontiguousarray(o.T)).T if flipped and o.ndim > 1 else pyst.asarray(o)
            for o in ops
        ]
        got = pyst.einsum(subscripts, given)
        assert np.array_equal(got.to_numpy(), want)
        assert got.dtype.name == (
            dtype if dtype in ("float32", "float64", "complex128") else "int64"
        )


@pytest.mark.parametrize(
    "m, n, k",
    [
        (16, 2, 128),
        (64, 64, 64),
        (65, 33, 7),
        (3, 300, 200),
        (256, 256, 256),
        (200, 2, 31),
        (1, 64, 64),
        (64, 1, 64),
    ],
)
def test_transposed_left_matrix_gives_the_bits_of_a_copy(m, n, k):
    # A transposed float64 left operand goes to BLAS with the transpose flag; the bits must be
    # those of the product of its contiguous copy.
    g = np.random.default_rng(m * n * k)
    at = pyst.asarray(g.uniform(-2.0, 2.0, (k, m)))
    b = pyst.asarray(g.uniform(-2.0, 2.0, (k, n)))
    a = pyst.transpose(at, axis=(1, 0))
    copied = pyst.asarray(a.to_numpy().copy())
    assert (a @ b).to_numpy().tobytes() == (copied @ b).to_numpy().tobytes()

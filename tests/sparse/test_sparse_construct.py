# SPDX-License-Identifier: MIT
"""pystat.sparse construction, conversion and the SparseMatrix class, against scipy.sparse."""

import copy
import pickle

import numpy as np
import pytest
import scipy.sparse as ss

import pystat as pyst

S = pyst.sparse


def dense(a):
    return S.to_dense(a).to_numpy()


@pytest.fixture
def triplets():
    rng = np.random.default_rng(3)
    r = rng.integers(0, 30, 400)
    c = rng.integers(0, 20, 400)
    v = rng.standard_normal(400)
    return r, c, v


@pytest.mark.parametrize("format", ["csr", "csc"])
def test_from_coordinates_sums_duplicates_in_canonical_form(triplets, format):
    r, c, v = triplets
    a = S.from_coordinates(
        pyst.asarray(r), pyst.asarray(c), pyst.asarray(v), (30, 20), format=format
    )
    ref = (ss.csr_matrix if format == "csr" else ss.csc_matrix)((v, (r, c)), shape=(30, 20))
    ref.sum_duplicates()
    ref.sort_indices()
    assert a.format == format and a.shape == (30, 20) and a.ndim == 2
    assert a.nnz == ref.nnz
    assert np.array_equal(a.indptr.to_numpy(), ref.indptr)
    assert np.array_equal(a.indices.to_numpy(), ref.indices)
    assert np.allclose(a.data.to_numpy(), ref.data, rtol=1e-15, atol=1e-15)
    assert a.indices.dtype == pyst.int32 and a.indptr.dtype == pyst.int64


def test_duplicates_are_summed_in_input_order():
    v = np.array([1e16, 1.0, -1e16])
    a = S.from_coordinates(
        pyst.asarray(np.zeros(3, int)), pyst.asarray(np.zeros(3, int)), pyst.asarray(v), (1, 1)
    )
    assert a.data.to_numpy()[0] == (1e16 + 1.0) - 1e16


def test_from_coordinates_scalar_values_and_dtypes():
    r = pyst.asarray(np.array([0, 1, 1]))
    c = pyst.asarray(np.array([1, 0, 0]))
    a = S.from_coordinates(r, c, True, (2, 2))
    assert a.dtype == pyst.bool and dense(a).tolist() == [[False, True], [True, False]]
    b = S.from_coordinates(r, c, 2, (2, 2))
    assert b.dtype == pyst.int64 and dense(b).tolist() == [[0, 2], [4, 0]]
    e = S.from_coordinates(
        pyst.asarray(np.zeros(0, int)), pyst.asarray(np.zeros(0, int)), 1.0, (3, 4)
    )
    assert e.nnz == 0 and dense(e).shape == (3, 4)


def test_from_dense_and_back():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((13, 9)) * (rng.random((13, 9)) < 0.3)
    x[2, 3] = np.nan
    for format in ("csr", "csc"):
        a = S.from_dense(pyst.asarray(x), format=format)
        ref = ss.csr_matrix(x) if format == "csr" else ss.csc_matrix(x)
        assert a.nnz == ref.nnz
        assert np.array_equal(dense(a), x, equal_nan=True)
    z = (x + 1j * x).astype(np.complex64)
    assert np.array_equal(dense(S.from_dense(pyst.asarray(z))), z, equal_nan=True)
    assert np.array_equal(dense(S.from_dense(pyst.asarray(x).T)), x.T, equal_nan=True)


def test_transpose_format_and_copies(triplets):
    r, c, v = triplets
    a = S.from_coordinates(pyst.asarray(r), pyst.asarray(c), pyst.asarray(v), (30, 20))
    ref = dense(a)
    t = a.T
    assert t.format == "csc" and t.shape == (20, 30)
    assert np.array_equal(dense(t), ref.T)
    b = a.asformat("csc")
    assert b.format == "csc" and np.array_equal(dense(b), ref)
    assert np.array_equal(dense(b.asformat("csr")), ref)
    assert np.array_equal(b.asformat("csr").indices.to_numpy(), a.indices.to_numpy())
    f = a.astype(pyst.float32)
    assert f.dtype == pyst.float32 and np.allclose(dense(f), ref, rtol=1e-7)
    k = a.copy()
    k.data[0] = 99.0
    assert dense(a)[0].max() != 99.0 or ref.max() == 99.0


def test_data_is_writable_and_indices_are_read_only(triplets):
    r, c, v = triplets
    a = S.from_coordinates(pyst.asarray(r), pyst.asarray(c), pyst.asarray(v), (30, 20))
    a.data[0] = 5.0
    assert a.data.to_numpy()[0] == 5.0
    with pytest.raises(ValueError):
        a.indices[0] = 3
    with pytest.raises(ValueError):
        a.indptr[0] = 1


def test_coordinates_round_trip(triplets):
    r, c, v = triplets
    a = S.from_coordinates(
        pyst.asarray(r), pyst.asarray(c), pyst.asarray(v), (30, 20), format="csc"
    )
    rows, cols, values = S.coordinates(a)
    assert rows.dtype == pyst.int64 and cols.dtype == pyst.int64
    b = S.from_coordinates(rows, cols, values, (30, 20), format="csc")
    assert np.array_equal(dense(a), dense(b))
    assert np.all(np.diff(cols.to_numpy()) >= 0)


def test_from_components_checks_canonical_form():
    a = S.from_components(
        pyst.asarray(np.array([1.0, 2.0, 3.0])),
        pyst.asarray(np.array([0, 2, 1])),
        pyst.asarray(np.array([0, 2, 3])),
        (2, 3),
        format="csr",
    )
    assert dense(a).tolist() == [[1, 0, 2], [0, 3, 0]]
    with pytest.raises(ValueError, match="strictly increasing"):
        S.from_components(
            pyst.asarray(np.ones(2)),
            pyst.asarray(np.array([1, 1])),
            pyst.asarray(np.array([0, 2])),
            (1, 3),
            format="csr",
        )
    with pytest.raises(ValueError, match="outside"):
        S.from_components(
            pyst.asarray(np.ones(1)),
            pyst.asarray(np.array([3])),
            pyst.asarray(np.array([0, 1])),
            (1, 3),
            format="csr",
        )
    with pytest.raises(ValueError, match="entries"):
        S.from_components(
            pyst.asarray(np.ones(1)),
            pyst.asarray(np.array([0])),
            pyst.asarray(np.array([0, 1])),
            (2, 3),
            format="csr",
        )
    with pytest.raises(ValueError, match="decrease"):
        S.from_components(
            pyst.asarray(np.ones(1)),
            pyst.asarray(np.array([0])),
            pyst.asarray(np.array([0, 2, 1])),
            (2, 3),
            format="csr",
        )


def test_from_diagonals_matches_scipy():
    d = np.arange(1.0, 16.0).reshape(3, 5)
    for shape in ((5, 5), (4, 6), (6, 4)):
        offsets = np.array([0, 2, -1])
        a = S.from_diagonals(pyst.asarray(d), pyst.asarray(offsets), shape)
        lists = []
        for row, k in zip(d, offsets, strict=True):
            length = min(shape[0], shape[1] - k) if k >= 0 else min(shape[0] + k, shape[1])
            lists.append(row[:length])
        assert np.array_equal(dense(a), ss.diags(lists, offsets, shape=shape).toarray())
    eye = S.from_diagonals(pyst.full(4, 1.0), 0, (4, 4), format="csc")
    assert eye.format == "csc" and np.array_equal(dense(eye), np.eye(4))
    with pytest.raises(ValueError, match="repeated"):
        S.from_diagonals(pyst.asarray(d[:2]), pyst.asarray(np.array([1, 1])), (5, 5))
    with pytest.raises(ValueError, match="holds"):
        S.from_diagonals(pyst.full(3, 1.0), 0, (5, 5))


def test_random():
    g = pyst.random.Generator(5)
    a = S.random((200, 50), 0.1, rng=g)
    assert a.nnz == 1000 and a.dtype == pyst.float64
    v = a.data.to_numpy()
    assert v.min() >= 0 and v.max() < 1
    b = S.random((200, 50), 0.1, rng=pyst.random.Generator(5), format="csc")
    assert np.array_equal(dense(a), dense(b))
    c = S.random((10, 10), 0.5, dtype="complex64", rng=pyst.random.Generator(1))
    assert S.random((10, 10), 0.5, dtype=None).dtype == pyst.float64
    assert c.dtype == pyst.complex64 and c.nnz == 50
    assert S.random((10, 10), 1.0, rng=g).nnz == 100
    with pytest.raises(ValueError, match="density"):
        S.random((10, 10), 1.5)
    with pytest.raises(TypeError, match="floating"):
        S.random((10, 10), 0.5, dtype="int64")


def test_state_protocol(triplets):
    r, c, v = triplets
    a = S.from_coordinates(
        pyst.asarray(r), pyst.asarray(c), pyst.asarray(v), (30, 20), format="csc"
    )
    for protocol in (2, 5):
        b = pickle.loads(pickle.dumps(a, protocol=protocol))
        assert b.format == "csc" and np.array_equal(dense(a), dense(b))
    assert np.array_equal(dense(copy.deepcopy(a)), dense(a))
    assert "30 x 20, csc, float64" in repr(a)


def test_arrays_pickle():
    for x in (pyst.asarray(np.arange(12.0).reshape(3, 4)).T, pyst.array(["a", "bé", ""])):
        for protocol in (2, 5):
            y = pickle.loads(pickle.dumps(x, protocol=protocol))
            assert y.dtype == x.dtype and y.shape == x.shape
            assert y.to_numpy().tolist() == x.to_numpy().tolist()


def test_errors(triplets):
    r, c, v = triplets
    with pytest.raises(ValueError, match="outside the shape"):
        S.from_coordinates(pyst.asarray(r), pyst.asarray(c), pyst.asarray(v), (10, 20))
    with pytest.raises(ValueError, match="outside the shape"):
        S.from_coordinates(pyst.asarray(np.array([-1])), pyst.asarray(np.array([0])), 1.0, (2, 2))
    with pytest.raises(TypeError, match="integer"):
        S.from_coordinates(pyst.asarray(r * 1.0), pyst.asarray(c), pyst.asarray(v), (30, 20))
    with pytest.raises(TypeError, match="pystat.ndarray"):
        S.from_coordinates(list(r), pyst.asarray(c), pyst.asarray(v), (30, 20))
    with pytest.raises(ValueError, match="format"):
        S.from_dense(pyst.full((2, 2), 1.0), format="coo")
    with pytest.raises(TypeError, match="expected a str for 'format'"):
        S.from_dense(pyst.full((2, 2), 1.0), format=None)
    with pytest.raises(TypeError, match="density"):
        S.random((3, 3), True)
    with pytest.raises(ValueError, match="two-dimensional"):
        S.from_dense(pyst.full(3, 1.0))
    with pytest.raises(TypeError, match="SparseMatrix"):
        S.to_dense(pyst.full((2, 2), 1.0))
    with pytest.raises(TypeError, match="strings"):
        S.from_dense(pyst.array([["a"]]))
    a = S.from_dense(pyst.full((2, 2), 1.0))
    with pytest.raises(TypeError, match="truth value"):
        bool(a)
    with pytest.raises(ValueError, match="2\\^31"):
        S.from_coordinates(
            pyst.asarray(np.array([0])), pyst.asarray(np.array([0])), 1.0, (2**31, 1)
        )

# SPDX-License-Identifier: MIT
"""pyst.linalg.solve, least_squares and logdet with a sparse matrix."""

import numpy as np
import pytest
import scipy.sparse as ss

import pystat as pyst

S = pyst.sparse
L = pyst.linalg


def to_pyst(m, format="csc"):
    m = m.tocsc() if format == "csc" else m.tocsr()
    m.sum_duplicates()
    m.sort_indices()
    return S.from_components(
        pyst.asarray(m.data),
        pyst.asarray(m.indices),
        pyst.asarray(m.indptr.astype(np.int64)),
        m.shape,
        format=format,
    )


@pytest.fixture
def g():
    return (ss.random(100, 100, density=0.05, random_state=1) + ss.eye(100)).tocsc()


@pytest.mark.parametrize(
    "structure", ["general", "positive_definite", "symmetric", "hermitian", "lower", "upper"]
)
@pytest.mark.parametrize("format", ["csc", "csr"])
@pytest.mark.parametrize("transpose", [False, True])
def test_solve(g, structure, format, transpose):
    rng = np.random.default_rng(2)
    m = {
        "general": g,
        "positive_definite": (g @ g.T).tocsc(),
        "symmetric": (g + g.T - ss.eye(100) * 3).tocsc(),
        "hermitian": (g + g.T - ss.eye(100) * 3).tocsc(),
        "lower": ss.tril(g).tocsc(),
        "upper": ss.triu(g).tocsc(),
    }[structure]
    b = rng.standard_normal((100, 2))
    x = L.solve(
        to_pyst(m, format), pyst.asarray(b), structure=structure, transpose=transpose
    ).to_numpy()
    d = m.toarray()
    assert np.allclose((d.T if transpose else d) @ x, b, rtol=1e-9, atol=1e-9)


def test_triangular_reads_one_triangle(g):
    b = np.ones(100)
    x = L.solve(to_pyst(g), pyst.asarray(b), structure="lower").to_numpy()
    assert np.allclose(np.tril(g.toarray()) @ x, b)
    u = L.solve(to_pyst(g), pyst.asarray(b), structure="upper", unit_diagonal=True).to_numpy()
    assert np.allclose((np.triu(g.toarray(), 1) + np.eye(100)) @ u, b)
    with pytest.raises(pyst.LinAlgError, match="singular"):
        L.solve(
            to_pyst(ss.csc_matrix(np.array([[0.0, 0.0], [1.0, 1.0]]))),
            pyst.asarray(np.ones(2)),
            structure="lower",
        )


def test_complex_symmetric_uses_lu():
    rng = np.random.default_rng(3)
    r = ss.random(60, 60, density=0.1, random_state=4) * (1 + 2j)
    m = (r + r.T + ss.eye(60) * 3).tocsc()  # symmetric, not Hermitian
    b = rng.standard_normal(60) + 1j * rng.standard_normal(60)
    x = L.solve(to_pyst(m), pyst.asarray(b), structure="symmetric").to_numpy()
    assert np.allclose(m @ x, b)


def test_least_squares_and_logdet(g):
    rng = np.random.default_rng(5)
    w = (ss.random(60, 30, density=0.1, random_state=6) + ss.eye(60, 30)).tocsc()
    b = rng.standard_normal(60)
    r = L.least_squares(to_pyst(w), pyst.asarray(b))
    assert r.rank == 30
    assert np.allclose(r.x.to_numpy(), np.linalg.lstsq(w.toarray(), b, rcond=None)[0])
    wide = L.least_squares(to_pyst(w.T.tocsc()), pyst.asarray(b[:30]))
    assert np.allclose(wide.x.to_numpy(), np.linalg.lstsq(w.T.toarray(), b[:30], rcond=None)[0])
    ld = L.logdet(to_pyst(g))
    with np.errstate(all="ignore"):
        sign, exact = np.linalg.slogdet(g.toarray())
    assert ld.sign == sign and np.isclose(ld.log_abs_det, exact)
    singular = L.logdet(to_pyst(ss.csc_matrix(np.array([[1.0, 2.0], [2.0, 4.0]]))))
    assert singular.sign == 0.0 and singular.log_abs_det == -np.inf


def test_errors(g):
    w = to_pyst((ss.random(6, 3, density=0.5, random_state=7) + ss.eye(6, 3)).tocsc())
    with pytest.raises(ValueError, match="square"):
        L.solve(w, pyst.asarray(np.ones(6)))
    with pytest.raises(TypeError, match="method"):
        L.least_squares(w, pyst.asarray(np.ones(6)), method="svd")
    with pytest.raises(TypeError, match="rtol"):
        L.least_squares(w, pyst.asarray(np.ones(6)), rtol=1e-8)
    with pytest.raises(ValueError, match="unit_diagonal"):
        L.solve(to_pyst(g), pyst.asarray(np.ones(100)), unit_diagonal=True)
    with pytest.raises(ValueError, match="rows"):
        L.solve(to_pyst(g), pyst.asarray(np.ones(7)))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_matrix_is_an_error(bad):
    m = np.array([[2.0, 0.0, 0.0], [1.0, bad, 0.0], [0.0, 1.0, 4.0]])
    a = to_pyst(ss.csc_matrix(m))
    b = pyst.asarray(np.ones(3))
    for call in [
        lambda: L.logdet(a),
        lambda: L.solve(a, b),
        lambda: L.solve(a, b, structure="lower"),
        lambda: L.solve(a, b, structure="positive_definite"),
        lambda: S.factorize(a, kind="lu"),
        lambda: S.incomplete_factorize(a),
    ]:
        with pytest.raises(pyst.LinAlgError, match="nan or inf"):
            call()
    good = np.where(np.isfinite(m), m, 3.0)
    factor = S.factorize(to_pyst(ss.csc_matrix(good)), kind="lu")
    with pytest.raises(pyst.LinAlgError, match="nan or inf"):
        S.refactorize(factor, a)


@pytest.mark.parametrize(
    "structure", ["general", "positive_definite", "symmetric", "hermitian", "lower", "upper"]
)
def test_transpose_of_complex_input_is_the_conjugate_transpose(structure):
    # As for dense input: transpose=True solves a^H x = b.
    rng = np.random.default_rng(5)
    r = ss.random(50, 50, density=0.1, random_state=6) * (1 + 2j) + ss.random(
        50, 50, density=0.1, random_state=7
    )
    m = {
        "general": r + ss.eye(50) * 3,
        "positive_definite": r @ r.conj().T + ss.eye(50),
        "symmetric": r + r.T + ss.eye(50) * 3,
        "hermitian": r + r.conj().T + ss.eye(50) * 3,
        "lower": ss.tril(r) + ss.eye(50) * 3,
        "upper": ss.triu(r) + ss.eye(50) * 3,
    }[structure].tocsc()
    b = pyst.asarray(rng.standard_normal((50, 2)) + 1j * rng.standard_normal((50, 2)))
    x = L.solve(to_pyst(m), b, structure=structure, transpose=True).to_numpy()
    dense = L.solve(pyst.asarray(m.toarray()), b, structure=structure, transpose=True)
    assert np.allclose(x, dense.to_numpy(), atol=1e-12)
    assert np.allclose(m.conj().T @ x, b.to_numpy())

# SPDX-License-Identifier: MIT
"""pystat.sparse factorizations against the backward-error bounds of contracts/sparse.toml."""

import pathlib
import tomllib

import numpy as np
import pytest
import scipy.sparse as ss

import pystat as pyst

S = pyst.sparse
CONTRACT = tomllib.loads(
    (pathlib.Path(__file__).resolve().parents[2] / "contracts" / "sparse.toml").read_text()
)
DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


def eps(dtype) -> float:
    return float(np.finfo(dtype).eps)


def to_pyst(m, dtype, format="csc"):
    m = (m.tocsc() if format == "csc" else m.tocsr()).astype(dtype)
    m.sum_duplicates()
    m.sort_indices()
    return S.from_components(
        pyst.asarray(m.data),
        pyst.asarray(m.indices),
        pyst.asarray(m.indptr.astype(np.int64)),
        m.shape,
        format=format,
    )


def laplacian(g, dims):
    t = ss.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(g, g))
    eye = ss.eye(g)
    if dims == 2:
        return ss.kron(eye, t) + ss.kron(t, eye)
    return (
        ss.kron(ss.kron(eye, eye), t)
        + ss.kron(ss.kron(eye, t), eye)
        + ss.kron(ss.kron(t, eye), eye)
    )


def spd_matrices(dtype):
    rng = np.random.default_rng(5)
    complex_ = np.dtype(dtype).kind == "c"
    for n in (1, 2, 7, 40, 300, 4000):
        r = ss.random(n, n, density=min(1.0, 4.0 / n), random_state=rng)
        if complex_:
            r = r + 1j * ss.random(n, n, density=min(1.0, 4.0 / n), random_state=rng)
        yield (r @ r.conj().T + ss.eye(n) * 0.1).tocsc()
    for g, d in ((30, 2), (12, 3)):
        yield laplacian(g, d).tocsc()


def norm(x):
    x = np.abs(np.asarray(x))
    return float(x.max(initial=0.0)) if x.ndim == 1 else float(x.sum(axis=1).max(initial=0.0))


def cholesky_solve_errors():
    rng = np.random.default_rng(6)
    for dtype in DTYPES:
        for m in spd_matrices(dtype):
            n = m.shape[0]
            for format in ("csc", "csr"):
                f = S.factorize(to_pyst(m, dtype, format), kind="cholesky")
                b = rng.standard_normal((n, 2))
                if np.dtype(dtype).kind == "c":
                    b = b + 1j * rng.standard_normal((n, 2))
                b = b.astype(dtype)
                x = S.factor_solve(f, pyst.asarray(b)).to_numpy().astype(np.complex128)
                a = m.astype(dtype).astype(np.complex128)
                anorm = float(abs(a).sum(axis=1).max())
                r = a @ x - b
                yield norm(r) / ((anorm * norm(x) + norm(b)) * n * eps(dtype))


def cholesky_logdet_errors():
    for dtype in DTYPES:
        for m in spd_matrices(dtype):
            n = m.shape[0]
            if n > 1000:
                continue
            f = S.factorize(to_pyst(m, dtype), kind="cholesky")
            got = S.factor_logdet(f).logabsdet
            # numpy's slogdet raises spurious floating-point flags on this machine's LAPACK.
            with np.errstate(all="ignore"):
                exact = np.linalg.slogdet(m.astype(dtype).astype(np.complex128).toarray())[1]
            yield abs(got - exact) / (max(1.0, abs(exact)) * n * eps(dtype))


MEASURES = {
    "factor_solve_cholesky": cholesky_solve_errors,
    "factor_logdet_cholesky": cholesky_logdet_errors,
}


def measure(name) -> float:
    return max(MEASURES[name]())


@pytest.mark.parametrize("name", sorted(CONTRACT))
def test_meets_the_contract(name):
    assert measure(name) <= CONTRACT[name]["tolerance"]


if __name__ == "__main__":
    for name in MEASURES:
        print(name, measure(name))

# SPDX-License-Identifier: MIT
"""pystat.linalg: QR, SVD, eigenvalues, least squares, rank, pinv, norms, cond."""

import math
import os
import pathlib
import subprocess
import sys
import sysconfig

import numpy as np
import pytest

import pystat as pyst

L = pyst.linalg
ROOT = pathlib.Path(__file__).resolve().parents[2]
GUARD_MALLOC = "/usr/lib/libgmalloc.dylib"


def arr(x):
    return pyst.asarray(np.asarray(x))


@pytest.fixture
def rng():
    return np.random.default_rng(5)


def largest_is_positive(columns):
    for c in np.asarray(columns).T:
        j = int(np.argmax(np.abs(c)))
        assert c[j].imag == 0 and c[j].real > 0


def test_qr_modes(rng):
    a = rng.standard_normal((2, 6, 4))
    q, r = L.qr(arr(a))
    assert q.shape == (2, 6, 4) and r.shape == (2, 4, 4)
    assert np.allclose(q.to_numpy() @ r.to_numpy(), a)
    q, r = L.qr(arr(a), mode="complete")
    assert q.shape == (2, 6, 6) and r.shape == (2, 6, 4) and np.all(r.to_numpy()[:, 4:] == 0)
    assert L.qr(arr(a), mode="r").shape == (2, 4, 4)
    q, r, perm = L.qr(arr(a[0]), pivoting=True)
    d = np.abs(np.diag(r.to_numpy()))
    assert np.all(d[:-1] >= d[1:]) and np.allclose(
        q.to_numpy() @ r.to_numpy(), a[0][:, perm.to_numpy()]
    )
    r, perm = L.qr(arr(a[0]), mode="r", pivoting=True)
    assert isinstance(L.qr(arr(a[0]), mode="r", pivoting=True), pyst.linalg.results.RPivoted)
    with pytest.raises(ValueError, match="mode"):
        L.qr(arr(a), mode="economic")


# Shapes where Accelerate's sgeqrf or dgeqrf would write past its own scratch buffer
# (lapack::geqrf_overruns), with the dtype: tall, wide and square.
OVERRUN_SHAPES = [
    ("float64", 600, 300),
    ("float64", 300, 600),
    ("float64", 768, 1024),
    ("float32", 600, 600),
    ("float32", 1200, 448),
]

OVERRUN_SCRIPT = """
import numpy as np
import pystat as pyst
rng = np.random.default_rng(0)
for dtype, m, n in {shapes}:
    a = pyst.asarray(rng.standard_normal((m, n)).astype(dtype))
    pyst.linalg.qr(a)
    pyst.linalg.qr(a, mode="complete")
    pyst.linalg.qr(a.T)
print("done")
"""


@pytest.mark.parametrize("dtype, m, n", OVERRUN_SHAPES)
def test_qr_in_accelerate_overrun_band(dtype, m, n):
    # Under ASan these shapes faulted inside Accelerate before the workaround; here the results
    # are checked as at any other shape.
    a = np.random.default_rng(1).standard_normal((m, n)).astype(dtype)
    eps = np.finfo(dtype).eps
    for mode in ("reduced", "complete"):
        q, r = (x.to_numpy().astype(np.float64) for x in L.qr(arr(a), mode=mode))
        assert np.array_equal(r, np.triu(r))
        assert np.abs(q @ r - a).max() <= 4 * max(m, n) * eps * np.abs(a).max()
        assert np.abs(q.T @ q - np.eye(q.shape[1])).max() <= 4 * max(m, n) * eps
    r = L.qr(arr(a), mode="r").to_numpy()
    assert np.array_equal(r, L.qr(arr(a)).r.to_numpy())


@pytest.mark.skipif(
    os.environ.get("PYSTAT_BUILD") == "asan",
    reason="guard-page malloc cannot replace the sanitizer's allocator",
)
@pytest.mark.skipif(not os.path.exists(GUARD_MALLOC), reason="libgmalloc is not installed")
def test_qr_writes_no_byte_past_any_allocation():
    # libgmalloc ends every allocation at a guard page, so a write past the end of any block,
    # including the scratch buffers Accelerate allocates for itself, stops the child with
    # SIGSEGV instead of corrupting the heap silently.
    env = dict(os.environ, DYLD_INSERT_LIBRARIES=GUARD_MALLOC)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), sysconfig.get_paths()["purelib"]])
    # The framework launcher re-executes the interpreter without the preload.
    python = pathlib.Path(sys.base_prefix) / "Resources/Python.app/Contents/MacOS/Python"
    script = OVERRUN_SCRIPT.format(shapes=OVERRUN_SHAPES)
    result = subprocess.run(
        [str(python), "-c", script], env=env, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0 and "done" in result.stdout, (result.returncode, result.stderr)


def test_svd(rng):
    a = rng.standard_normal((3, 5, 7)) + 1j * rng.standard_normal((3, 5, 7))
    u, s, vh = L.svd(arr(a))
    assert u.shape == (3, 5, 5) and s.shape == (3, 5) and vh.shape == (3, 5, 7)
    assert s.dtype == pyst.float64
    assert np.allclose((u.to_numpy() * s.to_numpy()[:, None, :]) @ vh.to_numpy(), a)
    for m in u.to_numpy():
        largest_is_positive(m)
    u, s, vh = L.svd(arr(a[0]), full=True)
    assert u.shape == (5, 5) and vh.shape == (7, 7)
    assert np.allclose(L.svd(arr(a), vectors=False).to_numpy(), np.linalg.svd(a, compute_uv=False))
    with pytest.raises(pyst.LinAlgError, match="nan or inf"):
        L.svd(arr(np.array([[1.0, np.nan], [0.0, 1.0]])))


@pytest.mark.parametrize("shape", [(9, 9), (16, 16), (11, 24), (32, 13), (16, 32), (17, 17)])
def test_svd_small_jacobi(rng, shape):
    # Smaller sides 9 to 16 run Jacobi rotations in parallel order (odd sides pair one column
    # with nothing each round); (17, 17) is the first size past them.
    m, n = shape
    k = min(m, n)
    a = rng.standard_normal(shape)
    low = rng.standard_normal((m, 3)) @ rng.standard_normal((3, n))
    for x in (a, np.asfortranarray(a), low):
        for full in (False, True):
            u, s, vh = (y.to_numpy() for y in L.svd(arr(x), full=full))
            assert np.all(np.diff(s) <= 0)
            assert np.allclose((u[:, :k] * s) @ vh[:k], x, atol=1e-13 * np.abs(x).max())
            assert np.allclose(u.T @ u, np.eye(u.shape[1]), atol=1e-13)
            assert np.allclose(vh @ vh.T, np.eye(vh.shape[0]), atol=1e-13)
            assert np.allclose(s, np.linalg.svd(x, compute_uv=False), atol=1e-13 * s[0])
            largest_is_positive(u)


def test_eig_hermitian(rng):
    m = rng.standard_normal((6, 6))
    a = m + m.T
    w, v = L.eig(arr(a), structure="hermitian")
    assert np.all(np.diff(w.to_numpy()) >= 0) and w.dtype == pyst.float64
    assert np.allclose(a @ v.to_numpy(), v.to_numpy() * w.to_numpy())
    largest_is_positive(v.to_numpy())
    sub = L.eig(arr(a), structure="hermitian", index_range=(1, 3))
    assert np.allclose(sub.w.to_numpy(), w.to_numpy()[1:3])
    lo, hi = w.to_numpy()[1], w.to_numpy()[4]
    values = L.eig(arr(a), structure="hermitian", value_range=(lo, hi), vectors=False).to_numpy()
    assert np.allclose(values, w.to_numpy()[2:5])
    with pytest.raises(ValueError, match="single matrix"):
        L.eig(arr(np.stack([a, a])), structure="hermitian", value_range=(0.0, 1.0))
    with pytest.raises(ValueError, match="apply to structure"):
        L.eig(arr(a), index_range=(0, 2))
    # Generalized: a v = w b v with b positive definite.
    b = m @ m.T + 6 * np.eye(6)
    w, v = L.eig(arr(a), b=arr(b), structure="hermitian")
    assert np.allclose(a @ v.to_numpy(), b @ v.to_numpy() * w.to_numpy())
    with pytest.raises(pyst.LinAlgError, match="not positive definite"):
        L.eig(arr(a), b=arr(-b), structure="hermitian")


def test_eig_general(rng):
    a = rng.standard_normal((5, 5))
    w, v = L.eig(arr(a))
    assert w.dtype == pyst.complex128 and v.dtype == pyst.complex128
    assert np.allclose(a @ v.to_numpy(), v.to_numpy() * w.to_numpy())
    largest_is_positive(v.to_numpy())
    assert L.eig(arr(a.astype(np.float32)), vectors=False).dtype == pyst.complex64
    b = rng.standard_normal((5, 5))
    w, v = L.eig(arr(a), b=arr(b))
    assert np.allclose(a @ v.to_numpy(), b @ v.to_numpy() * w.to_numpy())
    # A singular b gives an infinite eigenvalue.
    w = L.eig(arr(np.eye(2)), b=arr(np.diag([1.0, 0.0])), vectors=False).to_numpy()
    assert np.isinf(w).sum() == 1


def test_least_squares(rng):
    a = rng.standard_normal((8, 3))
    b = rng.standard_normal((8, 2))
    for method in ("qr", "svd"):
        x, rank = L.least_squares(arr(a), arr(b), method=method)
        assert rank == 3 and np.allclose(x.to_numpy(), np.linalg.lstsq(a, b, rcond=None)[0])
    # Rank-deficient: the minimum-norm solution.
    d = np.hstack([a, a[:, :1]])
    x, rank = L.least_squares(arr(d), arr(b[:, 0]), method="svd")
    assert rank == 3 and x.shape == (4,)
    assert np.allclose(x.to_numpy(), np.linalg.pinv(d) @ b[:, 0])
    x, rank = L.least_squares(arr(d), arr(b[:, 0]))
    assert rank == 3 and np.allclose(d @ x.to_numpy(), d @ np.linalg.pinv(d) @ b[:, 0])


def test_rank_pinv_cond(rng):
    r = rng.standard_normal((7, 2)) @ rng.standard_normal((2, 5))
    assert L.rank(arr(r)) == 2 and L.rank(arr(r @ r.T), structure="symmetric") == 2
    assert L.rank(arr(np.zeros((3, 3)))) == 0
    assert L.rank(arr(r), rtol=0.0) >= 2
    assert np.allclose(L.pinv(arr(r)).to_numpy(), np.linalg.pinv(r))
    assert np.allclose(
        L.pinv(arr(r @ r.T), structure="hermitian").to_numpy(), np.linalg.pinv(r @ r.T)
    )
    a = rng.standard_normal((4, 4))
    for o in (2, 1, math.inf, "fro"):
        assert L.cond(arr(a), ord=o) == pytest.approx(np.linalg.cond(a, o))
    assert L.cond(arr(np.zeros((2, 2))), ord=1) == math.inf
    assert L.cond(arr(a), ord=1, estimate=True) == pytest.approx(np.linalg.cond(a, 1), rel=0.5)
    with pytest.raises(ValueError, match="estimate applies to ord=1"):
        L.cond(arr(a), estimate=True)


def test_norms(rng):
    a = rng.standard_normal((2, 3, 4))
    for o in ("fro", "nuc", 1, 2, math.inf):
        assert np.allclose(
            L.matrix_norm(arr(a), ord=o).to_numpy(), np.linalg.norm(a, o, axis=(1, 2))
        )
    assert L.matrix_norm(arr(a), keepdims=True).shape == (2, 1, 1)
    with pytest.raises(ValueError):
        L.matrix_norm(arr(a), ord=3)
    x = rng.standard_normal((3, 5))
    assert L.vector_norm(arr(x)) == pytest.approx(np.linalg.norm(x))
    for o in (1, 2, 3.5, math.inf):
        assert np.allclose(
            L.vector_norm(arr(x), ord=o, axis=1).to_numpy(), np.linalg.norm(x, o, axis=1)
        )
    assert L.vector_norm(arr(x), axis=(0, 1), keepdims=True).shape == (1, 1)
    assert L.vector_norm(arr(np.array([3e200, 4e200]))) == pytest.approx(5e200)
    assert L.vector_norm(arr(np.array([3e-200, 4e-200]))) == pytest.approx(5e-200)
    with pytest.raises(ValueError, match="positive"):
        L.vector_norm(arr(x), ord=0)


@pytest.mark.parametrize("function", ["vector_norm", "matrix_norm"])
def test_norms_take_out(rng, function):
    a = rng.standard_normal((4, 3, 3))

    def call(x, **options):
        if function == "vector_norm":
            return L.vector_norm(x, axis=(1, 2), **options)
        return L.matrix_norm(x, ord=1, **options)

    expected = call(arr(a)).to_numpy()
    out = pyst.zeros((4,))
    assert call(arr(a), out=out) is out
    assert out.to_numpy().tobytes() == expected.tobytes()
    wide = pyst.zeros((4, 2))
    assert call(arr(a), out=wide[:, 1]) is not None
    assert wide.to_numpy()[:, 1].tobytes() == expected.tobytes()
    kept = pyst.zeros((4, 1, 1))
    assert call(arr(a), keepdims=True, out=kept) is kept
    # out overlapping the input: the first column of the input's first row of matrices.
    y = arr(a.copy())
    target = y[:, 0, 0]
    call(y, out=target)
    assert y.to_numpy()[:, 0, 0].tobytes() == expected.tobytes()
    with pytest.raises(ValueError, match=f"^{function}: out must have the result's shape"):
        call(arr(a), out=pyst.zeros((3,)))
    with pytest.raises(ValueError, match="dtype float32"):
        call(arr(a), out=pyst.zeros((4,), dtype=pyst.float32))
    with pytest.raises(TypeError, match=f"^{function}: out is not supported for a sparse"):
        sparse = pyst.sparse.from_dense(arr(a[0]))
        if function == "vector_norm":
            L.vector_norm(sparse, out=pyst.zeros((1,)))
        else:
            L.matrix_norm(sparse, out=pyst.zeros((1,)))

# SPDX-License-Identifier: MIT
"""one_norm_estimate and expm_multiply (docs/design/sparse.md section 9)."""

import math

from pystat import _core
from pystat.sparse._operator import LinearOperator, _adjoint_product, _product

_COMPLEX = (_core.complex64, _core.complex128)


def _shape(a, name):
    if isinstance(a, (LinearOperator, _core.sparse.SparseMatrix)):
        return a.shape
    if isinstance(a, _core.ndarray) and a.ndim == 2:
        return a.shape
    raise TypeError(
        f"{name}: 'a' must be a sparse matrix, a two-dimensional pystat.ndarray or a "
        f"LinearOperator, got {type(a).__name__}"
    )


def _block(a, x, adjoint=False):
    """a @ x (or a^H @ x) for a block x of shape (n, t)."""
    if isinstance(a, LinearOperator):
        if not adjoint:
            return a._apply_block(x)
        cols = [a._apply_adjoint(x[:, j]) for j in range(x.shape[1])]
        return _core.stack(cols, axis=1)
    if adjoint:
        if a.dtype in _COMPLEX:
            return _core.conj(a.T @ _core.conj(x))
        return a.T @ x
    return a @ x


def _column_sums(y):
    return _core.sum(abs(y), axis=0)


def one_norm_estimate(a, *, blocks=2):
    """Estimate ||a||_1 from a few products with a and a^H (block estimator of Higham and
    Tisseur 2000). The starting block is deterministic: ones, then square waves of +-1 with periods
    2, 4, 8, ... (Rademacher functions), so the estimate draws no random numbers.

    `blocks` is the number of columns of the block; exact for blocks >= n; never larger than the
    true norm. A LinearOperator needs its rmatvec."""
    rows, n = _shape(a, "one_norm_estimate")
    if isinstance(blocks, bool) or not isinstance(blocks, int):
        raise TypeError(
            f"one_norm_estimate: expected an int for 'blocks', got {type(blocks).__name__}"
        )
    if blocks < 1:
        raise ValueError(f"one_norm_estimate: blocks must be at least 1, got {blocks}")
    t = blocks
    if isinstance(a, LinearOperator) and a.rmatvec is None:
        raise TypeError("one_norm_estimate: the LinearOperator needs its rmatvec")
    if n == 0:
        return 0.0
    complex_ = a.dtype in _COMPLEX
    if t >= n:
        eye = _core.eye(n, dtype=_core.complex128 if complex_ else _core.float64)
        return float(_core.max(_column_sums(_block(a, eye))))
    # Starting block: ones, then Rademacher columns (+-1 with period 2^c), normalized.
    index = _core.arange(n).astype(_core.float64)
    bits = max(1, (n - 1).bit_length())
    columns = [_core.full(n, 1.0)]
    for c in range(1, t):
        period = 2.0 ** ((c - 1) % bits)
        columns.append(1.0 - 2.0 * (_core.floor(index / period) % 2.0))
    x = _core.stack(columns, axis=1) / n
    history = set()
    est_old = 0.0
    best_index = 0
    est = 0.0
    previous_s = None
    for k in range(1, 6):
        y = _block(a, x)
        sums = _column_sums(y)
        j = int(_core.argmax(sums))
        est = float(sums[j])
        if k >= 2 and est <= est_old:
            est = est_old
            break
        est_old = est
        best_index = j
        if complex_:
            magnitude = abs(y)
            s = _core.where(
                magnitude == 0, 1.0 + 0j, y / _core.where(magnitude == 0, 1.0, magnitude)
            )
        else:
            s = _core.where(y >= 0, 1.0, -1.0)
            if previous_s is not None and bool(_core.all(abs(previous_s.T @ s) == rows)):
                break  # every column repeats a previous sign vector
            previous_s = s
        z = _block(a, s, adjoint=True)
        h = _core.max(abs(z), axis=1)
        if k >= 2 and float(_core.max(h)) == float(h[best_index]):
            break
        ranked = _core.argsort(-h)
        order = [int(ranked[i]) for i in range(ranked.shape[0])]
        fresh = [i for i in order if i not in history][:t]
        if not fresh:
            break
        history.update(fresh)
        x = _core.zeros((n, t))
        for c, i in enumerate(fresh):
            x[i, c] = 1.0
        for c in range(len(fresh), t):
            x[order[c % len(order)], c] = 1.0
        best_index = 0
    return est


# theta_m of Al-Mohy and Higham (2011), Table 3.1, for a backward error of 2^-53.
_THETA = {
    1: 2.29e-16,
    2: 2.58e-8,
    3: 1.39e-5,
    4: 3.40e-4,
    5: 2.40e-3,
    6: 9.07e-3,
    7: 2.38e-2,
    8: 5.00e-2,
    9: 8.96e-2,
    10: 1.44e-1,
    11: 2.14e-1,
    12: 3.00e-1,
    13: 4.00e-1,
    14: 5.14e-1,
    15: 6.41e-1,
    16: 7.81e-1,
    17: 9.31e-1,
    18: 1.09,
    19: 1.26,
    20: 1.44,
    21: 1.62,
    22: 1.82,
    23: 2.01,
    24: 2.22,
    25: 2.43,
    26: 2.64,
    27: 2.86,
    28: 3.08,
    29: 3.31,
    30: 3.54,
    35: 4.7,
    40: 6.0,
    45: 7.2,
    50: 8.5,
    55: 9.9,
}
_M_MAX = 55
_P_MAX = 8


def _power_norm(a, p):
    """An estimate of ||a^p||_1."""
    n = a.shape[1]
    complex_ = a.dtype in _COMPLEX

    def mv(x):
        for _ in range(p):
            x = _product(a, x)
        return x

    def rmv(y):
        for _ in range(p):
            y = _adjoint_product(a, y)
        return y

    op = LinearOperator(
        (n, n), mv, rmatvec=rmv, dtype=_core.complex128 if complex_ else _core.float64
    )
    return one_norm_estimate(op)


def _degree_and_steps(a, t, norm1):
    """m and s of Al-Mohy and Higham's fragment 3.1 for t a."""
    if norm1 * abs(t) == 0:
        return 0, 1
    scaled = norm1 * abs(t)
    bound = 2 * _P_MAX * (_P_MAX + 3) / _M_MAX * _THETA[_M_MAX]
    if scaled <= bound:
        best = min((m * math.ceil(scaled / th), m) for m, th in _THETA.items())
        m = best[1]
        return m, max(1, math.ceil(scaled / _THETA[m]))
    d = {p: _power_norm(a, p) ** (1.0 / p) * abs(t) for p in range(2, _P_MAX + 2)}
    best = None
    for p in range(2, _P_MAX + 1):
        alpha = max(d[p], d[p + 1])
        for m, th in _THETA.items():
            if p * (p - 1) - 1 <= m <= _M_MAX:
                cost = (m * math.ceil(alpha / th), m)
                if best is None or cost < best[0]:
                    best = (cost, m, alpha)
    m, alpha = best[1], best[2]
    return m, max(1, math.ceil(alpha / _THETA[m]))


def _inf_norm(x):
    if x.size == 0:
        return 0.0
    return float(_core.linalg.vector_norm(x, ord=math.inf))


def _expm_step(a, b, t, mu, norm1):
    m, s = _degree_and_steps(a, t, norm1)
    tol = 2.0**-53
    f = b
    eta = _core.exp(t * mu / s) if mu != 0 else 1.0
    for _ in range(s):
        c1 = _inf_norm(b)
        for j in range(1, m + 1):
            b = _product_block(a, b)
            b *= t / (s * j)
            c2 = _inf_norm(b)
            f = f + b
            if c1 + c2 <= tol * _inf_norm(f):
                break
            c1 = c2
        f = f * eta
        b = f
    return f


def _product_block(a, b):
    if isinstance(a, LinearOperator):
        return a._apply(b) if b.ndim == 1 else a._apply_block(b)
    if b.ndim == 1:
        return _product(a, b)
    return _block(a, b)


def _trace(a):
    if isinstance(a, _core.sparse.SparseMatrix):
        return _core.linalg.trace(a)
    if isinstance(a, _core.ndarray):
        return _core.linalg.trace(a)
    return None


def expm_multiply(a, b, *, t=1.0):
    """exp(t a) @ b without forming exp(t a) (Al-Mohy and Higham 2011: a truncated Taylor
    series with the degree and number of steps chosen from 1-norm estimates).

    `t` is a number or a one-dimensional array of times; for an array the result has a leading
    axis of len(t), computed by steps between the sorted times. Computed in double precision."""
    rows, cols = _shape(a, "expm_multiply")
    if rows != cols:
        raise ValueError(f"expm_multiply: a must be square, got {(rows, cols)}")
    if not isinstance(b, _core.ndarray) or b.ndim not in (1, 2):
        raise TypeError("expm_multiply: b must be a one- or two-dimensional pystat.ndarray")
    if b.shape[0] != cols:
        raise ValueError(f"expm_multiply: b has {b.shape[0]} rows, a has {cols}")
    complex_ = a.dtype in _COMPLEX or b.dtype in _COMPLEX
    if isinstance(t, bool):
        raise TypeError("expm_multiply: t must be a number or a pystat.ndarray of times")
    if isinstance(t, (int, float)):
        times = None
    elif isinstance(t, _core.ndarray) and t.ndim == 1:
        times = [float(t[i]) for i in range(t.shape[0])]
    else:
        raise TypeError(
            "expm_multiply: t must be a real number or a one-dimensional pystat.ndarray"
        )
    if not all(math.isfinite(v) for v in ([float(t)] if times is None else times)):
        raise ValueError("expm_multiply: t must be finite")
    work = _core.complex128 if complex_ else _core.float64
    out_dtype = (
        (_core.complex64 if complex_ else _core.float32)
        if a.dtype in (_core.float32, _core.complex64)
        and b.dtype in (_core.float32, _core.complex64)
        else work
    )
    # Shift by the mean of the diagonal when it is known: exp(t a) = exp(t mu) exp(t (a - mu I)).
    # The shift is applied inside the products; the 1-norm of a - mu I comes from a's column
    # sums and diagonal.
    tr = _trace(a)
    mu = 0.0
    op = a
    if tr is not None and cols > 0:
        mu = tr / cols
        if not complex_:
            mu = float(mu.real) if isinstance(mu, complex) else float(mu)
    if isinstance(a, LinearOperator):
        norm1 = one_norm_estimate(a)
    else:
        sums = _core.sum(abs(a), axis=0)
        if mu != 0:
            d = _core.diagonal(a)
            sums = sums - abs(d) + abs(d - mu)
        norm1 = float(_core.max(sums)) if cols else 0.0
    if mu != 0:
        base = a
        cmu = mu.conjugate() if isinstance(mu, complex) else mu
        op = LinearOperator(
            (cols, cols),
            lambda v: _product_block(base, v) - mu * v,
            rmatvec=lambda y: _adjoint_product(base, y) - cmu * y,
            dtype=work,
        )
    x = b.astype(work)
    if times is None:
        return _expm_step(op, x, float(t), mu, norm1).astype(out_dtype)
    order = sorted(range(len(times)), key=lambda i: times[i])
    results = [None] * len(times)
    current, now = x, 0.0
    for i in order:
        if times[i] != now:
            current = _expm_step(op, current, times[i] - now, mu, norm1)
            now = times[i]
        results[i] = current.astype(out_dtype)
    if not results:
        return _core.zeros((0, *b.shape), dtype=out_dtype)
    return _core.stack(results, axis=0)

# SPDX-License-Identifier: MIT
"""LinearOperator: matrix-free operators for the functions that need only products."""

import operator
from collections.abc import Callable

from pystat import _core

_DType = _core.DType


def _check(result, length, name):
    if not isinstance(result, _core.ndarray):
        raise TypeError(
            f"LinearOperator: {name} returned {type(result).__name__}; it must return a "
            "one-dimensional pystat.ndarray (convert with pyst.asarray)"
        )
    if result.ndim != 1 or result.shape[0] != length:
        raise TypeError(
            f"LinearOperator: {name} returned shape {result.shape}; expected ({length},)"
        )
    return result


def _product(a, x):
    """a @ x for a SparseMatrix, a dense matrix or a LinearOperator and a vector x."""
    if isinstance(a, LinearOperator):
        return a._apply(x)
    return a @ x


def _adjoint_product(a, x):
    """a^H @ x for a SparseMatrix, a dense matrix or a LinearOperator."""
    if isinstance(a, LinearOperator):
        return a._apply_adjoint(x)
    if a.dtype in (_core.complex64, _core.complex128):
        return _core.conj(a.T @ _core.conj(x))
    return a.T @ x


def _operand(value, name):
    if isinstance(value, (LinearOperator, _core.sparse.SparseMatrix)):
        return value
    if isinstance(value, _core.ndarray) and value.ndim == 2:
        return value
    raise TypeError(
        f"LinearOperator: {name} needs a LinearOperator, a sparse matrix or a two-dimensional "
        f"pystat.ndarray, got {type(value).__name__}; wrap other operands in a LinearOperator"
    )


def _promote(a, b):
    return (_core.zeros(1, dtype=a) + _core.zeros(1, dtype=b)).dtype


class LinearOperator:
    """A matrix known only through its products.

    `matvec(x)` returns a @ x for a one-dimensional pystat array x of length shape[1]; the
    optional `rmatvec(y)` returns a^H @ y and `matmat(X)` returns a @ X for a two-dimensional X.
    The callbacks must return pystat arrays of the right length; nothing is converted.

    Parameters
    ----------
    shape : tuple of two ints
        (rows, columns).
    matvec : callable
        x -> a @ x for a one-dimensional x of length columns.
    rmatvec : callable, optional
        y -> a^H @ y for a one-dimensional y of length rows; needed by the functions that use the
        adjoint (iterative_least_squares, partial_svd, one_norm_estimate).
    matmat : callable, optional
        X -> a @ X for a two-dimensional X; without it, blocks are applied column by column.
    dtype : pystat dtype or name
        A floating or complex dtype: the dtype of the products.
    """

    __slots__ = ("_dtype", "_matmat", "_matvec", "_rmatvec", "_shape")
    __array_ufunc__ = None

    def __init__(
        self,
        shape: tuple[int, int],
        matvec: Callable[[_core.ndarray], _core.ndarray],
        *,
        rmatvec: Callable[[_core.ndarray], _core.ndarray] | None = None,
        matmat: Callable[[_core.ndarray], _core.ndarray] | None = None,
        dtype: _DType | str,
    ) -> None:
        if not isinstance(shape, tuple) or len(shape) != 2:
            raise TypeError(
                "LinearOperator: shape must be a tuple (rows, columns); pass shape=(m, n)"
            )
        rows, cols = (operator.index(s) for s in shape)
        if rows < 0 or cols < 0:
            raise ValueError(
                f"LinearOperator: the shape must not be negative, got {shape}; "
                "pass non-negative rows and columns"
            )
        for name, f in (("matvec", matvec), ("rmatvec", rmatvec), ("matmat", matmat)):
            if f is not None and not callable(f):
                raise TypeError(
                    f"LinearOperator: {name} must be callable, got {type(f).__name__}; "
                    f"pass a function or {name}=None"
                )
        if matvec is None:
            raise TypeError("LinearOperator: matvec is required; pass the function x -> a @ x")
        d = dtype if isinstance(dtype, _DType) else _core.zeros(1, dtype=dtype).dtype
        if d not in (_core.float32, _core.float64, _core.complex64, _core.complex128):
            raise TypeError(
                f"LinearOperator: dtype must be a floating or complex dtype, got {d.name}; "
                "pass dtype=pyst.float64 or dtype=pyst.complex128"
            )
        self._shape = (rows, cols)
        self._matvec = matvec
        self._rmatvec = rmatvec
        self._matmat = matmat
        self._dtype = d

    shape = property(lambda self: self._shape, doc="(rows, columns).")
    dtype = property(lambda self: self._dtype, doc="The dtype of the operator's values.")
    ndim = property(lambda self: 2, doc="Number of axes (always 2).")
    matvec = property(lambda self: self._matvec, doc="The product with a vector.")
    rmatvec = property(lambda self: self._rmatvec, doc="The adjoint product, or None.")
    matmat = property(lambda self: self._matmat, doc="The product with a matrix, or None.")

    def _apply(self, x):
        return _check(self._matvec(x), self._shape[0], "matvec")

    def _apply_adjoint(self, y):
        if self._rmatvec is None:
            raise TypeError(
                "LinearOperator: the operator has no rmatvec, so its adjoint is unknown; "
                "create it with rmatvec= (y -> a^H @ y)"
            )
        return _check(self._rmatvec(y), self._shape[1], "rmatvec")

    def _apply_block(self, x):
        if self._matmat is not None:
            r = self._matmat(x)
            if not isinstance(r, _core.ndarray) or r.shape != (self._shape[0], x.shape[1]):
                raise TypeError(
                    f"LinearOperator: matmat must return a pystat.ndarray of shape "
                    f"({self._shape[0]}, {x.shape[1]}); return a @ X for the given X"
                )
            return r
        columns = [self._apply(x[:, j]) for j in range(x.shape[1])]
        if not columns:
            return _core.zeros((self._shape[0], 0), dtype=self._dtype)
        return _core.stack(columns, axis=1)

    def __matmul__(self, other):
        if isinstance(other, _core.ndarray) and other.ndim == 1:
            if other.shape[0] != self._shape[1]:
                raise ValueError(
                    f"__matmul__: shapes {self._shape} and {other.shape} do not match; "
                    f"the operand needs {self._shape[1]} rows"
                )
            return self._apply(other)
        if (
            isinstance(other, _core.ndarray)
            and other.ndim == 2
            and not isinstance(other, LinearOperator)
        ):
            if other.shape[0] != self._shape[1]:
                raise ValueError(
                    f"__matmul__: shapes {self._shape} and {other.shape} do not match; "
                    f"the operand needs {self._shape[1]} rows"
                )
            return self._apply_block(other)
        if isinstance(other, (LinearOperator, _core.sparse.SparseMatrix)):
            return _compose(self, other)
        return NotImplemented

    def __rmatmul__(self, other):
        if isinstance(other, _core.sparse.SparseMatrix):
            return _compose(other, self)
        if isinstance(other, _core.ndarray) and other.ndim in (1, 2):
            # x @ a = (a^T x^T)^T, a^T y = conj(a^H conj(y)).
            t = self.T
            if other.ndim == 1:
                return t @ other
            return (t @ other.T).T.copy()
        return NotImplemented

    def __add__(self, other):
        return _combine(self, _operand(other, "+"), 1.0)

    def __radd__(self, other):
        return _combine(_operand(other, "+"), self, 1.0)

    def __sub__(self, other):
        return _combine(self, _operand(other, "-"), -1.0)

    def __rsub__(self, other):
        return _combine(_operand(other, "-"), self, -1.0)

    def __neg__(self):
        return _scale(self, -1.0)

    def __pos__(self):
        return self

    def __mul__(self, other):
        if isinstance(other, (int, float, complex)) and not isinstance(other, bool):
            return _scale(self, other)
        return NotImplemented

    __rmul__ = __mul__

    @property
    def T(self):
        """The transpose (needs rmatvec): a^T y = conj(a^H conj(y))."""
        if self._rmatvec is None:
            raise TypeError(
                "LinearOperator: the transpose needs rmatvec; create the operator with "
                "rmatvec= (y -> a^H @ y)"
            )
        complex_ = self._dtype in (_core.complex64, _core.complex128)
        mv, rmv = self._matvec, self._rmatvec

        def tmatvec(y):
            return _core.conj(rmv(_core.conj(y))) if complex_ else rmv(y)

        def tmatvec_h(x):
            return _core.conj(mv(_core.conj(x))) if complex_ else mv(x)

        return LinearOperator(
            (self._shape[1], self._shape[0]), tmatvec, rmatvec=tmatvec_h, dtype=self._dtype
        )

    def __bool__(self):
        raise TypeError(
            "LinearOperator: an operator has no truth value; compare its products instead"
        )

    def __repr__(self):
        return (
            f"<pyst.sparse.LinearOperator {self._shape[0]} x {self._shape[1]}, {self._dtype.name}>"
        )

    def __getstate__(self):
        return (
            "pystat.sparse.LinearOperator",
            1,
            self._shape,
            self._matvec,
            self._rmatvec,
            self._matmat,
            self._dtype.name,
        )

    def __setstate__(self, state):
        if len(state) != 7 or state[0] != "pystat.sparse.LinearOperator" or state[1] != 1:
            raise ValueError(
                "LinearOperator: unrecognized saved state; load only states saved by "
                "pystat.sparse.LinearOperator"
            )
        self.__init__(state[2], state[3], rmatvec=state[4], matmat=state[5], dtype=state[6])


def _has_adjoint(a):
    return not isinstance(a, LinearOperator) or a._rmatvec is not None


def _compose(a, b):
    """The operator a @ b (b applied first)."""
    if a.shape[1] != b.shape[0]:
        raise ValueError(
            f"__matmul__: shapes {a.shape} and {b.shape} do not match; the right operand "
            f"needs {a.shape[1]} rows"
        )
    adjoint = None
    if _has_adjoint(a) and _has_adjoint(b):

        def adjoint(y):
            return _adjoint_product(b, _adjoint_product(a, y))

    return LinearOperator(
        (a.shape[0], b.shape[1]),
        lambda x: _product(a, _product(b, x)),
        rmatvec=adjoint,
        dtype=_promote(a.dtype, b.dtype),
    )


def _combine(a, b, sign):
    if a.shape != b.shape:
        raise ValueError(
            f"LinearOperator: shapes {a.shape} and {b.shape} differ; add or subtract only "
            "operators of the same shape"
        )
    adjoint = None
    if _has_adjoint(a) and _has_adjoint(b):

        def adjoint(y):
            return _adjoint_product(a, y) + sign * _adjoint_product(b, y)

    return LinearOperator(
        a.shape,
        lambda x: _product(a, x) + sign * _product(b, x),
        rmatvec=adjoint,
        dtype=_promote(a.dtype, b.dtype),
    )


def _scale(a, s):
    adjoint = None
    if a._rmatvec is not None:
        cs = s.conjugate() if isinstance(s, complex) else s

        def adjoint(y):
            return cs * a._apply_adjoint(y)

    d = _promote(a.dtype, _core.complex128 if isinstance(s, complex) else a.dtype)
    return LinearOperator(a.shape, lambda x: s * a._apply(x), rmatvec=adjoint, dtype=d)

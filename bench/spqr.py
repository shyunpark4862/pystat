# SPDX-License-Identifier: MIT
"""SuiteSparseQR (SPQR) through its C interface, for the sparse QR benchmarks only.

The pyspqr wheel bundles SPQR and CHOLMOD built against Accelerate, but its Python function
forms the Householder vectors as a scipy matrix and prints the factors; the C interface keeps
SPQR's own multifrontal factorization and solves with it, which is the library's fastest use.
Only float64 real matrices are wrapped.
"""

import ctypes
import importlib.util
import pathlib

import numpy as np

# SuiteSparseQR_definitions.h and cholmod.h.
ORDERING_COLAMD = 2
ORDERING_DEFAULT = 7
DEFAULT_TOL = -2.0
QTX = 0
RETX_EQUALS_B = 1
CHOLMOD_LONG = 2
CHOLMOD_REAL = 1
CHOLMOD_DOUBLE = 0


class _Sparse(ctypes.Structure):
    _fields_ = [
        ("nrow", ctypes.c_size_t),
        ("ncol", ctypes.c_size_t),
        ("nzmax", ctypes.c_size_t),
        ("p", ctypes.c_void_p),
        ("i", ctypes.c_void_p),
        ("nz", ctypes.c_void_p),
        ("x", ctypes.c_void_p),
        ("z", ctypes.c_void_p),
        ("stype", ctypes.c_int),
        ("itype", ctypes.c_int),
        ("xtype", ctypes.c_int),
        ("dtype", ctypes.c_int),
        ("sorted", ctypes.c_int),
        ("packed", ctypes.c_int),
    ]


class _Dense(ctypes.Structure):
    _fields_ = [
        ("nrow", ctypes.c_size_t),
        ("ncol", ctypes.c_size_t),
        ("nzmax", ctypes.c_size_t),
        ("d", ctypes.c_size_t),
        ("x", ctypes.c_void_p),
        ("z", ctypes.c_void_p),
        ("xtype", ctypes.c_int),
        ("dtype", ctypes.c_int),
    ]


def _load():
    spec = importlib.util.find_spec("pyspqr")
    if spec is None:
        return None
    libs = pathlib.Path(spec.origin).parent / ".dylibs"
    cholmod = ctypes.CDLL(str(next(libs.glob("libcholmod.*.dylib"))), mode=ctypes.RTLD_GLOBAL)
    spqr = ctypes.CDLL(str(next(libs.glob("libspqr.*.dylib"))), mode=ctypes.RTLD_GLOBAL)
    sparse_p, dense_p = ctypes.POINTER(_Sparse), ctypes.POINTER(_Dense)
    cholmod.cholmod_l_start.argtypes = [ctypes.c_void_p]
    cholmod.cholmod_l_free_dense.argtypes = [ctypes.POINTER(dense_p), ctypes.c_void_p]
    spqr.SuiteSparseQR_C_factorize.restype = ctypes.c_void_p
    spqr.SuiteSparseQR_C_factorize.argtypes = [
        ctypes.c_int,
        ctypes.c_double,
        sparse_p,
        ctypes.c_void_p,
    ]
    spqr.SuiteSparseQR_C_free.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    for name in ("SuiteSparseQR_C_qmult", "SuiteSparseQR_C_solve"):
        function = getattr(spqr, name)
        function.restype = dense_p
        function.argtypes = [ctypes.c_int, ctypes.c_void_p, dense_p, ctypes.c_void_p]
    spqr.SuiteSparseQR_C_backslash.restype = dense_p
    spqr.SuiteSparseQR_C_backslash.argtypes = [
        ctypes.c_int,
        ctypes.c_double,
        sparse_p,
        dense_p,
        ctypes.c_void_p,
    ]
    common = ctypes.create_string_buffer(1 << 16)  # cholmod_common is a few kilobytes
    cholmod.cholmod_l_start(common)
    return cholmod, spqr, common


_LIBS = _load()


def available() -> bool:
    """Whether the pyspqr wheel, and with it SPQR, is installed."""
    return _LIBS is not None


class Factor:
    """SPQR's factorization of a float64 scipy CSC matrix, freed with the object."""

    def __init__(self, csc, ordering=ORDERING_DEFAULT):
        cholmod, spqr, common = _LIBS
        self._indptr = np.ascontiguousarray(csc.indptr, dtype=np.int64)
        self._indices = np.ascontiguousarray(csc.indices, dtype=np.int64)
        self._data = np.ascontiguousarray(csc.data, dtype=np.float64)
        self._a = _Sparse(
            csc.shape[0],
            csc.shape[1],
            len(self._data),
            self._indptr.ctypes.data,
            self._indices.ctypes.data,
            None,
            self._data.ctypes.data,
            None,
            0,
            CHOLMOD_LONG,
            CHOLMOD_REAL,
            CHOLMOD_DOUBLE,
            1,
            1,
        )
        self._qr = ctypes.c_void_p(
            spqr.SuiteSparseQR_C_factorize(ordering, DEFAULT_TOL, ctypes.byref(self._a), common)
        )
        if not self._qr:
            raise RuntimeError("SuiteSparseQR_C_factorize failed")

    def solve(self, b):
        """The least-squares solution E R^-1 Q^T b of a one-dimensional float64 b."""
        cholmod, spqr, common = _LIBS
        b = np.ascontiguousarray(b, dtype=np.float64)
        bd = _Dense(len(b), 1, len(b), len(b), b.ctypes.data, None, CHOLMOD_REAL, CHOLMOD_DOUBLE)
        y = spqr.SuiteSparseQR_C_qmult(QTX, self._qr, ctypes.byref(bd), common)
        x = spqr.SuiteSparseQR_C_solve(RETX_EQUALS_B, self._qr, y, common)
        n = x.contents.nrow
        out = np.ctypeslib.as_array(
            ctypes.cast(x.contents.x, ctypes.POINTER(ctypes.c_double)), (n,)
        )
        out = out.copy()
        cholmod.cholmod_l_free_dense(ctypes.byref(y), common)
        cholmod.cholmod_l_free_dense(ctypes.byref(x), common)
        return out

    def __del__(self):
        if _LIBS is not None and getattr(self, "_qr", None):
            _LIBS[1].SuiteSparseQR_C_free(ctypes.byref(self._qr), _LIBS[2])


def least_squares(csc, b):
    """The least-squares solution of a float64 CSC matrix and one-dimensional b in one call:
    SPQR's backslash, which applies Q^T to b during the factorization instead of keeping Q."""
    cholmod, spqr, common = _LIBS
    indptr = np.ascontiguousarray(csc.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(csc.indices, dtype=np.int64)
    data = np.ascontiguousarray(csc.data, dtype=np.float64)
    a = _Sparse(
        csc.shape[0],
        csc.shape[1],
        len(data),
        indptr.ctypes.data,
        indices.ctypes.data,
        None,
        data.ctypes.data,
        None,
        0,
        CHOLMOD_LONG,
        CHOLMOD_REAL,
        CHOLMOD_DOUBLE,
        1,
        1,
    )
    b = np.ascontiguousarray(b, dtype=np.float64)
    bd = _Dense(len(b), 1, len(b), len(b), b.ctypes.data, None, CHOLMOD_REAL, CHOLMOD_DOUBLE)
    x = spqr.SuiteSparseQR_C_backslash(
        ORDERING_DEFAULT, DEFAULT_TOL, ctypes.byref(a), ctypes.byref(bd), common
    )
    n = x.contents.nrow
    out = np.ctypeslib.as_array(ctypes.cast(x.contents.x, ctypes.POINTER(ctypes.c_double)), (n,))
    out = out.copy()
    cholmod.cholmod_l_free_dense(ctypes.byref(x), common)
    return out

# Design of `pyst.sparse`

The scope is [docs/scope/sparse.md](../scope/sparse.md). This file fixes the storage of
`SparseMatrix`, the call path shared by the module's functions and the algorithm of each group.
Sections are written when their group lands.

## 1. Storage and call path

- **One class.** `pyst.sparse.SparseMatrix` holds a two-dimensional matrix in compressed form:
  `format` `"csr"` (rows are the major axis) or `"csc"` (columns are). The three storage arrays
  are `data` (the stored values, one-dimensional, any numeric dtype), `indices` (`int32`, the
  minor index of each stored value) and `indptr` (`int64`, length major + 1, where slice
  `indptr[i]:indptr[i+1]` holds major line i). Both dimensions are below 2³¹; the number of stored
  values may exceed it.
- **Canonical form.** Within each major line the minor indices are strictly increasing: sorted,
  no duplicates. Every constructor produces it and every kernel relies on it, so lookups are
  binary searches and merges are linear. Stored zeros ("explicit zeros") are kept: arithmetic
  never removes a stored entry, so a fixed pattern (Jacobians, refactorization) stays fixed;
  `drop_zeros` removes them on request.
- **Views.** `data` is a writable view of the storage, `indices` and `indptr` are read-only
  views, so the canonical form cannot be broken from Python. `a.T` is a view: the CSR matrix of
  shape (m, n) becomes the CSC matrix of shape (n, m) over the same three arrays. `copy()`,
  `astype(dtype)` (the casting rules and warnings of arrays) and `asformat(format)` (an O(nnz)
  transposition of the storage, stable, so the result is canonical) are the only methods besides
  the properties `shape`, `dtype`, `ndim` (always 2), `nnz`, `format`.
- **Dtypes.** Every numeric dtype from `bool` to `complex128`; strings are a `TypeError`. The
  dtype rules of arrays apply to arithmetic unchanged.
- **No implicit conversion.** A `SparseMatrix` is never turned into an `ndarray`, or the reverse,
  without `to_dense` or `from_dense`. Functions that take arrays and are defined for sparse input
  accept a `SparseMatrix` under the same name (scope rule B); others raise `TypeError` naming
  `to_dense`.
- **Threads and reproducibility.** Kernels over CSR rows (or CSC columns) give each major line
  to one thread, so the result of a line never depends on the split. Kernels that scatter across
  lines (a CSC matrix times a vector, column reductions of a CSR matrix) split the stored values
  into blocks whose boundaries depend on the data only (whole lines of about 2¹⁶ stored values),
  accumulate each block into its own buffer, and add the buffers in block order. Every result is
  therefore bit-identical for any thread count.
- **Accelerate.** Dense blocks of the direct factorizations call Accelerate's BLAS and LAPACK,
  which are reproducible run to run; they are called outside pystat's parallel regions. The
  Sparse Solvers library is not used: its factorizations give different bits from run to run at a
  fixed thread count.
- **State protocol.** The state is the type name `"pystat.sparse.SparseMatrix"`, version 1, the
  shape, the format and the three arrays.
- **repr.** `<pyst.sparse.SparseMatrix 1000 x 500, csr, float64, 4983 stored (1.0%)>`; matrices
  are not printed element by element (`to_dense` shows the values).

## 2. Construction and conversion

- `from_coordinates(rows, cols, values, shape, *, format="csr")`: `rows` and `cols` integer
  arrays and `values` a numeric array of one length (values may also be a Python scalar, giving a
  pattern of that value). Indices are checked against the shape (negative indices are an error,
  not counted from the end: a coordinate list is data, not indexing). Entries are sorted by a
  stable counting sort on the major index, then by minor index within each line, and duplicates
  are summed in their input order, so the sum does not depend on threads.
- `from_components(values, indices, indptr, shape, *, format)`: checks lengths, monotone
  `indptr`, indices in range and strictly increasing per line; it copies only when a dtype must
  change (indices to `int32`, `indptr` to `int64`).
- `from_dense(x, *, format="csr")`: stores the nonzero entries (`nan` is nonzero) of a
  two-dimensional array. `to_dense(a)` returns a C-contiguous array.
- `coordinates(a)`: `(rows, cols, values)` of the stored entries in storage order (row-major for
  CSR, column-major for CSC), rows and cols `int64`.
- `from_diagonals(diagonals, offsets, shape, *, format="csr")`: `diagonals` a 2-D array with one
  row per offset (or a 1-D array with one integer offset), `offsets` an int or an integer array;
  diagonal k holds entry (i, i + k) at position i of its row for k ≥ 0 and at position i + k for
  k < 0 (the entries are read from the start of each row, whatever the offset). Repeated offsets
  are a `ValueError`.
- `random(shape, density, *, dtype="float64", format="csr", rng=None)`: exactly
  round(density · m · n) distinct positions chosen uniformly (Floyd's algorithm on the linear
  index, then sorted), values uniform on [0, 1) (both parts for complex dtypes). `dtype` is a
  floating or complex dtype; a pattern of another dtype is `random(...).astype(dtype)`.

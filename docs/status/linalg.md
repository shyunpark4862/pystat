# `pyst.linalg`

implemented: every function of the scope, partial_eig and partial_svd for dense, sparse and
operator input

## Open items

- Large-matrix decompositions that share the comparators' LAPACK routines (`qr`, `svd`, `eig`,
  `eig_tridiagonal`, `schur`, `sqrtm`) are 1.02 to 1.23 times faster: no clear margin.

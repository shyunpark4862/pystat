# `pyst.sparse`

implemented: SparseMatrix, construction and conversion, element-wise operations by the zero rule,
reductions, indexing and structure, products, factorize (Cholesky, LDLᵀ, LU, QR), iterative
methods, LinearOperator, incomplete factors, one_norm_estimate, expm_multiply

## Open items

- Sparse QR applies its Householder reflections one column at a time and has no benchmark case;
  a multifrontal QR with dense fronts is the remedy.

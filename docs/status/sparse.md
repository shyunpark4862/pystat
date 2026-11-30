# `pyst.sparse`

implemented: SparseMatrix, construction and conversion, element-wise operations by the zero rule,
reductions, indexing and structure, products, factorize (Cholesky, LDLᵀ, LU, QR), iterative
methods, LinearOperator, incomplete factors, one_norm_estimate, expm_multiply

## Open items

- Sparse QR at about 100 unknowns is 0.86 to 0.94 of SuiteSparseQR's speed (the sweeps pass
  overall): pystat's COLAMD takes half of that time; a faster minimum degree core is the remedy.

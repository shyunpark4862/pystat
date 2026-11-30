# `pyst` array core

implemented: creation, casting, printing, basic and array indexing, operators, element-wise
functions, reductions, cumulative operations, shape functions, sorting, sets (`unique` also along
an axis), counting, histograms (bin counts, edges and the rules `"sturges"`, `"fd"`, `"scott"`),
quantiles, `@`, einsum (contraction order always optimized), the string dtype, buffer protocol and
DLPack import, pickling (protocol 5 buffers out of band). In progress: einsum `...` subscripts,
DLPack export (`ndarray.__dlpack__`). Open: frame arguments (L1)

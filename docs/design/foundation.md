# L0 foundation design

The parts every module builds on: memory, arrays, dtype dispatch, iteration, threads, the call
path from Python, errors and warnings, and printing. Decisions here are expensive to change later,
so each one names the measurement that confirms it in step 6 of the layer cycle.

## 1. Memory

- `Buffer` owns one allocation and is reference-counted (`std::shared_ptr`-like, atomic count).
  Arrays, views, string data and exported buffers share it.
- Alignment is 64 bytes (one cache line on this machine; also the `.pyst` buffer alignment).
- Allocation: up to 1 MiB from per-thread size-class caches; above that directly from the
  operating system (`mmap`). `zeros` above 1 MiB takes fresh anonymous pages, which the system
  already cleared, so it costs no writes. `full` and every other creation function write.
- Allocation failure raises `MemoryError` naming the requested size.
- Read-only buffers (memory-mapped files, imported read-only memory) keep a read-only flag that
  every view inherits.

## 2. Arrays

- An array is: buffer, byte offset, dtype, ndim (at most 32), shape and strides (`int64`, strides
  in bytes, may be zero or negative), and flags (writeable, C-contiguous, F-contiguous).
- New arrays are always C-contiguous (row-major). There is no `order=` argument: one layout for
  results keeps behaviour predictable, and transposed views cover the other layout.
- Basic indexing (integers, slices, `None` for a new axis) returns a view. Integer-array and
  boolean-mask indexing return copies. A view keeps its buffer alive.
- There are no zero-dimensional arrays; the binding layer turns a shape `()` result into a Python
  scalar of the matching kind.
- Strings (conventions section 9): elements are 16-byte views `{length, prefix, buffer, offset}`;
  the array keeps a list of shared data buffers and one append buffer.
- Interoperability: the buffer protocol in both directions (numeric dtypes), DLPack import and
  export, `to_numpy`; `__array_ufunc__ = None` so that other libraries' operators refuse to mix.

## 3. dtype dispatch

- `DType` is a small enumeration. Kernels are templates over the element type.
- Each kernel family is instantiated explicitly per supported dtype in its own translation unit,
  so a header change does not recompile every family, and compile time stays bounded.
- Dispatch is a table of function pointers indexed by dtype (or by the promoted dtype for binary
  operations), filled at module load. Unsupported combinations hold a pointer that raises the
  documented `TypeError`.
- Mixed-dtype inputs are converted block by block inside the kernel loop (cast on load), never
  through a full temporary array. Lossy casts set warning flags during the same pass.

## 4. Iteration

- One n-dimensional iterator for all element-wise work: it broadcasts (zero strides), coalesces
  adjacent dimensions that are contiguous together, and exposes an inner loop over the longest
  contiguous run.
- Inner loops are written with a thin SIMD layer over clang's vector extensions, with NEON
  intrinsics where an instruction has no portable form. No assembly.
- Reductions use pairwise summation within fixed-size blocks and combine blocks in a fixed order
  (conventions section 8), so the result does not depend on the thread count and is more accurate
  than a running sum.

## 5. Threads

- One pool, created on first use, with one worker per performance core (10). Worker threads run at
  the `USER_INTERACTIVE` quality-of-service class so that the scheduler places them on
  performance cores.
- `pyst.set_num_threads(n)` changes how many workers take part, not the pool size.
  `PYSTAT_NUM_THREADS` sets the initial value (the golden and benchmark tools use it).
- Work is split into blocks whose size depends on the data, not on the thread count. Workers take
  blocks from a shared atomic counter (dynamic assignment); results are combined in block order.
- Below a size threshold the calling thread does the work alone; the threshold is set per kernel
  family from benchmarks.
- A parallel region entered from inside another runs serially on the current thread.
- Kernels above the threshold release the GIL. Several Python threads may call into the pool at
  once; their tasks queue in the same pool.
- Accelerate and the Korean analyzer are called outside parallel regions only (conventions
  section 8).

## 6. The call path

Measured in P1: a scalar call through the binding library costs about 40 ns, against about 31 ns
for the interpreter's own built-in functions. Small calls decide comparisons for small inputs.

- Most functions are bound with nanobind.
- Hot entry points (element-wise functions, basic reductions, indexing, arithmetic operators) get
  a hand-written fast path through the CPython vectorcall protocol: argument parsing without
  keyword dictionaries, scalar inputs computed without allocating an array, and dispatch through
  the table of section 3. This is still C++; it only bypasses the generic binding machinery.
- Argument checks (no implicit array coercion, dtype checks, frame acceptance) happen in C++.
  There is no Python wrapper around compute functions.
- Target, measured in step 6: the overhead of a scalar call is at most that of the interpreter's
  built-in functions, and the overhead of a call on a small array is at most that of the fastest
  comparator.

## 7. Errors and warnings

- C++ throws `pyst::TypeError`, `pyst::ValueError`, `pyst::ZeroDivisionError`,
  `pyst::LinAlgError` and `pyst::MemoryError`; the bindings translate them into the Python
  exceptions of the conventions. Messages follow the conventions' format.
- Kernels never call into Python. They return a `WarningFlags` record (a count per warning class
  and the total) which the binding turns into at most one warning per class after the kernel
  returns and the GIL is held again.
- `AccuracyWarning` checks are fused into kernels: one comparison against the domain bounds per
  element, counted into the flags. A family whose check costs more than 1% (measured) leaves it
  off by default, as the conventions allow.

## 8. Results that write into existing arrays

- Element-wise functions and reductions accept `out=`: an existing writeable array with exactly the
  result's shape and dtype. It avoids an allocation in loops. No other argument writes in place.

## 9. Printing

Printing follows Python's convention for `repr`: the text is an expression that rebuilds the
object. `str` gives the same text.

```
pyst.array([[1.0, 2.5, nan],
            [-3.0, 1e+20, 0.125]], dtype=float64)

pyst.array(["a", "bc"], dtype=string)
```

- The dtype is always written, so that equal digits of different dtypes stay distinguishable.
- Floats use the shortest text that reads back to the same value, as Python's own `float` repr.
  Values use Python's spelling: `nan`, `inf`, `True`, `False`, `(1+2j)`; strings are quoted.
- Columns are aligned within an array; rows wrap at the console width with continuation lines
  indented under the first bracket.
- Arrays with more than `threshold` elements (default 1000) show the first and last three entries
  per axis with `...` between; the result then no longer reads back, as for Python's own
  abbreviated output.
- Widths of East Asian characters count as two columns.
- Frames print as a table, because a table is what a frame is read as: a first line
  `DataFrame(rows=2, columns=3)`, then the column names with their dtypes, then the rows.
```
DataFrame(rows=2, columns=3)
      x        y        g
float64  float64   string
    1.0     2.50      "a"
   -3.0     0.13      "b"
```
- `pyst.set_print_options(threshold=, edge_items=, width=)` changes the defaults.

## 10. Measurements that confirm this design (L0 step 6)

| Measurement | Target |
|---|---|
| Scalar call overhead | at most the interpreter's built-in functions |
| Small-array call overhead (10 elements) | at most the fastest comparator |
| Element-wise throughput, large arrays | at least 90% of memory bandwidth for streaming operations |
| Reductions, large arrays | at least the fastest comparator at 1 and 10 threads |
| Thread scaling | near-linear up to 10 threads where memory bandwidth allows |
| Bit identity | identical results at 1, 3 and 10 threads |

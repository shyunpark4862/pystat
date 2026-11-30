# L0 foundation design

The parts every module builds on: memory, arrays, dtype dispatch, iteration, threads, the call
path from Python, errors and warnings, and printing. Decisions here are expensive to change later,
so each one names the measurement that confirms it in step 6 of the layer cycle.

## 1. Memory

- `Buffer` owns one allocation and carries its own atomic reference count (an intrusive count,
  held through `BufferRef`). Arrays, views, string data and exported buffers share it. The header
  and the data of a buffer share one block from the system allocator, so a new array costs one
  allocation; only large zeroed buffers (below) and wrapped foreign memory, which keeps its
  release function, use a separate header. `Buffer::wrap_in_place` wraps foreign memory whose
  description lives in the buffer's own storage (the `Py_buffer` of an imported buffer, the
  managed tensor of a DLPack import), so an import costs one allocation too.
- Alignment is 64 bytes (one cache line on this machine; also the `.pyst` buffer alignment).
- Allocation: from the system allocator, which reuses released pages; fresh anonymous pages
  cost a page fault on first touch, which made an 8 MB copy three times slower. Each thread
  keeps the blocks of the small buffers it releases (up to 1 KiB of data, eight per 64-byte
  size class) for reuse, since the allocator's release of a small block costs more than a small
  array operation; the sanitizer build caches nothing, so that it sees every use of released
  memory.
- Zeroed buffers of at least 1 MiB come from pages the system already cleared, so they cost no
  writes: fresh anonymous pages (`mmap`) when they may stay untouched (`zeros`), `calloc` when
  the caller writes into them at once (`eye`), whose pages are five times cheaper to touch.
  `full` and every other creation function write.
- Allocation failure raises `MemoryError` naming the requested size.
- Read-only buffers (memory-mapped files, imported read-only memory) keep a read-only flag that
  every view inherits.

## 2. Arrays

- An array is: buffer, byte offset, dtype, ndim (at most 32), shape and strides (`int64`, strides
  in bytes, may be zero or negative), and flags (writeable, C-contiguous, F-contiguous).
- Shape and strides keep up to six dimensions inside the array object and move to the heap only
  beyond that, so creating, copying and destroying an array of up to six dimensions allocates
  nothing but its buffer.
- New arrays are always C-contiguous (row-major). There is no `order=` argument: one layout for
  results keeps behaviour predictable, and transposed views cover the other layout.
- Basic indexing (integers, slices, `None` for a new axis) returns a view. Integer-array and
  boolean-mask indexing return copies. A view keeps its buffer alive.
- Integer-array and mask indexing: the binding applies the basic parts of the key and hands a
  selection (outer axes, the broadcast indices, inner axes) to gather and scatter kernels in
  `cpp/array/indexing`. They copy words of the item size, copy whole inner runs with `memcpy`,
  and run in fixed blocks. A mask's positions come from a parallel count per block and a running
  sum in block order; compaction and masked assignment do not branch on the mask. A scalar or
  one-element value is written to every selected position without a temporary. Out-of-bounds
  indices are reported (the first in result order) before anything is written. When a selection
  repeats an element, the value last in result order wins at any thread count: with more than
  one thread, a bitmap per lane finds repeats, and a selection with repeats is written in order.
- `take_along_axis` (and the string paths of sorting and partitioning) run one blocked strided
  kernel over the result that reads each element through its index, reporting the first index
  outside the axis.
- Two arrays overlap when the byte ranges of their elements intersect (`may_share_memory`),
  whichever buffer objects own the memory, so two imports of one external buffer count as
  overlapping. Assignment copies an overlapping source first; an `out=` that overlaps an input
  receives the result through a temporary.
- There are no zero-dimensional arrays; the binding layer turns a shape `()` result into a Python
  scalar of the matching kind.
- Strings (conventions section 9): elements are 16-byte views `{length, prefix, buffer, offset}`;
  the array keeps a list of shared data buffers and one append buffer.
- The string heap reads without locks: its block directory is a fixed array of segments that never
  move, and a block's bytes are written before any element refers to them. Writers take a mutex.
  A parallel loop that makes strings (copying elements of another heap) appends through a
  `StringAppender`: block b of the loop writes into its own storage, which becomes a reserved heap
  block in block order, so the heap's bytes and the elements' `{buffer, offset}` are the same for
  any thread count. Loops below the serial threshold append directly on the calling thread.
  Casts between strings and numbers run in such parallel blocks.
- A string result may adopt its input's heap blocks instead of copying the bytes it reuses
  (`StringHeap::adopt`, conventions section 9), when the input's heap holds at most four bytes per
  byte of the result's elements.
- Every array is item-aligned: its first element and the strides of its axes longer than 1 are
  multiples of its item size. Buffers are 64-byte aligned and views step by whole elements, so
  this holds by construction; `asarray` copies imported memory that is not aligned. Typed loops
  therefore read every array through typed pointers, and the iterator never checks addresses.
- Interoperability: the buffer protocol in both directions (numeric dtypes), DLPack import and
  export, `to_numpy`; `__array_ufunc__ = None` so that other libraries' operators refuse to mix.
- `asarray` takes the buffer protocol first and DLPack (`__dlpack__`) otherwise. DLPack import
  accepts the CPU device only (others are a `ValueError`), asks for a versioned capsule
  (`max_version=(1, 0)`) and falls back to the legacy one for producers without it; the versioned
  read-only flag makes a read-only array, element strides become byte strides, and the managed
  tensor lives in the buffer's own storage, whose release calls the producer's deleter, so the
  producer stays alive while any view does. Foreign element types (conventions section 4.3) and
  unaligned memory are copied, and the imported memory is released at once.
- DLPack export (`__dlpack__`, `__dlpack_device__`, CPU only): a consumer that passes
  `max_version` with a major version of at least 1 gets a versioned capsule (version 1.0) whose
  flags mark a read-only array; otherwise the legacy capsule, which cannot say so, and a read-only
  array is then a `ValueError` unless `copy=True` exports a copy. The managed tensor holds a
  reference to the array's buffer, released by its deleter. String arrays have no DLPack element
  type (`TypeError`).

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
- The iterator classifies every operand of each inner run as contiguous (unit stride; arrays are
  item-aligned, section 2), scalar (stride 0, broadcast) or strided, and calls a typed loop
  `void(const A* a, const B* b, R* out, int64 n)` for that case: both inputs contiguous, one
  scalar, an output that is the very same elements as an input (in place), or byte steps for
  anything else. The typed loops are plain counted loops that clang auto-vectorizes (NEON, 128
  bits); every variant applies the same scalar operation to each element, so results do not
  depend on the layout, the run boundaries or the thread count. Where auto-vectorization is not
  enough, a thin layer over clang's vector extensions or NEON intrinsics is used. No assembly.
- The loops of each operation and dtype sit in a table of function pointers (`BinaryLoop`,
  `UnaryLoop` in `cpp/array/loops.hpp`), one translation unit per kernel family (arithmetic,
  comparisons and bitwise, real unary, complex unary).
- An input whose dtype differs from the compute dtype is cast on load: chunks of 512 elements
  are converted into a buffer by the cast loop of `cast.cpp` and the typed loop reads the buffer.
- Each loop declares its work per element in units of one addition; blocks hold 65536 units of
  work (at least 1024 elements), so the serial threshold depends on the work and not on the rank
  or the row length.
- Reductions use pairwise summation within fixed-size blocks and combine blocks in a fixed order
  (conventions section 8), so the result does not depend on the thread count and is more accurate
  than a running sum.
- The evaluation order of a reduction is a function of the values and the shape only, never of
  the memory layout: `x`, `x.copy()` and a transposed or reversed view holding the same values give
  the same bits. Several reduced axes are reduced one at a time, the last first, each over the
  partial results of the one after it. Along one axis, sums, products and means split the axis
  into chunks of 8192 elements, sum each pairwise and combine the chunk results pairwise; var, std
  and log_sum_exp use one pairwise tree over the whole axis whose subtrees of at most 8192 elements
  are the parallel work. Min, max, argmin, argmax, any and all fold in index order (first of equal
  values, first nan).
- No reduction copies its input. When the reduced axis is the most contiguous one, each line is
  reduced along memory. Otherwise a tile of neighbouring results along the most contiguous kept
  axis is computed together, one row of the reduced axis at a time, evaluating the same tree for
  every lane (axis-0 sums of a C-ordered matrix, full sums of a transposed one).
- Var and std take two passes (the mean, then the corrected sum of squared deviations), log_sum_exp
  two (the largest value, then the sum of exponentials); each pass is chunked and parallel like a
  sum, so a full reduction of one long axis uses every thread, and no pass allocates per line.
- Weights are converted to float64 in their own shape and broadcast on load. `nan="raise"` costs
  no extra pass: a nan in the input makes some result nan, and only then is the input searched.
- Results go straight into `out` unless `out` shares memory with an input or the call can still
  fail after the reduction (`nan="omit"` or `"raise"`, weighted var and std); then they are
  written to a new array first and copied, so `out` is untouched on error.

## 5. Threads

- One pool, created on first use, with one worker per performance core (10). Worker threads run at
  the `USER_INTERACTIVE` quality-of-service class so that the scheduler places them on
  performance cores.
- `pyst.set_num_threads(n)` changes how many workers take part, not the pool size.
  `PYSTAT_NUM_THREADS` sets the initial value (the golden and benchmark tools use it).
- Work is split into blocks whose size depends on the data, not on the thread count. Workers take
  blocks from a shared atomic counter (dynamic assignment); results are combined in block order.
  Independent work (each block writes its own results, or results that combine exactly) may size
  its blocks by the thread count through `independent_blocks`.
- Below a size threshold the calling thread does the work alone; the threshold is set per kernel
  family from benchmarks (`kSerialElements`, 2^15, for cheap elements).
- Every module splits work with the helpers of `base/thread_pool.hpp`: `parallel_blocks` (fixed
  blocks), `parallel_lines` (independent lines of uneven work) and `parallel_stable_partition`
  (a two-pass stable partition over parallel blocks, whose positions do not depend on the
  thread count; string sets and random orders use it).
- Kernels keep scratch buffers per thread in `base/workspace.hpp`; a buffer above 128 MiB is freed
  when its last user is done.
- A parallel region entered from inside another runs serially on the current thread.
- Kernels on inputs of at least 2^14 elements release the GIL (`maybe_without_gil` in
  `bind/bindings.hpp`). Several Python threads may call into the pool at once; their tasks queue
  in the same pool.
- Accelerate and the Korean analyzer are called outside parallel regions only (conventions
  section 8).

## 6. The call path

Measured in P1: a scalar call through the binding library costs about 40 ns, against about 31 ns
for the interpreter's own built-in functions. Small calls decide comparisons for small inputs, so
public functions do not go through the binding library's dispatch: each one is a CPython built-in
with the fast-call convention, registered by one registrar (`def` and `def_method` in
`cpp/bind/call.hpp`).

- `def(m, name, body, nb::arg(...)..., nb::kw_only(), nb::arg(...) = default..., doc)` takes the
  parameter annotations of the binding library and a body that receives every argument as an
  `nb::handle`, None included. The registrar builds the text signature
  (`sum(x, *, axis=None, keepdims=False, nan='propagate', out=None)`) that `inspect.signature` and
  `help` show, and keeps the defaults as Python objects. `def_method` defines methods of the C++
  classes (`ndarray.astype`, `SparseMatrix.asformat`) the same way.
- One argument reader serves every function. A call with exactly the positional arguments and no
  keywords runs the body on the arguments where CPython passes them, with the defaults of the
  options, without a copy. Str defaults are interned, so that `nan_arg` finds them, like the
  values written in Python code, by pointer. Any other call is read by name (interned keywords
  by pointer, others by value), and every mismatch raises `TypeError` in the format of
  conventions section 7: `sum: unknown keyword argument 'axs'; did you mean 'axis'?`,
  `sum: takes 1 positional argument, got 2; options are keyword-only, for example axis=None`,
  `hypot: missing argument 'b'; pass a value for 'b'`.
- The body reads its arguments with the readers of `cpp/bind/convert.hpp` (`array_arg`,
  `elementwise_arg`, `sequence_arg`, `bool_arg`, `float_arg`, `non_negative_arg`, `index_arg`,
  `choice_arg`, `nan_arg`, `axis_arg`, `axes_arg`, `out_arg`, `tolerance_arg`, `count_arg`,
  `dtype_arg`, `shape_arg`, `generator_arg`), so a wrong type gets the pystat message and a bool
  is never read as a number. Results go through `result_object`: an array of shape `()` becomes a
  Python scalar. Named-tuple results of every module are built from their items by one helper
  (`named_tuple`).
- A function may carry a fast path, a template argument of its entry that sees the call before the
  reader: the element-wise functions compute one Python float (or complex, or two floats) with the
  float64 loop on one element, and `special.erf` a float inside its guaranteed domain with its
  kernel. Each gives the bits of the general path and declines everything else (arrays, other
  types, values that warn), which then takes the general path. Registrations with the same fast
  path share a table of entries; the others take one of a fixed set of general entries, because
  CPython passes a built-in nothing but `self` to tell registrations apart, and `self` stays null
  so that functions print, pickle and document as ordinary built-ins.
- The ndarray operators, comparisons, indexing, assignment, `len` and the properties `shape`,
  `dtype`, `ndim`, `size` and `T` are type slots and C getters of the ndarray type, which CPython
  calls directly instead of looking up a special method.
- Python numbers are computed without an array: the number is read into an element on the stack,
  and `unary_element` and `binary_element` run the same strided loop with zero steps and the
  same cast on load that a zero-dimensional array runs, so results, dtypes, warnings and errors
  are those of the array path. A number that is an operand of an array operation enters the
  kernel as a borrowed zero-dimensional array over that element.
- Arrays are borrowed from their Python objects (`array_ptr`, `array_arg`), never copied, and
  results move into instances of the ndarray type, which nanobind keeps in a pool. A new array
  costs one allocation, its buffer (section 1).
- Kernels allocate nothing else on the small-call path: shapes, strides and axis lists are small
  vectors, and `parallel_for` takes a reference to its body.
- Kernels release the GIL through one helper, `maybe_without_gil(work, body)`, when the work
  reaches 2^14 element passes (section 5); dense linear algebra counts 16 passes per input
  element. A Python error raised by a callback while the GIL is released is raised again once it
  is held.
- Warnings are emitted only by `emit_warnings`, after the kernel returns.
- Argument checks (no implicit array coercion, dtype checks, frame acceptance) happen in C++.
  There is no Python wrapper around compute functions. The binding files hold the argument checks
  only; the computation is in the kernels of the module (for the array core `cpp/array`, where
  sorting and sets are in `order`, counting and histograms in `histogram`, and quantiles in
  `quantile`).
- Target, measured in step 6: the overhead of a scalar call is at most that of the interpreter's
  built-in functions, and the overhead of a call on a small array is at most that of the fastest
  comparator.

## 7. Shared helpers in base

`cpp/base` holds what several modules use, so that each mechanism exists once: the buffers and
the thread helpers above, the per-thread workspaces, double-double arithmetic in scalar and NEON
lane forms (`double_double.hpp`, `double_double_lanes.hpp`) with its constants generated by
`tools/approx.py`, the piecewise polynomials that tool generates (`polynomial.hpp`), the dtype
visitors and element traits (`visit_numeric`, `visit_real`, `visit_float`) and `with_item_word`,
which moves elements as words of their item size, and the small vector that keeps shapes inside
the array object. The modules of L0 depend only on those before them in the order base, array,
strings, random, special, linalg, fft, sparse (docs/modules.md; checked by
tests/test_conventions.py against tools/layers.py).

## 8. Errors and warnings

- C++ throws `pyst::TypeError`, `pyst::ValueError`, `pyst::ZeroDivisionError`,
  `pyst::LinAlgError` and `pyst::MemoryError`; the bindings translate them into the Python
  exceptions of the conventions. Messages follow the conventions' format.
- Kernels never call into Python. They return a `WarningFlags` record (a count per warning class
  and the total) which the binding turns into at most one warning per class after the kernel
  returns and the GIL is held again. Casts also record the kind of loss of their dtype pair
  (`cast_loss`), so that a `CastWarning` states it ("had a fractional part and were truncated
  toward zero"). A real-to-integer cast has three kinds (a fraction, a value out of range, nan or
  inf); when values changed, a scan of the source finds which occurred and the message names
  exactly those. Kinds of different dtype pairs in one call give the general text.
- `AccuracyWarning` checks are fused into kernels: one comparison against the domain bounds per
  element, counted into the flags. A family whose check costs more than 1% (measured) leaves it
  off by default, as the conventions allow.

## 9. Results that write into existing arrays

- Element-wise functions (`where`, `clip`, `isclose` and the functions of `pyst.special` and
  `pyst.strings` with numeric or bool results included), reductions (`quantile`, `median`,
  `vector_norm` and `matrix_norm` included: a reduction is a function with `keepdims`) and
  cumulative operations accept `out=`: an existing writeable array with exactly the result's
  shape and dtype. It avoids an allocation in loops. Functions with string results take no
  `out=`, since their lengths are not known in advance. No other argument writes in place.
- A kernel writes straight into a C-contiguous `out` when it reads no input after writing
  (`contiguous_out`); otherwise, and for a strided `out`, it writes a new array that `deliver`
  copies into `out`. `quantile`, `median` and the norms compute every row before writing, so
  an error leaves `out` untouched, as it does for the reductions.
- Augmented assignment (`x += y`) writes the result straight into `x` when it has `x`'s dtype and
  shape (`binary_assign`); otherwise it computes a temporary and casts it into `x`.

## 10. Printing

An array has two text forms. `repr` is an expression that rebuilds the array; `str` shows the
values alone, for reading.

```
>>> x = pyst.array([[1.0, 2.5, nan], [-3.0, 10.0, 0.125]])
>>> x
pyst.array([[ 1.   ,  2.5  ,    nan],
            [-3.   , 10.   ,  0.125]])
>>> print(x)
[[ 1.     2.5      nan]
 [-3.    10.     0.125]]
>>> pyst.array([1, 2], dtype=pyst.int32)
pyst.array([1, 2], dtype=int32)
```

- `repr` writes `, dtype=<name>` only when the values alone would give another dtype: bool, int64,
  float64, complex128 and string are the dtypes `pyst.array` chooses for Python values, and float64
  for an empty list. So the text always rebuilds the same dtype.
- Floats keep the shortest digits that read back to the same value, so `repr` rebuilds the array
  exactly. Integral values end in a bare point (`1.`).
- One notation per array: fixed when every finite value would print in fixed notation on its own
  (decimal exponent in [-4, 16)), scientific otherwise. Points line up: integer parts are
  right-aligned, fractions are padded with spaces (fixed) or zeros (scientific). Complex values lay
  out their real and imaginary parts the same way (`1.+2.j`).
- Values use Python's spelling: `nan`, `inf`, `True`, `False`; strings are quoted.
- Columns are aligned within an array; rows wrap at the console width with continuation lines
  indented under the first bracket.
- Arrays with more than `threshold` elements (default 1000) show the first and last three entries
  per axis with `...` between; the result then no longer reads back, as for Python's own
  abbreviated output.
- Widths of East Asian characters count as two columns.
- Frames print as a table, because a table is what a frame is read as: the column names, their
  dtypes, the rows with their labels, and a last line with the size. Each column is laid out as
  an array is.
```
         x        y        g
   float64  float64   string
0       1.    2.5        'a'
1      -3.    0.125      'b'

[2 rows x 3 columns]
```
- `pyst.set_print_options(threshold=, edge_items=, width=)` changes the defaults.

## 11. Measurements that confirm this design (L0 step 6)

Ratios are comparator time over pystat time, the geometric mean over the size sweep of
`bench/cases/array.py` (baselines in `bench/baselines/`, shortfalls in
`docs/status/bench-L0.md`).

| Measurement | Target | Measured |
|---|---|---|
| Scalar call overhead | at most the interpreter's built-in functions | 0.92 to 1.07 against `math` and `cmath` (`exp`, `sin`, `sqrt`, `atan2`): parity, the shared floor of docs/process.md 5.4 |
| Small-array call overhead (10 elements) | at most the fastest comparator | inside the sweep of every case below |
| Element-wise throughput | at least the fastest comparator | arithmetic and comparisons 1.2 to 3.3 against numpy at 1 thread, 1.5 to 4.1 at 10; mathematical functions 1.2 to 2.5 and 2.3 to 6.8; casts 0.94 (`float64` to `int32`, which counts lossy elements for `CastWarning`) to 4.0 |
| Reductions | at least the fastest comparator at 1 and 10 threads | sums, means, variances and extrema 1.3 to 7 at 1 thread, 2.2 to 10 at 10; `log_sum_exp` 11 and 23 against scipy |
| Sorting, sets, indexing | at least the fastest comparator | 1.25 to 23 against numpy and polars |
| Bit identity | identical results at 1, 3 and 10 threads | `tools/golden.py check` |

// SPDX-License-Identifier: MIT
/**
 * @file
 * Element-wise drivers of the batched kernels (docs/design/special.md section 1): broadcasting,
 * conversion on load, deterministic parallel blocks and the AccuracyWarning count, for arrays of
 * any shape, strides and accepted dtype. The bindings and upper layers share them.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <span>

#include "array/ndarray.hpp"
#include "base/warnings.hpp"
#include "special/special.hpp"

namespace pyst::special {

/**
 * A batched real kernel over contiguous runs: x[i] points at the n values of argument i, y[k] at
 * the n values of result k. Usually a lambda that calls one of the batched kernels of
 * special.hpp.
 */
using RealBatch = std::function<void(const double* const* x, double* const* y, std::int64_t n,
                                     DomainCount& count)>;

/**
 * A batched float32 kernel over contiguous runs, as RealBatch: for functions whose float32 values
 * are computed by kernels of their own (docs/design/special.md section 1).
 */
using Real32Batch =
    std::function<void(const float* const* x, float* const* y, std::int64_t n, DomainCount& count)>;

/** A batched complex kernel of one argument. */
using ComplexBatch =
    std::function<void(const Complex* z, Complex* w, std::int64_t n, DomainCount& count)>;

/** A batched integer kernel of two arguments. */
using IntegerBatch = std::function<void(const std::int64_t* a, const std::int64_t* b,
                                        std::int64_t* r, std::int64_t n)>;

/** Arguments and results of one call, at most this many of each. */
inline constexpr std::size_t kMaxArguments = 4;
inline constexpr std::size_t kMaxResults = 3;

/**
 * Evaluate `kernel` element-wise. The arguments, of any real dtype, broadcast to the common shape
 * of the results; they are converted to float64 block by block, never as whole temporaries. Each
 * result is float64 or float32 and receives the float64 values rounded once. A result may be an
 * argument; an argument that overlaps a result in any other way is copied first.
 *
 * `cost` is the typical work of one element in units of one addition (about 0.2 ns on the target
 * machine, as for strided_loop); it sets the size of the parallel blocks and the size below which
 * the call runs on one thread. Results do not depend on it: every element is evaluated alone.
 *
 * Safe to call without the GIL.
 *
 * @return The AccuracyWarning count and the number of elements.
 * @pre 1 to kMaxArguments arguments and 1 to kMaxResults writeable results, which do not overlap
 *      each other.
 */
WarningFlags evaluate(const RealBatch& kernel, std::span<const NDArray* const> args,
                      std::span<const NDArray> results, std::int64_t cost);

/**
 * The same with a float32 kernel: when `kernel32` is not empty and every argument and result is
 * float32, the elements go to it in their own dtype, with `cost32` the work of one of its
 * elements; otherwise to `kernel`.
 */
WarningFlags evaluate(const RealBatch& kernel, const Real32Batch& kernel32,
                      std::span<const NDArray* const> args, std::span<const NDArray> results,
                      std::int64_t cost, std::int64_t cost32);

/**
 * The same for a complex kernel: `z` is complex64 or complex128 (converted to complex128 on load)
 * and `result` complex64 or complex128 of z's broadcast shape.
 */
WarningFlags evaluate(const ComplexBatch& kernel, const NDArray& z, const NDArray& result,
                      std::int64_t cost);

/**
 * The same for an integer kernel: `a` and `b` of integer dtypes are converted to int64 on load,
 * and the int64 values are stored into `result` (uint8, int32 or int64) with wrapping.
 */
void evaluate(const IntegerBatch& kernel, const NDArray& a, const NDArray& b,
              const NDArray& result);

} // namespace pyst::special

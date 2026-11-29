// SPDX-License-Identifier: MIT
/**
 * @file
 * Conversion between dtypes (conventions section 4). Casts never fail; lossy conversions follow
 * fixed rules and are counted for CastWarning.
 */

#pragma once

#include "array/ndarray.hpp"
#include "base/warnings.hpp"

namespace pyst {

/**
 * A new C-contiguous array with the elements of `source` converted to `to`.
 *
 * @param flags  Receives the number of elements whose value changed under a lossy rule, and the
 *               number of elements converted.
 * @throws TypeError when either dtype is `string` and the other is not.
 */
NDArray cast(const NDArray& source, DType to, WarningFlags& flags);

/**
 * Convert the elements of `source`, broadcast to the shape of `target`, into `target`.
 *
 * @pre `target` is writeable and `source` broadcasts to its shape.
 */
void cast_into(const NDArray& source, const NDArray& target, WarningFlags& flags);

/**
 * Convert `n` elements from `src` to `dst`, which advance `src_step` and `dst_step` bytes per
 * element; returns the number of elements whose value changed under a lossy rule. Contiguous,
 * aligned operands take a vectorized loop. Kernels that cast on load call it per block.
 */
using CastLoop = std::int64_t (*)(char* dst, std::int64_t dst_step, const char* src,
                                  std::int64_t src_step, std::int64_t n);

/** The conversion loop from `from` to `to`; both are numeric (not `string`). */
CastLoop cast_loop(DType from, DType to);

/** Element types of external buffers that have no pystat dtype (conventions section 4.3). */
enum class ForeignType { Int8, Int16, UInt16, UInt32, UInt64, Float16 };

/** The dtype a foreign element type converts to: int32, int64 or float32. */
DType foreign_target(ForeignType from);

/**
 * A new C-contiguous array of foreign_target(from) with the elements of external memory at
 * `data`, laid out by `shape` and byte `strides`. The conversion is exact except for uint64
 * values above the int64 range, which wrap and are counted in `flags`.
 */
NDArray convert_foreign(ForeignType from, const char* data, const Shape& shape,
                        const Shape& strides, WarningFlags& flags);

/** Work per element of a conversion, in the units of strided_loop. */
inline constexpr std::int64_t kCastCost = 1;

/** The warning text of casts, for emit_warnings. */
inline constexpr const char* kCastWhat = "values could not be represented exactly";
inline constexpr const char* kCastHandled = "and were converted by the documented casting rule";

} // namespace pyst

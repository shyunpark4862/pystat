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

/** The warning text of casts, for emit_warnings. */
inline constexpr const char* kCastWhat = "values could not be represented exactly";
inline constexpr const char* kCastHandled = "and were converted by the documented casting rule";

} // namespace pyst

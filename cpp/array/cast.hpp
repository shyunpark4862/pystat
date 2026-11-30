// SPDX-License-Identifier: MIT
/**
 * @file
 * Conversion between dtypes (conventions section 4). Casts never fail; lossy conversions follow
 * fixed rules and are counted for CastWarning.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <utility>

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
 * element; returns the number of elements whose value changed under a lossy rule. Contiguous
 * operands take a vectorized loop. Kernels that cast on load call it per block.
 *
 * @pre `dst` and `src` are aligned to their item sizes, as the elements of every array are.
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

/**
 * The kinds of information a cast loses (conventions sections 4.2 and 4.4), which name the loss
 * in a CastWarning.
 */
enum class CastLoss : std::uint8_t {
    Range,     ///< Between floating-point dtypes: a value outside the narrower range.
    Precision, ///< Integer to floating point: an integer beyond the exactly representable ones.
    Fraction,  ///< Real to integer: a finite value in range with a fractional part.
    Saturated, ///< Real to integer: a finite value outside the integer range.
    NonFinite, ///< Real to integer: nan or inf.
    Wrap,      ///< Integer to a narrower integer: a value out of range.
    Imaginary, ///< Complex to real: a nonzero imaginary part.
    TextNan,   ///< Text to a real or complex dtype: unreadable text.
    TextZero,  ///< Text to an integer dtype: unreadable or out-of-range text.
    TextFalse, ///< Text to bool: text other than "true" and "false".
};

/**
 * The kind of loss of a cast from `from` to `to`, if a cast between them has a single kind. A
 * real-to-integer cast has three, which real_to_int_losses tells apart.
 */
std::optional<CastLoss> cast_loss(DType from, DType to);

/** Record in `flags` that values changed by a loss of kind `loss`. */
void note_cast_loss(WarningFlags& flags, CastLoss loss);

/**
 * Record in `flags` that values changed by the cast from `from` to `to`, the kind of cast_loss.
 * A real-to-integer cast records nothing here: it needs the values (the overloads below).
 */
void note_cast_loss(WarningFlags& flags, DType from, DType to);

/**
 * Record in `flags` that values of `source` changed by the cast to `to`: the kind of cast_loss,
 * or for a real-to-integer cast the kinds its elements show, found by a scan that runs only when
 * values changed.
 */
void note_cast_loss(WarningFlags& flags, const NDArray& source, DType to);

/**
 * The bits (1 << CastLoss) of the kinds of loss among the `n` real values of dtype `from` at
 * `data` with byte stride `stride` cast to the integer dtype `to`.
 */
std::uint16_t real_to_int_losses(const char* data, std::int64_t n, std::int64_t stride, DType from,
                                 DType to);

/**
 * The text of a CastWarning, for emit_warnings: what the affected values are and how they were
 * handled. A single recorded kind of loss is named; several, or none, give the general text.
 */
std::pair<const char*, const char*> cast_warning_text(const WarningFlags& flags);

/** The general text of a CastWarning, used where the kind of loss is not recorded. */
inline constexpr const char* kCastWhat = "values could not be represented exactly";
inline constexpr const char* kCastHandled = "and were converted by the documented casting rule";

} // namespace pyst

// SPDX-License-Identifier: MIT
/**
 * @file
 * The kernels of pyst.strings. Arguments are already checked by the bindings; every function
 * runs in parallel blocks that depend on the element count only, so results and heap layouts are
 * the same at any thread count.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "array/ndarray.hpp"

namespace pyst::strings {

/**
 * Length of every string in code points, or in bytes when `bytes` is set (int64), written into
 * `out` when given (and out returned).
 *
 * @throws ValueError when `out` does not have the result's shape and dtype.
 */
NDArray length(const NDArray& x, bool bytes, const NDArray* out);

/** The case mappings of lower and upper. */
enum class CaseMap { Lower, Upper, Fold };

/** Simple Unicode lower or upper case, or full case folding. */
NDArray change_case(const NDArray& x, CaseMap map);

/** Unicode normalization with utf8proc `options` (a form and UTF8PROC_STABLE). */
NDArray normalize(const NDArray& x, int options);

/**
 * Remove white space, or the code points of `chars` when given, from the left and right ends.
 */
NDArray strip(const NDArray& x, const std::optional<std::string>& chars, bool left, bool right);

/** Where pad puts the fill. */
enum class Side { Left, Right, Both };

/** Pad to `width` code points with the UTF-8 of one code point, `unit`. */
NDArray pad(const NDArray& x, std::int64_t width, Side side, std::string_view unit);

/** Code points [start, stop) of each string; negative positions count from the end. */
NDArray slice(const NDArray& x, std::optional<std::int64_t> start,
              std::optional<std::int64_t> stop);

/** The searches of contains, starts_with, ends_with, count and find. */
enum class Search { Contains, StartsWith, EndsWith, Count, Find, FindLast };

/**
 * A search of pattern `args[1]` in text `args[0]`, broadcast together. Contains, StartsWith and
 * EndsWith give bool; Count the number of non-overlapping occurrences; Find and FindLast the
 * code-point position of the first or last occurrence, or -1 (int64). The result is written into
 * `out` when given (and out returned).
 *
 * @throws ValueError naming `name` when the arguments do not broadcast, or when `out` does not
 *         have the result's shape and dtype.
 */
NDArray search(const std::vector<NDArray>& args, Search kind, const NDArray* out, const char* name);

/** Replace `args[1]` by `args[2]` in `args[0]`, at most `limit` times when limit >= 0. */
NDArray replace(const std::vector<NDArray>& args, std::int64_t limit);

/** Element-wise concatenation of the broadcast `args` with `separator` between the parts. */
NDArray concat(const std::vector<NDArray>& args, std::string_view separator);

/**
 * Split the strings of one-dimensional `x` at `separator`, or at runs of white space when it is
 * not given, at most `limit` times when limit >= 0. Returns the parts and the offsets.
 */
std::pair<NDArray, NDArray> split(const NDArray& x, const std::optional<std::string>& separator,
                                  std::int64_t limit);

/**
 * Join values[offsets[i]:offsets[i + 1]] with `separator`.
 *
 * @throws ValueError when the offsets decrease or leave the range of values.
 */
NDArray join(const NDArray& values, const NDArray& offsets, std::string_view separator);

} // namespace pyst::strings

// SPDX-License-Identifier: MIT
/**
 * @file
 * Text forms of arrays: the expression that rebuilds an array, and its bare values.
 */

#pragma once

#include <cstdint>
#include <string>

#include "array/ndarray.hpp"

namespace pyst {

/** Process-wide settings of the text form. */
struct PrintOptions {
    std::int64_t threshold = 1000; ///< Arrays with more elements are summarized.
    std::int64_t edge_items = 3;   ///< Entries shown at each end of a summarized axis.
    std::int64_t width = 80;       ///< Line width before wrapping.
};

/** The current settings. */
PrintOptions& print_options();

/** The text of one floating-point value as Python's float repr writes it. */
std::string format_double(double value);

/** The text of one float32 value: its shortest round-trip digits in Python's layout. */
std::string format_float(float value);

/**
 * `pyst.array([...])` for `array`, with `, dtype=<name>` unless the values alone give that dtype
 * (bool, int64, float64, complex128 or string; float64 for an empty array).
 */
std::string format_array(const NDArray& array);

/** The values of `array` in nested brackets separated by spaces, without the expression. */
std::string format_array_values(const NDArray& array);

/** The text Python's str() gives for one numeric element (used by casts to string). */
std::string format_number(const char* p, DType d);

/** Columns occupied by UTF-8 text in a terminal: East Asian wide characters count as two. */
std::size_t display_width(std::string_view text);

} // namespace pyst

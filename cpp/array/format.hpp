// SPDX-License-Identifier: MIT
/**
 * @file
 * Text form of arrays: a Python expression that rebuilds the array.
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

/** `pyst.array([...], dtype=<name>)` for `array`. */
std::string format_array(const NDArray& array);

/** The text Python's str() gives for one numeric element (used by casts to string). */
std::string format_number(const char* p, DType d);

/** Columns occupied by UTF-8 text in a terminal: East Asian wide characters count as two. */
std::size_t display_width(std::string_view text);

} // namespace pyst

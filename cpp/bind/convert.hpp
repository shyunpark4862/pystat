// SPDX-License-Identifier: MIT
/**
 * @file
 * Conversion between Python values and array elements, shared by the array bindings.
 */

#pragma once

#include <nanobind/nanobind.h>

#include "array/ndarray.hpp"
#include "array/string_heap.hpp"
#include "base/warnings.hpp"

namespace pyst::bind {

namespace nb = nanobind;

/** The kinds of Python scalar accepted as array elements. */
enum class PyScalar { Bool, Int, Float, Complex, Str, None };

/** The kind of `value`, or PyScalar::None when it is not a Python bool, int, float, complex or str.
 */
PyScalar scalar_kind(nb::handle value);

/** The dtype a Python scalar takes when no dtype is given: bool, int64, float64, complex128 or
 * string. */
DType natural_dtype(PyScalar kind);

/** One element of a numeric dtype held by value, for a Python scalar that enters a kernel. */
struct ScalarElement {
    alignas(16) char bytes[16];
    DType dtype = DType::Float64;
};

/**
 * Read the Python number `value` as one element of the numeric dtype `d`, following the casting
 * rules, without allocating: the same element and counts as scalar_array.
 *
 * @throws TypeError naming `function` when `value` is not a Python number, and when exactly one
 *         of `value` and `d` is a string.
 * @pre Not both of `value` and `d` are strings (scalar_array handles that case).
 */
void scalar_element(nb::handle value, DType d, WarningFlags& flags, const char* function,
                    ScalarElement& out);

/**
 * Write the Python scalar `value` as one element of dtype `d` at `p`, following the casting rules;
 * lossy conversions are counted in `flags`.
 *
 * @throws TypeError naming `function` when `value` is not a Python number.
 */
void store_scalar(nb::handle value, DType d, char* p, WarningFlags& flags, const char* function);

/** A one-element array holding `value` in dtype `d` (shape {1}). */
NDArray scalar_array(nb::handle value, DType d, WarningFlags& flags, const char* function);

/** The Python scalar of the element at `p`; string elements need the array's heap. */
nb::object element_to_python(const char* p, DType d, const StringHeap* heap = nullptr);

/** The Python scalar of the only element of `a` (shape () or one element). */
nb::object first_to_python(const NDArray& a);

/**
 * Read a shape argument: an int or a tuple or list of ints (booleans are rejected).
 *
 * @throws TypeError naming `function` for any other object.
 */
Shape shape_arg(nb::handle value, const char* function);

/**
 * An operand of an element-wise function: a pystat.ndarray, or a Python number as a
 * zero-dimensional array of its natural dtype (`scalar` is then set).
 */
NDArray elementwise_arg(nb::handle value, const char* function, const char* parameter,
                        bool& scalar);

/** The result of an element-wise function: a Python scalar when every operand was one. */
nb::object elementwise_result(const NDArray& r, bool all_scalar);

/** A data argument that holds several values: a list or a tuple (conventions section 7). */
nb::tuple sequence_arg(nb::handle value, const char* function, const char* parameter);

/** Read a real number argument (a Python int or float; booleans are rejected). */
double float_arg(nb::handle value, const char* function, const char* parameter);

/** Read an integer argument with Python's index rules; booleans are rejected. */
std::int64_t index_arg(nb::handle value, const char* function, const char* parameter);

/** Emit CastWarning for `flags` under the name `function`. */
void emit_cast_warning(const char* function, const WarningFlags& flags);

} // namespace pyst::bind

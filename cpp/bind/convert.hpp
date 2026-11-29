// SPDX-License-Identifier: MIT
/**
 * @file
 * Conversion between Python values and array elements, and the argument readers of every
 * binding file.
 */

#pragma once

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>

#include "array/elementwise.hpp"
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

/**
 * The class `name` of the Python module `module` (such as a named tuple of a results module),
 * imported on the first call. The reference is kept for the life of the process, so a call site
 * keeps the handle in a function-local static and later calls skip the import.
 */
nb::handle result_class(const char* module, const char* name);

/**
 * An instance of the named-tuple class `cls` holding `items`, built as tuple's own constructor
 * builds an instance of a subclass: a named tuple is a plain tuple subclass, and the Python-level
 * __new__ of its class costs some 100 ns more, a large part of a small call.
 */
nb::object named_tuple(nb::handle cls, std::initializer_list<nb::handle> items);

// Argument readers. Every public function reads its arguments, which reach it as nb::handle,
// with these: a wrong type is a TypeError and a value outside an option's set or range a
// ValueError, in the format `<function>: <what is wrong>; <how to fix it>` (conventions
// section 7). Booleans are never numbers here.

/** The name of the Python type of `value`, for messages. */
std::string type_of(nb::handle value);

/**
 * A data argument that must be a pystat.ndarray, borrowed from its object (valid while the
 * object is alive).
 *
 * @throws TypeError otherwise, with the conversion hint of array_hint.
 */
const NDArray& array_arg(nb::handle value, const char* function, const char* parameter);

/** True or False. */
bool bool_arg(nb::handle value, const char* function, const char* parameter);

/** A real number (a Python int or float). */
double float_arg(nb::handle value, const char* function, const char* parameter);

/** A real number of at least 0. */
double non_negative_arg(nb::handle value, const char* function, const char* parameter);

/** A tolerance: None for the default, or a real number of at least 0. */
std::optional<double> tolerance_arg(nb::handle value, const char* function, const char* parameter);

/** An integer, with Python's index rules. */
std::int64_t index_arg(nb::handle value, const char* function, const char* parameter);

/**
 * An integer of at least `minimum`, or None (nullopt), which the caller reads as its default or,
 * for an option that limits a count, as no limit.
 */
std::optional<std::int64_t> count_arg(nb::handle value, const char* function, const char* parameter,
                                      std::int64_t minimum);

/**
 * A str option with a fixed set of values: the value given. Another type is a TypeError, a str
 * outside the set a ValueError; both name the accepted values.
 */
std::string choice_arg(nb::handle value, const char* function, const char* parameter,
                       std::initializer_list<const char*> values);

/** The `nan=` option of statistical functions: "propagate", "omit" or "raise". */
NanPolicy nan_arg(nb::handle value, const char* function);

/** One axis of an array of `ndim` dimensions: an int, negative from the end, in range. */
int axis_arg(nb::handle value, int ndim, const char* function, const char* parameter = "axis");

/**
 * Axes of an array of `ndim` dimensions: an int, or a tuple or list of ints, each read as by
 * axis_arg and named once, in the order given.
 */
std::vector<int> axes_arg(nb::handle value, int ndim, const char* function,
                          const char* parameter = "axis");

/**
 * The `out=` argument: null for None, otherwise the array, borrowed. Its shape, dtype and
 * writeability are checked by prepare_out (array/ndarray.hpp) once the result is known.
 *
 * @throws TypeError for anything but None or a pystat.ndarray.
 */
const NDArray* out_arg(nb::handle value, const char* function);

/** Emit CastWarning for `flags` under the name `function`. */
void emit_cast_warning(const char* function, const WarningFlags& flags);

} // namespace pyst::bind

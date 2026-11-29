// SPDX-License-Identifier: MIT
/**
 * @file
 * Argument readers and the ConvergenceWarning shared by the bindings of pystat.linalg and
 * pystat.sparse (linalg_bind.cpp and sparse_bind.cpp). A wrong type is a TypeError and a value
 * outside an option's set or range a ValueError (conventions section 7), in the message format
 * `<function>: <what is wrong>; <how to fix it>`.
 */

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <optional>
#include <string>

#include <nanobind/nanobind.h>

#include "array/ndarray.hpp"
#include "base/error.hpp"
#include "base/warnings.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"
#include "linalg/linalg.hpp"

namespace pyst::bind::linalg_args {

/** A data argument that must be a pystat.ndarray. */
inline NDArray array_arg(nb::handle value, const char* function, const char* name) {
    if (!nb::isinstance<NDArray>(value)) {
        throw TypeError(std::string(function) + ": expected pystat.ndarray for '" + name +
                        "', got " + nb::type_name(value.type()).c_str() + array_hint(value, name));
    }
    return nb::cast<NDArray>(value);
}

/** "a", "b" or "c" for the values of a choice. */
inline std::string choice_list(std::initializer_list<const char*> values) {
    std::string text;
    std::size_t i = 0;
    for (const char* v : values) {
        text +=
            (i == 0 ? "" : (i + 1 == values.size() ? " or " : ", ")) + std::string("\"") + v + "\"";
        ++i;
    }
    return text;
}

/**
 * A string option with a fixed set of values: the value given. Another type is a TypeError, a
 * string outside the set a ValueError; both name the accepted values.
 */
inline std::string choice_arg(nb::handle value, const char* function, const char* name,
                              std::initializer_list<const char*> values) {
    if (!nb::isinstance<nb::str>(value)) {
        throw TypeError(std::string(function) + ": expected a str for '" + name + "', got " +
                        nb::type_name(value.type()).c_str() + "; pass " + name + "=" +
                        choice_list(values));
    }
    std::string s = nb::cast<std::string>(value);
    for (const char* v : values) {
        if (s == v) {
            return s;
        }
    }
    throw ValueError(std::string(function) + ": " + name + " must be " + choice_list(values) +
                     ", got \"" + s + "\"; pass one of these");
}

/** A real number option (an int or a float, not a bool), at least 0. */
inline double non_negative_arg(nb::handle value, const char* function, const char* name) {
    double v = float_arg(value, function, name);
    if (!(v >= 0)) {
        throw ValueError(std::string(function) + ": " + name + " must be a number >= 0, got " +
                         nb::cast<std::string>(nb::repr(value)) + "; pass " + name +
                         "=0 or a positive value");
    }
    return v;
}

/** A tolerance option: None for the default, or a real number >= 0. */
inline std::optional<double> tolerance_arg(nb::handle value, const char* function,
                                           const char* name) {
    if (value.is_none()) {
        return std::nullopt;
    }
    return non_negative_arg(value, function, name);
}

/** An integer option of at least `minimum`, or None for the default. */
inline std::optional<std::int64_t> count_arg(nb::handle value, const char* function,
                                             const char* name, std::int64_t minimum) {
    if (value.is_none()) {
        return std::nullopt;
    }
    std::int64_t v = index_arg(value, function, name);
    if (v < minimum) {
        throw ValueError(std::string(function) + ": " + name + " must be at least " +
                         std::to_string(minimum) + ", got " + std::to_string(v) + "; pass " + name +
                         "=" + std::to_string(minimum) +
                         " or more, or None for the "
                         "default");
    }
    return v;
}

/** A pair option (a tuple of two values), or None; false for None. */
inline bool pair_arg(nb::handle value, const char* function, const char* name, nb::handle& first,
                     nb::handle& second, const char* example) {
    if (value.is_none()) {
        return false;
    }
    if (!nb::isinstance<nb::tuple>(value) || nb::len(value) != 2) {
        throw TypeError(std::string(function) + ": '" + name +
                        "' must be a tuple of two values or None; pass for example " + name + "=" +
                        example);
    }
    nb::tuple t = nb::borrow<nb::tuple>(value);
    first = t[0];
    second = t[1];
    return true;
}

/** index_range=(first, last) (ints) or value_range=(low, high) (numbers) of eig and
 * eig_tridiagonal; at most one of them. */
inline linalg::EigRange eig_range(nb::handle index_range, nb::handle value_range,
                                  const char* function) {
    linalg::EigRange range;
    nb::handle x;
    nb::handle y;
    if (pair_arg(index_range, function, "index_range", x, y, "(0, 3)")) {
        range.by_index = true;
        range.first = index_arg(x, function, "index_range");
        range.last = index_arg(y, function, "index_range");
    }
    if (pair_arg(value_range, function, "value_range", x, y, "(0.0, 1.0)")) {
        if (range.by_index) {
            throw ValueError(std::string(function) +
                             ": index_range and value_range were both given; pass only one of "
                             "them");
        }
        range.by_value = true;
        range.low = float_arg(x, function, "value_range");
        range.high = float_arg(y, function, "value_range");
    }
    return range;
}

/**
 * Emit one ConvergenceWarning in the standard format `<function>: <failed> of <total> <what>
 * <handled>` when `failed` is not zero.
 */
inline void warn_not_converged(const char* function, std::int64_t failed, std::int64_t total,
                               const std::string& what, const std::string& handled) {
    if (failed == 0) {
        return;
    }
    WarningFlags flags;
    flags.add(Warning::Convergence, failed);
    flags.total = total;
    std::array<WarningText, kNumWarnings> text{};
    text[static_cast<std::size_t>(Warning::Convergence)] = {what.c_str(), handled.c_str()};
    emit_warnings(function, flags, text);
}

/** A number in the %.3g form of the warnings. */
inline std::string short_number(double v) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.3g", v);
    return text;
}

} // namespace pyst::bind::linalg_args

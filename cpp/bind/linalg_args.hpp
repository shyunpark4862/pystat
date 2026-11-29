// SPDX-License-Identifier: MIT
/**
 * @file
 * The eigenvalue range options and the ConvergenceWarning shared by the bindings of
 * pystat.linalg and pystat.sparse (linalg_bind.cpp and sparse_bind.cpp); the general argument
 * readers are those of bind/convert.hpp.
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

/** A pair option (a tuple of two values), or None; false for None. */
inline bool pair_arg(nb::handle value, const char* function, const char* name, nb::handle& first,
                     nb::handle& second, const char* example) {
    if (value.is_none()) {
        return false;
    }
    if (!PyTuple_Check(value.ptr()) || PyTuple_GET_SIZE(value.ptr()) != 2) {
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

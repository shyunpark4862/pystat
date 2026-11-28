// SPDX-License-Identifier: MIT
/**
 * @file
 * Registration functions of the binding files, called from the module entry point, and shared
 * helpers for argument checking and warnings.
 */

#pragma once

#include <array>

#include <nanobind/nanobind.h>

#include "base/dtype.hpp"
#include "base/warnings.hpp"
#include "random/generator.hpp"

namespace pyst::bind {

namespace nb = nanobind;

/** Register dtypes, thread control and exception translation. */
void bind_base(nb::module_& m);

/** Register the ndarray type and the creation functions. */
void bind_array(nb::module_& m);

/** Register the ndarray operators and the element-wise functions. */
void bind_elementwise(nb::module_& m);

/** Register reductions, scans, diff, the softmax family and concat. */
void bind_reduce(nb::module_& m);

/** Register the shape and selection functions. */
void bind_shape(nb::module_& m);

/** Register sorting, searching, set, counting, histogram and quantile functions. */
void bind_sort(nb::module_& m);

/** Register the pystat.strings submodule. */
void bind_strings(nb::module_& m);

/** Register the pystat.random submodule. */
void bind_random(nb::module_& m);

/** Register the pystat.special submodule. */
void bind_special(nb::module_& m);

/** Register the pystat.linalg submodule. */
void bind_linalg(nb::module_& m);

/** Register the pystat.fft submodule. */
void bind_fft(nb::module_& m);

/** Register the pystat.sparse submodule. */
void bind_sparse(nb::module_& m);

/** The generator of an `rng=` argument: the process-wide default for None.
 *
 * @throws TypeError for anything but a pystat.random.Generator. */
random::Generator& generator_arg(nb::handle rng, const char* function);

/** Register the internal probe kernel. */
void bind_probe(nb::module_& m);

/**
 * Read a dtype argument: a DType object or its name.
 *
 * @throws TypeError for any other object, ValueError for an unknown name.
 */
DType dtype_arg(nb::handle value, const char* function, const char* parameter);

/** The Python object of `d` (one object per dtype). */
nb::object dtype_object(DType d);

/**
 * Text of one warning class: what the affected elements are and how they were handled, for
 * example {"values had a fractional part", "and were truncated toward zero"}.
 */
struct WarningText {
    const char* what = nullptr;
    const char* handled = nullptr;
};

/**
 * Emit at most one Python warning per class with a nonzero count, in the standard format
 * `<function>: <count> of <total> <what> <handled>`. Must be called with the GIL held.
 *
 * @throws nb::python_error when a warning filter turns the warning into an exception.
 */
void emit_warnings(const char* function, const WarningFlags& flags,
                   const std::array<WarningText, kNumWarnings>& text);

} // namespace pyst::bind

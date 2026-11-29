// SPDX-License-Identifier: MIT
/**
 * @file
 * Registration functions of the binding files, called from the module entry point, and shared
 * helpers for argument checking and warnings.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>

#include "array/elementwise.hpp"
#include "array/ndarray.hpp"
#include "base/dtype.hpp"
#include "base/warnings.hpp"
#include "linalg/operator.hpp"
#include "random/generator.hpp"
#include "sparse/iterative.hpp"
#include "sparse/matrix.hpp"

namespace pyst::bind {

namespace nb = nanobind;

/** The type object of pystat.ndarray, set when the type is registered. */
extern PyTypeObject* g_ndarray_type;

/**
 * The array held by `value`, or null when `value` is not a pystat.ndarray. The pointer borrows
 * from `value` and stays valid while `value` is alive; no array is copied.
 *
 * @throws TypeError for an ndarray object that was never initialized.
 */
inline NDArray* array_ptr(nb::handle value) {
    PyObject* o = value.ptr();
    PyTypeObject* type = Py_TYPE(o);
    // A subclass of ndarray has nanobind's metaclass or one derived from it, never `type` itself:
    // Python numbers and other ordinary objects are told apart without walking base classes.
    if (type != g_ndarray_type &&
        (Py_TYPE(type) == &PyType_Type || !PyType_IsSubtype(type, g_ndarray_type))) {
        return nullptr;
    }
    if (!nb::inst_ready(value)) [[unlikely]] {
        throw nb::type_error("ndarray: the array was never initialized; create arrays with "
                             "pyst.array or the creation functions");
    }
    return nb::inst_ptr<NDArray>(o);
}

/** `a` as a new Python ndarray; the array moves into the Python object. */
inline nb::object to_python(NDArray&& a) {
    // The instance is made for the known type directly, without the type lookup of nb::cast.
    nb::object o = nb::inst_alloc(nb::handle(reinterpret_cast<PyObject*>(g_ndarray_type)));
    if (!o.is_valid()) {
        throw nb::python_error();
    }
    new (nb::inst_ptr<NDArray>(o)) NDArray(std::move(a));
    nb::inst_mark_ready(o);
    return o;
}

/** The result of an operation: a Python scalar for shape (), otherwise the array. */
nb::object result_object(NDArray&& a);

/**
 * Set the Python error for the C++ exception being handled, translated exactly as nanobind
 * translates exceptions that leave a bound function. For entry points that CPython calls
 * directly (type slots); call it only inside a catch block.
 */
void set_python_error() noexcept;

/** Register dtypes, thread control and exception translation. */
void bind_base(nb::module_& m);

/** Register the ndarray type and the creation functions. */
void bind_array(nb::module_& m);

/** The type slots of the ndarray operators (arithmetic, comparison, bitwise, unary, @). */
std::vector<PyType_Slot> elementwise_slots();

/** Register the element-wise functions and the remaining ndarray operator methods. */
void bind_elementwise(nb::module_& m);

/**
 * A float64 kernel of one Python float for add_scalar_path: sets `y` and returns true when the
 * value needs nothing more (no warning, no error); false sends the call to the full function.
 */
using ScalarKernel = bool (*)(double x, double& y);

/**
 * Give the function `name` of `m` a path for one exact Python float without keywords: the
 * function object is replaced by a built-in with CPython's fast-call convention that computes
 * such a call with `kernel` and passes every other call, unchanged, to the original function
 * (which also handles the calls the kernel declines). `signature` is the text signature, such
 * as "(x, *, out=None)"; the docstring is that of the original function. The kernel must give
 * the bits that the original function gives for the same float. At most 32
 * functions can have one.
 */
void add_scalar_path(nb::module_& m, const char* name, const char* signature, ScalarKernel kernel);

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

/**
 * An operator argument (SparseMatrix, two-dimensional array, LinearOperator, or with
 * `allow_factor` a Factor) as callbacks; valid while the call runs.
 */
linalg::Operator operator_arg(nb::handle h, const char* function, const char* name,
                              bool allow_factor);

/** A sparse matrix as a CSR map in dtype d (with its transpose for `adjoint`). */
linalg::LinearMap sparse_map(const sparse::SparseMatrix& a, DType d, bool adjoint);

/** The map x -> solve(x) of an n x n inverse given by a solve on one-dimensional arrays. */
linalg::LinearMap solve_map(std::int64_t n, DType d, std::function<NDArray(const NDArray&)> solve);

/** A two-dimensional array as a map in dtype d (products by BLAS). */
linalg::LinearMap dense_map(const NDArray& a, DType d);

/**
 * Run `body` with the GIL released; a Python error raised by a callback inside it (signalled by
 * linalg::PythonErrorPending) is raised again once the GIL is held.
 */
template <class F>
decltype(auto) without_gil(F&& body);

/** Inputs of at least this many elements run without the GIL (foundation section 5). */
inline constexpr std::int64_t kGilReleaseElements = std::int64_t{1} << 14;

/** `body()` without the GIL when the input has `elements` or more elements, else with it. */
template <class F>
decltype(auto) maybe_without_gil(std::int64_t elements, F&& body) {
    if (elements >= kGilReleaseElements) {
        return without_gil(std::forward<F>(body));
    }
    return body();
}

template <class F>
decltype(auto) without_gil(F&& body) {
    try {
        nb::gil_scoped_release release;
        return body();
    } catch (const linalg::PythonErrorPending&) {
        throw nb::python_error();
    }
}

/** True for a pystat.sparse.SparseMatrix. */
bool is_sparse(nb::handle value);

/**
 * The "; how to fix it" part of a TypeError for `value` where an array was expected: to_dense for
 * a sparse matrix, products for a LinearOperator, pyst.array or pyst.asarray otherwise.
 */
std::string array_hint(nb::handle value, const std::string& name);

/** An element-wise function of a sparse matrix (docs/design/sparse.md section 3). */
nb::object sparse_unary(Unary op, nb::handle x, const char* name);

/** An element-wise operation with a sparse operand, a or b; NotImplemented for operands of other
 * types when `operator_form` (so that Python raises its own TypeError). */
nb::object sparse_binary(Binary op, nb::handle a, nb::handle b, const char* name,
                         NanPolicy nan = NanPolicy::Propagate, bool operator_form = false);

/** An operand of an element-wise operation next to dtype `partner`: an array, or a Python scalar
 * as a zero-dimensional array (weak promotion); false for anything else. */
bool elementwise_operand(nb::handle value, DType partner, NDArray& out, WarningFlags& flags,
                         const char* name);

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

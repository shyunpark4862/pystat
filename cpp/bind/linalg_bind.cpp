// SPDX-License-Identifier: MIT
/**
 * @file
 * The `pystat.linalg` submodule: argument checking, ConditioningWarning, named-tuple results.
 */

#include <cstdio>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/ndarray.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"
#include "linalg/linalg.hpp"

namespace pyst::bind {

namespace {

namespace la = pyst::linalg;

NDArray array_arg(nb::handle value, const char* function, const char* name) {
    if (!nb::isinstance<NDArray>(value)) {
        throw TypeError(std::string(function) + ": expected pystat.ndarray for '" + name +
                        "', got " + nb::type_name(value.type()).c_str() +
                        "; convert with pyst.array(" + name + ")");
    }
    return nb::cast<NDArray>(value);
}

bool flag(nb::handle value, const char* function, const char* parameter) {
    if (!PyBool_Check(value.ptr())) {
        throw TypeError(std::string(function) + ": '" + parameter + "' must be True or False");
    }
    return value.ptr() == Py_True;
}

/** An array result, or a Python scalar for shape (). */
nb::object result(const NDArray& a) {
    return a.ndim() == 0 ? first_to_python(a) : nb::cast(a);
}

/** Build a named tuple of pystat.linalg.results. */
template <class... Args>
nb::object named(const char* cls, Args&&... args) {
    return nb::module_::import_("pystat.linalg.results").attr(cls)(std::forward<Args>(args)...);
}

void warn_conditioning(const char* function, const la::Conditioning& c) {
    if (c.nearly_singular == 0) {
        return;
    }
    char text[160];
    std::snprintf(text, sizeof(text),
                  "matrices were nearly singular (smallest reciprocal condition number %.2g)",
                  c.smallest);
    WarningFlags flags;
    flags.add(Warning::Conditioning, c.nearly_singular);
    flags.total = c.total;
    std::array<WarningText, kNumWarnings> t{};
    t[static_cast<std::size_t>(Warning::Conditioning)] = {text,
                                                          "and the results may be inaccurate"};
    emit_warnings(function, flags, t);
}

} // namespace

void bind_linalg(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("linalg", "Dense linear algebra.");

    m.def(
        "solve",
        [](nb::handle a, nb::handle b, const std::string& structure, nb::handle transpose,
           nb::handle unit_diagonal) {
            la::Conditioning c;
            NDArray x = la::solve(array_arg(a, "solve", "a"), array_arg(b, "solve", "b"),
                                  la::parse_structure(structure, "solve"),
                                  flag(transpose, "solve", "transpose"),
                                  flag(unit_diagonal, "solve", "unit_diagonal"), c);
            warn_conditioning("solve", c);
            return nb::cast(x);
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("structure") = "general",
        nb::arg("transpose") = false, nb::arg("unit_diagonal") = false,
        "Solve a x = b for square a; `structure` selects the factorization.");
    m.def(
        "inv",
        [](nb::handle a, const std::string& structure) {
            la::Conditioning c;
            NDArray x = la::inv(array_arg(a, "inv", "a"), la::parse_structure(structure, "inv"), c);
            warn_conditioning("inv", c);
            return nb::cast(x);
        },
        nb::arg("a"), nb::kw_only(), nb::arg("structure") = "general",
        "Return the inverse of square a; `structure` selects the factorization.");
    m.def(
        "det", [](nb::handle a) { return result(la::det(array_arg(a, "det", "a"))); }, nb::arg("a"),
        "Return the determinant of square a.");
    m.def(
        "logdet",
        [](nb::handle a) {
            NDArray sign;
            NDArray value;
            la::logdet(array_arg(a, "logdet", "a"), sign, value);
            return named("LogDet", result(sign), result(value));
        },
        nb::arg("a"), "Return (sign, logabsdet) of the determinant of square a.");
    m.def(
        "lu",
        [](nb::handle a, nb::handle packed) {
            bool p = flag(packed, "lu", "packed");
            NDArray l;
            NDArray u;
            NDArray perm;
            la::lu(array_arg(a, "lu", "a"), p, l, u, perm);
            if (p) {
                return named("LUPacked", nb::cast(l), nb::cast(perm));
            }
            return named("LU", nb::cast(l), nb::cast(u), nb::cast(perm));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("packed") = false,
        "LU factorization with partial pivoting: a[perm] = l @ u.");
    m.def(
        "lu_solve",
        [](nb::handle lu, nb::handle perm, nb::handle b, nb::handle transpose) {
            return nb::cast(la::lu_solve(
                array_arg(lu, "lu_solve", "lu"), array_arg(perm, "lu_solve", "perm"),
                array_arg(b, "lu_solve", "b"), flag(transpose, "lu_solve", "transpose")));
        },
        nb::arg("lu"), nb::arg("perm"), nb::arg("b"), nb::kw_only(), nb::arg("transpose") = false,
        "Solve a x = b with the packed factor of lu(a, packed=True).");
    m.def(
        "cholesky",
        [](nb::handle a, nb::handle upper, nb::handle pivoting) {
            bool u = flag(upper, "cholesky", "upper");
            NDArray x = array_arg(a, "cholesky", "a");
            if (flag(pivoting, "cholesky", "pivoting")) {
                NDArray c;
                NDArray perm;
                NDArray rank;
                la::cholesky_pivoted(x, u, c, perm, rank);
                return named("CholeskyPivoted", nb::cast(c), nb::cast(perm), result(rank));
            }
            return nb::cast(la::cholesky(x, u));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("upper") = false, nb::arg("pivoting") = false,
        "Cholesky factor of a positive definite a (lower: a = c @ c^H).");
    m.def(
        "cholesky_solve",
        [](nb::handle c, nb::handle b, nb::handle upper) {
            return nb::cast(la::cholesky_solve(array_arg(c, "cholesky_solve", "c"),
                                               array_arg(b, "cholesky_solve", "b"),
                                               flag(upper, "cholesky_solve", "upper")));
        },
        nb::arg("c"), nb::arg("b"), nb::kw_only(), nb::arg("upper") = false,
        "Solve a x = b with the Cholesky factor c of a.");
    m.def(
        "trace",
        [](nb::handle a, std::int64_t offset) {
            return result(la::trace(array_arg(a, "trace", "a"), offset));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("offset") = 0,
        "Return the sum of a diagonal over the last two axes.");
}

} // namespace pyst::bind

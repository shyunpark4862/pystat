// SPDX-License-Identifier: MIT
/**
 * @file
 * The `pystat.sparse` submodule: the SparseMatrix class, construction and conversion.
 */

#include <cstdio>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/ndarray.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"
#include "sparse/matrix.hpp"

namespace pyst::bind {

namespace {

namespace sp = pyst::sparse;
using sp::SparseMatrix;

const char* kStateName = "pystat.sparse.SparseMatrix";

NDArray array_arg(nb::handle value, const char* function, const char* name) {
    if (!nb::isinstance<NDArray>(value)) {
        throw TypeError(std::string(function) + ": expected pystat.ndarray for '" + name +
                        "', got " + nb::type_name(value.type()).c_str() +
                        "; convert with pyst.array(x)");
    }
    NDArray a = nb::cast<NDArray>(value);
    if (a.dtype() == DType::String) {
        throw TypeError(std::string(function) + ": sparse matrices hold numbers, not strings");
    }
    return a;
}

/** values: an array, or a Python scalar stored as a one-element array. */
NDArray values_arg(nb::handle value, const char* function) {
    if (nb::isinstance<NDArray>(value)) {
        return array_arg(value, function, "values");
    }
    PyScalar kind = scalar_kind(value);
    if (kind == PyScalar::None) {
        throw TypeError(std::string(function) +
                        ": expected pystat.ndarray or a Python number for 'values', got " +
                        nb::type_name(value.type()).c_str());
    }
    WarningFlags flags;
    return scalar_array(value, natural_dtype(kind), flags, function).reshaped({1});
}

std::pair<std::int64_t, std::int64_t> shape2(nb::handle value, const char* function) {
    Shape s = shape_arg(value, function);
    if (s.size() != 2) {
        throw ValueError(std::string(function) + ": shape must have two entries (rows, columns)");
    }
    sp::check_shape(s[0], s[1], function);
    return {s[0], s[1]};
}

std::string repr(const SparseMatrix& a) {
    double total = static_cast<double>(a.rows) * static_cast<double>(a.cols);
    char share[32];
    std::snprintf(share, sizeof(share), "%.1f%%",
                  total > 0 ? 100.0 * static_cast<double>(a.nnz()) / total : 0.0);
    return "<pyst.sparse.SparseMatrix " + std::to_string(a.rows) + " x " + std::to_string(a.cols) +
           ", " + (a.csr ? "csr" : "csc") + ", " + std::string(info(a.dtype()).name) + ", " +
           std::to_string(a.nnz()) + " stored (" + share + ")>";
}

nb::tuple shape_of(const SparseMatrix& a) {
    return nb::make_tuple(a.rows, a.cols);
}

SparseMatrix matrix_arg(nb::handle value, const char* function) {
    if (!nb::isinstance<SparseMatrix>(value)) {
        throw TypeError(std::string(function) + ": expected pystat.sparse.SparseMatrix, got " +
                        nb::type_name(value.type()).c_str() +
                        "; convert a dense array with pyst.sparse.from_dense(x)");
    }
    return nb::cast<SparseMatrix>(value);
}

} // namespace

void bind_sparse(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("sparse", "Sparse matrices and sparse linear algebra.");

    nb::class_<SparseMatrix> cls(m, "SparseMatrix",
                                 "A two-dimensional sparse matrix in CSR or CSC storage. Build "
                                 "one with from_coordinates, from_components, from_dense, "
                                 "from_diagonals or random.");
    cls.def_prop_ro("shape", &shape_of, "(rows, columns).")
        .def_prop_ro(
            "dtype", [](const SparseMatrix& a) { return dtype_object(a.dtype()); },
            "The element type of the stored values.")
        .def_prop_ro(
            "ndim", [](const SparseMatrix&) { return 2; }, "Number of axes (always 2).")
        .def_prop_ro("nnz", &SparseMatrix::nnz, "Number of stored entries.")
        .def_prop_ro(
            "format", [](const SparseMatrix& a) { return a.csr ? "csr" : "csc"; },
            "\"csr\" (compressed rows) or \"csc\" (compressed columns).")
        .def_prop_ro(
            "data", [](const SparseMatrix& a) { return a.data; },
            "The stored values in storage order (a writable view).")
        .def_prop_ro(
            "indices", [](const SparseMatrix& a) { return a.indices.read_only(); },
            "The column (CSR) or row (CSC) index of each stored value, int32 (read-only).")
        .def_prop_ro(
            "indptr", [](const SparseMatrix& a) { return a.indptr.read_only(); },
            "Where each row (CSR) or column (CSC) starts in data and indices, int64 (read-only).")
        .def_prop_ro("T", &SparseMatrix::transposed,
                     "The transpose as a view: a CSR matrix becomes a CSC matrix and the reverse.")
        .def("copy", &sp::copy, "Return a copy of the storage.")
        .def(
            "astype",
            [](const SparseMatrix& a, nb::handle dtype_value) {
                DType d = dtype_arg(dtype_value, "astype", "dtype");
                if (d == DType::String) {
                    throw TypeError("astype: sparse matrices hold numbers, not strings");
                }
                WarningFlags flags;
                SparseMatrix out = sp::astype(a, d, flags);
                emit_cast_warning("astype", flags);
                return out;
            },
            nb::arg("dtype"),
            "Return a copy with the values converted to `dtype` by the casting rules.")
        .def(
            "asformat",
            [](const SparseMatrix& a, const std::string& format) {
                return sp::asformat(a, sp::parse_format(format, "asformat"));
            },
            nb::arg("format"), "Return the matrix in the given storage format (a copy).")
        .def("__repr__", &repr)
        .def("__copy__", &sp::copy)
        .def(
            "__deepcopy__", [](const SparseMatrix& a, nb::handle) { return sp::copy(a); },
            nb::arg("memo"))
        .def("__getstate__",
             [](const SparseMatrix& a) {
                 return nb::make_tuple(kStateName, 1, a.rows, a.cols, a.csr ? "csr" : "csc", a.data,
                                       a.indices, a.indptr);
             })
        .def("__setstate__",
             [](SparseMatrix* self, const nb::tuple& state) {
                 if (state.size() != 8 || nb::cast<std::string>(state[0]) != kStateName ||
                     nb::cast<int>(state[1]) != 1) {
                     throw ValueError("SparseMatrix: unrecognized saved state");
                 }
                 bool csr = sp::parse_format(nb::cast<std::string>(state[4]), "SparseMatrix");
                 new (self) SparseMatrix(sp::from_components(
                     nb::cast<NDArray>(state[5]), nb::cast<NDArray>(state[6]),
                     nb::cast<NDArray>(state[7]), nb::cast<std::int64_t>(state[2]),
                     nb::cast<std::int64_t>(state[3]), csr));
             })
        .def("__bool__",
             [](const SparseMatrix&) -> bool {
                 throw TypeError("a sparse matrix has no truth value; use pyst.any(a) or "
                                 "pyst.all(a)");
             })
        .def("__len__", [](const SparseMatrix&) -> std::int64_t {
            throw TypeError("a sparse matrix has no len(); use a.shape");
        });
    cls.attr("__hash__") = nb::none();

    m.def(
        "from_coordinates",
        [](nb::handle rows, nb::handle cols, nb::handle values, nb::handle shape,
           const std::string& format) {
            const char* f = "from_coordinates";
            auto [r, c] = shape2(shape, f);
            return sp::from_coordinates(array_arg(rows, f, "rows"), array_arg(cols, f, "cols"),
                                        values_arg(values, f), r, c, sp::parse_format(format, f));
        },
        nb::arg("rows"), nb::arg("cols"), nb::arg("values"), nb::arg("shape"), nb::kw_only(),
        nb::arg("format") = "csr",
        "The matrix with values[t] at (rows[t], cols[t]); duplicate coordinates are summed.");
    m.def(
        "from_components",
        [](nb::handle values, nb::handle indices, nb::handle indptr, nb::handle shape,
           const std::string& format) {
            const char* f = "from_components";
            auto [r, c] = shape2(shape, f);
            return sp::from_components(
                array_arg(values, f, "values"), array_arg(indices, f, "indices"),
                array_arg(indptr, f, "indptr"), r, c, sp::parse_format(format, f));
        },
        nb::arg("values"), nb::arg("indices"), nb::arg("indptr"), nb::arg("shape"), nb::kw_only(),
        nb::arg("format"),
        "The matrix from compressed storage arrays, checked: sorted indices without duplicates.");
    m.def(
        "from_dense",
        [](nb::handle x, const std::string& format) {
            return sp::from_dense(array_arg(x, "from_dense", "x"),
                                  sp::parse_format(format, "from_dense"));
        },
        nb::arg("x"), nb::kw_only(), nb::arg("format") = "csr",
        "The nonzero entries of a two-dimensional array.");
    m.def(
        "to_dense", [](nb::handle a) { return sp::to_dense(matrix_arg(a, "to_dense")); },
        nb::arg("a"), "The matrix as a dense two-dimensional array.");
    m.def(
        "coordinates",
        [](nb::handle a) {
            NDArray r, c, v;
            sp::coordinates(matrix_arg(a, "coordinates"), r, c, v);
            return nb::make_tuple(r, c, v);
        },
        nb::arg("a"),
        "(rows, cols, values) of the stored entries in storage order; the inverse of "
        "from_coordinates.");
    m.def(
        "from_diagonals",
        [](nb::handle diagonals, nb::handle offsets, nb::handle shape, const std::string& format) {
            const char* f = "from_diagonals";
            auto [r, c] = shape2(shape, f);
            NDArray off;
            if (nb::isinstance<NDArray>(offsets)) {
                off = array_arg(offsets, f, "offsets");
            } else {
                std::int64_t k = index_arg(offsets, f, "offsets");
                off = NDArray::allocate(DType::Int64, {1});
                *reinterpret_cast<std::int64_t*>(off.data()) = k;
            }
            return sp::from_diagonals(array_arg(diagonals, f, "diagonals"), off, r, c,
                                      sp::parse_format(format, f));
        },
        nb::arg("diagonals"), nb::arg("offsets"), nb::arg("shape"), nb::kw_only(),
        nb::arg("format") = "csr",
        "The matrix with the given diagonals: row t of `diagonals` holds diagonal offsets[t] "
        "(0 the main, k > 0 above, k < 0 below), read from its first entry.");
    m.def(
        "random",
        [](nb::handle shape, double density, nb::handle dtype, const std::string& format,
           nb::handle rng) {
            const char* f = "random";
            auto [r, c] = shape2(shape, f);
            DType d = dtype.is_none() ? DType::Float64 : dtype_arg(dtype, f, "dtype");
            bool csr = sp::parse_format(format, f);
            random::Draws draws = generator_arg(rng, f).reserve();
            return sp::random(r, c, density, d, csr, draws);
        },
        nb::arg("shape"), nb::arg("density"), nb::kw_only(), nb::arg("dtype") = "float64",
        nb::arg("format") = "csr", nb::arg("rng") = nb::none(),
        "A matrix with round(density * rows * cols) entries at uniformly chosen distinct "
        "positions, values uniform on [0, 1).");
}

} // namespace pyst::bind

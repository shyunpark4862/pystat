// SPDX-License-Identifier: MIT
/**
 * @file
 * The `pystat.sparse` submodule: the SparseMatrix class, construction and conversion.
 */

#include <complex>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <Accelerate/Accelerate.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "array/matmul.hpp"
#include "array/ndarray.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"
#include "linalg/operator.hpp"
#include "sparse/arith.hpp"
#include "sparse/expm.hpp"
#include "sparse/factor.hpp"
#include "sparse/factor_detail.hpp"
#include "sparse/iterative.hpp"
#include "sparse/matrix.hpp"
#include "sparse/product.hpp"
#include "sparse/structure.hpp"

namespace pyst::bind {

namespace {

namespace sp = pyst::sparse;
namespace la = pyst::linalg;
using sp::SparseMatrix;
using sp::detail::visit_float;

const char* kStateName = "pystat.sparse.SparseMatrix";

NDArray array_arg(nb::handle value, const char* function, const char* name) {
    if (!nb::isinstance<NDArray>(value)) {
        throw TypeError(std::string(function) + ": expected pystat.ndarray for '" + name +
                        "', got " + nb::type_name(value.type()).c_str() + array_hint(value, name));
    }
    NDArray a = nb::cast<NDArray>(value);
    if (a.dtype() == DType::String) {
        throw TypeError(std::string(function) +
                        ": sparse matrices hold numbers, not strings; convert numbers stored "
                        "as text with " +
                        name + ".astype(pyst.float64)");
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
                        nb::type_name(value.type()).c_str() + array_hint(value, "values"));
    }
    WarningFlags flags;
    return scalar_array(value, natural_dtype(kind), flags, function).reshaped({1});
}

std::pair<std::int64_t, std::int64_t> shape2(nb::handle value, const char* function) {
    Shape s = shape_arg(value, function);
    if (s.size() != 2) {
        throw ValueError(std::string(function) + ": shape must have two entries (rows, columns); "
                                                 "pass shape=(rows, columns)");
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

/** One position of an index key: an integer, or a selection of positions along an axis. */
struct KeyPart {
    bool integer = false;
    bool array = false;
    std::int64_t value = 0;
    sp::Selection selection;
};

KeyPart key_part(nb::handle h, std::int64_t n, const char* axis) {
    KeyPart k;
    if (PyLong_Check(h.ptr()) && !PyBool_Check(h.ptr())) {
        std::int64_t i = nb::cast<std::int64_t>(h);
        if (i < -n || i >= n) {
            throw nb::index_error((std::string() + "__getitem__: index " + std::to_string(i) +
                                   " is out of range for " + axis + " of length " +
                                   std::to_string(n) + "; pass an index from " +
                                   std::to_string(-n) + " to " + std::to_string(n - 1))
                                      .c_str());
        }
        k.integer = true;
        k.value = i < 0 ? i + n : i;
        return k;
    }
    if (PySlice_Check(h.ptr())) {
        Py_ssize_t start, stop, step;
        if (PySlice_Unpack(h.ptr(), &start, &stop, &step) != 0) {
            throw nb::python_error();
        }
        Py_ssize_t len = PySlice_AdjustIndices(static_cast<Py_ssize_t>(n), &start, &stop, step);
        if (start == 0 && step == 1 && len == n) {
            return k; // every position
        }
        std::vector<std::int64_t> pos(static_cast<std::size_t>(len));
        for (Py_ssize_t t = 0; t < len; ++t) {
            pos[static_cast<std::size_t>(t)] = start + t * step;
        }
        k.selection = std::move(pos);
        return k;
    }
    if (nb::isinstance<NDArray>(h)) {
        NDArray x = nb::cast<NDArray>(h);
        if (x.ndim() != 1) {
            throw nb::index_error((std::string() +
                                   "__getitem__: an index array must be one-dimensional; "
                                   "index each axis with its own one-dimensional array")
                                      .c_str());
        }
        WarningFlags ignored;
        std::vector<std::int64_t> pos;
        if (x.dtype() == DType::Bool) {
            if (x.size() != n) {
                throw nb::index_error((std::string() +
                                       "__getitem__: a boolean mask must have the length of the " +
                                       std::string(axis) + " (" + std::to_string(n) +
                                       "); pass a mask of " + std::to_string(n) + " values")
                                          .c_str());
            }
            NDArray b = x.copy();
            const bool* m = reinterpret_cast<const bool*>(b.data());
            for (std::int64_t i = 0; i < n; ++i) {
                if (m[i]) {
                    pos.push_back(i);
                }
            }
        } else {
            char kind = info(x.dtype()).kind;
            if (kind != 'i' && kind != 'u') {
                throw nb::index_error((std::string() +
                                       "__getitem__: index arrays must hold integers or booleans, "
                                       "got dtype " +
                                       std::string(info(x.dtype()).name) +
                                       "; convert with astype(pyst.int64)")
                                          .c_str());
            }
            NDArray c = cast(x, DType::Int64, ignored);
            const std::int64_t* v = reinterpret_cast<const std::int64_t*>(c.data());
            pos.resize(static_cast<std::size_t>(c.size()));
            for (std::int64_t t = 0; t < c.size(); ++t) {
                std::int64_t i = v[t];
                if (i < -n || i >= n) {
                    throw nb::index_error((std::string() + "__getitem__: index " +
                                           std::to_string(i) + " is out of range for " + axis +
                                           " of length " + std::to_string(n) +
                                           "; pass indices from " + std::to_string(-n) + " to " +
                                           std::to_string(n - 1))
                                              .c_str());
                }
                pos[static_cast<std::size_t>(t)] = i < 0 ? i + n : i;
            }
        }
        k.array = true;
        k.selection = std::move(pos);
        return k;
    }
    throw TypeError(std::string("__getitem__: a sparse matrix is indexed by integers, slices, "
                                "and integer or boolean pystat arrays, got ") +
                    nb::type_name(h.type()).c_str() +
                    "; convert a list of indices with pyst.array(...)");
}

nb::object get_item(const SparseMatrix& a, nb::handle key) {
    nb::handle row_key = key;
    nb::object col_key = nb::slice(nb::none(), nb::none(), nb::none());
    if (PyTuple_Check(key.ptr())) {
        nb::tuple t = nb::borrow<nb::tuple>(key);
        if (t.size() != 2) {
            throw nb::index_error(
                (std::string() + "__getitem__: a sparse matrix takes one or two indices, got " +
                 std::to_string(t.size()) + "; index as a[rows] or a[rows, columns]")
                    .c_str());
        }
        row_key = t[0];
        col_key = nb::borrow(t[1]);
    }
    KeyPart r = key_part(row_key, a.rows, "the rows");
    KeyPart c = key_part(col_key, a.cols, "the columns");
    if (r.integer && c.integer) {
        NDArray e = sp::entry(a, r.value, c.value);
        return first_to_python(e);
    }
    if (r.integer || c.integer) {
        throw TypeError("__getitem__: an integer index would drop an axis of the matrix; select "
                        "one row as a[i:i+1, :] or one column as a[:, j:j+1]");
    }
    if (r.array && c.array) {
        throw TypeError("__getitem__: two index arrays pair their entries into a one-dimensional "
                        "result; select rows, then columns: a[rows, :][:, cols]");
    }
    return nb::cast(sp::select(a, r.selection, c.selection));
}

template <class V>
NDArray to_array(const std::vector<V>& v, DType d) {
    NDArray a = NDArray::allocate(d, {static_cast<std::int64_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(a.data(), v.data(), v.size() * sizeof(V));
    }
    return a;
}

template <class V>
std::vector<V> from_array(nb::handle h) {
    NDArray a = nb::cast<NDArray>(h);
    std::vector<V> v(static_cast<std::size_t>(a.size()));
    if (!v.empty()) {
        std::memcpy(v.data(), a.c_contiguous() ? a.data() : a.copy().data(), v.size() * sizeof(V));
    }
    return v;
}

const char* kFactorState = "pystat.sparse.results.Factor";

nb::tuple factor_state(const sp::Factor& f) {
    const sp::Symbolic& s = *f.symbolic;
    nb::list items;
    items.append(nb::cast(kFactorState));
    items.append(nb::cast(1));
    items.append(nb::cast(std::string(sp::factor_kind_name(f.kind))));
    items.append(nb::cast(f.ordering));
    items.append(nb::cast(f.rows));
    items.append(nb::cast(f.cols));
    items.append(nb::cast(std::string(info(f.dtype).name)));
    items.append(nb::cast(s.n));
    items.append(nb::cast(to_array(s.perm, DType::Int32)));
    items.append(nb::cast(to_array(s.super, DType::Int64)));
    items.append(nb::cast(to_array(s.rows_ptr, DType::Int64)));
    items.append(nb::cast(to_array(s.rows, DType::Int32)));
    items.append(nb::cast(to_array(s.value_ptr, DType::Int64)));
    items.append(nb::cast(to_array(s.col_super, DType::Int32)));
    items.append(nb::cast(to_array(s.amap, DType::Int64)));
    items.append(nb::cast(to_array(s.aconj, DType::UInt8)));
    items.append(nb::cast(s.a_csr));
    items.append(nb::cast(s.a_indptr));
    items.append(nb::cast(s.a_indices));
    items.append(nb::cast(f.values));
    items.append(nb::cast(to_array(s.sparent, DType::Int64)));
    items.append(nb::cast(to_array(s.lptr, DType::Int64)));
    items.append(nb::cast(to_array(s.lrow, DType::Int32)));
    items.append(nb::cast(to_array(s.lsrc, DType::Int64)));
    items.append(nb::cast(to_array(s.lconj, DType::UInt8)));
    nb::list parts;
    for (const NDArray& a : sp::parts_to_arrays(f)) {
        parts.append(nb::cast(a));
    }
    items.append(nb::tuple(parts));
    return nb::tuple(items);
}

sp::Factor factor_from_state(const nb::tuple& t) {
    if (t.size() != 26 || nb::cast<std::string>(t[0]) != kFactorState || nb::cast<int>(t[1]) != 1) {
        throw ValueError("Factor: unrecognized saved state; restore only states saved by "
                         "pickle from a pystat Factor");
    }
    auto s = std::make_shared<sp::Symbolic>();
    sp::Factor f;
    std::optional<sp::FactorKind> kind = sp::factor_kind_from_name(nb::cast<std::string>(t[2]));
    std::optional<DType> dtype = dtype_from_name(nb::cast<std::string>(t[6]));
    if (!kind || !dtype) {
        throw ValueError("Factor: unrecognized saved state; restore only states saved by "
                         "pickle from a pystat Factor");
    }
    f.kind = *kind;
    f.ordering = nb::cast<std::string>(t[3]);
    f.rows = nb::cast<std::int64_t>(t[4]);
    f.cols = nb::cast<std::int64_t>(t[5]);
    f.dtype = *dtype;
    s->n = nb::cast<std::int64_t>(t[7]);
    s->perm = from_array<std::int32_t>(t[8]);
    s->super = from_array<std::int64_t>(t[9]);
    s->rows_ptr = from_array<std::int64_t>(t[10]);
    s->rows = from_array<std::int32_t>(t[11]);
    s->value_ptr = from_array<std::int64_t>(t[12]);
    s->col_super = from_array<std::int32_t>(t[13]);
    s->amap = from_array<std::int64_t>(t[14]);
    s->aconj = from_array<char>(t[15]);
    s->a_csr = nb::cast<bool>(t[16]);
    s->a_indptr = nb::cast<NDArray>(t[17]);
    s->a_indices = nb::cast<NDArray>(t[18]);
    f.values = nb::cast<NDArray>(t[19]);
    if (f.values.ndim() != 1 || f.values.dtype() != f.dtype) {
        throw ValueError("Factor: the saved values must be a 1-d " +
                         std::string(info(f.dtype).name) +
                         " array; restore only states saved by pickle from a pystat Factor");
    }
    if (!f.values.c_contiguous()) {
        f.values = f.values.copy();
    }
    s->sparent = from_array<std::int64_t>(t[20]);
    s->lptr = from_array<std::int64_t>(t[21]);
    s->lrow = from_array<std::int32_t>(t[22]);
    s->lsrc = from_array<std::int64_t>(t[23]);
    s->lconj = from_array<char>(t[24]);
    std::vector<NDArray> parts;
    for (nb::handle h : nb::borrow<nb::tuple>(t[25])) {
        parts.push_back(nb::cast<NDArray>(h));
    }
    f.parts = sp::parts_from_arrays(f.kind, f.dtype, parts);
    f.symbolic = s;
    return f;
}

const sp::Factor& factor_arg(nb::handle h, const char* function) {
    if (!nb::isinstance<sp::Factor>(h)) {
        throw TypeError(std::string(function) + ": expected a pystat.sparse.results.Factor, got " +
                        nb::type_name(h.type()).c_str() +
                        "; create one with factorize(a, kind=...)");
    }
    return nb::cast<const sp::Factor&>(h);
}

DType floating(DType d) {
    switch (d) {
    case DType::Float32:
    case DType::Float64:
    case DType::Complex64:
    case DType::Complex128:
        return d;
    default:
        return DType::Float64;
    }
}

bool complex_dtype(DType d) {
    return d == DType::Complex64 || d == DType::Complex128;
}

nb::object iterative_result(const sp::IterativeResult& r, const char* function) {
    if (!r.converged) {
        nb::object warning = nb::module_::import_("pystat.warnings").attr("ConvergenceWarning");
        std::string message = std::string(function) + ": no convergence in " +
                              std::to_string(r.iterations) + " iterations (residual norm " +
                              std::to_string(r.residual_norm) + ")" +
                              (std::string(function) == "iterative_least_squares"
                                   ? "; raise max_iter or loosen rtol and normal_rtol"
                                   : "; raise max_iter, loosen rtol or add a preconditioner");
        if (PyErr_WarnEx(warning.ptr(), message.c_str(), 1) != 0) {
            throw nb::python_error();
        }
    }
    nb::object cls = nb::module_::import_("pystat.sparse.results").attr("IterativeResult");
    return cls(nb::cast(r.x), nb::cast(r.converged), nb::cast(r.iterations),
               nb::cast(r.residual_norm));
}

std::optional<double> optional_float(nb::handle h) {
    if (h.is_none()) {
        return std::nullopt;
    }
    return nb::cast<double>(h);
}

std::optional<std::int64_t> optional_index(nb::handle h, const char* function, const char* name) {
    if (h.is_none()) {
        return std::nullopt;
    }
    return index_arg(h, function, name);
}

/** A zero-dimensional zero of dtype d. */
NDArray zero_of(DType d) {
    NDArray z = NDArray::allocate(d, {1}, true);
    return z.with_geometry(z.offset(), {}, {});
}

[[noreturn]] void dense_result(const char* name, const std::string& why) {
    throw TypeError(std::string(name) + ": " + why +
                    ", so the result would be dense; convert with pyst.sparse.to_dense(a) first");
}

bool division(Binary op) {
    return op == Binary::TrueDivide || op == Binary::FloorDivide || op == Binary::Remainder;
}

} // namespace

namespace {

/** A buffer of n values of dtype d as a one-dimensional array (copied). */
NDArray vector_of(const void* x, std::int64_t n, DType d) {
    NDArray a = NDArray::allocate(d, {n});
    std::memcpy(a.data(), x, static_cast<std::size_t>(n * info(d).itemsize));
    return a;
}

/** Copy the result r of a product into y: one-dimensional, length n, dtype d. */
void store(const NDArray& r, void* y, std::int64_t n, DType d, const char* what) {
    if (r.ndim() != 1 || r.size() != n) {
        throw TypeError(std::string(what) + ": a product returned " + std::to_string(r.size()) +
                        " values in " + std::to_string(r.ndim()) +
                        " dimensions; return a one-dimensional array of " + std::to_string(n) +
                        " values");
    }
    if (!complex_dtype(d) && complex_dtype(r.dtype())) {
        throw TypeError(std::string(what) +
                        ": a product returned complex values for a real problem; give the "
                        "operator a complex dtype");
    }
    WarningFlags ignored;
    NDArray c =
        r.dtype() == d && r.c_contiguous() ? r : cast(r.c_contiguous() ? r : r.copy(), d, ignored);
    std::memcpy(y, c.data(), static_cast<std::size_t>(n * info(d).itemsize));
}

/** A map whose products call a Python method of `obj` (a LinearOperator); it takes the GIL for
 * each call, so the method itself may run with the GIL released. */
la::MapFunction python_product(std::shared_ptr<nb::object> obj, const char* method, std::int64_t in,
                               std::int64_t out, DType d) {
    return [obj, method, in, out, d](const void* x, void* y) {
        nb::gil_scoped_acquire gil;
        try {
            NDArray r = nb::cast<NDArray>(obj->attr(method)(nb::cast(vector_of(x, in, d))));
            store(r, y, out, d, "LinearOperator");
        } catch (nb::python_error& e) {
            e.restore();
            throw la::PythonErrorPending();
        } catch (const nb::cast_error&) {
            PyErr_SetString(PyExc_TypeError,
                            "LinearOperator: the product must return a pystat.ndarray; "
                            "convert the result with pyst.asarray");
            throw la::PythonErrorPending();
        }
    };
}

/** y = a x for a dense matrix (C order) of dtype T by BLAS. */
template <class T>
void dense_product(const NDArray& a, const T* x, T* y, bool adjoint) {
    auto m = static_cast<int>(a.shape()[0]), n = static_cast<int>(a.shape()[1]);
    const T* p = reinterpret_cast<const T*>(a.data());
    if (m == 0 || n == 0) {
        std::fill(y, y + (adjoint ? n : m), T{});
        return;
    }
    CBLAS_TRANSPOSE t = !adjoint                      ? CblasNoTrans
                        : std::is_floating_point_v<T> ? CblasTrans
                                                      : CblasConjTrans;
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemv(CblasRowMajor, t, m, n, 1.0, p, n, x, 1, 0.0, y, 1);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemv(CblasRowMajor, t, m, n, 1.0F, p, n, x, 1, 0.0F, y, 1);
    } else {
        T one(1), zero(0);
        if constexpr (std::is_same_v<T, std::complex<double>>) {
            cblas_zgemv(CblasRowMajor, t, m, n, &one, p, n, x, 1, &zero, y, 1);
        } else {
            cblas_cgemv(CblasRowMajor, t, m, n, &one, p, n, x, 1, &zero, y, 1);
        }
    }
}

} // namespace

la::LinearMap sparse_map(const SparseMatrix& a, DType d, bool adjoint) {
    WarningFlags ignored;
    SparseMatrix m = a.csr ? a : sp::asformat(a, true);
    if (m.dtype() != d) {
        m = sp::astype(m, d, ignored);
    }
    if (!adjoint) {
        return la::LinearMap::csr(m.rows, m.cols, d, m.indptr, m.indices, m.data);
    }
    SparseMatrix t = sp::asformat(m.transposed(), true);
    return la::LinearMap::csr(m.rows, m.cols, d, m.indptr, m.indices, m.data, t.indptr, t.indices,
                              t.data);
}

la::LinearMap solve_map(std::int64_t n, DType d, std::function<NDArray(const NDArray&)> solve) {
    return la::LinearMap::function(n, n, d, [n, d, solve](const void* x, void* y) {
        store(solve(vector_of(x, n, d)), y, n, d, "Factor");
    });
}

la::LinearMap dense_map(const NDArray& a_in, DType d) {
    WarningFlags ignored;
    NDArray a = a_in.dtype() == d && a_in.c_contiguous()
                    ? a_in
                    : cast(a_in.c_contiguous() ? a_in : a_in.copy(), d, ignored);
    std::int64_t rows = a.shape()[0], cols = a.shape()[1];
    la::LinearMap out;
    visit_float(d, [&]<class T>() {
        out = la::LinearMap::function(
            rows, cols, d,
            [a](const void* x, void* y) {
                dense_product<T>(a, static_cast<const T*>(x), static_cast<T*>(y), false);
            },
            [a](const void* x, void* y) {
                dense_product<T>(a, static_cast<const T*>(x), static_cast<T*>(y), true);
            });
    });
    return out;
}

/**
 * An operator argument: a SparseMatrix, a two-dimensional dense array, a LinearOperator, or
 * (for preconditioners) a Factor. A LinearOperator keeps a reference to the Python object; its
 * products take the GIL themselves, so the methods may run with the GIL released.
 */
la::Operator operator_arg(nb::handle h, const char* function, const char* name, bool allow_factor) {
    la::Operator op;
    if (is_sparse(h)) {
        SparseMatrix a = nb::cast<SparseMatrix>(h);
        op.rows = a.rows;
        op.cols = a.cols;
        op.dtype = floating(a.dtype());
        op.has_adjoint = true;
        op.realize = [a](DType d, bool adjoint) {
            return sparse_map(a, d, adjoint);
        };
        return op;
    }
    if (nb::isinstance<NDArray>(h)) {
        NDArray a = nb::cast<NDArray>(h);
        if (a.ndim() != 2) {
            throw ValueError(std::string(function) + ": a dense '" + name +
                             "' must be two-dimensional, got " + std::to_string(a.ndim()) +
                             " dimensions; reshape it to (rows, columns)");
        }
        op.rows = a.shape()[0];
        op.cols = a.shape()[1];
        op.dtype = floating(a.dtype());
        op.has_adjoint = true;
        op.realize = [a](DType d, bool) {
            return dense_map(a, d);
        };
        return op;
    }
    if (allow_factor && nb::isinstance<sp::Factor>(h)) {
        sp::Factor f = nb::cast<sp::Factor>(h);
        op.rows = f.rows;
        op.cols = f.cols;
        op.dtype = f.dtype;
        op.realize = [f](DType d, bool) {
            return solve_map(f.rows, d,
                             [f](const NDArray& x) { return sp::factor_solve(f, x, false); });
        };
        return op;
    }
    nb::object cls = nb::module_::import_("pystat.sparse").attr("LinearOperator");
    if (nb::isinstance(h, cls)) {
        nb::tuple shape = nb::borrow<nb::tuple>(h.attr("shape"));
        op.rows = nb::cast<std::int64_t>(shape[0]);
        op.cols = nb::cast<std::int64_t>(shape[1]);
        op.dtype = dtype_arg(h.attr("dtype"), function, name);
        op.has_adjoint = !h.attr("rmatvec").is_none();
        auto obj = std::shared_ptr<nb::object>(new nb::object(nb::borrow(h)), [](nb::object* p) {
            nb::gil_scoped_acquire gil;
            delete p;
        });
        std::int64_t rows = op.rows, cols = op.cols;
        bool has_adjoint = op.has_adjoint;
        op.realize = [obj, rows, cols, has_adjoint](DType d, bool) {
            return la::LinearMap::function(
                rows, cols, d, python_product(obj, "_apply", cols, rows, d),
                has_adjoint ? python_product(obj, "_apply_adjoint", rows, cols, d)
                            : la::MapFunction{});
        };
        return op;
    }
    throw TypeError(std::string(function) + ": '" + name +
                    "' must be a sparse matrix, a two-dimensional pystat.ndarray or a "
                    "LinearOperator" +
                    (allow_factor ? " or a Factor" : "") + ", got " +
                    nb::type_name(h.type()).c_str() + array_hint(h, name));
}

bool is_sparse(nb::handle value) {
    return nb::isinstance<SparseMatrix>(value);
}

std::string array_hint(nb::handle value, const std::string& name) {
    if (is_sparse(value)) {
        return "; the function is not defined for sparse matrices: convert with "
               "pyst.sparse.to_dense(" +
               name + ")";
    }
    nb::object cls = nb::module_::import_("pystat.sparse").attr("LinearOperator");
    if (nb::isinstance(value, cls)) {
        return "; a LinearOperator gives only products: apply it as " + name + " @ v";
    }
    return "; convert with pyst.array(" + name + ") or pyst.asarray(" + name + ")";
}

nb::object sparse_unary(Unary op, nb::handle x, const char* name) {
    SparseMatrix a = nb::cast<SparseMatrix>(x);
    if (!sp::all_zero(unary(op, zero_of(a.dtype()), nullptr, name))) {
        dense_result(name, "the function is not 0 at 0");
    }
    return nb::cast(sp::with_values(a, unary(op, a.data, nullptr, name)));
}

nb::object sparse_binary(Binary op, nb::handle left, nb::handle right, const char* name,
                         NanPolicy nan, bool operator_form) {
    bool left_sparse = is_sparse(left);
    SparseMatrix a = nb::cast<SparseMatrix>(left_sparse ? left : right);
    nb::handle other = left_sparse ? right : left;
    if (is_sparse(other)) {
        SparseMatrix b = nb::cast<SparseMatrix>(other);
        if (a.rows != b.rows || a.cols != b.cols) {
            throw ValueError(std::string(name) + ": the shapes (" + std::to_string(a.rows) + ", " +
                             std::to_string(a.cols) + ") and (" + std::to_string(b.rows) + ", " +
                             std::to_string(b.cols) + ") differ; pass matrices of the same shape");
        }
        if (division(op)) {
            dense_result(name, "dividing by a sparse matrix divides by its unstored zeros");
        }
        if (!sp::all_zero(binary(op, zero_of(a.dtype()), zero_of(b.dtype()), nullptr, name, nan))) {
            dense_result(name, "the operation is not 0 at (0, 0)");
        }
        if (b.csr != a.csr) {
            b = sp::asformat(b, a.csr);
        }
        if (std::optional<SparseMatrix> fused = sp::fused_binary(a, b, op)) {
            return nb::cast(*fused);
        }
        bool intersect = op == Binary::Multiply || op == Binary::BitAnd;
        SparseMatrix pattern;
        NDArray va, vb;
        sp::align(a, b, intersect, pattern, va, vb);
        return nb::cast(sp::with_values(pattern, binary(op, va, vb, nullptr, name, nan)));
    }
    if (nb::isinstance<NDArray>(other)) {
        NDArray x = nb::cast<NDArray>(other);
        bool keeps = op == Binary::Multiply || (op == Binary::TrueDivide && left_sparse);
        if (!keeps) {
            dense_result(name, "the operation with a dense array is not 0 where the matrix has no "
                               "entry");
        }
        NDArray g = sp::gather(a, x, name);
        NDArray v = left_sparse ? binary(op, a.data, g, nullptr, name, nan)
                                : binary(op, g, a.data, nullptr, name, nan);
        return nb::cast(sp::with_values(a, v));
    }
    NDArray s;
    WarningFlags flags;
    if (!elementwise_operand(other, a.dtype(), s, flags, name)) {
        if (operator_form) {
            return nb::borrow(Py_NotImplemented);
        }
        throw TypeError(std::string(name) +
                        ": expected a pystat.ndarray, a sparse matrix or a "
                        "Python number, got " +
                        nb::type_name(other.type()).c_str() +
                        "; convert the operand with pyst.array or pyst.asarray");
    }
    flags.total = 1;
    emit_cast_warning(name, flags);
    NDArray z = left_sparse ? binary(op, zero_of(a.dtype()), s, nullptr, name, nan)
                            : binary(op, s, zero_of(a.dtype()), nullptr, name, nan);
    if (!sp::all_zero(z)) {
        dense_result(name, "the operation with this scalar is not 0 at 0");
    }
    NDArray v = left_sparse ? binary(op, a.data, s, nullptr, name, nan)
                            : binary(op, s, a.data, nullptr, name, nan);
    return nb::cast(sp::with_values(a, v));
}

void bind_sparse(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("sparse", "Sparse matrices and sparse linear algebra.");

    nb::class_<SparseMatrix> cls(m, "SparseMatrix",
                                 "A two-dimensional sparse matrix in CSR or CSC storage. Build "
                                 "one with from_coordinates, from_components, from_dense, "
                                 "from_diagonals or random.");
    // Operators of other array libraries return NotImplemented, so mixing raises TypeError.
    cls.attr("__array_ufunc__") = nb::none();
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
                    throw TypeError("astype: sparse matrices hold numbers, not strings; convert "
                                    "with pyst.sparse.to_dense(a).astype(pyst.string)");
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
        .def("__getitem__", &get_item, nb::arg("key").none())
        .def(
            "__matmul__",
            [](const SparseMatrix& a, nb::handle other) -> nb::object {
                if (is_sparse(other)) {
                    return nb::cast(sp::times_sparse(a, nb::cast<SparseMatrix>(other)));
                }
                if (nb::isinstance<NDArray>(other)) {
                    return nb::cast(sp::times_dense(a, nb::cast<NDArray>(other)));
                }
                return nb::borrow(Py_NotImplemented);
            },
            nb::arg("other").none())
        .def(
            "__rmatmul__",
            [](const SparseMatrix& a, nb::handle other) -> nb::object {
                if (nb::isinstance<NDArray>(other)) {
                    return nb::cast(sp::dense_times(nb::cast<NDArray>(other), a));
                }
                return nb::borrow(Py_NotImplemented);
            },
            nb::arg("other").none())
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
                     throw ValueError("SparseMatrix: unrecognized saved state; restore only "
                                      "states saved by pickle from a pystat SparseMatrix");
                 }
                 bool csr = sp::parse_format(nb::cast<std::string>(state[4]), "SparseMatrix");
                 new (self) SparseMatrix(sp::from_components(
                     nb::cast<NDArray>(state[5]), nb::cast<NDArray>(state[6]),
                     nb::cast<NDArray>(state[7]), nb::cast<std::int64_t>(state[2]),
                     nb::cast<std::int64_t>(state[3]), csr));
             })
        .def("__bool__",
             [](const SparseMatrix&) -> bool {
                 throw TypeError("__bool__: a sparse matrix has no truth value; use "
                                 "pyst.any(a) or pyst.all(a)");
             })
        .def("__len__", [](const SparseMatrix&) -> std::int64_t {
            throw TypeError("__len__: a sparse matrix has no len(); use a.shape");
        });
    cls.attr("__hash__") = nb::none();

    struct OperatorEntry {
        const char* forward;
        const char* reflected;
        Binary op;
    };
    static const OperatorEntry operators[] = {
        {"__add__", "__radd__", Binary::Add},
        {"__sub__", "__rsub__", Binary::Subtract},
        {"__mul__", "__rmul__", Binary::Multiply},
        {"__truediv__", "__rtruediv__", Binary::TrueDivide},
        {"__floordiv__", "__rfloordiv__", Binary::FloorDivide},
        {"__mod__", "__rmod__", Binary::Remainder},
        {"__pow__", "__rpow__", Binary::Power},
        {"__and__", "__rand__", Binary::BitAnd},
        {"__or__", "__ror__", Binary::BitOr},
        {"__xor__", "__rxor__", Binary::BitXor},
        {"__lshift__", "__rlshift__", Binary::LeftShift},
        {"__rshift__", "__rrshift__", Binary::RightShift},
        {"__eq__", nullptr, Binary::Equal},
        {"__ne__", nullptr, Binary::NotEqual},
        {"__lt__", nullptr, Binary::Less},
        {"__le__", nullptr, Binary::LessEqual},
        {"__gt__", nullptr, Binary::Greater},
        {"__ge__", nullptr, Binary::GreaterEqual},
    };
    for (const OperatorEntry& e : operators) {
        Binary op = e.op;
        const char* name = e.forward;
        cls.attr(e.forward) = nb::cpp_function(
            [op, name](nb::handle self, nb::handle other) {
                return sparse_binary(op, self, other, name, NanPolicy::Propagate, true);
            },
            nb::is_method());
        if (e.reflected) {
            const char* rname = e.reflected;
            cls.attr(e.reflected) = nb::cpp_function(
                [op, rname](nb::handle self, nb::handle other) {
                    return sparse_binary(op, other, self, rname, NanPolicy::Propagate, true);
                },
                nb::is_method());
        }
    }
    cls.attr("__neg__") = nb::cpp_function(
        [](nb::handle self) { return sparse_unary(Unary::Negative, self, "__neg__"); },
        nb::is_method());
    cls.attr("__pos__") =
        nb::cpp_function([](const SparseMatrix& a) { return sp::copy(a); }, nb::is_method());
    cls.attr("__abs__") = nb::cpp_function(
        [](nb::handle self) { return sparse_unary(Unary::Absolute, self, "__abs__"); },
        nb::is_method());
    cls.attr("__invert__") = nb::cpp_function(
        [](nb::handle self) { return sparse_unary(Unary::Invert, self, "__invert__"); },
        nb::is_method());
    cls.attr("__round__") = nb::cpp_function(
        [](const SparseMatrix& a, nb::handle ndigits) {
            nb::object values = nb::cast(a.data).attr("__round__")(ndigits);
            return sp::with_values(a, nb::cast<NDArray>(values));
        },
        nb::is_method(), nb::arg("ndigits") = nb::none());

    nb::class_<sp::Factor>(m, "Factor",
                           "A sparse factorization from factorize: use it with factor_solve, "
                           "factor_logdet and refactorize.")
        .def_prop_ro(
            "kind", [](const sp::Factor& f) { return std::string(sp::factor_kind_name(f.kind)); },
            "\"cholesky\", \"ldlt\", \"lu\", \"qr\", \"incomplete_lu\" or "
            "\"incomplete_cholesky\".")
        .def_prop_ro(
            "shape", [](const sp::Factor& f) { return nb::make_tuple(f.rows, f.cols); },
            "Shape of the factored matrix.")
        .def_prop_ro(
            "dtype", [](const sp::Factor& f) { return dtype_object(f.dtype); },
            "The dtype in which the factors are stored.")
        .def_prop_ro(
            "ordering", [](const sp::Factor& f) { return f.ordering; },
            "The fill-reducing ordering used.")
        .def_prop_ro("nnz", &sp::Factor::nnz, "Stored entries of the factors.")
        .def("__getstate__", &factor_state)
        .def("__setstate__",
             [](sp::Factor* self, const nb::tuple& t) {
                 new (self) sp::Factor(factor_from_state(t));
             })
        .def("__copy__", [](const sp::Factor& f) { return f; })
        .def(
            "__deepcopy__", [](const sp::Factor& f, nb::handle) { return f; }, nb::arg("memo"))
        .def("__repr__", [](const sp::Factor& f) {
            return "<pyst.sparse.results.Factor " + std::string(sp::factor_kind_name(f.kind)) +
                   ", " + std::to_string(f.rows) + " x " + std::to_string(f.cols) + ", " +
                   std::string(info(f.dtype).name) + ", " + f.ordering + " ordering, " +
                   std::to_string(f.nnz()) + " stored>";
        });

    m.def(
        "factorize",
        [](nb::handle a, const std::string& kind, const std::string& ordering) {
            SparseMatrix m = matrix_arg(a, "factorize");
            return without_gil([&] { return sp::factorize(m, kind, ordering); });
        },
        nb::arg("a"), nb::kw_only(), nb::arg("kind"), nb::arg("ordering") = "default",
        "Factor a sparse matrix for repeated solves: kind=\"cholesky\" for Hermitian positive "
        "definite and kind=\"ldlt\" for Hermitian indefinite matrices (both read the lower "
        "triangle), kind=\"lu\" for general square and kind=\"qr\" for rectangular matrices "
        "(least squares, or the minimum-norm solution of a wide system). ordering is "
        "\"default\", \"amd\", \"colamd\" (lu and qr) or \"natural\".");
    m.def(
        "incomplete_factorize",
        [](nb::handle a, const std::string& kind) {
            SparseMatrix m = matrix_arg(a, "incomplete_factorize");
            return without_gil([&] { return sp::incomplete_factorize(m, kind); });
        },
        nb::arg("a"), nb::kw_only(), nb::arg("kind") = "lu",
        "ILU(0) (kind=\"lu\") or IC(0) (kind=\"cholesky\") on a's own pattern, a Factor for "
        "preconditioning iterative_solve.");
    m.def(
        "refactorize",
        [](nb::handle f, nb::handle a) {
            sp::Factor old = factor_arg(f, "refactorize");
            SparseMatrix m = matrix_arg(a, "refactorize");
            return without_gil([&] { return sp::refactorize(old, m); });
        },
        nb::arg("factor"), nb::arg("a"),
        "Factor new values on the pattern of the factored matrix, reusing its analysis.");
    m.def(
        "factor_solve",
        [](nb::handle f, nb::handle b, bool transpose) {
            sp::Factor factor = factor_arg(f, "factor_solve");
            NDArray rhs = array_arg(b, "factor_solve", "b");
            return without_gil([&] { return sp::factor_solve(factor, rhs, transpose); });
        },
        nb::arg("factor"), nb::arg("b"), nb::kw_only(), nb::arg("transpose") = false,
        "Solve a x = b (a^T x = b with transpose=True) with a factorization of a.");
    m.def(
        "factor_logdet",
        [](nb::handle f) {
            NDArray sign, value;
            sp::Factor factor = factor_arg(f, "factor_logdet");
            without_gil([&] { sp::factor_logdet(factor, sign, value); });
            nb::object cls = nb::module_::import_("pystat.linalg.results").attr("LogDet");
            return cls(first_to_python(sign), first_to_python(value));
        },
        nb::arg("factor"), "Sign and logarithm of |det(a)| from a factorization of a.");

    m.def(
        "iterative_solve",
        [](nb::handle a, nb::handle b, const std::string& method, nb::handle x0, nb::handle rtol,
           double atol, nb::handle max_iter, nb::handle restart, nb::handle preconditioner) {
            const char* f = "iterative_solve";
            la::Operator op = operator_arg(a, f, "a", false);
            sp::IterativeOptions o;
            o.method = method;
            o.rtol = optional_float(rtol);
            o.atol = atol;
            o.max_iter = optional_index(max_iter, f, "max_iter");
            o.restart = optional_index(restart, f, "restart");
            if (!x0.is_none()) {
                o.x0 = array_arg(x0, f, "x0");
            }
            la::Operator pre;
            if (!preconditioner.is_none()) {
                pre = operator_arg(preconditioner, f, "preconditioner", true);
                if (pre.rows != op.rows || pre.cols != op.rows) {
                    throw ValueError("iterative_solve: the preconditioner must have the shape of "
                                     "a, (" +
                                     std::to_string(op.rows) + ", " + std::to_string(op.rows) +
                                     "); pass an approximation of the inverse of a");
                }
                o.preconditioner = &pre;
            }
            NDArray rhs = array_arg(b, f, "b");
            sp::IterativeResult r = without_gil([&] { return sp::iterative_solve(op, rhs, o); });
            return iterative_result(r, f);
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("method"), nb::arg("x0") = nb::none(),
        nb::arg("rtol") = nb::none(), nb::arg("atol") = 0.0, nb::arg("max_iter") = nb::none(),
        nb::arg("restart") = nb::none(), nb::arg("preconditioner") = nb::none(),
        "Solve a x = b by a Krylov method: \"cg\" (Hermitian positive definite), \"minres\" "
        "(Hermitian), \"gmres\" or \"bicgstab\" (general); stops when ||b - a x|| <= max(rtol "
        "||b||, atol), rtol = sqrt(eps) by default. restart (gmres only, default min(n, 50)) is "
        "the "
        "Krylov dimension between restarts; preconditioner is a Factor, a matrix or a "
        "LinearOperator applying an approximation of a^-1.");
    m.def(
        "one_norm_estimate",
        [](nb::handle a, nb::handle blocks) {
            const char* f = "one_norm_estimate";
            if (!nb::isinstance<nb::int_>(blocks) || nb::isinstance<nb::bool_>(blocks)) {
                throw TypeError(std::string(f) + ": expected an int for 'blocks', got " +
                                nb::type_name(blocks.type()).c_str() +
                                "; pass blocks=2 or another positive int");
            }
            std::int64_t t = nb::cast<std::int64_t>(blocks);
            la::Operator op = operator_arg(a, f, "a", false);
            return without_gil([&] { return sp::one_norm_estimate(op, t); });
        },
        nb::arg("a"), nb::kw_only(), nb::arg("blocks") = 2,
        "Estimate ||a||_1 from a few products with a and a^H (the block estimator of Higham and "
        "Tisseur 2000; `blocks` is the number of columns of the block). The starting block is "
        "deterministic: ones, then square waves of +-1 with periods 2, 4, 8, ... (Rademacher "
        "functions), so the estimate draws no random numbers. Exact for blocks >= n; never larger "
        "than the true norm. A LinearOperator needs its rmatvec.");
    m.def(
        "expm_multiply",
        [](nb::handle a, nb::handle b, nb::handle t) {
            const char* f = "expm_multiply";
            la::Operator op = operator_arg(a, f, "a", false);
            if (!nb::isinstance<NDArray>(b)) {
                throw TypeError(std::string(f) +
                                ": b must be a one- or two-dimensional pystat.ndarray, got " +
                                nb::type_name(b.type()).c_str() + array_hint(b, "b"));
            }
            NDArray bb = nb::cast<NDArray>(b);
            double t0 = 0;
            std::vector<double> times;
            bool array_t = false;
            if (nb::isinstance<nb::bool_>(t)) {
                throw TypeError(std::string(f) +
                                ": t must be a number or a pystat.ndarray of times, "
                                "got bool; pass a float, for example t=1.0");
            }
            if (nb::isinstance<nb::int_>(t) || nb::isinstance<nb::float_>(t)) {
                t0 = nb::cast<double>(t);
            } else if (nb::isinstance<NDArray>(t) && nb::cast<NDArray>(t).ndim() == 1) {
                NDArray ta = nb::cast<NDArray>(t);
                if (complex_dtype(ta.dtype()) || ta.dtype() == DType::String) {
                    throw TypeError(std::string(f) + ": the times must be real, got dtype " +
                                    std::string(info(ta.dtype()).name) +
                                    "; convert with t.astype(pyst.float64)");
                }
                WarningFlags ignored;
                NDArray tc = cast(ta.c_contiguous() ? ta : ta.copy(), DType::Float64, ignored);
                const auto* tp = reinterpret_cast<const double*>(tc.data());
                times.assign(tp, tp + tc.size());
                array_t = true;
            } else {
                throw TypeError(std::string(f) +
                                ": t must be a real number or a one-dimensional pystat.ndarray; "
                                "pass a float or a one-dimensional array of times");
            }
            // The shift by the mean of the diagonal, and the 1-norm of a - mu I, when the
            // entries are known: exp(t a) = exp(t mu) exp(t (a - mu I)).
            sp::ExpmShift shift;
            bool cx = complex_dtype(op.dtype) || complex_dtype(bb.dtype());
            auto known = [&](std::int64_t n, auto&& entries) {
                using C = std::complex<double>;
                std::vector<double> sums(static_cast<std::size_t>(n), 0.0);
                std::vector<C> diag(static_cast<std::size_t>(n), C{});
                C trace{};
                entries([&](std::int64_t i, std::int64_t j, C v) {
                    sums[static_cast<std::size_t>(j)] += std::abs(v);
                    if (i == j) {
                        diag[static_cast<std::size_t>(i)] += v;
                    }
                });
                for (C v : diag) {
                    trace += v;
                }
                C mu = n > 0 ? trace / static_cast<double>(n) : C{};
                if (!cx) {
                    mu = C(mu.real(), 0);
                }
                double norm1 = 0;
                for (std::int64_t j = 0; j < n; ++j) {
                    auto q = static_cast<std::size_t>(j);
                    norm1 = std::max(norm1, sums[q] - std::abs(diag[q]) + std::abs(diag[q] - mu));
                }
                shift.mu = mu;
                shift.norm1 = norm1;
            };
            if (is_sparse(a)) {
                SparseMatrix m = nb::cast<SparseMatrix>(a);
                WarningFlags ignored;
                NDArray vals = cast(m.data, DType::Complex128, ignored);
                const auto* v = reinterpret_cast<const std::complex<double>*>(vals.data());
                if (m.rows == m.cols) {
                    known(m.cols, [&](auto&& add) {
                        for (std::int64_t major = 0; major < m.major(); ++major) {
                            for (std::int64_t q = m.ptr()[major]; q < m.ptr()[major + 1]; ++q) {
                                std::int64_t i = m.csr ? major : m.idx()[q];
                                std::int64_t j = m.csr ? m.idx()[q] : major;
                                add(i, j, v[q]);
                            }
                        }
                    });
                }
            } else if (nb::isinstance<NDArray>(a)) {
                NDArray m = nb::cast<NDArray>(a);
                if (m.ndim() == 2 && m.shape()[0] == m.shape()[1]) {
                    WarningFlags ignored;
                    NDArray c = cast(m.c_contiguous() ? m : m.copy(), DType::Complex128, ignored);
                    const auto* v = reinterpret_cast<const std::complex<double>*>(c.data());
                    std::int64_t n = m.shape()[0];
                    known(n, [&](auto&& add) {
                        for (std::int64_t i = 0; i < n; ++i) {
                            for (std::int64_t j = 0; j < n; ++j) {
                                add(i, j, v[i * n + j]);
                            }
                        }
                    });
                }
            }
            bool single = (op.dtype == DType::Float32 || op.dtype == DType::Complex64) &&
                          (bb.dtype() == DType::Float32 || bb.dtype() == DType::Complex64);
            DType out = cx ? (single ? DType::Complex64 : DType::Complex128)
                           : (single ? DType::Float32 : DType::Float64);
            return without_gil([&] {
                return sp::expm_multiply(op, bb, t0, array_t ? &times : nullptr, shift, out);
            });
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("t") = 1.0,
        "exp(t a) @ b without forming exp(t a) (Al-Mohy and Higham 2011: a truncated Taylor "
        "series with the degree and number of steps chosen from 1-norm estimates). `t` is a "
        "number or a one-dimensional array of times; for an array the result has a leading axis "
        "of len(t), computed by steps between the sorted times. Computed in double precision.");
    m.def(
        "iterative_least_squares",
        [](nb::handle a, nb::handle b, double damp, nb::handle rtol, nb::handle normal_rtol,
           nb::handle max_iter, nb::handle x0) {
            const char* f = "iterative_least_squares";
            la::Operator op = operator_arg(a, f, "a", false);
            NDArray start;
            if (!x0.is_none()) {
                start = array_arg(x0, f, "x0");
            }
            NDArray rhs = array_arg(b, f, "b");
            std::optional<double> r1 = optional_float(rtol), r2 = optional_float(normal_rtol);
            std::optional<std::int64_t> limit = optional_index(max_iter, f, "max_iter");
            sp::IterativeResult r =
                without_gil([&] { return sp::lsmr(op, rhs, damp, r1, r2, limit, start); });
            return iterative_result(r, f);
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("damp") = 0.0,
        nb::arg("rtol") = nb::none(), nb::arg("normal_rtol") = nb::none(),
        nb::arg("max_iter") = nb::none(), nb::arg("x0") = nb::none(),
        "LSMR for min ||a x - b||^2 + damp^2 ||x||^2. Stops when ||r|| <= rtol ||b|| + "
        "normal_rtol ||a|| ||x|| (a compatible system) or ||a^H r|| <= normal_rtol ||a|| ||r|| "
        "(least squares); both default to sqrt(eps).");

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
        "drop_zeros",
        [](nb::handle a, double tol) { return sp::drop_zeros(matrix_arg(a, "drop_zeros"), tol); },
        nb::arg("a"), nb::kw_only(), nb::arg("tol") = 0.0,
        "The matrix without stored entries of magnitude at most tol (stored nan stays).");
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

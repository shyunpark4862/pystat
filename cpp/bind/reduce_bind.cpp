// SPDX-License-Identifier: MIT
/**
 * @file
 * Bindings of the reductions, cumulative operations, `diff`, the softmax family and `concat`.
 */

#include <array>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/elementwise.hpp"
#include "array/reduce.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"
#include "sparse/reduce.hpp"
#include "sparse/structure.hpp"

namespace pyst::bind {

namespace {

/** The array argument `x`, borrowed from its Python object. */
const NDArray& array_arg(nb::handle x, const char* name) {
    const NDArray* a = array_ptr(x);
    if (a == nullptr) {
        throw TypeError(std::string(name) + ": expected a pystat.ndarray for 'x', got " +
                        nb::type_name(x.type()).c_str() + array_hint(x, "x"));
    }
    return *a;
}

std::vector<int> axes_arg(nb::handle axis, int ndim, const char* name) {
    if (axis.is_none()) {
        return {};
    }
    std::vector<std::int64_t> raw;
    if (PyTuple_Check(axis.ptr()) || PyList_Check(axis.ptr())) {
        for (nb::handle h : nb::borrow<nb::sequence>(axis)) {
            raw.push_back(index_arg(h, name, "axis"));
        }
        if (raw.empty()) {
            throw ValueError(std::string(name) +
                             ": axis must name at least one axis; pass axis=None to reduce over "
                             "all axes");
        }
    } else {
        raw.push_back(index_arg(axis, name, "axis"));
    }
    return normalize_axes(raw, ndim, name);
}

bool bool_arg(nb::handle value, const char* name, const char* parameter) {
    if (!PyBool_Check(value.ptr())) {
        throw TypeError(std::string(name) + ": '" + parameter + "' must be True or False, got " +
                        nb::type_name(value.type()).c_str() + "; pass " + parameter + "=True or " +
                        parameter + "=False");
    }
    return value.ptr() == Py_True;
}

NanPolicy nan_arg(const std::string& value, const char* name) {
    if (value == "propagate") {
        return NanPolicy::Propagate;
    }
    if (value == "omit") {
        return NanPolicy::Omit;
    }
    if (value == "raise") {
        return NanPolicy::Raise;
    }
    throw ValueError(std::string(name) +
                     ": nan must be \"propagate\", \"omit\" or \"raise\", got \"" + value +
                     "\"; pass one of these, for example nan=\"omit\"");
}

const NDArray* optional_array(nb::handle value, const char* name, const char* parameter) {
    if (value.is_none()) {
        return nullptr;
    }
    const NDArray* a = array_ptr(value);
    if (a == nullptr) {
        throw TypeError(std::string(name) + ": '" + parameter + "' must be a pystat.ndarray, got " +
                        nb::type_name(value.type()).c_str() + array_hint(value, parameter));
    }
    return a;
}

nb::object result(NDArray&& r) {
    return result_object(std::move(r));
}

nb::object run(Reduce op, nb::handle x, nb::handle axis, nb::handle keepdims,
               const std::string& nan, nb::handle ddof, nb::handle weights, nb::handle out,
               const char* name) {
    if (is_sparse(x)) {
        if (!weights.is_none()) {
            throw TypeError(std::string(name) +
                            ": weights are not accepted for sparse matrices; convert with "
                            "pyst.sparse.to_dense(x) to use weights");
        }
        if (!out.is_none()) {
            throw TypeError(std::string(name) +
                            ": out is not supported for a sparse matrix; convert with "
                            "pyst.sparse.to_dense(x) to write into an array");
        }
        const auto& a = nb::cast<const sparse::SparseMatrix&>(x);
        std::vector<int> axes = axes_arg(axis, 2, name);
        std::optional<int> ax;
        if (axes.size() == 1) {
            ax = axes[0];
        }
        bool keep = bool_arg(keepdims, name, "keepdims");
        NDArray r = sparse::reduce(a, op, ax, keep, nan_arg(nan, name),
                                   ddof.is_none() ? 0 : index_arg(ddof, name, "ddof"), name);
        if (keep && !ax) {
            r = r.reshaped({1, 1});
        }
        return result(std::move(r));
    }
    const NDArray& a = array_arg(x, name);
    ReduceOptions o;
    o.axes = axes_arg(axis, a.ndim(), name);
    o.keepdims = bool_arg(keepdims, name, "keepdims");
    o.nan = nan_arg(nan, name);
    o.ddof = ddof.is_none() ? 0 : index_arg(ddof, name, "ddof");
    o.weights = optional_array(weights, name, "weights");
    o.out = optional_array(out, name, "out");
    NDArray r = maybe_without_gil(a.size(), [&] { return reduce(op, a, o, name); });
    // A call with out returns out itself.
    return o.out != nullptr ? nb::borrow(out) : result(std::move(r));
}

} // namespace

void bind_reduce(nb::module_& m) {
    struct Entry {
        const char* name;
        Reduce op;
        bool nan;
        bool weights;
        bool ddof;
        const char* doc;
    };
    static const Entry entries[] = {
        {"sum", Reduce::Sum, true, false, false,
         "Sum over the given axes (all by default); integers accumulate in int64. A SparseMatrix "
         "counts its implicit zeros."},
        {"prod", Reduce::Prod, true, false, false,
         "Product over the given axes; integers accumulate in int64 and wrap."},
        {"min", Reduce::Min, true, false, false,
         "Smallest element over the given axes. A SparseMatrix counts its implicit zeros."},
        {"max", Reduce::Max, true, false, false,
         "Largest element over the given axes. A SparseMatrix counts its implicit zeros."},
        {"argmin", Reduce::ArgMin, true, false, false,
         "Index of the first smallest element (a flat index when axis is None). A SparseMatrix "
         "counts its implicit zeros."},
        {"argmax", Reduce::ArgMax, true, false, false,
         "Index of the first largest element (a flat index when axis is None). A SparseMatrix "
         "counts its implicit zeros."},
        {"any", Reduce::Any, false, false, false,
         "True when some element is nonzero. A SparseMatrix counts its implicit zeros."},
        {"all", Reduce::All, false, false, false,
         "True when every element is nonzero. A SparseMatrix counts its implicit zeros."},
        {"mean", Reduce::Mean, true, true, false,
         "Arithmetic mean, optionally weighted; integers give float64. A SparseMatrix counts its "
         "implicit zeros."},
        {"var", Reduce::Var, true, true, true,
         "Variance with divisor (n - ddof), or (sum of weights - ddof) with weights. A "
         "SparseMatrix counts its implicit zeros."},
        {"std", Reduce::Std, true, true, true,
         "Standard deviation: the square root of var. A SparseMatrix counts its implicit zeros."},
        {"log_sum_exp", Reduce::LogSumExp, true, true, false,
         "log(sum(weights * exp(x))) without overflow, over the given axes."},
    };
    for (const Entry& e : entries) {
        Reduce op = e.op;
        const char* name = e.name;
        if (e.ddof) {
            m.def(
                name,
                [op, name](nb::handle x, nb::handle axis, nb::handle ddof, nb::handle weights,
                           nb::handle keepdims, const std::string& nan, nb::handle out) {
                    return run(op, x, axis, keepdims, nan, ddof, weights, out, name);
                },
                nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(), nb::arg("ddof") = 0,
                nb::arg("weights") = nb::none(), nb::arg("keepdims") = false,
                nb::arg("nan") = "propagate", nb::arg("out") = nb::none(), e.doc);
        } else if (e.weights) {
            m.def(
                name,
                [op, name](nb::handle x, nb::handle axis, nb::handle weights, nb::handle keepdims,
                           const std::string& nan, nb::handle out) {
                    return run(op, x, axis, keepdims, nan, nb::none(), weights, out, name);
                },
                nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(),
                nb::arg("weights") = nb::none(), nb::arg("keepdims") = false,
                nb::arg("nan") = "propagate", nb::arg("out") = nb::none(), e.doc);
        } else if (e.nan) {
            m.def(
                name,
                [op, name](nb::handle x, nb::handle axis, nb::handle keepdims,
                           const std::string& nan, nb::handle out) {
                    return run(op, x, axis, keepdims, nan, nb::none(), nb::none(), out, name);
                },
                nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(),
                nb::arg("keepdims") = false, nb::arg("nan") = "propagate",
                nb::arg("out") = nb::none(), e.doc);
        } else {
            m.def(
                name,
                [op, name](nb::handle x, nb::handle axis, nb::handle keepdims, nb::handle out) {
                    return run(op, x, axis, keepdims, "propagate", nb::none(), nb::none(), out,
                               name);
                },
                nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(),
                nb::arg("keepdims") = false, nb::arg("out") = nb::none(), e.doc);
        }
    }

    struct ScanEntry {
        const char* name;
        Scan op;
        const char* doc;
    };
    static const ScanEntry scans[] = {
        {"cumsum", Scan::CumSum, "Running sum along an axis (the last by default)."},
        {"cumprod", Scan::CumProd, "Running product along an axis."},
        {"cummax", Scan::CumMax, "Running maximum along an axis."},
        {"cummin", Scan::CumMin, "Running minimum along an axis."},
    };
    for (const ScanEntry& e : scans) {
        Scan op = e.op;
        const char* name = e.name;
        m.def(
            name,
            [op, name](nb::handle x, nb::handle axis, const std::string& nan,
                       nb::handle out) -> nb::object {
                NDArray a = array_arg(x, name);
                std::optional<int> ax =
                    normalize_axes({index_arg(axis, name, "axis")}, a.ndim(), name)[0];
                const NDArray* o = optional_array(out, name, "out");
                NanPolicy policy = nan_arg(nan, name);
                NDArray r =
                    maybe_without_gil(a.size(), [&] { return scan(op, a, ax, policy, o, name); });
                return o != nullptr ? nb::borrow(out) : nb::cast(std::move(r));
            },
            nb::arg("x"), nb::kw_only(), nb::arg("axis") = -1, nb::arg("nan") = "propagate",
            nb::arg("out") = nb::none(), e.doc);
    }

    for (bool log : {false, true}) {
        const char* name = log ? "log_softmax" : "softmax";
        m.def(
            name,
            [log, name](nb::handle x, nb::handle axis) {
                NDArray a = array_arg(x, name);
                auto axes = axes_arg(axis, a.ndim(), name);
                return maybe_without_gil(a.size(), [&] { return softmax(a, axes, log); });
            },
            nb::arg("x"), nb::kw_only(), nb::arg("axis") = -1,
            log ? "log of softmax computed in one pass, accurate for tiny probabilities."
                : "exp(x) normalized to sum to one over the given axes (the last by default), "
                  "without overflow.");
    }

    m.def(
        "concat",
        [](nb::handle arrays, nb::handle axis) {
            if (!PyTuple_Check(arrays.ptr()) && !PyList_Check(arrays.ptr())) {
                throw TypeError("concat: expected a list or tuple of arrays, got " +
                                std::string(nb::type_name(arrays.type()).c_str()) +
                                "; pass the arrays as one list or tuple, e.g. (a, b)");
            }
            nb::sequence items = nb::borrow<nb::sequence>(arrays);
            // Lists and tuples expose their items directly; arrays are recognized by their type
            // before the lookup of the sparse type.
            const Py_ssize_t count = PySequence_Fast_GET_SIZE(arrays.ptr());
            PyObject** item = PySequence_Fast_ITEMS(arrays.ptr());
            bool any_sparse = false;
            for (Py_ssize_t i = 0; i < count; ++i) {
                any_sparse = any_sparse || (array_ptr(item[i]) == nullptr && is_sparse(item[i]));
            }
            if (any_sparse) {
                std::vector<sparse::SparseMatrix> parts;
                for (nb::handle h : items) {
                    if (!is_sparse(h)) {
                        throw TypeError("concat: sparse and dense matrices do not mix; convert "
                                        "with pyst.sparse.from_dense or pyst.sparse.to_dense");
                    }
                    parts.push_back(nb::cast<sparse::SparseMatrix>(h));
                }
                std::int64_t ax = index_arg(axis, "concat", "axis");
                if (ax < -2 || ax > 1) {
                    throw ValueError("concat: axis " + std::to_string(ax) +
                                     " is out of range for sparse matrices; use axis=0 or axis=1");
                }
                return nb::cast(sparse::concat(parts, static_cast<int>(ax < 0 ? ax + 2 : ax)));
            }
            // A few arrays are held on the stack: the heap allocation of a vector costs more
            // than joining short arrays.
            constexpr Py_ssize_t kOnStack = 8;
            std::array<NDArray, kOnStack> few;
            std::vector<NDArray> many;
            if (count > kOnStack) {
                many.reserve(static_cast<std::size_t>(count));
            }
            for (Py_ssize_t i = 0; i < count; ++i) {
                if (count > kOnStack) {
                    many.push_back(array_arg(item[i], "concat"));
                } else {
                    few[static_cast<std::size_t>(i)] = array_arg(item[i], "concat");
                }
            }
            std::span<const NDArray> parts =
                count > kOnStack
                    ? std::span<const NDArray>(many)
                    : std::span<const NDArray>(few.data(), static_cast<std::size_t>(count));
            const std::int64_t ax = index_arg(axis, "concat", "axis");
            std::int64_t size = 0;
            for (const NDArray& part : parts) {
                size += part.size();
            }
            return to_python(maybe_without_gil(size, [&] { return concat(parts, ax, "concat"); }));
        },
        nb::arg("arrays"), nb::kw_only(), nb::arg("axis") = 0,
        "Join arrays along an existing axis; the dtype is the promotion of the inputs.");

    m.def(
        "diff",
        [](nb::handle x, nb::handle n_value, nb::handle axis, nb::handle prepend,
           nb::handle append) {
            NDArray a = array_arg(x, "diff");
            std::int64_t n = index_arg(n_value, "diff", "n");
            if (n < 0) {
                throw ValueError("diff: n must be non-negative, got " + std::to_string(n) +
                                 "; pass n=1 or larger (n=0 returns x)");
            }
            int ax = normalize_axes({index_arg(axis, "diff", "axis")}, a.ndim(), "diff")[0];
            auto edge = [&](nb::handle value) {
                NDArray e;
                if (nb::isinstance<NDArray>(value)) {
                    e = nb::cast<NDArray>(value);
                } else {
                    WarningFlags flags;
                    e = scalar_array(value, a.dtype(), flags, "diff");
                    emit_cast_warning("diff", flags);
                }
                Shape shape = a.shape();
                shape[static_cast<std::size_t>(ax)] = 1;
                if (e.ndim() == a.ndim()) {
                    return e;
                }
                NDArray full = NDArray::allocate(e.dtype(), shape);
                copy_into(e.ndim() == 1 && e.size() == 1 ? e.with_geometry(e.offset(), {}, {}) : e,
                          full);
                return full;
            };
            std::vector<NDArray> parts;
            if (!prepend.is_none()) {
                parts.push_back(edge(prepend));
            }
            parts.push_back(a);
            if (!append.is_none()) {
                parts.push_back(edge(append));
            }
            return maybe_without_gil(a.size(), [&] {
                NDArray cur = parts.size() == 1 ? a : concat(parts, ax, "diff");
                for (std::int64_t k = 0; k < n; ++k) {
                    std::int64_t len = cur.shape()[static_cast<std::size_t>(ax)];
                    if (len == 0) {
                        break;
                    }
                    Shape s = cur.shape();
                    s[static_cast<std::size_t>(ax)] = len - 1;
                    std::int64_t step = cur.strides()[static_cast<std::size_t>(ax)];
                    NDArray hi = cur.with_geometry(cur.offset() + step, s, cur.strides());
                    NDArray lo = cur.with_geometry(cur.offset(), s, cur.strides());
                    cur = cur.dtype() == DType::Bool
                              ? binary(Binary::NotEqual, hi, lo, nullptr, "diff")
                              : binary(Binary::Subtract, hi, lo, nullptr, "diff");
                }
                return cur;
            });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("n") = 1, nb::arg("axis") = -1,
        nb::arg("prepend") = nb::none(), nb::arg("append") = nb::none(),
        "n-th differences along an axis; prepend and append extend x first.");
}

} // namespace pyst::bind

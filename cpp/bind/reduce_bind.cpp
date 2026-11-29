// SPDX-License-Identifier: MIT
/**
 * @file
 * Bindings of the reductions, cumulative operations, `diff` and the softmax family.
 */

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>

#include "array/elementwise.hpp"
#include "array/reduce.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/call.hpp"
#include "bind/convert.hpp"
#include "sparse/reduce.hpp"

namespace pyst::bind {

namespace {

/** The axes of a reduction: all for None, otherwise at least one, sorted. */
std::vector<int> reduce_axes(nb::handle axis, int ndim, const char* name) {
    if (axis.is_none()) {
        return {};
    }
    std::vector<int> axes = axes_arg(axis, ndim, name);
    if (axes.empty()) {
        throw ValueError(std::string(name) +
                         ": axis must name at least one axis; pass axis=None to reduce over all "
                         "axes");
    }
    std::sort(axes.begin(), axes.end());
    return axes;
}

/** An optional array argument: null for None. */
const NDArray* optional_array(nb::handle value, const char* name, const char* parameter) {
    return value.is_none() ? nullptr : &array_arg(value, name, parameter);
}

nb::object run(Reduce op, nb::handle x, nb::handle axis, nb::handle keepdims, nb::handle nan,
               nb::handle ddof, nb::handle weights, nb::handle out, const char* name) {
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
        std::vector<int> axes = reduce_axes(axis, 2, name);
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
        return result_object(std::move(r));
    }
    const NDArray& a = array_arg(x, name, "x");
    ReduceOptions o;
    o.axes = reduce_axes(axis, a.ndim(), name);
    o.keepdims = bool_arg(keepdims, name, "keepdims");
    o.nan = nan_arg(nan, name);
    o.ddof = ddof.is_none() ? 0 : index_arg(ddof, name, "ddof");
    o.weights = optional_array(weights, name, "weights");
    o.out = out_arg(out, name);
    NDArray r = maybe_without_gil(a.size(), [&] { return reduce(op, a, o, name); });
    // A call with out returns out itself.
    return o.out != nullptr ? nb::borrow(out) : result_object(std::move(r));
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
            def(
                m, name,
                [op, name](nb::handle x, nb::handle axis, nb::handle ddof, nb::handle weights,
                           nb::handle keepdims, nb::handle nan, nb::handle out) {
                    return run(op, x, axis, keepdims, nan, ddof, weights, out, name);
                },
                nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(), nb::arg("ddof") = 0,
                nb::arg("weights") = nb::none(), nb::arg("keepdims") = false,
                nb::arg("nan") = "propagate", nb::arg("out") = nb::none(), e.doc);
        } else if (e.weights) {
            def(
                m, name,
                [op, name](nb::handle x, nb::handle axis, nb::handle weights, nb::handle keepdims,
                           nb::handle nan, nb::handle out) {
                    return run(op, x, axis, keepdims, nan, nb::none(), weights, out, name);
                },
                nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(),
                nb::arg("weights") = nb::none(), nb::arg("keepdims") = false,
                nb::arg("nan") = "propagate", nb::arg("out") = nb::none(), e.doc);
        } else if (e.nan) {
            def(
                m, name,
                [op, name](nb::handle x, nb::handle axis, nb::handle keepdims, nb::handle nan,
                           nb::handle out) {
                    return run(op, x, axis, keepdims, nan, nb::none(), nb::none(), out, name);
                },
                nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(),
                nb::arg("keepdims") = false, nb::arg("nan") = "propagate",
                nb::arg("out") = nb::none(), e.doc);
        } else {
            def(
                m, name,
                [op, name](nb::handle x, nb::handle axis, nb::handle keepdims, nb::handle out) {
                    return run(op, x, axis, keepdims, nb::str("propagate"), nb::none(), nb::none(),
                               out, name);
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
        def(
            m, name,
            [op, name](nb::handle x, nb::handle axis, nb::handle nan,
                       nb::handle out) -> nb::object {
                const NDArray& a = array_arg(x, name, "x");
                std::optional<int> ax = axis_arg(axis, a.ndim(), name);
                const NDArray* o = out_arg(out, name);
                NanPolicy policy = nan_arg(nan, name);
                NDArray r =
                    maybe_without_gil(a.size(), [&] { return scan(op, a, ax, policy, o, name); });
                return o != nullptr ? nb::borrow(out) : result_object(std::move(r));
            },
            nb::arg("x"), nb::kw_only(), nb::arg("axis") = -1, nb::arg("nan") = "propagate",
            nb::arg("out") = nb::none(), e.doc);
    }

    for (bool log : {false, true}) {
        const char* name = log ? "log_softmax" : "softmax";
        def(
            m, name,
            [log, name](nb::handle x, nb::handle axis) {
                const NDArray& a = array_arg(x, name, "x");
                std::vector<int> axes = axes_arg(axis, a.ndim(), name);
                std::sort(axes.begin(), axes.end());
                return maybe_without_gil(a.size(), [&] { return softmax(a, axes, log); });
            },
            nb::arg("x"), nb::kw_only(), nb::arg("axis") = -1,
            log ? "log of softmax computed in one pass, accurate for tiny probabilities."
                : "exp(x) normalized to sum to one over the given axes (the last by default), "
                  "without overflow.");
    }

    def(
        m, "diff",
        [](nb::handle x, nb::handle n_value, nb::handle axis, nb::handle prepend,
           nb::handle append) {
            const NDArray& a = array_arg(x, "diff", "x");
            std::int64_t n = index_arg(n_value, "diff", "n");
            if (n < 0) {
                throw ValueError("diff: n must be non-negative, got " + std::to_string(n) +
                                 "; pass n=1 or larger (n=0 returns x)");
            }
            int ax = axis_arg(axis, a.ndim(), "diff");
            auto edge = [&](nb::handle value) {
                NDArray e;
                if (const NDArray* given = array_ptr(value)) {
                    e = *given;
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

// SPDX-License-Identifier: MIT
/**
 * @file
 * Sorting, searching, unique values, set operations, hashing, counting, histograms, quantiles
 * and closeness tests of the top level: argument checks around the kernels of array/order.hpp,
 * array/histogram.hpp and array/quantile.hpp.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "array/histogram.hpp"
#include "array/order.hpp"
#include "array/quantile.hpp"
#include "array/reduce.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/call.hpp"
#include "bind/convert.hpp"

namespace pyst::bind {

namespace {

NDArray int64_vector(const std::vector<std::int64_t>& v) {
    NDArray a = NDArray::allocate(DType::Int64, {static_cast<std::int64_t>(v.size())});
    std::memcpy(a.data(), v.data(), v.size() * sizeof(std::int64_t));
    return a;
}

/** A real array argument of the statistics here: complex and string arrays are rejected. */
const NDArray& real_arg(nb::handle x, const char* name) {
    const NDArray& a = array_arg(x, name, "x");
    if (info(a.dtype()).kind == 'c' || a.dtype() == DType::String) {
        throw TypeError(std::string(name) + ": x must be real, got dtype " +
                        std::string(info(a.dtype()).name) +
                        "; pass pyst.real(x) for complex input or convert text with "
                        "x.astype(pyst.float64)");
    }
    return a;
}

/** The float64 values of the flattened `a`. */
std::vector<double> float64_values(const NDArray& a) {
    WarningFlags ignored;
    NDArray f = cast(a, DType::Float64, ignored);
    const double* p = reinterpret_cast<const double*>(f.data());
    return {p, p + f.size()};
}

/** quantile or median (`name`) at the probabilities `ps`, shaped `q_shape`, by definition `type`.
 */
nb::object quantile_run(const NDArray& a, std::span<const double> ps, const Shape& q_shape,
                        int type, nb::handle axis, nb::handle weights, nb::handle keepdims,
                        nb::handle nan, nb::handle out, const char* name) {
    bool keep = bool_arg(keepdims, name, "keepdims");
    std::vector<int> axes;
    if (!axis.is_none()) {
        axes = axes_arg(axis, a.ndim(), name);
        std::sort(axes.begin(), axes.end());
    } else {
        for (int d = 0; d < a.ndim(); ++d) {
            axes.push_back(d);
        }
    }
    NanPolicy policy = nan_arg(nan, name);
    NDArray wa;
    if (!weights.is_none()) {
        if (type != 1) {
            throw ValueError(std::string(name) +
                             ": weights are supported with method=\"inverted_cdf\" "
                             "only; pass method=\"inverted_cdf\" or omit weights");
        }
        wa = array_arg(weights, name, "weights");
        if (wa.shape() != a.shape()) {
            throw ValueError(std::string(name) + ": weights need the shape of x; pass one "
                                                 "weight per element of x");
        }
    }
    const NDArray* o = out_arg(out, name);
    NDArray r = maybe_without_gil(a.size(), [&] {
        return quantile(a, ps, q_shape, axes, type, weights.is_none() ? nullptr : &wa, keep, policy,
                        o, name);
    });
    // A call with out returns out itself.
    return o != nullptr ? nb::borrow(out) : result_object(std::move(r));
}

/** quantile: its probabilities and method read, then quantile_run. */
nb::object quantile_impl(nb::handle x, nb::handle q, nb::handle axis, nb::handle method_value,
                         nb::handle weights, nb::handle keepdims, nb::handle nan, nb::handle out,
                         const char* name) {
    const NDArray& a = real_arg(x, name);
    if (!PyUnicode_Check(method_value.ptr())) {
        throw TypeError(std::string(name) + ": expected a str for 'method', got " +
                        type_of(method_value) + "; pass a method name such as method=\"linear\"");
    }
    int type = quantile_method(nb::cast<std::string>(method_value), name);
    std::vector<double> ps;
    Shape q_shape;
    if (const NDArray* qa = array_ptr(q)) {
        ps = float64_values(*qa);
        q_shape = qa->shape();
    } else {
        ps.push_back(float_arg(q, name, "q"));
    }
    for (double p : ps) {
        if (!(p >= 0.0 && p <= 1.0)) {
            throw ValueError(std::string(name) + ": q must be in [0, 1]; give probabilities, for "
                                                 "example q=0.25 for the first quartile");
        }
    }
    return quantile_run(a, ps, q_shape, type, axis, weights, keepdims, nan, out, name);
}

/**
 * The bin edges of each coordinate of `histogram`: given edges (an array, checked), a count of
 * equal-width bins over `range` or the data, or a rule that chooses the count (unweighted only).
 */
std::vector<std::vector<double>> histogram_bins(const std::vector<NDArray>& data, nb::handle bins,
                                                nb::handle range, bool weighted) {
    const std::size_t dims = data.size();
    std::vector<std::vector<double>> edges(dims);
    // Equal-width bins of each coordinate without given edges, made after the arguments are read.
    struct Equal {
        std::size_t dim;
        std::optional<BinRule> rule;
        std::int64_t count;
        bool ranged;
        double bounds[2];
    };
    std::vector<Equal> equal;
    for (std::size_t d = 0; d < dims; ++d) {
        nb::handle b = bins;
        nb::tuple per_column;
        if ((PyTuple_Check(bins.ptr()) || PyList_Check(bins.ptr())) && dims > 1) {
            per_column = sequence_arg(bins, "histogram", "bins");
            if (per_column.size() != dims) {
                throw ValueError("histogram: bins needs one entry per coordinate (" +
                                 std::to_string(dims) + "); pass a count or edges per column");
            }
            b = per_column[d];
        }
        if (const NDArray* given = array_ptr(b)) {
            edges[d] = float64_values(*given);
            bool finite = std::all_of(edges[d].begin(), edges[d].end(),
                                      [](double v) { return std::isfinite(v); });
            if (edges[d].size() < 2 || !finite ||
                !std::is_sorted(edges[d].begin(), edges[d].end())) {
                throw ValueError("histogram: bin edges must be finite and increasing, at "
                                 "least two; sort them and drop nan and inf");
            }
            if (!range.is_none()) {
                throw ValueError("histogram: range applies to a number of bins only; with "
                                 "edges, leave range out");
            }
            continue;
        }
        std::optional<BinRule> rule;
        std::int64_t count = 0;
        if (PyUnicode_Check(b.ptr())) {
            std::string name = choice_arg(b, "histogram", "bins", {"sturges", "fd", "scott"});
            rule = name == "sturges" ? BinRule::Sturges
                   : name == "fd"    ? BinRule::FreedmanDiaconis
                                     : BinRule::Scott;
            if (weighted) {
                throw ValueError("histogram: a bin rule estimates the width from an unweighted "
                                 "sample; with weights, pass a bin count or bin edges");
            }
        } else {
            count = index_arg(b, "histogram", "bins");
            if (count < 1) {
                throw ValueError("histogram: bins must be positive; pass bins=1 or more");
            }
        }
        double bounds[2] = {0.0, 0.0};
        if (!range.is_none()) {
            nb::tuple r = sequence_arg(range, "histogram", "range");
            if (dims > 1) {
                if (r.size() != dims) {
                    throw ValueError("histogram: range needs one (low, high) pair per "
                                     "coordinate; pass " +
                                     std::to_string(dims) + " pairs");
                }
                r = sequence_arg(r[d], "histogram", "range");
            }
            if (r.size() != 2) {
                throw ValueError("histogram: range must be two numbers (low, high); pass for "
                                 "example range=(0, 1)");
            }
            bounds[0] = float_arg(r[0], "histogram", "range");
            bounds[1] = float_arg(r[1], "histogram", "range");
            if (!std::isfinite(bounds[0]) || !std::isfinite(bounds[1]) ||
                !(bounds[0] < bounds[1])) {
                throw ValueError("histogram: range must be two finite numbers with low < "
                                 "high; pass range=(low, high), for example (0, 1)");
            }
        }
        equal.push_back({d, rule, count, !range.is_none(), {bounds[0], bounds[1]}});
    }
    // The rules read every value, so they run without the GIL for large samples.
    std::int64_t work = equal.empty() ? 0 : data.front().size() * static_cast<std::int64_t>(dims);
    maybe_without_gil(work, [&] {
        for (const Equal& e : equal) {
            const double* r = e.ranged ? e.bounds : nullptr;
            edges[e.dim] = e.rule ? histogram_rule_edges(data[e.dim], *e.rule, r)
                                  : histogram_edges(data[e.dim], e.count, r);
        }
    });
    return edges;
}

NDArray edge_array(const std::vector<double>& e) {
    NDArray a = NDArray::allocate(DType::Float64, {static_cast<std::int64_t>(e.size())});
    std::memcpy(a.data(), e.data(), e.size() * sizeof(double));
    return a;
}

/** The two operands of a set function, which takes arrays of any shape and flattens them. */
struct Pair {
    NDArray a, b;
};

Pair set_operands(nb::handle a, nb::handle b, const char* name) {
    return {array_arg(a, name, "a"), array_arg(b, name, "b")};
}

/** isclose, or with `all` allclose (which takes no out). */
nb::object close(bool all, nb::handle a, nb::handle b, nb::handle rtol_value, nb::handle atol_value,
                 nb::handle equal_nan, nb::handle out) {
    const char* name = all ? "allclose" : "isclose";
    double rtol = float_arg(rtol_value, name, "rtol");
    double atol = float_arg(atol_value, name, "atol");
    bool scalar_a = false, scalar_b = false;
    NDArray x = elementwise_arg(a, name, "a", scalar_a);
    NDArray y = elementwise_arg(b, name, "b", scalar_b);
    if (all && x.shape() != y.shape()) {
        throw ValueError("allclose: a and b need the same shape; compare broadcast shapes "
                         "element-wise with isclose");
    }
    if (!(rtol >= 0) || !(atol >= 0)) {
        throw ValueError(std::string(name) +
                         ": rtol and atol must be non-negative; pass tolerances of 0 or more");
    }
    bool nan_equal = bool_arg(equal_nan, name, "equal_nan");
    const std::int64_t work = std::max(x.size(), y.size());
    if (all) {
        return nb::bool_(
            maybe_without_gil(work, [&] { return allclose(x, y, rtol, atol, nan_equal, name); }));
    }
    const NDArray* o = out_arg(out, name);
    NDArray r =
        maybe_without_gil(work, [&] { return isclose(x, y, rtol, atol, nan_equal, o, name); });
    return o != nullptr ? nb::borrow(out) : elementwise_result(r, scalar_a && scalar_b);
}

} // namespace

void bind_sort(nb::module_& m) {
    def(
        m, "sort",
        [](nb::handle x, nb::handle axis, nb::handle descending) {
            const NDArray& a = array_arg(x, "sort", "x");
            int ax = axis_arg(axis, a.ndim(), "sort");
            bool desc = bool_arg(descending, "sort", "descending");
            return maybe_without_gil(a.size(), [&] { return sort(a, ax, desc); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis") = -1, nb::arg("descending") = false,
        "A sorted copy along an axis; nan sorts last, complex values by real then imaginary part.");

    // argsort of one array, lexical_argsort of several keys (a list or tuple).
    for (bool lexical : {false, true}) {
        const char* name = lexical ? "lexical_argsort" : "argsort";
        def(
            m, name,
            [lexical, name](nb::handle data, nb::handle axis, nb::handle descending,
                            nb::handle stable) {
                std::vector<NDArray> keys;
                if (lexical) {
                    nb::tuple items = sequence_arg(data, name, "keys");
                    keys.reserve(items.size());
                    for (nb::handle h : items) {
                        keys.push_back(array_arg(h, name, "keys"));
                    }
                } else {
                    keys.push_back(array_arg(data, name, "x"));
                }
                if (keys.empty()) {
                    throw ValueError(std::string(name) + ": needs at least one key; give one "
                                                         "array per sort key");
                }
                for (const NDArray& k : keys) {
                    if (k.shape() != keys.front().shape()) {
                        throw ValueError(std::string(name) +
                                         ": every key needs the same shape; broadcast them first");
                    }
                }
                int ax = axis_arg(axis, keys.front().ndim(), name);
                bool desc = bool_arg(descending, name, "descending");
                bool keep = bool_arg(stable, name, "stable");
                return maybe_without_gil(keys.front().size(),
                                         [&] { return argsort(keys, ax, desc, keep); });
            },
            nb::arg(lexical ? "keys" : "x"), nb::kw_only(), nb::arg("axis") = -1,
            nb::arg("descending") = false, nb::arg("stable") = true,
            lexical ? "Indices that sort along an axis by the first key, then the next key among "
                      "ties; stable sorting keeps equal elements in their input order."
                    : "Indices that sort an array along an axis; stable sorting keeps equal "
                      "elements in their input order.");
    }

    for (bool indices : {false, true}) {
        const char* name = indices ? "argpartition" : "partition";
        def(
            m, name,
            [indices, name](nb::handle x, nb::handle k, nb::handle axis) {
                const NDArray& a = array_arg(x, name, "x");
                int ax = axis_arg(axis, a.ndim(), name);
                std::int64_t kk = index_arg(k, name, "k");
                return maybe_without_gil(a.size(),
                                         [&] { return partition(a, kk, ax, indices, name); });
            },
            nb::arg("x"), nb::arg("k"), nb::kw_only(), nb::arg("axis") = -1,
            indices ? "Indices that place element k in its sorted position with smaller elements "
                      "before it and larger ones after."
                    : "A copy with element k in its sorted position, smaller elements before it "
                      "and larger ones after.");
    }

    def(
        m, "searchsorted",
        [](nb::handle sorted, nb::handle values, nb::handle side_value) {
            std::string side = choice_arg(side_value, "searchsorted", "side", {"left", "right"});
            const NDArray& sa = array_arg(sorted, "searchsorted", "x");
            const NDArray& va = array_arg(values, "searchsorted", "values");
            return maybe_without_gil(va.size(),
                                     [&] { return searchsorted(sa, va, side == "right"); });
        },
        nb::arg("x"), nb::arg("values"), nb::kw_only(), nb::arg("side") = "left",
        "Insertion positions of values in a sorted one-dimensional array.");

    def(
        m, "unique",
        [](nb::handle x, nb::handle axis, nb::handle order_value, nb::handle return_index,
           nb::handle return_inverse, nb::handle return_counts) -> nb::object {
            const NDArray& a = array_arg(x, "unique", "x");
            const bool along = !axis.is_none();
            const int ax = along ? axis_arg(axis, a.ndim(), "unique") : 0;
            std::string order = choice_arg(order_value, "unique", "order", {"sorted", "first"});
            bool ri = bool_arg(return_index, "unique", "return_indices");
            bool rv = bool_arg(return_inverse, "unique", "return_inverse");
            bool rc = bool_arg(return_counts, "unique", "return_counts");
            bool first = order == "first";
            Unique u = maybe_without_gil(a.size(), [&] {
                return along ? unique_along(a, ax, first, rv) : unique(a, first, ri, rv, rc);
            });
            if (!ri && !rv && !rc) {
                return to_python(std::move(u.values));
            }
            nb::list out;
            out.append(to_python(std::move(u.values)));
            if (ri) {
                out.append(to_python(int64_vector(u.first_index)));
            }
            if (rv) {
                NDArray codes = int64_vector(u.inverse);
                out.append(to_python(along ? std::move(codes) : codes.reshaped(a.shape())));
            }
            if (rc) {
                out.append(to_python(int64_vector(u.counts)));
            }
            return nb::tuple(out);
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(), nb::arg("order") = "sorted",
        nb::arg("return_indices") = false, nb::arg("return_inverse") = false,
        nb::arg("return_counts") = false,
        "Distinct values, sorted or in order of first appearance; optionally the first index of "
        "each, the code of every input element (factorization) and the counts. With `axis`, the "
        "distinct sub-arrays along that axis, sorted lexically by their elements in C order; "
        "indices, codes and counts then refer to positions along the axis.");

    def(
        m, "isin",
        [](nb::handle x, nb::handle values) {
            const NDArray& a = array_arg(x, "isin", "x");
            const NDArray& vals = array_arg(values, "isin", "values");
            return maybe_without_gil(a.size(), [&] { return isin(a, vals); });
        },
        nb::arg("x"), nb::arg("values"), "True where an element of x occurs in values.");

    def(
        m, "set_union",
        [](nb::handle a, nb::handle b) {
            Pair p = set_operands(a, b, "set_union");
            return maybe_without_gil(p.a.size() + p.b.size(), [&] { return set_union(p.a, p.b); });
        },
        nb::arg("a"), nb::arg("b"), "Sorted distinct values that occur in a or b.");

    def(
        m, "set_intersection",
        [](nb::handle a, nb::handle b, nb::handle return_indices) -> nb::object {
            Pair p = set_operands(a, b, "set_intersection");
            bool indices = bool_arg(return_indices, "set_intersection", "return_indices");
            Intersection r = maybe_without_gil(p.a.size() + p.b.size(),
                                               [&] { return set_intersection(p.a, p.b, indices); });
            if (!indices) {
                return to_python(std::move(r.values));
            }
            return nb::make_tuple(to_python(std::move(r.values)),
                                  to_python(int64_vector(r.a_index)),
                                  to_python(int64_vector(r.b_index)));
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("return_indices") = false,
        "Sorted distinct values that occur in both a and b; optionally their first indices in "
        "each.");

    def(
        m, "set_difference",
        [](nb::handle a, nb::handle b) {
            Pair p = set_operands(a, b, "set_difference");
            return maybe_without_gil(p.a.size() + p.b.size(),
                                     [&] { return set_difference(p.a, p.b); });
        },
        nb::arg("a"), nb::arg("b"), "Sorted distinct values of a that do not occur in b.");

    def(
        m, "hash_values",
        [](nb::handle arrays_value, nb::handle seed_value) {
            nb::tuple arrays = sequence_arg(arrays_value, "hash_values", "arrays");
            std::int64_t seed = index_arg(seed_value, "hash_values", "seed");
            std::vector<NDArray> columns;
            for (nb::handle h : arrays) {
                const NDArray& a = array_arg(h, "hash_values", "arrays");
                if (a.ndim() != 1) {
                    throw ValueError("hash_values: every array must be one-dimensional; "
                                     "pass the columns as separate one-dimensional arrays");
                }
                if (!columns.empty() && a.size() != columns.front().size()) {
                    throw ValueError("hash_values: every array needs the same length; pass "
                                     "columns of equal length, one value per row");
                }
                columns.push_back(a);
            }
            if (columns.empty()) {
                throw ValueError("hash_values: needs at least one array; pass a list "
                                 "such as [x]");
            }
            return maybe_without_gil(columns.front().size(),
                                     [&] { return hash_values(columns, seed); });
        },
        nb::arg("arrays"), nb::kw_only(), nb::arg("seed") = 0,
        "A 64-bit hash per row of the given columns (as int64); equal rows hash equally, with "
        "-0.0 equal to 0.0 and every nan equal. The hash is stable across versions.");

    def(
        m, "bincount",
        [](nb::handle x, nb::handle weights, nb::handle length) {
            const NDArray& a = array_arg(x, "bincount", "x");
            if (a.ndim() != 1 || (info(a.dtype()).kind != 'i' && info(a.dtype()).kind != 'u')) {
                throw TypeError("bincount: x must be a one-dimensional integer array; "
                                "convert with x.astype(pyst.int64) or x.reshape(-1)");
            }
            std::int64_t bins = length.is_none() ? 0 : index_arg(length, "bincount", "length");
            NDArray w;
            if (!weights.is_none()) {
                w = array_arg(weights, "bincount", "weights");
                if (w.ndim() == 0 || w.ndim() > 2 || w.shape()[0] != a.size()) {
                    throw ValueError("bincount: weights need shape (n,) or (n, k) for n values of "
                                     "x; pass one weight (or row of weights) per value of x");
                }
            }
            return maybe_without_gil(a.size(), [&] {
                return bincount(a, weights.is_none() ? nullptr : &w, bins, length.is_none());
            });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("weights") = nb::none(),
        nb::arg("length") = nb::none(),
        "Count occurrences of each non-negative integer, or sum weights (also rows of an (n, k) "
        "weight array) per value.");

    def(
        m, "histogram",
        [](nb::handle x, nb::handle bins, nb::handle range, nb::handle weights,
           nb::handle density_value) {
            // One sample (shape (n,)) or the coordinates of n points (shape (n, d), a joint
            // histogram over the d columns).
            const NDArray& a = real_arg(x, "histogram");
            if (a.ndim() != 1 && a.ndim() != 2) {
                throw ValueError("histogram: x must have shape (n,) or (n, d) for d coordinates, "
                                 "got " +
                                 std::to_string(a.ndim()) +
                                 " dimensions; reshape it, e.g. x.reshape(-1) for all values");
            }
            std::vector<NDArray> data;
            WarningFlags unused;
            if (a.ndim() == 1) {
                data.push_back(cast(a, DType::Float64, unused));
            } else {
                for (std::int64_t d = 0; d < a.shape()[1]; ++d) {
                    NDArray column = a.with_geometry(a.offset() + d * a.strides()[1],
                                                     {a.shape()[0]}, {a.strides()[0]});
                    data.push_back(cast(column, DType::Float64, unused));
                }
            }
            if (data.empty()) {
                throw ValueError("histogram: x needs at least one column; pass x of "
                                 "shape (n, d) with d >= 1");
            }
            const std::int64_t n = data.front().size();
            bool density = bool_arg(density_value, "histogram", "density");
            std::vector<std::vector<double>> edges =
                histogram_bins(data, bins, range, !weights.is_none());
            std::vector<double> w;
            if (!weights.is_none()) {
                w = float64_values(array_arg(weights, "histogram", "weights"));
                if (static_cast<std::int64_t>(w.size()) != n) {
                    throw ValueError("histogram: weights need one value per observation; "
                                     "pass weights of length " +
                                     std::to_string(n));
                }
            }
            NDArray hist = maybe_without_gil(n * static_cast<std::int64_t>(data.size()), [&] {
                return histogram(data, edges, weights.is_none() ? nullptr : w.data(), density);
            });
            if (edges.size() == 1) {
                return nb::make_tuple(to_python(std::move(hist)), to_python(edge_array(edges[0])));
            }
            nb::list edge_list;
            for (const auto& e : edges) {
                edge_list.append(to_python(edge_array(e)));
            }
            return nb::make_tuple(to_python(std::move(hist)), nb::tuple(edge_list));
        },
        nb::arg("x"), nb::kw_only(), nb::arg("bins") = 10, nb::arg("range") = nb::none(),
        nb::arg("weights") = nb::none(), nb::arg("density") = false,
        "Counts of observations per bin, and the bin edges. x of shape (n, d) gives a joint "
        "histogram of n points in d coordinates. bins is a count, an edge array or a rule that "
        "chooses the count of equal-width bins (\"sturges\", \"fd\", \"scott\"), one per "
        "coordinate or one for all. Bins are [a, b) except the last, which includes its right "
        "edge.");

    def(
        m, "quantile",
        [](nb::handle x, nb::handle q, nb::handle axis, nb::handle method, nb::handle weights,
           nb::handle keepdims, nb::handle nan, nb::handle out) -> nb::object {
            return quantile_impl(x, q, axis, method, weights, keepdims, nan, out, "quantile");
        },
        nb::arg("x"), nb::arg("q"), nb::kw_only(), nb::arg("axis") = nb::none(),
        nb::arg("method") = "linear", nb::arg("weights") = nb::none(), nb::arg("keepdims") = false,
        nb::arg("nan") = "propagate", nb::arg("out") = nb::none(),
        "Sample quantiles at probabilities q by one of the nine standard definitions; the "
        "result's leading axes follow q.");

    def(
        m, "median",
        [](nb::handle x, nb::handle axis, nb::handle weights, nb::handle keepdims, nb::handle nan,
           nb::handle out) {
            // The definitions "linear" (7) and "inverted_cdf" (1) of quantile.
            constexpr double half[] = {0.5};
            return quantile_run(real_arg(x, "median"), half, Shape{}, weights.is_none() ? 7 : 1,
                                axis, weights, keepdims, nan, out, "median");
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(), nb::arg("weights") = nb::none(),
        nb::arg("keepdims") = false, nb::arg("nan") = "propagate", nb::arg("out") = nb::none(),
        "The middle value: the average of the two middle values for an even count; with weights, "
        "the smallest value whose cumulative weight reaches half.");

    def(
        m, "isclose",
        [](nb::handle a, nb::handle b, nb::handle rtol, nb::handle atol, nb::handle equal_nan,
           nb::handle out) { return close(false, a, b, rtol, atol, equal_nan, out); },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("rtol") = nb::float_(1e-9),
        nb::arg("atol") = nb::float_(0.0), nb::arg("equal_nan") = false,
        nb::arg("out") = nb::none(),
        "True where |a - b| <= max(rtol * max(|a|, |b|), atol), a test symmetric in a and b; nan "
        "is close to nan only with equal_nan=True.");
    def(
        m, "allclose",
        [](nb::handle a, nb::handle b, nb::handle rtol, nb::handle atol, nb::handle equal_nan) {
            return close(true, a, b, rtol, atol, equal_nan, nb::none());
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("rtol") = nb::float_(1e-9),
        nb::arg("atol") = nb::float_(0.0), nb::arg("equal_nan") = false,
        "True when every pair satisfies the isclose test; the shapes must be equal.");
}

} // namespace pyst::bind

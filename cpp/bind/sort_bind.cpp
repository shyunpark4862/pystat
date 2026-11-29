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
#include "bind/convert.hpp"

namespace pyst::bind {

namespace {

NDArray array_arg(nb::handle x, const char* name, const char* parameter = "x") {
    if (!nb::isinstance<NDArray>(x)) {
        throw TypeError(std::string(name) + ": expected a pystat.ndarray for '" + parameter +
                        "', got " + nb::type_name(x.type()).c_str() + array_hint(x, parameter));
    }
    return nb::cast<NDArray>(x);
}

int axis_of(nb::handle axis, int ndim, const char* name) {
    std::int64_t a = index_arg(axis, name, "axis");
    std::int64_t b = a < 0 ? a + ndim : a;
    if (b < 0 || b >= ndim) {
        throw ValueError(std::string(name) + ": axis " + std::to_string(a) +
                         " is out of range for " + std::to_string(ndim) +
                         " dimensions; pass an axis from " + std::to_string(-ndim) + " to " +
                         std::to_string(ndim - 1));
    }
    return static_cast<int>(b);
}

bool bool_arg(nb::handle value, const char* name, const char* parameter) {
    if (!PyBool_Check(value.ptr())) {
        throw TypeError(std::string(name) + ": '" + parameter + "' must be True or False; pass " +
                        parameter + "=True or " + parameter + "=False");
    }
    return value.ptr() == Py_True;
}

NDArray int64_vector(const std::vector<std::int64_t>& v) {
    NDArray a = NDArray::allocate(DType::Int64, {static_cast<std::int64_t>(v.size())});
    std::memcpy(a.data(), v.data(), v.size() * sizeof(std::int64_t));
    return a;
}

/** A real array argument of the statistics here: complex and string arrays are rejected. */
NDArray real_arg(nb::handle x, const char* name) {
    NDArray a = array_arg(x, name);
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

/** quantile under the name `name` (median calls it with q = 0.5). */
nb::object quantile_impl(nb::handle x, nb::handle q, nb::handle axis, const std::string& method,
                         nb::handle weights, nb::handle keepdims, const std::string& nan,
                         const char* name) {
    NDArray a = real_arg(x, name);
    int type = quantile_method(method, name);
    std::vector<double> ps;
    Shape q_shape;
    if (nb::isinstance<NDArray>(q)) {
        NDArray qa = nb::cast<NDArray>(q);
        ps = float64_values(qa);
        q_shape = qa.shape();
    } else {
        ps.push_back(float_arg(q, name, "q"));
    }
    for (double p : ps) {
        if (!(p >= 0.0 && p <= 1.0)) {
            throw ValueError(std::string(name) + ": q must be in [0, 1]; give probabilities, for "
                                                 "example q=0.25 for the first quartile");
        }
    }
    bool keep = bool_arg(keepdims, name, "keepdims");
    std::vector<int> axes;
    if (!axis.is_none()) {
        std::vector<std::int64_t> raw;
        if (PyTuple_Check(axis.ptr()) || PyList_Check(axis.ptr())) {
            for (nb::handle h : nb::borrow<nb::sequence>(axis)) {
                raw.push_back(index_arg(h, name, "axis"));
            }
        } else {
            raw.push_back(index_arg(axis, name, "axis"));
        }
        axes = normalize_axes(raw, a.ndim(), name);
    } else {
        for (int d = 0; d < a.ndim(); ++d) {
            axes.push_back(d);
        }
    }
    NanPolicy policy;
    if (nan == "propagate") {
        policy = NanPolicy::Propagate;
    } else if (nan == "omit") {
        policy = NanPolicy::Omit;
    } else if (nan == "raise") {
        policy = NanPolicy::Raise;
    } else {
        throw ValueError(std::string(name) + ": unknown nan \"" + nan +
                         "\"; use nan=\"propagate\", \"omit\" or \"raise\"");
    }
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
    NDArray out = maybe_without_gil(a.size(), [&] {
        return quantile(a, ps, q_shape, axes, type, weights.is_none() ? nullptr : &wa, keep, policy,
                        name);
    });
    if (out.ndim() == 0) {
        return nb::float_(*reinterpret_cast<const double*>(out.data()));
    }
    return nb::cast(out);
}

/**
 * The bin edges of each coordinate of `histogram`: given edges (an array, checked) or a count of
 * equal-width bins over `range` or the data.
 */
std::vector<std::vector<double>> histogram_bins(const std::vector<NDArray>& data, nb::handle bins,
                                                nb::handle range) {
    const std::size_t dims = data.size();
    std::vector<std::vector<double>> edges(dims);
    for (std::size_t d = 0; d < dims; ++d) {
        nb::handle b = bins;
        if ((PyTuple_Check(bins.ptr()) || PyList_Check(bins.ptr())) && dims > 1) {
            b = nb::borrow<nb::sequence>(bins)[d];
        }
        if (nb::isinstance<NDArray>(b)) {
            edges[d] = float64_values(nb::cast<NDArray>(b));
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
        std::int64_t count = index_arg(b, "histogram", "bins");
        if (count < 1) {
            throw ValueError("histogram: bins must be positive; pass bins=1 or more");
        }
        double bounds[2] = {0.0, 0.0};
        if (!range.is_none()) {
            nb::sequence r = nb::borrow<nb::sequence>(range);
            nb::sequence rr = dims > 1 ? nb::borrow<nb::sequence>(r[d]) : r;
            bounds[0] = float_arg(rr[0], "histogram", "range");
            bounds[1] = float_arg(rr[1], "histogram", "range");
            if (!std::isfinite(bounds[0]) || !std::isfinite(bounds[1]) ||
                !(bounds[0] < bounds[1])) {
                throw ValueError("histogram: range must be two finite numbers with low < "
                                 "high; pass range=(low, high), for example (0, 1)");
            }
        }
        edges[d] = histogram_edges(data[d], count, range.is_none() ? nullptr : bounds);
    }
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

Pair pair_arg(nb::handle a, nb::handle b, const char* name) {
    return {array_arg(a, name, "a"), array_arg(b, name, "b")};
}

} // namespace

void bind_sort(nb::module_& m) {
    m.def(
        "sort",
        [](nb::handle x, nb::handle axis, nb::handle descending) {
            NDArray a = array_arg(x, "sort");
            int ax = axis_of(axis, a.ndim(), "sort");
            bool desc = bool_arg(descending, "sort", "descending");
            return maybe_without_gil(a.size(), [&] { return sort(a, ax, desc); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis") = -1, nb::arg("descending") = false,
        "A sorted copy along an axis; nan sorts last, complex values by real then imaginary part.");

    // argsort of one array, lexical_argsort of several keys (a list or tuple).
    for (bool lexical : {false, true}) {
        const char* name = lexical ? "lexical_argsort" : "argsort";
        m.def(
            name,
            [lexical, name](nb::handle data, nb::handle axis, nb::handle descending,
                            nb::handle stable) {
                std::vector<NDArray> keys;
                if (lexical) {
                    for (nb::handle h : sequence_arg(data, name, "keys")) {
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
                int ax = axis_of(axis, keys.front().ndim(), name);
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
        m.def(
            name,
            [indices, name](nb::handle x, nb::handle k, nb::handle axis) {
                NDArray a = array_arg(x, name);
                int ax = axis_of(axis, a.ndim(), name);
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

    m.def(
        "searchsorted",
        [](nb::handle sorted, nb::handle values, const std::string& side) {
            if (side != "left" && side != "right") {
                throw ValueError("searchsorted: unknown side \"" + side +
                                 "\"; use side=\"left\" or \"right\"");
            }
            NDArray sa = array_arg(sorted, "searchsorted", "x");
            NDArray va = array_arg(values, "searchsorted", "values");
            return maybe_without_gil(va.size(),
                                     [&] { return searchsorted(sa, va, side == "right"); });
        },
        nb::arg("x"), nb::arg("values"), nb::kw_only(), nb::arg("side") = "left",
        "Insertion positions of values in a sorted one-dimensional array.");

    m.def(
        "unique",
        [](nb::handle x, nb::handle axis, const std::string& order, nb::handle return_index,
           nb::handle return_inverse, nb::handle return_counts) -> nb::object {
            NDArray a = array_arg(x, "unique");
            if (!axis.is_none()) {
                // TODO: unique subarrays along an axis follow with the row hashing kernels.
                throw ValueError("unique: axis is not available yet; use axis=None");
            }
            if (order != "sorted" && order != "first") {
                throw ValueError("unique: unknown order \"" + order +
                                 "\"; use order=\"sorted\" or \"first\"");
            }
            bool ri = bool_arg(return_index, "unique", "return_indices");
            bool rv = bool_arg(return_inverse, "unique", "return_inverse");
            bool rc = bool_arg(return_counts, "unique", "return_counts");
            bool first = order == "first";
            Unique u = maybe_without_gil(a.size(), [&] { return unique(a, first, ri, rv, rc); });
            if (!ri && !rv && !rc) {
                return nb::cast(u.values);
            }
            nb::list out;
            out.append(nb::cast(u.values));
            if (ri) {
                out.append(nb::cast(int64_vector(u.first_index)));
            }
            if (rv) {
                out.append(nb::cast(int64_vector(u.inverse).reshaped(a.shape())));
            }
            if (rc) {
                out.append(nb::cast(int64_vector(u.counts)));
            }
            return nb::tuple(out);
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(), nb::arg("order") = "sorted",
        nb::arg("return_indices") = false, nb::arg("return_inverse") = false,
        nb::arg("return_counts") = false,
        "Distinct values, sorted or in order of first appearance; optionally the first index of "
        "each, the code of every input element (factorization) and the counts.");

    m.def(
        "isin",
        [](nb::handle x, nb::handle values) {
            NDArray a = array_arg(x, "isin");
            NDArray vals = array_arg(values, "isin", "values");
            return maybe_without_gil(a.size(), [&] { return isin(a, vals); });
        },
        nb::arg("x"), nb::arg("values"), "True where an element of x occurs in values.");

    m.def(
        "set_union",
        [](nb::handle a, nb::handle b) {
            Pair p = pair_arg(a, b, "set_union");
            return maybe_without_gil(p.a.size() + p.b.size(), [&] { return set_union(p.a, p.b); });
        },
        nb::arg("a"), nb::arg("b"), "Sorted distinct values that occur in a or b.");

    m.def(
        "set_intersection",
        [](nb::handle a, nb::handle b, nb::handle return_indices) -> nb::object {
            Pair p = pair_arg(a, b, "set_intersection");
            bool indices = bool_arg(return_indices, "set_intersection", "return_indices");
            Intersection r = maybe_without_gil(p.a.size() + p.b.size(),
                                               [&] { return set_intersection(p.a, p.b); });
            if (!indices) {
                return nb::cast(r.values);
            }
            return nb::make_tuple(r.values, int64_vector(r.a_index), int64_vector(r.b_index));
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("return_indices") = false,
        "Sorted distinct values that occur in both a and b; optionally their first indices in "
        "each.");

    m.def(
        "set_difference",
        [](nb::handle a, nb::handle b) {
            Pair p = pair_arg(a, b, "set_difference");
            return maybe_without_gil(p.a.size() + p.b.size(),
                                     [&] { return set_difference(p.a, p.b); });
        },
        nb::arg("a"), nb::arg("b"), "Sorted distinct values of a that do not occur in b.");

    m.def(
        "hash_values",
        [](nb::handle arrays_value, nb::handle seed_value) {
            nb::tuple arrays = sequence_arg(arrays_value, "hash_values", "arrays");
            std::int64_t seed = index_arg(seed_value, "hash_values", "seed");
            std::vector<NDArray> columns;
            for (nb::handle h : arrays) {
                NDArray a = array_arg(h, "hash_values", "arrays");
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

    m.def(
        "bincount",
        [](nb::handle x, nb::handle weights, nb::handle length) {
            NDArray a = array_arg(x, "bincount");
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

    m.def(
        "histogram",
        [](nb::handle x, nb::handle bins, nb::handle range, nb::handle weights,
           nb::handle density_value) {
            // One sample (shape (n,)) or the coordinates of n points (shape (n, d), a joint
            // histogram over the d columns).
            NDArray a = real_arg(x, "histogram");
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
            std::vector<std::vector<double>> edges = histogram_bins(data, bins, range);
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
                return nb::make_tuple(hist, edge_array(edges[0]));
            }
            nb::list edge_list;
            for (const auto& e : edges) {
                edge_list.append(nb::cast(edge_array(e)));
            }
            return nb::make_tuple(hist, nb::tuple(edge_list));
        },
        nb::arg("x"), nb::kw_only(), nb::arg("bins") = 10, nb::arg("range") = nb::none(),
        nb::arg("weights") = nb::none(), nb::arg("density") = false,
        "Counts of observations per bin, and the bin edges. x of shape (n, d) gives a joint "
        "histogram of n points in d coordinates. Bins are [a, b) except the last, which includes "
        "its right edge.");

    m.def(
        "quantile",
        [](nb::handle x, nb::handle q, nb::handle axis, const std::string& method,
           nb::handle weights, nb::handle keepdims, const std::string& nan) -> nb::object {
            return quantile_impl(x, q, axis, method, weights, keepdims, nan, "quantile");
        },
        nb::arg("x"), nb::arg("q"), nb::kw_only(), nb::arg("axis") = nb::none(),
        nb::arg("method") = "linear", nb::arg("weights") = nb::none(), nb::arg("keepdims") = false,
        nb::arg("nan") = "propagate",
        "Sample quantiles at probabilities q by one of the nine standard definitions; the "
        "result's leading axes follow q.");

    m.def(
        "median",
        [](nb::handle x, nb::handle axis, nb::handle weights, nb::handle keepdims,
           const std::string& nan) {
            return quantile_impl(x, nb::float_(0.5), axis,
                                 weights.is_none() ? "linear" : "inverted_cdf", weights, keepdims,
                                 nan, "median");
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(), nb::arg("weights") = nb::none(),
        nb::arg("keepdims") = false, nb::arg("nan") = "propagate",
        "The middle value: the average of the two middle values for an even count; with weights, "
        "the smallest value whose cumulative weight reaches half.");

    for (bool all : {false, true}) {
        const char* name = all ? "allclose" : "isclose";
        m.def(
            name,
            [all, name](nb::handle a, nb::handle b, nb::handle rtol_value, nb::handle atol_value,
                        nb::handle equal_nan) -> nb::object {
                double rtol = float_arg(rtol_value, name, "rtol");
                double atol = float_arg(atol_value, name, "atol");
                bool scalar_a = false, scalar_b = false;
                NDArray x = elementwise_arg(a, name, "a", scalar_a);
                NDArray y = elementwise_arg(b, name, "b", scalar_b);
                if (all && x.shape() != y.shape()) {
                    throw ValueError("allclose: a and b need the same shape; compare "
                                     "broadcast shapes element-wise with isclose");
                }
                if (!(rtol >= 0) || !(atol >= 0)) {
                    throw ValueError(std::string(name) +
                                     ": rtol and atol must be non-negative; pass "
                                     "tolerances of 0 or more");
                }
                bool nan_equal = bool_arg(equal_nan, name, "equal_nan");
                bool every = true;
                NDArray out = maybe_without_gil(std::max(x.size(), y.size()), [&] {
                    return isclose(x, y, rtol, atol, nan_equal, name, every);
                });
                if (all) {
                    return nb::bool_(every);
                }
                return elementwise_result(out, scalar_a && scalar_b);
            },
            nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("rtol") = nb::float_(1e-9),
            nb::arg("atol") = nb::float_(0.0), nb::arg("equal_nan") = false,
            all ? "True when every pair satisfies the isclose test; the shapes must be equal."
                : "True where |a - b| <= max(rtol * max(|a|, |b|), atol), a test symmetric in a "
                  "and b; nan is close to nan only with equal_nan=True.");
    }
}

} // namespace pyst::bind

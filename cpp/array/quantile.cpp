// SPDX-License-Identifier: MIT
/**
 * @file
 * Sample quantiles (Hyndman and Fan, 1996): each row of the reduced axes is read without nan,
 * and its order statistics come from one sort or, for a few ranks of a long row, from radix
 * selection.
 */

#include "array/quantile.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "array/cast.hpp"
#include "array/iterate.hpp"
#include "array/sort.hpp"
#include "base/error.hpp"

namespace pyst {

namespace {

struct QuantileMethod {
    const char* name;
    int type;
};

constexpr QuantileMethod kMethods[] = {
    {"inverted_cdf", 1},
    {"averaged_inverted_cdf", 2},
    {"closest_observation", 3},
    {"interpolated_inverted_cdf", 4},
    {"hazen", 5},
    {"weibull", 6},
    {"linear", 7},
    {"median_unbiased", 8},
    {"normal_unbiased", 9},
};

/** The integer part j and the fraction g = g + g_lo of a position h in the sorted sample. */
struct Position {
    std::int64_t j;
    double g;
    double g_lo;
};

/**
 * j = floor(h) and g = h - j as a double-double for h = (c_hi + c_lo) p + (a_hi + a_lo), with h
 * formed as a double-double (the product exactly by fma, the sums by error-free
 * transformations). Rounding h to float64 instead would put an error of up to n ulp(1) into g,
 * which the interpolation multiplies by the gap between neighbouring order statistics.
 */
Position position(double c_hi, double c_lo, double p, double a_hi, double a_lo) {
    double ph = c_hi * p;
    double pl = std::fma(c_hi, p, -ph) + c_lo * p;
    double s = ph + a_hi;
    double v = s - ph;
    double lo = ((ph - (s - v)) + (a_hi - v)) + (pl + a_lo);
    double hi = s + lo;
    lo -= hi - s;
    double j = std::floor(hi);
    if (hi == j && lo < 0) {
        j -= 1;
    }
    // hi - j is exact: it is a multiple of ulp(hi) below 1 (or 1 itself).
    double f = hi - j;
    double g = f + lo;
    return {static_cast<std::int64_t>(j), g, lo - (g - f)};
}

/** 1/3 = kThirdHi + kThirdLo to a relative 2^-107. */
constexpr double kThirdHi = 0x1.5555555555555p-2;
constexpr double kThirdLo = 0x1.5555555555555p-56;

/**
 * The quantile p of n values by definition `type`, reading the values through `order(i)`, the
 * order statistic of 0-based rank i.
 */
template <class Order>
double sample_quantile(const Order& order, std::int64_t n, double p, int type) {
    auto at = [&](std::int64_t j) {
        return order(std::clamp<std::int64_t>(j, 1, n) - 1);
    };
    double nd = static_cast<double>(n);
    if (type <= 3) {
        // The discontinuous definitions test whether n p is a whole number for the rounded
        // product, so that a decimal q such as 0.1 with n = 10 selects the order statistic its
        // decimal value names.
        double np = nd * p;
        if (type == 3) {
            np -= 0.5;
        }
        double j = std::floor(np);
        double g = np - j;
        auto jj = static_cast<std::int64_t>(j);
        if (type == 1) {
            return g > 0 ? at(jj + 1) : at(jj);
        }
        if (type == 2) {
            return g > 0 ? at(jj + 1) : 0.5 * (at(jj) + at(jj + 1));
        }
        return (g == 0 && jj % 2 == 0) ? at(jj) : at(jj + 1);
    }
    // h = (n + 1 - alpha - beta) p + alpha, with alpha = beta except for type 4.
    Position h{};
    switch (type) {
    case 4:
        h = position(nd, 0.0, p, 0.0, 0.0);
        break;
    case 5:
        h = position(nd, 0.0, p, 0.5, 0.0);
        break;
    case 6:
        h = position(nd + 1, 0.0, p, 0.0, 0.0);
        break;
    case 7:
        h = position(nd - 1, 0.0, p, 1.0, 0.0);
        break;
    case 8: {
        double c = nd + kThirdHi;
        h = position(c, (nd - c) + kThirdHi + kThirdLo, p, kThirdHi, kThirdLo);
        break;
    }
    default:
        h = position(nd + 0.25, 0.0, p, 0.375, 0.0);
        break;
    }
    if (h.j < 1) {
        return order(0);
    }
    if (h.j >= n) {
        return order(n - 1);
    }
    double lo = at(h.j), hi = at(h.j + 1);
    if (h.g == 0) {
        return lo;
    }
    // lo + g (hi - lo), rounded once from the double-double g d + lo; the difference is exact
    // for neighbours within a factor of two (Sterbenz). Where it overflows, (1 - g) lo + g hi.
    double d = hi - lo;
    if (std::isinf(d)) {
        return std::fma(h.g, hi, std::fma(-h.g, lo, lo));
    }
    double t = h.g * d;
    double e = std::fma(h.g, d, -t) + h.g_lo * d;
    double r = t + lo;
    double v = r - t;
    return r + (((t - (r - v)) + (lo - v)) + e);
}

/** The sorted, distinct ranks of the order statistics the quantiles ps of m values read. */
std::vector<std::int64_t> quantile_ranks(std::int64_t m, std::span<const double> ps, int type) {
    // A first evaluation records the ranks, which do not depend on the values.
    std::vector<std::int64_t> ranks;
    for (double p : ps) {
        sample_quantile(
            [&](std::int64_t i) {
                ranks.push_back(i);
                return 0.0;
            },
            m, p, type);
    }
    std::sort(ranks.begin(), ranks.end());
    ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
    return ranks;
}

/** Rows shorter than this are sorted; most ranks above which one sort serves them all. */
constexpr std::int64_t kSortRow = 64;
constexpr std::size_t kMostRanks = 32;

/**
 * The quantiles ps of the m values `x` by definition `type`, selected without a copy of the
 * values; false, writing nothing, when a value is nan or the definition reads many ranks.
 */
bool selected_quantiles(const double* x, std::int64_t m, std::span<const double> ps, int type,
                        double* out) {
    if (m < kSortRow) {
        return false;
    }
    const std::vector<std::int64_t> ranks = quantile_ranks(m, ps, type);
    if (ranks.size() > kMostRanks) {
        return false;
    }
    std::vector<double> stats(ranks.size());
    if (!order_statistics(x, m, ranks.data(), static_cast<std::int64_t>(ranks.size()),
                          stats.data())) {
        return false;
    }
    auto order = [&](std::int64_t i) {
        auto at = std::lower_bound(ranks.begin(), ranks.end(), i);
        return stats[static_cast<std::size_t>(at - ranks.begin())];
    };
    for (std::size_t k = 0; k < ps.size(); ++k) {
        out[k] = sample_quantile(order, m, ps[k], type);
    }
    return true;
}

/** The quantiles ps of the m values `s` without nan (reordered) by definition `type`. */
void unweighted_quantiles(std::vector<double>& s, std::span<const double> ps, int type,
                          double* out) {
    const auto m = static_cast<std::int64_t>(s.size());
    if (selected_quantiles(s.data(), m, ps, type, out)) {
        return;
    }
    // Few values or many ranks: one sort serves them all.
    sort_values(DType::Float64, s.data(), m, false);
    auto order = [&](std::int64_t i) {
        return s[static_cast<std::size_t>(i)];
    };
    for (std::size_t k = 0; k < ps.size(); ++k) {
        out[k] = sample_quantile(order, m, ps[k], type);
    }
}

/** The weighted inverted-cdf quantile p of the (value, weight) pairs `v`, sorted. */
double weighted_quantile(const std::vector<std::pair<double, double>>& v, double p) {
    double total = 0;
    for (const auto& e : v) {
        total += e.second;
    }
    double target = p * total, acc = 0;
    for (const auto& e : v) {
        acc += e.second;
        if (acc >= target && e.second > 0) {
            return e.first;
        }
    }
    return v.back().first;
}

} // namespace

int quantile_method(std::string_view method, const char* function) {
    for (const QuantileMethod& m : kMethods) {
        if (method == m.name) {
            return m.type;
        }
    }
    std::string names;
    for (const QuantileMethod& m : kMethods) {
        names += std::string(names.empty() ? "" : ", ") + "\"" + m.name + "\"";
    }
    throw ValueError(std::string(function) + ": unknown method \"" + std::string(method) +
                     "\"; use one of " + names);
}

NDArray quantile(const NDArray& x, std::span<const double> ps, const Shape& q_shape,
                 std::span<const int> axes, int type, const NDArray* weights, bool keepdims,
                 NanPolicy nan, const NDArray* out, const char* function) {
    // One quantile of a contiguous float64 array over all its axes, without the layout of rows:
    // selected in place when long and without nan, on the stack when short.
    if (weights == nullptr && out == nullptr && q_shape.empty() && ps.size() == 1 && !keepdims &&
        x.dtype() == DType::Float64 && x.c_contiguous() && x.size() > 0 &&
        std::cmp_equal(axes.size(), x.ndim())) {
        const auto* q = reinterpret_cast<const double*>(x.data());
        const std::int64_t n = x.size();
        auto scalar = [](double value) {
            NDArray r = NDArray::allocate(DType::Float64, {});
            std::memcpy(r.data(), &value, sizeof(value));
            return r;
        };
        if (n >= kSortRow) {
            if (double value = 0; selected_quantiles(q, n, ps, type, &value)) {
                return scalar(value);
            }
        } else {
            std::array<double, kSortRow> s;
            std::int64_t count = 0;
            for (std::int64_t c = 0; c < n; ++c) {
                s[static_cast<std::size_t>(count)] = q[c];
                count += std::isnan(q[c]) ? 0 : 1;
            }
            const bool has_nan = count < n;
            if (has_nan && nan == NanPolicy::Raise) {
                throw ValueError(std::string(function) +
                                 ": the input contains nan and nan=\"raise\"; use nan=\"omit\" "
                                 "to skip nan values");
            }
            double value = std::numeric_limits<double>::quiet_NaN();
            if (count > 0 && !(has_nan && nan == NanPolicy::Propagate)) {
                // An insertion sort, stable as sort_values is (zeros of either sign keep their
                // order), without its passes over the values for so few.
                for (std::int64_t i = 1; i < count; ++i) {
                    const double v = s[static_cast<std::size_t>(i)];
                    std::int64_t j = i;
                    for (; j > 0 && s[static_cast<std::size_t>(j - 1)] > v; --j) {
                        s[static_cast<std::size_t>(j)] = s[static_cast<std::size_t>(j - 1)];
                    }
                    s[static_cast<std::size_t>(j)] = v;
                }
                value =
                    sample_quantile([&](std::int64_t i) { return s[static_cast<std::size_t>(i)]; },
                                    count, ps[0], type);
            }
            return scalar(value);
        }
    }
    std::vector<int> order;
    Shape kept, out_shape;
    for (int d = 0; d < x.ndim(); ++d) {
        bool reduced = std::find(axes.begin(), axes.end(), d) != axes.end();
        if (!reduced) {
            order.push_back(d);
            kept.push_back(x.shape()[static_cast<std::size_t>(d)]);
        }
        out_shape.push_back(reduced ? 1 : x.shape()[static_cast<std::size_t>(d)]);
    }
    for (int d : axes) {
        order.push_back(d);
    }
    // Layout: q's shape first, then the kept (or kept-with-ones) shape. An out is checked before
    // any work and written only after every row succeeded.
    const Shape& tail = keepdims ? out_shape : kept;
    Shape shape = q_shape;
    shape.insert(shape.end(), tail.begin(), tail.end());
    NDArray target = contiguous_out(shape, DType::Float64, out, function);
    WarningFlags ignored;
    // Rows are read in place when x is already float64 in their order.
    NDArray moved = x.transposed(order);
    if (moved.dtype() != DType::Float64 || !moved.c_contiguous()) {
        moved = cast(moved, DType::Float64, ignored);
    }
    std::int64_t rows = shape_size(kept, function);
    std::int64_t cols = rows == 0 ? 0 : moved.size() / std::max<std::int64_t>(rows, 1);
    if (rows > 0 && cols == 0) {
        throw ValueError(std::string(function) + ": the input is empty along the reduced axes; "
                                                 "reduce over axes of nonzero length");
    }
    const double* wp = nullptr;
    NDArray wm;
    if (weights != nullptr) {
        wm = cast(weights->transposed(order), DType::Float64, ignored);
        wp = reinterpret_cast<const double*>(wm.data());
    }
    const double* p = reinterpret_cast<const double*>(moved.data());
    const std::size_t nq = ps.size();
    std::vector<double> results(static_cast<std::size_t>(rows) * nq);
    for_rows(rows, cols, [&](std::int64_t row) {
        double* r = results.data() + static_cast<std::size_t>(row) * nq;
        const double* q = p + row * cols;
        if (wp == nullptr && selected_quantiles(q, cols, ps, type, r)) {
            return;
        }
        // The values without nan, with their weights when there are weights.
        std::vector<double> s;
        std::vector<std::pair<double, double>> v;
        if (wp == nullptr) {
            s.resize(static_cast<std::size_t>(cols));
            std::size_t count = 0;
            for (std::int64_t c = 0; c < cols; ++c) {
                const double value = q[c];
                s[count] = value;
                count += std::isnan(value) ? 0 : 1;
            }
            s.resize(count);
        } else {
            for (std::int64_t c = 0; c < cols; ++c) {
                if (!std::isnan(q[c])) {
                    v.push_back({q[c], wp[row * cols + c]});
                }
            }
        }
        const std::size_t count = wp == nullptr ? s.size() : v.size();
        const bool has_nan = count < static_cast<std::size_t>(cols);
        if (has_nan && nan == NanPolicy::Raise) {
            throw ValueError(std::string(function) +
                             ": the input contains nan and nan=\"raise\"; use nan=\"omit\" to "
                             "skip nan values");
        }
        if (count == 0 || (has_nan && nan == NanPolicy::Propagate)) {
            std::fill_n(r, nq, std::numeric_limits<double>::quiet_NaN());
        } else if (wp == nullptr) {
            unweighted_quantiles(s, ps, type, r);
        } else {
            std::sort(v.begin(), v.end());
            for (std::size_t k = 0; k < nq; ++k) {
                r[k] = weighted_quantile(v, ps[k]);
            }
        }
    });
    // Every row was read before this point, so writing into an out that overlaps x or the
    // weights is safe.
    auto* o = reinterpret_cast<double*>(target.data());
    for (std::size_t k = 0; k < nq; ++k) {
        for (std::int64_t row = 0; row < rows; ++row) {
            o[static_cast<std::int64_t>(k) * rows + row] =
                results[static_cast<std::size_t>(row) * nq + k];
        }
    }
    if (out != nullptr) {
        deliver(target, *out);
    }
    return target;
}

} // namespace pyst

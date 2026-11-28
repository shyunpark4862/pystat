// SPDX-License-Identifier: MIT
/**
 * @file
 * Var, Std and LogSumExp: two passes over the input, each a chunked parallel reduction in the
 * fixed order of reduce_engine.hpp, with no per-line copies of the data.
 */

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "array/reduce_engine.hpp"

namespace pyst::reduce_detail {

namespace {

template <class P, class Leaf, class Op>
P tree_line(std::int64_t n, const P& identity, const Leaf& leaf, const Op& op) {
    return pairwise<P>(0, n, identity, leaf, op);
}

/** The first pass of var: sum(w * x), sum(w) and the number of values. */
template <class M>
struct MeanPart {
    M sum{};
    double weight = 0;
    std::int64_t count = 0;
};

/**
 * Sums for the mean. Without weights and without omitted values the weight and the count are
 * the number of elements, known in advance, so only the sum is accumulated.
 */
template <class T, class M, bool Omit, bool Weighted>
struct MeanPolicy {
    static constexpr bool kCounted = Omit || Weighted;
    using P = std::conditional_t<kCounted, MeanPart<M>, M>;
    static constexpr int kOperands = Weighted ? 2 : 1;
    static constexpr bool kTree = true;
    static constexpr bool kHalving = true;

    P identity() const { return P{}; }
    P combine(const P& a, const P& b) const {
        if constexpr (kCounted) {
            return P{a.sum + b.sum, a.weight + b.weight, a.count + b.count};
        } else {
            return a + b;
        }
    }
    P leaf(T v, double w) const {
        if constexpr (Omit) {
            if (is_nan(v)) {
                return P{};
            }
        }
        if constexpr (Weighted) {
            return P{static_cast<M>(v) * w, w, 1};
        } else if constexpr (kCounted) {
            (void)w;
            return P{static_cast<M>(v), 1.0, 1};
        } else {
            (void)w;
            return static_cast<M>(v);
        }
    }
    template <class F>
    decltype(auto) load(const Ptrs<kOperands>& p, const Steps<kOperands>& s, F&& f) const {
        return with_loader<T>(p[0], s[0], [&](auto at) {
            if constexpr (Weighted) {
                return with_loader<double>(p[1], s[1], [&](auto wt) {
                    return f([&](std::int64_t i) { return leaf(at(i), wt(i)); });
                });
            } else {
                return f([&](std::int64_t i) { return leaf(at(i), 1.0); });
            }
        });
    }
    P line(const Ptrs<kOperands>& p, const Steps<kOperands>& s, std::int64_t,
           std::int64_t n) const {
        return load(p, s, [&](auto value) {
            return tree_line<P>(n, identity(), value,
                                [this](const P& a, const P& b) { return combine(a, b); });
        });
    }
    void row(const Ptrs<kOperands>& p, const Steps<kOperands>& s, std::int64_t, std::int64_t nl,
             P* dst, bool init) const {
        load(p, s, [&](auto value) {
            for (std::int64_t l = 0; l < nl; ++l) {
                dst[l] = init ? value(l) : combine(dst[l], value(l));
            }
            return 0;
        });
    }
};

/** The second pass of var: sum(w |d|^2) and sum(w d) for the deviations d from the mean. */
template <class M>
struct DeviationPart {
    double squares = 0;
    M sum{};
};

template <class T, class M, bool Omit, bool Weighted>
struct DeviationPolicy {
    using P = DeviationPart<M>;
    static constexpr int kOperands = Weighted ? 3 : 2;
    static constexpr bool kTree = true;
    static constexpr bool kHalving = true;

    P identity() const { return P{}; }
    P combine(const P& a, const P& b) const { return P{a.squares + b.squares, a.sum + b.sum}; }
    P leaf(T v, M mean, double w) const {
        if constexpr (Omit) {
            if (is_nan(v)) {
                return P{};
            }
        }
        M d = static_cast<M>(v) - mean;
        if constexpr (Weighted) {
            if constexpr (is_complex_v<M>) {
                return P{w * std::norm(d), w * d};
            } else {
                return P{w * d * d, w * d};
            }
        } else {
            (void)w;
            if constexpr (is_complex_v<M>) {
                return P{std::norm(d), d};
            } else {
                return P{d * d, d};
            }
        }
    }
    template <class F>
    decltype(auto) load(const Ptrs<kOperands>& p, const Steps<kOperands>& s, F&& f) const {
        return with_loader<T>(p[0], s[0], [&](auto at) {
            return with_loader<M>(p[1], s[1], [&](auto mean) {
                if constexpr (Weighted) {
                    return with_loader<double>(p[2], s[2], [&](auto wt) {
                        return f([&](std::int64_t i) { return leaf(at(i), mean(i), wt(i)); });
                    });
                } else {
                    return f([&](std::int64_t i) { return leaf(at(i), mean(i), 1.0); });
                }
            });
        });
    }
    P line(const Ptrs<kOperands>& p, const Steps<kOperands>& s, std::int64_t,
           std::int64_t n) const {
        return load(p, s, [&](auto value) {
            return tree_line<P>(n, identity(), value,
                                [this](const P& a, const P& b) { return combine(a, b); });
        });
    }
    void row(const Ptrs<kOperands>& p, const Steps<kOperands>& s, std::int64_t, std::int64_t nl,
             P* dst, bool init) const {
        load(p, s, [&](auto value) {
            for (std::int64_t l = 0; l < nl; ++l) {
                dst[l] = init ? value(l) : combine(dst[l], value(l));
            }
            return 0;
        });
    }
};

/** The first pass of log_sum_exp: the largest value, nan when some value is nan. */
template <class T, bool Omit>
struct MaxPolicy {
    using P = double;
    static constexpr int kOperands = 1;
    static constexpr bool kTree = false;

    P identity() const { return -std::numeric_limits<double>::infinity(); }
    P combine(const P& a, const P& b) const {
        if (std::isnan(a) || std::isnan(b)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return a < b ? b : a;
    }
    P leaf(T v) const {
        auto d = static_cast<double>(v);
        if constexpr (Omit) {
            if (std::isnan(d)) {
                return identity();
            }
        }
        return d;
    }
    P line(const Ptrs<1>& p, const Steps<1>& s, std::int64_t, std::int64_t n) const {
        return with_loader<T>(p[0], s[0], [&](auto at) {
            // Eight running maxima and a nan flag; max and nan detection are order-free.
            double m[8];
            bool nan = false;
            for (double& v : m) {
                v = identity();
            }
            std::int64_t i = 0;
            for (; i + 8 <= n; i += 8) {
                for (int k = 0; k < 8; ++k) {
                    double v = leaf(at(i + k));
                    nan = nan || v != v;
                    m[k] = m[k] < v ? v : m[k];
                }
            }
            for (; i < n; ++i) {
                double v = leaf(at(i));
                nan = nan || v != v;
                m[0] = m[0] < v ? v : m[0];
            }
            double r = m[0];
            for (int k = 1; k < 8; ++k) {
                r = r < m[k] ? m[k] : r;
            }
            return nan ? std::numeric_limits<double>::quiet_NaN() : r;
        });
    }
    void row(const Ptrs<1>& p, const Steps<1>& s, std::int64_t, std::int64_t nl, P* dst,
             bool init) const {
        with_loader<T>(p[0], s[0], [&](auto at) {
            for (std::int64_t l = 0; l < nl; ++l) {
                double v = leaf(at(l));
                dst[l] = init ? v : combine(dst[l], v);
            }
            return 0;
        });
    }
};

/** The second pass of log_sum_exp: sum(w exp(x - m)) for the largest value m. */
template <class T, bool Omit, bool Weighted>
struct ExpPolicy {
    using P = double;
    static constexpr int kOperands = Weighted ? 3 : 2;
    static constexpr bool kTree = true;
    static constexpr bool kHalving = true;

    P identity() const { return 0.0; }
    P combine(const P& a, const P& b) const { return a + b; }
    P leaf(T v, double m, double w) const {
        auto d = static_cast<double>(v);
        if constexpr (Omit) {
            if (std::isnan(d)) {
                return 0.0;
            }
        }
        // An infinite maximum: the terms equal to it count once each, so that log_sum_exp of
        // values all +inf or all -inf is that infinity.
        double t = std::isinf(m) ? (d == m ? 1.0 : 0.0) : std::exp(d - m);
        if constexpr (Weighted) {
            return w * t;
        } else {
            (void)w;
            return t;
        }
    }
    template <class F>
    decltype(auto) load(const Ptrs<kOperands>& p, const Steps<kOperands>& s, F&& f) const {
        return with_loader<T>(p[0], s[0], [&](auto at) {
            return with_loader<double>(p[1], s[1], [&](auto mx) {
                if constexpr (Weighted) {
                    return with_loader<double>(p[2], s[2], [&](auto wt) {
                        return f([&](std::int64_t i) { return leaf(at(i), mx(i), wt(i)); });
                    });
                } else {
                    return f([&](std::int64_t i) { return leaf(at(i), mx(i), 1.0); });
                }
            });
        });
    }
    P line(const Ptrs<kOperands>& p, const Steps<kOperands>& s, std::int64_t,
           std::int64_t n) const {
        return load(p, s, [&](auto value) {
            return tree_line<P>(n, identity(), value, [](double a, double b) { return a + b; });
        });
    }
    void row(const Ptrs<kOperands>& p, const Steps<kOperands>& s, std::int64_t, std::int64_t nl,
             P* dst, bool init) const {
        load(p, s, [&](auto value) {
            for (std::int64_t l = 0; l < nl; ++l) {
                dst[l] = init ? value(l) : dst[l] + value(l);
            }
            return 0;
        });
    }
};

/** The job's input with extra operands (per-result values, weights) for reduce_axes. */
template <int K>
Source<K> operands(const Job& job, const std::array<const char*, K - 1>& base,
                   const std::array<Shape, K - 1>& strides) {
    Source<K> s;
    s.shape = job.x.shape;
    s.base[0] = job.x.base[0];
    s.strides[0] = job.x.strides[0];
    for (std::size_t k = 0; k + 1 < static_cast<std::size_t>(K); ++k) {
        s.base[k + 1] = base[k];
        s.strides[k + 1] = strides[k];
    }
    return s;
}

/** Store v as the result type R of the job. */
template <class R>
void put_result(const Job& job, std::int64_t i, double v) {
    job.target.put(i, static_cast<R>(v));
}

template <class T, bool Omit, bool Weighted>
void variance(bool std_dev, const Job& job, Outcome& outcome) {
    using M = std::conditional_t<is_complex_v<T>, std::complex<double>, double>;
    using R = std::conditional_t<std::is_same_v<T, float> || std::is_same_v<T, std::complex<float>>,
                                 float, double>;
    const auto outputs = static_cast<std::size_t>(job.outputs);
    std::vector<M> mean(outputs);
    std::vector<double> weight(outputs);
    std::vector<std::int64_t> count(outputs);
    using First = MeanPolicy<T, M, Omit, Weighted>;
    auto first = [&](std::int64_t i, const typename First::P& p) {
        auto k = static_cast<std::size_t>(i);
        M sum;
        if constexpr (First::kCounted) {
            sum = p.sum;
            weight[k] = p.weight;
            count[k] = p.count;
        } else {
            sum = p;
            weight[k] = static_cast<double>(job.count);
            count[k] = job.count;
        }
        if (count[k] == 0) {
            outcome.omitted_all = true;
        }
        if (is_nan(sum)) {
            outcome.maybe_nan.store(true, std::memory_order_relaxed);
        }
        mean[k] = sum / weight[k];
    };
    if constexpr (Weighted) {
        reduce_axes(operands<2>(job, {job.weights}, {job.weight_strides}), job.axes, First{},
                    first);
    } else {
        reduce_axes(job.x, job.axes, First{}, first);
    }
    // Corrected two-pass algorithm (Chan, Golub and LeVeque, Algorithms for computing the sample
    // variance, 1983, eq. 1.7): the sum of the weighted deviations c is zero in exact arithmetic,
    // and subtracting |c|^2 / sum(w) removes the first-order effect of the rounded mean.
    auto second = [&](std::int64_t i, const DeviationPart<M>& p) {
        auto k = static_cast<std::size_t>(i);
        double ss = p.squares;
        if constexpr (is_complex_v<M>) {
            ss -= std::norm(p.sum) / weight[k];
        } else {
            ss -= p.sum * p.sum / weight[k];
        }
        double denominator = weight[k] - static_cast<double>(job.ddof);
        if (count[k] > 0 && !(denominator > 0)) {
            outcome.too_few = true;
        }
        double var = denominator > 0 ? ss / denominator : std::numeric_limits<double>::quiet_NaN();
        put_result<R>(job, i, std_dev ? std::sqrt(var) : var);
    };
    const char* means = reinterpret_cast<const char*>(mean.data());
    Shape mean_strides = result_strides(job, static_cast<std::int64_t>(sizeof(M)));
    using Second = DeviationPolicy<T, M, Omit, Weighted>;
    if constexpr (Weighted) {
        reduce_axes(operands<3>(job, {means, job.weights}, {mean_strides, job.weight_strides}),
                    job.axes, Second{}, second);
    } else {
        reduce_axes(operands<2>(job, {means}, {mean_strides}), job.axes, Second{}, second);
    }
}

template <class T, bool Omit, bool Weighted>
void log_sum_exp(const Job& job, Outcome& outcome) {
    using R = std::conditional_t<std::is_same_v<T, float>, float, double>;
    std::vector<double> largest(static_cast<std::size_t>(job.outputs));
    reduce_axes(job.x, job.axes, MaxPolicy<T, Omit>{}, [&](std::int64_t i, double m) {
        if (std::isnan(m)) {
            outcome.maybe_nan.store(true, std::memory_order_relaxed);
        }
        largest[static_cast<std::size_t>(i)] = m;
    });
    auto finish = [&](std::int64_t i, double s) {
        double m = largest[static_cast<std::size_t>(i)];
        put_result<R>(job, i,
                      std::isnan(m) ? std::numeric_limits<double>::quiet_NaN() : m + std::log(s));
    };
    const char* base = reinterpret_cast<const char*>(largest.data());
    Shape strides = result_strides(job, static_cast<std::int64_t>(sizeof(double)));
    if constexpr (Weighted) {
        reduce_axes(operands<3>(job, {base, job.weights}, {strides, job.weight_strides}), job.axes,
                    ExpPolicy<T, Omit, true>{}, finish);
    } else {
        reduce_axes(operands<2>(job, {base}, {strides}), job.axes, ExpPolicy<T, Omit, false>{},
                    finish);
    }
}

} // namespace

template <class T>
void reduce_moments(bool lse, bool std_dev, const Job& job, Outcome& outcome) {
    bool weighted = job.weights != nullptr;
    auto go = [&]<bool Omit, bool Weighted>() {
        if constexpr (!is_complex_v<T>) {
            if (lse) {
                log_sum_exp<T, Omit, Weighted>(job, outcome);
                return;
            }
        }
        variance<T, Omit, Weighted>(std_dev, job, outcome);
    };
    if (job.omit) {
        weighted ? go.template operator()<true, true>() : go.template operator()<true, false>();
    } else {
        weighted ? go.template operator()<false, true>() : go.template operator()<false, false>();
    }
}

template void reduce_moments<bool>(bool, bool, const Job&, Outcome&);
template void reduce_moments<std::uint8_t>(bool, bool, const Job&, Outcome&);
template void reduce_moments<std::int32_t>(bool, bool, const Job&, Outcome&);
template void reduce_moments<std::int64_t>(bool, bool, const Job&, Outcome&);
template void reduce_moments<float>(bool, bool, const Job&, Outcome&);
template void reduce_moments<double>(bool, bool, const Job&, Outcome&);
template void reduce_moments<std::complex<float>>(bool, bool, const Job&, Outcome&);
template void reduce_moments<std::complex<double>>(bool, bool, const Job&, Outcome&);

} // namespace pyst::reduce_detail

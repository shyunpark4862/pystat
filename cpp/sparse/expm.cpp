// SPDX-License-Identifier: MIT
/**
 * @file
 * one_norm_estimate and expm_multiply (expm.hpp). Both run serially over products of the
 * operator, so their bits depend only on the operator's products, which do not depend on the
 * thread count.
 */

#include "sparse/expm.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <set>
#include <string>

#include "array/cast.hpp"
#include "base/error.hpp"
#include "linalg/element.hpp"

namespace pyst::sparse {

namespace {

using C = std::complex<double>;
using linalg::detail::conj_of;
using linalg::detail::is_complex;
using linalg::detail::u;

/** y = op(x) for one vector; the lengths are those of the operator. */
template <class T>
using Product = std::function<void(const T* x, T* y)>;

/** Y (rows x t, column-major) = op X (cols x t). */
template <class T>
std::vector<T> block(const Product<T>& op, const std::vector<T>& x, std::int64_t in,
                     std::int64_t out, std::int64_t t) {
    std::vector<T> y(u(out * t));
    for (std::int64_t c = 0; c < t; ++c) {
        op(x.data() + c * in, y.data() + c * out);
    }
    return y;
}

/**
 * The block estimator of Higham and Tisseur (2000), algorithm 2.4 (without its early exit on
 * h[ind_best], see below), for an operator of shape
 * rows x n: the starting block is ones, then Rademacher columns (+-1 with periods 2, 4, ...),
 * normalized, so the estimate draws no random numbers.
 */
template <class T>
double estimate(std::int64_t rows, std::int64_t n, const Product<T>& fwd, const Product<T>& adj,
                std::int64_t t) {
    if (n == 0) {
        return 0;
    }
    auto column_sums = [&](const std::vector<T>& y, std::int64_t len, std::int64_t cols) {
        std::vector<double> s(u(cols), 0.0);
        for (std::int64_t c = 0; c < cols; ++c) {
            for (std::int64_t i = 0; i < len; ++i) {
                s[u(c)] += std::abs(y[u(i + c * len)]);
            }
        }
        return s;
    };
    if (t >= n) {
        std::vector<T> eye(u(n * n), T{});
        for (std::int64_t i = 0; i < n; ++i) {
            eye[u(i + i * n)] = T(1);
        }
        std::vector<double> s = column_sums(block(fwd, eye, n, rows, n), rows, n);
        return *std::max_element(s.begin(), s.end());
    }
    std::vector<T> x(u(n * t));
    std::int64_t bits = 1;
    while ((std::int64_t{1} << bits) < n) {
        ++bits;
    }
    for (std::int64_t c = 0; c < t; ++c) {
        std::int64_t period = c == 0 ? 0 : std::int64_t{1} << ((c - 1) % bits);
        for (std::int64_t i = 0; i < n; ++i) {
            double sign = c == 0 || (i / period) % 2 == 0 ? 1.0 : -1.0;
            x[u(i + c * n)] = T(sign / static_cast<double>(n));
        }
    }
    std::set<std::int64_t> history;
    std::vector<std::int64_t> ind; // the unit vectors in x's columns (after the first step)
    std::vector<double> old_signs;
    double est_old = 0, est = 0;
    for (int k = 1; k <= 5; ++k) {
        std::vector<T> y = block(fwd, x, n, rows, t);
        std::vector<double> sums = column_sums(y, rows, t);
        auto j =
            static_cast<std::int64_t>(std::max_element(sums.begin(), sums.end()) - sums.begin());
        est = sums[u(j)];
        if (k >= 2 && est <= est_old) {
            est = est_old;
            break;
        }
        est_old = est;
        std::vector<T> s(y.size());
        for (std::size_t i = 0; i < y.size(); ++i) {
            double m = std::abs(y[i]);
            if constexpr (is_complex_v<T>) {
                s[i] = m == 0 ? T(1) : y[i] / m;
            } else {
                s[i] = y[i] >= 0 ? 1.0 : -1.0;
            }
        }
        if constexpr (!is_complex_v<T>) {
            // Every column of s parallel to a column of the previous signs: no new information.
            if (!old_signs.empty()) {
                bool all_parallel = true;
                for (std::int64_t c = 0; c < t && all_parallel; ++c) {
                    bool found = false;
                    for (std::int64_t q = 0; q < t && !found; ++q) {
                        double dot = 0;
                        for (std::int64_t i = 0; i < rows; ++i) {
                            dot += s[u(i + c * rows)] * old_signs[u(i + q * rows)];
                        }
                        found = std::abs(dot) == static_cast<double>(rows);
                    }
                    all_parallel = found;
                }
                if (all_parallel) {
                    break;
                }
            }
            old_signs = s;
        }
        std::vector<T> z = block(adj, s, rows, n, t);
        std::vector<double> h(u(n), 0.0);
        for (std::int64_t i = 0; i < n; ++i) {
            for (std::int64_t c = 0; c < t; ++c) {
                h[u(i)] = std::max(h[u(i)], std::abs(z[u(i + c * n)]));
            }
        }
        // The published algorithm stops here when max(h) is h[ind_best]; that exit saves one
        // block of products but stopped at 80% of the norm on test matrices, so it is omitted:
        // the estimate only grows, and stays below the norm.
        // The indices by decreasing h, ties in increasing order. Only the first ones are read:
        // the fresh ones come within t + |history| places and the rest of ind within t more,
        // so a partial sort of those places gives the order a full stable sort would.
        std::vector<std::int64_t> order(u(n));
        std::iota(order.begin(), order.end(), 0);
        auto first = std::min(n, 2 * t + static_cast<std::int64_t>(history.size()));
        std::partial_sort(order.begin(), order.begin() + first, order.end(),
                          [&](std::int64_t a, std::int64_t b) {
                              return h[u(a)] > h[u(b)] || (h[u(a)] == h[u(b)] && a < b);
                          });
        order.resize(u(first));
        std::vector<std::int64_t> fresh;
        for (std::int64_t i : order) {
            if (!history.contains(i)) {
                fresh.push_back(i);
                if (static_cast<std::int64_t>(fresh.size()) == t) {
                    break;
                }
            }
        }
        if (fresh.empty()) {
            break;
        }
        history.insert(fresh.begin(), fresh.end());
        ind = fresh;
        for (std::int64_t i : order) {
            if (static_cast<std::int64_t>(ind.size()) == t) {
                break;
            }
            if (std::find(ind.begin(), ind.end(), i) == ind.end()) {
                ind.push_back(i);
            }
        }
        std::fill(x.begin(), x.end(), T{});
        for (std::int64_t c = 0; c < t; ++c) {
            x[u(ind[u(c)] + c * n)] = T(1);
        }
    }
    return est;
}

// theta_m of Al-Mohy and Higham (2011), table 3.1, for a backward error of 2^-53.
constexpr std::pair<int, double> kTheta[] = {
    {1, 2.29e-16}, {2, 2.58e-8},  {3, 1.39e-5},  {4, 3.40e-4},  {5, 2.40e-3},  {6, 9.07e-3},
    {7, 2.38e-2},  {8, 5.00e-2},  {9, 8.96e-2},  {10, 1.44e-1}, {11, 2.14e-1}, {12, 3.00e-1},
    {13, 4.00e-1}, {14, 5.14e-1}, {15, 6.41e-1}, {16, 7.81e-1}, {17, 9.31e-1}, {18, 1.09},
    {19, 1.26},    {20, 1.44},    {21, 1.62},    {22, 1.82},    {23, 2.01},    {24, 2.22},
    {25, 2.43},    {26, 2.64},    {27, 2.86},    {28, 3.08},    {29, 3.31},    {30, 3.54},
    {35, 4.7},     {40, 6.0},     {45, 7.2},     {50, 8.5},     {55, 9.9},
};
constexpr int kMMax = 55;
constexpr int kPMax = 8;

double theta(int m) {
    for (const auto& [mm, th] : kTheta) {
        if (mm == m) {
            return th;
        }
    }
    return 0;
}

/** m and s of Al-Mohy and Higham's fragment 3.1 for t a, with `power_norm(p)` ~ ||a^p||_1. */
std::pair<int, std::int64_t> degree_and_steps(double t, double norm1,
                                              const std::function<double(int)>& power_norm) {
    double scaled = norm1 * std::abs(t);
    if (scaled == 0) {
        return {0, 1};
    }
    auto steps = [](double alpha, double th) {
        return static_cast<std::int64_t>(std::ceil(alpha / th));
    };
    double bound = 2.0 * kPMax * (kPMax + 3) / kMMax * theta(kMMax);
    if (scaled <= bound) {
        std::pair<std::int64_t, int> best{-1, 0};
        for (const auto& [m, th] : kTheta) {
            std::pair<std::int64_t, int> cost{m * steps(scaled, th), m};
            if (best.first < 0 || cost < best) {
                best = cost;
            }
        }
        int m = best.second;
        return {m, std::max<std::int64_t>(1, steps(scaled, theta(m)))};
    }
    std::vector<double> d(kPMax + 2, 0.0);
    for (int p = 2; p <= kPMax + 1; ++p) {
        d[u(p)] = std::pow(power_norm(p), 1.0 / p) * std::abs(t);
    }
    std::pair<std::int64_t, int> best{-1, 0};
    double best_alpha = 0;
    for (int p = 2; p <= kPMax; ++p) {
        double alpha = std::max(d[u(p)], d[u(p + 1)]);
        for (const auto& [m, th] : kTheta) {
            if (p * (p - 1) - 1 <= m && m <= kMMax) {
                std::pair<std::int64_t, int> cost{m * steps(alpha, th), m};
                if (best.first < 0 || cost < best) {
                    best = cost;
                    best_alpha = alpha;
                }
            }
        }
    }
    int m = best.second;
    return {m, std::max<std::int64_t>(1, steps(best_alpha, theta(m)))};
}

template <class T>
double inf_norm(const std::vector<T>& x) {
    double m = 0;
    for (const T& v : x) {
        m = std::max(m, std::abs(v));
    }
    return m;
}

template <class T>
NDArray run(const linalg::Operator& a, const NDArray& b, double t0,
            const std::vector<double>* times, const ExpmShift& shift, DType out) {
    DType d = dtype_of<T>();
    std::int64_t n = a.cols;
    std::int64_t k = b.ndim() == 2 ? b.shape()[1] : 1;
    linalg::LinearMap map = a.realize(d, a.has_adjoint);
    T mu{};
    if constexpr (is_complex_v<T>) {
        mu = shift.mu;
    } else {
        mu = shift.mu.real();
    }
    Product<T> fwd = [&](const T* x, T* y) {
        map.apply(x, y);
        if (mu != T{}) {
            for (std::int64_t i = 0; i < n; ++i) {
                y[i] -= mu * x[i];
            }
        }
    };
    Product<T> adj = [&](const T* x, T* y) {
        map.apply_adjoint(x, y);
        if (mu != T{}) {
            for (std::int64_t i = 0; i < n; ++i) {
                y[i] -= conj_of(mu) * x[i];
            }
        }
    };
    double norm1 = shift.norm1 ? *shift.norm1 : estimate<T>(n, n, fwd, adj, 2);
    auto power_norm = [&](int p) {
        Product<T> pf = [&](const T* x, T* y) {
            std::vector<T> w(x, x + n);
            for (int q = 0; q < p; ++q) {
                fwd(w.data(), y);
                std::copy(y, y + n, w.begin());
            }
        };
        Product<T> pa = [&](const T* x, T* y) {
            std::vector<T> w(x, x + n);
            for (int q = 0; q < p; ++q) {
                adj(w.data(), y);
                std::copy(y, y + n, w.begin());
            }
        };
        return estimate<T>(n, n, pf, pa, 2);
    };
    // b as column-major n x k.
    WarningFlags ignored;
    NDArray bc = cast(b.c_contiguous() ? b : b.copy(), d, ignored);
    const T* bp = reinterpret_cast<const T*>(bc.data());
    std::vector<T> x(u(n * k));
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t c = 0; c < k; ++c) {
            x[u(i + c * n)] = bp[i * k + c];
        }
    }
    auto step = [&](std::vector<T> f, double t) {
        auto [m, s] = degree_and_steps(t, norm1, power_norm);
        const double tol = std::ldexp(1.0, -53);
        T eta = mu != T{} ? static_cast<T>(std::exp(t * mu / static_cast<double>(s))) : T(1);
        std::vector<T> bb = f, next(f.size());
        for (std::int64_t q = 0; q < s; ++q) {
            double c1 = inf_norm(bb);
            for (int j = 1; j <= m; ++j) {
                for (std::int64_t c = 0; c < k; ++c) {
                    fwd(bb.data() + c * n, next.data() + c * n);
                }
                double scale = t / static_cast<double>(s * j);
                for (std::size_t i = 0; i < bb.size(); ++i) {
                    bb[i] = next[i] * scale;
                    f[i] += bb[i];
                }
                double c2 = inf_norm(bb);
                if (c1 + c2 <= tol * inf_norm(f)) {
                    break;
                }
                c1 = c2;
            }
            for (T& v : f) {
                v *= eta;
            }
            bb = f;
        }
        return f;
    };
    auto emit = [&](const std::vector<T>& f, T* dst) {
        for (std::int64_t i = 0; i < n; ++i) {
            for (std::int64_t c = 0; c < k; ++c) {
                dst[i * k + c] = f[u(i + c * n)];
            }
        }
    };
    if (!times) {
        NDArray r = NDArray::allocate(d, b.shape());
        emit(step(x, t0), reinterpret_cast<T*>(r.data()));
        return cast(r, out, ignored);
    }
    auto count = static_cast<std::int64_t>(times->size());
    Shape shape{count};
    shape.insert(shape.end(), b.shape().begin(), b.shape().end());
    NDArray r = NDArray::allocate(d, shape);
    std::vector<std::int64_t> order(u(count));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::int64_t p, std::int64_t q) {
        return (*times)[u(p)] < (*times)[u(q)];
    });
    std::vector<T> current = x;
    double now = 0;
    for (std::int64_t i : order) {
        double ti = (*times)[u(i)];
        if (ti != now) {
            current = step(current, ti - now);
            now = ti;
        }
        emit(current, reinterpret_cast<T*>(r.data()) + i * n * k);
    }
    return cast(r, out, ignored);
}

} // namespace

double one_norm_estimate(const linalg::Operator& a, std::int64_t blocks) {
    if (blocks < 1) {
        throw ValueError("one_norm_estimate: blocks must be at least 1, got " +
                         std::to_string(blocks) + "; pass blocks >= 1");
    }
    if (!a.has_adjoint) {
        throw TypeError("one_norm_estimate: the LinearOperator needs its rmatvec; give it an "
                        "rmatvec, or pass a sparse matrix");
    }
    bool cx = is_complex(a.dtype);
    linalg::LinearMap map = a.realize(cx ? DType::Complex128 : DType::Float64, true);
    auto go = [&]<class T>() {
        Product<T> f = [&](const T* x, T* y) {
            map.apply(x, y);
        };
        Product<T> h = [&](const T* x, T* y) {
            map.apply_adjoint(x, y);
        };
        return estimate<T>(a.rows, a.cols, f, h, blocks);
    };
    return cx ? go.template operator()<C>() : go.template operator()<double>();
}

NDArray expm_multiply(const linalg::Operator& a, const NDArray& b, double t,
                      const std::vector<double>* times, const ExpmShift& shift, DType out) {
    if (a.rows != a.cols) {
        throw ValueError("expm_multiply: a must be square, got (" + std::to_string(a.rows) + ", " +
                         std::to_string(a.cols) + "); pass an n x n operator");
    }
    if (b.ndim() != 1 && b.ndim() != 2) {
        throw TypeError("expm_multiply: b must be a one- or two-dimensional pystat.ndarray; pass "
                        "b of shape (n,) or (n, k)");
    }
    if (b.shape()[0] != a.cols) {
        throw ValueError("expm_multiply: b has " + std::to_string(b.shape()[0]) + " rows, a has " +
                         std::to_string(a.cols) + "; pass b with " + std::to_string(a.cols) +
                         " rows");
    }
    if (!std::isfinite(t) || (times && !std::all_of(times->begin(), times->end(),
                                                    [](double v) { return std::isfinite(v); }))) {
        throw ValueError("expm_multiply: t must be finite; pass finite times");
    }
    if (!shift.norm1 && !a.has_adjoint) {
        throw TypeError("expm_multiply: the LinearOperator needs its rmatvec (for the 1-norm "
                        "estimate); give it an rmatvec, or pass a sparse matrix");
    }
    bool cx = is_complex(a.dtype) || is_complex(b.dtype()) || shift.mu.imag() != 0;
    return cx ? run<C>(a, b, t, times, shift, out) : run<double>(a, b, t, times, shift, out);
}

} // namespace pyst::sparse

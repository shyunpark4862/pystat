// SPDX-License-Identifier: MIT
/**
 * @file
 * CG, MINRES (Paige and Saunders 1975), restarted GMRES (Saad and Schultz 1986) and BiCGSTAB
 * (van der Vorst 1992), the last two preconditioned on the right, and LSMR (Fong and Saunders
 * 2011). Inner products are pairwise sums over fixed blocks combined in order, so iterates do
 * not depend on the thread count.
 */

#include "sparse/iterative.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <vector>

#include "array/cast.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "sparse/factor_detail.hpp"

namespace pyst::sparse {

namespace {

using namespace detail;

template <class T>
using R = lp::Real<T>;

constexpr std::int64_t kDotBlock = std::int64_t{1} << 14;

/** sum over i of conj(x_i) y_i: pairwise within blocks, blocks combined in order. */
template <class T>
T dot(const std::vector<T>& x, const std::vector<T>& y) {
    auto n = static_cast<std::int64_t>(x.size());
    std::int64_t blocks = (n + kDotBlock - 1) / kDotBlock;
    std::vector<T> part(u(std::max<std::int64_t>(blocks, 1)), T{});
    auto block = [&](std::int64_t b) {
        std::int64_t lo = b * kDotBlock, hi = std::min(n, lo + kDotBlock);
        // Pairwise in eight lanes.
        T acc[8] = {};
        std::int64_t i = lo;
        for (; i + 8 <= hi; i += 8) {
            for (int l = 0; l < 8; ++l) {
                acc[l] += conj_of(x[u(i + l)]) * y[u(i + l)];
            }
        }
        for (; i < hi; ++i) {
            acc[0] += conj_of(x[u(i)]) * y[u(i)];
        }
        part[u(b)] =
            ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    };
    if (blocks >= 16) {
        parallel_for(blocks, block);
    } else {
        for (std::int64_t b = 0; b < blocks; ++b) {
            block(b);
        }
    }
    T s{};
    for (const T& v : part) {
        s += v;
    }
    return s;
}

template <class T>
R<T> norm2(const std::vector<T>& x) {
    R<T> direct = std::sqrt(std::real(dot(x, x)));
    if (std::isfinite(direct) && direct > std::sqrt(std::numeric_limits<R<T>>::min()) /
                                              std::numeric_limits<R<T>>::epsilon()) {
        return direct;
    }
    // Scaled against overflow and underflow: the largest magnitude, then the sum of squares of
    // the ratios.
    R<T> scale = 0;
    for (const T& v : x) {
        auto m = static_cast<R<T>>(std::abs(v));
        if (std::isnan(m)) {
            return m; // NaN propagates: a NaN residual never counts as converged
        }
        scale = std::max(scale, m);
    }
    if (scale == 0 || !std::isfinite(scale)) {
        return scale;
    }
    std::vector<T> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        y[i] = x[i] / scale;
    }
    return scale * std::sqrt(std::real(dot(y, y)));
}

/** y += a x */
template <class T>
void axpy(T a, const std::vector<T>& x, std::vector<T>& y) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        y[i] += a * x[i];
    }
}

template <class T>
NDArray to_array(const std::vector<T>& v, DType d) {
    NDArray a = NDArray::allocate(d, {static_cast<std::int64_t>(v.size())});
    std::memcpy(a.data(), v.data(), v.size() * sizeof(T));
    return a;
}

/** Apply f to v and bring the result into dtype d with the expected length. */
template <class T>
std::vector<T> call(const std::function<NDArray(const NDArray&)>& f, const std::vector<T>& v,
                    DType d, std::int64_t length, const char* function) {
    NDArray r = f(to_array(v, d));
    if (r.ndim() != 1 || r.size() != length) {
        throw ValueError(std::string(function) + ": the operator returned " +
                         std::to_string(r.size()) + " values in " + std::to_string(r.ndim()) +
                         " dimensions; expected a one-dimensional array of " +
                         std::to_string(length));
    }
    bool complex_out = r.dtype() == DType::Complex64 || r.dtype() == DType::Complex128;
    if (complex_out && !kIsComplex<T>) {
        throw TypeError(std::string(function) +
                        ": the operator returned complex values for a real problem; give the "
                        "operator a complex dtype");
    }
    WarningFlags ignored;
    NDArray c = r.dtype() == d && r.c_contiguous() ? r : cast(r, d, ignored);
    std::vector<T> out(u(length));
    std::memcpy(out.data(), c.data(), out.size() * sizeof(T));
    return out;
}

template <class T>
std::vector<T> from_array(const NDArray& a, DType d) {
    WarningFlags ignored;
    NDArray c =
        a.dtype() == d && a.c_contiguous() ? a : cast(a.c_contiguous() ? a : a.copy(), d, ignored);
    std::vector<T> v(u(a.size()));
    std::memcpy(v.data(), c.data(), v.size() * sizeof(T));
    return v;
}

/** y = a x (conj(a) x for `conjugate`) for a CSR matrix of dtype T: rows in parallel blocks,
 * one thread per row. */
template <class T>
void spmv(const SparseMatrix& a, const T* x, T* y, bool conjugate) {
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    const T* v = reinterpret_cast<const T*>(a.data.data());
    auto rows = [&](std::int64_t lo, std::int64_t hi) {
        for (std::int64_t i = lo; i < hi; ++i) {
            T s{};
            if (conjugate) {
                for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                    s += conj_of(v[t]) * x[ix[t]];
                }
            } else {
                for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                    s += v[t] * x[ix[t]];
                }
            }
            y[i] = s;
        }
    };
    std::int64_t work = a.nnz() + a.rows;
    if (work < (std::int64_t{1} << 16)) {
        rows(0, a.rows);
        return;
    }
    std::int64_t per = std::max<std::int64_t>(1, (std::int64_t{1} << 15) * a.rows / work);
    parallel_for((a.rows + per - 1) / per,
                 [&](std::int64_t b) { rows(b * per, std::min(a.rows, (b + 1) * per)); });
}

/** A sparse operator as CSR matrices of a and of a^T in the computation dtype. */
struct Inline {
    std::optional<SparseMatrix> a;
    std::optional<SparseMatrix> at;
};

Inline inline_of(const Operator& op, DType d, bool adjoint) {
    Inline out;
    if (!op.matrix) {
        return out;
    }
    WarningFlags ignored;
    auto prepare = [&](SparseMatrix m) {
        if (!m.csr) {
            m = asformat(m, true);
        }
        if (m.dtype() != d) {
            m = astype(m, d, ignored);
        }
        return m;
    };
    out.a = prepare(*op.matrix);
    if (adjoint) {
        out.at = prepare(op.matrix->transposed());
    }
    return out;
}

template <class T>
struct Problem {
    const Operator& a;
    const Operator* m;
    DType d;
    std::int64_t n;
    const char* function;
    const Inline* fast = nullptr;
    std::vector<T> A(const std::vector<T>& v) const {
        if (fast && fast->a) {
            std::vector<T> y(u(a.rows));
            spmv(*fast->a, v.data(), y.data(), false);
            return y;
        }
        return call(a.apply, v, d, a.rows, function);
    }
    std::vector<T> AH(const std::vector<T>& v) const {
        if (fast && fast->at) {
            std::vector<T> y(u(a.cols));
            spmv(*fast->at, v.data(), y.data(), true);
            return y;
        }
        return call(a.adjoint, v, d, a.cols, function);
    }
    std::vector<T> M(const std::vector<T>& v) const {
        return m ? call(m->apply, v, d, n, function) : v;
    }
    std::vector<T> residual(const std::vector<T>& b, const std::vector<T>& x) const {
        std::vector<T> r = A(x);
        for (std::size_t i = 0; i < r.size(); ++i) {
            r[i] = b[i] - r[i];
        }
        return r;
    }
};

template <class T>
void cg(const Problem<T>& p, const std::vector<T>& b, std::vector<T>& x, R<T> tol,
        std::int64_t max_iter, std::int64_t& it) {
    std::vector<T> r = p.residual(b, x);
    if (norm2(r) <= tol) {
        return;
    }
    std::vector<T> z = p.M(r);
    std::vector<T> d = z;
    T rz = dot(r, z);
    for (it = 1; it <= max_iter; ++it) {
        std::vector<T> ad = p.A(d);
        T alpha = rz / dot(d, ad);
        axpy(alpha, d, x);
        axpy(-alpha, ad, r);
        if (norm2(r) <= tol) {
            return;
        }
        z = p.M(r);
        T rz_new = dot(r, z);
        T beta = rz_new / rz;
        for (std::size_t i = 0; i < d.size(); ++i) {
            d[i] = z[i] + beta * d[i];
        }
        rz = rz_new;
    }
    it = max_iter;
}

template <class T>
void minres(const Problem<T>& p, const std::vector<T>& b, std::vector<T>& x, R<T> tol,
            std::int64_t max_iter, std::int64_t& it) {
    using Rl = R<T>;
    std::vector<T> r1 = p.residual(b, x);
    std::vector<T> y = p.M(r1);
    Rl beta1 = std::sqrt(std::max(Rl(0), std::real(dot(r1, y))));
    if (beta1 == 0) {
        return;
    }
    std::vector<T> r2 = r1;
    std::vector<T> w(x.size(), T{}), w1(x.size(), T{}), w2(x.size(), T{});
    Rl oldb = 0, beta = beta1, dbar = 0, epsln = 0, phibar = beta1, cs = -1, sn = 0;
    for (it = 1; it <= max_iter; ++it) {
        std::vector<T> v(y.size());
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = y[i] / beta;
        }
        y = p.A(v);
        if (it >= 2) {
            axpy(T(-beta / oldb), r1, y);
        }
        Rl alfa = std::real(dot(v, y));
        axpy(T(-alfa / beta), r2, y);
        r1 = r2;
        r2 = y;
        y = p.M(r2);
        oldb = beta;
        beta = std::sqrt(std::max(Rl(0), std::real(dot(r2, y))));
        Rl oldeps = epsln;
        Rl delta = cs * dbar + sn * alfa;
        Rl gbar = sn * dbar - cs * alfa;
        epsln = sn * beta;
        dbar = -cs * beta;
        Rl gamma = std::max(std::hypot(gbar, beta), std::numeric_limits<Rl>::min());
        cs = gbar / gamma;
        sn = beta / gamma;
        Rl phi = cs * phibar;
        phibar = sn * phibar;
        w1 = w2;
        w2 = w;
        for (std::size_t i = 0; i < w.size(); ++i) {
            w[i] = (v[i] - T(oldeps) * w1[i] - T(delta) * w2[i]) / T(gamma);
        }
        axpy(T(phi), w, x);
        // phibar estimates the residual in the preconditioner's norm: confirm with the true one.
        if (phibar <= tol || beta == 0) {
            if (norm2(p.residual(b, x)) <= tol || beta == 0) {
                return;
            }
        }
    }
    it = max_iter;
}

/** A plane rotation that zeroes b in (a, b): c real, s complex. */
template <class T>
void rotation(T a, T b, R<T>& c, T& s) {
    using Rl = R<T>;
    Rl aa = std::abs(a), bb = std::abs(b);
    if (bb == 0) {
        c = 1;
        s = T{};
        return;
    }
    if (aa == 0) {
        c = 0;
        s = conj_of(b) / T(bb);
        return;
    }
    Rl norm = std::hypot(aa, bb);
    c = aa / norm;
    s = (a / T(aa)) * conj_of(b) / T(norm);
}

template <class T>
void gmres(const Problem<T>& p, const std::vector<T>& b, std::vector<T>& x, R<T> tol,
           std::int64_t max_iter, std::int64_t restart, std::int64_t& it) {
    using Rl = R<T>;
    it = 0;
    std::vector<T> r = p.residual(b, x);
    Rl beta = norm2(r);
    while (beta > tol && it < max_iter) {
        std::int64_t m = restart;
        std::vector<std::vector<T>> V(u(m + 1)), Z(u(m));
        std::vector<T> H(u((m + 1) * m), T{}), g(u(m + 1), T{});
        std::vector<Rl> cs(u(m));
        std::vector<T> sn(u(m));
        V[0].resize(r.size());
        for (std::size_t i = 0; i < r.size(); ++i) {
            V[0][i] = r[i] / beta;
        }
        g[0] = beta;
        std::int64_t j = 0;
        for (; j < m && it < max_iter; ++j) {
            ++it;
            Z[u(j)] = p.M(V[u(j)]);
            std::vector<T> w = p.A(Z[u(j)]);
            for (std::int64_t i = 0; i <= j; ++i) {
                T h = dot(V[u(i)], w);
                H[u(i + j * (m + 1))] = h;
                axpy(-h, V[u(i)], w);
            }
            Rl hn = norm2(w);
            H[u(j + 1 + j * (m + 1))] = hn;
            V[u(j + 1)].resize(w.size());
            if (hn > 0) {
                for (std::size_t i = 0; i < w.size(); ++i) {
                    V[u(j + 1)][i] = w[i] / hn;
                }
            }
            for (std::int64_t i = 0; i < j; ++i) {
                T h0 = H[u(i + j * (m + 1))], h1 = H[u(i + 1 + j * (m + 1))];
                H[u(i + j * (m + 1))] = T(cs[u(i)]) * h0 + sn[u(i)] * h1;
                H[u(i + 1 + j * (m + 1))] = -conj_of(sn[u(i)]) * h0 + T(cs[u(i)]) * h1;
            }
            rotation(H[u(j + j * (m + 1))], H[u(j + 1 + j * (m + 1))], cs[u(j)], sn[u(j)]);
            T h0 = H[u(j + j * (m + 1))], h1 = H[u(j + 1 + j * (m + 1))];
            H[u(j + j * (m + 1))] = T(cs[u(j)]) * h0 + sn[u(j)] * h1;
            H[u(j + 1 + j * (m + 1))] = T{};
            T g0 = g[u(j)];
            g[u(j)] = T(cs[u(j)]) * g0;
            g[u(j + 1)] = -conj_of(sn[u(j)]) * g0;
            if (std::abs(g[u(j + 1)]) <= tol || hn == 0) {
                ++j;
                break;
            }
        }
        // y = H^{-1} g on the leading j x j block; x += Z y.
        std::vector<T> yv(u(j));
        for (std::int64_t i = j - 1; i >= 0; --i) {
            T s = g[u(i)];
            for (std::int64_t k = i + 1; k < j; ++k) {
                s -= H[u(i + k * (m + 1))] * yv[u(k)];
            }
            yv[u(i)] = s / H[u(i + i * (m + 1))];
        }
        for (std::int64_t i = 0; i < j; ++i) {
            axpy(yv[u(i)], Z[u(i)], x);
        }
        r = p.residual(b, x);
        beta = norm2(r);
    }
}

template <class T>
void bicgstab(const Problem<T>& p, const std::vector<T>& b, std::vector<T>& x, R<T> tol,
              std::int64_t max_iter, std::int64_t& it) {
    std::vector<T> r = p.residual(b, x);
    if (norm2(r) <= tol) {
        return;
    }
    std::vector<T> rhat = r, v(r.size(), T{}), pv(r.size(), T{});
    T rho = 1, alpha = 1, omega = 1;
    for (it = 1; it <= max_iter; ++it) {
        T rho_new = dot(rhat, r);
        if (rho_new == T{}) {
            return; // breakdown: the caller reports the true residual
        }
        T beta = (rho_new / rho) * (alpha / omega);
        for (std::size_t i = 0; i < pv.size(); ++i) {
            pv[i] = r[i] + beta * (pv[i] - omega * v[i]);
        }
        std::vector<T> phat = p.M(pv);
        v = p.A(phat);
        alpha = rho_new / dot(rhat, v);
        std::vector<T> s = r;
        axpy(-alpha, v, s);
        if (norm2(s) <= tol) {
            axpy(alpha, phat, x);
            return;
        }
        std::vector<T> shat = p.M(s);
        std::vector<T> t = p.A(shat);
        T tt = dot(t, t);
        omega = tt == T{} ? T{} : dot(t, s) / tt;
        axpy(alpha, phat, x);
        axpy(omega, shat, x);
        r = s;
        axpy(-omega, t, r);
        if (norm2(r) <= tol || omega == T{}) {
            return;
        }
        rho = rho_new;
    }
    it = max_iter;
}

DType compute_dtype(DType a, DType b) {
    DType d = promote(a, b).value_or(DType::Float64);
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

double default_rtol(DType d) {
    return d == DType::Float32 || d == DType::Complex64
               ? std::sqrt(static_cast<double>(std::numeric_limits<float>::epsilon()))
               : std::sqrt(std::numeric_limits<double>::epsilon());
}

} // namespace

IterativeResult iterative_solve(const Operator& a, const NDArray& b, const IterativeOptions& o) {
    const char* function = "iterative_solve";
    if (o.method != "cg" && o.method != "minres" && o.method != "gmres" && o.method != "bicgstab") {
        throw ValueError("iterative_solve: method must be \"cg\", \"minres\", \"gmres\" or "
                         "\"bicgstab\", got \"" +
                         o.method + "\"");
    }
    if (a.rows != a.cols) {
        throw ValueError("iterative_solve: the operator must be square, got (" +
                         std::to_string(a.rows) + ", " + std::to_string(a.cols) +
                         "); use iterative_least_squares");
    }
    if (b.ndim() != 1 || b.size() != a.rows) {
        throw ValueError("iterative_solve: b must be one-dimensional with " +
                         std::to_string(a.rows) + " values");
    }
    if (o.restart && o.method != "gmres") {
        throw ValueError("iterative_solve: restart applies to method=\"gmres\" only");
    }
    if (o.restart && *o.restart < 1) {
        throw ValueError("iterative_solve: restart must be positive");
    }
    DType d = compute_dtype(a.dtype, b.dtype());
    if (o.preconditioner) {
        d = compute_dtype(d, o.preconditioner->dtype);
    }
    std::int64_t n = a.rows;
    double rtol = o.rtol.value_or(default_rtol(d));
    if (!(rtol >= 0) || !(o.atol >= 0)) {
        throw ValueError("iterative_solve: rtol and atol must be non-negative");
    }
    std::int64_t max_iter = o.max_iter.value_or(std::max<std::int64_t>(1000, 10 * n));
    if (max_iter < 0) {
        throw ValueError("iterative_solve: max_iter must not be negative");
    }
    if (o.x0.buffer() && o.x0.size() != n) {
        throw ValueError("iterative_solve: x0 must have " + std::to_string(n) + " values");
    }
    IterativeResult out;
    Inline fast = inline_of(a, d, false);
    visit_float(d, [&]<class T>() {
        Problem<T> p{a, o.preconditioner, d, n, function, &fast};
        std::vector<T> bv = from_array<T>(b, d);
        std::vector<T> x = o.x0.buffer() ? from_array<T>(o.x0, d) : std::vector<T>(u(n), T{});
        R<T> bnorm = norm2(bv);
        auto tol = static_cast<R<T>>(std::max(rtol * static_cast<double>(bnorm), o.atol));
        std::int64_t it = 0;
        if (o.method == "cg") {
            cg(p, bv, x, tol, max_iter, it);
        } else if (o.method == "minres") {
            minres(p, bv, x, tol, max_iter, it);
        } else if (o.method == "gmres") {
            gmres(p, bv, x, tol, max_iter,
                  std::min<std::int64_t>(o.restart.value_or(50), std::max<std::int64_t>(n, 1)), it);
        } else {
            bicgstab(p, bv, x, tol, max_iter, it);
        }
        R<T> res = norm2(p.residual(bv, x));
        out.x = to_array(x, d);
        out.iterations = it;
        out.residual_norm = static_cast<double>(res);
        out.converged = res <= tol;
    });
    return out;
}

namespace {

/** (c, s, r) with c a - s b = 0 ... the symmetric plane rotation of LSMR: [c s; -s c][a; b] =
 * [r; 0]. */
template <class Rl>
void sym_ortho(Rl a, Rl b, Rl& c, Rl& s, Rl& r) {
    if (b == 0) {
        c = a >= 0 ? Rl(1) : Rl(-1);
        s = 0;
        r = std::abs(a);
    } else if (a == 0) {
        c = 0;
        s = b >= 0 ? Rl(1) : Rl(-1);
        r = std::abs(b);
    } else if (std::abs(b) > std::abs(a)) {
        Rl tau = a / b;
        s = (b >= 0 ? Rl(1) : Rl(-1)) / std::sqrt(1 + tau * tau);
        c = s * tau;
        r = b / s;
    } else {
        Rl tau = b / a;
        c = (a >= 0 ? Rl(1) : Rl(-1)) / std::sqrt(1 + tau * tau);
        s = c * tau;
        r = a / c;
    }
}

} // namespace

IterativeResult lsmr(const Operator& a, const NDArray& b, double damp,
                     std::optional<double> rtol_in, std::optional<double> normal_rtol_in,
                     std::optional<std::int64_t> max_iter_in, const NDArray& x0) {
    const char* function = "iterative_least_squares";
    if (!a.adjoint) {
        throw TypeError("iterative_least_squares: the operator needs its adjoint; give the "
                        "LinearOperator an rmatvec");
    }
    if (b.ndim() != 1 || b.size() != a.rows) {
        throw ValueError("iterative_least_squares: b must be one-dimensional with " +
                         std::to_string(a.rows) + " values");
    }
    if (!(damp >= 0)) {
        throw ValueError("iterative_least_squares: damp must be non-negative");
    }
    DType d = compute_dtype(a.dtype, b.dtype());
    // In Fong and Saunders' notation btol is rtol and atol is normal_rtol.
    double atol = normal_rtol_in.value_or(default_rtol(d));
    double btol = rtol_in.value_or(default_rtol(d));
    if (!(atol >= 0) || !(btol >= 0)) {
        throw ValueError("iterative_least_squares: rtol and normal_rtol must be non-negative");
    }
    std::int64_t n = a.cols;
    std::int64_t max_iter =
        max_iter_in.value_or(std::max<std::int64_t>(1000, 10 * std::min(a.rows, a.cols)));
    if (x0.buffer() && x0.size() != n) {
        throw ValueError("iterative_least_squares: x0 must have " + std::to_string(n) + " values");
    }
    IterativeResult out;
    Inline fast = inline_of(a, d, true);
    visit_float(d, [&]<class T>() {
        using Rl = R<T>;
        Problem<T> p{a, nullptr, d, n, function, &fast};
        std::vector<T> bv = from_array<T>(b, d);
        std::vector<T> x0v = x0.buffer() ? from_array<T>(x0, d) : std::vector<T>(u(n), T{});
        std::vector<T> u_ = x0.buffer() ? p.residual(bv, x0v) : bv;
        Rl normb = norm2(bv);
        if (normb == 0) {
            // b = 0: x = 0 minimizes the (damped) residual exactly, whatever x0 is.
            out.x = to_array(std::vector<T>(u(n), T{}), d);
            out.converged = true;
            return;
        }
        Rl beta = norm2(u_);
        std::vector<T> x(u(n), T{});
        std::int64_t itn = 0;
        bool converged = false;
        auto damp_r = static_cast<Rl>(damp);
        if (beta > 0) {
            for (T& v : u_) {
                v /= beta;
            }
            std::vector<T> v = p.AH(u_);
            Rl alpha = norm2(v);
            if (alpha > 0) {
                for (T& e : v) {
                    e /= alpha;
                }
            }
            Rl zetabar = alpha * beta, alphabar = alpha, rho = 1, rhobar = 1, cbar = 1, sbar = 0;
            std::vector<T> h = v, hbar(u(n), T{});
            Rl betadd = beta, betad = 0, rhodold = 1, tautildeold = 0, thetatilde = 0, zeta = 0,
               dd = 0;
            Rl normA2 = alpha * alpha, maxrbar = 0, minrbar = std::numeric_limits<Rl>::max();
            Rl normr = beta;
            Rl normar = alpha * beta;
            if (normar == 0) {
                converged = true;
            }
            const Rl ctol = std::numeric_limits<Rl>::epsilon();
            while (!converged && itn < max_iter) {
                ++itn;
                std::vector<T> av = p.A(v);
                for (std::size_t i = 0; i < av.size(); ++i) {
                    u_[i] = av[i] - T(alpha) * u_[i];
                }
                beta = norm2(u_);
                if (beta > 0) {
                    for (T& e : u_) {
                        e /= beta;
                    }
                    std::vector<T> ahu = p.AH(u_);
                    for (std::size_t i = 0; i < ahu.size(); ++i) {
                        v[i] = ahu[i] - T(beta) * v[i];
                    }
                    alpha = norm2(v);
                    if (alpha > 0) {
                        for (T& e : v) {
                            e /= alpha;
                        }
                    }
                }
                Rl chat, shat, alphahat;
                sym_ortho(alphabar, damp_r, chat, shat, alphahat);
                Rl rhoold = rho, c, s;
                sym_ortho(alphahat, beta, c, s, rho);
                Rl thetanew = s * alpha;
                alphabar = c * alpha;
                Rl rhobarold = rhobar, zetaold = zeta;
                Rl thetabar = sbar * rho;
                Rl rhotemp = cbar * rho;
                sym_ortho(cbar * rho, thetanew, cbar, sbar, rhobar);
                zeta = cbar * zetabar;
                zetabar = -sbar * zetabar;
                Rl f1 = thetabar * rho / (rhoold * rhobarold);
                for (std::int64_t i = 0; i < n; ++i) {
                    hbar[u(i)] = h[u(i)] - T(f1) * hbar[u(i)];
                }
                axpy(T(zeta / (rho * rhobar)), hbar, x);
                Rl f2 = thetanew / rho;
                for (std::int64_t i = 0; i < n; ++i) {
                    h[u(i)] = v[u(i)] - T(f2) * h[u(i)];
                }
                // Estimates of ||r||, ||A^H r||, ||A|| and cond(A).
                Rl betaacute = chat * betadd, betacheck = -shat * betadd;
                Rl betahat = c * betaacute;
                betadd = -s * betaacute;
                Rl thetatildeold = thetatilde, ctildeold, stildeold, rhotildeold;
                sym_ortho(rhodold, thetabar, ctildeold, stildeold, rhotildeold);
                thetatilde = stildeold * rhobar;
                rhodold = ctildeold * rhobar;
                betad = -stildeold * betad + ctildeold * betahat;
                tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold;
                Rl taud = (zeta - thetatilde * tautildeold) / rhodold;
                dd += betacheck * betacheck;
                normr = std::sqrt(dd + (betad - taud) * (betad - taud) + betadd * betadd);
                normA2 += beta * beta;
                Rl normA = std::sqrt(normA2);
                normA2 += alpha * alpha;
                maxrbar = std::max(maxrbar, rhobarold);
                if (itn > 1) {
                    minrbar = std::min(minrbar, rhobarold);
                }
                Rl condA = std::max(maxrbar, rhotemp) / std::min(minrbar, rhotemp);
                normar = std::abs(zetabar);
                Rl normx = norm2(x);
                Rl test1 = normr / normb;
                Rl test2 = normA * normr != 0 ? normar / (normA * normr)
                                              : std::numeric_limits<Rl>::infinity();
                Rl test3 = 1 / condA;
                auto rt = static_cast<Rl>(btol) + static_cast<Rl>(atol) * normA * normx / normb;
                if (test1 <= rt || test2 <= static_cast<Rl>(atol) || normar == 0) {
                    converged = true;
                } else if (test3 <= ctol) {
                    break; // the operator is numerically singular at working precision
                }
            }
        } else {
            converged = true;
        }
        for (std::int64_t i = 0; i < n; ++i) {
            x[u(i)] += x0v[u(i)];
        }
        out.x = to_array(x, d);
        out.iterations = itn;
        out.residual_norm = static_cast<double>(norm2(p.residual(bv, x)));
        out.converged = converged;
    });
    return out;
}

} // namespace pyst::sparse

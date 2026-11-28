// SPDX-License-Identifier: MIT
/**
 * @file
 * Matrix builders, integer powers, LDL, Cholesky updates, banded and Toeplitz systems
 * (docs/design/linalg.md section 4).
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <string>
#include <vector>

#include <Accelerate/Accelerate.h>

#include "linalg/common.hpp"
#include "linalg/linalg.hpp"

namespace pyst::linalg {

using namespace detail;

namespace {

/** The C-order element pointer of a contiguous array. */
template <class T>
T* at(const NDArray& a) {
    return reinterpret_cast<T*>(a.data());
}

void need_vector(const NDArray& a, const char* function, const char* name) {
    if (a.ndim() < 1) {
        throw ValueError(std::string(function) + ": '" + name +
                         "' must have at least one axis; pass an array of shape (n,)");
    }
}

Shape batch_of_vector(const NDArray& a) {
    return Shape(a.shape().begin(), a.shape().end() - 1);
}

template <class T>
void gemm_plain(std::int64_t n, const T* a, const T* b, T* c) {
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, a, n, b, n, 0.0, c, n);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0F, a, n, b, n, 0.0F, c,
                    n);
    } else {
        T one(1), zero(0);
        if constexpr (std::is_same_v<T, std::complex<double>>) {
            cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, &one, a, n, b, n, &zero,
                        c, n);
        } else {
            cblas_cgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, &one, a, n, b, n, &zero,
                        c, n);
        }
    }
}

/** |re| + |im| (|x| for real), LAPACK's cabs1 for pivot comparisons. */
template <class T>
Real<T> abs1(T x) {
    return std::abs(std::real(x)) + std::abs(std::imag(x));
}

/**
 * A general tridiagonal solve in two passes (the band is ab[0] = du shifted, ab[1] = d,
 * ab[2] = dl): the forward pass factors with partial pivoting as gttrf does and eliminates the k
 * right-hand sides of b and the two probes; the backward pass writes x to `out` and sums the
 * probes. Returns 0 or the 1-based index of a zero pivot; `bound` receives the probe bound.
 */
template <class T>
Int tridiagonal_solve_fused(std::int64_t n, std::int64_t k, const T* band, const T* b, T* out,
                            double& bound) {
    thread_local std::vector<T> d;
    thread_local std::vector<T> du;
    thread_local std::vector<T> du2;
    thread_local std::vector<T> p0;
    thread_local std::vector<T> p1;
    d.resize(static_cast<std::size_t>(n));
    du.resize(static_cast<std::size_t>(n));
    du2.resize(static_cast<std::size_t>(n));
    p0.resize(static_cast<std::size_t>(n));
    p1.resize(static_cast<std::size_t>(n));
    const T* sup = band;         // sup[j] = a[j - 1, j]
    const T* diag = band + n;    // diag[j] = a[j, j]
    const T* sub = band + 2 * n; // sub[j] = a[j + 1, j]
    std::copy(b, b + n * k, out);
    double step = 1.0 / static_cast<double>(std::max<std::int64_t>(1, n - 1));
    auto alt = [&](std::int64_t i) {
        return T(static_cast<Real<T>>((i % 2 == 0 ? 1.0 : -1.0) *
                                      (1.0 + static_cast<double>(i) * step)));
    };
    // Row i of the current reduced system: d[i] (diagonal), du[i] (next), du2[i] (fill).
    T di = diag[0];
    T dui = n > 1 ? sup[1] : T(0);
    T q0 = T(1);
    T q1 = alt(0);
    for (std::int64_t i = 0; i + 1 < n; ++i) {
        T l = sub[i];
        T dn = diag[i + 1];
        T dun = i + 2 < n ? sup[i + 2] : T(0);
        T* bi = out + i * k;
        T* bn = out + (i + 1) * k;
        T r0 = T(1);
        T r1 = alt(i + 1);
        if (abs1(di) >= abs1(l)) {
            T fact = di != T(0) ? l / di : T(0);
            d[static_cast<std::size_t>(i)] = di;
            du[static_cast<std::size_t>(i)] = dui;
            du2[static_cast<std::size_t>(i)] = T(0);
            dn -= fact * dui;
            for (std::int64_t c = 0; c < k; ++c) {
                bn[c] -= fact * bi[c];
            }
            r0 -= fact * q0;
            r1 -= fact * q1;
            p0[static_cast<std::size_t>(i)] = q0;
            p1[static_cast<std::size_t>(i)] = q1;
            di = dn;
            dui = dun;
        } else {
            T fact = di / l;
            d[static_cast<std::size_t>(i)] = l;
            du[static_cast<std::size_t>(i)] = dn;
            du2[static_cast<std::size_t>(i)] = dun;
            T nd = dui - fact * dn;
            T ndu = -fact * dun;
            for (std::int64_t c = 0; c < k; ++c) {
                T top = bn[c];
                bn[c] = bi[c] - fact * top;
                bi[c] = top;
            }
            p0[static_cast<std::size_t>(i)] = r0;
            p1[static_cast<std::size_t>(i)] = r1;
            T s0 = q0 - fact * r0;
            T s1 = q1 - fact * r1;
            r0 = s0;
            r1 = s1;
            di = nd;
            dui = ndu;
        }
        q0 = r0;
        q1 = r1;
    }
    d[static_cast<std::size_t>(n - 1)] = di;
    du[static_cast<std::size_t>(n - 1)] = T(0);
    du2[static_cast<std::size_t>(n - 1)] = T(0);
    p0[static_cast<std::size_t>(n - 1)] = q0;
    p1[static_cast<std::size_t>(n - 1)] = q1;
    for (std::int64_t i = 0; i < n; ++i) {
        if (d[static_cast<std::size_t>(i)] == T(0)) {
            return static_cast<Int>(i + 1);
        }
    }
    double y0 = 0;
    double y1 = 0;
    for (std::int64_t i = n - 1; i >= 0; --i) {
        T inv = T(1) / d[static_cast<std::size_t>(i)];
        T u1 = du[static_cast<std::size_t>(i)];
        T u2 = du2[static_cast<std::size_t>(i)];
        T* bi = out + i * k;
        const T* b1 = i + 1 < n ? out + (i + 1) * k : nullptr;
        const T* b2 = i + 2 < n ? out + (i + 2) * k : nullptr;
        for (std::int64_t c = 0; c < k; ++c) {
            T v = bi[c];
            if (b1 != nullptr) {
                v -= u1 * b1[c];
            }
            if (b2 != nullptr) {
                v -= u2 * b2[c];
            }
            bi[c] = v * inv;
        }
        T v0 = p0[static_cast<std::size_t>(i)];
        T v1 = p1[static_cast<std::size_t>(i)];
        if (i + 1 < n) {
            v0 -= u1 * p0[static_cast<std::size_t>(i + 1)];
            v1 -= u1 * p1[static_cast<std::size_t>(i + 1)];
        }
        if (i + 2 < n) {
            v0 -= u2 * p0[static_cast<std::size_t>(i + 2)];
            v1 -= u2 * p1[static_cast<std::size_t>(i + 2)];
        }
        p0[static_cast<std::size_t>(i)] = v0 * inv;
        p1[static_cast<std::size_t>(i)] = v1 * inv;
        y0 += static_cast<double>(std::abs(p0[static_cast<std::size_t>(i)]));
        y1 += static_cast<double>(std::abs(p1[static_cast<std::size_t>(i)]));
    }
    bound = std::isnan(y0 + y1) ? y0 + y1
                                : std::max(y0 / probe_norm(n, false), y1 / probe_norm(n, true));
    return 0;
}

/** A positive definite tridiagonal solve in two passes (band rows: d, then the subdiagonal):
 * L D Lᴴ as pttrf with the forward substitution of b and the probes, then D⁻¹ and Lᴴ with x
 * written to `out`. Returns 0 or the order of the first non-positive pivot. */
template <class T>
Int tridiagonal_pd_solve_fused(std::int64_t n, std::int64_t k, const T* band, const T* b, T* out,
                               double& bound) {
    thread_local std::vector<Real<T>> d;
    thread_local std::vector<T> e;
    thread_local std::vector<T> p0;
    thread_local std::vector<T> p1;
    d.resize(static_cast<std::size_t>(n));
    e.resize(static_cast<std::size_t>(n));
    p0.resize(static_cast<std::size_t>(n));
    p1.resize(static_cast<std::size_t>(n));
    std::copy(b, b + n * k, out);
    double step = 1.0 / static_cast<double>(std::max<std::int64_t>(1, n - 1));
    Real<T> di = std::real(band[0]);
    T q0 = T(1);
    T q1 = T(1);
    for (std::int64_t i = 0; i < n; ++i) {
        if (!(di > 0)) {
            return static_cast<Int>(i + 1);
        }
        d[static_cast<std::size_t>(i)] = di;
        p0[static_cast<std::size_t>(i)] = q0;
        p1[static_cast<std::size_t>(i)] = q1;
        if (i + 1 == n) {
            break;
        }
        T sub = band[n + i];
        T mult = sub / di;
        e[static_cast<std::size_t>(i)] = mult;
        di = std::real(band[i + 1]) - std::real(mult * conj_of(sub));
        T* bn = out + (i + 1) * k;
        const T* bi = out + i * k;
        for (std::int64_t c = 0; c < k; ++c) {
            bn[c] -= bi[c] * mult;
        }
        double alt = ((i + 1) % 2 == 0 ? 1.0 : -1.0) * (1.0 + static_cast<double>(i + 1) * step);
        q0 = T(1) - q0 * mult;
        q1 = T(static_cast<Real<T>>(alt)) - q1 * mult;
    }
    double y0 = 0;
    double y1 = 0;
    for (std::int64_t i = n - 1; i >= 0; --i) {
        Real<T> inv = Real<T>(1) / d[static_cast<std::size_t>(i)];
        T ec = i + 1 < n ? conj_of(e[static_cast<std::size_t>(i)]) : T(0);
        T* bi = out + i * k;
        const T* b1 = i + 1 < n ? out + (i + 1) * k : nullptr;
        for (std::int64_t c = 0; c < k; ++c) {
            T v = bi[c] * inv;
            if (b1 != nullptr) {
                v -= b1[c] * ec;
            }
            bi[c] = v;
        }
        T v0 = p0[static_cast<std::size_t>(i)] * inv;
        T v1 = p1[static_cast<std::size_t>(i)] * inv;
        if (i + 1 < n) {
            v0 -= p0[static_cast<std::size_t>(i + 1)] * ec;
            v1 -= p1[static_cast<std::size_t>(i + 1)] * ec;
        }
        p0[static_cast<std::size_t>(i)] = v0;
        p1[static_cast<std::size_t>(i)] = v1;
        y0 += static_cast<double>(std::abs(v0));
        y1 += static_cast<double>(std::abs(v1));
    }
    bound = std::isnan(y0 + y1) ? y0 + y1
                                : std::max(y0 / probe_norm(n, false), y1 / probe_norm(n, true));
    return 0;
}

} // namespace

NDArray cross(const NDArray& a_in, const NDArray& b_in, int axis) {
    const char* name = "cross";
    need_vector(a_in, name, "a");
    need_vector(b_in, name, "b");
    DType d = joint_dtype(a_in, b_in, name);
    Shape shape = broadcast_shapes(a_in.shape(), b_in.shape(), name);
    int nd = static_cast<int>(shape.size());
    int ax = axis < 0 ? axis + nd : axis;
    if (ax < 0 || ax >= nd) {
        throw ValueError("cross: axis " + std::to_string(axis) + " is out of range for " +
                         std::to_string(nd) + " dimensions; pass an axis in -" +
                         std::to_string(nd) + " .. " + std::to_string(nd - 1));
    }
    if (shape[static_cast<std::size_t>(ax)] != 3) {
        throw ValueError("cross: the vectors along axis " + std::to_string(axis) +
                         " must have 3 components; name the axis of length 3 with axis=");
    }
    // Move the component axis last: then every vector is three contiguous values.
    std::vector<int> order;
    for (int i = 0; i < nd; ++i) {
        if (i != ax) {
            order.push_back(i);
        }
    }
    order.push_back(ax);
    NDArray av = a_in.with_geometry(a_in.offset(), shape, broadcast_strides(a_in, shape));
    NDArray bv = b_in.with_geometry(b_in.offset(), shape, broadcast_strides(b_in, shape));
    NDArray at_ = av.transposed(order);
    NDArray bt = bv.transposed(order);
    NDArray x = contiguous(at_, at_.shape(), d);
    NDArray y = contiguous(bt, bt.shape(), d);
    NDArray out = NDArray::allocate(d, at_.shape());
    std::int64_t count = out.size() / 3;
    dispatch(d, [&]<class T>() {
        const T* p = at<T>(x);
        const T* q = at<T>(y);
        T* o = at<T>(out);
        for (std::int64_t t = 0; t < count; ++t) {
            const T* u = p + 3 * t;
            const T* v = q + 3 * t;
            T* w = o + 3 * t;
            w[0] = u[1] * v[2] - u[2] * v[1];
            w[1] = u[2] * v[0] - u[0] * v[2];
            w[2] = u[0] * v[1] - u[1] * v[0];
        }
    });
    // Back to the original axis order.
    std::vector<int> back(static_cast<std::size_t>(nd));
    for (int i = 0; i < nd; ++i) {
        back[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] = i;
    }
    return out.transposed(back).copy();
}

NDArray kron(const NDArray& a_in, const NDArray& b_in) {
    const char* name = "kron";
    need_matrix(a_in, name, "a");
    need_matrix(b_in, name, "b");
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    std::int64_t p = rows(b_in);
    std::int64_t q = cols(b_in);
    DType d = joint_dtype(a_in, b_in, name);
    Shape batch = broadcast_shapes(batch_of(a_in, 2), batch_of(b_in, 2), name);
    NDArray a = contiguous(a_in, with_core(batch, {m, n}), d);
    NDArray b = contiguous(b_in, with_core(batch, {p, q}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {m * p, n * q}));
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        for (std::int64_t t = 0; t < count; ++t) {
            const T* x = at<T>(a) + t * m * n;
            const T* y = at<T>(b) + t * p * q;
            T* o = at<T>(out) + t * m * p * n * q;
            for (std::int64_t i = 0; i < m; ++i) {
                for (std::int64_t k = 0; k < p; ++k) {
                    T* row = o + (i * p + k) * n * q;
                    for (std::int64_t j = 0; j < n; ++j) {
                        T xij = x[i * n + j];
                        for (std::int64_t l = 0; l < q; ++l) {
                            row[j * q + l] = xij * y[k * q + l];
                        }
                    }
                }
            }
        }
    });
    return out;
}

NDArray block_diag(const std::vector<NDArray>& blocks) {
    const char* name = "block_diag";
    if (blocks.empty()) {
        throw ValueError("block_diag: give at least one matrix; pass a non-empty list of "
                         "matrices");
    }
    DType d = DType::Bool;
    Shape batch;
    std::int64_t total_rows = 0;
    std::int64_t total_cols = 0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        need_matrix(blocks[i], name, "arrays");
        DType di = compute_dtype(blocks[i].dtype(), name);
        d = i == 0 ? di : promote(d, di).value();
        batch =
            i == 0 ? batch_of(blocks[i], 2) : broadcast_shapes(batch, batch_of(blocks[i], 2), name);
        total_rows += rows(blocks[i]);
        total_cols += cols(blocks[i]);
    }
    NDArray out = NDArray::allocate(d, with_core(batch, {total_rows, total_cols}), true);
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        std::int64_t r0 = 0;
        std::int64_t c0 = 0;
        for (const NDArray& blk : blocks) {
            std::int64_t m = rows(blk);
            std::int64_t n = cols(blk);
            NDArray x = contiguous(blk, with_core(batch, {m, n}), d);
            for (std::int64_t t = 0; t < count; ++t) {
                const T* src = at<T>(x) + t * m * n;
                T* o = at<T>(out) + t * total_rows * total_cols;
                for (std::int64_t i = 0; i < m; ++i) {
                    std::copy(src + i * n, src + (i + 1) * n, o + (r0 + i) * total_cols + c0);
                }
            }
            r0 += m;
            c0 += n;
        }
    });
    return out;
}

NDArray toeplitz(const NDArray& c_in, const NDArray* r_in) {
    const char* name = "toeplitz";
    need_vector(c_in, name, "c");
    std::int64_t m = c_in.shape().back();
    DType d = compute_dtype(c_in.dtype(), name);
    Shape batch = batch_of_vector(c_in);
    std::int64_t n = m;
    if (r_in != nullptr) {
        need_vector(*r_in, name, "r");
        n = r_in->shape().back();
        d = joint_dtype(c_in, *r_in, name);
        batch = broadcast_shapes(batch, batch_of_vector(*r_in), name);
    }
    NDArray c = contiguous(c_in, with_core(batch, {m}), d);
    NDArray r;
    if (r_in != nullptr) {
        r = contiguous(*r_in, with_core(batch, {n}), d);
    }
    NDArray out = NDArray::allocate(d, with_core(batch, {m, n}));
    std::int64_t count = shape_size(batch, name);
    if (m == 0 || n == 0) {
        return out;
    }
    dispatch(d, [&]<class T>() {
        // u[x] = t_(x - (m - 1)) for x = m - 1 - i + j, so that row i of T is the contiguous
        // slice u[m - 1 - i .. m - 1 - i + n): u holds c reversed, then r[1:] (or conj(c)[1:]).
        std::vector<T> u(static_cast<std::size_t>(m + n - 1));
        for (std::int64_t t = 0; t < count; ++t) {
            const T* cc = at<T>(c) + t * m;
            const T* rr = r_in != nullptr ? at<T>(r) + t * n : nullptr;
            for (std::int64_t i = 0; i < m; ++i) {
                u[static_cast<std::size_t>(m - 1 - i)] = cc[i];
            }
            for (std::int64_t j = 1; j < n; ++j) {
                u[static_cast<std::size_t>(m - 1 + j)] = rr != nullptr ? rr[j] : conj_of(cc[j]);
            }
            T* o = at<T>(out) + t * m * n;
            for (std::int64_t i = 0; i < m; ++i) {
                std::copy(u.begin() + (m - 1 - i), u.begin() + (m - 1 - i + n), o + i * n);
            }
        }
    });
    return out;
}

NDArray circulant(const NDArray& c_in) {
    const char* name = "circulant";
    need_vector(c_in, name, "c");
    std::int64_t n = c_in.shape().back();
    DType d = compute_dtype(c_in.dtype(), name);
    Shape batch = batch_of_vector(c_in);
    NDArray c = contiguous(c_in, c_in.shape(), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {n, n}));
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        // Row i is c[i], c[i - 1], ..., c[0], c[n - 1], ...: a slice of c reversed twice over.
        std::vector<T> u(static_cast<std::size_t>(2 * std::max<std::int64_t>(n, 1)));
        for (std::int64_t t = 0; t < count; ++t) {
            const T* cc = at<T>(c) + t * n;
            for (std::int64_t x = 0; x < 2 * n; ++x) {
                u[static_cast<std::size_t>(x)] = cc[((n - 1 - x) % n + n) % n];
            }
            T* o = at<T>(out) + t * n * n;
            for (std::int64_t i = 0; i < n; ++i) {
                std::copy(u.begin() + (n - 1 - i), u.begin() + (n - 1 - i + n), o + i * n);
            }
        }
    });
    return out;
}

NDArray hankel(const NDArray& c_in, const NDArray* r_in) {
    const char* name = "hankel";
    need_vector(c_in, name, "c");
    std::int64_t m = c_in.shape().back();
    DType d = compute_dtype(c_in.dtype(), name);
    Shape batch = batch_of_vector(c_in);
    std::int64_t n = m;
    if (r_in != nullptr) {
        need_vector(*r_in, name, "r");
        n = r_in->shape().back();
        d = joint_dtype(c_in, *r_in, name);
        batch = broadcast_shapes(batch, batch_of_vector(*r_in), name);
    }
    NDArray c = contiguous(c_in, with_core(batch, {m}), d);
    NDArray r;
    if (r_in != nullptr) {
        r = contiguous(*r_in, with_core(batch, {n}), d);
    }
    NDArray out = NDArray::allocate(d, with_core(batch, {m, n}));
    std::int64_t count = shape_size(batch, name);
    if (m == 0 || n == 0) {
        return out;
    }
    dispatch(d, [&]<class T>() {
        // h = c followed by r[1:] (or zeros): row i of H is the slice h[i .. i + n).
        std::vector<T> h(static_cast<std::size_t>(m + n - 1));
        for (std::int64_t t = 0; t < count; ++t) {
            const T* cc = at<T>(c) + t * m;
            const T* rr = r_in != nullptr ? at<T>(r) + t * n : nullptr;
            std::copy(cc, cc + m, h.begin());
            for (std::int64_t j = 1; j < n; ++j) {
                h[static_cast<std::size_t>(m - 1 + j)] = rr != nullptr ? rr[j] : T(0);
            }
            T* o = at<T>(out) + t * m * n;
            for (std::int64_t i = 0; i < m; ++i) {
                std::copy(h.begin() + i, h.begin() + i + n, o + i * n);
            }
        }
    });
    return out;
}

NDArray matrix_power(const NDArray& a_in, std::int64_t power, Conditioning& conditioning) {
    const char* name = "matrix_power";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    NDArray base =
        power < 0 ? inv(a_in, Structure::General, conditioning) : contiguous(a_in, a_in.shape(), d);
    if (base.dtype() != d) {
        base = contiguous(base, base.shape(), d);
    }
    std::uint64_t e = power < 0 ? static_cast<std::uint64_t>(-(power + 1)) + 1
                                : static_cast<std::uint64_t>(power);
    Shape batch = batch_of(a_in, 2);
    NDArray out = NDArray::allocate(d, a_in.shape());
    std::int64_t count = shape_size(batch, name);
    if (n == 0) {
        // No products: gemm does not take empty operands.
        return out;
    }
    dispatch(d, [&]<class T>() {
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> result(static_cast<std::size_t>(n * n));
            std::vector<T> square(static_cast<std::size_t>(n * n));
            std::vector<T> tmp(static_cast<std::size_t>(n * n));
            for (std::int64_t t = lo; t < hi; ++t) {
                // Repeated squaring: result = a^e from the binary digits of e, low to high.
                std::fill(result.begin(), result.end(), T(0));
                for (std::int64_t i = 0; i < n; ++i) {
                    result[static_cast<std::size_t>(i * n + i)] = T(1);
                }
                const T* src = at<T>(base) + t * n * n;
                square.assign(src, src + n * n);
                bool first = true;
                for (std::uint64_t k = e; k > 0; k >>= 1) {
                    if ((k & 1) != 0) {
                        if (first) {
                            result = square;
                            first = false;
                        } else {
                            gemm_plain<T>(n, result.data(), square.data(), tmp.data());
                            result.swap(tmp);
                        }
                    }
                    if (k > 1) {
                        gemm_plain<T>(n, square.data(), square.data(), tmp.data());
                        square.swap(tmp);
                    }
                }
                std::copy(result.begin(), result.end(), at<T>(out) + t * n * n);
            }
        });
    });
    return out;
}

void ldl(const NDArray& a_in, bool hermitian, NDArray& l, NDArray& dmat, NDArray& perm) {
    const char* name = "ldl";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    l = NDArray::allocate(d, a_in.shape());
    dmat = NDArray::allocate(d, a_in.shape());
    perm = NDArray::allocate(DType::Int64, with_core(batch, {n}));
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        bool herm = hermitian && kComplex<T>;
        auto adj = [&](T v) {
            return herm ? conj_of(v) : v;
        };
        for_each_matrix(count, n, [&](std::int64_t lo_t, std::int64_t hi_t) {
            std::vector<T> w;
            std::vector<Int> ipiv(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            std::vector<std::int64_t> q(static_cast<std::size_t>(n));
            for (std::int64_t t = lo_t; t < hi_t; ++t) {
                need_finite<T>(a, t, n * n, name, count);
                load(a, t, n, n, w);
                if (n > 0) {
                    lapack::sytrf<T>(herm, 'L', n, w.data(), n, ipiv.data());
                }
                // L = P(1) L(1) P(2) L(2) ...; with q the composed permutation, L[q] is unit lower
                // triangular, and its column k holds the multipliers of step k permuted by the row
                // interchanges of all later steps. Applying each interchange to the columns already
                // done gives L[q] in O(n²), and a[q][:, q] = L[q] D L[q]ᴴ.
                for (std::int64_t i = 0; i < n; ++i) {
                    q[static_cast<std::size_t>(i)] = i;
                }
                T* dout = at<T>(dmat) + t * n * n;
                std::fill(dout, dout + n * n, T(0));
                std::int64_t k = 0;
                while (k < n) {
                    bool two = ipiv[static_cast<std::size_t>(k)] < 0;
                    std::int64_t size = two ? 2 : 1;
                    std::int64_t swap_row = two ? k + 1 : k;
                    std::int64_t p = (two ? -ipiv[static_cast<std::size_t>(k + 1)]
                                          : ipiv[static_cast<std::size_t>(k)]) -
                                     1;
                    if (p != swap_row) {
                        for (std::int64_t j = 0; j < k; ++j) {
                            std::swap(w[static_cast<std::size_t>(swap_row + j * n)],
                                      w[static_cast<std::size_t>(p + j * n)]);
                        }
                        std::swap(q[static_cast<std::size_t>(swap_row)],
                                  q[static_cast<std::size_t>(p)]);
                    }
                    dout[k * n + k] = herm ? T(std::real(w[static_cast<std::size_t>(k + k * n)]))
                                           : w[static_cast<std::size_t>(k + k * n)];
                    if (two) {
                        T off = w[static_cast<std::size_t>(k + 1 + k * n)];
                        dout[(k + 1) * n + k] = off;
                        dout[k * n + k + 1] = adj(off);
                        dout[(k + 1) * n + k + 1] =
                            herm ? T(std::real(w[static_cast<std::size_t>(k + 1 + (k + 1) * n)]))
                                 : w[static_cast<std::size_t>(k + 1 + (k + 1) * n)];
                        // That entry belongs to D, not to L.
                        w[static_cast<std::size_t>(k + 1 + k * n)] = T(0);
                    }
                    k += size;
                }
                T* lo = at<T>(l) + t * n * n;
                for (std::int64_t i = 0; i < n; ++i) {
                    for (std::int64_t j = 0; j < n; ++j) {
                        lo[i * n + j] =
                            j > i ? T(0) : (j == i ? T(1) : w[static_cast<std::size_t>(i + j * n)]);
                    }
                }
                auto* po = reinterpret_cast<std::int64_t*>(perm.data()) + t * n;
                std::copy(q.begin(), q.end(), po);
            }
        });
    });
}

NDArray cholesky_update(const NDArray& c_in, const NDArray& v_in, bool downdate, bool upper) {
    const char* name = "cholesky_update";
    need_square(c_in, name, "c");
    need_vector(v_in, name, "v");
    std::int64_t n = rows(c_in);
    if (v_in.shape().back() != n) {
        throw ValueError("cholesky_update: 'v' must have " + std::to_string(n) +
                         " entries; pass one entry per row of the factor");
    }
    DType d = joint_dtype(c_in, v_in, name);
    Shape batch = broadcast_shapes(batch_of(c_in, 2), batch_of_vector(v_in), name);
    NDArray c = contiguous(c_in, with_core(batch, {n, n}), d);
    NDArray v = contiguous(v_in, with_core(batch, {n}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {n, n}));
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> lw(static_cast<std::size_t>(n * n));
            std::vector<T> x(static_cast<std::size_t>(n));
            for (std::int64_t t = lo; t < hi; ++t) {
                const T* src = at<T>(c) + t * n * n;
                if (!all_finite(src, n * n) || !all_finite(at<T>(v) + t * n, n)) {
                    fail_not_finite(name, t, count);
                }
                // Work on the lower factor L (C order); an upper factor U = Lᴴ.
                for (std::int64_t i = 0; i < n; ++i) {
                    for (std::int64_t j = 0; j < n; ++j) {
                        lw[static_cast<std::size_t>(i * n + j)] =
                            upper ? (i >= j ? conj_of(src[j * n + i]) : T(0))
                                  : (i >= j ? src[i * n + j] : T(0));
                    }
                }
                std::copy(at<T>(v) + t * n, at<T>(v) + (t + 1) * n, x.begin());
                for (std::int64_t k = 0; k < n; ++k) {
                    Real<T> lkk = std::real(lw[static_cast<std::size_t>(k * n + k)]);
                    Real<T> xk = std::abs(x[static_cast<std::size_t>(k)]);
                    if (!(lkk > 0)) {
                        fail(name, t, count, "has a non-positive diagonal entry in its factor",
                             "pass the Cholesky factor of a positive definite matrix");
                    }
                    // A rotation (update) or a hyperbolic rotation (downdate) that zeros x[k]:
                    // a' = c a + s̄ x, x' = c x - s a for the update, a' = c a - s̄ x, x' = c x - s a
                    // for the downdate, with c = L[k, k] / r and s = x[k] / r.
                    Real<T> rr = downdate ? (lkk - xk) * (lkk + xk) : lkk * lkk + xk * xk;
                    if (!(rr > 0)) {
                        fail(name, t, count, "is not positive definite after the downdate",
                             "the downdated matrix must stay positive definite");
                    }
                    Real<T> r = std::sqrt(rr);
                    Real<T> cs = lkk / r;
                    T sn = x[static_cast<std::size_t>(k)] / r;
                    lw[static_cast<std::size_t>(k * n + k)] = T(r);
                    for (std::int64_t i = k + 1; i < n; ++i) {
                        T a = lw[static_cast<std::size_t>(i * n + k)];
                        T xi = x[static_cast<std::size_t>(i)];
                        T na = downdate ? cs * a - conj_of(sn) * xi : cs * a + conj_of(sn) * xi;
                        x[static_cast<std::size_t>(i)] = cs * xi - sn * a;
                        lw[static_cast<std::size_t>(i * n + k)] = na;
                    }
                    x[static_cast<std::size_t>(k)] = T(0);
                }
                T* o = at<T>(out) + t * n * n;
                if (upper) {
                    transpose_copy<T, true>(lw.data(), n, n, n, o, n);
                } else {
                    std::copy(lw.begin(), lw.end(), o);
                }
            }
        });
    });
    return out;
}

NDArray solve_banded(const NDArray& ab_in, const NDArray& b_in, std::int64_t lower,
                     std::int64_t upper, bool positive_definite, Conditioning& conditioning) {
    const char* name = "solve_banded";
    need_matrix(ab_in, name, "ab");
    if (lower < 0 || upper < 0) {
        throw ValueError("solve_banded: 'lower_bandwidth' and 'upper_bandwidth' must be "
                         "non-negative; pass the number of bands below and above the diagonal");
    }
    std::int64_t bands = rows(ab_in);
    std::int64_t n = cols(ab_in);
    if (bands != lower + upper + 1) {
        throw ValueError(std::string("solve_banded: 'ab' must have ") +
                         (positive_definite ? "lower_bandwidth + 1 = "
                                            : "lower_bandwidth + upper_bandwidth + 1 = ") +
                         std::to_string(lower + upper + 1) + " rows, got " + std::to_string(bands) +
                         "; pass bandwidths that match 'ab', one row of 'ab' per band");
    }
    bool vector = false;
    NDArray b_mat = as_rhs(b_in, n, name, vector);
    std::int64_t k = cols(b_mat);
    DType d = joint_dtype(ab_in, b_mat, name);
    Shape batch = broadcast_shapes(batch_of(ab_in, 2), batch_of(b_mat, 2), name);
    NDArray ab = contiguous(ab_in, with_core(batch, {bands, n}), d);
    NDArray b = contiguous(b_mat, with_core(batch, {n, k}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {n, k}));
    std::int64_t count = shape_size(batch, name);
    if (n == 0 || k == 0) {
        return finish_rhs(out, batch, n, vector);
    }
    dispatch(d, [&]<class T>() {
        Int cols_all = k + 2;
        for_each_matrix(
            count, n, conditioning, [&](std::int64_t lo, std::int64_t hi, Conditioning& cond) {
                std::vector<T> wb;
                std::vector<T> band;
                std::vector<Int> ipiv(static_cast<std::size_t>(n));
                std::vector<T> dl;
                std::vector<T> dd;
                std::vector<T> du;
                std::vector<T> du2;
                std::vector<Real<T>> dr;
                for (std::int64_t t = lo; t < hi; ++t) {
                    const T* src = at<T>(ab) + t * bands * n;
                    // inf can give a finite but meaningless result (a zero for an infinite pivot),
                    // so the band is checked first: one pass over the stored bands.
                    if (!all_finite(src, bands * n)) {
                        fail_not_finite(name, t, count);
                    }
                    bool tridiagonal = lower == 1 && (upper == 1 || positive_definite);
                    if (!tridiagonal) {
                        load(b, t, n, k, wb);
                        append_probes(wb, n, k, cols_all);
                    }
                    // The 1-norm of the band matrix: column j holds ab[upper + i - j, j].
                    double anorm = 0;
                    for (std::int64_t j = 0; j < n && tridiagonal; ++j) {
                        // Column j: du[j - 1] (row 0), d[j] (row 1), dl[j] (row 2), the last two
                        // mirrored for the positive definite storage (rows 0 and 1).
                        double sum = 0;
                        if (positive_definite) {
                            sum = static_cast<double>(std::abs(src[j]));
                            sum += j + 1 < n ? static_cast<double>(std::abs(src[n + j])) : 0.0;
                            sum += j > 0 ? static_cast<double>(std::abs(src[n + j - 1])) : 0.0;
                        } else {
                            sum = static_cast<double>(std::abs(src[n + j]));
                            sum += j > 0 ? static_cast<double>(std::abs(src[j])) : 0.0;
                            sum += j + 1 < n ? static_cast<double>(std::abs(src[2 * n + j])) : 0.0;
                        }
                        anorm = std::max(anorm, sum);
                    }
                    for (std::int64_t j = 0; j < n && !tridiagonal; ++j) {
                        double sum = 0;
                        for (std::int64_t r = 0; r < bands; ++r) {
                            std::int64_t i = j + r - upper;
                            if (i >= 0 && i < n) {
                                sum += static_cast<double>(std::abs(src[r * n + j]));
                            }
                        }
                        if (positive_definite) {
                            // The upper triangle mirrors the lower band: row j of the lower band.
                            for (std::int64_t r = 1; r < bands; ++r) {
                                std::int64_t jj = j - r;
                                if (jj >= 0) {
                                    sum += static_cast<double>(std::abs(src[r * n + jj]));
                                }
                            }
                        }
                        anorm = std::max(anorm, sum);
                    }
                    Int info = 0;
                    if (!positive_definite && lower == 1 && upper == 1) {
                        double bound = 0;
                        T* xo = at<T>(out) + t * n * k;
                        info = tridiagonal_solve_fused(n, k, src, at<T>(b) + t * n * k, xo, bound);
                        if (info > 0) {
                            fail(name, t, count,
                                 "is singular (U[" + std::to_string(info - 1) + ", " +
                                     std::to_string(info - 1) + "] is zero)",
                                 "check for linearly dependent rows or columns");
                        }
                        judge<T>(cond, anorm, bound, [&] {
                            // Near the threshold: LAPACK's factors and estimator decide.
                            dl.assign(src + 2 * n, src + 2 * n + n - 1);
                            dd.assign(src + n, src + 2 * n);
                            du.assign(src + 1, src + n);
                            du2.assign(static_cast<std::size_t>(std::max<std::int64_t>(n - 2, 1)),
                                       T(0));
                            lapack::gttrf<T>(n, dl.data(), dd.data(), du.data(), du2.data(),
                                             ipiv.data());
                            return lapack::gtcon<T>(n, dl.data(), dd.data(), du.data(), du2.data(),
                                                    ipiv.data(), static_cast<Real<T>>(anorm));
                        });
                        continue;
                    } else if (!positive_definite) {
                        Int ldab = 2 * lower + upper + 1;
                        band.assign(static_cast<std::size_t>(ldab * n), T(0));
                        for (std::int64_t r = 0; r < bands; ++r) {
                            for (std::int64_t j = 0; j < n; ++j) {
                                band[static_cast<std::size_t>(lower + r + j * ldab)] =
                                    src[r * n + j];
                            }
                        }
                        info = lapack::gbtrf<T>(n, lower, upper, band.data(), ldab, ipiv.data());
                        if (info > 0) {
                            fail(name, t, count,
                                 "is singular (U[" + std::to_string(info - 1) + ", " +
                                     std::to_string(info - 1) + "] is zero)",
                                 "check for linearly dependent rows or columns");
                        }
                        lapack::gbtrs<T>('N', n, lower, upper, cols_all, band.data(), ldab,
                                         ipiv.data(), wb.data(), n);
                        judge<T>(cond, anorm, probe_bound(wb, n, k), [&] {
                            return lapack::gbcon<T>(n, lower, upper, band.data(), ldab, ipiv.data(),
                                                    static_cast<Real<T>>(anorm));
                        });
                    } else if (lower == 1) {
                        double bound = 0;
                        info = tridiagonal_pd_solve_fused(n, k, src, at<T>(b) + t * n * k,
                                                          at<T>(out) + t * n * k, bound);
                        if (info > 0) {
                            fail(name, t, count,
                                 "is not positive definite (the leading minor of order " +
                                     std::to_string(info) + " is not positive)",
                                 "use the general structure for indefinite matrices");
                        }
                        judge<T>(cond, anorm, bound, [&] {
                            dr.resize(static_cast<std::size_t>(n));
                            for (std::int64_t j = 0; j < n; ++j) {
                                dr[static_cast<std::size_t>(j)] = std::real(src[j]);
                            }
                            dl.assign(src + n, src + n + n - 1);
                            lapack::pttrf<T>(n, dr.data(), dl.data());
                            return lapack::ptcon<T>(n, dr.data(), dl.data(),
                                                    static_cast<Real<T>>(anorm));
                        });
                        continue;
                    } else {
                        Int ldab = lower + 1;
                        band.assign(static_cast<std::size_t>(ldab * n), T(0));
                        for (std::int64_t r = 0; r < bands; ++r) {
                            for (std::int64_t j = 0; j < n; ++j) {
                                band[static_cast<std::size_t>(r + j * ldab)] = src[r * n + j];
                            }
                        }
                        info = lapack::pbtrf<T>(n, lower, band.data(), ldab);
                        if (info > 0) {
                            fail(name, t, count,
                                 "is not positive definite (the leading minor of order " +
                                     std::to_string(info) + " is not positive)",
                                 "use the general structure for indefinite matrices");
                        }
                        lapack::pbtrs<T>(n, lower, cols_all, band.data(), ldab, wb.data(), n);
                        judge<T>(cond, anorm, probe_bound(wb, n, k), [&] {
                            return lapack::pbcon<T>(n, lower, band.data(), ldab,
                                                    static_cast<Real<T>>(anorm));
                        });
                    }
                    store(wb, n, t, n, k, out);
                }
            });
    });
    return finish_rhs(out, batch, n, vector);
}

NDArray solve_toeplitz(const NDArray& c_in, const NDArray& r_in, const NDArray& b_in,
                       Conditioning& conditioning) {
    const char* name = "solve_toeplitz";
    need_vector(c_in, name, "c");
    need_vector(r_in, name, "r");
    std::int64_t n = c_in.shape().back();
    if (r_in.shape().back() != n) {
        throw ValueError("solve_toeplitz: 'c' and 'r' must have the same length; pass the "
                         "first column and the first row of the n x n matrix");
    }
    bool vector = false;
    NDArray b_mat = as_rhs(b_in, n, name, vector);
    std::int64_t k = cols(b_mat);
    DType d = promote(joint_dtype(c_in, r_in, name), compute_dtype(b_mat.dtype(), name)).value();
    Shape batch = broadcast_shapes(batch_of_vector(c_in), batch_of_vector(r_in), name);
    batch = broadcast_shapes(batch, batch_of(b_mat, 2), name);
    NDArray c = contiguous(c_in, with_core(batch, {n}), d);
    NDArray r = contiguous(r_in, with_core(batch, {n}), d);
    NDArray b = contiguous(b_mat, with_core(batch, {n, k}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {n, k}));
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        double eps = static_cast<double>(std::numeric_limits<Real<T>>::epsilon());
        for_each_matrix(
            count, n, conditioning, [&](std::int64_t lo, std::int64_t hi, Conditioning& cond) {
                std::vector<T> f(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
                std::vector<T> g(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
                std::vector<T> nf(f.size());
                std::vector<T> ng(g.size());
                for (std::int64_t t = lo; t < hi; ++t) {
                    const T* cc = at<T>(c) + t * n;
                    const T* rr = at<T>(r) + t * n;
                    if (!all_finite(cc, n) || !all_finite(rr, n)) {
                        fail_not_finite(name, t, count);
                    }
                    const T* bb = at<T>(b) + t * n * k;
                    T* x = at<T>(out) + t * n * k;
                    if (n == 0) {
                        continue;
                    }
                    // t_m = c[m] below the diagonal, t_-m = r[m] above it.
                    auto tl = [&](std::int64_t m) {
                        return m >= 0 ? cc[m] : rr[-m];
                    };
                    if (tl(0) == T(0)) {
                        fail(name, t, count,
                             "has a singular leading minor of order 1 (c[0] is zero)",
                             "Levinson's recursion needs nonsingular leading minors; use solve on "
                             "toeplitz(c, r)");
                    }
                    // Levinson–Trench: forward f (T_m f = e_1), backward g (T_m g = e_m), solution
                    // x.
                    f[0] = g[0] = T(1) / tl(0);
                    for (std::int64_t j = 0; j < k; ++j) {
                        x[j] = bb[j] / tl(0);
                    }
                    double smallest = 1.0;
                    for (std::int64_t m = 1; m < n; ++m) {
                        T ef(0);
                        T eg(0);
                        for (std::int64_t j = 0; j < m; ++j) {
                            ef += tl(m - j) * f[static_cast<std::size_t>(j)];
                            eg += tl(-(j + 1)) * g[static_cast<std::size_t>(j)];
                        }
                        T denom = T(1) - ef * eg;
                        double size = static_cast<double>(std::abs(denom));
                        smallest = std::min(smallest, size);
                        if (denom == T(0)) {
                            fail(name, t, count,
                                 "has a singular leading minor of order " + std::to_string(m + 1),
                                 "Levinson's recursion needs nonsingular leading minors; use solve "
                                 "on "
                                 "toeplitz(c, r)");
                        }
                        for (std::int64_t j = 0; j <= m; ++j) {
                            T fj = j < m ? f[static_cast<std::size_t>(j)] : T(0);
                            T gj = j > 0 ? g[static_cast<std::size_t>(j - 1)] : T(0);
                            nf[static_cast<std::size_t>(j)] = (fj - ef * gj) / denom;
                            ng[static_cast<std::size_t>(j)] = (gj - eg * fj) / denom;
                        }
                        std::copy(nf.begin(), nf.begin() + m + 1, f.begin());
                        std::copy(ng.begin(), ng.begin() + m + 1, g.begin());
                        for (std::int64_t col = 0; col < k; ++col) {
                            T ex(0);
                            for (std::int64_t j = 0; j < m; ++j) {
                                ex += tl(m - j) * x[j * k + col];
                            }
                            T delta = bb[m * k + col] - ex;
                            x[m * k + col] = T(0);
                            for (std::int64_t j = 0; j <= m; ++j) {
                                x[j * k + col] += delta * g[static_cast<std::size_t>(j)];
                            }
                        }
                    }
                    // |1 - ef eg| is the ratio of consecutive leading minors' pivots: near zero the
                    // recursion divides by a nearly singular minor.
                    ++cond.total;
                    if (smallest < eps) {
                        ++cond.nearly_singular;
                    }
                    cond.smallest = std::min(cond.smallest, smallest);
                }
            });
    });
    return finish_rhs(out, batch, n, vector);
}

} // namespace pyst::linalg

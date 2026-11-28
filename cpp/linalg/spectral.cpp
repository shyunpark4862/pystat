// SPDX-License-Identifier: MIT
/**
 * @file
 * Hessenberg, Schur and generalized Schur forms, the polar decomposition, subspaces and the
 * symmetric tridiagonal eigenproblem (docs/design/linalg.md section 6).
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

#define PYST_LAPACK(name, ...)                                                                     \
    do {                                                                                           \
        if constexpr (std::is_same_v<T, float>) {                                                  \
            s##name##_(__VA_ARGS__);                                                               \
        } else if constexpr (std::is_same_v<T, double>) {                                          \
            d##name##_(__VA_ARGS__);                                                               \
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {                             \
            c##name##_(__VA_ARGS__);                                                               \
        } else {                                                                                   \
            z##name##_(__VA_ARGS__);                                                               \
        }                                                                                          \
    } while (false)

// The orthogonal (real) or unitary (complex) generator of Q from reflectors.
#define PYST_LAPACK_ORUN(or_, un_, ...)                                                            \
    do {                                                                                           \
        if constexpr (std::is_same_v<T, float>) {                                                  \
            s##or_##_(__VA_ARGS__);                                                                \
        } else if constexpr (std::is_same_v<T, double>) {                                          \
            d##or_##_(__VA_ARGS__);                                                                \
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {                             \
            c##un_##_(__VA_ARGS__);                                                                \
        } else {                                                                                   \
            z##un_##_(__VA_ARGS__);                                                                \
        }                                                                                          \
    } while (false)

/** The eigenvalue selection of schur and qz, read by the LAPACK callbacks below. */
thread_local SchurSort current_sort = SchurSort::None;

/** Whether an eigenvalue alpha / beta (beta = 0: infinite) is selected. */
bool selected(std::complex<double> alpha, std::complex<double> beta) {
    switch (current_sort) {
    case SchurSort::LeftHalfPlane:
        return beta != 0.0 && (alpha * std::conj(beta)).real() < 0;
    case SchurSort::RightHalfPlane:
        return beta != 0.0 && (alpha * std::conj(beta)).real() > 0;
    case SchurSort::InsideUnitCircle:
        return std::abs(alpha) < std::abs(beta);
    case SchurSort::OutsideUnitCircle:
        return std::abs(alpha) > std::abs(beta);
    default:
        return false;
    }
}

template <class R>
__LAPACK_bool select_real(R* wr, R* wi) {
    return selected({static_cast<double>(*wr), static_cast<double>(*wi)}, 1.0) ? 1 : 0;
}

template <class C>
__LAPACK_bool select_complex(C* w) {
    return selected({static_cast<double>(w->real()), static_cast<double>(w->imag())}, 1.0) ? 1 : 0;
}

template <class R>
__LAPACK_bool select_real_pencil(R* ar, R* ai, R* b) {
    return selected({static_cast<double>(*ar), static_cast<double>(*ai)}, static_cast<double>(*b))
               ? 1
               : 0;
}

template <class C>
__LAPACK_bool select_complex_pencil(C* a, C* b) {
    return selected({static_cast<double>(a->real()), static_cast<double>(a->imag())},
                    {static_cast<double>(b->real()), static_cast<double>(b->imag())})
               ? 1
               : 0;
}

template <class T>
Int query(T q) {
    return std::max<Int>(1, static_cast<Int>(std::real(q)));
}

/** Schur form a = z t zᴴ in place (a becomes t, vs gets z); returns info, sdim the count. */
template <class T>
Int gees(Int n, T* a, T* vs, Int& sdim) {
    Int info = 0;
    char jobvs = 'V';
    char sort = current_sort == SchurSort::None ? 'N' : 'S';
    Int lwork = -1;
    T q{};
    std::vector<__LAPACK_bool> bwork(static_cast<std::size_t>(std::max<Int>(n, 1)));
    if constexpr (kComplex<T>) {
        std::vector<T> w(static_cast<std::size_t>(std::max<Int>(n, 1)));
        std::vector<Real<T>> rwork(static_cast<std::size_t>(std::max<Int>(n, 1)));
        auto sel = &select_complex<T>;
        PYST_LAPACK(gees, &jobvs, &sort, sel, &n, a, &n, &sdim, w.data(), vs, &n, &q, &lwork,
                    rwork.data(), bwork.data(), &info);
        lwork = query(q);
        std::vector<T> work(static_cast<std::size_t>(lwork));
        PYST_LAPACK(gees, &jobvs, &sort, sel, &n, a, &n, &sdim, w.data(), vs, &n, work.data(),
                    &lwork, rwork.data(), bwork.data(), &info);
    } else {
        std::vector<T> wr(static_cast<std::size_t>(std::max<Int>(n, 1)));
        std::vector<T> wi(static_cast<std::size_t>(std::max<Int>(n, 1)));
        auto sel = &select_real<T>;
        PYST_LAPACK(gees, &jobvs, &sort, sel, &n, a, &n, &sdim, wr.data(), wi.data(), vs, &n, &q,
                    &lwork, bwork.data(), &info);
        lwork = query(q);
        std::vector<T> work(static_cast<std::size_t>(lwork));
        PYST_LAPACK(gees, &jobvs, &sort, sel, &n, a, &n, &sdim, wr.data(), wi.data(), vs, &n,
                    work.data(), &lwork, bwork.data(), &info);
    }
    return info;
}

/** Generalized Schur form a = q aa zᴴ, b = q bb zᴴ in place (a, b become aa, bb). */
template <class T>
Int gges(Int n, T* a, T* b, T* vsl, T* vsr, Int& sdim) {
    Int info = 0;
    char job = 'V';
    char sort = current_sort == SchurSort::None ? 'N' : 'S';
    Int lwork = -1;
    T q{};
    std::size_t len = static_cast<std::size_t>(std::max<Int>(n, 1));
    std::vector<__LAPACK_bool> bwork(len);
    std::vector<T> beta(len);
    if constexpr (kComplex<T>) {
        std::vector<T> alpha(len);
        std::vector<Real<T>> rwork(8 * len);
        auto sel = &select_complex_pencil<T>;
        PYST_LAPACK(gges, &job, &job, &sort, sel, &n, a, &n, b, &n, &sdim, alpha.data(),
                    beta.data(), vsl, &n, vsr, &n, &q, &lwork, rwork.data(), bwork.data(), &info);
        lwork = query(q);
        std::vector<T> work(static_cast<std::size_t>(lwork));
        PYST_LAPACK(gges, &job, &job, &sort, sel, &n, a, &n, b, &n, &sdim, alpha.data(),
                    beta.data(), vsl, &n, vsr, &n, work.data(), &lwork, rwork.data(), bwork.data(),
                    &info);
    } else {
        std::vector<T> ar(len);
        std::vector<T> ai(len);
        auto sel = &select_real_pencil<T>;
        PYST_LAPACK(gges, &job, &job, &sort, sel, &n, a, &n, b, &n, &sdim, ar.data(), ai.data(),
                    beta.data(), vsl, &n, vsr, &n, &q, &lwork, bwork.data(), &info);
        lwork = query(q);
        std::vector<T> work(static_cast<std::size_t>(lwork));
        PYST_LAPACK(gges, &job, &job, &sort, sel, &n, a, &n, b, &n, &sdim, ar.data(), ai.data(),
                    beta.data(), vsl, &n, vsr, &n, work.data(), &lwork, bwork.data(), &info);
    }
    return info;
}

DType real_dtype_of(DType d) {
    return d == DType::Complex64 ? DType::Float32 : (d == DType::Complex128 ? DType::Float64 : d);
}

DType complex_dtype_of(DType d) {
    return d == DType::Float32 || d == DType::Complex64 ? DType::Complex64 : DType::Complex128;
}

/** Restores the previous selection when a call ends, also on errors. */
struct SortScope {
    SchurSort saved;
    explicit SortScope(SchurSort s) : saved(current_sort) { current_sort = s; }
    ~SortScope() { current_sort = saved; }
    SortScope(const SortScope&) = delete;
    SortScope& operator=(const SortScope&) = delete;
};

/** C = op(A) B in C order with cblas; op is the conjugate transpose when `ta`. */
template <class T>
void gemm_rows(bool ta, bool tb, std::int64_t m, std::int64_t n, std::int64_t k, const T* a,
               std::int64_t lda, const T* b, std::int64_t ldb, T* c, std::int64_t ldc) {
    auto op = [](bool t) {
        return t ? (kComplex<T> ? CblasConjTrans : CblasTrans) : CblasNoTrans;
    };
    if (m == 0 || n == 0) {
        return;
    }
    if (k == 0) {
        std::fill(c, c + m * ldc, T(0));
        return;
    }
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemm(CblasRowMajor, op(ta), op(tb), m, n, k, 1.0, a, lda, b, ldb, 0.0, c, ldc);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemm(CblasRowMajor, op(ta), op(tb), m, n, k, 1.0F, a, lda, b, ldb, 0.0F, c, ldc);
    } else {
        T one(1), zero(0);
        if constexpr (std::is_same_v<T, std::complex<double>>) {
            cblas_zgemm(CblasRowMajor, op(ta), op(tb), m, n, k, &one, a, lda, b, ldb, &zero, c,
                        ldc);
        } else {
            cblas_cgemm(CblasRowMajor, op(ta), op(tb), m, n, k, &one, a, lda, b, ldb, &zero, c,
                        ldc);
        }
    }
}

/** Store a column-major n x n buffer into matrix t of a C-order stack. */
template <class T>
void put(const std::vector<T>& w, std::int64_t n, std::int64_t t, const NDArray& out) {
    store(w, n, t, n, n, out);
}

/** LinAlgError unless every matrix of the stack a is finite, before a decomposition that names
 * another function. */
void need_finite_stack(const NDArray& a_in, const char* function) {
    DType d = compute_dtype(a_in.dtype(), function);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    std::int64_t size = rows(a) * cols(a);
    std::int64_t count = shape_size(batch_of(a, 2), function);
    dispatch(d, [&]<class T>() {
        for (std::int64_t t = 0; t < count; ++t) {
            need_finite<T>(a, t, size, function, count);
        }
    });
}

void need_single(const NDArray& a, const char* function) {
    if (a.ndim() != 2) {
        throw ValueError(std::string(function) +
                         ": takes a single matrix, since the dimension of the result differs "
                         "between matrices; loop over the batch");
    }
}

} // namespace

SchurSort parse_sort(const std::string& name, const char* function) {
    if (name == "left_half_plane") {
        return SchurSort::LeftHalfPlane;
    }
    if (name == "right_half_plane") {
        return SchurSort::RightHalfPlane;
    }
    if (name == "inside_unit_circle") {
        return SchurSort::InsideUnitCircle;
    }
    if (name == "outside_unit_circle") {
        return SchurSort::OutsideUnitCircle;
    }
    throw ValueError(std::string(function) +
                     ": sort must be None, \"left_half_plane\", \"right_half_plane\", "
                     "\"inside_unit_circle\" or \"outside_unit_circle\"; pass one of these");
}

void hessenberg(const NDArray& a_in, NDArray& h, NDArray& q) {
    const char* name = "hessenberg";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    h = NDArray::allocate(d, a_in.shape());
    q = NDArray::allocate(d, a_in.shape());
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> w;
            std::vector<T> tau(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            for (std::int64_t t = lo; t < hi; ++t) {
                need_finite<T>(a, t, n * n, name, count);
                load(a, t, n, n, w);
                Int nn = n;
                Int ilo = 1;
                Int ihi = n;
                Int info = 0;
                if (n > 1) {
                    Int lwork = -1;
                    T qy{};
                    PYST_LAPACK(gehrd, &nn, &ilo, &ihi, w.data(), &nn, tau.data(), &qy, &lwork,
                                &info);
                    lwork = query(qy);
                    std::vector<T> work(static_cast<std::size_t>(lwork));
                    PYST_LAPACK(gehrd, &nn, &ilo, &ihi, w.data(), &nn, tau.data(), work.data(),
                                &lwork, &info);
                }
                std::vector<T> qw = w;
                // H is w with the reflectors below the subdiagonal cleared.
                for (std::int64_t j = 0; j < n; ++j) {
                    for (std::int64_t i = j + 2; i < n; ++i) {
                        w[static_cast<std::size_t>(i + j * n)] = T(0);
                    }
                }
                if (n > 1) {
                    Int lwork = -1;
                    T qy{};
                    PYST_LAPACK_ORUN(orghr, unghr, &nn, &ilo, &ihi, qw.data(), &nn, tau.data(), &qy,
                                     &lwork, &info);
                    lwork = query(qy);
                    std::vector<T> work(static_cast<std::size_t>(lwork));
                    PYST_LAPACK_ORUN(orghr, unghr, &nn, &ilo, &ihi, qw.data(), &nn, tau.data(),
                                     work.data(), &lwork, &info);
                } else if (n == 1) {
                    qw[0] = T(1);
                }
                put(w, n, t, h);
                put(qw, n, t, q);
            }
        });
    });
}

void schur(const NDArray& a_in, bool complex_output, SchurSort sort, NDArray& t_out, NDArray& z_out,
           NDArray& count_out) {
    const char* name = "schur";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    bool input_complex = d == DType::Complex64 || d == DType::Complex128;
    if (input_complex && !complex_output) {
        throw ValueError("schur: complex input has no real Schur form; use output=\"complex\"");
    }
    if (complex_output) {
        d = complex_dtype_of(d);
    }
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    t_out = NDArray::allocate(d, a_in.shape());
    z_out = NDArray::allocate(d, a_in.shape());
    count_out = NDArray::allocate(DType::Int64, batch);
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        auto* c = reinterpret_cast<std::int64_t*>(count_out.data());
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            // The selection is thread-local: every block sets it on the thread that runs it.
            SortScope scope(sort);
            std::vector<T> w;
            std::vector<T> vs(static_cast<std::size_t>(std::max<std::int64_t>(n * n, 1)));
            for (std::int64_t t = lo; t < hi; ++t) {
                need_finite<T>(a, t, n * n, name, count);
                load(a, t, n, n, w);
                Int sdim = 0;
                Int info = n == 0 ? 0 : gees<T>(n, w.data(), vs.data(), sdim);
                if (info > 0 && info <= n) {
                    fail(name, t, count, "did not converge in the QR algorithm",
                         "check the input for extreme values");
                }
                if (info == n + 1 || info == n + 2) {
                    fail(name, t, count,
                         "could not be reordered (eigenvalues too close to separate)",
                         "the selected eigenvalues are ill-conditioned");
                }
                put(w, n, t, t_out);
                put(vs, n, t, z_out);
                c[t] = sdim;
            }
        });
    });
}

void qz(const NDArray& a_in, const NDArray& b_in, bool complex_output, SchurSort sort, NDArray& aa,
        NDArray& bb, NDArray& q, NDArray& z, NDArray& count_out) {
    const char* name = "qz";
    need_square(a_in, name, "a");
    need_square(b_in, name, "b");
    std::int64_t n = rows(a_in);
    if (rows(b_in) != n) {
        throw ValueError("qz: 'a' and 'b' must have the same size; pass an n x n 'b' for an "
                         "n x n 'a'");
    }
    DType d = joint_dtype(a_in, b_in, name);
    bool input_complex = d == DType::Complex64 || d == DType::Complex128;
    if (input_complex && !complex_output) {
        throw ValueError("qz: complex input has no real generalized Schur form; use "
                         "output=\"complex\"");
    }
    if (complex_output) {
        d = complex_dtype_of(d);
    }
    Shape batch = broadcast_shapes(batch_of(a_in, 2), batch_of(b_in, 2), name);
    Shape full = with_core(batch, {n, n});
    NDArray a = contiguous(a_in, full, d);
    NDArray b = contiguous(b_in, full, d);
    aa = NDArray::allocate(d, full);
    bb = NDArray::allocate(d, full);
    q = NDArray::allocate(d, full);
    z = NDArray::allocate(d, full);
    count_out = NDArray::allocate(DType::Int64, batch);
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        auto* c = reinterpret_cast<std::int64_t*>(count_out.data());
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            SortScope scope(sort);
            std::vector<T> wa;
            std::vector<T> wb;
            std::vector<T> vl(static_cast<std::size_t>(std::max<std::int64_t>(n * n, 1)));
            std::vector<T> vr(static_cast<std::size_t>(std::max<std::int64_t>(n * n, 1)));
            for (std::int64_t t = lo; t < hi; ++t) {
                need_finite<T>(a, t, n * n, name, count);
                need_finite<T>(b, t, n * n, name, count);
                load(a, t, n, n, wa);
                load(b, t, n, n, wb);
                Int sdim = 0;
                Int info =
                    n == 0 ? 0 : gges<T>(n, wa.data(), wb.data(), vl.data(), vr.data(), sdim);
                if (info > 0 && info <= n + 1) {
                    fail(name, t, count, "did not converge in the QZ algorithm",
                         "check the input for extreme values");
                }
                if (info > n + 1) {
                    fail(name, t, count,
                         "could not be reordered (eigenvalues too close to separate)",
                         "the selected eigenvalues are ill-conditioned");
                }
                put(wa, n, t, aa);
                put(wb, n, t, bb);
                put(vl, n, t, q);
                put(vr, n, t, z);
                c[t] = sdim;
            }
        });
    });
}

void polar(const NDArray& a_in, bool left, NDArray& u_out, NDArray& p_out) {
    const char* name = "polar";
    need_matrix(a_in, name, "a");
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    std::int64_t k = std::min(m, n);
    need_finite_stack(a_in, name);
    NDArray u;
    NDArray s;
    NDArray vh;
    svd(a_in, false, true, u, s, vh);
    DType d = u.dtype();
    Shape batch = batch_of(a_in, 2);
    std::int64_t side = left ? m : n;
    u_out = NDArray::allocate(d, with_core(batch, {m, n}));
    p_out = NDArray::allocate(d, with_core(batch, {side, side}));
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        for_each_matrix(count, std::max(m, n), [&](std::int64_t lo, std::int64_t hi) {
            for (std::int64_t t = lo; t < hi; ++t) {
                const T* uu = reinterpret_cast<const T*>(u.data()) + t * m * k;
                const T* vv = reinterpret_cast<const T*>(vh.data()) + t * k * n;
                const auto* ss = reinterpret_cast<const Real<T>*>(s.data()) + t * k;
                T* uo = reinterpret_cast<T*>(u_out.data()) + t * m * n;
                T* po = reinterpret_cast<T*>(p_out.data()) + t * side * side;
                // u = U Vh; p = Vhᴴ S Vh (right) or U S Uᴴ (left), as gemm products.
                gemm_rows<T>(false, false, m, n, k, uu, k, vv, n, uo, n);
                std::vector<T> scaled(
                    static_cast<std::size_t>(std::max<std::int64_t>(side * k, 1)));
                for (std::int64_t l = 0; l < k; ++l) {
                    for (std::int64_t i = 0; i < side; ++i) {
                        // Row l of S Vh (right) or of S Uᴴ (left), as a k x side block.
                        T x = left ? conj_of(uu[i * k + l]) : vv[l * n + i];
                        scaled[static_cast<std::size_t>(l * side + i)] = ss[l] * x;
                    }
                }
                if (left) {
                    gemm_rows<T>(false, false, side, side, k, uu, k, scaled.data(), side, po, side);
                } else {
                    gemm_rows<T>(true, false, side, side, k, vv, n, scaled.data(), side, po, side);
                }
            }
        });
    });
}

NDArray null_space(const NDArray& a_in, double rtol) {
    const char* name = "null_space";
    need_matrix(a_in, name, "a");
    need_single(a_in, name);
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    need_finite_stack(a_in, name);
    NDArray u;
    NDArray s;
    NDArray vh;
    svd(a_in, true, true, u, s, vh);
    double tol = rtol < 0 ? default_rtol(a_in) : rtol;
    DType d = vh.dtype();
    NDArray out;
    dispatch(d, [&]<class T>() {
        const auto* ss = reinterpret_cast<const Real<T>*>(s.data());
        std::int64_t k = std::min(m, n);
        std::int64_t r = 0;
        for (std::int64_t i = 0; i < k; ++i) {
            r += static_cast<double>(ss[i]) > tol * static_cast<double>(k > 0 ? ss[0] : 0) ? 1 : 0;
        }
        out = NDArray::allocate(d, {n, n - r});
        const T* v = reinterpret_cast<const T*>(vh.data());
        T* o = reinterpret_cast<T*>(out.data());
        // The rows of vh from the rank on, conjugated, as columns.
        for (std::int64_t i = 0; i < n; ++i) {
            for (std::int64_t j = r; j < n; ++j) {
                o[i * (n - r) + (j - r)] = conj_of(v[j * n + i]);
            }
        }
    });
    return out;
}

NDArray column_space(const NDArray& a_in, double rtol) {
    const char* name = "column_space";
    need_matrix(a_in, name, "a");
    need_single(a_in, name);
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    need_finite_stack(a_in, name);
    NDArray u;
    NDArray s;
    NDArray vh;
    svd(a_in, false, true, u, s, vh);
    double tol = rtol < 0 ? default_rtol(a_in) : rtol;
    DType d = u.dtype();
    NDArray out;
    dispatch(d, [&]<class T>() {
        const auto* ss = reinterpret_cast<const Real<T>*>(s.data());
        std::int64_t k = std::min(m, n);
        std::int64_t r = 0;
        for (std::int64_t i = 0; i < k; ++i) {
            r += static_cast<double>(ss[i]) > tol * static_cast<double>(k > 0 ? ss[0] : 0) ? 1 : 0;
        }
        out = NDArray::allocate(d, {m, r});
        const T* uu = reinterpret_cast<const T*>(u.data());
        T* o = reinterpret_cast<T*>(out.data());
        for (std::int64_t i = 0; i < m; ++i) {
            std::copy(uu + i * k, uu + i * k + r, o + i * r);
        }
    });
    return out;
}

NDArray subspace_angles(const NDArray& a_in, const NDArray& b_in) {
    const char* name = "subspace_angles";
    need_matrix(a_in, name, "a");
    need_matrix(b_in, name, "b");
    need_single(a_in, name);
    need_single(b_in, name);
    if (rows(a_in) != rows(b_in)) {
        throw ValueError("subspace_angles: 'a' and 'b' must have the same number of rows; "
                         "pass bases of subspaces of the same space");
    }
    DType d = joint_dtype(a_in, b_in, name);
    need_finite_stack(a_in, name);
    need_finite_stack(b_in, name);
    NDArray qa = column_space(contiguous(a_in, a_in.shape(), d), -1);
    NDArray qb = column_space(contiguous(b_in, b_in.shape(), d), -1);
    std::int64_t m = rows(qa);
    std::int64_t ka = cols(qa);
    std::int64_t kb = cols(qb);
    std::int64_t k = std::min(ka, kb);
    NDArray out = NDArray::allocate(real_dtype_of(d), {k});
    dispatch(d, [&]<class T>() {
        const T* x = reinterpret_cast<const T*>(qa.data());
        const T* y = reinterpret_cast<const T*>(qb.data());
        // c = qaᴴ qb (ka x kb): its singular values are the cosines.
        NDArray c = NDArray::allocate(d, {ka, kb});
        T* cp = reinterpret_cast<T*>(c.data());
        gemm_rows<T>(true, false, ka, kb, m, x, ka, y, kb, cp, kb);
        // Small angles from sines (Björck–Golub): the singular values of the part of the
        // smaller basis outside the span of the larger one.
        bool a_larger = ka >= kb;
        std::int64_t kk = a_larger ? kb : ka;
        NDArray rest = NDArray::allocate(d, {m, kk});
        T* rp = reinterpret_cast<T*>(rest.data());
        if (a_larger) {
            gemm_rows<T>(false, false, m, kb, ka, x, ka, cp, kb, rp, kk);
        } else {
            // qb cᴴ: (m x kb) times (kb x ka).
            NDArray ch = NDArray::allocate(d, {kb, ka});
            T* hp = reinterpret_cast<T*>(ch.data());
            for (std::int64_t i = 0; i < ka; ++i) {
                for (std::int64_t j = 0; j < kb; ++j) {
                    hp[j * ka + i] = conj_of(cp[i * kb + j]);
                }
            }
            gemm_rows<T>(false, false, m, ka, kb, y, kb, hp, ka, rp, kk);
        }
        for (std::int64_t l = 0; l < m; ++l) {
            for (std::int64_t j = 0; j < kk; ++j) {
                T v = a_larger ? y[l * kb + j] : x[l * ka + j];
                rp[l * kk + j] = v - rp[l * kk + j];
            }
        }
        NDArray u;
        NDArray sc;
        NDArray vh;
        svd(c, false, false, u, sc, vh);
        NDArray ss;
        svd(rest, false, false, u, ss, vh);
        const auto* cosines = reinterpret_cast<const Real<T>*>(sc.data()); // descending
        const auto* sines = reinterpret_cast<const Real<T>*>(ss.data());   // descending
        auto* o = reinterpret_cast<Real<T>*>(out.data());
        std::int64_t ks = std::min(m, kk);
        for (std::int64_t i = 0; i < k; ++i) {
            // Angle i in ascending order: cosine i (descending), sine k - 1 - i (descending).
            Real<T> cs = std::clamp(cosines[i], Real<T>(-1), Real<T>(1));
            std::int64_t si = k - 1 - i;
            Real<T> sn = si < ks ? std::clamp(sines[si], Real<T>(-1), Real<T>(1)) : Real<T>(0);
            o[i] = cs * cs >= Real<T>(0.5) ? std::asin(sn) : std::acos(cs);
        }
    });
    return out;
}

void eig_tridiagonal(const NDArray& d_in, const NDArray& e_in, bool vectors, const EigRange& range,
                     NDArray& w, NDArray& v) {
    const char* name = "eig_tridiagonal";
    if (d_in.ndim() < 1 || e_in.ndim() < 1) {
        throw ValueError("eig_tridiagonal: 'd' and 'e' must have at least one axis; pass the "
                         "diagonal and off-diagonal as arrays of shape (n,) and (n - 1,)");
    }
    std::int64_t n = d_in.shape().back();
    if (e_in.shape().back() != std::max<std::int64_t>(n - 1, 0)) {
        throw ValueError("eig_tridiagonal: 'e' must have one entry fewer than 'd'; pass "
                         "the n - 1 off-diagonal entries");
    }
    DType d = joint_dtype(d_in, e_in, name);
    if (d == DType::Complex64 || d == DType::Complex128) {
        throw TypeError("eig_tridiagonal: takes the real diagonals of a symmetric tridiagonal "
                        "matrix; for a Hermitian one use eig with structure=\"hermitian\"");
    }
    if (range.by_index && (range.first < 0 || range.last < range.first || range.last > n)) {
        throw ValueError(
            "eig_tridiagonal: index_range must satisfy 0 <= first <= last <= " + std::to_string(n) +
            "; pass index_range=(first, last) within these bounds");
    }
    Shape batch = broadcast_shapes(Shape(d_in.shape().begin(), d_in.shape().end() - 1),
                                   Shape(e_in.shape().begin(), e_in.shape().end() - 1), name);
    std::int64_t count = shape_size(batch, name);
    if (range.by_value && count != 1) {
        throw ValueError("eig_tridiagonal: value_range takes a single matrix, since the number of "
                         "eigenvalues found differs between matrices; loop over the batch");
    }
    NDArray dd = contiguous(d_in, with_core(batch, {n}), d);
    NDArray ee = contiguous(e_in, with_core(batch, {std::max<std::int64_t>(n - 1, 0)}), d);
    if (count == 0) {
        std::int64_t width = range.by_index ? range.last - range.first : n;
        w = NDArray::allocate(d, with_core(batch, {width}));
        if (vectors) {
            v = NDArray::allocate(d, with_core(batch, {n, width}));
        }
        return;
    }
    dispatch(d, [&]<class T>() {
        if constexpr (!kComplex<T>) {
            std::int64_t width = range.by_index ? range.last - range.first : n;
            std::vector<T> diag;
            std::vector<T> off;
            std::vector<T> values(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            std::vector<T> z(static_cast<std::size_t>(std::max<std::int64_t>(n * n, 1)));
            for (std::int64_t t = 0; t < count; ++t) {
                const T* dp = reinterpret_cast<const T*>(dd.data()) + t * n;
                const T* ep =
                    reinterpret_cast<const T*>(ee.data()) + t * std::max<std::int64_t>(n - 1, 0);
                if (!all_finite(dp, n) || !all_finite(ep, std::max<std::int64_t>(n - 1, 0))) {
                    fail_not_finite(name, t, count);
                }
                diag.assign(dp, dp + n);
                off.assign(ep, ep + std::max<std::int64_t>(n - 1, 0));
                off.push_back(T(0));
                Int nn = n;
                Int found = n;
                Int info = 0;
                char jobz = vectors ? 'V' : 'N';
                if (n > 0 && !range.by_index && !range.by_value) {
                    Int lwork = -1;
                    Int liwork = -1;
                    T qy{};
                    Int iq = 0;
                    PYST_LAPACK(stevd, &jobz, &nn, diag.data(), off.data(), z.data(), &nn, &qy,
                                &lwork, &iq, &liwork, &info);
                    lwork = query(qy);
                    liwork = std::max<Int>(1, iq);
                    std::vector<T> work(static_cast<std::size_t>(lwork));
                    std::vector<Int> iwork(static_cast<std::size_t>(liwork));
                    PYST_LAPACK(stevd, &jobz, &nn, diag.data(), off.data(), z.data(), &nn,
                                work.data(), &lwork, iwork.data(), &liwork, &info);
                    std::copy(diag.begin(), diag.end(), values.begin());
                } else if (n > 0 && width > 0) {
                    char rng = range.by_index ? 'I' : 'V';
                    T vl = static_cast<T>(range.low);
                    T vu = static_cast<T>(range.high);
                    Int il = range.first + 1;
                    Int iu = range.last;
                    T abstol = 0;
                    std::vector<Int> isuppz(static_cast<std::size_t>(2 * n));
                    Int lwork = -1;
                    Int liwork = -1;
                    T qy{};
                    Int iq = 0;
                    PYST_LAPACK(stevr, &jobz, &rng, &nn, diag.data(), off.data(), &vl, &vu, &il,
                                &iu, &abstol, &found, values.data(), z.data(), &nn, isuppz.data(),
                                &qy, &lwork, &iq, &liwork, &info);
                    lwork = query(qy);
                    liwork = std::max<Int>(1, iq);
                    std::vector<T> work(static_cast<std::size_t>(lwork));
                    std::vector<Int> iwork(static_cast<std::size_t>(liwork));
                    PYST_LAPACK(stevr, &jobz, &rng, &nn, diag.data(), off.data(), &vl, &vu, &il,
                                &iu, &abstol, &found, values.data(), z.data(), &nn, isuppz.data(),
                                work.data(), &lwork, iwork.data(), &liwork, &info);
                } else {
                    found = 0;
                }
                if (info > 0) {
                    fail(name, t, count, "did not converge in the eigenvalue solver",
                         "check the input for extreme values");
                }
                if (t == 0) {
                    std::int64_t cols_out = range.by_value ? found : width;
                    w = NDArray::allocate(d, with_core(batch, {cols_out}));
                    if (vectors) {
                        v = NDArray::allocate(d, with_core(batch, {n, cols_out}));
                    }
                }
                std::int64_t out_cols = found;
                T* wo = reinterpret_cast<T*>(w.data()) + t * out_cols;
                std::copy(values.begin(), values.begin() + out_cols, wo);
                if (vectors) {
                    T* vo = reinterpret_cast<T*>(v.data()) + t * n * out_cols;
                    // The sign rule of section 3 (the largest entry positive), then the
                    // column-major z into C order.
                    for (std::int64_t j = 0; j < out_cols; ++j) {
                        T* col = z.data() + j * n;
                        std::int64_t best = 0;
                        for (std::int64_t i = 1; i < n; ++i) {
                            if (std::abs(col[i]) > std::abs(col[best])) {
                                best = i;
                            }
                        }
                        if (col[best] < 0) {
                            for (std::int64_t i = 0; i < n; ++i) {
                                col[i] = -col[i];
                            }
                        }
                    }
                    if (out_cols > 0) {
                        transpose_copy(z.data(), out_cols, n, n, vo, out_cols);
                    }
                }
            }
        }
    });
}

#undef PYST_LAPACK
#undef PYST_LAPACK_ORUN

} // namespace pyst::linalg

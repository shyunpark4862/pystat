// SPDX-License-Identifier: MIT
/**
 * @file
 * QR, SVD, eigenvalues, least squares, rank, pseudo-inverse, norms and condition numbers
 * (docs/design/linalg.md section 3).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include <Accelerate/Accelerate.h>

#include <arm_neon.h>

#include "array/iterate.hpp"
#include "base/assert.hpp"
#include "base/thread_pool.hpp"
#include "base/workspace.hpp"
#include "linalg/blas.hpp"
#include "linalg/common.hpp"
#include "linalg/linalg.hpp"

namespace pyst::linalg {

using namespace detail;

namespace {

template <class T>
using Complex = std::complex<Real<T>>;

/** The largest order of the real symmetric eigenproblems solved by small_jacobi, and of the
 * smaller side of the real singular value problems solved by small_svd (whose larger side is at
 * most twice that). */
constexpr std::int64_t kSmallJacobi = 8;

/** The largest orders of the symmetric eigenproblems given to small_jacobi with and without
 * the vectors: above them syevd is faster (measured per matrix in batches). */
constexpr std::int64_t kJacobiEigh = 6;
constexpr std::int64_t kJacobiEighValues = 5;

/** The largest smaller side of the singular values computed alone by small_svd: above it the
 * bidiagonal reduction of LAPACK is faster without the vectors. */
constexpr std::int64_t kSmallJacobiValues = 6;

/** The largest smaller side of the singular value problems with vectors solved by small_svd
 * (whose larger side is at most twice that); from kSmallJacobi on, its rotations run in
 * parallel order. */
constexpr std::int64_t kSmallSvd = 16;

/** Whether a real m x n SVD with job 'N', 'S' or 'A' goes to small_svd. */
inline bool small_svd_applies(std::int64_t m, std::int64_t n, char job) {
    std::int64_t k = std::min(m, n), big = std::max(m, n);
    return job == 'N' ? k <= kSmallJacobiValues && big <= 2 * kSmallJacobi
                      : k <= kSmallSvd && big <= 2 * kSmallSvd;
}

/**
 * Eigenvalues (ascending, into w) and, when z is not null, eigenvectors (the columns of the
 * column-major n x n z) of the real symmetric matrix in the lower triangle of the column-major
 * a, by cyclic Jacobi rotations (Rutishauser's formulas): an off-diagonal entry is set to zero
 * without a rotation once it is negligible next to both diagonal entries, and sweeps stop when
 * none is left. Small orders converge in a few sweeps, without the per-matrix overhead of LAPACK.
 */
template <class T>
void small_jacobi(std::int64_t n, const T* a, T* w, T* z) {
    T s[kSmallJacobi][kSmallJacobi];
    T v[kSmallJacobi][kSmallJacobi];
    for (std::int64_t j = 0; j < n; ++j) {
        for (std::int64_t i = j; i < n; ++i) {
            s[i][j] = s[j][i] = a[i + j * n];
        }
        for (std::int64_t i = 0; i < n; ++i) {
            v[i][j] = T(i == j);
        }
    }
    for (int sweep = 0; sweep < 64; ++sweep) {
        bool rotated = false;
        for (std::int64_t p = 0; p < n - 1; ++p) {
            for (std::int64_t q = p + 1; q < n; ++q) {
                T apq = s[p][q];
                if (apq == T(0)) {
                    continue;
                }
                T g = T(100) * std::abs(apq);
                T app = s[p][p], aqq = s[q][q];
                if (std::abs(app) + g == std::abs(app) && std::abs(aqq) + g == std::abs(aqq)) {
                    s[p][q] = s[q][p] = T(0);
                    continue;
                }
                rotated = true;
                T h = aqq - app;
                T tan;
                if (std::abs(h) + g == std::abs(h)) {
                    tan = apq / h;
                } else {
                    T theta = T(0.5) * h / apq;
                    tan = T(1) / (std::abs(theta) + std::sqrt(T(1) + theta * theta));
                    if (theta < T(0)) {
                        tan = -tan;
                    }
                }
                T c = T(1) / std::sqrt(T(1) + tan * tan);
                T sn = tan * c;
                T tau = sn / (T(1) + c);
                T d = tan * apq;
                s[p][p] = app - d;
                s[q][q] = aqq + d;
                s[p][q] = s[q][p] = T(0);
                for (std::int64_t r = 0; r < n; ++r) {
                    if (r != p && r != q) {
                        T x = s[r][p], y = s[r][q];
                        T nx = x - sn * (y + tau * x);
                        T ny = y + sn * (x - tau * y);
                        s[r][p] = s[p][r] = nx;
                        s[r][q] = s[q][r] = ny;
                    }
                }
                if (z != nullptr) {
                    for (std::int64_t r = 0; r < n; ++r) {
                        T x = v[r][p], y = v[r][q];
                        v[r][p] = x - sn * (y + tau * x);
                        v[r][q] = y + sn * (x - tau * y);
                    }
                }
            }
        }
        if (!rotated) {
            break;
        }
    }
    // Ascending order, ties in index order.
    std::int64_t order[kSmallJacobi];
    for (std::int64_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    std::stable_sort(order, order + n,
                     [&](std::int64_t x, std::int64_t y) { return s[x][x] < s[y][y]; });
    for (std::int64_t j = 0; j < n; ++j) {
        w[j] = s[order[j]][order[j]];
        if (z != nullptr) {
            for (std::int64_t i = 0; i < n; ++i) {
                z[i + j * n] = v[i][order[j]];
            }
        }
    }
}

/**
 * fix_phase on columns 0 .. c of the C-order m x ld matrix u, row by row so that memory is read
 * in order; the factors go to `phase` (c elements).
 */
template <class T>
void fix_phase_columns(T* u, std::int64_t m, std::int64_t ld, std::int64_t c, T* phase) {
    auto size = workspace<Real<T>, kSignRuleSlot + 1>(c);
    auto best = workspace<std::int64_t, kSignRuleSlot + 2>(c);
    std::fill_n(size.data(), c, Real<T>(-1));
    std::fill_n(best.data(), c, std::int64_t{0});
    std::fill_n(phase, c, T(1));
    for (std::int64_t i = 0; i < m; ++i) {
        const T* row = u + i * ld;
        for (std::int64_t j = 0; j < c; ++j) {
            Real<T> a = std::abs(row[j]);
            if (a > size[static_cast<std::size_t>(j)]) {
                size[static_cast<std::size_t>(j)] = a;
                best[static_cast<std::size_t>(j)] = i;
            }
        }
    }
    bool any = false;
    for (std::int64_t j = 0; j < c; ++j) {
        auto jj = static_cast<std::size_t>(j);
        if (size[jj] > 0) {
            phase[jj] = conj_of(u[best[jj] * ld + j] / size[jj]);
            any = true;
        }
    }
    if (!any) {
        return;
    }
    for (std::int64_t i = 0; i < m; ++i) {
        T* row = u + i * ld;
        for (std::int64_t j = 0; j < c; ++j) {
            if (size[static_cast<std::size_t>(j)] > 0) {
                row[j] *= phase[static_cast<std::size_t>(j)];
            }
        }
    }
    for (std::int64_t j = 0; j < c; ++j) {
        auto jj = static_cast<std::size_t>(j);
        if (size[jj] > 0) {
            u[best[jj] * ld + j] = T(size[jj]);
        }
    }
}

/**
 * SVD of a real m x n matrix (m >= n, n <= kSmallSvd, m <= 2 kSmallSvd), entry (i, j) at
 * a[i ra + j ca], by one-sided Jacobi rotations (Hestenes): columns are rotated until every pair
 * is orthogonal to working precision relative to their norms, pair after pair in row-cyclic
 * order up to kSmallJacobi columns, and beyond in parallel (round-robin) order, where each round
 * rotates n / 2 disjoint pairs whose products and rotations are independent of one another, so
 * that they overlap instead of waiting on one another's divisions and roots; the singular values
 * are the column norms (descending), u the normalized columns (C order, m x ku with ku = n or m),
 * vh the transposed rotations (C order, n x n). The matrix is first scaled by a power of two so
 * that its largest entry is near 1. A column of u without a column of a (a vanishing one, or one
 * past n) is the coordinate direction least in the span of the others, orthogonalized twice. u
 * and vh may be null for the values only.
 */
template <class T>
void small_svd(const T* a, std::int64_t m, std::int64_t n, std::int64_t ra, std::int64_t ca, T* s,
               T* u, std::int64_t ku, T* vh) {
    constexpr std::int64_t kRows = 2 * kSmallSvd;
    T g[kSmallSvd][kRows];     // g[j][i]: entry i of column j
    T v[kSmallSvd][kSmallSvd]; // v[j][i]: entry i of column j of the rotations
    T top = 0;
    for (std::int64_t i = 0; i < m; ++i) {
        for (std::int64_t j = 0; j < n; ++j) {
            top = std::max(top, std::abs(a[i * ra + j * ca]));
        }
    }
    int e = 0;
    if (top > T(0)) {
        std::frexp(top, &e);
    }
    for (std::int64_t j = 0; j < n; ++j) {
        for (std::int64_t i = 0; i < m; ++i) {
            g[j][i] = std::ldexp(a[i * ra + j * ca], -e);
        }
        for (std::int64_t i = 0; i < n; ++i) {
            v[j][i] = T(i == j);
        }
    }
    bool vectors = u != nullptr;
    T eps = std::numeric_limits<T>::epsilon();
    // Squared column norms, computed at the start of each sweep and updated by the rotations
    // within it.
    T sq[kSmallSvd];
    // The rounds of the parallel order: positions 0 .. even - 1 (one past n for odd n, a column
    // that pairs with nothing), position 0 fixed and the others turning by one each round.
    std::int64_t even = n + (n % 2);
    std::int64_t ring[kSmallSvd];
    for (std::int64_t j = 0; j < even; ++j) {
        ring[j] = j;
    }
    for (int sweep = 0; sweep < 64; ++sweep) {
        bool rotated = false;
        for (std::int64_t j = 0; j < n; ++j) {
            T sum = 0;
            for (std::int64_t i = 0; i < m; ++i) {
                sum += g[j][i] * g[j][i];
            }
            sq[j] = sum;
        }
        if (n > kSmallJacobi) {
            for (std::int64_t round = 0; round + 1 < even; ++round) {
                std::int64_t ps[kSmallSvd / 2], qs[kSmallSvd / 2];
                std::int64_t pairs = 0;
                for (std::int64_t t = 0; t < even / 2; ++t) {
                    std::int64_t x = ring[t], y = ring[even - 1 - t];
                    if (x < n && y < n) {
                        ps[pairs] = std::min(x, y);
                        qs[pairs] = std::max(x, y);
                        ++pairs;
                    }
                }
                T cs[kSmallSvd / 2], sns[kSmallSvd / 2];
                bool turn[kSmallSvd / 2];
                for (std::int64_t t = 0; t < pairs; ++t) {
                    std::int64_t pp = ps[t], qq = qs[t];
                    T alpha = sq[pp], beta = sq[qq], gamma = 0;
                    for (std::int64_t i = 0; i < m; ++i) {
                        gamma += g[pp][i] * g[qq][i];
                    }
                    turn[t] = std::abs(gamma) > eps * std::sqrt(alpha * beta);
                    T zeta = (beta - alpha) / (T(2) * gamma);
                    T tan = T(1) / (std::abs(zeta) + std::sqrt(T(1) + zeta * zeta));
                    if (zeta < T(0)) {
                        tan = -tan;
                    }
                    cs[t] = T(1) / std::sqrt(T(1) + tan * tan);
                    sns[t] = cs[t] * tan;
                    if (turn[t]) {
                        sq[pp] = std::max(T(0), alpha - tan * gamma);
                        sq[qq] = beta + tan * gamma;
                    }
                }
                for (std::int64_t t = 0; t < pairs; ++t) {
                    if (!turn[t]) {
                        continue;
                    }
                    rotated = true;
                    std::int64_t pp = ps[t], qq = qs[t];
                    T c = cs[t], sn = sns[t];
                    for (std::int64_t i = 0; i < m; ++i) {
                        T x = g[pp][i], y = g[qq][i];
                        g[pp][i] = c * x - sn * y;
                        g[qq][i] = sn * x + c * y;
                    }
                    if (vectors) {
                        for (std::int64_t i = 0; i < n; ++i) {
                            T x = v[pp][i], y = v[qq][i];
                            v[pp][i] = c * x - sn * y;
                            v[qq][i] = sn * x + c * y;
                        }
                    }
                }
                std::int64_t last = ring[even - 1];
                for (std::int64_t j = even - 1; j > 1; --j) {
                    ring[j] = ring[j - 1];
                }
                ring[1] = last;
            }
            if (!rotated) {
                break;
            }
            continue;
        }
        for (std::int64_t p = 0; p < n - 1; ++p) {
            for (std::int64_t q = p + 1; q < n; ++q) {
                T alpha = sq[p], beta = sq[q], gamma = 0;
                for (std::int64_t i = 0; i < m; ++i) {
                    gamma += g[p][i] * g[q][i];
                }
                if (!(std::abs(gamma) > eps * std::sqrt(alpha * beta))) {
                    continue;
                }
                rotated = true;
                T zeta = (beta - alpha) / (T(2) * gamma);
                T tan = T(1) / (std::abs(zeta) + std::sqrt(T(1) + zeta * zeta));
                if (zeta < T(0)) {
                    tan = -tan;
                }
                T c = T(1) / std::sqrt(T(1) + tan * tan);
                T sn = c * tan;
                sq[p] = std::max(T(0), alpha - tan * gamma);
                sq[q] = beta + tan * gamma;
                for (std::int64_t i = 0; i < m; ++i) {
                    T x = g[p][i], y = g[q][i];
                    g[p][i] = c * x - sn * y;
                    g[q][i] = sn * x + c * y;
                }
                if (vectors) {
                    for (std::int64_t i = 0; i < n; ++i) {
                        T x = v[p][i], y = v[q][i];
                        v[p][i] = c * x - sn * y;
                        v[q][i] = sn * x + c * y;
                    }
                }
            }
        }
        if (!rotated) {
            break;
        }
    }
    T norm[kSmallSvd];
    std::int64_t order[kSmallSvd];
    for (std::int64_t j = 0; j < n; ++j) {
        T sum = 0;
        for (std::int64_t i = 0; i < m; ++i) {
            sum += g[j][i] * g[j][i];
        }
        norm[j] = std::sqrt(sum);
        order[j] = j;
    }
    // Descending, ties in index order.
    std::stable_sort(order, order + n,
                     [&](std::int64_t x, std::int64_t y) { return norm[x] > norm[y]; });
    for (std::int64_t j = 0; j < n; ++j) {
        s[j] = std::ldexp(norm[order[j]], e);
    }
    if (!vectors) {
        return;
    }
    // Columns of u (q[j][i]) in descending order of the singular values.
    T q[kRows][kRows];
    T tiny = std::numeric_limits<T>::min() / eps;
    auto present = [&](std::int64_t j) {
        return j < n && norm[order[j]] > tiny;
    };
    for (std::int64_t j = 0; j < ku; ++j) {
        if (present(j)) {
            std::int64_t c = order[j];
            for (std::int64_t i = 0; i < m; ++i) {
                q[j][i] = g[c][i] / norm[c];
            }
            continue;
        }
        std::fill(q[j], q[j] + m, T(0));
    }
    for (std::int64_t j = 0; j < ku; ++j) {
        if (present(j)) {
            continue;
        }
        // The coordinate direction with the smallest weight in the columns filled so far.
        std::int64_t best = 0;
        T least = std::numeric_limits<T>::infinity();
        for (std::int64_t i = 0; i < m; ++i) {
            T w = 0;
            for (std::int64_t k = 0; k < ku; ++k) {
                if (k != j) {
                    w += q[k][i] * q[k][i];
                }
            }
            if (w < least) {
                least = w;
                best = i;
            }
        }
        q[j][best] = T(1);
        for (int pass = 0; pass < 2; ++pass) {
            for (std::int64_t k = 0; k < ku; ++k) {
                if (k == j) {
                    continue;
                }
                T d = 0;
                for (std::int64_t i = 0; i < m; ++i) {
                    d += q[k][i] * q[j][i];
                }
                for (std::int64_t i = 0; i < m; ++i) {
                    q[j][i] -= d * q[k][i];
                }
            }
        }
        T r = 0;
        for (std::int64_t i = 0; i < m; ++i) {
            r += q[j][i] * q[j][i];
        }
        r = std::sqrt(r);
        for (std::int64_t i = 0; i < m; ++i) {
            q[j][i] /= r;
        }
    }
    for (std::int64_t i = 0; i < m; ++i) {
        for (std::int64_t j = 0; j < ku; ++j) {
            u[i * ku + j] = q[j][i];
        }
    }
    for (std::int64_t j = 0; j < n; ++j) {
        for (std::int64_t i = 0; i < n; ++i) {
            vh[j * n + i] = v[order[j]][i];
        }
    }
}

/**
 * The sign rule on singular vectors: u (m x ku, C order) gets its phases by columns and the
 * first k rows of vh (kv x n) follow; the rows of vh past k get their own.
 */
template <class T>
void sign_rule(std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t ku, std::int64_t kv,
               T* u, T* vh) {
    auto phase = workspace<T, kSignRuleSlot>(ku);
    fix_phase_columns(u, m, ku, ku, phase.data());
    for (std::int64_t j = 0; j < k; ++j) {
        T back = conj_of(phase[static_cast<std::size_t>(j)]);
        for (std::int64_t i = 0; i < n; ++i) {
            vh[j * n + i] *= back;
        }
    }
    for (std::int64_t j = k; j < kv; ++j) {
        fix_phase(vh + j * n, n, 1);
    }
}

/**
 * SVD of one C-order m x n matrix, or with `columns` of a tall one (m > n) stored column-major.
 * The C-order matrix read column-major is F = aᵀ; with
 * F = U_F S Vh_F, a = Vh_Fᵀ S U_Fᵀ, and Vh_F (column-major) read in C order is u while U_F read in
 * C order is vh: no transposition is needed. `job` is 'N', 'S' or 'A'; u is m x ku and vh is
 * kv x n in C order (ku = kv = min(m, n) for 'S', m and n for 'A').
 */
template <class T>
void svd_one(const T* a, std::int64_t m, std::int64_t n, char job, Real<T>* s, T* u, T* vh,
             const char* function, std::int64_t t, std::int64_t count, bool columns = false) {
    std::int64_t k = std::min(m, n);
    if (k == 0) {
        return;
    }
    // Accelerate's gesdd is about 10% faster on tall matrices, so the tall orientation is
    // factored: F = aᵀ (the C-order data read column-major) when m <= n, a itself (copied
    // column-major) otherwise. One pass copies (gesdd overwrites) and checks finiteness.
    bool wide = m < n;
    if (!all_finite(a, m * n)) {
        fail_not_finite(function, t, count);
    }
    if constexpr (!is_complex_v<T>) {
        if (job == 'N' && small_svd_applies(m, n, job)) {
            {
                small_svd<T>(a, std::max(m, n), k, wide ? 1 : n, wide ? n : 1, s, nullptr, 0,
                             nullptr);
                return;
            }
        }
        if (job != 'N' && small_svd_applies(m, n, job)) {
            std::int64_t ku = job == 'A' ? m : k;
            std::int64_t kv = job == 'A' ? n : k;
            if (!wide) {
                small_svd(a, m, n, n, 1, s, u, ku, vh);
            } else {
                // aᵀ = u' s vh' gives a = vh'ᵀ s u'ᵀ: u' (n x kv) and vh' (m x m) are written
                // into buffers and transposed into vh and u.
                auto ut = workspace<T, kSvdSlot + 3>(n * kv);
                auto vt = workspace<T, kSvdSlot + 4>(m * m);
                small_svd(a, n, m, 1, n, s, ut.data(), kv, vt.data());
                for (std::int64_t i = 0; i < m; ++i) {
                    for (std::int64_t j = 0; j < m; ++j) {
                        u[i * m + j] = vt[static_cast<std::size_t>(j * m + i)];
                    }
                }
                for (std::int64_t j = 0; j < kv; ++j) {
                    for (std::int64_t i = 0; i < n; ++i) {
                        vh[j * n + i] = ut[static_cast<std::size_t>(i * kv + j)];
                    }
                }
            }
            sign_rule(m, n, k, ku, kv, u, vh);
            return;
        }
    }
    // A square matrix is factored as F = aᵀ as well, which needs no transposition at all.
    wide = m <= n;
    // The factored matrix is fm x fn with fm >= fn, in a workspace whose leading dimension is
    // padded (padded_ld), with which gesdd is faster and gives the same bits.
    Int fm = wide ? n : m;
    Int fn = wide ? m : n;
    Int ldf = padded_ld<T>(fm, true);
    auto f = workspace<T, kSvdSlot>(ldf * fn);
    auto fill = [&] {
        if (wide || columns) {
            for (std::int64_t j = 0; j < fn; ++j) {
                std::copy(a + j * fm, a + (j + 1) * fm, f.data() + j * ldf);
            }
        } else {
            transpose_copy(a, m, n, n, f.data(), ldf);
        }
    };
    fill();
    std::int64_t ku = job == 'A' ? m : k;
    std::int64_t kv = job == 'A' ? n : k;
    Int fku = job == 'A' ? fm : k; // columns of the factor's U (fm x fku)
    Int fkv = job == 'A' ? fn : k; // rows of the factor's Vh (fkv x fn)
    // Allocated only for the factors that are not written into u and vh directly.
    std::optional<Workspace<T, kSvdSlot + 1>> uf;
    std::optional<Workspace<T, kSvdSlot + 2>> vtf;
    T dummy{};
    T* up = &dummy;
    T* vp = &dummy;
    if (job != 'N') {
        if (wide) {
            // U_F (n x fku) read in C order is vh (fku x n); Vh_F (fkv x m) read in C order is
            // u (m x fkv).
            up = vh;
            vp = u;
        } else {
            uf.emplace(fm * fku);
            vtf.emplace(fkv * fn);
            up = uf->data();
            vp = vtf->data();
        }
    }
    Int ldu = job == 'N' ? 1 : fm;
    Int ldvt = job == 'N' ? 1 : fkv;
    Int info = lapack::gesdd<T>(job, fm, fn, f.data(), ldf, s, up, ldu, vp, ldvt);
    if (info > 0) {
        fill();
        info = lapack::gesvd<T>(job, fm, fn, f.data(), ldf, s, up, ldu, vp, ldvt);
    }
    if (info > 0) {
        fail(function, t, count, "did not converge in the SVD",
             "check the input for extreme values");
    }
    if (job != 'N' && !wide) {
        // u (m x ku) and vh (kv x n) in C order from the column-major factors.
        transpose_copy(uf->data(), ku, m, fm, u, ku);
        transpose_copy(vtf->data(), n, kv, fkv, vh, n);
    }
    if (job == 'N') {
        return;
    }
    sign_rule(m, n, k, ku, kv, u, vh);
}

/** Singular values (descending) of every matrix of a stack, into s (count x k). */
template <class T>
void singular_values(const NDArray& a, std::int64_t count, std::int64_t m, std::int64_t n,
                     std::vector<Real<T>>& s, const char* function) {
    std::int64_t k = std::min(m, n);
    s.assign(static_cast<std::size_t>(count * k), 0);
    for_each_matrix(count, std::max(m, n), [&](std::int64_t lo, std::int64_t hi) {
        for (std::int64_t t = lo; t < hi; ++t) {
            svd_one<T>(reinterpret_cast<const T*>(a.data()) + t * m * n, m, n, 'N',
                       s.data() + t * k, nullptr, nullptr, function, t, count);
        }
    });
}

/** Eigenvalues (ascending) of the Hermitian matrix in the lower triangle of every matrix. */
template <class T>
void hermitian_values(const NDArray& a, std::int64_t count, std::int64_t n, std::vector<Real<T>>& w,
                      const char* function) {
    w.assign(static_cast<std::size_t>(count * n), 0);
    for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
        std::vector<T> buf;
        for (std::int64_t t = lo; t < hi; ++t) {
            need_finite<T>(a, t, n * n, function, count);
            load(a, t, n, n, buf);
            if (n > 0) {
                Int info = lapack::syevd<T>('N', n, buf.data(), n, w.data() + t * n);
                if (info > 0) {
                    fail(function, t, count, "did not converge in the eigenvalue solver",
                         "check the input for extreme values");
                }
            }
        }
    });
}

/** The part kinds a norm kernel reduces: sum of squares, sum of magnitudes, or the largest
 * magnitude (nan wins). */
enum class Reduce { Squares, Magnitudes, Largest };

/**
 * Sum of squares of n float32 values in double precision with NEON: sixteen double accumulators
 * in eight registers (two per fused multiply-add pipe and latency), combined in a fixed tree.
 */
double squares_neon(const float* v, std::int64_t n) {
    float64x2_t acc[8];
    for (auto& a : acc) {
        a = vdupq_n_f64(0.0);
    }
    std::int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        for (int l = 0; l < 4; ++l) {
            float32x4_t x = vld1q_f32(v + i + 4 * l);
            float64x2_t lo = vcvt_f64_f32(vget_low_f32(x));
            float64x2_t hi = vcvt_high_f64_f32(x);
            acc[2 * l] = vfmaq_f64(acc[2 * l], lo, lo);
            acc[2 * l + 1] = vfmaq_f64(acc[2 * l + 1], hi, hi);
        }
    }
    double tail = 0;
    for (; i < n; ++i) {
        double x = static_cast<double>(v[i]);
        tail = std::fma(x, x, tail);
    }
    float64x2_t s = vaddq_f64(vaddq_f64(vaddq_f64(acc[0], acc[1]), vaddq_f64(acc[2], acc[3])),
                              vaddq_f64(vaddq_f64(acc[4], acc[5]), vaddq_f64(acc[6], acc[7])));
    return (vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1)) + tail;
}

/**
 * Largest magnitude of n real values with NEON: four vector maxima, whose order does not matter
 * since the maximum is exact. FMAX gives nan when either operand is nan, so nan wins as in the
 * scalar loop.
 */
template <class T>
double largest_neon(const T* v, std::int64_t n) {
    std::int64_t i = 0;
    double best = 0;
    if constexpr (std::is_same_v<T, double>) {
        float64x2_t acc[4];
        for (auto& a : acc) {
            a = vdupq_n_f64(0.0);
        }
        for (; i + 8 <= n; i += 8) {
            for (int l = 0; l < 4; ++l) {
                acc[l] = vmaxq_f64(acc[l], vabsq_f64(vld1q_f64(v + i + 2 * l)));
            }
        }
        best = vmaxvq_f64(vmaxq_f64(vmaxq_f64(acc[0], acc[1]), vmaxq_f64(acc[2], acc[3])));
    } else {
        float32x4_t acc[4];
        for (auto& a : acc) {
            a = vdupq_n_f32(0.0F);
        }
        for (; i + 16 <= n; i += 16) {
            for (int l = 0; l < 4; ++l) {
                acc[l] = vmaxq_f32(acc[l], vabsq_f32(vld1q_f32(v + i + 4 * l)));
            }
        }
        best = static_cast<double>(
            vmaxvq_f32(vmaxq_f32(vmaxq_f32(acc[0], acc[1]), vmaxq_f32(acc[2], acc[3]))));
    }
    for (; i < n; ++i) {
        double m = std::fabs(static_cast<double>(v[i]));
        best = std::isnan(m) || std::isnan(best) ? std::numeric_limits<double>::quiet_NaN()
                                                 : std::max(best, m);
    }
    return best;
}

/** One block of a norm reduction with eight independent accumulators, so that the loop
 * vectorizes and is not bound by the latency of one chain. */
template <class T>
double reduce_block(const T* v, std::int64_t n, Reduce kind) {
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
        if (kind == Reduce::Largest) {
            return largest_neon(v, n);
        }
    }
    std::array<double, 8> acc{};
    std::int64_t i = 0;
    auto value = [&](std::int64_t j) {
        if constexpr (is_complex_v<T>) {
            double re = static_cast<double>(v[j].real());
            double im = static_cast<double>(v[j].imag());
            return kind == Reduce::Squares ? re * re + im * im : std::hypot(re, im);
        } else {
            double re = static_cast<double>(v[j]);
            return kind == Reduce::Squares ? re * re : std::fabs(re);
        }
    };
    if constexpr (std::is_same_v<T, float>) {
        if (kind == Reduce::Squares) {
            return squares_neon(v, n);
        }
    }
    if (kind == Reduce::Squares && !is_complex_v<T>) {
        for (; i + 8 <= n; i += 8) {
            for (int l = 0; l < 8; ++l) {
                double re = static_cast<double>(std::real(v[i + l]));
                acc[static_cast<std::size_t>(l)] =
                    std::fma(re, re, acc[static_cast<std::size_t>(l)]);
            }
        }
    }
    if (kind == Reduce::Largest) {
        double best = 0;
        bool bad = false;
        for (; i < n; ++i) {
            double m = value(i);
            bad = bad || std::isnan(m);
            best = std::max(best, m);
        }
        return bad ? std::numeric_limits<double>::quiet_NaN() : best;
    }
    for (; i + 8 <= n; i += 8) {
        for (int l = 0; l < 8; ++l) {
            acc[static_cast<std::size_t>(l)] += value(i + l);
        }
    }
    for (int l = 0; i < n; ++i, ++l) {
        acc[static_cast<std::size_t>(l)] += value(i);
    }
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

/** A norm reduction over n contiguous values: blocks of kBlockElements, run in parallel when
 * there are several, combined in block order. */
template <class T>
double reduce_values(const T* v, std::int64_t n, Reduce kind, bool parallel) {
    if constexpr (std::is_same_v<T, std::complex<float>>) {
        // |z|^2 = re^2 + im^2: the sum of squares of the interleaved real parts.
        if (kind == Reduce::Squares) {
            return reduce_values(reinterpret_cast<const Real<T>*>(v), 2 * n, kind, parallel);
        }
    }
    std::int64_t blocks = (n + kBlockElements - 1) / kBlockElements;
    if (blocks <= 1 || !parallel) {
        double total = 0;
        for (std::int64_t b = 0; b < std::max<std::int64_t>(blocks, 1); ++b) {
            std::int64_t lo = b * kBlockElements;
            double part = reduce_block(v + lo, std::min(kBlockElements, n - lo), kind);
            total = kind == Reduce::Largest ? (std::isnan(part) ? part : std::max(total, part))
                                            : total + part;
            if (std::isnan(total) && kind == Reduce::Largest) {
                break;
            }
        }
        return total;
    }
    std::vector<double> parts(static_cast<std::size_t>(blocks));
    parallel_for(blocks, [&](std::int64_t b) {
        std::int64_t lo = b * kBlockElements;
        parts[static_cast<std::size_t>(b)] =
            reduce_block(v + lo, std::min(kBlockElements, n - lo), kind);
    });
    double total = 0;
    for (double part : parts) {
        total = kind == Reduce::Largest ? (std::isnan(part) || std::isnan(total)
                                               ? std::numeric_limits<double>::quiet_NaN()
                                               : std::max(total, part))
                                        : total + part;
    }
    return total;
}

/** The sum of squares of n double or complex double values by Accelerate's dot product. */
template <class T>
double dot_accelerate(const T* v, std::int64_t n) {
    if constexpr (std::is_same_v<T, double>) {
        return cblas_ddot(n, v, 1, v, 1);
    } else {
        std::complex<double> dot;
        cblas_zdotc_sub(n, v, 1, v, 1, &dot);
        return dot.real();
    }
}

/**
 * The sum of squares of n double or complex double values by Accelerate's dot product: in one
 * call below kDotChunk values, above in chunks of kDotChunk run in parallel and added in chunk
 * order, so the bits depend on n only. One core's dot product is bound by its memory bandwidth
 * there; the chunks read at the rate of several.
 */
template <class T>
double squares_accelerate(const T* v, std::int64_t n) {
    constexpr std::int64_t kDotChunk = std::int64_t{1} << 18;
    if (n < 4 * kDotChunk) {
        return dot_accelerate(v, n);
    }
    std::int64_t chunks = (n + kDotChunk - 1) / kDotChunk;
    std::vector<double> parts(static_cast<std::size_t>(chunks));
    parallel_for(chunks, [&](std::int64_t c) {
        std::int64_t lo = c * kDotChunk;
        parts[static_cast<std::size_t>(c)] = dot_accelerate(v + lo, std::min(kDotChunk, n - lo));
    });
    double total = 0;
    for (double part : parts) {
        total += part;
    }
    return total;
}

/** The p-norm of n contiguous values: fast sums, and the scaled form only when the plain sum
 * over- or underflows. */
template <class T>
double norm_of(const T* v, std::int64_t n, double p, bool parallel) {
    if (std::isinf(p)) {
        return reduce_values(v, n, Reduce::Largest, parallel);
    }
    if (p == 1) {
        return reduce_values(v, n, Reduce::Magnitudes, parallel);
    }
    double sum = 0;
    if (p == 2) {
        // Accelerate's dot products are the fastest sums of squares in double precision (on
        // the matrix coprocessor, twice the rate of NEON on one core); float32 and complex64
        // accumulate in double in pystat's own blocks. Matrices of a batch (not `parallel`)
        // already run in parallel and sum in pystat's blocks.
        if constexpr (std::is_same_v<T, double>) {
            sum = parallel ? squares_accelerate(v, n) : reduce_values(v, n, Reduce::Squares, false);
        } else if constexpr (std::is_same_v<T, std::complex<double>>) {
            if (parallel) {
                sum = squares_accelerate(v, n);
            } else {
                sum = reduce_values(v, n, Reduce::Squares, false);
            }
        } else {
            sum = reduce_values(v, n, Reduce::Squares, parallel);
        }
    } else {
        for (std::int64_t i = 0; i < n; ++i) {
            sum += std::pow(static_cast<double>(std::abs(v[i])), p);
        }
    }
    if (std::isfinite(sum) && (sum > 1e-280 || sum == 0)) {
        bool exact_zero = sum == 0 && reduce_values(v, n, Reduce::Largest, parallel) == 0;
        if (sum > 1e-280 || exact_zero) {
            return p == 2 ? std::sqrt(sum) : std::pow(sum, 1 / p);
        }
    }
    double top = reduce_values(v, n, Reduce::Largest, parallel);
    if (std::isnan(top) || top == 0 || std::isinf(top)) {
        return top;
    }
    double scaled = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        scaled += std::pow(static_cast<double>(std::abs(v[i])) / top, p);
    }
    return top * std::pow(scaled, 1 / p);
}

/**
 * The largest column sum (`columns`) or row sum of magnitudes of an m x n C-order matrix: column
 * sums accumulate row after row, row sums by the blocked norm kernel. Lines are independent, so
 * one large matrix (`parallel`) is split into panels of lines without changing a bit; nan wins.
 */
template <class T>
double largest_line_sum(const T* p, std::int64_t m, std::int64_t n, bool columns, bool parallel) {
    std::int64_t lines = columns ? n : m;
    std::vector<double> sums(static_cast<std::size_t>(lines), 0);
    // Column panels: one per thread, at least 64 columns, so that each row is read in long
    // stretches (a panel walks every row). Row panels: about kBlockElements elements each. Lines
    // are independent, so the split does not change a bit.
    std::int64_t per =
        columns ? std::max<std::int64_t>(64, parallel ? (lines + num_threads() - 1) / num_threads()
                                                      : lines)
                : std::max<std::int64_t>(1, kBlockElements / std::max<std::int64_t>(1, n));
    std::int64_t panels = (lines + per - 1) / per;
    auto panel = [&](std::int64_t b) {
        std::int64_t lo = b * per;
        std::int64_t hi = std::min(lines, lo + per);
        if (columns) {
            double* s = sums.data();
            for (std::int64_t i = 0; i < m; ++i) {
                const T* row = p + i * n;
                for (std::int64_t j = lo; j < hi; ++j) {
                    s[j] += static_cast<double>(std::abs(row[j]));
                }
            }
        } else {
            for (std::int64_t i = lo; i < hi; ++i) {
                sums[static_cast<std::size_t>(i)] =
                    reduce_values(p + i * n, n, Reduce::Magnitudes, false);
            }
        }
    };
    if (parallel && panels > 1 && m * n >= kSerialElements) {
        parallel_for(panels, panel);
    } else {
        for (std::int64_t b = 0; b < panels; ++b) {
            panel(b);
        }
    }
    double v = 0;
    for (double x : sums) {
        v = std::isnan(x) || std::isnan(v) ? std::numeric_limits<double>::quiet_NaN()
                                           : std::max(v, x);
    }
    return v;
}

/** A result array of shape `batch`, as `d`. */
NDArray per_matrix(DType d, const Shape& batch) {
    return NDArray::allocate(d, batch);
}

} // namespace

void qr(const NDArray& a_in, QrMode mode, bool pivoting, NDArray& q, NDArray& r, NDArray& perm) {
    const char* name = "qr";
    need_matrix(a_in, name, "a");
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    std::int64_t k = std::min(m, n);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    // A column-major stack is copied as it lies: the same column-major matrix as from C order.
    bool columns = column_major(a_in, a_in.shape(), d);
    NDArray a = columns ? a_in : contiguous(a_in, a_in.shape(), d);
    std::int64_t rq = mode == QrMode::Complete ? m : k;
    r = NDArray::allocate(d, with_core(batch, {rq, n}));
    if (mode != QrMode::R) {
        q = NDArray::allocate(d, with_core(batch, {m, rq}));
    }
    if (pivoting) {
        perm = NDArray::allocate(DType::Int64, with_core(batch, {n}));
    }
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        // The factor lies in a buffer with padded columns (padded_ld): geqrf and orgqr are 10 to
        // 35% faster so, with the same bits.
        std::int64_t ld = padded_ld<T>(m, true);
        for_each_matrix(count, std::max(m, n), [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> w;
            std::vector<T> tau(static_cast<std::size_t>(std::max<std::int64_t>(k, 1)));
            std::vector<Int> jpvt(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            std::vector<T> qbuf;
            for (std::int64_t t = lo; t < hi; ++t) {
                need_finite<T>(a, t, m * n, name, count);
                load_padded(a, t, m, n, ld, w, columns);
                if (k > 0) {
                    if (pivoting) {
                        std::fill(jpvt.begin(), jpvt.end(), 0);
                        lapack::geqp3<T>(m, n, w.data(), ld, jpvt.data(), tau.data());
                    } else {
                        lapack::geqrf<T>(m, n, w.data(), ld, tau.data());
                    }
                } else if (pivoting) {
                    std::iota(jpvt.begin(), jpvt.end(), 1);
                }
                // r: the first k rows of w (column-major) by the tiled transpose, then the zeros
                // below the diagonal and in the rows from k on.
                T* ro = reinterpret_cast<T*>(r.data()) + t * rq * n;
                if (k > 0) {
                    transpose_copy(w.data(), n, k, ld, ro, n);
                }
                for (std::int64_t i = 0; i < rq; ++i) {
                    std::fill(ro + i * n, ro + i * n + std::min(i, n), T(0));
                }
                std::fill(ro + k * n, ro + rq * n, T(0));
                if (pivoting) {
                    auto* p = reinterpret_cast<std::int64_t*>(perm.data()) + t * n;
                    for (std::int64_t j = 0; j < n; ++j) {
                        p[j] = jpvt[static_cast<std::size_t>(j)] - 1;
                    }
                }
                if (mode == QrMode::R) {
                    continue;
                }
                // Q from the reflectors in the first k columns: m x rq, column-major. With
                // rq = k they are formed in place in w, whose first k columns hold them.
                if (rq == k) {
                    if (m > 0 && rq > 0) {
                        lapack::orgqr<T>(m, rq, k, w.data(), ld, tau.data());
                    }
                    store(w, ld, t, m, rq, q);
                    continue;
                }
                qbuf.assign(static_cast<std::size_t>(ld * rq), T(0));
                for (std::int64_t j = 0; j < k; ++j) {
                    std::copy(w.begin() + j * ld, w.begin() + j * ld + m, qbuf.begin() + j * ld);
                }
                if (m > 0 && rq > 0) {
                    lapack::orgqr<T>(m, rq, k, qbuf.data(), ld, tau.data());
                }
                store(qbuf, ld, t, m, rq, q);
            }
        });
    });
}

void svd(const NDArray& a_in, bool full, bool vectors, NDArray& u, NDArray& s, NDArray& vh) {
    const char* name = "svd";
    need_matrix(a_in, name, "a");
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    std::int64_t k = std::min(m, n);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    // A tall column-major stack beyond the sizes of the Jacobi kernels is the column-major copy
    // that gesdd factors (the same bits as from C order): it is copied as it lies.
    char job = !vectors ? 'N' : (full ? 'A' : 'S');
    bool columns = m > n && (is_complex(d) || !small_svd_applies(m, n, job)) &&
                   column_major(a_in, a_in.shape(), d);
    NDArray a = columns ? a_in : contiguous(a_in, a_in.shape(), d);
    s = NDArray::allocate(real_dtype(d), with_core(batch, {k}));
    std::int64_t ku = full ? m : k;
    std::int64_t kv = full ? n : k;
    if (vectors) {
        u = NDArray::allocate(d, with_core(batch, {m, ku}));
        vh = NDArray::allocate(d, with_core(batch, {kv, n}));
    }
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        for_each_matrix(count, std::max(m, n), [&](std::int64_t lo, std::int64_t hi) {
            for (std::int64_t t = lo; t < hi; ++t) {
                T* uo = vectors ? reinterpret_cast<T*>(u.data()) + t * m * ku : nullptr;
                T* vo = vectors ? reinterpret_cast<T*>(vh.data()) + t * kv * n : nullptr;
                if (vectors && k == 0) {
                    // Empty singular values: u and vh are identities of their sizes in full mode.
                    std::fill(uo, uo + m * ku, T(0));
                    std::fill(vo, vo + kv * n, T(0));
                    for (std::int64_t i = 0; i < std::min(m, ku); ++i) {
                        uo[i * ku + i] = T(1);
                    }
                    for (std::int64_t i = 0; i < std::min(n, kv); ++i) {
                        vo[i * n + i] = T(1);
                    }
                }
                svd_one<T>(reinterpret_cast<const T*>(a.data()) + t * m * n, m, n, job,
                           reinterpret_cast<Real<T>*>(s.data()) + t * k, uo, vo, name, t, count,
                           columns);
            }
        });
    });
}

void eig(const NDArray& a_in, const NDArray* b_in, bool hermitian, bool vectors,
         const EigRange& range, NDArray& w, NDArray& v) {
    const char* name = "eig";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    if ((range.by_index || range.by_value) && !hermitian) {
        throw ValueError("eig: index_range and value_range apply to structure=\"symmetric\" or "
                         "\"hermitian\" only; pass one of these structures or omit the range");
    }
    if (range.by_index && (range.first < 0 || range.last < range.first || range.last > n)) {
        throw ValueError(
            "eig: index_range must satisfy 0 <= first <= last <= " + std::to_string(n) +
            "; pass index_range=(first, last) within these bounds");
    }
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    if (b_in != nullptr) {
        need_square(*b_in, name, "b");
        if (rows(*b_in) != n) {
            throw ValueError("eig: 'a' and 'b' must have the same size; pass an n x n 'b' for an "
                             "n x n 'a'");
        }
        d = joint_dtype(a_in, *b_in, name);
        batch = broadcast_shapes(batch, batch_of(*b_in, 2), name);
    }
    std::int64_t count = shape_size(batch, name);
    if (range.by_value && count != 1) {
        throw ValueError("eig: value_range takes a single matrix, since the number of eigenvalues "
                         "found differs between matrices; loop over the batch");
    }
    NDArray a = contiguous(a_in, with_core(batch, {n, n}), d);
    NDArray b;
    if (b_in != nullptr) {
        b = contiguous(*b_in, with_core(batch, {n, n}), d);
    }
    if (hermitian) {
        visit_float(d, [&]<class T>() {
            std::int64_t width = range.by_index ? range.last - range.first : n;
            // The eigenvalues of matrix t (all of them ascending in `values`, or the subset of
            // syevr) and its vectors (columns of z); the result is [first, first + found).
            auto compute = [&](std::int64_t t, std::vector<T>& wa, std::vector<T>& wb,
                               std::vector<Real<T>>& values, std::vector<T>& z, std::int64_t& first,
                               std::int64_t& found) {
                need_finite<T>(a, t, n * n, name, count);
                load(a, t, n, n, wa);
                // The vectors of syevd and sygvd overwrite wa, which is then swapped into z;
                // the other solvers write into a cleared z.
                bool whole = n > 0 && !range.by_index && !range.by_value;
                if (!whole || b_in != nullptr || n <= kJacobiEigh) {
                    z.assign(static_cast<std::size_t>(std::max<std::int64_t>(n * n, 1)), T(0));
                }
                first = 0;
                found = n;
                if (b_in == nullptr) {
                    Int got = 0;
                    if constexpr (!is_complex_v<T>) {
                        if (n > 0 && n <= (vectors ? kJacobiEigh : kJacobiEighValues) &&
                            !range.by_index && !range.by_value) {
                            small_jacobi(n, wa.data(), values.data(), vectors ? z.data() : nullptr);
                            found = n;
                            return;
                        }
                    }
                    if (n > 0 && !range.by_index && !range.by_value) {
                        // The whole spectrum by divide and conquer: better orthogonality than
                        // the relatively robust representations of syevr when eigenvalues
                        // cluster.
                        // From columns of 8 KiB on in a buffer with padded columns (padded_ld):
                        // 1.1 to 1.7 times as fast at orders 1024 to 2048 (one and ten threads),
                        // no faster below.
                        std::int64_t ld = n * static_cast<std::int64_t>(sizeof(T)) >= 8192
                                              ? padded_ld<T>(n, true)
                                              : n;
                        if (ld != n) {
                            load_padded(a, t, n, n, ld, wa);
                        }
                        Int info =
                            lapack::syevd<T>(vectors ? 'V' : 'N', n, wa.data(), ld, values.data());
                        if (info > 0) {
                            fail(name, t, count, "did not converge in the eigenvalue solver",
                                 "check the input for extreme values");
                        }
                        if (vectors && ld != n) {
                            z.resize(static_cast<std::size_t>(n * n));
                            for (std::int64_t j = 0; j < n; ++j) {
                                std::copy_n(wa.data() + j * ld, n, z.data() + j * n);
                            }
                        } else if (vectors) {
                            z.swap(wa);
                        }
                        got = n;
                    } else if (n > 0 && width > 0) {
                        char rng = range.by_index ? 'I' : 'V';
                        Int info = lapack::syevr<T>(
                            vectors ? 'V' : 'N', rng, n, wa.data(), n,
                            static_cast<Real<T>>(range.low), static_cast<Real<T>>(range.high),
                            range.first + 1, range.last, got, values.data(), z.data(), n);
                        if (info > 0) {
                            fail(name, t, count, "did not converge in the eigenvalue solver",
                                 "check the input for extreme values");
                        }
                    }
                    found = got;
                    return;
                }
                need_finite<T>(b, t, n * n, name, count);
                load(b, t, n, n, wb);
                if (n > 0) {
                    Int info = lapack::sygvd<T>(vectors ? 'V' : 'N', n, wa.data(), n, wb.data(), n,
                                                values.data());
                    if (info > n) {
                        fail(name, t, count,
                             "has a 'b' that is not positive definite (the leading minor of "
                             "order " +
                                 std::to_string(info - n) + " is not positive)",
                             "the generalized Hermitian problem needs a positive definite b");
                    }
                    if (info > 0) {
                        fail(name, t, count, "did not converge in the eigenvalue solver",
                             "check the input for extreme values");
                    }
                    if (vectors) {
                        z.swap(wa);
                    }
                }
                // Select the range from the full ascending set.
                if (range.by_index) {
                    first = range.first;
                    found = width;
                } else if (range.by_value) {
                    auto lo = std::upper_bound(values.begin(), values.begin() + n,
                                               static_cast<Real<T>>(range.low));
                    auto hi = std::upper_bound(values.begin(), values.begin() + n,
                                               static_cast<Real<T>>(range.high));
                    first = lo - values.begin();
                    found = std::max<std::int64_t>(0, hi - lo);
                }
            };
            auto write = [&](std::int64_t t, const std::vector<Real<T>>& values, std::vector<T>& z,
                             std::int64_t first, std::int64_t found) {
                auto* wo = reinterpret_cast<Real<T>*>(w.data()) + t * found;
                for (std::int64_t j = 0; j < found; ++j) {
                    wo[j] = values[static_cast<std::size_t>(first + j)];
                }
                if (vectors && found > 0) {
                    T* vo = reinterpret_cast<T*>(v.data()) + t * n * found;
                    T* cols_first = z.data() + first * n;
                    for (std::int64_t j = 0; j < found; ++j) {
                        fix_phase(cols_first + j * n, n, 1);
                    }
                    // Columns first .. first + found of the column-major z, in C order.
                    transpose_copy(cols_first, found, n, n, vo, found);
                }
            };
            auto buffers = [&] {
                return std::vector<Real<T>>(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            };
            if (range.by_value) {
                // A single matrix (checked above): the count is known after the solve.
                std::vector<T> wa;
                std::vector<T> wb;
                std::vector<T> z;
                std::vector<Real<T>> values = buffers();
                std::int64_t first = 0;
                std::int64_t found = 0;
                compute(0, wa, wb, values, z, first, found);
                w = NDArray::allocate(real_dtype(d), with_core(batch, {found}));
                if (vectors) {
                    v = NDArray::allocate(d, with_core(batch, {n, found}));
                }
                write(0, values, z, first, found);
                return;
            }
            w = NDArray::allocate(real_dtype(d), with_core(batch, {width}));
            if (vectors) {
                v = NDArray::allocate(d, with_core(batch, {n, width}));
            }
            for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
                std::vector<T> wa;
                std::vector<T> wb;
                std::vector<T> z;
                std::vector<Real<T>> values = buffers();
                for (std::int64_t t = lo; t < hi; ++t) {
                    std::int64_t first = 0;
                    std::int64_t found = 0;
                    compute(t, wa, wb, values, z, first, found);
                    write(t, values, z, first, found);
                }
            });
        });
        return;
    }
    DType cd = complex_dtype(d);
    w = NDArray::allocate(cd, with_core(batch, {n}));
    if (vectors) {
        v = NDArray::allocate(cd, with_core(batch, {n, n}));
    }
    visit_float(d, [&]<class T>() {
        using C = Complex<T>;
        // The matrices and vectors lie in buffers with padded columns (padded_ld): geev is up to
        // 2.4 times faster so at orders 512 and 1024, with the same bits.
        std::int64_t ld = padded_ld<T>(n, true);
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> wa;
            std::vector<T> wb;
            std::vector<T> alpha(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            std::vector<Real<T>> alphai(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            std::vector<T> beta(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            std::vector<T> vr(static_cast<std::size_t>(std::max<std::int64_t>(ld * n, 1)));
            std::vector<C> col(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            for (std::int64_t t = lo; t < hi; ++t) {
                need_finite<T>(a, t, n * n, name, count);
                load_padded(a, t, n, n, ld, wa);
                Int info = 0;
                if (n > 0) {
                    if (b_in == nullptr) {
                        info = lapack::geev<T>(vectors ? 'V' : 'N', n, wa.data(), ld, alpha.data(),
                                               alphai.data(), vr.data(), ld);
                    } else {
                        need_finite<T>(b, t, n * n, name, count);
                        load_padded(b, t, n, n, ld, wb);
                        info = lapack::ggev<T>(vectors ? 'V' : 'N', n, wa.data(), ld, wb.data(), ld,
                                               alpha.data(), alphai.data(), beta.data(), vr.data(),
                                               ld);
                    }
                }
                if (info > 0) {
                    fail(name, t, count, "did not converge in the eigenvalue solver",
                         "check the input for extreme values");
                }
                C* wo = reinterpret_cast<C*>(w.data()) + t * n;
                C* vo = vectors ? reinterpret_cast<C*>(v.data()) + t * n * n : nullptr;
                const Real<T> inf = std::numeric_limits<Real<T>>::infinity();
                for (std::int64_t j = 0; j < n; ++j) {
                    C value;
                    bool pair = false;
                    if constexpr (is_complex_v<T>) {
                        value = alpha[static_cast<std::size_t>(j)];
                    } else {
                        value = C(alpha[static_cast<std::size_t>(j)],
                                  alphai[static_cast<std::size_t>(j)]);
                        pair = alphai[static_cast<std::size_t>(j)] != 0;
                    }
                    if (b_in != nullptr) {
                        C bj = C(beta[static_cast<std::size_t>(j)]);
                        value = bj != C(0)
                                    ? value / bj
                                    : (value == C(0) ? C(std::numeric_limits<Real<T>>::quiet_NaN(),
                                                         std::numeric_limits<Real<T>>::quiet_NaN())
                                                     : C(inf, 0));
                    }
                    wo[j] = value;
                    if (!vectors) {
                        continue;
                    }
                    // Column j as complex; a real pair (j, j + 1) holds re and im of v_j, with
                    // v_(j+1) = conj(v_j).
                    for (std::int64_t i = 0; i < n; ++i) {
                        if constexpr (is_complex_v<T>) {
                            col[static_cast<std::size_t>(i)] =
                                vr[static_cast<std::size_t>(i + j * ld)];
                        } else if (pair) {
                            bool first_of_pair = alphai[static_cast<std::size_t>(j)] > 0;
                            std::int64_t base = first_of_pair ? j : j - 1;
                            Real<T> re = vr[static_cast<std::size_t>(i + base * ld)];
                            Real<T> im = vr[static_cast<std::size_t>(i + (base + 1) * ld)];
                            col[static_cast<std::size_t>(i)] =
                                first_of_pair ? C(re, im) : C(re, -im);
                        } else {
                            col[static_cast<std::size_t>(i)] =
                                C(vr[static_cast<std::size_t>(i + j * ld)]);
                        }
                    }
                    if (b_in != nullptr) {
                        // ggev scales the largest |re| + |im| to 1; scale to unit 2-norm instead.
                        Real<T> norm = 0;
                        for (const C& x : col) {
                            norm = std::hypot(norm, std::abs(x));
                        }
                        if (norm > 0) {
                            for (C& x : col) {
                                x /= norm;
                            }
                        }
                    }
                    fix_phase(col.data(), n, 1);
                    for (std::int64_t i = 0; i < n; ++i) {
                        vo[i * n + j] = col[static_cast<std::size_t>(i)];
                    }
                }
            }
        });
    });
}

double default_rtol(const NDArray& a) {
    DType d = compute_dtype(a.dtype(), "rank");
    std::int64_t size = a.ndim() >= 2 ? std::max(rows(a), cols(a)) : 1;
    return static_cast<double>(std::max<std::int64_t>(size, 1)) * epsilon_of(d);
}

void least_squares(const NDArray& a_in, const NDArray& b_in, double rtol, bool use_svd, NDArray& x,
                   NDArray& rank) {
    const char* name = "least_squares";
    need_matrix(a_in, name, "a");
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    bool vector = false;
    NDArray b_mat = as_rhs(b_in, m, name, vector);
    std::int64_t k = cols(b_mat);
    DType d = joint_dtype(a_in, b_mat, name);
    Shape batch = broadcast_shapes(batch_of(a_in, 2), batch_of(b_mat, 2), name);
    NDArray a = contiguous(a_in, with_core(batch, {m, n}), d);
    NDArray b = contiguous(b_mat, with_core(batch, {m, k}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {n, k}));
    rank = per_matrix(DType::Int64, batch);
    std::int64_t count = shape_size(batch, name);
    double tol =
        rtol < 0 ? static_cast<double>(std::max<std::int64_t>({m, n, 1})) * epsilon_of(d) : rtol;
    visit_float(d, [&]<class T>() {
        std::int64_t ld = std::max<std::int64_t>({m, n, 1});
        auto* ro = reinterpret_cast<std::int64_t*>(rank.data());
        for_each_matrix(count, ld, [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> wa;
            std::vector<T> wb;
            std::vector<Int> jpvt(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            std::vector<Real<T>> sv(
                static_cast<std::size_t>(std::max<std::int64_t>(std::min(m, n), 1)));
            for (std::int64_t t = lo; t < hi; ++t) {
                need_finite<T>(a, t, m * n, name, count);
                load(a, t, m, n, wa);
                const T* src = reinterpret_cast<const T*>(b.data()) + t * m * k;
                wb.assign(static_cast<std::size_t>(ld * std::max<std::int64_t>(k, 1)), T(0));
                for (std::int64_t i = 0; i < m; ++i) {
                    for (std::int64_t j = 0; j < k; ++j) {
                        wb[static_cast<std::size_t>(i + j * ld)] = src[i * k + j];
                    }
                }
                Int got = 0;
                if (m > 0 && n > 0 && k > 0) {
                    Int info = 0;
                    if (use_svd) {
                        info = lapack::gelsd<T>(m, n, k, wa.data(), std::max<std::int64_t>(m, 1),
                                                wb.data(), ld, sv.data(), static_cast<Real<T>>(tol),
                                                got);
                    } else {
                        std::fill(jpvt.begin(), jpvt.end(), 0);
                        info = lapack::gelsy<T>(m, n, k, wa.data(), std::max<std::int64_t>(m, 1),
                                                wb.data(), ld, jpvt.data(),
                                                static_cast<Real<T>>(tol), got);
                    }
                    if (info > 0) {
                        fail(name, t, count, "did not converge in the SVD",
                             "check the input for extreme values");
                    }
                }
                ro[t] = got;
                T* xo = reinterpret_cast<T*>(out.data()) + t * n * k;
                for (std::int64_t i = 0; i < n; ++i) {
                    for (std::int64_t j = 0; j < k; ++j) {
                        xo[i * k + j] = wb[static_cast<std::size_t>(i + j * ld)];
                    }
                }
            }
        });
    });
    x = vector ? out.reshaped(with_core(batch, {n})) : out;
}

NDArray rank(const NDArray& a_in, double rtol, bool hermitian) {
    const char* name = "rank";
    need_matrix(a_in, name, "a");
    if (hermitian) {
        need_square(a_in, name, "a");
    }
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    NDArray out = per_matrix(DType::Int64, batch);
    std::int64_t count = shape_size(batch, name);
    double tol = rtol < 0 ? default_rtol(a_in) : rtol;
    visit_float(d, [&]<class T>() {
        std::vector<Real<T>> s;
        std::int64_t k = hermitian ? n : std::min(m, n);
        if (hermitian) {
            hermitian_values<T>(a, count, n, s, name);
        } else {
            singular_values<T>(a, count, m, n, s, name);
        }
        auto* o = reinterpret_cast<std::int64_t*>(out.data());
        for (std::int64_t t = 0; t < count; ++t) {
            const Real<T>* st = s.data() + t * k;
            double top = 0;
            for (std::int64_t i = 0; i < k; ++i) {
                top = std::max(top, static_cast<double>(std::abs(st[i])));
            }
            std::int64_t r = 0;
            for (std::int64_t i = 0; i < k; ++i) {
                r += static_cast<double>(std::abs(st[i])) > tol * top ? 1 : 0;
            }
            o[t] = r;
        }
    });
    return out;
}

namespace {

/** C = op(A) op(B) with cblas, row-major; op is ConjTrans/Trans when the flag is set. */
template <class T>
void gemm(bool ta, bool tb, std::int64_t m, std::int64_t n, std::int64_t k, const T* a,
          std::int64_t lda, const T* b, std::int64_t ldb, T* c, std::int64_t ldc) {
    blas::gemm(CblasRowMajor, blas::adjoint_if<T>(ta), blas::adjoint_if<T>(tb), m, n, k, T(1), a,
               lda, b, ldb, T(0), c, ldc);
}

} // namespace

NDArray pinv(const NDArray& a_in, double rtol, bool hermitian) {
    const char* name = "pinv";
    need_matrix(a_in, name, "a");
    if (hermitian) {
        need_square(a_in, name, "a");
    }
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    std::int64_t k = std::min(m, n);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {n, m}));
    std::int64_t count = shape_size(batch, name);
    double tol = rtol < 0 ? default_rtol(a_in) : rtol;
    visit_float(d, [&]<class T>() {
        for_each_matrix(count, std::max(m, n), [&](std::int64_t lo, std::int64_t hi) {
            std::vector<Real<T>> s(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            std::vector<T> u;
            std::vector<T> vh;
            std::vector<T> z;
            for (std::int64_t t = lo; t < hi; ++t) {
                need_finite<T>(a, t, m * n, name, count);
                T* xo = reinterpret_cast<T*>(out.data()) + t * n * m;
                std::fill(xo, xo + n * m, T(0));
                if (k == 0) {
                    continue;
                }
                if (hermitian) {
                    // a = V diag(w) Vᴴ, a⁺ = V_r diag(1/w_r) V_rᴴ over |w| > rtol max |w|.
                    load(a, t, n, n, z);
                    Int info = lapack::syevd<T>('V', n, z.data(), n, s.data());
                    const std::vector<T>& zv = z;
                    if (info > 0) {
                        fail(name, t, count, "did not converge in the eigenvalue solver",
                             "check the input for extreme values");
                    }
                    Real<T> top = 0;
                    for (std::int64_t i = 0; i < n; ++i) {
                        top = std::max(top, std::abs(s[static_cast<std::size_t>(i)]));
                    }
                    // vs (n x r) = V_r in C order, ws (r x n) = diag(1/w) V_rᴴ.
                    std::vector<T> vs;
                    std::vector<T> ws;
                    std::int64_t r = 0;
                    for (std::int64_t j = 0; j < n; ++j) {
                        if (static_cast<double>(std::abs(s[static_cast<std::size_t>(j)])) >
                            tol * static_cast<double>(top)) {
                            ++r;
                        }
                    }
                    vs.resize(static_cast<std::size_t>(n * std::max<std::int64_t>(r, 1)));
                    ws.resize(static_cast<std::size_t>(std::max<std::int64_t>(r, 1) * n));
                    std::int64_t c = 0;
                    for (std::int64_t j = 0; j < n; ++j) {
                        Real<T> wj = s[static_cast<std::size_t>(j)];
                        if (!(static_cast<double>(std::abs(wj)) > tol * static_cast<double>(top))) {
                            continue;
                        }
                        for (std::int64_t i = 0; i < n; ++i) {
                            T x = zv[static_cast<std::size_t>(i + j * n)];
                            vs[static_cast<std::size_t>(i * r + c)] = x;
                            ws[static_cast<std::size_t>(c * n + i)] = conj_of(x) / wj;
                        }
                        ++c;
                    }
                    if (r > 0) {
                        gemm<T>(false, false, n, n, r, vs.data(), r, ws.data(), n, xo, m);
                    }
                    continue;
                }
                // a = U S Vh, a⁺ = Vh_rᴴ diag(1/s_r) U_rᴴ.
                u.resize(static_cast<std::size_t>(m * k));
                vh.resize(static_cast<std::size_t>(k * n));
                svd_one<T>(reinterpret_cast<const T*>(a.data()) + t * m * n, m, n, 'S', s.data(),
                           u.data(), vh.data(), name, t, count);
                std::int64_t r = 0;
                for (std::int64_t i = 0; i < k; ++i) {
                    r += static_cast<double>(s[static_cast<std::size_t>(i)]) >
                                 tol * static_cast<double>(s[0])
                             ? 1
                             : 0;
                }
                for (std::int64_t i = 0; i < r; ++i) {
                    Real<T> inv_s = Real<T>(1) / s[static_cast<std::size_t>(i)];
                    for (std::int64_t j = 0; j < n; ++j) {
                        vh[static_cast<std::size_t>(i * n + j)] *= inv_s;
                    }
                }
                if (r > 0) {
                    // (n x r) = (r x n)ᴴ times (r x m) = (m x r)ᴴ, with u keeping its row stride k.
                    gemm<T>(true, true, n, m, r, vh.data(), n, u.data(), k, xo, m);
                }
            }
        });
    });
    return out;
}

NDArray matrix_norm(const NDArray& a_in, MatrixOrd ord, bool keepdims) {
    const char* name = "matrix_norm";
    need_matrix(a_in, name, "a");
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    NDArray out = per_matrix(real_dtype(d), batch);
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        auto* o = reinterpret_cast<Real<T>*>(out.data());
        if (ord == MatrixOrd::Two || ord == MatrixOrd::Nuc) {
            std::vector<Real<T>> s;
            singular_values<T>(a, count, m, n, s, name);
            std::int64_t k = std::min(m, n);
            for (std::int64_t t = 0; t < count; ++t) {
                double v = 0;
                for (std::int64_t i = 0; i < k; ++i) {
                    double si = static_cast<double>(s[static_cast<std::size_t>(t * k + i)]);
                    v = ord == MatrixOrd::Two ? std::max(v, si) : v + si;
                }
                o[t] = static_cast<Real<T>>(v);
            }
            return;
        }
        for_each_matrix(count, std::max(m, n), [&](std::int64_t lo, std::int64_t hi) {
            for (std::int64_t t = lo; t < hi; ++t) {
                const T* p = reinterpret_cast<const T*>(a.data()) + t * m * n;
                double v = 0;
                if (ord == MatrixOrd::Fro) {
                    v = norm_of(p, m * n, 2.0, count == 1);
                } else {
                    v = largest_line_sum(p, m, n, ord == MatrixOrd::One, count == 1);
                }
                o[t] = static_cast<Real<T>>(v);
            }
        });
    });
    if (keepdims) {
        return out.reshaped(with_core(batch, {1, 1}));
    }
    return out;
}

NDArray cond(const NDArray& a_in, MatrixOrd ord, bool estimate) {
    const char* name = "cond";
    need_matrix(a_in, name, "a");
    if (ord == MatrixOrd::Nuc) {
        throw ValueError("cond: ord must be 1, 2, inf or \"fro\"; the nuclear norm is not "
                         "available here, so pass one of these");
    }
    if (estimate && ord != MatrixOrd::One) {
        throw ValueError("cond: estimate=True gives the 1-norm condition number; use ord=1");
    }
    if (ord != MatrixOrd::Two) {
        need_square(a_in, name, "a");
    }
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    NDArray out = per_matrix(real_dtype(d), batch);
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        auto* o = reinterpret_cast<Real<T>*>(out.data());
        const Real<T> inf = std::numeric_limits<Real<T>>::infinity();
        if (ord == MatrixOrd::Two) {
            std::vector<Real<T>> s;
            singular_values<T>(a, count, m, n, s, name);
            std::int64_t k = std::min(m, n);
            for (std::int64_t t = 0; t < count; ++t) {
                Real<T> lo = k > 0 ? s[static_cast<std::size_t>(t * k + k - 1)] : 0;
                Real<T> hi = k > 0 ? s[static_cast<std::size_t>(t * k)] : 0;
                // An empty matrix has norm 0, and so has its inverse: the product is 0.
                o[t] = k == 0 ? Real<T>(0) : (lo > 0 ? hi / lo : inf);
            }
            return;
        }
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> w;
            std::vector<Int> ipiv(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            std::vector<T> x;
            for (std::int64_t t = lo; t < hi; ++t) {
                need_finite<T>(a, t, n * n, name, count);
                if (n == 0) {
                    o[t] = 0;
                    continue;
                }
                load(a, t, n, n, w);
                Real<T> anorm = ord == MatrixOrd::Inf ? norm_inf(w, n) : norm1(w, n, false);
                Real<T> fro = 0;
                if (ord == MatrixOrd::Fro) {
                    for (const T& v : w) {
                        fro = std::hypot(fro, std::abs(v));
                    }
                }
                Int info = n == 0 ? 0 : lapack::getrf<T>(n, n, w.data(), n, ipiv.data());
                if (info > 0) {
                    o[t] = inf;
                    continue;
                }
                if (estimate) {
                    Real<T> rc = n == 0 ? 1 : lapack::gecon<T>('1', n, w.data(), n, anorm);
                    o[t] = rc > 0 ? 1 / rc : inf;
                    continue;
                }
                x.assign(static_cast<std::size_t>(n * n), T(0));
                for (std::int64_t i = 0; i < n; ++i) {
                    x[static_cast<std::size_t>(i + i * n)] = T(1);
                }
                if (n > 0) {
                    lapack::getrs<T>('N', n, n, w.data(), n, ipiv.data(), x.data(), n);
                }
                Real<T> xnorm = 0;
                if (ord == MatrixOrd::Fro) {
                    for (const T& v : x) {
                        xnorm = std::hypot(xnorm, std::abs(v));
                    }
                    o[t] = fro * xnorm;
                } else {
                    xnorm = ord == MatrixOrd::Inf ? norm_inf(x, n) : norm1(x, n, false);
                    o[t] = anorm * xnorm;
                }
            }
        });
    });
    return out;
}

NDArray vector_norm(const NDArray& x_in, double p, const std::vector<int>& axes_in, bool all_axes,
                    bool keepdims) {
    const char* name = "vector_norm";
    PYST_ASSERT(p > 0);
    int nd = x_in.ndim();
    DType d = compute_dtype(x_in.dtype(), name);
    if (all_axes || static_cast<int>(axes_in.size()) == nd) {
        // One norm of every element: the elements in C order, as a copy only when x is not
        // C-contiguous or not of the compute dtype.
        NDArray x = contiguous(x_in, x_in.shape(), d);
        NDArray out = NDArray::allocate(real_dtype(d), {});
        visit_float(d, [&]<class T>() {
            *reinterpret_cast<Real<T>*>(out.data()) = static_cast<Real<T>>(
                norm_of(reinterpret_cast<const T*>(x.data()), x.size(), p, true));
        });
        return keepdims ? out.reshaped(Shape(static_cast<std::size_t>(nd), 1)) : out;
    }
    std::vector<char> reduced(static_cast<std::size_t>(nd), 0);
    for (int a : axes_in) {
        reduced[static_cast<std::size_t>(a)] = 1;
    }
    std::vector<int> order;
    Shape kept;
    Shape kept_keepdims;
    std::int64_t length = 1;
    for (int i = 0; i < nd; ++i) {
        if (reduced[static_cast<std::size_t>(i)] == 0) {
            order.push_back(i);
            kept.push_back(x_in.shape()[static_cast<std::size_t>(i)]);
            kept_keepdims.push_back(x_in.shape()[static_cast<std::size_t>(i)]);
        } else {
            kept_keepdims.push_back(1);
        }
    }
    for (int i = 0; i < nd; ++i) {
        if (reduced[static_cast<std::size_t>(i)] != 0) {
            order.push_back(i);
            length *= x_in.shape()[static_cast<std::size_t>(i)];
        }
    }
    // The reduced axes go last; when they are last already, x is read as it lies.
    bool in_order = true;
    for (int i = 0; i < nd; ++i) {
        in_order = in_order && order[static_cast<std::size_t>(i)] == i;
    }
    NDArray moved = in_order ? x_in : x_in.transposed(order);
    NDArray x = contiguous(moved, moved.shape(), d);
    std::int64_t outer = shape_size(kept, name);
    NDArray out = NDArray::allocate(real_dtype(d), kept);
    visit_float(d, [&]<class T>() {
        const T* base = reinterpret_cast<const T*>(x.data());
        auto* o = reinterpret_cast<Real<T>*>(out.data());
        if (outer == 1) {
            o[0] = static_cast<Real<T>>(norm_of(base, length, p, true));
            return;
        }
        // Many norms: parallel over groups of whole vectors, each vector serial.
        std::int64_t per =
            std::max<std::int64_t>(1, kBlockElements / std::max<std::int64_t>(1, length));
        std::int64_t groups = (outer + per - 1) / per;
        parallel_for(groups, [&](std::int64_t g) {
            for (std::int64_t t = g * per; t < std::min(outer, (g + 1) * per); ++t) {
                o[t] = static_cast<Real<T>>(norm_of(base + t * length, length, p, false));
            }
        });
    });
    return keepdims ? out.reshaped(kept_keepdims) : out;
}

} // namespace pyst::linalg

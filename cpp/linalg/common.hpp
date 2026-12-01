// SPDX-License-Identifier: MIT
/**
 * @file
 * Helpers shared by the linear-algebra kernels: argument checks, dtypes, column-major buffers,
 * norms and error messages (docs/design/linalg.md section 1). Internal to cpp/linalg.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#include <arm_neon.h>

#include "array/cast.hpp"
#include "array/ndarray.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "base/workspace.hpp"
#include "linalg/element.hpp"
#include "linalg/lapack.hpp"
#include "linalg/linalg.hpp"

namespace pyst::linalg::detail {

/**
 * Index of the first entry of largest magnitude among n contiguous values: for real values the
 * largest magnitude by a vector pass, then its first position.
 */
template <class T>
std::int64_t first_largest(const T* x, std::int64_t n) {
    if constexpr (std::is_same_v<T, double>) {
        if (n >= 8) {
            float64x2_t m0 = vdupq_n_f64(0), m1 = m0;
            std::int64_t i = 0;
            for (; i + 4 <= n; i += 4) {
                m0 = vmaxq_f64(m0, vabsq_f64(vld1q_f64(x + i)));
                m1 = vmaxq_f64(m1, vabsq_f64(vld1q_f64(x + i + 2)));
            }
            double top = vmaxvq_f64(vmaxq_f64(m0, m1));
            for (; i < n; ++i) {
                top = std::max(top, std::abs(x[i]));
            }
            for (std::int64_t j = 0; j < n; ++j) {
                if (std::abs(x[j]) == top) {
                    return j;
                }
            }
            // A NaN: the scan below skips it.
        }
    }
    std::int64_t best = 0;
    Real<T> size = -1;
    for (std::int64_t i = 0; i < n; ++i) {
        Real<T> m = std::abs(x[i]);
        if (m > size) {
            size = m;
            best = i;
        }
    }
    return best;
}

/**
 * The sign rule of section 3: scale a vector (n entries, `stride` apart) by a unit factor so
 * that its entry of largest magnitude (the first on ties) is real and positive. Returns the
 * factor.
 */
template <class T>
T fix_phase(T* x, std::int64_t n, std::int64_t stride) {
    std::int64_t best = 0;
    Real<T> size = -1;
    if (stride == 1 && n > 0) {
        best = first_largest(x, n);
        size = std::abs(x[best]);
    } else {
        for (std::int64_t i = 0; i < n; ++i) {
            Real<T> m = std::abs(x[i * stride]);
            if (m > size) {
                size = m;
                best = i;
            }
        }
    }
    if (!(size > 0)) {
        return T(1);
    }
    T f = conj_of(x[best * stride] / size);
    for (std::int64_t i = 0; i < n; ++i) {
        x[i * stride] *= f;
    }
    x[best * stride] = T(size);
    return f;
}

/** The computation dtype of a linear-algebra argument: bool and integers widen to float64. */
inline DType compute_dtype(DType d, const char* function) {
    if (d == DType::String) {
        throw TypeError(std::string(function) +
                        ": linear algebra is not defined for strings; convert numbers stored as "
                        "text with astype(pyst.float64)");
    }
    return float_dtype(d);
}

inline DType joint_dtype(const NDArray& a, const NDArray& b, const char* function) {
    DType da = compute_dtype(a.dtype(), function);
    DType db = compute_dtype(b.dtype(), function);
    return promote(da, db).value();
}

inline void need_matrix(const NDArray& a, const char* function, const char* name) {
    if (a.ndim() < 2) {
        throw ValueError(std::string(function) + ": '" + name +
                         "' must have at least two dimensions (a matrix or a stack of matrices), "
                         "got " +
                         std::to_string(a.ndim()) +
                         "; reshape a vector of n values to (n, 1) or (1, n)");
    }
}

inline std::int64_t rows(const NDArray& a) {
    return a.shape()[static_cast<std::size_t>(a.ndim() - 2)];
}

inline std::int64_t cols(const NDArray& a) {
    return a.shape()[static_cast<std::size_t>(a.ndim() - 1)];
}

inline void need_square(const NDArray& a, const char* function, const char* name) {
    need_matrix(a, function, name);
    if (rows(a) != cols(a)) {
        throw ValueError(std::string(function) + ": '" + name + "' must be square, got " +
                         std::to_string(rows(a)) + " x " + std::to_string(cols(a)) +
                         "; pass an n x n matrix or a stack of them");
    }
}

inline Shape batch_of(const NDArray& a, int core) {
    return Shape(a.shape().begin(), a.shape().end() - core);
}

inline Shape with_core(Shape batch, std::initializer_list<std::int64_t> core) {
    batch.insert(batch.end(), core);
    return batch;
}

/** Matrices with more elements than this are transposed by several threads. */
inline constexpr std::int64_t kParallelTransposeElements = std::int64_t{1} << 18;

/** The tile edge of the transpose: 32 x 32 tiles of 8 x 8 register blocks. */
inline constexpr std::int64_t kTransposeTile = 32;

/**
 * Columns [j0, j1) of dst = op(src)ᵀ for a row-major rows x cols src (leading dimension lds) and
 * a row-major cols x rows dst (leading dimension ldd); op conjugates with `Conj` and, given
 * `scale`, multiplies row i of src by scale[i].
 *
 * The loop runs over 32-column panels of the destination, inside them over 32-row tiles, and
 * full tiles move as 8 x 8 blocks held in registers: every destination row of a tile is written
 * contiguously while the source rows of the tile stay in L1. At 4096 x 4096 (a power-of-two
 * stride, where the naive loop thrashes the cache) this is about 6 times faster than the naive
 * loop and 5 times faster than tiles walked in source order (measured, float64).
 */
template <bool Conj, bool Scaled, class T>
void transpose_panel(const T* src, std::int64_t rows_, std::int64_t lds, T* dst, std::int64_t ldd,
                     std::int64_t j0, std::int64_t j1, const T* scale) {
    auto op = [&](T v, std::int64_t i) {
        T x = Conj ? conj_of(v) : v;
        if constexpr (Scaled) {
            x *= scale[i];
        }
        return x;
    };
    for (std::int64_t i0 = 0; i0 < rows_; i0 += kTransposeTile) {
        std::int64_t i1 = std::min(rows_, i0 + kTransposeTile);
        if (i1 - i0 == kTransposeTile && j1 - j0 == kTransposeTile) {
            for (std::int64_t jj = j0; jj < j1; jj += 8) {
                for (std::int64_t ii = i0; ii < i1; ii += 8) {
                    T block[8][8];
                    for (int a = 0; a < 8; ++a) {
                        const T* row = src + (ii + a) * lds + jj;
                        for (int b = 0; b < 8; ++b) {
                            block[a][b] = row[b];
                        }
                    }
                    for (int b = 0; b < 8; ++b) {
                        T* out = dst + (jj + b) * ldd + ii;
                        for (int a = 0; a < 8; ++a) {
                            out[a] = op(block[a][b], ii + a);
                        }
                    }
                }
            }
            continue;
        }
        for (std::int64_t j = j0; j < j1; ++j) {
            T* out = dst + j * ldd;
            for (std::int64_t i = i0; i < i1; ++i) {
                out[i] = op(src[i * lds + j], i);
            }
        }
    }
}

/**
 * dst = op(src)ᵀ: src is a row-major rows x cols matrix with leading dimension lds, dst a
 * row-major cols x rows matrix with leading dimension ldd (equivalently, dst holds src
 * column-major). op conjugates with `Conj` and, given `scale` (rows entries), multiplies row i of
 * src by scale[i]. Large matrices are split into destination panels run
 * in parallel; a copy gives the same bits for any split.
 */
template <class T, bool Conj = false>
void transpose_copy(const T* src, std::int64_t rows_, std::int64_t cols_, std::int64_t lds, T* dst,
                    std::int64_t ldd, const T* scale = nullptr) {
    std::int64_t panels = (cols_ + kTransposeTile - 1) / kTransposeTile;
    auto panel = [&](std::int64_t p) {
        std::int64_t j0 = p * kTransposeTile;
        std::int64_t j1 = std::min(cols_, j0 + kTransposeTile);
        if (scale != nullptr) {
            transpose_panel<Conj, true>(src, rows_, lds, dst, ldd, j0, j1, scale);
        } else {
            transpose_panel<Conj, false>(src, rows_, lds, dst, ldd, j0, j1, scale);
        }
    };
    if (rows_ * cols_ >= kParallelTransposeElements && panels > 1) {
        parallel_for(panels, panel);
        return;
    }
    for (std::int64_t p = 0; p < panels; ++p) {
        panel(p);
    }
}

/**
 * Whether `x` has exactly `shape` (at least two dimensions, both matrix sides above 1) and dtype
 * `d`, and stores every matrix column-major (F order), the matrices following one another in C
 * order of the batch: a transposed view of a C-order stack, as `.T` of a matrix gives. Such a
 * stack read with the C-order offsets t m n holds matrix t column-major. Kernels may factor it
 * as it lies, which can round differently from its C-order copy (conventions section 8).
 */
inline bool column_major(const NDArray& x, const Shape& shape, DType d) {
    int nd = x.ndim();
    bool floating = d == DType::Float32 || d == DType::Float64 || d == DType::Complex64 ||
                    d == DType::Complex128;
    if (!floating || x.dtype() != d || nd < 2 || x.shape() != shape) {
        return false;
    }
    std::int64_t item = info(d).itemsize;
    std::int64_t m = shape[static_cast<std::size_t>(nd - 2)];
    std::int64_t n = shape[static_cast<std::size_t>(nd - 1)];
    const Shape& st = x.strides();
    bool f_order = m > 1 && n > 1 && st[static_cast<std::size_t>(nd - 2)] == item &&
                   st[static_cast<std::size_t>(nd - 1)] == m * item;
    std::int64_t count = 1;
    std::int64_t step = m * n * item;
    for (int i = nd - 3; i >= 0 && f_order; --i) {
        auto k = static_cast<std::size_t>(i);
        f_order = shape[k] == 1 || st[k] == step * count;
        count *= shape[k];
    }
    return f_order;
}

/**
 * A C-contiguous copy of `x` broadcast to `shape` in dtype `d` (no copy when already so). A stack
 * of F-order matrices of dtype `d` (column_major) is copied by the tiled transpose, several times
 * faster than the strided cast.
 */
inline NDArray contiguous(const NDArray& x, const Shape& shape, DType d) {
    NDArray view = x.with_geometry(x.offset(), shape, broadcast_strides(x, shape));
    if (view.dtype() == d && view.c_contiguous() && view.shape() == x.shape()) {
        return view;
    }
    NDArray out = NDArray::allocate(d, shape);
    if (column_major(x, shape, d)) {
        int nd = x.ndim();
        std::int64_t m = shape[static_cast<std::size_t>(nd - 2)];
        std::int64_t n = shape[static_cast<std::size_t>(nd - 1)];
        std::int64_t count = x.size() / (m * n);
        visit_float(d, [&]<class T>() {
            // Matrix t read row-major is its transpose, n x m.
            const T* src = reinterpret_cast<const T*>(x.data());
            T* dst = reinterpret_cast<T*>(out.data());
            for (std::int64_t t = 0; t < count; ++t) {
                transpose_copy(src + t * m * n, n, m, m, dst + t * m * n, n);
            }
        });
        return out;
    }
    WarningFlags ignored;
    cast_into(view, out, ignored);
    return out;
}

/**
 * Matrix t of a stack of m x n matrices, copied to a column-major buffer: transposed from a
 * C-contiguous stack, copied as it is from a column-major one (`columns`, see column_major).
 */
template <class T>
void load(const NDArray& stack, std::int64_t t, std::int64_t m, std::int64_t n, std::vector<T>& w,
          bool columns = false) {
    const T* src = reinterpret_cast<const T*>(stack.data()) + t * m * n;
    w.resize(static_cast<std::size_t>(m * n));
    if (columns || m == 1 || n == 1) {
        std::copy(src, src + m * n, w.begin());
        return;
    }
    transpose_copy(src, m, n, n, w.data(), m);
}

/**
 * Matrix t of a stack of m x n matrices into the column-major buffer w with leading dimension
 * ld >= m (see padded_ld): transposed from a C-contiguous stack, copied as it is from a
 * column-major one (`columns`).
 */
template <class T>
void load_padded(const NDArray& stack, std::int64_t t, std::int64_t m, std::int64_t n,
                 std::int64_t ld, std::vector<T>& w, bool columns = false) {
    if (ld == m) {
        load(stack, t, m, n, w, columns);
        return;
    }
    const T* src = reinterpret_cast<const T*>(stack.data()) + t * m * n;
    w.resize(static_cast<std::size_t>(ld * n));
    if (columns || n == 1) {
        for (std::int64_t j = 0; j < n; ++j) {
            std::copy(src + j * m, src + (j + 1) * m, w.data() + j * ld);
        }
        return;
    }
    transpose_copy(src, m, n, n, w.data(), ld);
}

/** Matrix t of a stack of m x n matrices, copied as it lies: read column-major it is the
 * transpose of a C-order matrix, or the matrix itself from a column-major stack. */
template <class T>
void load_transposed(const NDArray& stack, std::int64_t t, std::int64_t m, std::int64_t n,
                     std::vector<T>& w) {
    const T* src = reinterpret_cast<const T*>(stack.data()) + t * m * n;
    w.assign(src, src + m * n);
}

// Workspace slots of linalg's own kernels; the LAPACK wrappers of lapack.hpp hold slots 1 to 4.
// Kernels that may run inside one another (a kernel and its norms, svd_one and its sign rule)
// take different slots; the tridiagonal solves and the SVD never do, so they share theirs.
inline constexpr int kRowSumsSlot = 5;
inline constexpr int kTridiagonalSlot = 6; // 6 to 10
inline constexpr int kSvdSlot = 6;         // 6 to 10
inline constexpr int kSignRuleSlot = 11;   // 11 to 13

/**
 * The calling thread's buffer of max(n, 1) row sums (workspace kRowSumsSlot); the caller sets
 * it to zero.
 */
template <class R>
Workspace<R, kRowSumsSlot> row_sums(std::int64_t n) {
    return workspace<R, kRowSumsSlot>(std::max<std::int64_t>(n, 1));
}

/** Infinity norm (largest row sum) of a column-major n x n matrix. */
template <class T>
Real<T> norm_inf(const T* w, std::int64_t n) {
    // Row sums accumulated column by column, reading memory in order.
    auto sums = row_sums<Real<T>>(n);
    std::fill_n(sums.data(), std::max<std::int64_t>(n, 1), Real<T>(0));
    for (std::int64_t j = 0; j < n; ++j) {
        const T* col = w + j * n;
        for (std::int64_t i = 0; i < n; ++i) {
            sums[static_cast<std::size_t>(i)] += std::abs(col[i]);
        }
    }
    return *std::max_element(sums.data(), sums.data() + std::max<std::int64_t>(n, 1));
}

template <class T>
Real<T> norm_inf(const std::vector<T>& w, std::int64_t n) {
    return norm_inf(w.data(), n);
}

/**
 * The 1-norm (largest column sum, `rows` false) or infinity norm (largest row sum) of the
 * triangular matrix in the upper (`upper`) or lower triangle of a column-major n x n buffer,
 * with a unit diagonal when `unit`. The loops run over the triangle only, in memory order.
 */
template <class T>
Real<T> triangle_norm(const T* w, std::int64_t n, bool upper, bool unit, bool rows) {
    auto sums = row_sums<Real<T>>(n);
    std::fill_n(sums.data(), std::max<std::int64_t>(n, 1), Real<T>(0));
    for (std::int64_t j = 0; j < n; ++j) {
        const T* col = w + j * n;
        std::int64_t lo = upper ? 0 : j + 1;
        std::int64_t hi = upper ? j : n;
        Real<T> diag = unit ? Real<T>(1) : std::abs(col[j]);
        if (rows) {
            for (std::int64_t i = lo; i < hi; ++i) {
                sums[static_cast<std::size_t>(i)] += std::abs(col[i]);
            }
            sums[static_cast<std::size_t>(j)] += diag;
        } else {
            Real<T> s = diag;
            for (std::int64_t i = lo; i < hi; ++i) {
                s += std::abs(col[i]);
            }
            sums[static_cast<std::size_t>(j)] = s;
        }
    }
    return n == 0 ? Real<T>(0) : *std::max_element(sums.data(), sums.data() + n);
}

/** The 1-norm (equal to the infinity norm) of the symmetric or Hermitian matrix whose upper
 * triangle a column-major n x n buffer holds: one pass in memory order. */
template <class T>
Real<T> upper_symmetric_norm(const T* w, std::int64_t n) {
    auto sums = row_sums<Real<T>>(n);
    std::fill_n(sums.data(), std::max<std::int64_t>(n, 1), Real<T>(0));
    for (std::int64_t j = 0; j < n; ++j) {
        const T* col = w + j * n;
        Real<T> s = 0;
        for (std::int64_t i = 0; i < j; ++i) {
            Real<T> v = std::abs(col[i]);
            s += v;
            sums[static_cast<std::size_t>(i)] += v;
        }
        sums[static_cast<std::size_t>(j)] += s + std::abs(col[j]);
    }
    return n == 0 ? Real<T>(0) : *std::max_element(sums.data(), sums.data() + n);
}

/** The 1-norm (equal to the infinity norm) of the symmetric or Hermitian matrix whose lower
 * triangle a column-major n x n buffer holds: one pass in memory order. */
template <class T>
Real<T> lower_symmetric_norm(const T* w, std::int64_t n) {
    auto sums = row_sums<Real<T>>(n);
    std::fill_n(sums.data(), std::max<std::int64_t>(n, 1), Real<T>(0));
    for (std::int64_t j = 0; j < n; ++j) {
        const T* col = w + j * n;
        Real<T> s = 0;
        for (std::int64_t i = j + 1; i < n; ++i) {
            Real<T> v = std::abs(col[i]);
            s += v;
            sums[static_cast<std::size_t>(i)] += v;
        }
        sums[static_cast<std::size_t>(j)] += s + std::abs(col[j]);
    }
    return n == 0 ? Real<T>(0) : *std::max_element(sums.data(), sums.data() + n);
}

/** The column-major m x n buffer w (leading dimension ld) into matrix t of a C-order stack. */
template <class T>
void store(const T* w, std::int64_t ld, std::int64_t t, std::int64_t m, std::int64_t n,
           const NDArray& stack) {
    T* dst = reinterpret_cast<T*>(stack.data()) + t * m * n;
    if (n == 1 || (m == 1 && ld == 1)) {
        std::copy(w, w + m * n, dst);
        return;
    }
    transpose_copy(w, n, m, ld, dst, n);
}

template <class T>
void store(const std::vector<T>& w, std::int64_t ld, std::int64_t t, std::int64_t m, std::int64_t n,
           const NDArray& stack) {
    store(w.data(), ld, t, m, n, stack);
}

/**
 * The leading dimension of a column-major workspace whose columns hold m values of T: m, or m
 * plus 64 bytes where that makes Accelerate's factorizations faster without changing their bits
 * (measured at one and ten threads). Columns a multiple of 4 KiB apart map to the same cache
 * sets: getrf is 10 to 30% faster padded at orders 512 to 4096 there, but up to 4% slower at
 * orders such as 640 and 768, so by default only such columns are padded. geqrf, gehrd and gesdd
 * are 5 to 25% faster padded at every order with columns from 2 KiB on (`any_order`).
 */
template <class T>
std::int64_t padded_ld(std::int64_t m, bool any_order = false) {
    constexpr auto kSize = static_cast<std::int64_t>(sizeof(T));
    bool pad = any_order ? m * kSize >= 2048 : m > 0 && (m * kSize) % 4096 == 0;
    return pad ? m + 64 / kSize : m;
}

/**
 * Copy the m x n column-major src (leading dimension m) to dst (leading dimension ld) and return
 * whether its values are all finite (x - x is 0 exactly for finite x): one pass over the data
 * instead of a check and a copy. Above kParallelTransposeElements blocks of columns run in
 * parallel; a copy and a check give the same result for any split.
 */
template <class T>
bool copy_finite(const T* src, std::int64_t m, std::int64_t n, T* dst, std::int64_t ld) {
    using R = Real<T>;
    constexpr std::int64_t kBlock = std::int64_t{1} << 14;
    // Columns per block: about kBlock values.
    std::int64_t per = std::max<std::int64_t>(1, kBlock / std::max<std::int64_t>(m, 1));
    std::int64_t blocks = (n + per - 1) / per;
    constexpr std::int64_t kParts = is_complex_v<T> ? 2 : 1;
    auto block = [&](std::int64_t b) {
        bool bad = false;
        for (std::int64_t j = b * per; j < std::min(n, (b + 1) * per); ++j) {
            const R* s = reinterpret_cast<const R*>(src + j * m);
            R* d = reinterpret_cast<R*>(dst + j * ld);
            for (std::int64_t i = 0; i < m * kParts; ++i) {
                R x = s[i];
                d[i] = x;
                bad |= !(x - x == R(0));
            }
        }
        return !bad;
    };
    if (m * n < kParallelTransposeElements || blocks < 2) {
        bool finite = true;
        for (std::int64_t b = 0; b < blocks; ++b) {
            finite = block(b) && finite;
        }
        return finite;
    }
    std::vector<unsigned char> ok(static_cast<std::size_t>(blocks), 1);
    parallel_for(blocks,
                 [&](std::int64_t b) { ok[static_cast<std::size_t>(b)] = block(b) ? 1 : 0; });
    return std::all_of(ok.begin(), ok.end(), [](unsigned char x) { return x != 0; });
}

/** The message of non-finite input: matrix arguments that are factored or decomposed must be
 * finite (docs/design/linalg.md section 1). */
[[noreturn]] inline void fail_not_finite(const char* function, std::int64_t t, std::int64_t count);

/** LinAlgError unless the `size` values of matrix t of a C-contiguous stack are finite. */
template <class T>
void need_finite(const NDArray& stack, std::int64_t t, std::int64_t size, const char* function,
                 std::int64_t count) {
    if (!all_finite(reinterpret_cast<const T*>(stack.data()) + t * size, size)) {
        fail_not_finite(function, t, count);
    }
}

/** 1-norm of a column-major n x n matrix; `lower_only` mirrors the lower triangle
 * (`hermitian` with conjugation, which does not change the norm). */
template <class T>
Real<T> norm1(const T* w, std::int64_t n, bool lower_only) {
    Real<T> best = 0;
    for (std::int64_t j = 0; j < n; ++j) {
        Real<T> s = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            std::int64_t r = lower_only ? std::max(i, j) : i;
            std::int64_t c = lower_only ? std::min(i, j) : j;
            s += std::abs(w[r + c * n]);
        }
        best = std::max(best, s);
    }
    return best;
}

template <class T>
Real<T> norm1(const std::vector<T>& w, std::int64_t n, bool lower_only) {
    return norm1(w.data(), n, lower_only);
}

inline std::string position(std::int64_t t, std::int64_t count) {
    return count > 1 || t > 0 ? "matrix " + std::to_string(t) + " of the batch" : "the matrix";
}

[[noreturn]] inline void fail(const char* function, std::int64_t t, std::int64_t count,
                              const std::string& what, const std::string& fix) {
    throw LinAlgError(std::string(function) + ": " + position(t, count) + " " + what + "; " + fix);
}

template <class T>
void note(Conditioning& c, Real<T> rcond) {
    ++c.total;
    auto r = static_cast<double>(rcond);
    if (r < static_cast<double>(std::numeric_limits<Real<T>>::epsilon())) {
        ++c.nearly_singular;
    }
    c.smallest = std::min(c.smallest, r);
}

[[noreturn]] inline void fail_not_finite(const char* function, std::int64_t t, std::int64_t count) {
    fail(function, t, count, "has nan or inf entries, which this function does not take",
         "replace them with finite values first");
}

/**
 * Mirror the upper triangle of a column-major n x n matrix into the lower one (conjugated with
 * `hermitian`, whose diagonal then becomes real). Square tiles of the two triangles are swapped
 * in the order of the transpose, so the strided side stays in cache.
 */
template <class T>
void mirror_upper(T* w, std::int64_t n, bool hermitian) {
    for (std::int64_t j0 = 0; j0 < n; j0 += kTransposeTile) {
        std::int64_t j1 = std::min(n, j0 + kTransposeTile);
        for (std::int64_t i0 = 0; i0 <= j0; i0 += kTransposeTile) {
            std::int64_t i1 = std::min(n, i0 + kTransposeTile);
            // Lower tile (rows j0..j1, columns i0..i1) from the upper tile (i0..i1, j0..j1).
            for (std::int64_t i = i0; i < i1; ++i) {
                T* out = w + i * n;
                for (std::int64_t j = std::max(j0, i + 1); j < j1; ++j) {
                    T v = w[i + j * n];
                    out[j] = hermitian ? conj_of(v) : v;
                }
            }
        }
    }
    if (hermitian) {
        for (std::int64_t j = 0; j < n; ++j) {
            w[j + j * n] = T(std::real(w[j + j * n]));
        }
    }
}

/** Mirror the lower triangle of a column-major n x n matrix into the upper one (conjugated with
 * `hermitian`, whose diagonal then becomes real), tile by tile as mirror_upper. */
template <class T>
void mirror_lower(T* w, std::int64_t n, bool hermitian) {
    for (std::int64_t j0 = 0; j0 < n; j0 += kTransposeTile) {
        std::int64_t j1 = std::min(n, j0 + kTransposeTile);
        for (std::int64_t i0 = 0; i0 <= j0; i0 += kTransposeTile) {
            std::int64_t i1 = std::min(n, i0 + kTransposeTile);
            // Upper tile (rows i0..i1, columns j0..j1) from the lower tile (j0..j1, i0..i1).
            for (std::int64_t i = i0; i < i1; ++i) {
                const T* col = w + i * n;
                for (std::int64_t j = std::max(j0, i + 1); j < j1; ++j) {
                    T v = col[j];
                    w[i + j * n] = hermitian ? conj_of(v) : v;
                }
            }
        }
    }
    if (hermitian) {
        for (std::int64_t j = 0; j < n; ++j) {
            w[j + j * n] = T(std::real(w[j + j * n]));
        }
    }
}

/** Zero the strictly lower (`lower_part`) or strictly upper triangle of a column-major n x n
 * matrix. */
template <class T>
void zero_triangle(T* w, std::int64_t n, bool lower_part) {
    for (std::int64_t j = 0; j < n; ++j) {
        T* col = w + j * n;
        if (lower_part) {
            std::fill(col + j + 1, col + n, T(0));
        } else {
            std::fill(col, col + j, T(0));
        }
    }
}

/** Below this order a matrix of a batch is small enough for Accelerate to run it on the calling
 * thread, so the matrices of a batch can run in parallel with bit-identical results. */
inline constexpr std::int64_t kParallelBatchOrder = 64;

/** Matrices of order n per block of a parallel batch: about 2¹⁴ elements, at least one. */
inline std::int64_t batch_block(std::int64_t n) {
    return std::max<std::int64_t>(1, (std::int64_t{1} << 14) / std::max<std::int64_t>(1, n * n));
}

inline void merge(Conditioning& into, const Conditioning& part) {
    into.total += part.total;
    into.nearly_singular += part.nearly_singular;
    into.smallest = std::min(into.smallest, part.smallest);
}

/**
 * Run body(lo, hi, conditioning) over [0, count) in blocks. Batches whose largest dimension n
 * (of the matrix and of a right-hand side) is at most kParallelBatchOrder run their blocks in
 * parallel (block sizes depend on n only); larger ones run as one block on the calling thread,
 * where Accelerate may use its own threads. Every matrix is computed by the same calls either
 * way, so the bits do not depend on the thread count. A block stops at its first error; the
 * error of the lowest block is rethrown, which is the error of the lowest matrix that fails, as
 * in a serial loop. The conditioning of the blocks is merged into `conditioning`.
 */
template <class Body>
void for_each_matrix(std::int64_t count, std::int64_t n, Conditioning& conditioning, Body&& body) {
    if (count <= 0) {
        return;
    }
    std::int64_t per = n <= kParallelBatchOrder ? batch_block(n) : count;
    std::int64_t blocks = (count + per - 1) / per;
    if (blocks == 1) {
        body(std::int64_t{0}, count, conditioning);
        return;
    }
    std::vector<Conditioning> parts(static_cast<std::size_t>(blocks));
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(blocks));
    parallel_for(blocks, [&](std::int64_t b) {
        try {
            body(b * per, std::min(count, (b + 1) * per), parts[static_cast<std::size_t>(b)]);
        } catch (...) {
            errors[static_cast<std::size_t>(b)] = std::current_exception();
        }
    });
    for (std::int64_t b = 0; b < blocks; ++b) {
        if (errors[static_cast<std::size_t>(b)]) {
            std::rethrow_exception(errors[static_cast<std::size_t>(b)]);
        }
        merge(conditioning, parts[static_cast<std::size_t>(b)]);
    }
}

/** for_each_matrix for functions without a ConditioningWarning: body(lo, hi). */
template <class Body>
void for_each_matrix(std::int64_t count, std::int64_t n, Body&& body) {
    Conditioning unused;
    for_each_matrix(count, n, unused,
                    [&](std::int64_t lo, std::int64_t hi, Conditioning&) { body(lo, hi); });
}

inline bool hermitian_structure(Structure s) {
    return s == Structure::Hermitian;
}

inline char trans_flag(bool transpose, bool complex) {
    return !transpose ? 'N' : (complex ? 'C' : 'T');
}

/** Right-hand side b as a stack (..., M, K); `vector` when b has one dimension. */
inline NDArray as_rhs(const NDArray& b, std::int64_t m, const char* function, bool& vector) {
    if (b.ndim() == 0) {
        throw ValueError(std::string(function) +
                         ": 'b' must have at least one dimension; pass an array of shape (n,) "
                         "or (n, k)");
    }
    vector = b.ndim() == 1;
    NDArray r = vector ? b.reshaped({b.shape()[0], 1}) : b;
    if (rows(r) != m) {
        throw ValueError(std::string(function) + ": 'b' has " + std::to_string(rows(r)) +
                         " rows where 'a' has " + std::to_string(m) + "; pass 'b' with " +
                         std::to_string(m) + " rows");
    }
    return r;
}

inline NDArray finish_rhs(const NDArray& out, const Shape& batch, std::int64_t m, bool vector) {
    return vector ? out.reshaped(with_core(batch, {m})) : out;
}

/** Two probe columns appended to a right-hand side: all ones and Higham's alternating vector
 * (-1)^i (1 + i / (m - 1)). Solving with them costs no extra pass over the factor, and
 * ||A⁻¹ x||₁ / ||x||₁ is a lower bound of ||A⁻¹||₁. */
template <class T>
void append_probes(std::vector<T>& wb, std::int64_t m, std::int64_t k, std::int64_t total) {
    wb.resize(static_cast<std::size_t>(m * total));
    std::fill(wb.begin() + m * (k + 2), wb.end(), T(0));
    double step = 1.0 / static_cast<double>(std::max<std::int64_t>(1, m - 1));
    for (std::int64_t i = 0; i < m; ++i) {
        double alt = (i % 2 == 0 ? 1.0 : -1.0) * (1.0 + static_cast<double>(i) * step);
        wb[static_cast<std::size_t>(i + k * m)] = T(1);
        wb[static_cast<std::size_t>(i + (k + 1) * m)] = T(static_cast<Real<T>>(alt));
    }
}

/** ||x||₁ of the two probes: m for the ones, sum (1 + i / (m - 1)) = 3m/2 for the other. */
inline double probe_norm(std::int64_t m, bool alternating) {
    if (!alternating || m <= 1) {
        return static_cast<double>(m);
    }
    return 1.5 * static_cast<double>(m);
}

/** The lower bound of ||A⁻¹||₁ from the solved probe columns k and k + 1 (column-major, m
 * rows). */
template <class T>
double probe_bound(const std::vector<T>& wb, std::int64_t m, std::int64_t k) {
    double best = 0;
    for (std::int64_t c = k; c < k + 2; ++c) {
        double y = 0;
        for (std::int64_t i = 0; i < m; ++i) {
            y += static_cast<double>(std::abs(wb[static_cast<std::size_t>(i + c * m)]));
        }
        if (std::isnan(y)) {
            return y; // nan reached the solution: the caller checks the input
        }
        best = std::max(best, y / probe_norm(m, c > k));
    }
    return best;
}

/**
 * Record the conditioning of one solve (docs/design/linalg.md section 1): the probe bound gives
 * an upper bound of the reciprocal condition number; only when it lies within a factor 100 of
 * the machine epsilon does `exact` (the LAPACK estimator) decide.
 */
template <class T, class Exact>
void judge(Conditioning& c, double anorm, double bound, Exact exact) {
    double eps = static_cast<double>(std::numeric_limits<Real<T>>::epsilon());
    double upper = anorm * bound > 0 ? 1.0 / (anorm * bound) : 0.0;
    if (!(upper >= 100.0 * eps)) {
        note<T>(c, exact());
        return;
    }
    ++c.total;
    c.smallest = std::min(c.smallest, upper);
}

} // namespace pyst::linalg::detail

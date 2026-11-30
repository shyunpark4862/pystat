// SPDX-License-Identifier: MIT
/**
 * @file
 * Matrix product kernels. Floating-point products of contiguous matrices call Accelerate's BLAS
 * outside pystat's parallel regions; integer products use an exact loop that wraps on overflow.
 */

#include "array/matmul.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <Accelerate/Accelerate.h>

#include <arm_neon.h>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "array/iterate.hpp"
#include "array/reduce.hpp"
#include "base/assert.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst {

namespace {

NDArray as_contiguous(const NDArray& a, DType d) {
    if (a.dtype() == d && a.c_contiguous()) {
        return a;
    }
    WarningFlags ignored;
    NDArray out = NDArray::allocate(d, a.shape());
    cast_into(a, out, ignored);
    return out;
}

/** Products of this much work (m n k) and more go to BLAS; smaller ones run the loops below. */
constexpr std::int64_t kBlasWork = std::int64_t{1} << 12;

/**
 * The arithmetic of the product loops: integers wrap in unsigned arithmetic, like the integer
 * operators; complex values multiply by the textbook formula, as BLAS does.
 */
template <class T>
struct Word {
    using type = T;
};

template <std::integral T>
struct Word<T> {
    using type = std::make_unsigned_t<T>;
};

template <class T>
struct Arith {
    using W = typename Word<T>::type;
    static W load(T x) { return static_cast<W>(x); }
    static T store(W x) { return static_cast<T>(x); }
    static W add(W a, W b) { return static_cast<W>(a + b); }
    static W multiply(W a, W b) {
        if constexpr (is_complex_v<T>) {
            return W(a.real() * b.real() - a.imag() * b.imag(),
                     a.real() * b.imag() + a.imag() * b.real());
        } else {
            return static_cast<W>(a * b);
        }
    }
    static W fma(W a, W b, W c) {
        if constexpr (is_complex_v<T>) {
            return W(c.real() + (a.real() * b.real() - a.imag() * b.imag()),
                     c.imag() + (a.real() * b.imag() + a.imag() * b.real()));
        } else if constexpr (std::is_integral_v<T>) {
            return static_cast<W>(c + static_cast<W>(a * b));
        } else {
            return std::fma(a, b, c);
        }
    }
};

/** The dot product of x and y over k terms: eight interleaved partial sums, combined pairwise. */
template <class T>
T dot(const T* x, const T* y, std::int64_t k) {
    using A = Arith<T>;
    using W = typename A::W;
    W acc[8] = {};
    std::int64_t i = 0;
    for (; i + 8 <= k; i += 8) {
        for (int j = 0; j < 8; ++j) {
            acc[j] = A::fma(A::load(x[i + j]), A::load(y[i + j]), acc[j]);
        }
    }
    for (int j = 0; i < k; ++i, ++j) {
        acc[j] = A::fma(A::load(x[i]), A::load(y[i]), acc[j]);
    }
    W total = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    return A::store(total);
}

/** One row of C = A B for a fixed row length N: the accumulators stay in registers. */
template <class T, int N>
void row_fixed(const T* ar, const T* bt, T* cr, std::int64_t k) {
    using A = Arith<T>;
    using W = typename A::W;
    W acc[N] = {};
    for (std::int64_t p = 0; p < k; ++p) {
        const W x = A::load(ar[p]);
        const T* bp = bt + p * N;
        for (int j = 0; j < N; ++j) {
            acc[j] = A::fma(x, A::load(bp[j]), acc[j]);
        }
    }
    for (int j = 0; j < N; ++j) {
        cr[j] = A::store(acc[j]);
    }
}

/**
 * One row of C = A B for complex<double>, cr[j] = sum over p of ar[p] bt[p n + j], with the parts
 * of each column accumulated by four fused operations per term in the order re += xr br,
 * re -= xi bi, im += xr bi, im += xi br. Columns go eight, then two at a time through NEON
 * registers (parts deinterleaved by the two-register loads), and the last one alone with the
 * same operations, so every column gets the same bits wherever it falls.
 */
void row_complex(const std::complex<double>* ar, const std::complex<double>* bt,
                 std::complex<double>* cr, std::int64_t k, std::int64_t n, std::int64_t start = 0) {
    // With a start, bt and cr point at column `start` and the columns from there are computed;
    // n stays the row length of B.
    const auto* a = reinterpret_cast<const double*>(ar);
    const auto* b = reinterpret_cast<const double*>(bt);
    auto* c = reinterpret_cast<double*>(cr);
    const std::int64_t columns = n - start;
    std::int64_t j = 0;
    for (; j + 8 <= columns; j += 8) {
        float64x2_t re[4], im[4];
        for (int v = 0; v < 4; ++v) {
            re[v] = vdupq_n_f64(0.0);
            im[v] = vdupq_n_f64(0.0);
        }
        for (std::int64_t p = 0; p < k; ++p) {
            const float64x2_t xr = vdupq_n_f64(a[2 * p]), xi = vdupq_n_f64(a[2 * p + 1]);
            const double* bp = b + 2 * (p * n + j);
            for (int v = 0; v < 4; ++v) {
                const float64x2x2_t y = vld2q_f64(bp + 4 * v);
                re[v] = vfmsq_f64(vfmaq_f64(re[v], xr, y.val[0]), xi, y.val[1]);
                im[v] = vfmaq_f64(vfmaq_f64(im[v], xr, y.val[1]), xi, y.val[0]);
            }
        }
        for (int v = 0; v < 4; ++v) {
            vst2q_f64(c + 2 * j + 4 * v, (float64x2x2_t{re[v], im[v]}));
        }
    }
    for (; j + 2 <= columns; j += 2) {
        float64x2_t re = vdupq_n_f64(0.0), im = vdupq_n_f64(0.0);
        for (std::int64_t p = 0; p < k; ++p) {
            const float64x2_t xr = vdupq_n_f64(a[2 * p]), xi = vdupq_n_f64(a[2 * p + 1]);
            const float64x2x2_t y = vld2q_f64(b + 2 * (p * n + j));
            re = vfmsq_f64(vfmaq_f64(re, xr, y.val[0]), xi, y.val[1]);
            im = vfmaq_f64(vfmaq_f64(im, xr, y.val[1]), xi, y.val[0]);
        }
        vst2q_f64(c + 2 * j, (float64x2x2_t{re, im}));
    }
    for (; j < columns; ++j) {
        double re = 0.0, im = 0.0;
        for (std::int64_t p = 0; p < k; ++p) {
            const double xr = a[2 * p], xi = a[2 * p + 1];
            const double yr = b[2 * (p * n + j)], yi = b[2 * (p * n + j) + 1];
            re = std::fma(-xi, yi, std::fma(xr, yr, re));
            im = std::fma(xi, yr, std::fma(xr, yi, im));
        }
        c[2 * j] = re;
        c[2 * j + 1] = im;
    }
}

/**
 * Two rows of C = A B for complex<double> (rows ar0 and ar1 of A, the same B): the columns that
 * row_complex takes eight at a time, with the same operations in the same order for each, so the
 * bits are those of row_complex. The two rows give twice the independent chains of fused
 * operations, which hides their latency; the loads of B serve both.
 */
void rows_complex(const std::complex<double>* ar0, const std::complex<double>* ar1,
                  const std::complex<double>* bt, std::complex<double>* cr0,
                  std::complex<double>* cr1, std::int64_t k, std::int64_t n) {
    const auto* a0 = reinterpret_cast<const double*>(ar0);
    const auto* a1 = reinterpret_cast<const double*>(ar1);
    const auto* b = reinterpret_cast<const double*>(bt);
    auto* c0 = reinterpret_cast<double*>(cr0);
    auto* c1 = reinterpret_cast<double*>(cr1);
    const std::int64_t wide = n / 8 * 8;
    for (std::int64_t j = 0; j < wide; j += 8) {
        float64x2_t re0[4], im0[4], re1[4], im1[4];
        for (int v = 0; v < 4; ++v) {
            re0[v] = im0[v] = re1[v] = im1[v] = vdupq_n_f64(0.0);
        }
        for (std::int64_t p = 0; p < k; ++p) {
            const float64x2_t xr0 = vdupq_n_f64(a0[2 * p]), xi0 = vdupq_n_f64(a0[2 * p + 1]);
            const float64x2_t xr1 = vdupq_n_f64(a1[2 * p]), xi1 = vdupq_n_f64(a1[2 * p + 1]);
            const double* bp = b + 2 * (p * n + j);
            for (int v = 0; v < 4; ++v) {
                const float64x2x2_t y = vld2q_f64(bp + 4 * v);
                re0[v] = vfmsq_f64(vfmaq_f64(re0[v], xr0, y.val[0]), xi0, y.val[1]);
                im0[v] = vfmaq_f64(vfmaq_f64(im0[v], xr0, y.val[1]), xi0, y.val[0]);
                re1[v] = vfmsq_f64(vfmaq_f64(re1[v], xr1, y.val[0]), xi1, y.val[1]);
                im1[v] = vfmaq_f64(vfmaq_f64(im1[v], xr1, y.val[1]), xi1, y.val[0]);
            }
        }
        for (int v = 0; v < 4; ++v) {
            vst2q_f64(c0 + 2 * j + 4 * v, (float64x2x2_t{re0[v], im0[v]}));
            vst2q_f64(c1 + 2 * j + 4 * v, (float64x2x2_t{re1[v], im1[v]}));
        }
    }
    if (wide < n) {
        // The narrower columns of each row, as row_complex computes them.
        row_complex(ar0, bt + wide, cr0 + wide, k, n, wide);
        row_complex(ar1, bt + wide, cr1 + wide, k, n, wide);
    }
}

/**
 * C_t = A_t B_t for `batches` row-major products of m x k by k x n, with loops: each element of a
 * row of C accumulates its k terms in order. The rows of all batches are the parallel work, in
 * blocks that depend on the shape only.
 */
template <class T>
void product_rows(std::int64_t batches, std::int64_t m, std::int64_t n, std::int64_t k, const T* a,
                  const T* b, T* c) {
    using A = Arith<T>;
    using W = typename A::W;
    const std::int64_t rows = batches * m;
    const std::int64_t row_work = std::max<std::int64_t>(1, n * k);
    const std::int64_t per_block = std::max<std::int64_t>(1, kBlockWork / row_work);
    const std::int64_t blocks = (rows + per_block - 1) / per_block;
    auto run = [&](std::int64_t block) {
        const std::int64_t first = block * per_block, last = std::min(rows, first + per_block);
        std::int64_t t = first / m, i = first % m;
        for (std::int64_t r = first; r < last; ++r, ++i) {
            if (i == m) {
                i = 0;
                ++t;
            }
            const T* ar = a + r * k;
            const T* bt = b + t * k * n;
            T* cr = c + r * n;
            if constexpr (std::is_same_v<T, std::complex<double>>) {
                if (n >= 8 && r + 1 < last && i + 1 < m) {
                    // Two rows of the same product at once.
                    rows_complex(ar, ar + k, bt, cr, cr + n, k, n);
                    ++r;
                    ++i;
                    continue;
                }
                if (n > 1) {
                    row_complex(ar, bt, cr, k, n);
                    continue;
                }
            }
            switch (n) {
            case 1:
                cr[0] = dot(ar, bt, k);
                continue;
            case 2:
                row_fixed<T, 2>(ar, bt, cr, k);
                continue;
            case 3:
                row_fixed<T, 3>(ar, bt, cr, k);
                continue;
            case 4:
                row_fixed<T, 4>(ar, bt, cr, k);
                continue;
            case 8:
                row_fixed<T, 8>(ar, bt, cr, k);
                continue;
            default:
                break;
            }
            // Rows of up to 64 elements accumulate in registers or the stack; longer rows
            // accumulate in place, which keeps the same order of the k terms.
            if (n <= 64) {
                W acc[64];
                for (std::int64_t j = 0; j < n; ++j) {
                    acc[j] = W{};
                }
                for (std::int64_t p = 0; p < k; ++p) {
                    const W x = A::load(ar[p]);
                    const T* bp = bt + p * n;
                    for (std::int64_t j = 0; j < n; ++j) {
                        acc[j] = A::fma(x, A::load(bp[j]), acc[j]);
                    }
                }
                for (std::int64_t j = 0; j < n; ++j) {
                    cr[j] = A::store(acc[j]);
                }
                continue;
            }
            for (std::int64_t j = 0; j < n; ++j) {
                cr[j] = T{};
            }
            for (std::int64_t p = 0; p < k; ++p) {
                const W x = A::load(ar[p]);
                const T* bp = bt + p * n;
                for (std::int64_t j = 0; j < n; ++j) {
                    cr[j] = A::store(A::fma(x, A::load(bp[j]), A::load(cr[j])));
                }
            }
        }
    };
    if (rows * row_work < kSerialWork || blocks == 1) {
        for (std::int64_t block = 0; block < blocks; ++block) {
            run(block);
        }
    } else {
        parallel_for(blocks, run);
    }
}

/**
 * C = A B for row-major C (m x n), with A (m x k) and B (k x n) each stored row-major or as the
 * transpose of a row-major matrix (`ta`, `tb`), which BLAS reads in place.
 */
template <class T>
void gemm(std::int64_t m, std::int64_t n, std::int64_t k, const T* a, const T* b, T* c,
          bool ta = false, bool tb = false) {
    if (m == 0 || n == 0) {
        return;
    }
    if (k == 0) {
        // An empty sum; BLAS rejects the zero leading dimension.
        std::fill(c, c + m * n, T{});
        return;
    }
    const CBLAS_TRANSPOSE oa = ta ? CblasTrans : CblasNoTrans, ob = tb ? CblasTrans : CblasNoTrans;
    const std::int64_t lda = ta ? m : k, ldb = tb ? k : n;
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemm(CblasRowMajor, oa, ob, m, n, k, 1.0, a, lda, b, ldb, 0.0, c, n);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemm(CblasRowMajor, oa, ob, m, n, k, 1.0F, a, lda, b, ldb, 0.0F, c, n);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        std::complex<double> one(1.0, 0.0), zero(0.0, 0.0);
        cblas_zgemm(CblasRowMajor, oa, ob, m, n, k, &one, a, lda, b, ldb, &zero, c, n);
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        std::complex<float> one(1.0F, 0.0F), zero(0.0F, 0.0F);
        cblas_cgemm(CblasRowMajor, oa, ob, m, n, k, &one, a, lda, b, ldb, &zero, c, n);
    } else {
        PYST_ASSERT(!ta && !tb);
        product_rows<T>(1, m, n, k, a, b, c);
    }
}

} // namespace

namespace {

/** C_t = A_t B_t over `batches` contiguous products of compute dtype `compute`, into `out`. */
void products(DType compute, const NDArray& ab, const NDArray& bb, const NDArray& out,
              std::int64_t batches, std::int64_t m, std::int64_t n, std::int64_t k) {
    const std::int64_t item = out.itemsize();
    auto run = [&]<class T>() {
        if (std::is_integral_v<T> || m * n * k < kBlasWork) {
            // Small products cost less in the loops than in a BLAS call each.
            product_rows<T>(batches, m, n, k, reinterpret_cast<const T*>(ab.data()),
                            reinterpret_cast<const T*>(bb.data()),
                            reinterpret_cast<T*>(out.data()));
            return;
        }
        for (std::int64_t t = 0; t < batches; ++t) {
            gemm<T>(m, n, k, reinterpret_cast<const T*>(ab.data() + t * m * k * item),
                    reinterpret_cast<const T*>(bb.data() + t * k * n * item),
                    reinterpret_cast<T*>(out.data() + t * m * n * item));
        }
    };
    switch (compute) {
    case DType::UInt8:
        run.template operator()<std::uint8_t>();
        break;
    case DType::Int32:
        run.template operator()<std::int32_t>();
        break;
    case DType::Int64:
        run.template operator()<std::int64_t>();
        break;
    case DType::Float32:
        run.template operator()<float>();
        break;
    case DType::Float64:
        run.template operator()<double>();
        break;
    case DType::Complex64:
        run.template operator()<std::complex<float>>();
        break;
    case DType::Complex128:
        run.template operator()<std::complex<double>>();
        break;
    default:
        // The caller computes bool in int64 and rejects strings.
        PYST_ASSERT(compute != DType::Bool && compute != DType::String);
        break;
    }
}

[[noreturn]] void inner_mismatch(std::int64_t k, std::int64_t k2) {
    throw ValueError("__matmul__: inner extents differ (" + std::to_string(k) + " and " +
                     std::to_string(k2) +
                     "); the last axis of the left operand must match the second-to-last "
                     "axis of the right one");
}

} // namespace

NDArray matmul(const NDArray& a_in, const NDArray& b_in) {
    DType compute, result;
    binary_dtypes(Binary::Multiply, a_in.dtype(), b_in.dtype(), "__matmul__", compute, result);
    // Integer products accumulate in int64 like sums (conventions section 3).
    if (compute == DType::Bool || compute == DType::UInt8 || compute == DType::Int32) {
        compute = result = DType::Int64;
    }
    if (a_in.ndim() == 2 && b_in.ndim() == 2 && a_in.dtype() == compute &&
        b_in.dtype() == compute && a_in.c_contiguous() && b_in.c_contiguous()) {
        // Two matrices as they are: no batch axes, conversions or reshaping.
        const std::int64_t m = a_in.shape()[0], k = a_in.shape()[1];
        const std::int64_t k2 = b_in.shape()[0], n = b_in.shape()[1];
        if (k != k2) {
            inner_mismatch(k, k2);
        }
        NDArray out = NDArray::allocate(compute, {m, n});
        products(compute, a_in, b_in, out, 1, m, n, k);
        return out;
    }
    if (a_in.ndim() == 2 && b_in.ndim() == 2 && a_in.dtype() == compute &&
        b_in.dtype() == compute && (info(compute).kind == 'f' || info(compute).kind == 'c')) {
        // Matrices that are row-major or transposed row-major go to BLAS in place.
        auto transposed = [](const NDArray& x) {
            return x.strides()[0] == x.itemsize() && x.strides()[1] == x.shape()[0] * x.itemsize();
        };
        const bool ta = !a_in.c_contiguous() && transposed(a_in);
        const bool tb = !b_in.c_contiguous() && transposed(b_in);
        const std::int64_t m = a_in.shape()[0], k = a_in.shape()[1];
        const std::int64_t k2 = b_in.shape()[0], n = b_in.shape()[1];
        if (k != k2) {
            inner_mismatch(k, k2);
        }
        if ((ta || a_in.c_contiguous()) && (tb || b_in.c_contiguous()) && m * n * k >= kBlasWork &&
            k > 0) {
            NDArray out = NDArray::allocate(compute, {m, n});
            visit_float(compute, [&]<class T>() {
                gemm<T>(m, n, k, reinterpret_cast<const T*>(a_in.data()),
                        reinterpret_cast<const T*>(b_in.data()), reinterpret_cast<T*>(out.data()),
                        ta, tb);
            });
            return out;
        }
    }
    bool vector_a = a_in.ndim() == 1, vector_b = b_in.ndim() == 1;
    NDArray a = vector_a ? a_in.reshaped({1, a_in.shape()[0]}) : a_in;
    NDArray b = vector_b ? b_in.reshaped({b_in.shape()[0], 1}) : b_in;
    std::int64_t m = a.shape()[static_cast<std::size_t>(a.ndim() - 2)];
    std::int64_t k = a.shape()[static_cast<std::size_t>(a.ndim() - 1)];
    std::int64_t k2 = b.shape()[static_cast<std::size_t>(b.ndim() - 2)];
    std::int64_t n = b.shape()[static_cast<std::size_t>(b.ndim() - 1)];
    if (k != k2) {
        inner_mismatch(k, k2);
    }
    Shape batch_a(a.shape().begin(), a.shape().end() - 2);
    Shape batch_b(b.shape().begin(), b.shape().end() - 2);
    Shape batch = broadcast_shapes(batch_a, batch_b, "__matmul__");
    Shape full_a = batch, full_b = batch, out_shape = batch;
    full_a.insert(full_a.end(), {m, k});
    full_b.insert(full_b.end(), {k, n});
    out_shape.insert(out_shape.end(), {m, n});
    NDArray ab =
        as_contiguous(a.with_geometry(a.offset(), full_a, broadcast_strides(a, full_a)), compute);
    NDArray bb =
        as_contiguous(b.with_geometry(b.offset(), full_b, broadcast_strides(b, full_b)), compute);
    NDArray out = NDArray::allocate(compute, out_shape);
    products(compute, ab, bb, out, shape_size(batch, "__matmul__"), m, n, k);
    Shape final_shape = batch;
    if (!vector_a) {
        final_shape.push_back(m);
    }
    if (!vector_b) {
        final_shape.push_back(n);
    }
    return out.reshaped(final_shape);
}

namespace {

/** `a` with dtype `d` and row-major layout; a copy only when it is not so already. */
NDArray row_major(const NDArray& a, DType d) {
    if (a.dtype() == d) {
        return a.c_contiguous() ? a : a.copy();
    }
    WarningFlags ignored;
    return cast(a, d, ignored);
}

/** An operand of a contraction with one letter per axis. */
struct Term {
    std::string letters;
    NDArray array;
};

/** Sum `t` over its letters that `keep` does not hold (letters of no other term or the output). */
void sum_out(Term& t, const std::string& keep) {
    ReduceOptions options;
    std::string kept;
    for (std::size_t d = 0; d < t.letters.size(); ++d) {
        if (keep.find(t.letters[d]) == std::string::npos) {
            options.axes.push_back(static_cast<int>(d));
        } else {
            kept += t.letters[d];
        }
    }
    if (options.axes.empty()) {
        return;
    }
    t.array = reduce(Reduce::Sum, t.array, options, "einsum");
    t.letters = kept;
}

/** The view of `t` with its axes in the order of `order` (a permutation of its letters). */
NDArray arranged(const Term& t, const std::string& order) {
    std::vector<int> axes;
    bool identity = true;
    for (std::size_t d = 0; d < order.size(); ++d) {
        auto at = static_cast<int>(t.letters.find(order[d]));
        identity = identity && at == static_cast<int>(d);
        axes.push_back(at);
    }
    return identity ? t.array : t.array.transposed(axes);
}

/** A row-major array of `t` with its axes in the order of `order`. */
NDArray in_order(const Term& t, const std::string& order) {
    NDArray v = arranged(t, order);
    return v.c_contiguous() ? v : v.copy();
}

template <class T>
void contract(std::int64_t batches, std::int64_t m, std::int64_t n, std::int64_t k, const T* a,
              const T* b, T* c) {
    if (k == 0) {
        std::fill(c, c + batches * m * n, T{});
        return;
    }
    if constexpr (!std::is_integral_v<T>) {
        if (m * n * k >= kBlasWork && !(m == 1 && n == 1)) {
            for (std::int64_t t = 0; t < batches; ++t) {
                gemm<T>(m, n, k, a + t * m * k, b + t * k * n, c + t * m * n);
            }
            return;
        }
    }
    product_rows<T>(batches, m, n, k, a, b, c);
}

/** The extent of each letter of `letters`, read from the terms that hold it. */
Shape extents(const std::string& letters, const std::array<std::int64_t, 128>& extent) {
    Shape shape;
    for (char c : letters) {
        shape.push_back(extent[static_cast<std::size_t>(c)]);
    }
    return shape;
}

std::int64_t product_of(const Shape& shape) {
    std::int64_t p = 1;
    for (std::int64_t e : shape) {
        p *= e;
    }
    return p;
}

/**
 * The contraction of two operands without repeated letters into a term of the letters `keep`
 * (those the output or a later contraction needs): letters of one operand only that `keep` lacks
 * are summed first (a reduction), then the rest is a batch of matrix products over (batch
 * letters, left letters, contracted letters) by (batch, contracted, right). The result's letters
 * are batch + left + right, in the order of `keep`. The plan depends on the subscripts and the
 * shapes only.
 */
Term contract_pair(Term ta, Term tb, const std::string& keep,
                   const std::array<std::int64_t, 128>& extent, DType acc) {
    sum_out(ta, keep + tb.letters);
    sum_out(tb, keep + ta.letters);
    const std::string& la = ta.letters;
    const std::string& lb = tb.letters;
    std::string batch, left, right, contracted;
    for (char c : keep) {
        bool in_a = la.find(c) != std::string::npos, in_b = lb.find(c) != std::string::npos;
        (in_a && in_b ? batch : in_a ? left : right) += c;
    }
    for (char c : la) {
        if (keep.find(c) == std::string::npos) {
            contracted += c;
        }
    }
    const std::int64_t batches = product_of(extents(batch, extent));
    const std::int64_t m = product_of(extents(left, extent));
    const std::int64_t n = product_of(extents(right, extent));
    const std::int64_t k = product_of(extents(contracted, extent));
    NDArray a = row_major(arranged(ta, batch + left + contracted), acc);
    NDArray b = row_major(arranged(tb, batch + contracted + right), acc);
    std::string raw = batch + left + right;
    NDArray out = NDArray::allocate(acc, extents(raw, extent));
    auto run = [&]<class T>() {
        contract<T>(batches, m, n, k, reinterpret_cast<const T*>(a.data()),
                    reinterpret_cast<const T*>(b.data()), reinterpret_cast<T*>(out.data()));
    };
    if (acc == DType::Complex128) {
        run.template operator()<std::complex<double>>();
    } else if (acc == DType::Float64) {
        run.template operator()<double>();
    } else {
        run.template operator()<std::int64_t>();
    }
    return {std::move(raw), std::move(out)};
}

/**
 * `t` without repeated letters: an axis per distinct letter, in the order of first appearance,
 * whose stride is the sum of the strides of the axes that letter names (the diagonal, a view).
 */
void take_diagonals(Term& t) {
    std::string letters;
    Shape shape, strides;
    for (std::size_t d = 0; d < t.letters.size(); ++d) {
        const char c = t.letters[d];
        const std::size_t at = letters.find(c);
        if (at == std::string::npos) {
            letters += c;
            shape.push_back(t.array.shape()[d]);
            strides.push_back(t.array.strides()[d]);
        } else {
            strides[at] += t.array.strides()[d];
        }
    }
    if (letters.size() != t.letters.size()) {
        t.array = t.array.with_geometry(t.array.offset(), shape, strides);
        t.letters = letters;
    }
}

/** Letters as bits: a-z are bits 0-25, A-Z bits 26-51. */
using LetterSet = std::uint64_t;

LetterSet letter_bit(char c) {
    return LetterSet{1} << (c >= 'a' ? c - 'a' : 26 + (c - 'A'));
}

LetterSet letter_set(const std::string& letters) {
    LetterSet s = 0;
    for (char c : letters) {
        s |= letter_bit(c);
    }
    return s;
}

/**
 * A contraction tree over the operands: node i < count is operand i; every later node joins its
 * children `left` and `right` (left contracted as the left factor) and keeps the letters `kept`.
 * The last node is the root.
 */
struct ContractionTree {
    struct Node {
        int left = -1, right = -1;
        LetterSet kept = 0;
    };
    std::vector<Node> nodes;
};

/** The product of the extents of the letters of `s`, the size of a term over them. */
double set_size(LetterSet s, const std::array<double, 52>& extent) {
    double p = 1.0;
    for (; s != 0; s &= s - 1) {
        p *= extent[static_cast<std::size_t>(std::countr_zero(s))];
    }
    return p;
}

/**
 * Up to this many operands, plan_optimal searches every pairwise order; beyond, plan_greedy picks
 * one. The search takes about 3^count steps: measured on einsum of 3 x 3 chains and stars, it adds
 * under half a microsecond to a call of 6 operands (3 us), but 2.4 us at 7 and 8 us at 8 operands,
 * where the greedy plan costs 0.6 us; for large operands, where the order matters most, the
 * contractions dwarf either.
 */
constexpr int kOptimalOperands = 6;

/**
 * The contraction tree of least work over every order of pairwise contractions (dynamic
 * programming over the subsets of operands): the work of a contraction is the product of the
 * extents of the letters of both factors, and a subset's term keeps the letters the output or an
 * operand outside it holds. Ties keep the first split found, so the plan depends on the
 * subscripts and the shapes only.
 */
ContractionTree plan_optimal(const std::vector<LetterSet>& leaves, LetterSet output,
                             const std::array<double, 52>& extent) {
    const int count = static_cast<int>(leaves.size());
    const std::uint32_t all = (std::uint32_t{1} << count) - 1;
    std::vector<LetterSet> letters(all + 1, 0), kept(all + 1, 0);
    std::vector<double> cost(all + 1, 0.0);
    std::vector<std::uint32_t> split(all + 1, 0);
    for (std::uint32_t s = 1; s <= all; ++s) {
        const std::uint32_t low = s & (~s + 1);
        letters[s] = letters[s ^ low] | leaves[static_cast<std::size_t>(std::countr_zero(low))];
    }
    for (std::uint32_t s = 1; s <= all; ++s) {
        kept[s] = letters[s] & (output | letters[all & ~s]);
    }
    for (std::uint32_t s = 1; s <= all; ++s) {
        const std::uint32_t low = s & (~s + 1);
        if (s == low) {
            continue;
        }
        // Splits whose first part holds the lowest operand of s: each unordered split once.
        double best = std::numeric_limits<double>::infinity();
        const std::uint32_t rest = s ^ low;
        for (std::uint32_t sub = rest;; sub = (sub - 1) & rest) {
            const std::uint32_t a = sub | low, b = s ^ a;
            if (b != 0) {
                const double c = cost[a] + cost[b] + set_size(kept[a] | kept[b], extent);
                if (c < best) {
                    best = c;
                    split[s] = a;
                }
            }
            if (sub == 0) {
                break;
            }
        }
        cost[s] = best;
    }
    ContractionTree tree;
    tree.nodes.resize(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        tree.nodes[static_cast<std::size_t>(i)].kept = leaves[static_cast<std::size_t>(i)];
    }
    // Children before parents, the left subtree first.
    auto build = [&](auto& self, std::uint32_t s) -> int {
        if ((s & (s - 1)) == 0) {
            return std::countr_zero(s);
        }
        const int l = self(self, split[s]);
        const int r = self(self, s ^ split[s]);
        tree.nodes.push_back({l, r, kept[s]});
        return static_cast<int>(tree.nodes.size()) - 1;
    };
    build(build, all);
    return tree;
}

/**
 * A contraction tree chosen one contraction at a time: among the pairs of current terms that
 * share a letter (all pairs when none do), the one whose result removes the most elements
 * (size of the result minus the sizes of both factors), then the least work, then the first.
 */
ContractionTree plan_greedy(const std::vector<LetterSet>& leaves, LetterSet output,
                            const std::array<double, 52>& extent) {
    ContractionTree tree;
    std::vector<int> alive;
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        tree.nodes.push_back({-1, -1, leaves[i]});
        alive.push_back(static_cast<int>(i));
    }
    while (alive.size() > 1) {
        // The letters each current term shares with the others or the output.
        std::size_t best_i = 0, best_j = 1;
        bool best_shares = false;
        double best_gain = 0.0, best_work = 0.0;
        bool found = false;
        for (std::size_t i = 0; i < alive.size(); ++i) {
            for (std::size_t j = i + 1; j < alive.size(); ++j) {
                LetterSet others = output;
                for (std::size_t o = 0; o < alive.size(); ++o) {
                    if (o != i && o != j) {
                        others |= tree.nodes[static_cast<std::size_t>(alive[o])].kept;
                    }
                }
                const LetterSet a = tree.nodes[static_cast<std::size_t>(alive[i])].kept;
                const LetterSet b = tree.nodes[static_cast<std::size_t>(alive[j])].kept;
                const bool shares = (a & b) != 0;
                const double gain =
                    set_size((a | b) & others, extent) - set_size(a, extent) - set_size(b, extent);
                const double work = set_size(a | b, extent);
                const bool better = !found || (shares && !best_shares) ||
                                    (shares == best_shares &&
                                     (gain < best_gain || (gain == best_gain && work < best_work)));
                if (better) {
                    found = true;
                    best_i = i;
                    best_j = j;
                    best_shares = shares;
                    best_gain = gain;
                    best_work = work;
                }
            }
        }
        LetterSet others = output;
        for (std::size_t o = 0; o < alive.size(); ++o) {
            if (o != best_i && o != best_j) {
                others |= tree.nodes[static_cast<std::size_t>(alive[o])].kept;
            }
        }
        const int l = alive[best_i], r = alive[best_j];
        const LetterSet joined = (tree.nodes[static_cast<std::size_t>(l)].kept |
                                  tree.nodes[static_cast<std::size_t>(r)].kept) &
                                 others;
        tree.nodes.push_back({l, r, joined});
        alive.erase(alive.begin() + static_cast<std::ptrdiff_t>(best_j));
        alive[best_i] = static_cast<int>(tree.nodes.size()) - 1;
    }
    return tree;
}

/**
 * Operands without repeated letters. One is summed over the letters the output lacks; of several,
 * each is first summed over the letters only it holds and the output lacks, then the contraction
 * tree of least planned work is evaluated one pairwise contraction at a time (contract_pair), the
 * root into the output's letters.
 */
NDArray contract_terms(std::vector<Term> terms, const std::string& output,
                       const std::array<std::int64_t, 128>& extent, DType acc) {
    for (std::size_t t = 0; t < terms.size(); ++t) {
        // A reduction or a product of a narrower dtype would accumulate in that dtype; the cast
        // comes first.
        if (terms[t].array.dtype() != acc) {
            WarningFlags ignored;
            terms[t].array = cast(terms[t].array, acc, ignored);
        }
    }
    if (terms.size() == 1) {
        sum_out(terms[0], output);
        return in_order(terms[0], output);
    }
    if (terms.size() == 2) {
        // One order only: no plan to search.
        return in_order(
            contract_pair(std::move(terms[0]), std::move(terms[1]), output, extent, acc), output);
    }
    for (std::size_t t = 0; t < terms.size(); ++t) {
        std::string keep = output;
        for (std::size_t o = 0; o < terms.size(); ++o) {
            if (o != t) {
                keep += terms[o].letters;
            }
        }
        sum_out(terms[t], keep);
    }
    std::array<double, 52> sizes{};
    for (std::size_t c = 0; c < 128; ++c) {
        if (extent[c] >= 0) {
            sizes[static_cast<std::size_t>(std::countr_zero(letter_bit(static_cast<char>(c))))] =
                static_cast<double>(extent[c]);
        }
    }
    std::vector<LetterSet> leaves;
    for (const Term& t : terms) {
        leaves.push_back(letter_set(t.letters));
    }
    const LetterSet out_set = letter_set(output);
    const ContractionTree tree = static_cast<int>(terms.size()) <= kOptimalOperands
                                     ? plan_optimal(leaves, out_set, sizes)
                                     : plan_greedy(leaves, out_set, sizes);
    std::vector<Term> node_terms(tree.nodes.size());
    for (std::size_t t = 0; t < terms.size(); ++t) {
        node_terms[t] = std::move(terms[t]);
    }
    for (std::size_t i = terms.size(); i < tree.nodes.size(); ++i) {
        const auto& node = tree.nodes[i];
        Term& a = node_terms[static_cast<std::size_t>(node.left)];
        Term& b = node_terms[static_cast<std::size_t>(node.right)];
        // The root keeps the output's letters in their order; inner terms keep theirs in the
        // order of their factors.
        std::string keep;
        if (i + 1 == tree.nodes.size()) {
            keep = output;
        } else {
            for (char c : a.letters + b.letters) {
                if ((node.kept & letter_bit(c)) != 0 && keep.find(c) == std::string::npos) {
                    keep += c;
                }
            }
        }
        node_terms[i] = contract_pair(std::move(a), std::move(b), keep, extent, acc);
    }
    return in_order(node_terms.back(), output);
}

/** The position of the "..." of `term`, or npos without one; any other '.' is an error. */
std::size_t ellipsis_at(const std::string& term) {
    const std::size_t at = term.find("...");
    const auto dots = std::count(term.begin(), term.end(), '.');
    if (dots != 0 && (dots != 3 || at == std::string::npos)) {
        throw ValueError("einsum: '" + term +
                         "' holds a '.' outside an ellipsis; write '...' at most once per term");
    }
    return at;
}

/**
 * Replaces each "..." of the terms and the output by letters no subscript uses, one per
 * broadcast axis, and returns those letters. A term's "..." stands for the operand's axes that
 * its letters do not name; these axes are aligned at the right across operands and broadcast as
 * in element-wise operations: an axis of extent 1 against a longer one is dropped from its
 * operand (a view), so every remaining letter has one extent. The output's "..." takes every
 * broadcast axis; without "->" the output starts with them.
 */
std::string expand_ellipses(std::vector<Term>& terms, std::string& output, bool explicit_output) {
    std::vector<std::size_t> at(terms.size());
    std::vector<std::size_t> own(terms.size(), 0);
    std::size_t count = 0;
    for (std::size_t t = 0; t < terms.size(); ++t) {
        const std::string& term = terms[t].letters;
        at[t] = ellipsis_at(term);
        if (at[t] == std::string::npos) {
            continue;
        }
        const auto ndim = static_cast<std::size_t>(terms[t].array.ndim());
        if (ndim + 3 < term.size()) {
            throw ValueError("einsum: term '" + term + "' names more axes than an operand with " +
                             std::to_string(ndim) +
                             " dimensions has; write one letter per named axis");
        }
        own[t] = ndim + 3 - term.size();
        count = std::max(count, own[t]);
    }
    const std::size_t output_at = explicit_output ? ellipsis_at(output) : std::string::npos;
    if (explicit_output && output_at == std::string::npos && count > 0) {
        throw ValueError("einsum: the operands have axes under '...' but the output has no "
                         "'...'; write '...' in the output where they go");
    }
    // The broadcast extent of each axis: 1 unless an operand has another extent there.
    Shape extent(count, 1);
    for (std::size_t t = 0; t < terms.size(); ++t) {
        for (std::size_t j = 0; j < own[t]; ++j) {
            const std::int64_t e = terms[t].array.shape()[at[t] + j];
            std::int64_t& b = extent[count - own[t] + j];
            if (e != 1 && b != 1 && e != b) {
                throw ValueError("einsum: axes under '...' have extents " + std::to_string(b) +
                                 " and " + std::to_string(e) +
                                 " that do not broadcast; give them equal extents or extent 1");
            }
            b = e == 1 ? b : e;
        }
    }
    std::string letters;
    for (char c : std::string_view("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")) {
        if (letters.size() == count) {
            break;
        }
        bool used = output.find(c) != std::string::npos;
        for (const Term& t : terms) {
            used = used || t.letters.find(c) != std::string::npos;
        }
        if (!used) {
            letters += c;
        }
    }
    if (letters.size() < count) {
        throw ValueError("einsum: the axes under '...' need " + std::to_string(count) +
                         " letters that no subscript uses, but " + std::to_string(letters.size()) +
                         " are left; name some of these axes with letters");
    }
    for (std::size_t t = 0; t < terms.size(); ++t) {
        if (at[t] == std::string::npos) {
            continue;
        }
        Term& term = terms[t];
        const NDArray& a = term.array;
        std::string named;
        Shape shape, strides;
        for (std::size_t d = 0; d < static_cast<std::size_t>(a.ndim()); ++d) {
            if (d >= at[t] && d < at[t] + own[t]) {
                const std::size_t j = count - own[t] + (d - at[t]);
                if (a.shape()[d] == 1 && extent[j] != 1) {
                    continue;
                }
                named += letters[j];
            } else {
                named += term.letters[d < at[t] ? d : d - own[t] + 3];
            }
            shape.push_back(a.shape()[d]);
            strides.push_back(a.strides()[d]);
        }
        if (static_cast<int>(shape.size()) != a.ndim()) {
            term.array = a.with_geometry(a.offset(), shape, strides);
        }
        term.letters = std::move(named);
    }
    if (output_at != std::string::npos) {
        output.replace(output_at, 3, letters);
    }
    return letters;
}

} // namespace

NDArray einsum(const std::string& subscripts, const std::vector<NDArray>& operands) {
    std::string spec;
    for (char c : subscripts) {
        if (c != ' ') {
            spec += c;
        }
    }
    std::string inputs = spec, output;
    bool explicit_output = false;
    if (auto arrow = spec.find("->"); arrow != std::string::npos) {
        inputs = spec.substr(0, arrow);
        output = spec.substr(arrow + 2);
        explicit_output = true;
    }
    std::vector<Term> terms;
    std::size_t start = 0;
    while (true) {
        std::size_t comma = inputs.find(',', start);
        terms.push_back({inputs.substr(start, comma - start), {}});
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    if (terms.size() != operands.size()) {
        throw ValueError("einsum: " + std::to_string(terms.size()) + " subscript terms for " +
                         std::to_string(operands.size()) +
                         " operands; give one comma-separated term per operand");
    }
    for (std::size_t t = 0; t < terms.size(); ++t) {
        terms[t].array = operands[t];
    }
    std::string broadcast;
    if (spec.find('.') != std::string::npos) {
        broadcast = expand_ellipses(terms, output, explicit_output);
    }
    std::array<std::int64_t, 128> extent;
    extent.fill(-1);
    std::array<int, 128> occurrences{};
    for (std::size_t t = 0; t < terms.size(); ++t) {
        const std::string& term = terms[t].letters;
        const NDArray& op = terms[t].array;
        if (static_cast<int>(term.size()) != op.ndim()) {
            throw ValueError("einsum: term '" + term + "' does not match an operand with " +
                             std::to_string(op.ndim()) +
                             " dimensions; write one letter per axis of the operand");
        }
        for (std::size_t d = 0; d < term.size(); ++d) {
            char c = term[d];
            if (!std::isalpha(static_cast<unsigned char>(c))) {
                throw ValueError(
                    "einsum: subscripts must be letters; name each axis with a letter, "
                    "for example \"ij,jk->ik\"");
            }
            auto ci = static_cast<std::size_t>(c);
            std::int64_t e = op.shape()[d];
            if (extent[ci] >= 0 && extent[ci] != e) {
                throw ValueError(std::string("einsum: index '") + c + "' has extents " +
                                 std::to_string(extent[ci]) + " and " + std::to_string(e) +
                                 "; use one letter only for axes of equal extent");
            }
            extent[ci] = e;
            ++occurrences[ci];
        }
    }
    if (!explicit_output) {
        output = broadcast;
        for (std::size_t c = 0; c < 128; ++c) {
            if (occurrences[c] == 1 && broadcast.find(static_cast<char>(c)) == std::string::npos) {
                output += static_cast<char>(c);
            }
        }
    }
    for (std::size_t i = 0; i < output.size(); ++i) {
        char c = output[i];
        auto ci = static_cast<unsigned char>(c);
        if (ci >= 128 || extent[ci] < 0) {
            throw ValueError(std::string("einsum: output index '") + c +
                             "' is not an input index; every output index must appear in an "
                             "operand's term");
        }
        if (output.find(c, i + 1) != std::string::npos) {
            throw ValueError(std::string("einsum: output index '") + c +
                             "' appears twice; write each output index once");
        }
    }
    for (const NDArray& op : operands) {
        if (op.dtype() == DType::String) {
            throw TypeError("einsum: operands must be numeric, got a string array; strings do "
                            "not enter numerical functions");
        }
    }
    DType dtype = operands.front().dtype();
    for (const NDArray& op : operands) {
        auto joint = promote(dtype, op.dtype());
        if (!joint) {
            throw TypeError("einsum: strings and numbers cannot be multiplied; pass numeric "
                            "operands only");
        }
        dtype = *joint;
    }
    // Integer products accumulate in int64 and return int64, like sums and `@`.
    if (info(dtype).kind == 'b' || info(dtype).kind == 'i' || info(dtype).kind == 'u') {
        dtype = DType::Int64;
    }
    bool complex = info(dtype).kind == 'c';
    DType acc =
        complex ? DType::Complex128 : (info(dtype).kind == 'f' ? DType::Float64 : DType::Int64);
    for (Term& t : terms) {
        take_diagonals(t);
    }
    NDArray out = contract_terms(std::move(terms), output, extent, acc);
    if (acc == dtype) {
        return out;
    }
    WarningFlags ignored;
    return cast(out, dtype, ignored);
}

} // namespace pyst

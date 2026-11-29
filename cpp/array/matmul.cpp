// SPDX-License-Identifier: MIT
/**
 * @file
 * Matrix product kernels. Floating-point products of contiguous matrices call Accelerate's BLAS
 * outside pystat's parallel regions; integer products use an exact loop that wraps on overflow.
 */

#include "array/matmul.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <map>
#include <string>

#include <Accelerate/Accelerate.h>

#include <arm_neon.h>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "array/iterate.hpp"
#include "array/reduce.hpp"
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

template <class T>
constexpr bool kIsComplex =
    std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>>;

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
        if constexpr (kIsComplex<T>) {
            return W(a.real() * b.real() - a.imag() * b.imag(),
                     a.real() * b.imag() + a.imag() * b.real());
        } else {
            return static_cast<W>(a * b);
        }
    }
    static W fma(W a, W b, W c) {
        if constexpr (kIsComplex<T>) {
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

template <class T>
void gemm(std::int64_t m, std::int64_t n, std::int64_t k, const T* a, const T* b, T* c) {
    if (m == 0 || n == 0) {
        return;
    }
    if (k == 0) {
        // An empty sum; BLAS rejects the zero leading dimension.
        std::fill(c, c + m * n, T{});
        return;
    }
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0, a, k, b, n, 0.0, c, n);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0F, a, k, b, n, 0.0F, c,
                    n);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        std::complex<double> one(1.0, 0.0), zero(0.0, 0.0);
        cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, &one, a, k, b, n, &zero, c,
                    n);
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        std::complex<float> one(1.0F, 0.0F), zero(0.0F, 0.0F);
        cblas_cgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, &one, a, k, b, n, &zero, c,
                    n);
    } else {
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
        throw TypeError("__matmul__: not defined for these dtypes");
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
    // Integer products accumulate in int64 like sums (conventions section 7, Bounds).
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
 * One or two operands without repeated letters in a term: letters of one operand only that the
 * output lacks are summed first (a reduction), then the rest is a batch of matrix products over
 * (batch letters, left letters, contracted letters) by (batch, contracted, right). The plan
 * depends on the subscripts and the shapes only.
 */
NDArray contract_terms(std::vector<Term> terms, const std::string& output,
                       const std::array<std::int64_t, 128>& extent, DType acc) {
    for (Term& t : terms) {
        // A reduction or a product of a narrower dtype would accumulate in that dtype; the cast
        // comes first.
        if (t.array.dtype() != acc) {
            WarningFlags ignored;
            t.array = cast(t.array, acc, ignored);
        }
    }
    if (terms.size() == 1) {
        Term& t = terms[0];
        sum_out(t, output);
        return in_order(t, output);
    }
    sum_out(terms[0], output + terms[1].letters);
    sum_out(terms[1], output + terms[0].letters);
    const std::string& la = terms[0].letters;
    const std::string& lb = terms[1].letters;
    std::string batch, left, right, contracted;
    for (char c : output) {
        bool in_a = la.find(c) != std::string::npos, in_b = lb.find(c) != std::string::npos;
        (in_a && in_b ? batch : in_a ? left : right) += c;
    }
    for (char c : la) {
        if (output.find(c) == std::string::npos) {
            contracted += c;
        }
    }
    const std::int64_t batches = product_of(extents(batch, extent));
    const std::int64_t m = product_of(extents(left, extent));
    const std::int64_t n = product_of(extents(right, extent));
    const std::int64_t k = product_of(extents(contracted, extent));
    NDArray a = row_major(arranged(terms[0], batch + left + contracted), acc);
    NDArray b = row_major(arranged(terms[1], batch + contracted + right), acc);
    const std::string raw = batch + left + right;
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
    return in_order(Term{raw, out}, output);
}

/**
 * Any contraction: each output element sums its products of m operands, one product at a time,
 * walking the summed indices as an odometer.
 */
NDArray contract_general(const std::vector<Term>& terms, const std::string& output,
                         const std::string& summed, const std::array<std::int64_t, 128>& extent,
                         DType acc) {
    std::vector<NDArray> ops;
    for (const Term& t : terms) {
        ops.push_back(row_major(t.array, acc));
    }
    Shape out_shape = extents(output, extent);
    const std::string loop = output + summed;
    const std::size_t nl = loop.size(), no = output.size(), nt = ops.size();
    std::vector<std::int64_t> loop_extent(nl);
    for (std::size_t d = 0; d < nl; ++d) {
        loop_extent[d] = extent[static_cast<std::size_t>(loop[d])];
    }
    // Element strides of every operand along each loop index (zero where the index is absent).
    std::vector<std::int64_t> step(nt * nl, 0);
    for (std::size_t t = 0; t < nt; ++t) {
        for (std::size_t d = 0; d < terms[t].letters.size(); ++d) {
            std::size_t position = loop.find(terms[t].letters[d]);
            step[t * nl + position] += ops[t].strides()[d] / ops[t].itemsize();
        }
    }
    const std::int64_t outputs = shape_size(out_shape, "einsum");
    std::int64_t inner = 1;
    for (std::size_t d = no; d < nl; ++d) {
        inner *= loop_extent[d];
    }
    NDArray out = NDArray::allocate(acc, out_shape);
    auto run = [&]<class T>() {
        using A = Arith<T>;
        using W = typename A::W;
        T* o = reinterpret_cast<T*>(out.data());
        const auto work = std::max<std::int64_t>(1, inner * static_cast<std::int64_t>(nt));
        const std::int64_t per_block = std::max<std::int64_t>(1, kBlockWork / work);
        const std::int64_t blocks = (outputs + per_block - 1) / per_block;
        auto body = [&](std::int64_t block) {
            std::vector<std::int64_t> coord(nl, 0), offset(nt, 0);
            const std::int64_t first = block * per_block;
            const std::int64_t last = std::min(outputs, first + per_block);
            for (std::int64_t index = first; index < last; ++index) {
                std::int64_t rest = index;
                for (std::size_t d = no; d-- > 0;) {
                    coord[d] = rest % loop_extent[d];
                    rest /= loop_extent[d];
                }
                for (std::size_t t = 0; t < nt; ++t) {
                    offset[t] = 0;
                    for (std::size_t d = 0; d < no; ++d) {
                        offset[t] += coord[d] * step[t * nl + d];
                    }
                }
                for (std::size_t d = no; d < nl; ++d) {
                    coord[d] = 0;
                }
                W total{};
                for (std::int64_t s = 0; s < inner; ++s) {
                    W product = A::load(reinterpret_cast<const T*>(ops[0].data())[offset[0]]);
                    for (std::size_t t = 1; t < nt; ++t) {
                        product = A::multiply(
                            product, A::load(reinterpret_cast<const T*>(ops[t].data())[offset[t]]));
                    }
                    total = A::add(total, product);
                    // Advance the odometer of the summed indices, the last fastest.
                    for (std::size_t d = nl; d-- > no;) {
                        for (std::size_t t = 0; t < nt; ++t) {
                            offset[t] += step[t * nl + d];
                        }
                        if (++coord[d] < loop_extent[d]) {
                            break;
                        }
                        for (std::size_t t = 0; t < nt; ++t) {
                            offset[t] -= step[t * nl + d] * loop_extent[d];
                        }
                        coord[d] = 0;
                    }
                }
                o[index] = A::store(total);
            }
        };
        if (outputs * work < kSerialWork || blocks == 1) {
            for (std::int64_t block = 0; block < blocks; ++block) {
                body(block);
            }
        } else {
            parallel_for(blocks, body);
        }
    };
    if (acc == DType::Complex128) {
        run.template operator()<std::complex<double>>();
    } else if (acc == DType::Float64) {
        run.template operator()<double>();
    } else {
        run.template operator()<std::int64_t>();
    }
    return out;
}

} // namespace

NDArray einsum(const std::string& subscripts, const std::vector<NDArray>& operands) {
    std::string spec;
    for (char c : subscripts) {
        if (c != ' ') {
            spec += c;
        }
    }
    if (spec.find("...") != std::string::npos) {
        // TODO: ellipsis subscripts follow with the einsum contraction planner.
        throw ValueError("einsum: '...' is not available yet; name every axis");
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
    std::array<std::int64_t, 128> extent;
    extent.fill(-1);
    std::array<int, 128> occurrences{};
    bool repeated = false;
    for (std::size_t t = 0; t < terms.size(); ++t) {
        const std::string& term = terms[t].letters;
        terms[t].array = operands[t];
        if (static_cast<int>(term.size()) != operands[t].ndim()) {
            throw ValueError("einsum: term '" + term + "' does not match an operand with " +
                             std::to_string(operands[t].ndim()) +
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
            std::int64_t e = operands[t].shape()[d];
            if (extent[ci] >= 0 && extent[ci] != e) {
                throw ValueError(std::string("einsum: index '") + c + "' has extents " +
                                 std::to_string(extent[ci]) + " and " + std::to_string(e) +
                                 "; use one letter only for axes of equal extent");
            }
            extent[ci] = e;
            ++occurrences[ci];
            repeated = repeated || term.find(c, d + 1) != std::string::npos;
        }
    }
    if (!explicit_output) {
        for (std::size_t c = 0; c < 128; ++c) {
            if (occurrences[c] == 1) {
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
    std::string summed;
    for (std::size_t c = 0; c < 128; ++c) {
        if (extent[c] >= 0 && output.find(static_cast<char>(c)) == std::string::npos) {
            summed += static_cast<char>(c);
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
    NDArray out = !repeated && terms.size() <= 2
                      ? contract_terms(std::move(terms), output, extent, acc)
                      : contract_general(terms, output, summed, extent, acc);
    if (acc == dtype) {
        return out;
    }
    WarningFlags ignored;
    return cast(out, dtype, ignored);
}

} // namespace pyst

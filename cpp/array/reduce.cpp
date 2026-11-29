// SPDX-License-Identifier: MIT
/**
 * @file
 * Reductions, scans and softmax: argument checks, result types and the sum-like, extreme-value
 * and logical reductions. Var, Std and LogSumExp are in reduce_moments.cpp; the evaluation order
 * is described in reduce_engine.hpp.
 */

#include "array/reduce.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <string_view>
#include <type_traits>
#include <utility>

#include <arm_neon.h>

#include "array/cast.hpp"
#include "array/iterate.hpp"
#include "array/reduce_engine.hpp"
#include "array/string_heap.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst {

namespace {

using namespace reduce_detail;

template <class F>
decltype(auto) visit(DType d, F&& f) {
    switch (d) {
    case DType::Bool:
        return f.template operator()<bool>();
    case DType::UInt8:
        return f.template operator()<std::uint8_t>();
    case DType::Int32:
        return f.template operator()<std::int32_t>();
    case DType::Int64:
        return f.template operator()<std::int64_t>();
    case DType::Float32:
        return f.template operator()<float>();
    case DType::Float64:
        return f.template operator()<double>();
    case DType::Complex64:
        return f.template operator()<std::complex<float>>();
    case DType::Complex128:
    case DType::String:
        break;
    }
    return f.template operator()<std::complex<double>>();
}

/** Accumulator of sums and products: int64 for integers, double precision for floating types. */
template <class T>
struct Acc {
    using type =
        std::conditional_t<is_complex_v<T>, std::complex<double>,
                           std::conditional_t<std::is_floating_point_v<T>, double, std::int64_t>>;
};
template <class T>
using acc_t = typename Acc<T>::type;

/** x arranged as a contiguous (rows, cols) array: kept axes outside, reduced axes inside. */
struct Arranged {
    NDArray data;
    std::int64_t rows = 1;
    std::int64_t cols = 1;
    Shape kept;
};

/** A contiguous copy with the reduced axes innermost, for string reductions and scans only. */
Arranged arrange(const NDArray& x, const std::vector<int>& axes) {
    SmallVector<bool, kInlineDims> reduced(static_cast<std::size_t>(x.ndim()), axes.empty());
    for (int a : axes) {
        reduced[static_cast<std::size_t>(a)] = true;
    }
    std::vector<int> order;
    Arranged r;
    for (int d = 0; d < x.ndim(); ++d) {
        if (!reduced[static_cast<std::size_t>(d)]) {
            order.push_back(d);
            r.kept.push_back(x.shape()[static_cast<std::size_t>(d)]);
            r.rows *= x.shape()[static_cast<std::size_t>(d)];
        }
    }
    for (int d = 0; d < x.ndim(); ++d) {
        if (reduced[static_cast<std::size_t>(d)]) {
            order.push_back(d);
            r.cols *= x.shape()[static_cast<std::size_t>(d)];
        }
    }
    NDArray view = x.transposed(order);
    r.data = view.c_contiguous() ? view : view.copy();
    return r;
}

Shape result_shape(const NDArray& x, const std::vector<int>& axes, bool keepdims,
                   const Shape& kept) {
    if (!keepdims) {
        return kept;
    }
    Shape s = x.shape();
    for (std::size_t d = 0; d < s.size(); ++d) {
        if (axes.empty() ||
            std::find(axes.begin(), axes.end(), static_cast<int>(d)) != axes.end()) {
            s[d] = 1;
        }
    }
    return s;
}

template <class T>
void store(char* base, std::int64_t index, T v) {
    std::memcpy(base + index * static_cast<std::int64_t>(sizeof(T)), &v, sizeof(T));
}

DType sum_dtype(DType d) {
    switch (d) {
    case DType::Bool:
    case DType::UInt8:
    case DType::Int32:
    case DType::Int64:
        return DType::Int64;
    default:
        return d;
    }
}

DType mean_dtype(DType d) {
    switch (d) {
    case DType::Bool:
    case DType::UInt8:
    case DType::Int32:
    case DType::Int64:
        return DType::Float64;
    default:
        return d;
    }
}

DType real_dtype(DType d) {
    if (d == DType::Complex64) {
        return DType::Float32;
    }
    if (d == DType::Complex128) {
        return DType::Float64;
    }
    return d;
}

NDArray prepare(const Shape& shape, DType dtype, const NDArray* out, const std::string& name) {
    if (out == nullptr) {
        return NDArray::allocate(dtype, shape);
    }
    if (out->shape() != shape || out->dtype() != dtype) {
        throw ValueError(name + ": out must have the result's shape and dtype " +
                         std::string(info(dtype).name) +
                         "; pass an array of exactly that shape and dtype, or out=None");
    }
    if (!out->writeable()) {
        throw ValueError(name + ": out is read-only; pass a writeable array");
    }
    return *out;
}

/** Write a contiguous result into a possibly strided `out`. */
NDArray deliver(const NDArray& contiguous, NDArray target) {
    if (target.buffer() != contiguous.buffer()) {
        copy_into(contiguous, target);
    }
    return target;
}

template <class T>
bool any_nan(const Arranged& a) {
    if constexpr (std::is_floating_point_v<T> || is_complex_v<T>) {
        const T* p = reinterpret_cast<const T*>(a.data.data());
        std::int64_t n = a.rows * a.cols;
        for (std::int64_t i = 0; i < n; ++i) {
            if (is_nan(p[i])) {
                return true;
            }
        }
    }
    return false;
}

/** True when some element of x is nan; a parallel strided scan. */
template <class T>
bool has_nan(const NDArray& x) {
    if constexpr (std::is_floating_point_v<T> || is_complex_v<T>) {
        std::atomic<bool> found{false};
        strided_loop<1>(x.shape(), {x.data()}, {x.strides()},
                        [&](std::int64_t, const std::array<char*, 1>& p,
                            const std::array<std::int64_t, 1>& s, std::int64_t n) {
                            if (found.load(std::memory_order_relaxed)) {
                                return;
                            }
                            bool f = with_loader<T>(p[0], s[0], [&](auto at) {
                                bool any = false;
                                for (std::int64_t i = 0; i < n; ++i) {
                                    any = any || is_nan(at(i));
                                }
                                return any;
                            });
                            if (f) {
                                found = true;
                            }
                        });
        return found;
    } else {
        (void)x;
        return false;
    }
}

/** Byte range [lo, hi) covered by the elements of a. */
std::pair<const char*, const char*> byte_range(const NDArray& a) {
    const char* lo = a.data();
    const char* hi = a.data() + a.itemsize();
    for (std::size_t d = 0; d < a.shape().size(); ++d) {
        if (a.shape()[d] == 0) {
            return {a.data(), a.data()};
        }
        std::int64_t span = a.strides()[d] * (a.shape()[d] - 1);
        (span < 0 ? lo : hi) += span;
    }
    return {lo, hi};
}

/** True when the elements of a and b may share bytes. */
bool may_overlap(const NDArray& a, const NDArray& b) {
    auto [alo, ahi] = byte_range(a);
    auto [blo, bhi] = byte_range(b);
    return alo != ahi && blo != bhi && alo < bhi && blo < ahi;
}

// Policies of the sum-like reductions (reduce_engine.hpp describes the interface).

/** Sum or product of T in accumulator A; nan contributes the identity under omit. */
template <class T, class A, bool Omit, bool Product>
struct SumPolicy {
    using P = A;
    static constexpr int kOperands = 1;
    static constexpr bool kTree = true;

    P identity() const {
        if constexpr (Product) {
            return A{1};
        } else {
            return A{};
        }
    }
    P combine(const P& a, const P& b) const {
        if constexpr (Product) {
            return wrap_mul(a, b);
        } else {
            return wrap_add(a, b);
        }
    }
    P leaf(T v) const {
        if constexpr (Omit) {
            if (is_nan(v)) {
                return identity();
            }
        }
        return static_cast<A>(v);
    }
    P line(const Ptrs<1>& p, const Steps<1>& s, std::int64_t, std::int64_t n) const {
        return with_loader<T>(p[0], s[0], [&](auto at) {
            return pairwise<P>(
                0, n, identity(), [&](std::int64_t i) { return leaf(at(i)); },
                [this](const P& a, const P& b) { return combine(a, b); });
        });
    }
    void row(const Ptrs<1>& p, const Steps<1>& s, std::int64_t, std::int64_t nl, P* dst,
             bool init) const {
        if (s[0] == static_cast<std::int64_t>(sizeof(T))) {
            // Adjacent lanes: restrict-qualified pointers let the loop vectorize without
            // overlap checks.
            const T* __restrict q = reinterpret_cast<const T*>(p[0]);
            P* __restrict d = dst;
            if (init) {
                for (std::int64_t l = 0; l < nl; ++l) {
                    d[l] = leaf(q[l]);
                }
            } else {
                for (std::int64_t l = 0; l < nl; ++l) {
                    d[l] = combine(d[l], leaf(q[l]));
                }
            }
            return;
        }
        Strided<T> at{p[0], s[0]};
        for (std::int64_t l = 0; l < nl; ++l) {
            dst[l] = init ? leaf(at(l)) : combine(dst[l], leaf(at(l)));
        }
    }
};

/** A sum and the number of values that entered it (nan="omit"). */
template <class A>
struct SumCount {
    A sum{};
    std::int64_t count = 0;
};

template <class T, class A>
struct OmitSumPolicy {
    using P = SumCount<A>;
    static constexpr int kOperands = 1;
    static constexpr bool kTree = true;

    P identity() const { return P{}; }
    P combine(const P& a, const P& b) const { return P{a.sum + b.sum, a.count + b.count}; }
    P leaf(T v) const { return is_nan(v) ? P{} : P{static_cast<A>(v), 1}; }
    P line(const Ptrs<1>& p, const Steps<1>& s, std::int64_t, std::int64_t n) const {
        return with_loader<T>(p[0], s[0], [&](auto at) {
            return pairwise<P>(
                0, n, identity(), [&](std::int64_t i) { return leaf(at(i)); },
                [this](const P& a, const P& b) { return combine(a, b); });
        });
    }
    void row(const Ptrs<1>& p, const Steps<1>& s, std::int64_t, std::int64_t nl, P* dst,
             bool init) const {
        with_loader<T>(p[0], s[0], [&](auto at) {
            for (std::int64_t l = 0; l < nl; ++l) {
                dst[l] = init ? leaf(at(l)) : combine(dst[l], leaf(at(l)));
            }
            return 0;
        });
    }
};

/** A weighted sum, the sum of the weights and the number of values that entered them. */
template <class W>
struct WeightedSum {
    W sum{};
    double weight = 0;
    std::int64_t count = 0;
};

/** sum(w * x), sum(w) over x and float64 weights broadcast to x. */
template <class T, class W, bool Omit>
struct WeightedSumPolicy {
    using P = WeightedSum<W>;
    static constexpr int kOperands = 2;
    static constexpr bool kTree = true;

    P identity() const { return P{}; }
    P combine(const P& a, const P& b) const {
        return P{a.sum + b.sum, a.weight + b.weight, a.count + b.count};
    }
    P leaf(T v, double w) const {
        if constexpr (Omit) {
            if (is_nan(v)) {
                return P{};
            }
        }
        return P{static_cast<W>(v) * w, w, 1};
    }
    P line(const Ptrs<2>& p, const Steps<2>& s, std::int64_t, std::int64_t n) const {
        return with_loader<T>(p[0], s[0], [&](auto at) {
            return with_loader<double>(p[1], s[1], [&](auto wt) {
                return pairwise<P>(
                    0, n, identity(), [&](std::int64_t i) { return leaf(at(i), wt(i)); },
                    [this](const P& a, const P& b) { return combine(a, b); });
            });
        });
    }
    void row(const Ptrs<2>& p, const Steps<2>& s, std::int64_t, std::int64_t nl, P* dst,
             bool init) const {
        with_loader<T>(p[0], s[0], [&](auto at) {
            return with_loader<double>(p[1], s[1], [&](auto wt) {
                for (std::int64_t l = 0; l < nl; ++l) {
                    P v = leaf(at(l), wt(l));
                    dst[l] = init ? v : combine(dst[l], v);
                }
                return 0;
            });
        });
    }
};

/** The best value so far and its flat index; index -1 when no value entered yet. */
template <class T>
struct Best {
    T value{};
    std::int64_t index = -1;
};

/** The largest (Max) or smallest of n >= 16 contiguous values; nan when one is nan. */
template <bool Max, class T>
T simd_extreme(const T* q, std::int64_t n) {
    // Eight accumulators hide the latency of the NEON maximum; vmaxq and vminq return nan when
    // either operand is nan.
    if constexpr (std::is_same_v<T, double>) {
        float64x2_t a[4];
        for (int k = 0; k < 4; ++k) {
            a[k] = vld1q_f64(q + 2 * k);
        }
        std::int64_t i = 8;
        for (; i + 8 <= n; i += 8) {
            for (int k = 0; k < 4; ++k) {
                float64x2_t v = vld1q_f64(q + i + 2 * k);
                a[k] = Max ? vmaxq_f64(a[k], v) : vminq_f64(a[k], v);
            }
        }
        float64x2_t m = Max ? vmaxq_f64(vmaxq_f64(a[0], a[1]), vmaxq_f64(a[2], a[3]))
                            : vminq_f64(vminq_f64(a[0], a[1]), vminq_f64(a[2], a[3]));
        double r = Max ? vmaxvq_f64(m) : vminvq_f64(m);
        for (; i < n; ++i) {
            r = (Max ? q[i] > r : q[i] < r) || std::isnan(q[i]) ? q[i] : r;
        }
        return r;
    } else {
        float32x4_t a[4];
        for (int k = 0; k < 4; ++k) {
            a[k] = vld1q_f32(q + 4 * k);
        }
        std::int64_t i = 16;
        for (; i + 16 <= n; i += 16) {
            for (int k = 0; k < 4; ++k) {
                float32x4_t v = vld1q_f32(q + i + 4 * k);
                a[k] = Max ? vmaxq_f32(a[k], v) : vminq_f32(a[k], v);
            }
        }
        float32x4_t m = Max ? vmaxq_f32(vmaxq_f32(a[0], a[1]), vmaxq_f32(a[2], a[3]))
                            : vminq_f32(vminq_f32(a[0], a[1]), vminq_f32(a[2], a[3]));
        float r = Max ? vmaxvq_f32(m) : vminvq_f32(m);
        for (; i < n; ++i) {
            r = (Max ? q[i] > r : q[i] < r) || std::isnan(q[i]) ? q[i] : r;
        }
        return r;
    }
}

/** The index of the first of the n contiguous values equal to r, which one of them is. */
template <class T>
std::int64_t first_equal(const T* q, std::int64_t n, T r) {
    std::int64_t i = 0;
    if constexpr (std::is_same_v<T, double>) {
        const float64x2_t v = vdupq_n_f64(r);
        for (; i + 8 <= n; i += 8) {
            const uint64x2_t m = vorrq_u64(
                vorrq_u64(vceqq_f64(vld1q_f64(q + i), v), vceqq_f64(vld1q_f64(q + i + 2), v)),
                vorrq_u64(vceqq_f64(vld1q_f64(q + i + 4), v), vceqq_f64(vld1q_f64(q + i + 6), v)));
            if (vmaxvq_u32(vreinterpretq_u32_u64(m)) != 0) {
                break;
            }
        }
    } else {
        const float32x4_t v = vdupq_n_f32(r);
        for (; i + 16 <= n; i += 16) {
            const uint32x4_t m = vorrq_u32(
                vorrq_u32(vceqq_f32(vld1q_f32(q + i), v), vceqq_f32(vld1q_f32(q + i + 4), v)),
                vorrq_u32(vceqq_f32(vld1q_f32(q + i + 8), v), vceqq_f32(vld1q_f32(q + i + 12), v)));
            if (vmaxvq_u32(m) != 0) {
                break;
            }
        }
    }
    while (q[i] != r) {
        ++i;
    }
    return i;
}

/**
 * min, max, argmin and argmax: the first best value in index order; under propagate the first
 * nan. combine() is order-free (ties go to the smaller index), so every evaluation order of a
 * line gives the same result.
 */
template <class T, bool Max, bool Omit>
struct ExtremePolicy {
    using P = Best<T>;
    static constexpr int kOperands = 1;
    static constexpr bool kTree = false;

    static bool better(T x, T y) {
        if constexpr (is_complex_v<T>) {
            // Ordered by real part, then imaginary part.
            if constexpr (Max) {
                return x.real() > y.real() || (x.real() == y.real() && x.imag() > y.imag());
            } else {
                return x.real() < y.real() || (x.real() == y.real() && x.imag() < y.imag());
            }
        } else if constexpr (Max) {
            return x > y;
        } else {
            return x < y;
        }
    }
    P identity() const { return P{}; }
    P combine(const P& a, const P& b) const {
        if (a.index < 0) {
            return b;
        }
        if (b.index < 0) {
            return a;
        }
        bool an = is_nan(a.value), bn = is_nan(b.value);
        if (an || bn) {
            if (an && bn) {
                return a.index < b.index ? a : b;
            }
            return an ? a : b;
        }
        if (better(a.value, b.value)) {
            return a;
        }
        if (better(b.value, a.value)) {
            return b;
        }
        return a.index < b.index ? a : b;
    }
    P lift(const P& v, std::int64_t i, std::int64_t inner) const {
        return v.index < 0 ? v : P{v.value, i * inner + v.index};
    }
    // Rows and lines arrive in increasing index order, so a strictly better value (or, under
    // propagate, the first nan) is the only one that replaces the best so far.
    static void update(P& best, T v, std::int64_t i) {
        bool replace;
        if constexpr (Omit) {
            replace = !is_nan(v) && (best.index < 0 || better(v, best.value));
        } else {
            replace = !is_nan(best.value) && (is_nan(v) || better(v, best.value));
        }
        // Selects rather than a branch, so that the loop over lanes vectorizes.
        best.value = replace ? v : best.value;
        best.index = replace ? i : best.index;
    }
    P line(const Ptrs<1>& p, const Steps<1>& s, std::int64_t lo, std::int64_t n) const {
        if constexpr (!Omit && (std::is_same_v<T, double> || std::is_same_v<T, float>)) {
            if (s[0] == static_cast<std::int64_t>(sizeof(T)) && n >= 64) {
                // Two vectorized passes over contiguous values: the extreme r in any order, then
                // the first element equal to it. Without nan, that element is the first best one,
                // since the values equal to r are exactly those neither better nor worse than it
                // (zeros of both signs included). A nan r leaves the line to the fold, which
                // finds the first nan.
                const T* q = reinterpret_cast<const T*>(p[0]);
                const T r = simd_extreme<Max>(q, n);
                if (!is_nan(r)) {
                    const std::int64_t i = first_equal(q, n, r);
                    return P{q[i], lo + i};
                }
            }
        }
        return with_loader<T>(p[0], s[0], [&](auto at) {
            P best;
            std::int64_t i = 0;
            if constexpr (!Omit) {
                best = P{at(0), lo};
                i = 1;
            }
            for (; i < n; ++i) {
                T v = at(i);
                if constexpr (!Omit) {
                    if (is_nan(v)) {
                        return P{v, lo + i};
                    }
                }
                update(best, v, lo + i);
                if constexpr (!Omit) {
                    if (is_nan(best.value)) {
                        return best;
                    }
                }
            }
            return best;
        });
    }
    void row(const Ptrs<1>& p, const Steps<1>& s, std::int64_t i, std::int64_t nl, P* dst,
             bool init) const {
        with_loader<T>(p[0], s[0], [&](auto at) {
            if (init) {
                for (std::int64_t l = 0; l < nl; ++l) {
                    T v = at(l);
                    dst[l] = Omit && is_nan(v) ? P{} : P{v, i};
                }
            } else {
                for (std::int64_t l = 0; l < nl; ++l) {
                    update(dst[l], at(l), i);
                }
            }
            return 0;
        });
    }
};

/**
 * min and max without nan="omit": the value alone. Folds run in index order, so a value replaces
 * the best so far only when strictly better (or the first nan), which keeps the first of equal
 * values, as the index-tracking policy does.
 */
template <class T, bool Max>
struct ValuePolicy {
    using P = T;
    static constexpr int kOperands = 1;
    static constexpr bool kTree = false;

    static bool replaces(T best, T v) {
        return !is_nan(best) && (is_nan(v) || ExtremePolicy<T, Max, false>::better(v, best));
    }
    P identity() const { return T{}; }
    P combine(const P& a, const P& b) const { return replaces(a, b) ? b : a; }
    P line(const Ptrs<1>& p, const Steps<1>& s, std::int64_t, std::int64_t n) const {
        if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
            if (s[0] == static_cast<std::int64_t>(sizeof(T)) && n >= 64) {
                // The extreme of contiguous values with NEON in any order. It is the result
                // unless it is nan or zero: nan must be the first nan, and of zeros of either
                // sign the first one, which only the fold in index order finds.
                const T r = simd_extreme<Max>(reinterpret_cast<const T*>(p[0]), n);
                if (!is_nan(r) && r != T{0}) {
                    return r;
                }
            }
        }
        return with_loader<T>(p[0], s[0], [&](auto at) {
            T best = at(0);
            for (std::int64_t i = 1; i < n && !is_nan(best); ++i) {
                T v = at(i);
                best = replaces(best, v) ? v : best;
            }
            return best;
        });
    }
    void row(const Ptrs<1>& p, const Steps<1>& s, std::int64_t, std::int64_t nl, P* dst,
             bool init) const {
        if (s[0] == static_cast<std::int64_t>(sizeof(T))) {
            const T* __restrict q = reinterpret_cast<const T*>(p[0]);
            P* __restrict d = dst;
            if (init) {
                std::memcpy(d, q, static_cast<std::size_t>(nl) * sizeof(T));
                return;
            }
            std::int64_t l = 0;
            if constexpr (std::is_same_v<T, double>) {
                // The same select per lane with NEON masks: v replaces b when b is not nan and v
                // is nan or strictly better.
                for (; l + 2 <= nl; l += 2) {
                    const float64x2_t v = vld1q_f64(q + l), b = vld1q_f64(d + l);
                    const uint64x2_t better = Max ? vcgtq_f64(v, b) : vcltq_f64(v, b);
                    const uint64x2_t take =
                        vandq_u64(vceqq_f64(b, b), vornq_u64(better, vceqq_f64(v, v)));
                    vst1q_f64(d + l, vbslq_f64(take, v, b));
                }
            } else if constexpr (std::is_same_v<T, float>) {
                for (; l + 4 <= nl; l += 4) {
                    const float32x4_t v = vld1q_f32(q + l), b = vld1q_f32(d + l);
                    const uint32x4_t better = Max ? vcgtq_f32(v, b) : vcltq_f32(v, b);
                    const uint32x4_t take =
                        vandq_u32(vceqq_f32(b, b), vornq_u32(better, vceqq_f32(v, v)));
                    vst1q_f32(d + l, vbslq_f32(take, v, b));
                }
            }
            for (; l < nl; ++l) {
                T v = q[l];
                T b = d[l];
                d[l] = replaces(b, v) ? v : b;
            }
            return;
        }
        Strided<T> at{p[0], s[0]};
        for (std::int64_t l = 0; l < nl; ++l) {
            T v = at(l);
            dst[l] = init || replaces(dst[l], v) ? v : dst[l];
        }
    }
};

/** any (Any) or all: whether some or every element is nonzero. */
template <class T, bool Any>
struct LogicalPolicy {
    using P = std::uint8_t;
    static constexpr int kOperands = 1;
    static constexpr bool kTree = false;

    P identity() const { return Any ? 0 : 1; }
    P combine(const P& a, const P& b) const { return static_cast<P>(Any ? (a | b) : (a & b)); }
    P line(const Ptrs<1>& p, const Steps<1>& s, std::int64_t, std::int64_t n) const {
        return with_loader<T>(p[0], s[0], [&](auto at) -> P {
            for (std::int64_t i = 0; i < n; ++i) {
                if ((at(i) != T{}) == Any) {
                    return Any ? 1 : 0;
                }
            }
            return Any ? 0 : 1;
        });
    }
    void row(const Ptrs<1>& p, const Steps<1>& s, std::int64_t, std::int64_t nl, P* dst,
             bool init) const {
        with_loader<T>(p[0], s[0], [&](auto at) {
            for (std::int64_t l = 0; l < nl; ++l) {
                auto v = static_cast<P>(at(l) != T{});
                dst[l] = init ? v : combine(dst[l], v);
            }
            return 0;
        });
    }
};

/** Run `policy` over the job's input and call finish(index, partial) for every result. */
template <class Policy, class Finish>
void run(const Job& job, const Policy& policy, const Finish& finish) {
    reduce_axes(job.x, job.axes, policy, finish);
}

/** The same with the job's weights as the second operand. */
template <class Policy, class Finish>
void run_weighted(const Job& job, const Policy& policy, const Finish& finish) {
    Source<2> s;
    s.shape = job.x.shape;
    s.base = {job.x.base[0], job.weights};
    s.strides = {job.x.strides[0], job.weight_strides};
    reduce_axes(s, job.axes, policy, finish);
}

template <class T>
void reduce_sum_like(Reduce op, const Job& job, Outcome& outcome) {
    using A = acc_t<T>;
    const Target& out = job.target;
    auto store_sum = [&out](std::int64_t i, A v) {
        if constexpr (is_complex_v<T> || std::is_floating_point_v<T>) {
            out.put(i, static_cast<T>(v));
        } else {
            out.put(i, static_cast<std::int64_t>(v));
        }
    };
    auto flag_nan = [&outcome](bool nan) {
        if (nan) {
            outcome.maybe_nan.store(true, std::memory_order_relaxed);
        }
    };
    if (op == Reduce::Sum || op == Reduce::Prod) {
        auto go = [&]<bool Omit, bool Product>() {
            run(job, SumPolicy<T, A, Omit, Product>{}, [&](std::int64_t i, const A& v) {
                flag_nan(is_nan(v));
                store_sum(i, v);
            });
        };
        if (op == Reduce::Sum) {
            job.omit ? go.template operator()<true, false>()
                     : go.template operator()<false, false>();
        } else {
            job.omit ? go.template operator()<true, true>() : go.template operator()<false, true>();
        }
        return;
    }
    // Mean.
    auto store_mean = [&out](std::int64_t i, auto m) {
        if constexpr (is_complex_v<T>) {
            out.put(i, static_cast<T>(m));
        } else if constexpr (std::is_same_v<T, float>) {
            out.put(i, static_cast<float>(m));
        } else {
            out.put(i, static_cast<double>(m));
        }
    };
    if (job.weights != nullptr) {
        using W = std::conditional_t<is_complex_v<T>, std::complex<double>, double>;
        auto go = [&]<bool Omit>() {
            run_weighted(job, WeightedSumPolicy<T, W, Omit>{},
                         [&](std::int64_t i, const WeightedSum<W>& p) {
                             if (p.count == 0) {
                                 outcome.omitted_all = true;
                             }
                             W m = p.sum / p.weight;
                             flag_nan(is_nan(m));
                             store_mean(i, m);
                         });
        };
        job.omit ? go.template operator()<true>() : go.template operator()<false>();
        return;
    }
    // The mean of integers sums in float64 (2^62 + 2^62 does not wrap).
    using M = std::conditional_t<std::is_integral_v<T>, double, A>;
    auto divide = [](M total, double n) {
        if constexpr (is_complex_v<T>) {
            return std::complex<double>(total) / n;
        } else {
            return static_cast<double>(total) / n;
        }
    };
    if (job.omit) {
        run(job, OmitSumPolicy<T, M>{}, [&](std::int64_t i, const SumCount<M>& p) {
            if (p.count == 0) {
                outcome.omitted_all = true;
            }
            store_mean(i, divide(p.sum, static_cast<double>(p.count)));
        });
        return;
    }
    const auto n = static_cast<double>(job.count);
    run(job, SumPolicy<T, M, false, false>{}, [&](std::int64_t i, const M& total) {
        flag_nan(is_nan(total));
        store_mean(i, divide(total, n));
    });
}

template <class T>
void reduce_extreme(Reduce op, const Job& job, Outcome& outcome) {
    const Target& out = job.target;
    bool arg = op == Reduce::ArgMin || op == Reduce::ArgMax;
    auto finish = [&](std::int64_t i, const Best<T>& best) {
        if (best.index < 0) {
            outcome.omitted_all = true;
        } else if (is_nan(best.value)) {
            outcome.maybe_nan.store(true, std::memory_order_relaxed);
        }
        if (arg) {
            out.put(i, best.index < 0 ? std::int64_t{0} : best.index);
        } else {
            out.put(i, best.value);
        }
    };
    auto go = [&]<bool Max>() {
        if (job.omit) {
            run(job, ExtremePolicy<T, Max, true>{}, finish);
        } else if (arg || std::is_same_v<T, bool>) {
            run(job, ExtremePolicy<T, Max, false>{}, finish);
        } else if constexpr (!std::is_same_v<T, bool>) {
            // (Partial results are stored in vectors, which for bool would be bit vectors.)
            run(job, ValuePolicy<T, Max>{}, [&](std::int64_t i, const T& v) {
                if (is_nan(v)) {
                    outcome.maybe_nan.store(true, std::memory_order_relaxed);
                }
                out.put(i, v);
            });
        }
    };
    if (op == Reduce::Max || op == Reduce::ArgMax) {
        go.template operator()<true>();
    } else {
        go.template operator()<false>();
    }
}

/**
 * Whether one of the n elements at p (steps of s bytes) decides any (a nonzero element) or all (a
 * zero element). Elements are tested in chunks without branches, and the scan stops at the first
 * chunk that decides.
 */
template <class T, bool Any>
bool decides(const char* p, std::int64_t s, std::int64_t n) {
    constexpr std::int64_t kChunk = 512;
    std::int64_t start = 0;
    if constexpr (sizeof(T) == 1) {
        if (s == 1) {
            // Bytes (bool, uint8): 128 at a time, folded with NEON and tested once.
            const auto* q = reinterpret_cast<const std::uint8_t*>(p);
            for (; start + 128 <= n; start += 128) {
                uint8x16_t m = vld1q_u8(q + start);
                for (int k = 1; k < 8; ++k) {
                    uint8x16_t v = vld1q_u8(q + start + 16 * k);
                    m = Any ? vorrq_u8(m, v) : vminq_u8(m, v);
                }
                if (Any ? vmaxvq_u8(m) != 0 : vminvq_u8(m) == 0) {
                    return true;
                }
            }
        }
    }
    for (std::int64_t i0 = start; i0 < n; i0 += kChunk) {
        const std::int64_t e = std::min(n, i0 + kChunk);
        bool hit = false;
        if (s == static_cast<std::int64_t>(sizeof(T))) {
            for (std::int64_t i = i0; i < e; ++i) {
                T v;
                std::memcpy(&v, p + i * static_cast<std::int64_t>(sizeof(T)), sizeof(T));
                hit |= (v != T{}) == Any;
            }
        } else {
            for (std::int64_t i = i0; i < e; ++i) {
                T v;
                std::memcpy(&v, p + i * s, sizeof(T));
                hit |= (v != T{}) == Any;
            }
        }
        if (hit) {
            return true;
        }
    }
    return false;
}

/**
 * any or all over every element. The result does not depend on the order of the elements, so they
 * are scanned along memory and the scan stops at the first deciding element: the first blocks on
 * the calling thread, the rest in parallel, each block skipped once some block has decided.
 */
template <class T, bool Any>
bool scan_logical(const Source<1>& x) {
    const LoopGeometry<1> g = coalesce<1>(x.shape, {x.strides[0]});
    const auto nd = static_cast<std::size_t>(g.nd);
    const std::int64_t n = g.shape[nd - 1], step = g.strides[0][nd - 1];
    std::int64_t rows = 1;
    for (std::size_t d = 0; d + 1 < nd; ++d) {
        rows *= g.shape[d];
    }
    const BlockPlan plan = plan_blocks(rows, n, 1);
    std::atomic<bool> decided{false};
    auto block = [&](std::int64_t b) {
        if (decided.load(std::memory_order_relaxed)) {
            return;
        }
        const std::int64_t first = b / plan.segments * plan.rows_per_block;
        const std::int64_t last = std::min(rows, first + plan.rows_per_block);
        const std::int64_t start = b % plan.segments * plan.per_block;
        const std::int64_t length = plan.segments == 1 ? n : std::min(plan.per_block, n - start);
        for (std::int64_t r = first; r < last; ++r) {
            const char* p = x.base[0] + start * step;
            std::int64_t rest = r;
            for (std::size_t d = nd - 1; d-- > 0;) {
                p += (rest % g.shape[d]) * g.strides[0][d];
                rest /= g.shape[d];
            }
            if (decides<T, Any>(p, step, length)) {
                decided.store(true, std::memory_order_relaxed);
                return;
            }
        }
    };
    constexpr std::int64_t kHead = 2;
    std::int64_t b = 0;
    for (; b < std::min(kHead, plan.n_blocks) && !decided.load(std::memory_order_relaxed); ++b) {
        block(b);
    }
    if (!decided.load(std::memory_order_relaxed) && b < plan.n_blocks) {
        parallel_for(plan.n_blocks - b, [&](std::int64_t i) { block(b + i); });
    }
    return decided.load() == Any;
}

template <class T>
void reduce_logical(Reduce op, const Job& job) {
    const Target& out = job.target;
    if (job.outputs == 1) {
        out.put(0,
                op == Reduce::Any ? scan_logical<T, true>(job.x) : scan_logical<T, false>(job.x));
        return;
    }
    auto finish = [&out](std::int64_t i, std::uint8_t v) {
        out.put(i, v != 0);
    };
    if (op == Reduce::Any) {
        run(job, LogicalPolicy<T, true>{}, finish);
    } else {
        run(job, LogicalPolicy<T, false>{}, finish);
    }
}

/** Fill every result of a reduction over no elements with the identity of `op`. */
void fill_identity(Reduce op, DType rd, const Target& out, std::int64_t outputs) {
    for (std::int64_t i = 0; i < outputs; ++i) {
        switch (rd) {
        case DType::Bool:
            out.put(i, op == Reduce::All);
            break;
        case DType::Int64:
            out.put(i, std::int64_t{op == Reduce::Prod ? 1 : 0});
            break;
        case DType::Float32:
            out.put(i, op == Reduce::Prod ? 1.0f : 0.0f);
            break;
        case DType::Float64:
            out.put(i, op == Reduce::Prod ? 1.0 : 0.0);
            break;
        case DType::Complex64:
            out.put(i, std::complex<float>(op == Reduce::Prod ? 1.0f : 0.0f));
            break;
        default:
            out.put(i, std::complex<double>(op == Reduce::Prod ? 1.0 : 0.0));
            break;
        }
    }
}

} // namespace

std::vector<int> normalize_axes(const std::vector<std::int64_t>& axes, int ndim,
                                const std::string& name) {
    std::vector<int> out;
    for (std::int64_t a : axes) {
        std::int64_t b = a < 0 ? a + ndim : a;
        if (b < 0 || b >= ndim) {
            throw ValueError(name + ": axis " + std::to_string(a) + " is out of range for " +
                             std::to_string(ndim) + " dimensions; pass an axis from " +
                             std::to_string(-ndim) + " to " + std::to_string(ndim - 1));
        }
        if (std::find(out.begin(), out.end(), static_cast<int>(b)) != out.end()) {
            throw ValueError(name + ": axis " + std::to_string(a) +
                             " appears more than once; list each axis once");
        }
        out.push_back(static_cast<int>(b));
    }
    std::sort(out.begin(), out.end());
    return out;
}

namespace {

/** min, max, argmin and argmax of strings: code-point order, the first of equal values. */
NDArray reduce_strings(Reduce op, const NDArray& x_in, const ReduceOptions& o,
                       const std::string& name) {
    if (op != Reduce::Min && op != Reduce::Max && op != Reduce::ArgMin && op != Reduce::ArgMax) {
        throw TypeError(name +
                        ": not defined for dtype string; strings support min, max, argmin and "
                        "argmax among the reductions");
    }
    if (o.weights != nullptr) {
        throw ValueError(name + ": weights are not accepted; omit weights");
    }
    Arranged a = arrange(x_in, o.axes);
    Shape shape = result_shape(x_in, o.axes, o.keepdims, a.kept);
    if (a.cols == 0 && a.rows > 0) {
        throw ValueError(name + ": the input is empty along the reduced axes and " + name +
                         " has no identity; pass a non-empty input");
    }
    bool arg = op == Reduce::ArgMin || op == Reduce::ArgMax;
    bool want_max = op == Reduce::Max || op == Reduce::ArgMax;
    const auto* e = reinterpret_cast<const StringElement*>(a.data.data());
    const StringHeap* heap = a.data.strings().get();
    NDArray r = NDArray::allocate(arg ? DType::Int64 : DType::String, a.kept);
    // Serial: new strings go to the result's heap in row order, a deterministic layout.
    for (std::int64_t row = 0; row < a.rows; ++row) {
        const StringElement* q = e + row * a.cols;
        std::int64_t best = 0;
        std::string_view value = string_of(q[0], heap);
        for (std::int64_t i = 1; i < a.cols; ++i) {
            std::string_view v = string_of(q[i], heap);
            if (want_max ? v > value : v < value) {
                best = i;
                value = v;
            }
        }
        if (arg) {
            reinterpret_cast<std::int64_t*>(r.data())[row] = best;
        } else {
            StringElement made = r.strings()->make(value);
            std::memcpy(r.data() + row * static_cast<std::int64_t>(sizeof(StringElement)), &made,
                        sizeof(made));
        }
    }
    NDArray shaped = r.with_geometry(r.offset(), shape, contiguous_strides(shape, r.itemsize()));
    if (o.out == nullptr) {
        return shaped;
    }
    return deliver(shaped, prepare(shape, shaped.dtype(), o.out, name));
}

DType reduce_dtype(Reduce op, DType d) {
    switch (op) {
    case Reduce::Sum:
    case Reduce::Prod:
        return sum_dtype(d);
    case Reduce::Mean:
        return mean_dtype(d);
    case Reduce::Min:
    case Reduce::Max:
        return d;
    case Reduce::ArgMin:
    case Reduce::ArgMax:
        return DType::Int64;
    case Reduce::Any:
    case Reduce::All:
        return DType::Bool;
    case Reduce::Var:
    case Reduce::Std:
    case Reduce::LogSumExp:
        break;
    }
    return mean_dtype(real_dtype(d));
}

/** A target over the kept axes of `result`, an array of the result's shape. */
Target target_of(const NDArray& result, const SmallVector<bool, kInlineDims>& reduced,
                 bool keepdims) {
    Target t;
    t.base = result.data();
    t.itemsize = result.itemsize();
    for (std::size_t d = 0; d < result.shape().size(); ++d) {
        if (keepdims && reduced[d]) {
            continue;
        }
        t.shape.push_back(result.shape()[d]);
        t.strides.push_back(result.strides()[d]);
    }
    t.contiguous = t.strides == c_strides(t.shape, t.itemsize);
    return t;
}

} // namespace

NDArray reduce(Reduce op, const NDArray& x_in, const ReduceOptions& o, const std::string& name) {
    if (x_in.dtype() == DType::String) {
        return reduce_strings(op, x_in, o, name);
    }
    const NDArray x = x_in.ndim() == 0 ? x_in.reshaped({1}) : x_in;
    const auto nd = static_cast<std::size_t>(x.ndim());
    SmallVector<bool, kInlineDims> reduced(nd, o.axes.empty());
    for (int a : o.axes) {
        reduced[static_cast<std::size_t>(a)] = true;
    }
    Job job;
    job.x.shape = x.shape();
    job.x.base[0] = x.data();
    job.x.strides[0] = x.strides();
    job.omit = o.nan == NanPolicy::Omit;
    job.ddof = o.ddof;
    bool empty_kept = false, empty_reduced = false;
    for (std::size_t d = 0; d < nd; ++d) {
        std::int64_t e = x.shape()[d];
        if (reduced[d]) {
            empty_reduced = empty_reduced || e == 0;
            if (e != 1) {
                job.axes.push_back(static_cast<int>(d));
            }
        } else {
            empty_kept = empty_kept || e == 0;
            job.kept.push_back(e);
        }
    }
    if (job.axes.empty()) {
        // Every reduced axis has extent 1: reduce the last of them.
        for (std::size_t d = nd; d-- > 0;) {
            if (reduced[d]) {
                job.axes.push_back(static_cast<int>(d));
                break;
            }
        }
    }
    job.count = 1;
    job.outputs = 1;
    // With a zero extent on one side the other product may exceed int64 (a shape such as
    // (2^62, 2^62, 0)); it saturates, and is used only when the result is not empty.
    for (std::size_t d = 0; d < nd; ++d) {
        std::int64_t& product = reduced[d] ? job.count : job.outputs;
        if (__builtin_mul_overflow(product, x.shape()[d], &product)) {
            product = std::numeric_limits<std::int64_t>::max();
        }
    }
    if (empty_reduced) {
        job.count = 0;
    }
    if (empty_kept) {
        job.outputs = 0;
    }
    Shape shape = result_shape(x, o.axes, o.keepdims, job.kept);
    bool no_identity =
        op != Reduce::Sum && op != Reduce::Prod && op != Reduce::Any && op != Reduce::All;
    bool moments = op == Reduce::Var || op == Reduce::Std;
    if (job.count == 0 && no_identity && job.outputs > 0) {
        throw ValueError(name + ": the input is empty along the reduced axes and " + name +
                         " has no identity; pass a non-empty input");
    }
    if (moments && o.ddof < 0) {
        throw ValueError(name + ": ddof must be non-negative, got " + std::to_string(o.ddof) +
                         "; give ddof >= 0");
    }
    if (moments && job.count - o.ddof <= 0 && job.outputs > 0 && o.weights == nullptr) {
        throw ValueError(name + ": needs more than ddof=" + std::to_string(o.ddof) +
                         " observations, got " + std::to_string(job.count) +
                         "; lower ddof or pass more observations");
    }
    bool complex_input = x.dtype() == DType::Complex64 || x.dtype() == DType::Complex128;
    if (op == Reduce::LogSumExp && complex_input) {
        throw TypeError(name + ": not defined for complex dtypes; apply it to pyst.real(x) or "
                               "abs(x)");
    }
    NDArray weights;
    if (o.weights != nullptr) {
        if (op != Reduce::Mean && !moments && op != Reduce::LogSumExp) {
            throw ValueError(name + ": weights are not accepted; omit weights");
        }
        Shape joint = broadcast_shapes(o.weights->shape(), x.shape(), name.c_str());
        if (joint != x.shape()) {
            throw ValueError(name + ": weights must broadcast to the shape of x; give weights the "
                                    "shape of x or one that broadcasts to it");
        }
        // Cast in the weights' own shape (usually far smaller than x); broadcast on load.
        weights = *o.weights;
        if (weights.dtype() != DType::Float64) {
            WarningFlags ignored;
            weights = cast(weights, DType::Float64, ignored);
        }
        job.weights = weights.data();
        job.weight_strides = broadcast_strides(weights, x.shape());
    }
    const DType rd = reduce_dtype(op, x.dtype());
    NDArray target;
    if (o.out != nullptr) {
        target = prepare(shape, rd, o.out, name);
    }
    // Results go straight into out unless out shares memory with an input, or an error found
    // during the reduction must leave out untouched.
    bool may_fail = o.nan != NanPolicy::Propagate || (moments && o.weights != nullptr);
    bool direct = o.out != nullptr && !may_fail && !may_overlap(target, x) &&
                  (o.weights == nullptr || !may_overlap(target, weights));
    NDArray result = direct ? target : NDArray::allocate(rd, job.kept);
    job.target = target_of(result, reduced, o.keepdims && direct);
    Outcome outcome;
    if (job.outputs > 0 && job.count == 0) {
        fill_identity(op, rd, job.target, job.outputs);
    } else if (job.outputs > 0) {
        visit(x.dtype(), [&]<class T>() {
            switch (op) {
            case Reduce::Sum:
            case Reduce::Prod:
            case Reduce::Mean:
                reduce_sum_like<T>(op, job, outcome);
                return;
            case Reduce::Min:
            case Reduce::Max:
            case Reduce::ArgMin:
            case Reduce::ArgMax:
                reduce_extreme<T>(op, job, outcome);
                return;
            case Reduce::Any:
            case Reduce::All:
                reduce_logical<T>(op, job);
                return;
            case Reduce::Var:
            case Reduce::Std:
            case Reduce::LogSumExp:
                reduce_moments<T>(op == Reduce::LogSumExp, op == Reduce::Std, job, outcome);
                return;
            }
        });
    }
    if (o.nan == NanPolicy::Raise && outcome.maybe_nan &&
        visit(x.dtype(), [&]<class T>() { return has_nan<T>(x); })) {
        throw ValueError(name +
                         ": the input contains nan and nan=\"raise\"; remove the nan values or "
                         "pass nan=\"omit\" to skip them");
    }
    if (outcome.omitted_all) {
        throw ValueError(name + ": every value along the reduced axes is nan, so nothing is left "
                                "after nan=\"omit\"; reduce fewer values or use "
                                "nan=\"propagate\"");
    }
    if (outcome.too_few) {
        throw ValueError(name + ": needs more than ddof=" + std::to_string(o.ddof) +
                         " observations (or a total weight above ddof); use a smaller ddof");
    }
    if (direct) {
        return target;
    }
    NDArray shaped =
        result.with_geometry(result.offset(), shape, contiguous_strides(shape, result.itemsize()));
    if (o.out == nullptr) {
        return shaped;
    }
    return deliver(shaped, target);
}

NDArray scan(Scan op, const NDArray& x_in, std::optional<int> axis, NanPolicy nan,
             const NDArray* out, const std::string& name) {
    if (x_in.dtype() == DType::String) {
        throw TypeError(name + ": not defined for dtype string; convert numbers stored as text "
                               "with x.astype(pyst.float64)");
    }
    NDArray x = axis ? x_in : x_in.reshaped({x_in.size()});
    int ax = axis ? *axis : 0;
    // The scanned axis goes last; when it already is, no view or inverse is needed.
    const bool last = ax == x.ndim() - 1;
    std::vector<int> order;
    if (!last) {
        for (int d = 0; d < x.ndim(); ++d) {
            if (d != ax) {
                order.push_back(d);
            }
        }
        order.push_back(ax);
    }
    NDArray view = last ? x : x.transposed(order);
    NDArray c = view.c_contiguous() ? view : view.copy();
    std::int64_t cols = x.shape()[static_cast<std::size_t>(ax)];
    std::int64_t rows = cols == 0 ? 0 : x.size() / cols;
    bool extreme = op == Scan::CumMax || op == Scan::CumMin;
    DType rd = extreme ? x.dtype() : sum_dtype(x.dtype());
    if (extreme && (x.dtype() == DType::Complex64 || x.dtype() == DType::Complex128)) {
        throw TypeError(name + ": not defined for complex dtypes; apply it to pyst.real(x) or "
                               "abs(x)");
    }
    NDArray r = NDArray::allocate(rd, view.shape());
    visit(x.dtype(), [&]<class T>() {
        if (nan == NanPolicy::Raise) {
            Arranged probe;
            probe.data = c;
            probe.rows = rows;
            probe.cols = cols;
            if (any_nan<T>(probe)) {
                throw ValueError(
                    name + ": the input contains nan and nan=\"raise\"; remove the nan values or "
                           "pass nan=\"omit\" to skip them");
            }
        }
        const T* data = reinterpret_cast<const T*>(c.data());
        using A = acc_t<T>;
        using R =
            std::conditional_t<std::is_floating_point_v<T> || is_complex_v<T>, T, std::int64_t>;
        // One row of a running sum or product, the operation and the nan policy fixed at
        // compile time so that the loop carries nothing but the running value.
        auto sum_row = [cols]<bool Product, bool Omit>(const T* q, R* o) {
            A running = Product ? A{1} : A{};
            for (std::int64_t i = 0; i < cols; ++i) {
                T v = q[i];
                if (!(Omit && is_nan(v))) {
                    running = Product ? wrap_mul(running, static_cast<A>(v))
                                      : wrap_add(running, static_cast<A>(v));
                }
                o[i] = static_cast<R>(running);
            }
        };
        const bool omit = nan == NanPolicy::Omit;
        std::int64_t rows_block =
            std::max<std::int64_t>(1, kBlockElements / std::max<std::int64_t>(1, cols));
        parallel_for((rows + rows_block - 1) / rows_block, [&](std::int64_t blk) {
            std::int64_t end = std::min(rows, (blk + 1) * rows_block);
            for (std::int64_t row = blk * rows_block; row < end; ++row) {
                const T* q = data + row * cols;
                if constexpr (!is_complex_v<T>) {
                    if (extreme) {
                        bool have = false;
                        T best{};
                        bool seen_nan = false;
                        for (std::int64_t i = 0; i < cols; ++i) {
                            T v = q[i];
                            if (is_nan(v)) {
                                if (omit) {
                                    store(r.data(), row * cols + i, have ? best : v);
                                    continue;
                                }
                                seen_nan = true;
                            }
                            if (seen_nan) {
                                store(r.data(), row * cols + i,
                                      std::numeric_limits<T>::quiet_NaN());
                                continue;
                            }
                            if (!have || (op == Scan::CumMax ? v > best : v < best)) {
                                best = v;
                                have = true;
                            }
                            store(r.data(), row * cols + i, best);
                        }
                        continue;
                    }
                }
                R* o = reinterpret_cast<R*>(r.data()) + row * cols;
                if (op == Scan::CumProd) {
                    omit ? sum_row.template operator()<true, true>(q, o)
                         : sum_row.template operator()<true, false>(q, o);
                } else {
                    omit ? sum_row.template operator()<false, true>(q, o)
                         : sum_row.template operator()<false, false>(q, o);
                }
            }
        });
    });
    if (last && out == nullptr) {
        return r;
    }
    // Undo the axis move so the result has the input's shape.
    NDArray shaped = r;
    if (!last) {
        std::vector<int> inverse(order.size());
        for (std::size_t k = 0; k < order.size(); ++k) {
            inverse[static_cast<std::size_t>(order[k])] = static_cast<int>(k);
        }
        shaped = r.transposed(inverse);
    }
    NDArray target = prepare(shaped.shape(), shaped.dtype(), out, name);
    copy_into(shaped, target);
    return target;
}

NDArray softmax(const NDArray& x_in, const std::vector<int>& axes, bool log) {
    std::string name = log ? "log_softmax" : "softmax";
    NDArray x = x_in;
    if (x.dtype() != DType::Float32 && x.dtype() != DType::Float64) {
        if (x.dtype() == DType::Complex64 || x.dtype() == DType::Complex128 ||
            x.dtype() == DType::String) {
            throw TypeError(name + ": not defined for dtype " + std::string(info(x.dtype()).name) +
                            (x.dtype() == DType::String
                                 ? "; convert numbers stored as text with x.astype(pyst.float64)"
                                 : "; apply it to pyst.real(x) or abs(x)"));
        }
        WarningFlags ignored;
        x = cast(x, DType::Float64, ignored);
    }
    ReduceOptions keep;
    keep.axes = axes;
    keep.keepdims = true;
    NDArray m = reduce(Reduce::Max, x, keep, name);
    NDArray shifted = binary(Binary::Subtract, x, m, nullptr, name.c_str());
    NDArray e = unary(Unary::Exp, shifted, nullptr, name.c_str());
    NDArray s = reduce(Reduce::Sum, e, keep, name);
    if (log) {
        return binary(Binary::Subtract, shifted, unary(Unary::Log, s, nullptr, name.c_str()),
                      nullptr, name.c_str());
    }
    return binary(Binary::TrueDivide, e, s, nullptr, name.c_str());
}

} // namespace pyst

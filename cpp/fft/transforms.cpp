// SPDX-License-Identifier: MIT
/**
 * @file
 * The axis driver and the complex, real and trigonometric transforms on arrays
 * (docs/design/fft.md sections 1 and 3 to 5).
 */

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "array/cast.hpp"
#include "array/iterate.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "fft/common.hpp"
#include "fft/fft.hpp"
#include "fft/plan.hpp"

namespace pyst::fft {

namespace detail {

NDArray last_rows(const NDArray& x, std::int64_t n, DType d) {
    Shape shape = x.shape();
    std::int64_t have = shape.back();
    if (have == n && x.dtype() == d && x.c_contiguous()) {
        return x;
    }
    Shape target = shape;
    target.back() = n;
    WarningFlags ignored;
    if (have == n) {
        NDArray out = NDArray::allocate(d, target);
        cast_into(x, out, ignored);
        return out;
    }
    // Pages that the system allocator reuses, with the padding cleared here: fresh zeroed pages
    // cost a fault each on first touch, which the threads of a long transform then contend for.
    NDArray out = NDArray::allocate(d, target);
    Shape part = shape;
    part.back() = std::min(have, n);
    NDArray src = x.with_geometry(x.offset(), part, x.strides());
    NDArray dst = out.with_geometry(out.offset(), part, out.strides());
    cast_into(src, dst, ignored);
    if (n > have) {
        std::int64_t rows = n == 0 ? 0 : out.size() / n;
        auto item = static_cast<std::size_t>(out.itemsize());
        char* base = out.data();
        auto clear = [&](std::int64_t row, std::int64_t lo, std::int64_t hi) {
            std::memset(base + static_cast<std::size_t>(row * n + have + lo) * item, 0,
                        static_cast<std::size_t>(hi - lo) * item);
        };
        if (rows == 1) {
            each_range(n - have, [&](std::int64_t lo, std::int64_t hi) { clear(0, lo, hi); });
        } else {
            parallel_lines(rows, rows * (n - have), [&](std::int64_t r) { clear(r, 0, n - have); });
        }
    }
    return out;
}

NDArray contiguous_as(const NDArray& x, DType d) {
    if (x.dtype() == d && x.c_contiguous()) {
        return x;
    }
    NDArray out = NDArray::allocate(d, x.shape());
    WarningFlags ignored;
    cast_into(x, out, ignored);
    return out;
}

Shape with_length(const NDArray& x, int axis, std::int64_t n) {
    Shape shape = x.shape();
    shape[static_cast<std::size_t>(axis)] = n;
    return shape;
}

double norm_factor(Norm norm, std::int64_t n, bool inverse) {
    if (n == 0) {
        return 1.0;
    }
    switch (norm) {
    case Norm::Ortho:
        return 1.0 / std::sqrt(static_cast<double>(n));
    case Norm::Forward:
        return inverse ? 1.0 : 1.0 / static_cast<double>(n);
    default:
        return inverse ? 1.0 / static_cast<double>(n) : 1.0;
    }
}

} // namespace detail

namespace {

using namespace detail;

// Rows of at most this many values, eight or more of them, are transformed as blocks of
// interleaved lines (gathered into a buffer) rather than one call per row.
constexpr std::int64_t kShortRow = 32;

/** Transform the rows of `src` (contiguous (..., n), complex of precision T) into `dst`, which
 * may be the same array, scaled by `factor`. */
template <class T>
void complex_rows(const NDArray& src, const NDArray& dst, std::int64_t n, bool inverse,
                  double factor) {
    using C = std::complex<T>;
    auto p = plan<T>(n);
    auto f = static_cast<T>(factor);
    const C* in = reinterpret_cast<const C*>(src.data());
    C* out = reinterpret_cast<C*>(dst.data());
    each_row(n == 0 ? 0 : dst.size() / n, n, [&](std::int64_t r) {
        C* row = out + r * n;
        p->execute(in + r * n, row, inverse, workspace<C, kFftSlots + 0>(p->work_size()), 1, f);
    });
}

/** Transform `src` (C-contiguous, complex of precision T) along an axis other than the last
 * into `dst` (C-contiguous, that axis of length n), scaled by `factor`: blocks of neighbouring
 * lines are interleaved into a buffer and transformed together. */
template <class T>
void complex_lines(const NDArray& src, int axis, const NDArray& dst, std::int64_t n, bool inverse,
                   double factor) {
    using C = std::complex<T>;
    Lines g = lines_of(src.shape(), axis);
    std::int64_t have = g.length;
    auto p = plan<T>(n);
    auto f = static_cast<T>(factor);
    const C* in = reinterpret_cast<const C*>(src.data());
    C* out = reinterpret_cast<C*>(dst.data());
    std::int64_t width = line_width(g, n, sizeof(C));
    each_line_block(g, width, n, [&](const LineBlock& b) {
        std::int64_t w = b.width;
        if (have >= n && g.inner > 1) {
            // The first and last stages read and write the arrays directly.
            C* to = out + b.start(g, n);
            p->execute_strided(in + b.start(g, have), g.inner, to, g.inner, w, inverse,
                               workspace<C, kFftSlots + 0>(p->strided_work_size() * width), f);
            return;
        }
        auto x = workspace<C, kFftSlots + 1>(n * width);
        auto y = workspace<C, kFftSlots + 2>(n * width);
        gather(in, g, have, b, n, x.data());
        p->execute(x, y, inverse, workspace<C, kFftSlots + 0>(p->work_size() * width), w, f);
        scatter(y.data(), out, g, n, b);
    });
}

/** Whether x is a matrix whose rows are its columns in memory (a transposed C-contiguous array):
 * values of a row are `stride` apart, neighbouring rows next to each other. */
bool transposed_rows(const NDArray& x) {
    if (x.ndim() != 2 || x.shape()[0] < 2) {
        return false;
    }
    std::int64_t item = x.itemsize();
    return x.strides()[0] == item && x.strides()[1] >= x.shape()[0] * item &&
           x.strides()[1] % item == 0;
}

/** Transform the rows of `src` (transposed_rows, complex of precision T, length n) into the
 * C-contiguous `dst`, scaled by `factor`: blocks of neighbouring rows are columns of the memory,
 * which the first stage reads in place; the last writes an interleaved buffer that is then
 * stored row by row. */
template <class T>
void complex_transposed(const NDArray& src, const NDArray& dst, std::int64_t n, bool inverse,
                        double factor) {
    using C = std::complex<T>;
    std::int64_t rows = src.shape()[0];
    std::int64_t ld = src.strides()[1] / src.itemsize();
    auto p = plan<T>(n);
    auto f = static_cast<T>(factor);
    const C* in = reinterpret_cast<const C*>(src.data());
    C* out = reinterpret_cast<C*>(dst.data());
    // Narrow blocks, whose buffers stay in the core's first-level cache, read the columns
    // fastest (1024 points: 4 lines take half the time of 32).
    constexpr std::int64_t kBufferBytes = std::int64_t{1} << 16;
    std::int64_t width = std::clamp<std::int64_t>(
        kBufferBytes / (std::max<std::int64_t>(n, 1) * static_cast<std::int64_t>(sizeof(C))), 4,
        32);
    std::int64_t blocks = (rows + width - 1) / width;
    // About four groups of blocks per thread, however small (64 rows of 1024 points at ten
    // threads: 47 us with one block per group, 88 us with four).
    std::int64_t per = rows * n < kSerialElements
                           ? blocks
                           : std::max<std::int64_t>(1, blocks / independent_blocks(4));
    parallel_blocks(
        blocks, per,
        [&](std::int64_t, std::int64_t lo, std::int64_t hi) {
            for (std::int64_t i = lo; i < hi; ++i) {
                std::int64_t r0 = i * width;
                std::int64_t w = std::min(width, rows - r0);
                auto y = workspace<C, kFftSlots + 1>(n * width);
                p->execute_strided(in + r0, ld, y, w, w, inverse,
                                   workspace<C, kFftSlots + 0>(p->strided_work_size() * width), f);
                // Rows of a power-of-two length are as many cache sets apart: each row gets
                // runs of kTile values at a time.
                constexpr std::int64_t kTile = 8;
                C* to = out + r0 * n;
                for (std::int64_t k0 = 0; k0 < n; k0 += kTile) {
                    std::int64_t k1 = std::min(n, k0 + kTile);
                    for (std::int64_t l = 0; l < w; ++l) {
                        for (std::int64_t k = k0; k < k1; ++k) {
                            to[l * n + k] = y[k * w + l];
                        }
                    }
                }
            }
        },
        0);
}

} // namespace

namespace detail {

NDArray complex_axes(const NDArray& x_in, const AxesSpec& spec, Norm norm, bool inverse,
                     bool owned) {
    DType out = is_single(x_in.dtype()) ? DType::Complex64 : DType::Complex128;
    NDArray x = x_in;
    for (std::size_t i : last_axis_first(spec)) {
        int axis = spec.axes[i];
        std::int64_t n = length_for(spec, i, x);
        double factor = norm_factor(norm, n, inverse);
        if (!is_complex(x.dtype())) {
            // Real input takes the real plan along the first axis transformed.
            DType real = out == DType::Complex64 ? DType::Float32 : DType::Float64;
            x = real_to_complex(x, axis, n, inverse, factor, real);
            owned = true;
            continue;
        }
        if (axis == x.ndim() - 1 && x.dtype() == out && n == x.shape()[1] && transposed_rows(x)) {
            NDArray dst = NDArray::allocate(out, x.shape());
            if (out == DType::Complex64) {
                complex_transposed<float>(x, dst, n, inverse, factor);
            } else {
                complex_transposed<double>(x, dst, n, inverse, factor);
            }
            x = dst;
            owned = true;
            continue;
        }
        // A temporary of this call, or a copy made here, is transformed in place when the
        // length stays; the caller's array is only read.
        NDArray src = axis == x.ndim() - 1 ? last_rows(x, n, out) : contiguous_as(x, out);
        bool in_place =
            (owned || src.data() != x.data()) && src.shape()[static_cast<std::size_t>(axis)] == n;
        NDArray dst = in_place ? src : NDArray::allocate(out, with_length(x, axis, n));
        if (!in_place && axis != x.ndim() - 1 && src.shape()[static_cast<std::size_t>(axis)] == n &&
            copy_first(lines_of(src.shape(), axis))) {
            copy_bytes(src.data(), dst.data(), src.size() * src.itemsize());
            src = dst;
        }
        if (axis != x.ndim() - 1 || (n <= kShortRow && src.size() >= 8 * n)) {
            if (out == DType::Complex64) {
                complex_lines<float>(src, axis, dst, n, inverse, factor);
            } else {
                complex_lines<double>(src, axis, dst, n, inverse, factor);
            }
        } else if (out == DType::Complex64) {
            complex_rows<float>(src, dst, n, inverse, factor);
        } else {
            complex_rows<double>(src, dst, n, inverse, factor);
        }
        x = dst;
        owned = true;
    }
    if (spec.axes.empty()) {
        WarningFlags ignored;
        return cast(x, out, ignored);
    }
    return x;
}

} // namespace detail

NDArray fft(const NDArray& x, const AxesSpec& spec, Norm norm, bool inverse) {
    return complex_axes(x, spec, norm, inverse, false);
}

namespace {

/** The sign of j - (c + h)(p + e), exact: every product is split by a fused multiply-add into
 * two doubles and the seven terms are summed as a nonoverlapping expansion (Shewchuk, Adaptive
 * Precision Floating-Point Arithmetic, 1997, Grow-Expansion). */
int residual_sign(double j, double c, double h, double p, double e) {
    double terms[7];
    double cp = c * p;
    double ce = c * e;
    terms[0] = j;
    terms[1] = -cp;
    terms[2] = -std::fma(c, p, -cp);
    terms[3] = -ce;
    terms[4] = -std::fma(c, e, -ce);
    terms[5] = -h * p; // h is zero or a power of two: exact
    terms[6] = -h * e;
    double expansion[7];
    int size = 0;
    for (double t : terms) {
        double q = t;
        int kept = 0;
        for (int i = 0; i < size; ++i) {
            double sum = q + expansion[i];
            double v = sum - q;
            double err = (q - (sum - v)) + (expansion[i] - v);
            q = sum;
            if (err != 0) {
                expansion[kept++] = err;
            }
        }
        if (q != 0) {
            expansion[kept++] = q;
        }
        size = kept;
    }
    return size == 0 ? 0 : (expansion[size - 1] > 0 ? 1 : -1);
}

/** The value of `rounded` (one of x and its neighbours) closest to the exact j / (p + e), with
 * ties to even, deciding at the midpoints below and above x by residual_sign. `lo` and `hi` are
 * the neighbours of x in the target precision, as doubles. */
double nearest(double j, double p, double e, double x, double lo, double hi, bool even_x) {
    // Midpoints in double-double: x + h with h half the gap (a power of two).
    int above = residual_sign(j, x, (hi - x) / 2, p, e);
    if (above > 0 || (above == 0 && !even_x)) {
        return hi;
    }
    int below = residual_sign(j, x, (lo - x) / 2, p, e);
    if (below < 0 || (below == 0 && !even_x)) {
        return lo;
    }
    return x;
}

/** j / (p + e) correctly rounded to d (as a double), for j > 0 and p + e = n spacing exactly
 * with p normal and far from the ends of the range. */
double exact_quotient(double j, double p, double e, DType d) {
    // v + r / p is the quotient to about 2^-105 relative; its rounding is in doubt only when
    // that sum lies next to a midpoint, which the exact residual sign settles.
    double v = j / p;
    double r = std::fma(-v, p, j) - v * e;
    double c = r / p;
    double sum = v + c;
    double t = c - (sum - v); // the rounding error of the sum (|c| < |v|)
    v = sum;
    double up = std::nextafter(v, INFINITY);
    double down = std::nextafter(v, 0.0);
    double gap = up - v;
    if (d == DType::Float64) {
        double side = t >= 0 ? gap : v - down;
        if (std::abs(std::abs(t) - side / 2) < side * 0x1p-40) {
            std::uint64_t bits = std::bit_cast<std::uint64_t>(v);
            v = nearest(j, p, e, v, down, up, bits % 2 == 0);
        }
        return v;
    }
    auto f = static_cast<float>(v);
    float f_up = std::nextafter(f, INFINITY);
    float f_down = std::nextafter(f, 0.0F);
    auto fd = static_cast<double>(f);
    double half = (static_cast<double>(v >= fd ? f_up : f_down) - fd) / 2;
    if (std::isfinite(f_up) && std::abs(std::abs(v + t - fd) - std::abs(half)) < gap * 4) {
        std::uint32_t bits = std::bit_cast<std::uint32_t>(f);
        return nearest(j, p, e, fd, static_cast<double>(f_down), static_cast<double>(f_up),
                       bits % 2 == 0);
    }
    return fd;
}

/** Whether rounding the double s, itself the correctly rounded quotient, to float may differ from
 * rounding the quotient: s is a midpoint between two floats, or outside the normal floats. */
inline bool float_in_doubt(double s) {
    std::uint64_t bits = std::bit_cast<std::uint64_t>(s) & ~(std::uint64_t{1} << 63);
    constexpr std::uint64_t kLow = (std::uint64_t{1} << 29) - 1;
    bool midpoint = (bits & kLow) == (std::uint64_t{1} << 28);
    bool outside = bits != 0 && (bits < std::bit_cast<std::uint64_t>(0x1p-126) ||
                                 bits >= std::bit_cast<std::uint64_t>(0x1p127));
    return midpoint || outside;
}

} // namespace

NDArray frequencies(std::int64_t n, double spacing, DType d, bool real) {
    std::int64_t count = real ? n / 2 + 1 : n;
    NDArray out = NDArray::allocate(d, {count});
    // k / (n spacing), correctly rounded: n spacing = p + e exactly. When e is zero the division
    // by p is the correctly rounded quotient (and its rounding to float is too, unless it lands
    // on a float midpoint); otherwise the quotient is corrected by its exact remainder and then
    // checked against the midpoints next to it.
    auto nd = static_cast<double>(n);
    double p = nd * spacing;
    double e = std::fma(nd, spacing, -p);
    bool exact =
        std::isnormal(p) && std::isfinite(e) && std::abs(p) < 0x1p1000 && std::abs(p) > 0x1p-900;
    bool divide = !exact || e == 0;
    std::int64_t positive = (n - 1) / 2 + 1; // 0 .. ceil(n/2) - 1, then -floor(n/2) .. -1
    // The signed index of value k; negative frequencies are the negation of the positive value,
    // rounded the same way.
    auto index = [&](std::int64_t k) {
        return real || k < positive ? k : k - n;
    };
    auto slow = [&](std::int64_t k) {
        std::int64_t i = index(k);
        auto j = static_cast<double>(i < 0 ? -i : i);
        double v = exact && j != 0 ? exact_quotient(j, p, e, d) : j / p;
        return i < 0 ? -v : v;
    };
    // A division per value: the pool pays off from about 2^18 values.
    constexpr std::int64_t kSerialValues = std::int64_t{1} << 18;
    parallel_blocks(
        count, std::max<std::int64_t>(kSerialValues / 4, (count + 39) / 40),
        [&](std::int64_t, std::int64_t lo, std::int64_t hi) {
            if (d == DType::Float64) {
                auto* y = reinterpret_cast<double*>(out.data());
                if (divide) {
                    for (std::int64_t k = lo; k < hi; ++k) {
                        y[k] = static_cast<double>(index(k)) / p;
                    }
                } else {
                    for (std::int64_t k = lo; k < hi; ++k) {
                        y[k] = slow(k);
                    }
                }
                return;
            }
            auto* y = reinterpret_cast<float*>(out.data());
            if (!divide) {
                for (std::int64_t k = lo; k < hi; ++k) {
                    y[k] = static_cast<float>(slow(k));
                }
                return;
            }
            bool doubt = false;
            for (std::int64_t k = lo; k < hi; ++k) {
                double v = static_cast<double>(index(k)) / p;
                doubt |= float_in_doubt(v);
                y[k] = static_cast<float>(v);
            }
            if (doubt && exact) {
                for (std::int64_t k = lo; k < hi; ++k) {
                    double v = static_cast<double>(index(k)) / p;
                    if (float_in_doubt(v)) {
                        y[k] = static_cast<float>(slow(k));
                    }
                }
            }
        },
        kSerialValues);
    return out;
}

NDArray shift(const NDArray& x, const std::vector<int>& axes, bool inverse) {
    NDArray out = NDArray::allocate(x.dtype(), x.shape());
    int d = x.ndim();
    auto item = static_cast<std::size_t>(x.itemsize());
    if (d >= 1 && x.size() > 0 && x.strides().back() == x.itemsize()) {
        // Rows along the last axis are contiguous: each row of the result is one or two copies
        // of a row of x, whose other indices are moved by the shift of their axis.
        Shape moved(static_cast<std::size_t>(d), 0);
        for (int a : axes) {
            std::int64_t n = x.shape()[static_cast<std::size_t>(a)];
            moved[static_cast<std::size_t>(a)] = inverse ? n - n / 2 : n / 2;
        }
        std::int64_t len = x.shape().back();
        std::int64_t rows = x.size() / len;
        std::int64_t s = moved.back();
        const char* in = x.data();
        char* to = out.data();
        parallel_lines(rows, x.size(), [&](std::int64_t r) {
            // The source row of result row r: index i of each axis comes from i - shift.
            const char* from = in;
            std::int64_t rest = r;
            for (int a = d - 2; a >= 0; --a) {
                auto ua = static_cast<std::size_t>(a);
                std::int64_t n = x.shape()[ua];
                std::int64_t i = rest % n;
                rest /= n;
                std::int64_t j = i - moved[ua];
                from += (j < 0 ? j + n : j) * x.strides()[ua];
            }
            char* row = to + static_cast<std::size_t>(r * len) * item;
            std::memcpy(row, from + static_cast<std::size_t>(len - s) * item,
                        static_cast<std::size_t>(s) * item);
            std::memcpy(row + static_cast<std::size_t>(s) * item, from,
                        static_cast<std::size_t>(len - s) * item);
        });
        return out;
    }
    // Each axis splits into two blocks: out[s:] = x[:n-s] and out[:s] = x[n-s:], with s = n/2 for
    // fftshift and n - n/2 for ifftshift; every combination of blocks is one strided copy.
    std::size_t k = axes.size();
    WarningFlags ignored;
    for (std::uint64_t mask = 0; mask < (std::uint64_t{1} << k); ++mask) {
        std::int64_t src_offset = x.offset();
        std::int64_t dst_offset = out.offset();
        Shape shape = x.shape();
        bool empty = false;
        for (std::size_t i = 0; i < k; ++i) {
            auto a = static_cast<std::size_t>(axes[i]);
            std::int64_t n = x.shape()[a];
            std::int64_t s = inverse ? n - n / 2 : n / 2;
            bool second = (mask >> i) & 1U;
            std::int64_t from = second ? n - s : 0;
            std::int64_t to = second ? 0 : s;
            shape[a] = second ? s : n - s;
            empty = empty || shape[a] == 0;
            src_offset += from * x.strides()[a];
            dst_offset += to * out.strides()[a];
        }
        if (empty) {
            continue;
        }
        NDArray src = x.with_geometry(src_offset, shape, x.strides());
        NDArray dst = out.with_geometry(dst_offset, shape, out.strides());
        cast_into(src, dst, ignored);
    }
    return out;
}

namespace {

/**
 * Every 2^a 3^b 5^c 7^d up to the int64 maximum (about 80000 of them), in increasing order, and
 * for each bit width b the index of the first value of at least 2^(b - 1): the answer for n lies
 * between n and the power of two at or above it, a range of one bit width.
 */
struct SmoothTable {
    std::vector<std::int64_t> values;
    std::array<std::int32_t, 65> from{};

    SmoothTable() {
        // The merge of the four sequences 2v, 3v, 5v and 7v over the values found so far.
        using U = unsigned __int128;
        const U top = static_cast<U>(std::numeric_limits<std::int64_t>::max());
        constexpr std::array<unsigned, 4> primes{2, 3, 5, 7};
        std::array<std::size_t, 4> at{};
        values.push_back(1);
        for (;;) {
            U next = top + 1;
            for (std::size_t i = 0; i < 4; ++i) {
                next = std::min(next, static_cast<U>(values[at[i]]) * primes[i]);
            }
            if (next > top) {
                break;
            }
            values.push_back(static_cast<std::int64_t>(next));
            for (std::size_t i = 0; i < 4; ++i) {
                if (static_cast<U>(values[at[i]]) * primes[i] == next) {
                    ++at[i];
                }
            }
        }
        std::size_t i = 0;
        for (int b = 0; b <= 64; ++b) {
            // The first value of bit width at least b.
            while (i < values.size() && std::bit_width(static_cast<std::uint64_t>(values[i])) < b) {
                ++i;
            }
            from[static_cast<std::size_t>(b)] = static_cast<std::int32_t>(i);
        }
    }

    /** The smallest value >= n (n >= 1), or -1 above the largest. */
    std::int64_t at_least(std::int64_t n) const {
        // n - 1 has bit width b: n <= 2^b, which is in the table unless b = 63, and every value
        // of width below b is below n.
        auto b = static_cast<std::size_t>(std::bit_width(static_cast<std::uint64_t>(n - 1)));
        const std::int64_t* first = values.data() + from[b];
        const std::int64_t* end = values.data() + from[b + 1] + (b < 63 ? 1 : 0);
        // Branchless lower bound.
        auto len = static_cast<std::size_t>(end - first);
        while (len > 1) {
            std::size_t half = len / 2;
            first = first[half] < n ? first + half : first;
            len -= half;
        }
        first += *first < n ? 1 : 0;
        return first == end ? -1 : *first;
    }
};

const SmoothTable& smooth_table() {
    static const SmoothTable table;
    return table;
}

} // namespace

std::int64_t next_fast_len(std::int64_t n, bool real) {
    if (n <= 1) {
        return 1;
    }
    const SmoothTable& t = smooth_table();
    if (!real) {
        return t.at_least(n);
    }
    // An even length is twice a smooth one of at least ceil(n / 2).
    std::int64_t half = t.at_least(n / 2 + n % 2);
    return half < 0 || half > std::numeric_limits<std::int64_t>::max() / 2 ? -1 : 2 * half;
}

std::int64_t largest_fast_len(bool real) {
    const std::vector<std::int64_t>& v = smooth_table().values;
    if (!real) {
        return v.back();
    }
    return 2 *
           *(std::upper_bound(v.begin(), v.end(), std::numeric_limits<std::int64_t>::max() / 2) -
             1);
}

} // namespace pyst::fft

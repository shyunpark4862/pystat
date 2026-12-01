// SPDX-License-Identifier: MIT
/**
 * @file
 * DCT and DST of types I to IV and their inverses (docs/design/fft.md section 4): every kernel
 * reduces to a real or complex FFT with O(n) twiddles before and after.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "array/cast.hpp"
#include "base/error.hpp"
#include "fft/common.hpp"
#include "fft/fft.hpp"
#include "fft/plan.hpp"

namespace pyst::fft {

namespace {

using namespace detail;

/** Kernel ids: the four DCTs and DST-I (the other DSTs are DCTs of reordered data). */
enum Kernel { kDct1 = 1, kDct2 = 2, kDct3 = 3, kDct4 = 4, kDst1 = 5 };

/** Unnormalized kernels of one length: y = DCT-t(x) (scipy's definitions with factor 2), or
 * DST-I. Cached per kernel, length and precision. */
/** The line count of a single line, known at compile time. */
using One = std::integral_constant<std::int64_t, 1>;

template <class T>
class TrigPlan {
public:
    using C = std::complex<T>;

    TrigPlan(int kernel, std::int64_t n) : kernel_(kernel), n_(n) {
        switch (kernel) {
        case kDct1:
            real_ = real_plan<T>(2 * (n - 1));
            reals_ = 2 * (n - 1);
            complexes_ = n + real_->work_size();
            break;
        case kDst1:
            real_ = real_plan<T>(2 * (n + 1));
            reals_ = 2 * (n + 1);
            complexes_ = n + 2 + real_->work_size();
            break;
        case kDct2:
        case kDct3:
            real_ = real_plan<T>(n);
            reals_ = n;
            complexes_ = n / 2 + 1 + real_->work_size();
            post_.resize(static_cast<std::size_t>(n / 2 + 1));
            upper_.resize(post_.size());
            for (std::int64_t k = 0; k <= n / 2; ++k) {
                C t = narrow(unit_root(k, 4 * n));
                post_[static_cast<std::size_t>(k)] = t;
                upper_[static_cast<std::size_t>(k)] = C(-t.imag(), -t.real());
            }
            break;
        default:
            if (n % 2 == 0) {
                std::int64_t h = n / 2;
                complex_ = plan<T>(h);
                complexes_ = 2 * h + complex_->work_size();
                pre_.resize(static_cast<std::size_t>(h));
                post_.resize(static_cast<std::size_t>(h));
                for (std::int64_t j = 0; j < h; ++j) {
                    pre_[static_cast<std::size_t>(j)] = narrow(unit_root(4 * j + 1, 8 * n));
                    post_[static_cast<std::size_t>(j)] = narrow(unit_root(j, 2 * n));
                }
            } else {
                // Odd lengths: the DFT of length 2n of the zero-padded, pre-twiddled input.
                complex_ = plan<T>(2 * n);
                complexes_ = 2 * n + complex_->work_size();
                pre_.resize(static_cast<std::size_t>(n));
                post_.resize(static_cast<std::size_t>(n));
                for (std::int64_t j = 0; j < n; ++j) {
                    pre_[static_cast<std::size_t>(j)] = narrow(unit_root(j, 4 * n));
                    post_[static_cast<std::size_t>(j)] = narrow(unit_root(2 * j + 1, 8 * n));
                }
            }
            break;
        }
    }

    /**
     * DCT-II of `w` lines without the interleaved input and output buffers: load(j, row) puts
     * value j of every line into `row` (w values), already in the even/odd order of the kernel,
     * and store(k, row) takes the w results k. The arithmetic is that of run.
     */
    template <class Load, class Store>
    void dct2_lines(Load load, Store store, T f, T* r, C* c, std::int64_t w) const {
        std::int64_t n = n_;
        const T f2 = 2 * f;
        for (std::int64_t j = 0; j < n; ++j) {
            load(j, r + (j % 2 == 0 ? j / 2 : n - 1 - j / 2) * w);
        }
        std::int64_t h = n / 2;
        real_->forward(r, c, c + (h + 1) * w, w);
        std::array<T, 64> out{};
        for (std::int64_t k = 0; k < n; ++k) {
            bool low = k <= h;
            C t =
                low ? post_[static_cast<std::size_t>(k)] : upper_[static_cast<std::size_t>(n - k)];
            const C* ck = c + (low ? k : n - k) * w;
            for (std::int64_t l = 0; l < w; ++l) {
                out[static_cast<std::size_t>(l)] = f2 * mul_real(t, low ? ck[l] : std::conj(ck[l]));
            }
            store(k, out.data());
        }
    }

    std::int64_t reals() const { return reals_; }
    std::int64_t complexes() const { return complexes_; }

    /** y = f kernel(x) for `w` interleaved lines (value j of line l at j w + l) of length n;
     * `r` and `c` hold reals() w and complexes() w values. W is std::int64_t, or One for a
     * single line, which lets the compiler drop the loops over lines. */
    template <class W>
    void run(const T* x, T* y, T f, T* r, C* c, W w) const {
        std::int64_t n = n_;
        const T f2 = 2 * f;
        auto row = [w](auto* p, std::int64_t j) {
            return p + j * w;
        };
        switch (kernel_) {
        case kDct1: {
            // The real FFT of the even extension x_0 .. x_(n-1), x_(n-2) .. x_1.
            std::copy(x, x + n * w, r);
            for (std::int64_t j = 1; j < n - 1; ++j) {
                copy_row(row(x, j), row(r, 2 * (n - 1) - j), w);
            }
            real_->forward(r, c, c + n * w, w);
            for (std::int64_t i = 0; i < n * w; ++i) {
                y[i] = c[i].real() * f;
            }
            break;
        }
        case kDst1: {
            // The real FFT of the odd extension 0, x, 0, -reversed x.
            std::int64_t m = 2 * (n + 1);
            for (std::int64_t l = 0; l < w; ++l) {
                r[l] = T(0);
                r[(n + 1) * w + l] = T(0);
            }
            for (std::int64_t j = 0; j < n; ++j) {
                const T* xj = row(x, j);
                T* a = row(r, j + 1);
                T* b = row(r, m - 1 - j);
                for (std::int64_t l = 0; l < w; ++l) {
                    a[l] = xj[l];
                    b[l] = -xj[l];
                }
            }
            real_->forward(r, c, c + (n + 2) * w, w);
            for (std::int64_t i = 0; i < n * w; ++i) {
                y[i] = -c[i + w].imag() * f;
            }
            break;
        }
        case kDct2: {
            // v = x_0, x_2, ..., then the odd entries reversed; y_k = 2 Re(w^k V_k), w =
            // e^(-iπ/2n).
            std::int64_t even = (n + 1) / 2;
            for (std::int64_t j = 0; j < even; ++j) {
                copy_row(row(x, 2 * j), row(r, j), w);
            }
            for (std::int64_t j = 0; j < n / 2; ++j) {
                copy_row(row(x, 2 * j + 1), row(r, n - 1 - j), w);
            }
            std::int64_t h = n / 2;
            real_->forward(r, c, c + (h + 1) * w, w);
            for (std::int64_t k = 0; k <= h; ++k) {
                C t = post_[static_cast<std::size_t>(k)];
                const C* ck = row(c, k);
                T* yk = row(y, k);
                for (std::int64_t l = 0; l < w; ++l) {
                    yk[l] = f2 * mul_real(t, ck[l]);
                }
            }
            for (std::int64_t k = h + 1; k < n; ++k) {
                // w^k = -i conj(w^(n-k)) and V_k = conj(V_(n-k)).
                C t = upper_[static_cast<std::size_t>(n - k)];
                const C* ck = row(c, n - k);
                T* yk = row(y, k);
                for (std::int64_t l = 0; l < w; ++l) {
                    yk[l] = f2 * mul_real(t, std::conj(ck[l]));
                }
            }
            break;
        }
        case kDct3: {
            // The inverse of the DCT-II steps: V_k = conj(w^k) (x_k - i x_(n-k)), then the
            // unnormalized inverse real FFT and the even/odd reordering.
            std::int64_t h = n / 2;
            for (std::int64_t k = 0; k <= h; ++k) {
                C t = std::conj(post_[static_cast<std::size_t>(k)]);
                const T* xk = row(x, k);
                const T* xb = row(x, n - k);
                C* ck = row(c, k);
                for (std::int64_t l = 0; l < w; ++l) {
                    T b = k == 0 ? T(0) : xb[l];
                    ck[l] = mul(t, C(xk[l], -b));
                }
            }
            real_->inverse(c, r, c + (h + 1) * w, w);
            std::int64_t even = (n + 1) / 2;
            for (std::int64_t j = 0; j < even; ++j) {
                scale_row(row(r, j), row(y, 2 * j), f, w);
            }
            for (std::int64_t j = 0; j < n / 2; ++j) {
                scale_row(row(r, n - 1 - j), row(y, 2 * j + 1), f, w);
            }
            break;
        }
        default:
            if (n % 2 == 0) {
                // t_j = (x_(2j) + i x_(n-1-2j)) e^(-iπ(4j+1)/4n), T = DFT_(n/2)(t),
                // u_k = T_k e^(-iπk/n): y_(2k) = 2 Re u_k, y_(n-1-2k) = -2 Im u_k.
                std::int64_t h = n / 2;
                for (std::int64_t j = 0; j < h; ++j) {
                    C t = pre_[static_cast<std::size_t>(j)];
                    const T* a = row(x, 2 * j);
                    const T* b = row(x, n - 1 - 2 * j);
                    C* cj = row(c, j);
                    for (std::int64_t l = 0; l < w; ++l) {
                        cj[l] = mul(C(a[l], b[l]), t);
                    }
                }
                complex_->execute(c, c + h * w, false, c + 2 * h * w, w);
                for (std::int64_t k = 0; k < h; ++k) {
                    C t = post_[static_cast<std::size_t>(k)];
                    const C* ck = row(c, h + k);
                    T* a = row(y, 2 * k);
                    T* b = row(y, n - 1 - 2 * k);
                    for (std::int64_t l = 0; l < w; ++l) {
                        C u = mul(ck[l], t);
                        a[l] = f2 * u.real();
                        b[l] = -f2 * u.imag();
                    }
                }
            } else {
                for (std::int64_t j = 0; j < n; ++j) {
                    C t = pre_[static_cast<std::size_t>(j)];
                    const T* xj = row(x, j);
                    C* cj = row(c, j);
                    for (std::int64_t l = 0; l < w; ++l) {
                        cj[l] = t * xj[l];
                    }
                }
                std::fill(row(c, n), row(c, 2 * n), C(0));
                complex_->execute(c, c, false, c + 2 * n * w, w);
                for (std::int64_t k = 0; k < n; ++k) {
                    C t = post_[static_cast<std::size_t>(k)];
                    const C* ck = row(c, k);
                    T* yk = row(y, k);
                    for (std::int64_t l = 0; l < w; ++l) {
                        yk[l] = f2 * mul_real(t, ck[l]);
                    }
                }
            }
            break;
        }
    }

private:
    static C narrow(std::complex<double> z) {
        return {static_cast<T>(z.real()), static_cast<T>(z.imag())};
    }
    static C mul(C a, C b) {
        return {a.real() * b.real() - a.imag() * b.imag(),
                a.real() * b.imag() + a.imag() * b.real()};
    }
    static T mul_real(C a, C b) { return a.real() * b.real() - a.imag() * b.imag(); }
    template <class W>
    static void copy_row(const T* from, T* to, W w) {
        for (std::int64_t l = 0; l < w; ++l) {
            to[l] = from[l];
        }
    }
    template <class W>
    static void scale_row(const T* from, T* to, T f, W w) {
        for (std::int64_t l = 0; l < w; ++l) {
            to[l] = from[l] * f;
        }
    }

    int kernel_;
    std::int64_t n_;
    std::int64_t reals_ = 0;
    std::int64_t complexes_ = 0;
    std::shared_ptr<const RealPlan<T>> real_;
    std::shared_ptr<const Plan<T>> complex_;
    std::vector<C> pre_;
    std::vector<C> post_;
    std::vector<C> upper_; // -i conj(post_[k]): the DCT-II twiddles above n/2, exactly
};

template <class T>
std::shared_ptr<const TrigPlan<T>> trig_plan(int kernel, std::int64_t n) {
    static std::mutex mutex;
    static std::map<std::pair<int, std::int64_t>, std::shared_ptr<const TrigPlan<T>>> cached;
    std::pair<int, std::int64_t> key{kernel, n};
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = cached.find(key);
        if (it != cached.end()) {
            return it->second;
        }
    }
    auto made = std::make_shared<const TrigPlan<T>>(kernel, n);
    std::lock_guard<std::mutex> lock(mutex);
    return cached.emplace(key, made).first->second;
}

/** The transform applied to one row: type, sine, scale and the orthonormal weights. */
struct RowSpec {
    int type; // 1 to 4, after mapping an inverse to its forward type
    bool sine;
    bool ortho;
    double scale;
};

/** The weighted entries of the orthonormal matrices: input index (or -1) multiplied by √2 and
 * output index (or -1) divided by √2, for the transform of length n. */
std::pair<std::int64_t, std::int64_t> ortho_ends(const RowSpec& s, std::int64_t n) {
    if (!s.sine) {
        switch (s.type) {
        case 1:
            return {0, 0}; // both ends; the last is handled in trig_lines
        case 2:
            return {-1, 0};
        case 3:
            return {0, -1};
        default:
            return {-1, -1};
        }
    }
    switch (s.type) {
    case 2:
        return {-1, n - 1};
    case 3:
        return {n - 1, -1};
    default:
        return {-1, -1};
    }
}

int kernel_of(const RowSpec& s) {
    if (s.sine && s.type == 1) {
        return kDst1;
    }
    return s.type; // DST-II, III and IV use DCT-II, III and IV
}

/**
 * The transform of every line of `g` along its axis, n values each: src and dst are the real
 * values of C-contiguous arrays (a complex array is the real array of twice its last length,
 * whose real and imaginary parts are separate lines). Blocks of neighbouring lines, or of whole
 * rows along the last axis, are interleaved and transformed together.
 */
template <class T>
void trig_lines(const T* src, T* dst, const Lines& g, std::int64_t n, const RowSpec& s) {
    if (g.outer * g.inner == 0 || n == 0) {
        return;
    }
    using C = std::complex<T>;
    auto p = trig_plan<T>(kernel_of(s), n);
    const T root2 = static_cast<T>(1.41421356237309504880);
    std::int64_t in_end = -1;
    std::int64_t out_end = -1;
    if (s.ortho) {
        std::tie(in_end, out_end) = ortho_ends(s, n);
    }
    bool both = s.ortho && !s.sine && s.type == 1; // DCT-I weights both ends
    // DST-II negates the odd entries and reverses the output; DST-III and IV reverse the input
    // and negate the odd outputs.
    bool flip = s.sine && s.type == 2;
    bool reverse = s.sine && s.type >= 3;
    auto f = static_cast<T>(s.scale);
    if (g.inner == 1) {
        // Rows along the last axis, one at a time: read and written in place unless the input
        // or output needs reordering, signs or weights.
        bool copy_in = flip || reverse || in_end >= 0 || g.length != n;
        bool direct = !flip && !reverse;
        each_row(g.outer, n, [&](std::int64_t r) {
            const T* x = src + r * g.length;
            T* y = dst + r * n;
            if (copy_in) {
                auto a = workspace<T, kFftSlots + 1>(n);
                Lines one{1, g.length, 1};
                gather(x, one, g.length, LineBlock{0, 0, 1}, n, a.data(), reverse);
                if (flip) {
                    for (std::int64_t j = 1; j < n; j += 2) {
                        a[j] = -a[j];
                    }
                }
                if (in_end >= 0) {
                    a[reverse ? n - 1 - in_end : in_end] *= root2;
                }
                if (both) {
                    a[n - 1] *= root2;
                }
                x = a;
            }
            auto spare = workspace<T, kFftSlots + 2>(direct ? 0 : n);
            T* z = direct ? y : spare.data();
            p->run(x, z, f, workspace<T, kFftSlots + 3>(p->reals()),
                   workspace<C, kFftSlots + 0>(p->complexes()), One{});
            if (flip) {
                for (std::int64_t k = 0; k < n; ++k) {
                    y[k] = z[n - 1 - k];
                }
            } else if (reverse) {
                for (std::int64_t k = 0; k < n; ++k) {
                    y[k] = k % 2 == 0 ? z[k] : -z[k];
                }
            }
            if (out_end >= 0) {
                y[out_end] /= root2;
            }
            if (both) {
                y[n - 1] /= root2;
            }
        });
        return;
    }
    std::int64_t width = line_width(g, n, sizeof(T));
    if (kernel_of(s) == kDct2 && !s.sine && in_end < 0 && g.length == n && width <= 64) {
        // DCT-II reads the lines into the kernel's even/odd order and writes the results to
        // them directly, without the interleaved copies of the general path.
        each_line_block(g, width, n, [&](const LineBlock& b) {
            std::int64_t w = b.width;
            const T* from = src + b.start(g, n);
            T* to = dst + b.start(g, n);
            std::int64_t step = LineBlock::step(g, n);
            auto load = [&](std::int64_t j, T* row) {
                const T* v = from + j * g.inner;
                for (std::int64_t l = 0; l < w; ++l) {
                    row[l] = v[l * step];
                }
            };
            auto store = [&](std::int64_t k, const T* row) {
                T* v = to + k * g.inner;
                for (std::int64_t l = 0; l < w; ++l) {
                    v[l * step] = k == out_end ? row[l] / root2 : row[l];
                }
            };
            p->dct2_lines(load, store, f, workspace<T, kFftSlots + 3>(p->reals() * width),
                          workspace<C, kFftSlots + 0>(p->complexes() * width), w);
        });
        return;
    }
    each_line_block(g, width, n, [&](const LineBlock& b) {
        std::int64_t w = b.width;
        auto x = workspace<T, kFftSlots + 1>(n * width);
        auto y = workspace<T, kFftSlots + 2>(n * width);
        gather(src, g, g.length, b, n, x.data(), reverse);
        if (flip) {
            for (std::int64_t j = 1; j < n; j += 2) {
                for (std::int64_t l = j * w; l < (j + 1) * w; ++l) {
                    x[l] = -x[l];
                }
            }
        }
        auto weight = [&](std::int64_t j) {
            for (std::int64_t l = j * w; l < (j + 1) * w; ++l) {
                x[l] *= root2;
            }
        };
        if (in_end >= 0) {
            weight(reverse ? n - 1 - in_end : in_end);
        }
        if (both) {
            weight(n - 1);
        }
        p->run(x, y, f, workspace<T, kFftSlots + 3>(p->reals() * width),
               workspace<C, kFftSlots + 0>(p->complexes() * width), w);
        if (flip) {
            // y_k = z_(n-1-k): the rows in reverse order.
            for (std::int64_t k = 0; k < n / 2; ++k) {
                std::swap_ranges(y + k * w, y + (k + 1) * w, y + (n - 1 - k) * w);
            }
        }
        scatter(y.data(), dst, g, n, b, [&](std::int64_t k, T v) {
            if (reverse && k % 2 == 1) {
                v = -v;
            }
            if (k == out_end) {
                v /= root2;
            }
            if (both && k == n - 1) {
                v /= root2;
            }
            return v;
        });
    });
}

} // namespace

NDArray trig(const NDArray& x_in, const AxesSpec& spec, Norm norm, int type, bool sine,
             bool inverse) {
    const char* function = sine ? (inverse ? "idst" : "dst") : (inverse ? "idct" : "dct");
    if (type < 1 || type > 4) {
        throw ValueError(std::string(function) + ": unknown type " + std::to_string(type) +
                         "; use 1, 2, 3 or 4");
    }
    bool complex = is_complex(x_in.dtype());
    bool single = is_single(x_in.dtype());
    DType d = complex ? (single ? DType::Complex64 : DType::Complex128)
                      : (single ? DType::Float32 : DType::Float64);
    // The inverse of type 2 is type 3 and the reverse; types 1 and 4 are their own inverses.
    RowSpec rs{inverse && (type == 2 || type == 3) ? 5 - type : type, sine, norm == Norm::Ortho, 1};
    NDArray x = x_in;
    WarningFlags ignored;
    if (spec.axes.empty()) {
        return cast(x, d, ignored);
    }
    bool first = true;
    for (std::size_t i : last_axis_first(spec)) {
        int axis = spec.axes[i];
        std::int64_t n = length_for(spec, i, x);
        if (!sine && type == 1 && n < 2) {
            throw ValueError(std::string(function) + ": type 1 needs a length of at least 2, got " +
                             std::to_string(n) + "; give n of at least 2 or use another type");
        }
        // The norm of a transform of 2 N' points: N' is n - 1 for DCT-I, n + 1 for DST-I, n
        // otherwise.
        std::int64_t logical = type == 1 ? (sine ? n + 1 : n - 1) : n;
        rs.scale = norm_factor(norm, 2 * logical, inverse);
        // Copies and temporaries of this call are transformed in place when the length stays.
        NDArray src = contiguous_as(x, d);
        bool in_place =
            (!first || src.data() != x.data()) && src.shape()[static_cast<std::size_t>(axis)] == n;
        NDArray dst = in_place ? src : NDArray::allocate(d, with_length(x, axis, n));
        Lines g = lines_of(src.shape(), axis);
        if (!in_place && src.shape()[static_cast<std::size_t>(axis)] == n && copy_first(g)) {
            copy_bytes(src.data(), dst.data(), src.size() * src.itemsize());
            src = dst;
        }
        if (complex) {
            // The real and imaginary parts are lines of a real array with a trailing axis of 2.
            g.inner *= 2;
        }
        if (single) {
            trig_lines(reinterpret_cast<const float*>(src.data()),
                       reinterpret_cast<float*>(dst.data()), g, n, rs);
        } else {
            trig_lines(reinterpret_cast<const double*>(src.data()),
                       reinterpret_cast<double*>(dst.data()), g, n, rs);
        }
        x = dst;
        first = false;
    }
    return x;
}

} // namespace pyst::fft

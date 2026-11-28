// SPDX-License-Identifier: MIT
/**
 * @file
 * DCT and DST of types I to IV and their inverses (docs/design/fft.md section 4): every kernel
 * reduces to a real or complex FFT with O(n) twiddles before and after.
 */

#include <cmath>
#include <complex>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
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
            for (std::int64_t k = 0; k <= n / 2; ++k) {
                post_[static_cast<std::size_t>(k)] = narrow(unit_root(k, 4 * n));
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

    std::int64_t reals() const { return reals_; }
    std::int64_t complexes() const { return complexes_; }

    /** y = f kernel(x) for contiguous x and y of length n; `r` and `c` hold reals() and
     * complexes() values. */
    void run(const T* x, T* y, T f, T* r, C* c) const {
        std::int64_t n = n_;
        const T f2 = 2 * f;
        switch (kernel_) {
        case kDct1: {
            // The real FFT of the even extension x_0 .. x_(n-1), x_(n-2) .. x_1.
            for (std::int64_t j = 0; j < n; ++j) {
                r[j] = x[j];
            }
            for (std::int64_t j = 1; j < n - 1; ++j) {
                r[2 * (n - 1) - j] = x[j];
            }
            real_->forward(r, c, c + n);
            for (std::int64_t k = 0; k < n; ++k) {
                y[k] = c[k].real() * f;
            }
            break;
        }
        case kDst1: {
            // The real FFT of the odd extension 0, x, 0, -reversed x.
            std::int64_t m = 2 * (n + 1);
            r[0] = T(0);
            r[n + 1] = T(0);
            for (std::int64_t j = 0; j < n; ++j) {
                r[j + 1] = x[j];
                r[m - 1 - j] = -x[j];
            }
            real_->forward(r, c, c + n + 2);
            for (std::int64_t k = 0; k < n; ++k) {
                y[k] = -c[k + 1].imag() * f;
            }
            break;
        }
        case kDct2: {
            // v = x_0, x_2, ..., then the odd entries reversed; y_k = 2 Re(w^k V_k), w =
            // e^(-iπ/2n).
            std::int64_t even = (n + 1) / 2;
            for (std::int64_t j = 0; j < even; ++j) {
                r[j] = x[2 * j];
            }
            for (std::int64_t j = 0; j < n / 2; ++j) {
                r[n - 1 - j] = x[2 * j + 1];
            }
            std::int64_t h = n / 2;
            real_->forward(r, c, c + h + 1);
            for (std::int64_t k = 0; k <= h; ++k) {
                y[k] = f2 * mul_real(post_[static_cast<std::size_t>(k)], c[k]);
            }
            for (std::int64_t k = h + 1; k < n; ++k) {
                // w^k = -i conj(w^(n-k)) and V_k = conj(V_(n-k)).
                y[k] = f2 * mul_real(std::conj(post_[static_cast<std::size_t>(n - k)]) * C(0, -1),
                                     std::conj(c[n - k]));
            }
            break;
        }
        case kDct3: {
            // The inverse of the DCT-II steps: V_k = conj(w^k) (x_k - i x_(n-k)), then the
            // unnormalized inverse real FFT and the even/odd reordering.
            std::int64_t h = n / 2;
            for (std::int64_t k = 0; k <= h; ++k) {
                T b = k == 0 ? T(0) : x[n - k];
                c[k] = mul(std::conj(post_[static_cast<std::size_t>(k)]), C(x[k], -b));
            }
            real_->inverse(c, r, c + h + 1);
            std::int64_t even = (n + 1) / 2;
            for (std::int64_t j = 0; j < even; ++j) {
                y[2 * j] = r[j] * f;
            }
            for (std::int64_t j = 0; j < n / 2; ++j) {
                y[2 * j + 1] = r[n - 1 - j] * f;
            }
            break;
        }
        default:
            if (n % 2 == 0) {
                // t_j = (x_(2j) + i x_(n-1-2j)) e^(-iπ(4j+1)/4n), T = DFT_(n/2)(t),
                // u_k = T_k e^(-iπk/n): y_(2k) = 2 Re u_k, y_(n-1-2k) = -2 Im u_k.
                std::int64_t h = n / 2;
                for (std::int64_t j = 0; j < h; ++j) {
                    c[j] = mul(C(x[2 * j], x[n - 1 - 2 * j]), pre_[static_cast<std::size_t>(j)]);
                }
                complex_->execute(c, c + h, false, c + 2 * h);
                for (std::int64_t k = 0; k < h; ++k) {
                    C u = mul(c[h + k], post_[static_cast<std::size_t>(k)]);
                    y[2 * k] = f2 * u.real();
                    y[n - 1 - 2 * k] = -f2 * u.imag();
                }
            } else {
                for (std::int64_t j = 0; j < n; ++j) {
                    c[j] = pre_[static_cast<std::size_t>(j)] * x[j];
                }
                for (std::int64_t j = n; j < 2 * n; ++j) {
                    c[j] = C(0);
                }
                complex_->execute(c, c, false, c + 2 * n);
                for (std::int64_t k = 0; k < n; ++k) {
                    y[k] = f2 * mul_real(post_[static_cast<std::size_t>(k)], c[k]);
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

    int kernel_;
    std::int64_t n_;
    std::int64_t reals_ = 0;
    std::int64_t complexes_ = 0;
    std::shared_ptr<const RealPlan<T>> real_;
    std::shared_ptr<const Plan<T>> complex_;
    std::vector<C> pre_;
    std::vector<C> post_;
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
            return {0, 0}; // both ends; handled with the last index in apply_row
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

/** One row: x (stride sx) to y (stride sy), both of length n. */
template <class T>
void apply_row(const TrigPlan<T>& p, const RowSpec& s, std::int64_t n, const T* x, std::int64_t sx,
               T* y, std::int64_t sy) {
    using C = std::complex<T>;
    thread_local std::vector<T> a;
    thread_local std::vector<T> b;
    thread_local std::vector<T> r;
    thread_local std::vector<C> c;
    if (static_cast<std::int64_t>(a.size()) < n) {
        a.resize(static_cast<std::size_t>(n));
        b.resize(static_cast<std::size_t>(n));
    }
    if (static_cast<std::int64_t>(r.size()) < p.reals()) {
        r.resize(static_cast<std::size_t>(p.reals()));
    }
    if (static_cast<std::int64_t>(c.size()) < p.complexes()) {
        c.resize(static_cast<std::size_t>(p.complexes()));
    }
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
    const T* src = x;
    if (sx != 1 || flip || reverse || in_end >= 0) {
        T* d = a.data();
        if (reverse) {
            for (std::int64_t j = 0; j < n; ++j) {
                d[n - 1 - j] = x[j * sx];
            }
        } else {
            for (std::int64_t j = 0; j < n; ++j) {
                d[j] = x[j * sx];
            }
        }
        if (flip) {
            for (std::int64_t j = 1; j < n; j += 2) {
                d[j] = -d[j];
            }
        }
        if (in_end >= 0) {
            d[reverse ? n - 1 - in_end : in_end] *= root2;
        }
        if (both) {
            d[n - 1] *= root2;
        }
        src = d;
    }
    auto f = static_cast<T>(s.scale);
    bool direct = sy == 1 && !flip && !reverse;
    T* dst = direct ? y : b.data();
    p.run(src, dst, f, r.data(), c.data());
    if (!direct) {
        if (flip) {
            for (std::int64_t k = 0; k < n; ++k) {
                y[k * sy] = dst[n - 1 - k];
            }
        } else if (reverse) {
            for (std::int64_t k = 0; k < n; ++k) {
                y[k * sy] = k % 2 == 0 ? dst[k] : -dst[k];
            }
        } else {
            for (std::int64_t k = 0; k < n; ++k) {
                y[k * sy] = dst[k];
            }
        }
    }
    if (out_end >= 0) {
        y[out_end * sy] /= root2;
    }
    if (both) {
        y[(n - 1) * sy] /= root2;
    }
}

int kernel_of(const RowSpec& s) {
    if (s.sine && s.type == 1) {
        return kDst1;
    }
    return s.type; // DST-II, III and IV use DCT-II, III and IV
}

template <class T>
void trig_rows(const NDArray& src, const NDArray& dst, std::int64_t n, const RowSpec& s,
               bool complex) {
    if (dst.size() == 0) {
        return;
    }
    auto p = trig_plan<T>(kernel_of(s), n);
    const T* in = reinterpret_cast<const T*>(src.data());
    T* out = reinterpret_cast<T*>(dst.data());
    std::int64_t parts = complex ? 2 : 1;
    std::int64_t width = n * parts;
    each_row(dst.size() / n, n, [&](std::int64_t row) {
        for (std::int64_t part = 0; part < parts; ++part) {
            apply_row(*p, s, n, in + row * width + part, parts, out + row * width + part, parts);
        }
    });
}

} // namespace

NDArray trig(const NDArray& x_in, const AxesSpec& spec, Norm norm, int type, bool sine,
             bool inverse) {
    const char* function = sine ? (inverse ? "idst" : "dst") : (inverse ? "idct" : "dct");
    if (type < 1 || type > 4) {
        throw ValueError(std::string(function) + ": type must be 1, 2, 3 or 4, got " +
                         std::to_string(type));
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
    for (std::size_t i = 0; i < spec.axes.size(); ++i) {
        int axis = spec.axes[i];
        std::int64_t n = length_for(spec, i, x);
        if (!sine && type == 1 && n < 2) {
            throw ValueError(std::string(function) + ": type 1 needs a length of at least 2, got " +
                             std::to_string(n));
        }
        // N' of the scaling: n - 1 for DCT-I, n + 1 for DST-I, n otherwise.
        std::int64_t logical = type == 1 ? (sine ? n + 1 : n - 1) : n;
        double two_n = 2.0 * static_cast<double>(logical);
        if (norm == Norm::Ortho) {
            rs.scale = 1.0 / std::sqrt(two_n);
        } else if ((norm == Norm::Backward) == inverse) {
            rs.scale = 1.0 / two_n;
        } else {
            rs.scale = 1.0;
        }
        NDArray src = rows_view(x, axis, n, d);
        NDArray dst = NDArray::allocate(d, src.shape());
        if (single) {
            trig_rows<float>(src, dst, n, rs, complex);
        } else {
            trig_rows<double>(src, dst, n, rs, complex);
        }
        x = restore(dst, axis);
    }
    return x;
}

} // namespace pyst::fft

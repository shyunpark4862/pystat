// SPDX-License-Identifier: MIT
/**
 * @file
 * Complex FFT plans: factorization, twiddle tables, the Stockham stages and Bluestein's
 * algorithm (docs/design/fft.md section 2).
 */

#include "fft/plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>

#include "special/approx.hpp"
#include "special/complex_dd.hpp"

namespace pyst::fft {

namespace {

// Prime factors above this go to Bluestein's algorithm, whose cost is three transforms of a
// length of at least 2n - 1 points with factors 2, 3 and 5.
constexpr std::int64_t kLargestRadix = 61;

std::vector<int> factorize(std::int64_t n, bool& large_prime) {
    std::vector<int> f;
    large_prime = false;
    while (n % 8 == 0) {
        f.push_back(8);
        n /= 8;
    }
    while (n % 4 == 0) {
        f.push_back(4);
        n /= 4;
    }
    while (n % 2 == 0) {
        f.push_back(2);
        n /= 2;
    }
    for (std::int64_t p = 3; p * p <= n; p += 2) {
        while (n % p == 0) {
            if (p > kLargestRadix) {
                large_prime = true;
            }
            f.push_back(static_cast<int>(p));
            n /= p;
        }
    }
    if (n > 1) {
        if (n > kLargestRadix) {
            large_prime = true;
        } else {
            f.push_back(static_cast<int>(n));
        }
    }
    return f;
}

/** Estimated cost of a Stockham transform of length m with factors 2, 3 and 5 only (relative
 * time per point of each radix pass, measured on the reference machine), or -1 otherwise. */
double stockham_cost(std::int64_t m) {
    double cost = 0;
    while (m % 8 == 0) {
        cost += 2.0;
        m /= 8;
    }
    while (m % 4 == 0) {
        cost += 1.3;
        m /= 4;
    }
    while (m % 2 == 0) {
        cost += 1.0;
        m /= 2;
    }
    while (m % 3 == 0) {
        cost += 1.4;
        m /= 3;
    }
    while (m % 5 == 0) {
        cost += 2.0;
        m /= 5;
    }
    return m == 1 ? cost : -1;
}

/** The convolution length of Bluestein's algorithm: of the lengths >= n with factors 2, 3 and
 * 5, the one of least estimated cost. The power of two at or above n bounds the search. */
std::int64_t smooth_length(std::int64_t n) {
    std::int64_t best = 1;
    while (best < n) {
        best *= 2;
    }
    double best_cost = static_cast<double>(best) * stockham_cost(best);
    for (std::int64_t m = n; m < best; ++m) {
        double c = stockham_cost(m);
        if (c > 0 && static_cast<double>(m) * c < best_cost) {
            best_cost = static_cast<double>(m) * c;
            best = m;
        }
    }
    return best;
}

template <class T>
std::complex<T> narrow(std::complex<double> z) {
    return {static_cast<T>(z.real()), static_cast<T>(z.imag())};
}

/** Complex product without the inf/nan recovery of the library operator, which compiles to a
 * call; FFT data is finite or its result is meaningless anyway. */
template <class C>
inline C mul(C a, C b) {
    return C(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
}

template <class T, int N>
struct Ext;
template <>
struct Ext<float, 2> {
    typedef float type __attribute__((ext_vector_type(2)));
};
template <>
struct Ext<float, 4> {
    typedef float type __attribute__((ext_vector_type(4)));
};
template <>
struct Ext<double, 2> {
    typedef double type __attribute__((ext_vector_type(2)));
};

/**
 * L complex values of precision T in one vector register, interleaved (re, im, re, im ...): the
 * stages run on L consecutive q at once. Every operation acts lane by lane.
 */
template <class T, int L>
struct Pack {
    using E = typename Ext<T, 2 * L>::type;
    static constexpr int lanes = L;
    E v;

    static Pack load(const std::complex<T>* p) {
        Pack r;
        std::memcpy(&r.v, p, sizeof(E));
        return r;
    }
    /** (-1, 1, -1, 1 ...). */
    static E alternate() {
        if constexpr (L == 1) {
            return E{T(-1), T(1)};
        } else {
            return E{T(-1), T(1), T(-1), T(1)};
        }
    }
    E swapped() const {
        if constexpr (L == 1) {
            return __builtin_shufflevector(v, v, 1, 0);
        } else {
            return __builtin_shufflevector(v, v, 1, 0, 3, 2);
        }
    }
    friend Pack operator+(Pack a, Pack b) { return {a.v + b.v}; }
    friend Pack operator-(Pack a, Pack b) { return {a.v - b.v}; }
    friend Pack operator*(Pack a, T c) { return {a.v * c}; }
    Pack& operator+=(Pack b) {
        v += b.v;
        return *this;
    }
};

template <class T, int L>
inline void store(std::complex<T>* p, Pack<T, L> x) {
    std::memcpy(p, &x.v, sizeof(x.v));
}

/** i z (sign +1) or -i z (sign -1). */
template <class T, int L>
inline Pack<T, L> rotate(Pack<T, L> z, T sign) {
    return {z.swapped() * (Pack<T, L>::alternate() * sign)};
}

/** A twiddle factor w broadcast to the lanes: (re w, re w ...) and (-im w, im w ...). */
template <class T, int L>
struct Twiddle {
    using E = typename Pack<T, L>::E;
    E re;
    E im;
    Twiddle() = default;
    explicit Twiddle(std::complex<T> w)
        : re(E{} + w.real()), im(Pack<T, L>::alternate() * w.imag()) {}
};

/** z times the twiddle w, or z itself in a stage whose twiddles are all 1 (the last). */
template <bool Tw, class T, int L>
inline Pack<T, L> twiddle(Pack<T, L> z, const Twiddle<T, L>& w) {
    if constexpr (Tw) {
        return {z.v * w.re + z.swapped() * w.im};
    } else {
        return z;
    }
}

/**
 * One Stockham stage of radix R (2, 3, 4 or 5): for p < m, q < s, the R values
 * src[q + s (p + t m)] are transformed and written, times the twiddles w^(p u), to
 * dst[q + s (R p + u)]. `sign` is -1 forward, +1 inverse.
 */
template <class V, bool Tw, int R, class C, class T>
void stage_small(const C* __restrict src, C* __restrict dst, std::int64_t m, std::int64_t s,
                 const C* tw, T sign) {
    for (std::int64_t p = 0; p < m; ++p) {
        Twiddle<T, V::lanes> w[R > 1 ? R - 1 : 1];
        for (int u = 1; u < R; ++u) {
            w[u - 1] = Twiddle<T, V::lanes>(tw[p * (R - 1) + (u - 1)]);
        }
        const C* in = src + s * p;
        C* out = dst + s * R * p;
        for (std::int64_t q = 0; q < s; q += V::lanes) {
            if constexpr (R == 2) {
                V a0 = V::load(in + q);
                V a1 = V::load(in + q + s * m);
                store(out + q, a0 + a1);
                store(out + q + s, twiddle<Tw>(a0 - a1, w[0]));
            } else if constexpr (R == 3) {
                const T h = static_cast<T>(0.86602540378443864676); // √3 / 2
                V a0 = V::load(in + q);
                V a1 = V::load(in + q + s * m);
                V a2 = V::load(in + q + 2 * s * m);
                V t1 = a1 + a2;
                V m1 = a0 - t1 * T(0.5);
                V m2 = rotate(a1 - a2, sign) * h;
                store(out + q, a0 + t1);
                store(out + q + s, twiddle<Tw>(m1 + m2, w[0]));
                store(out + q + 2 * s, twiddle<Tw>(m1 - m2, w[1]));
            } else if constexpr (R == 4) {
                V a0 = V::load(in + q);
                V a1 = V::load(in + q + s * m);
                V a2 = V::load(in + q + 2 * s * m);
                V a3 = V::load(in + q + 3 * s * m);
                V t0 = a0 + a2;
                V t1 = a0 - a2;
                V t2 = a1 + a3;
                V t3 = rotate(a1 - a3, sign);
                store(out + q, t0 + t2);
                store(out + q + s, twiddle<Tw>(t1 + t3, w[0]));
                store(out + q + 2 * s, twiddle<Tw>(t0 - t2, w[1]));
                store(out + q + 3 * s, twiddle<Tw>(t1 - t3, w[2]));
            } else {
                const T c1 = static_cast<T>(0.30901699437494742410);  // cos 2π/5
                const T c2 = static_cast<T>(-0.80901699437494742410); // cos 4π/5
                const T s1 = static_cast<T>(0.95105651629515357212);  // sin 2π/5
                const T s2 = static_cast<T>(0.58778525229247312917);  // sin 4π/5
                V a0 = V::load(in + q);
                V a1 = V::load(in + q + s * m);
                V a2 = V::load(in + q + 2 * s * m);
                V a3 = V::load(in + q + 3 * s * m);
                V a4 = V::load(in + q + 4 * s * m);
                V t1 = a1 + a4;
                V t2 = a2 + a3;
                V t3 = a1 - a4;
                V t4 = a2 - a3;
                V m1 = a0 + t1 * c1 + t2 * c2;
                V m2 = a0 + t1 * c2 + t2 * c1;
                V n1 = rotate(t3 * s1 + t4 * s2, sign);
                V n2 = rotate(t3 * s2 - t4 * s1, sign);
                store(out + q, a0 + t1 + t2);
                store(out + q + s, twiddle<Tw>(m1 + n1, w[0]));
                store(out + q + 2 * s, twiddle<Tw>(m2 + n2, w[1]));
                store(out + q + 3 * s, twiddle<Tw>(m2 - n2, w[2]));
                store(out + q + 4 * s, twiddle<Tw>(m1 - n1, w[3]));
            }
        }
    }
}

/** The DFT of 4 values in place (sign -1 forward, +1 inverse). */
template <class V, class T>
inline void dft4(V& a0, V& a1, V& a2, V& a3, T sign) {
    V t0 = a0 + a2;
    V t1 = a0 - a2;
    V t2 = a1 + a3;
    V t3 = rotate(a1 - a3, sign);
    a0 = t0 + t2;
    a1 = t1 + t3;
    a2 = t0 - t2;
    a3 = t1 - t3;
}

/** A Stockham stage of radix 8: two DFTs of 4 points joined by the eighth roots of unity. */
template <class V, bool Tw, class C, class T>
void stage8(const C* __restrict src, C* __restrict dst, std::int64_t m, std::int64_t s, const C* tw,
            T sign) {
    const T h = static_cast<T>(0.70710678118654752440); // 1 / √2
    for (std::int64_t p = 0; p < m; ++p) {
        Twiddle<T, V::lanes> w[7];
        for (int u = 0; u < 7; ++u) {
            w[u] = Twiddle<T, V::lanes>(tw[p * 7 + u]);
        }
        const C* in = src + s * p;
        C* out = dst + s * 8 * p;
        std::int64_t sm = s * m;
        for (std::int64_t q = 0; q < s; q += V::lanes) {
            V e0 = V::load(in + q);
            V o0 = V::load(in + q + sm);
            V e1 = V::load(in + q + 2 * sm);
            V o1 = V::load(in + q + 3 * sm);
            V e2 = V::load(in + q + 4 * sm);
            V o2 = V::load(in + q + 5 * sm);
            V e3 = V::load(in + q + 6 * sm);
            V o3 = V::load(in + q + 7 * sm);
            dft4(e0, e1, e2, e3, sign);
            dft4(o0, o1, o2, o3, sign);
            // o_u times ω_8^u: (1 + sign i)/√2, sign i, (-1 + sign i)/√2.
            o1 = (o1 + rotate(o1, sign)) * h;
            o2 = rotate(o2, sign);
            o3 = (rotate(o3, sign) - o3) * h;
            store(out + q, e0 + o0);
            store(out + q + s, twiddle<Tw>(e1 + o1, w[0]));
            store(out + q + 2 * s, twiddle<Tw>(e2 + o2, w[1]));
            store(out + q + 3 * s, twiddle<Tw>(e3 + o3, w[2]));
            store(out + q + 4 * s, twiddle<Tw>(e0 - o0, w[3]));
            store(out + q + 5 * s, twiddle<Tw>(e1 - o1, w[4]));
            store(out + q + 6 * s, twiddle<Tw>(e2 - o2, w[5]));
            store(out + q + 7 * s, twiddle<Tw>(e3 - o3, w[6]));
        }
    }
}

/** A Stockham stage of radix 7 in real arithmetic, by the symmetric pairs a_k ± a_(7-k). */
template <class V, bool Tw, class C, class T>
void stage7(const C* __restrict src, C* __restrict dst, std::int64_t m, std::int64_t s, const C* tw,
            T sign) {
    const T c1 = static_cast<T>(0.62348980185873353053);  // cos 2π/7
    const T c2 = static_cast<T>(-0.22252093395631440429); // cos 4π/7
    const T c3 = static_cast<T>(-0.90096886790241912624); // cos 6π/7
    const T s1 = static_cast<T>(0.78183148246802980871) * sign;
    const T s2 = static_cast<T>(0.97492791218182360702) * sign;
    const T s3 = static_cast<T>(0.43388373911755812048) * sign;
    std::int64_t sm = s * m;
    for (std::int64_t p = 0; p < m; ++p) {
        Twiddle<T, V::lanes> w[6];
        for (int u = 0; u < 6; ++u) {
            w[u] = Twiddle<T, V::lanes>(tw[p * 6 + u]);
        }
        const C* in = src + s * p;
        C* out = dst + s * 7 * p;
        for (std::int64_t q = 0; q < s; q += V::lanes) {
            V a0 = V::load(in + q);
            V x1 = V::load(in + q + sm);
            V x2 = V::load(in + q + 2 * sm);
            V x3 = V::load(in + q + 3 * sm);
            V x4 = V::load(in + q + 4 * sm);
            V x5 = V::load(in + q + 5 * sm);
            V x6 = V::load(in + q + 6 * sm);
            V t1 = x1 + x6;
            V t2 = x2 + x5;
            V t3 = x3 + x4;
            V d1 = x1 - x6;
            V d2 = x2 - x5;
            V d3 = x3 - x4;
            store(out + q, a0 + t1 + t2 + t3);
            V r1 = a0 + t1 * c1 + t2 * c2 + t3 * c3;
            V r2 = a0 + t1 * c2 + t2 * c3 + t3 * c1;
            V r3 = a0 + t1 * c3 + t2 * c1 + t3 * c2;
            // i sign (d1 sin θ1 + ...): the sines of 2π u k / 7 for k = 1, 2, 3.
            V i1 = d1 * s1 + d2 * s2 + d3 * s3;
            V i2 = d1 * s2 - d2 * s3 - d3 * s1;
            V i3 = d1 * s3 - d2 * s1 + d3 * s2;
            V j1 = rotate(i1, T(1));
            V j2 = rotate(i2, T(1));
            V j3 = rotate(i3, T(1));
            store(out + q + s, twiddle<Tw>(r1 + j1, w[0]));
            store(out + q + 2 * s, twiddle<Tw>(r2 + j2, w[1]));
            store(out + q + 3 * s, twiddle<Tw>(r3 + j3, w[2]));
            store(out + q + 4 * s, twiddle<Tw>(r3 - j3, w[3]));
            store(out + q + 5 * s, twiddle<Tw>(r2 - j2, w[4]));
            store(out + q + 6 * s, twiddle<Tw>(r1 - j1, w[5]));
        }
    }
}

/**
 * A Stockham stage of an odd radix R known at compile time, by the symmetric pairs
 * a_k ± a_(R-k): about R²/2 real multiplications per point instead of 2 R². `cs` holds
 * cos(2π j/R) and `sn` sin(2π j/R) for j < R.
 */
template <class V, bool Tw, int R, class C, class T>
void stage_odd(const C* __restrict src, C* __restrict dst, std::int64_t m, std::int64_t s,
               const C* tw, T sign, const T* cs, const T* sn) {
    constexpr int H = (R - 1) / 2;
    std::int64_t sm = s * m;
    T c[H][H];
    T d[H][H];
    for (int u = 1; u <= H; ++u) {
        for (int k = 1; k <= H; ++k) {
            c[u - 1][k - 1] = cs[u * k % R];
            d[u - 1][k - 1] = sn[u * k % R];
        }
    }
    for (std::int64_t p = 0; p < m; ++p) {
        Twiddle<T, V::lanes> w[R - 1];
        for (int u = 0; u < R - 1; ++u) {
            w[u] = Twiddle<T, V::lanes>(tw[p * (R - 1) + u]);
        }
        const C* in = src + s * p;
        C* out = dst + s * R * p;
        for (std::int64_t q = 0; q < s; q += V::lanes) {
            V a0 = V::load(in + q);
            V sum[H];
            V dif[H];
            V total = a0;
            for (int k = 1; k <= H; ++k) {
                V x = V::load(in + q + k * sm);
                V y = V::load(in + q + (R - k) * sm);
                sum[k - 1] = x + y;
                dif[k - 1] = x - y;
                total += sum[k - 1];
            }
            store(out + q, total);
            for (int u = 1; u <= H; ++u) {
                V re = a0;
                V im{};
                for (int k = 1; k <= H; ++k) {
                    re += sum[k - 1] * c[u - 1][k - 1];
                    im += dif[k - 1] * d[u - 1][k - 1];
                }
                V rot = rotate(im, sign);
                store(out + q + u * s, twiddle<Tw>(re + rot, w[u - 1]));
                store(out + q + (R - u) * s, twiddle<Tw>(re - rot, w[R - u - 1]));
            }
        }
    }
}

/** A Stockham stage of an odd radix r known only at run time (up to kLargestRadix), by the same
 * symmetric pairs as stage_odd. */
template <class V, bool Tw, class C, class T>
void stage_generic(const C* __restrict src, C* __restrict dst, int r, std::int64_t m,
                   std::int64_t s, const C* tw, T sign, const T* cs, const T* sn) {
    const int h = (r - 1) / 2;
    std::int64_t sm = s * m;
    V sum[kLargestRadix / 2];
    V dif[kLargestRadix / 2];
    for (std::int64_t p = 0; p < m; ++p) {
        Twiddle<T, V::lanes> w[kLargestRadix - 1];
        for (int u = 0; u < r - 1; ++u) {
            w[u] = Twiddle<T, V::lanes>(tw[p * (r - 1) + u]);
        }
        const C* in = src + s * p;
        C* out = dst + s * r * p;
        for (std::int64_t q = 0; q < s; q += V::lanes) {
            V a0 = V::load(in + q);
            V total = a0;
            for (int k = 1; k <= h; ++k) {
                V x = V::load(in + q + k * sm);
                V y = V::load(in + q + (r - k) * sm);
                sum[k - 1] = x + y;
                dif[k - 1] = x - y;
                total += sum[k - 1];
            }
            store(out + q, total);
            for (int u = 1; u <= h; ++u) {
                V re = a0;
                V im{};
                int idx = 0;
                for (int k = 1; k <= h; ++k) {
                    idx += u;
                    if (idx >= r) {
                        idx -= r;
                    }
                    re += sum[k - 1] * cs[idx];
                    im += dif[k - 1] * sn[idx];
                }
                V rot = rotate(im, sign);
                store(out + q + u * s, twiddle<Tw>(re + rot, w[u - 1]));
                store(out + q + (r - u) * s, twiddle<Tw>(re - rot, w[r - u - 1]));
            }
        }
    }
}

std::mutex cache_mutex;

template <class T>
std::map<std::int64_t, std::shared_ptr<const Plan<T>>>& cache() {
    static std::map<std::int64_t, std::shared_ptr<const Plan<T>>> c;
    return c;
}

} // namespace

std::complex<double> unit_root(std::int64_t j, std::int64_t n) {
    std::int64_t r = ((j % n) + n) % n;
    // exp(-2πi r / n) with the angle 2π r / n formed in double-double.
    special::DD fraction = special::DD{2.0 * static_cast<double>(r), 0.0} / static_cast<double>(n);
    special::DD s{0.0, 0.0};
    special::DD c{0.0, 0.0};
    special::sincos_dd(special::kPiDd * fraction, s, c);
    return {special::to_double(c), -special::to_double(s)};
}

template <class T>
Plan<T>::Plan(std::int64_t n) : n_(n) {
    if (n <= 1) {
        return;
    }
    bool large = false;
    std::vector<int> factors = factorize(n, large);
    if (large) {
        bluestein_ = true;
        m_ = smooth_length(2 * n - 1);
        inner_ = plan<T>(m_);
        chirp_.resize(static_cast<std::size_t>(n));
        for (std::int64_t k = 0; k < n; ++k) {
            // exp(-πi k² / n) = unit_root(k² mod 2n, 2n), with k² formed exactly.
            auto k2 = static_cast<__int128>(k) * k % (2 * static_cast<__int128>(n));
            chirp_[static_cast<std::size_t>(k)] =
                narrow<T>(unit_root(static_cast<std::int64_t>(k2), 2 * n));
        }
        // The kernel conj(chirp) on indices -(n-1) .. n-1 of a circular buffer of m points.
        std::vector<C> b(static_cast<std::size_t>(m_), C(0));
        for (std::int64_t k = 0; k < n; ++k) {
            C w = std::conj(chirp_[static_cast<std::size_t>(k)]);
            b[static_cast<std::size_t>(k)] = w;
            if (k > 0) {
                b[static_cast<std::size_t>(m_ - k)] = w;
            }
        }
        kernel_.resize(static_cast<std::size_t>(m_));
        std::vector<C> scratch(static_cast<std::size_t>(inner_->work_size()));
        inner_->execute(b.data(), kernel_.data(), false, scratch.data());
        work_ = 2 * m_ + inner_->work_size();
        return;
    }
    std::int64_t s = 1;
    std::int64_t rest = n;
    for (int r : factors) {
        Stage st;
        st.radix = r;
        st.m = rest / r;
        st.s = s;
        std::int64_t len = st.m * r;
        st.twiddle.resize(static_cast<std::size_t>(st.m * (r - 1)));
        for (std::int64_t p = 0; p < st.m; ++p) {
            for (int u = 1; u < r; ++u) {
                st.twiddle[static_cast<std::size_t>(p * (r - 1) + (u - 1))] =
                    narrow<T>(unit_root(p * u, len));
            }
        }
        st.inverse.resize(st.twiddle.size());
        for (std::size_t i = 0; i < st.twiddle.size(); ++i) {
            st.inverse[i] = std::conj(st.twiddle[i]);
        }
        if (r > 5 && r != 8) {
            st.cs.resize(static_cast<std::size_t>(r));
            st.sn.resize(static_cast<std::size_t>(r));
            for (int t = 0; t < r; ++t) {
                std::complex<double> z = unit_root(t, r); // exp(-2πi t/r)
                st.cs[static_cast<std::size_t>(t)] = static_cast<T>(z.real());
                st.sn[static_cast<std::size_t>(t)] = static_cast<T>(-z.imag());
            }
        }
        stages_.push_back(std::move(st));
        s *= r;
        rest /= r;
    }
    work_ = n;
}

template <class T>
template <class V, bool Tw>
void Plan<T>::run_pack(const Stage& st, const C* src, C* dst, const C* tw, T sign) {
    switch (st.radix) {
    case 2:
        stage_small<V, Tw, 2>(src, dst, st.m, st.s, tw, sign);
        break;
    case 3:
        stage_small<V, Tw, 3>(src, dst, st.m, st.s, tw, sign);
        break;
    case 4:
        stage_small<V, Tw, 4>(src, dst, st.m, st.s, tw, sign);
        break;
    case 5:
        stage_small<V, Tw, 5>(src, dst, st.m, st.s, tw, sign);
        break;
    case 7:
        stage7<V, Tw>(src, dst, st.m, st.s, tw, sign);
        break;
    case 8:
        stage8<V, Tw>(src, dst, st.m, st.s, tw, sign);
        break;
    case 11:
        stage_odd<V, Tw, 11>(src, dst, st.m, st.s, tw, sign, st.cs.data(), st.sn.data());
        break;
    case 13:
        stage_odd<V, Tw, 13>(src, dst, st.m, st.s, tw, sign, st.cs.data(), st.sn.data());
        break;
    default:
        stage_generic<V, Tw>(src, dst, st.radix, st.m, st.s, tw, sign, st.cs.data(), st.sn.data());
        break;
    }
}

template <class T>
template <bool Tw>
void Plan<T>::run_stage(const Stage& st, const C* src, C* dst, const C* tw, T sign) {
    // Single precision runs two values per register where the stride allows.
    if constexpr (sizeof(T) == 4) {
        if (st.s % 2 == 0) {
            run_pack<Pack<T, 2>, Tw>(st, src, dst, tw, sign);
            return;
        }
    }
    run_pack<Pack<T, 1>, Tw>(st, src, dst, tw, sign);
}

template <class T>
void Plan<T>::stockham(const C* in, C* out, bool inverse, C* work) const {
    std::int64_t n = n_;
    std::size_t count = stages_.size();
    T sign = inverse ? T(1) : T(-1);
    // Stages alternate between `out` and `work`. The first reads `in` directly and is aimed so
    // that the last one writes `out`, unless `in` is `out`: then it is first copied to `work`.
    const C* src = in;
    C* dst = count % 2 == 1 ? out : work;
    if (in == out) {
        std::copy(in, in + n, work);
        src = work;
        dst = out;
    }
    for (std::size_t si = 0; si < count; ++si) {
        const Stage& st = stages_[si];
        const C* tw = inverse ? st.inverse.data() : st.twiddle.data();
        if (st.m == 1) {
            run_stage<false>(st, src, dst, tw, sign);
        } else {
            run_stage<true>(st, src, dst, tw, sign);
        }
        src = dst;
        dst = dst == out ? work : out;
    }
    if (src != out) {
        std::copy(src, src + n, out);
    }
}

template <class T>
void Plan<T>::execute(const C* in, C* out, bool inverse, C* work) const {
    std::int64_t n = n_;
    if (n == 0) {
        return;
    }
    if (n == 1) {
        out[0] = in[0];
        return;
    }
    if (!bluestein_) {
        stockham(in, out, inverse, work);
        return;
    }
    // Bluestein: X_j = w_j sum_k (x_k w_k) conj(w_(j-k)), a circular convolution of m points.
    C* a = work;
    C* fa = work + m_;
    C* inner_work = work + 2 * m_;
    for (std::int64_t k = 0; k < n; ++k) {
        C xk = inverse ? std::conj(in[k]) : in[k];
        a[k] = mul(xk, chirp_[static_cast<std::size_t>(k)]);
    }
    std::fill(a + n, a + m_, C(0));
    inner_->execute(a, fa, false, inner_work);
    for (std::int64_t k = 0; k < m_; ++k) {
        fa[k] = mul(fa[k], kernel_[static_cast<std::size_t>(k)]);
    }
    inner_->execute(fa, a, true, inner_work);
    T scale = T(1) / static_cast<T>(m_);
    for (std::int64_t j = 0; j < n; ++j) {
        C v = mul(a[j], chirp_[static_cast<std::size_t>(j)]) * scale;
        out[j] = inverse ? std::conj(v) : v;
    }
}

template <class T>
std::shared_ptr<const Plan<T>> plan(std::int64_t n) {
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = cache<T>().find(n);
        if (it != cache<T>().end()) {
            return it->second;
        }
    }
    // Built outside the lock: a Bluestein plan asks for its inner plan.
    auto made = std::make_shared<const Plan<T>>(n);
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto [it, inserted] = cache<T>().emplace(n, made);
    return it->second;
}

template <class T>
RealPlan<T>::RealPlan(std::int64_t n) : n_(n) {
    if (n % 2 == 1) {
        complex_ = plan<T>(n);
        work_ = n + complex_->work_size();
        return;
    }
    std::int64_t h = n / 2;
    complex_ = plan<T>(h);
    twiddle_.resize(static_cast<std::size_t>(h + 1));
    for (std::int64_t k = 0; k <= h; ++k) {
        twiddle_[static_cast<std::size_t>(k)] = narrow<T>(unit_root(k, n));
    }
    work_ = h + complex_->work_size();
}

template <class T>
void RealPlan<T>::forward(const T* in, C* out, C* work) const {
    std::int64_t n = n_;
    if (n % 2 == 1) {
        for (std::int64_t j = 0; j < n; ++j) {
            work[j] = C(in[j], T(0));
        }
        complex_->execute(work, work, false, work + n);
        std::copy(work, work + n / 2 + 1, out);
        return;
    }
    // z_j = x_(2j) + i x_(2j+1); with Z its transform of length h, the even and odd halves are
    // E_k = (Z_k + conj Z_(h-k)) / 2 and O_k = (Z_k - conj Z_(h-k)) / 2i, X_k = E_k + w^k O_k.
    std::int64_t h = n / 2;
    complex_->execute(reinterpret_cast<const C*>(in), out, false, work);
    C z0 = out[0];
    out[0] = C(z0.real() + z0.imag(), T(0));
    out[h] = C(z0.real() - z0.imag(), T(0));
    for (std::int64_t k = 1; 2 * k <= h; ++k) {
        std::int64_t j = h - k;
        C a = out[k];
        C b = std::conj(out[j]);
        C e = (a + b) * T(0.5);
        C d = (a - b) * T(0.5);
        C o(d.imag(), -d.real()); // d / i
        C wo = mul(o, twiddle_[static_cast<std::size_t>(k)]);
        out[k] = e + wo;
        // E_(h-k) = conj E_k, O_(h-k) = conj O_k and w^(h-k) = -conj w^k.
        if (j != k) {
            out[j] = std::conj(e - wo);
        }
    }
}

template <class T>
void RealPlan<T>::inverse(const C* in, T* out, C* work) const {
    std::int64_t n = n_;
    if (n % 2 == 1) {
        std::int64_t h = n / 2;
        work[0] = C(in[0].real(), T(0));
        for (std::int64_t k = 1; k <= h; ++k) {
            work[k] = in[k];
            work[n - k] = std::conj(in[k]);
        }
        complex_->execute(work, work, true, work + n);
        for (std::int64_t j = 0; j < n; ++j) {
            out[j] = work[j].real();
        }
        return;
    }
    // Z_k = (X_k + conj X_(h-k)) + i (X_k - conj X_(h-k)) conj(w^k), whose inverse transform of
    // length h is n (x_(2j) + i x_(2j+1)).
    std::int64_t h = n / 2;
    C x0(in[0].real(), T(0));
    C xh(in[h].real(), T(0));
    for (std::int64_t k = 0; k < h; ++k) {
        C a = k == 0 ? x0 : in[k];
        C b = std::conj(k == 0 ? xh : in[h - k]);
        C d = mul(a - b, std::conj(twiddle_[static_cast<std::size_t>(k)]));
        work[k] = (a + b) + C(-d.imag(), d.real());
    }
    complex_->execute(work, reinterpret_cast<C*>(out), true, work + h);
}

template <class T>
std::shared_ptr<const RealPlan<T>> real_plan(std::int64_t n) {
    static std::mutex mutex;
    static std::map<std::int64_t, std::shared_ptr<const RealPlan<T>>> cached;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = cached.find(n);
        if (it != cached.end()) {
            return it->second;
        }
    }
    auto made = std::make_shared<const RealPlan<T>>(n);
    std::lock_guard<std::mutex> lock(mutex);
    return cached.emplace(n, made).first->second;
}

template class Plan<float>;
template class Plan<double>;
template std::shared_ptr<const Plan<float>> plan<float>(std::int64_t);
template std::shared_ptr<const Plan<double>> plan<double>(std::int64_t);

} // namespace pyst::fft

namespace pyst::fft {
template class RealPlan<float>;
template class RealPlan<double>;
template std::shared_ptr<const RealPlan<float>> real_plan<float>(std::int64_t);
template std::shared_ptr<const RealPlan<double>> real_plan<double>(std::int64_t);
} // namespace pyst::fft

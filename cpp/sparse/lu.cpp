// SPDX-License-Identifier: MIT
/**
 * @file
 * Sparse LU factorization with partial pivoting (Gilbert and Peierls, "Sparse partial pivoting in
 * time proportional to arithmetic operations", 1988) after a fill-reducing column ordering
 * (docs/design/sparse.md section 7).
 *
 * Column k of the result solves L x = a[:, q[k]] by a sparse triangular solve whose pattern is
 * the reach of a's pattern in the graph of L; the pivot is the entry of largest magnitude among
 * the rows not yet pivoted (the smallest row index among ties). Serial, so the result does not
 * depend on the thread count.
 *
 * LuParts, in the order of the saved state: Lp (int64, n + 1), Li (int32, pivot positions), Lx
 * (the strictly lower entries of the unit lower factor), Up, Ui, Ux (upper factor by columns, the
 * diagonal last in each column), pinv (int32: row i of a is pivot position pinv[i]), q (int32:
 * the column of a eliminated at each position, or empty for the analysis's column ordering,
 * which this column-by-column factorization keeps). The factor's values are empty.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <vector>

#include "array/cast.hpp"
#include "base/error.hpp"
#include "sparse/factor.hpp"
#include "sparse/factor_detail.hpp"

namespace pyst::sparse::detail {

namespace {

template <class T>
NDArray to_ndarray(const std::vector<T>& v, DType d) {
    NDArray a = NDArray::allocate(d, {static_cast<std::int64_t>(v.size())});
    if (!v.empty()) {
        std::memcpy(a.data(), v.data(), v.size() * sizeof(T));
    }
    return a;
}

template <class T>
const T* data_of(const NDArray& a) {
    return reinterpret_cast<const T*>(a.data());
}

template <class T>
void factor_columns(const SparseMatrix& a, const T* av, const std::vector<std::int32_t>& q,
                    Factor& out, const char* function) {
    std::int64_t n = a.rows;
    const std::int64_t* ap = a.ptr();
    const std::int32_t* ai = a.idx();
    std::vector<std::int64_t> Lp{0}, Up{0};
    std::vector<std::int32_t> Li, Ui;
    std::vector<T> Lx, Ux;
    Li.reserve(u(a.nnz() * 2));
    Ui.reserve(u(a.nnz() * 2));
    Lx.reserve(u(a.nnz() * 2));
    Ux.reserve(u(a.nnz() * 2));
    std::vector<std::int32_t> pinv(u(n), -1);
    std::vector<T> x(u(n), T{});
    std::vector<std::int64_t> mark(u(n), -1);
    std::vector<std::int32_t> reach(u(n));
    std::vector<std::int32_t> stack(u(n));
    std::vector<std::int64_t> cursor(u(n));
    for (std::int64_t k = 0; k < n; ++k) {
        std::int64_t col = q[u(k)];
        // Reach of the column's rows in the graph of L (depth-first, topological order).
        std::int64_t top = n;
        for (std::int64_t t = ap[col]; t < ap[col + 1]; ++t) {
            std::int64_t start = ai[t];
            if (mark[u(start)] == k) {
                continue;
            }
            std::int64_t head = 0;
            stack[0] = static_cast<std::int32_t>(start);
            mark[u(start)] = k;
            std::int64_t J0 = pinv[u(start)];
            cursor[0] = J0 >= 0 ? Lp[u(J0)] : 0;
            while (head >= 0) {
                std::int64_t j = stack[u(head)];
                std::int64_t J = pinv[u(j)];
                bool descended = false;
                if (J >= 0) {
                    for (std::int64_t& c = cursor[u(head)]; c < Lp[u(J + 1)]; ++c) {
                        std::int64_t i = Li[u(c)];
                        if (mark[u(i)] != k) {
                            mark[u(i)] = k;
                            ++c;
                            ++head;
                            stack[u(head)] = static_cast<std::int32_t>(i);
                            std::int64_t Ji = pinv[u(i)];
                            cursor[u(head)] = Ji >= 0 ? Lp[u(Ji)] : 0;
                            descended = true;
                            break;
                        }
                    }
                }
                if (!descended) {
                    reach[u(--top)] = static_cast<std::int32_t>(j);
                    --head;
                }
            }
        }
        // x = L \ a[:, col] on the reach.
        for (std::int64_t t = ap[col]; t < ap[col + 1]; ++t) {
            x[u(ai[t])] = av[t];
        }
        for (std::int64_t r = top; r < n; ++r) {
            std::int64_t j = reach[u(r)];
            std::int64_t J = pinv[u(j)];
            if (J < 0) {
                continue;
            }
            T xj = x[u(j)];
            if (xj == T{}) {
                continue;
            }
            for (std::int64_t t = Lp[u(J)]; t < Lp[u(J + 1)]; ++t) {
                x[u(Li[u(t)])] -= Lx[u(t)] * xj;
            }
        }
        // The pivot: largest magnitude among unpivoted rows, smallest row index among ties.
        std::int64_t ipiv = -1;
        lp::Real<T> best = -1;
        for (std::int64_t r = top; r < n; ++r) {
            std::int64_t i = reach[u(r)];
            if (pinv[u(i)] >= 0) {
                continue;
            }
            lp::Real<T> m = std::abs(x[u(i)]);
            if (m > best || (m == best && i < ipiv)) {
                best = m;
                ipiv = i;
            }
        }
        if (ipiv < 0 || !(best > 0)) {
            throw LinAlgError(std::string(function) + ": the matrix is singular (column " +
                              std::to_string(col) + " has no nonzero pivot after elimination)" +
                              "; it has no unique solution, so for a least-squares solution use "
                              "iterative_least_squares");
        }
        T pivot = x[u(ipiv)];
        for (std::int64_t r = top; r < n; ++r) {
            std::int64_t i = reach[u(r)];
            std::int64_t I = pinv[u(i)];
            if (I >= 0) {
                Ui.push_back(static_cast<std::int32_t>(I));
                Ux.push_back(x[u(i)]);
            } else if (i != ipiv) {
                Li.push_back(static_cast<std::int32_t>(i));
                Lx.push_back(x[u(i)] / pivot);
            }
            x[u(i)] = T{};
        }
        Ui.push_back(static_cast<std::int32_t>(k));
        Ux.push_back(pivot);
        Up.push_back(static_cast<std::int64_t>(Ui.size()));
        Lp.push_back(static_cast<std::int64_t>(Li.size()));
        pinv[u(ipiv)] = static_cast<std::int32_t>(k);
    }
    for (std::int32_t& i : Li) {
        i = pinv[u(i)];
    }
    out.values = NDArray::allocate(out.dtype, {0});
    out.parts = LuParts{.Lp = to_ndarray(Lp, DType::Int64),
                        .Li = to_ndarray(Li, DType::Int32),
                        .Lx = to_ndarray(Lx, out.dtype),
                        .Up = to_ndarray(Up, DType::Int64),
                        .Ui = to_ndarray(Ui, DType::Int32),
                        .Ux = to_ndarray(Ux, out.dtype),
                        .pinv = to_ndarray(pinv, DType::Int32),
                        .q = NDArray::allocate(DType::Int32, {0})};
}

template <class T, class B>
void solve_typed(const Factor& f, B* y, std::int64_t k, bool transpose) {
    std::int64_t n = f.rows;
    const LuParts& parts = std::get<LuParts>(f.parts);
    const std::int64_t* Lp = data_of<std::int64_t>(parts.Lp);
    const std::int32_t* Li = data_of<std::int32_t>(parts.Li);
    const T* Lx = data_of<T>(parts.Lx);
    const std::int64_t* Up = data_of<std::int64_t>(parts.Up);
    const std::int32_t* Ui = data_of<std::int32_t>(parts.Ui);
    const T* Ux = data_of<T>(parts.Ux);
    auto row = [&](std::int64_t i) {
        return y + i * k;
    };
    if (k == 1) {
        // One right-hand side: the same operations in the same order, without the loop over
        // columns of y.
        if (!transpose) {
            for (std::int64_t c = 0; c < n; ++c) {
                B yc = y[c];
                for (std::int64_t t = Lp[c]; t < Lp[c + 1]; ++t) {
                    y[Li[t]] -= widen<B>(Lx[t]) * yc;
                }
            }
            for (std::int64_t c = n - 1; c >= 0; --c) {
                B yc = y[c] / widen<B>(Ux[Up[c + 1] - 1]);
                y[c] = yc;
                for (std::int64_t t = Up[c]; t < Up[c + 1] - 1; ++t) {
                    y[Ui[t]] -= widen<B>(Ux[t]) * yc;
                }
            }
            return;
        }
        for (std::int64_t c = 0; c < n; ++c) {
            B yc = y[c];
            for (std::int64_t t = Up[c]; t < Up[c + 1] - 1; ++t) {
                yc -= widen<B>(Ux[t]) * y[Ui[t]];
            }
            y[c] = yc / widen<B>(Ux[Up[c + 1] - 1]);
        }
        for (std::int64_t c = n - 1; c >= 0; --c) {
            B yc = y[c];
            for (std::int64_t t = Lp[c]; t < Lp[c + 1]; ++t) {
                yc -= widen<B>(Lx[t]) * y[Li[t]];
            }
            y[c] = yc;
        }
        return;
    }
    if (!transpose) {
        for (std::int64_t c = 0; c < n; ++c) {
            const B* yc = row(c);
            for (std::int64_t t = Lp[c]; t < Lp[c + 1]; ++t) {
                B v = widen<B>(Lx[t]);
                B* yi = row(Li[t]);
                for (std::int64_t s = 0; s < k; ++s) {
                    yi[s] -= v * yc[s];
                }
            }
        }
        for (std::int64_t c = n - 1; c >= 0; --c) {
            B* yc = row(c);
            B d = widen<B>(Ux[Up[c + 1] - 1]);
            for (std::int64_t s = 0; s < k; ++s) {
                yc[s] /= d;
            }
            for (std::int64_t t = Up[c]; t < Up[c + 1] - 1; ++t) {
                B v = widen<B>(Ux[t]);
                B* yi = row(Ui[t]);
                for (std::int64_t s = 0; s < k; ++s) {
                    yi[s] -= v * yc[s];
                }
            }
        }
        return;
    }
    // a^T: U^T w = z forward, then L^T v = w backward.
    for (std::int64_t c = 0; c < n; ++c) {
        B* yc = row(c);
        for (std::int64_t t = Up[c]; t < Up[c + 1] - 1; ++t) {
            B v = widen<B>(Ux[t]);
            const B* yi = row(Ui[t]);
            for (std::int64_t s = 0; s < k; ++s) {
                yc[s] -= v * yi[s];
            }
        }
        B d = widen<B>(Ux[Up[c + 1] - 1]);
        for (std::int64_t s = 0; s < k; ++s) {
            yc[s] /= d;
        }
    }
    for (std::int64_t c = n - 1; c >= 0; --c) {
        B* yc = row(c);
        for (std::int64_t t = Lp[c]; t < Lp[c + 1]; ++t) {
            B v = widen<B>(Lx[t]);
            const B* yi = row(Li[t]);
            for (std::int64_t s = 0; s < k; ++s) {
                yc[s] -= v * yi[s];
            }
        }
    }
}

/** +1 or -1: the parity of a permutation. */
double parity(const std::int32_t* p, std::int64_t n) {
    std::vector<char> seen(u(n), 0);
    double sign = 1;
    for (std::int64_t i = 0; i < n; ++i) {
        if (seen[u(i)]) {
            continue;
        }
        std::int64_t len = 0;
        for (std::int64_t j = i; !seen[u(j)]; j = p[j]) {
            seen[u(j)] = 1;
            ++len;
        }
        if (len % 2 == 0) {
            sign = -sign;
        }
    }
    return sign;
}

} // namespace

void lu_numeric(Factor& out, const SparseMatrix& a_in, const char* function) {
    if (lu_multifrontal(out, a_in)) {
        return;
    }
    SparseMatrix a = a_in.csr ? asformat(a_in, false) : a_in;
    WarningFlags ignored;
    NDArray vals = a.data.dtype() == out.dtype ? a.data : cast(a.data, out.dtype, ignored);
    visit_float(out.dtype, [&]<class T>() {
        factor_columns<T>(a, data_of<T>(vals), out.symbolic->perm, out, function);
    });
}

void lu_solve(const Factor& f, NDArray& work, std::int64_t k, bool transpose) {
    visit_float(f.dtype, [&]<class T>() {
        visit_float(work.dtype(), [&]<class B>() {
            if constexpr ((kIsComplex<B> || !kIsComplex<T>) &&
                          sizeof(lp::Real<B>) >= sizeof(lp::Real<T>)) {
                solve_typed<T, B>(f, reinterpret_cast<B*>(work.data()), k, transpose);
            }
        });
    });
}

void lu_logdet(const Factor& f, double& logabs, std::complex<double>& phase) {
    std::int64_t n = f.rows;
    logabs = 0;
    const LuParts& parts = std::get<LuParts>(f.parts);
    const std::int32_t* q =
        parts.q.size() == n ? data_of<std::int32_t>(parts.q) : f.symbolic->perm.data();
    phase = parity(data_of<std::int32_t>(parts.pinv), n) * parity(q, n);
    visit_float(f.dtype, [&]<class T>() {
        const std::int64_t* Up = data_of<std::int64_t>(parts.Up);
        const T* Ux = data_of<T>(parts.Ux);
        for (std::int64_t c = 0; c < n; ++c) {
            T d = Ux[Up[c + 1] - 1];
            double m = static_cast<double>(std::abs(d));
            logabs += std::log(m);
            if constexpr (kIsComplex<T>) {
                phase *= std::complex<double>(static_cast<double>(d.real()) / m,
                                              static_cast<double>(d.imag()) / m);
            } else {
                phase *= d < T(0) ? -1.0 : 1.0;
            }
        }
    });
}

std::int64_t lu_nnz(const Factor& f) {
    const LuParts& parts = std::get<LuParts>(f.parts);
    return parts.Li.size() + parts.Ui.size();
}

} // namespace pyst::sparse::detail

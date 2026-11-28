// SPDX-License-Identifier: MIT
/**
 * @file
 * The `pystat.linalg` submodule: argument checking, ConditioningWarning, named-tuple results.
 */

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "array/cast.hpp"
#include "array/ndarray.hpp"
#include "array/reduce.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"
#include "linalg/linalg.hpp"
#include "linalg/partial.hpp"
#include "sparse/factor.hpp"
#include "sparse/matrix.hpp"
#include "sparse/oneshot.hpp"
#include "sparse/structure.hpp"

namespace pyst::bind {

namespace {

namespace la = pyst::linalg;

NDArray array_arg(nb::handle value, const char* function, const char* name) {
    if (!nb::isinstance<NDArray>(value)) {
        throw TypeError(std::string(function) + ": expected pystat.ndarray for '" + name +
                        "', got " + nb::type_name(value.type()).c_str() + array_hint(value, name));
    }
    return nb::cast<NDArray>(value);
}

bool flag(nb::handle value, const char* function, const char* parameter) {
    if (!PyBool_Check(value.ptr())) {
        throw TypeError(std::string(function) + ": '" + parameter + "' must be True or False");
    }
    return value.ptr() == Py_True;
}

/** An array result, or a Python scalar for shape (). */
nb::object result(const NDArray& a) {
    return a.ndim() == 0 ? first_to_python(a) : nb::cast(a);
}

/** Build a named tuple of pystat.linalg.results. */
template <class... Args>
nb::object named(const char* cls, Args&&... args) {
    return nb::module_::import_("pystat.linalg.results").attr(cls)(std::forward<Args>(args)...);
}

void warn_conditioning(
    const char* function, const la::Conditioning& c,
    const char* what =
        "matrices were nearly singular (smallest reciprocal condition number %.2g)") {
    if (c.nearly_singular == 0) {
        return;
    }
    char text[200];
    std::snprintf(text, sizeof(text), what, c.smallest);
    WarningFlags flags;
    flags.add(Warning::Conditioning, c.nearly_singular);
    flags.total = c.total;
    std::array<WarningText, kNumWarnings> t{};
    t[static_cast<std::size_t>(Warning::Conditioning)] = {text,
                                                          "and the results may be inaccurate"};
    emit_warnings(function, flags, t);
}

/** An optional relative tolerance: None gives -1 (the default), otherwise a number >= 0. */
double rtol_arg(nb::handle value, const char* function) {
    if (value.is_none()) {
        return -1.0;
    }
    if (!PyFloat_Check(value.ptr()) && !PyLong_Check(value.ptr())) {
        throw TypeError(std::string(function) + ": 'rtol' must be a number or None");
    }
    double r = nb::cast<double>(value);
    if (!(r >= 0)) {
        throw ValueError(std::string(function) + ": 'rtol' must be non-negative");
    }
    return r;
}

/** ord of matrix_norm and cond: 1, 2, inf, "fro" or "nuc". */
la::MatrixOrd matrix_ord(nb::handle value, const char* function) {
    if (nb::isinstance<nb::str>(value)) {
        std::string s = nb::cast<std::string>(value);
        if (s == "fro") {
            return la::MatrixOrd::Fro;
        }
        if (s == "nuc") {
            return la::MatrixOrd::Nuc;
        }
    } else if (!PyBool_Check(value.ptr()) &&
               (PyFloat_Check(value.ptr()) || PyLong_Check(value.ptr()))) {
        double v = nb::cast<double>(value);
        if (v == 1) {
            return la::MatrixOrd::One;
        }
        if (v == 2) {
            return la::MatrixOrd::Two;
        }
        if (std::isinf(v) && v > 0) {
            return la::MatrixOrd::Inf;
        }
    }
    throw ValueError(std::string(function) + ": ord must be 1, 2, inf, \"fro\" or \"nuc\"");
}

/** A (first, last) or (low, high) pair, or None. */
bool pair_arg(nb::handle value, const char* function, const char* parameter, double& first,
              double& second) {
    if (value.is_none()) {
        return false;
    }
    if (!nb::isinstance<nb::tuple>(value) || nb::len(value) != 2) {
        throw TypeError(std::string(function) + ": '" + parameter + "' must be a pair or None");
    }
    nb::tuple t = nb::borrow<nb::tuple>(value);
    first = nb::cast<double>(t[0]);
    second = nb::cast<double>(t[1]);
    return true;
}

} // namespace

/** The shift-invert operator (a - sigma I)^-1 of a sparse or dense square matrix. */
la::Operator shift_invert(nb::handle a, std::complex<double> sigma, bool hermitian,
                          const char* function) {
    la::Operator op;
    bool complex_shift = sigma.imag() != 0;
    if (is_sparse(a)) {
        sparse::SparseMatrix m = nb::cast<sparse::SparseMatrix>(a);
        if (m.rows != m.cols) {
            throw ValueError(std::string(function) + ": a must be square");
        }
        DType d = m.dtype() == DType::Complex64 || m.dtype() == DType::Complex128 || complex_shift
                      ? DType::Complex128
                      : DType::Float64;
        NDArray diag = NDArray::allocate(d, {m.rows});
        if (d == DType::Complex128) {
            std::fill_n(reinterpret_cast<std::complex<double>*>(diag.data()), m.rows, sigma);
        } else {
            std::fill_n(reinterpret_cast<double*>(diag.data()), m.rows, sigma.real());
        }
        NDArray off = NDArray::allocate(DType::Int64, {1}, true);
        sparse::SparseMatrix shift = sparse::from_diagonals(diag, off, m.rows, m.cols, m.csr);
        nb::object shifted = sparse_binary(Binary::Subtract, a, nb::cast(shift), function);
        sparse::Factor f = sparse::factorize(nb::cast<sparse::SparseMatrix>(shifted),
                                             hermitian ? "ldlt" : "lu", "default", function);
        op.rows = op.cols = m.rows;
        op.dtype = f.dtype;
        op.realize = [f](DType d, bool) {
            return solve_map(f.rows, d,
                             [f](const NDArray& x) { return sparse::factor_solve(f, x, false); });
        };
        return op;
    }
    if (nb::isinstance<NDArray>(a)) {
        NDArray m = nb::cast<NDArray>(a);
        if (m.ndim() != 2 || m.shape()[0] != m.shape()[1]) {
            throw ValueError(std::string(function) + ": a must be a square matrix");
        }
        std::int64_t n = m.shape()[0];
        bool cx = m.dtype() == DType::Complex64 || m.dtype() == DType::Complex128 || complex_shift;
        WarningFlags ignored;
        NDArray shifted = cast(m, cx ? DType::Complex128 : DType::Float64, ignored);
        if (shifted.data() == m.data()) {
            shifted = shifted.copy();
        }
        for (std::int64_t i = 0; i < n; ++i) {
            char* p = shifted.data() + i * shifted.strides()[0] + i * shifted.strides()[1];
            if (cx) {
                *reinterpret_cast<std::complex<double>*>(p) -= sigma;
            } else {
                *reinterpret_cast<double*>(p) -= sigma.real();
            }
        }
        NDArray lu, unused, perm;
        la::lu(shifted, true, lu, unused, perm);
        op.rows = op.cols = n;
        op.dtype = shifted.dtype();
        op.realize = [lu, perm, n](DType d, bool) {
            return solve_map(
                n, d, [lu, perm](const NDArray& x) { return la::lu_solve(lu, perm, x, false); });
        };
        return op;
    }
    throw TypeError(std::string(function) +
                    ": shift-invert (sigma) needs a sparse matrix or a dense array; a "
                    "LinearOperator can be inverted by the caller and passed without sigma");
}

DType precision_of(nb::handle a) {
    if (is_sparse(a)) {
        return nb::cast<const sparse::SparseMatrix&>(a).dtype();
    }
    if (nb::isinstance<NDArray>(a)) {
        return nb::cast<NDArray>(a).dtype();
    }
    return dtype_arg(a.attr("dtype"), "partial", "dtype");
}

void warn_not_converged(const char* function, std::int64_t failed, std::int64_t total) {
    if (failed == 0) {
        return;
    }
    nb::object warning = nb::module_::import_("pystat.warnings").attr("ConvergenceWarning");
    std::string message = std::string(function) + ": " + std::to_string(failed) + " of " +
                          std::to_string(total) +
                          " matrices did not converge in max_iter restarts; the result holds "
                          "the last Ritz approximations";
    if (PyErr_WarnEx(warning.ptr(), message.c_str(), 1) != 0) {
        throw nb::python_error();
    }
}

std::size_t u(std::int64_t i) {
    return static_cast<std::size_t>(i);
}

/** Run f on each matrix of a dense stack (or once for other operands) and stack the parts. */
template <class F>
nb::object each_matrix(nb::handle a, const char* function, F f) {
    if (nb::isinstance<NDArray>(a) && nb::cast<NDArray>(a).ndim() > 2) {
        NDArray x = nb::cast<NDArray>(a);
        Shape lead(x.shape().begin(), x.shape().begin() + (x.ndim() - 2));
        std::int64_t count = 1;
        for (std::int64_t e : lead) {
            count *= e;
        }
        std::int64_t rows = x.shape()[u(x.ndim() - 2)], cols = x.shape().back();
        NDArray flat = x.reshaped({count, rows, cols});
        std::vector<std::vector<NDArray>> parts;
        std::vector<bool> ok;
        for (std::int64_t b = 0; b < count; ++b) {
            NDArray m = flat.with_geometry(flat.offset() + b * flat.strides()[0],
                                           {flat.shape()[1], flat.shape()[2]},
                                           {flat.strides()[1], flat.strides()[2]});
            auto [arrays, converged] = f(nb::cast(m));
            parts.push_back(arrays);
            ok.push_back(converged);
        }
        std::vector<NDArray> stacked;
        for (std::size_t q = 0; q < parts[0].size(); ++q) {
            Shape s = lead;
            const Shape& one = parts[0][q].shape();
            s.insert(s.end(), one.begin(), one.end());
            NDArray out = NDArray::allocate(parts[0][q].dtype(), s);
            std::int64_t bytes = parts[0][q].size() * parts[0][q].itemsize();
            for (std::int64_t b = 0; b < count; ++b) {
                std::memcpy(out.data() + b * bytes, parts[u(b)][q].data(),
                            static_cast<std::size_t>(bytes));
            }
            stacked.push_back(out);
        }
        NDArray conv = NDArray::allocate(DType::Bool, lead);
        std::int64_t failed = 0;
        for (std::int64_t b = 0; b < count; ++b) {
            reinterpret_cast<bool*>(conv.data())[b] = ok[u(b)];
            failed += ok[u(b)] ? 0 : 1;
        }
        warn_not_converged(function, failed, count);
        return nb::make_tuple(stacked, nb::cast(conv));
    }
    auto [arrays, converged] = f(nb::borrow(a));
    warn_not_converged(function, converged ? 0 : 1, 1);
    return nb::make_tuple(arrays, nb::cast(converged));
}

la::PartialOptions partial_options(std::int64_t k, const std::string& which, nb::handle v0,
                                   nb::handle rtol, nb::handle max_iter, nb::handle rng,
                                   const char* function) {
    la::PartialOptions o;
    o.k = k;
    o.which = which;
    if (!rtol.is_none()) {
        o.tol = nb::cast<double>(rtol);
        if (!(*o.tol > 0)) {
            throw ValueError(std::string(function) + ": rtol must be positive");
        }
    }
    if (!max_iter.is_none()) {
        o.max_iter = index_arg(max_iter, function, "max_iter");
        if (*o.max_iter < 1) {
            throw ValueError(std::string(function) + ": max_iter must be positive");
        }
    }
    if (!v0.is_none()) {
        o.v0 = array_arg(v0, function, "v0");
    }
    o.draws = generator_arg(rng, function).reserve();
    return o;
}

void bind_linalg(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("linalg", "Dense linear algebra.");

    m.def(
        "solve",
        [](nb::handle a, nb::handle b, const std::string& structure, nb::handle transpose,
           nb::handle unit_diagonal) {
            if (is_sparse(a)) {
                return nb::cast(sparse::solve(
                    nb::cast<const sparse::SparseMatrix&>(a), array_arg(b, "solve", "b"),
                    la::parse_structure(structure, "solve"), flag(transpose, "solve", "transpose"),
                    flag(unit_diagonal, "solve", "unit_diagonal")));
            }
            la::Conditioning c;
            NDArray x = la::solve(array_arg(a, "solve", "a"), array_arg(b, "solve", "b"),
                                  la::parse_structure(structure, "solve"),
                                  flag(transpose, "solve", "transpose"),
                                  flag(unit_diagonal, "solve", "unit_diagonal"), c);
            warn_conditioning("solve", c);
            return nb::cast(x);
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("structure") = "general",
        nb::arg("transpose") = false, nb::arg("unit_diagonal") = false,
        "Solve a x = b for square a; `structure` selects the factorization.");
    m.def(
        "inv",
        [](nb::handle a, const std::string& structure) {
            la::Conditioning c;
            NDArray x = la::inv(array_arg(a, "inv", "a"), la::parse_structure(structure, "inv"), c);
            warn_conditioning("inv", c);
            return nb::cast(x);
        },
        nb::arg("a"), nb::kw_only(), nb::arg("structure") = "general",
        "Return the inverse of square a; `structure` selects the factorization.");
    m.def(
        "det", [](nb::handle a) { return result(la::det(array_arg(a, "det", "a"))); }, nb::arg("a"),
        "Return the determinant of square a.");
    m.def(
        "logdet",
        [](nb::handle a) {
            NDArray sign;
            NDArray value;
            if (is_sparse(a)) {
                sparse::logdet(nb::cast<const sparse::SparseMatrix&>(a), sign, value);
                return named("LogDet", result(sign), result(value));
            }
            la::logdet(array_arg(a, "logdet", "a"), sign, value);
            return named("LogDet", result(sign), result(value));
        },
        nb::arg("a"), "Return (sign, logabsdet) of the determinant of square a.");
    m.def(
        "lu",
        [](nb::handle a, nb::handle packed) {
            bool p = flag(packed, "lu", "packed");
            NDArray l;
            NDArray u;
            NDArray perm;
            la::lu(array_arg(a, "lu", "a"), p, l, u, perm);
            if (p) {
                return named("LUPacked", nb::cast(l), nb::cast(perm));
            }
            return named("LU", nb::cast(l), nb::cast(u), nb::cast(perm));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("packed") = false,
        "LU factorization with partial pivoting: a[perm] = l @ u.");
    m.def(
        "lu_solve",
        [](nb::handle lu, nb::handle perm, nb::handle b, nb::handle transpose) {
            return nb::cast(la::lu_solve(
                array_arg(lu, "lu_solve", "lu"), array_arg(perm, "lu_solve", "perm"),
                array_arg(b, "lu_solve", "b"), flag(transpose, "lu_solve", "transpose")));
        },
        nb::arg("lu"), nb::arg("perm"), nb::arg("b"), nb::kw_only(), nb::arg("transpose") = false,
        "Solve a x = b with the packed factor of lu(a, packed=True).");
    m.def(
        "cholesky",
        [](nb::handle a, nb::handle upper, nb::handle pivoting) {
            bool u = flag(upper, "cholesky", "upper");
            NDArray x = array_arg(a, "cholesky", "a");
            if (flag(pivoting, "cholesky", "pivoting")) {
                NDArray c;
                NDArray perm;
                NDArray rank;
                la::cholesky_pivoted(x, u, c, perm, rank);
                return named("CholeskyPivoted", nb::cast(c), nb::cast(perm), result(rank));
            }
            return nb::cast(la::cholesky(x, u));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("upper") = false, nb::arg("pivoting") = false,
        "Cholesky factor of a positive definite a (lower: a = c @ c^H).");
    m.def(
        "cholesky_solve",
        [](nb::handle c, nb::handle b, nb::handle upper) {
            return nb::cast(la::cholesky_solve(array_arg(c, "cholesky_solve", "c"),
                                               array_arg(b, "cholesky_solve", "b"),
                                               flag(upper, "cholesky_solve", "upper")));
        },
        nb::arg("c"), nb::arg("b"), nb::kw_only(), nb::arg("upper") = false,
        "Solve a x = b with the Cholesky factor c of a.");
    m.def(
        "trace",
        [](nb::handle a, std::int64_t offset) {
            if (is_sparse(a)) {
                // The sum of the diagonal, in the dtype of the dense trace.
                const auto& m = nb::cast<const sparse::SparseMatrix&>(a);
                NDArray d = sparse::diagonal(m, offset);
                DType out = la::trace(NDArray::allocate(m.dtype(), {1, 1}, true), 0).dtype();
                ReduceOptions o;
                WarningFlags ignored;
                return result(cast(pyst::reduce(Reduce::Sum, d, o, "trace"), out, ignored));
            }
            return result(la::trace(array_arg(a, "trace", "a"), offset));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("offset") = 0,
        "Return the sum of a diagonal over the last two axes.");
    m.def(
        "qr",
        [](nb::handle a, const std::string& mode, nb::handle pivoting) {
            la::QrMode md = la::QrMode::Reduced;
            if (mode == "complete") {
                md = la::QrMode::Complete;
            } else if (mode == "r") {
                md = la::QrMode::R;
            } else if (mode != "reduced") {
                throw ValueError("qr: mode must be \"reduced\", \"complete\" or \"r\"");
            }
            bool piv = flag(pivoting, "qr", "pivoting");
            NDArray q;
            NDArray r;
            NDArray perm;
            la::qr(array_arg(a, "qr", "a"), md, piv, q, r, perm);
            if (md == la::QrMode::R) {
                return piv ? named("RPivoted", nb::cast(r), nb::cast(perm)) : nb::cast(r);
            }
            return piv ? named("QRPivoted", nb::cast(q), nb::cast(r), nb::cast(perm))
                       : named("QR", nb::cast(q), nb::cast(r));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("mode") = "reduced", nb::arg("pivoting") = false,
        "Householder QR: a = q @ r, or a[:, perm] = q @ r with column pivoting.");
    m.def(
        "svd",
        [](nb::handle a, nb::handle full, nb::handle vectors) {
            bool v = flag(vectors, "svd", "vectors");
            NDArray u;
            NDArray s;
            NDArray vh;
            la::svd(array_arg(a, "svd", "a"), flag(full, "svd", "full"), v, u, s, vh);
            return v ? named("SVD", nb::cast(u), nb::cast(s), nb::cast(vh)) : nb::cast(s);
        },
        nb::arg("a"), nb::kw_only(), nb::arg("full") = false, nb::arg("vectors") = true,
        "Singular value decomposition a = u @ diag(s) @ vh, singular values descending.");
    m.def(
        "eig",
        [](nb::handle a, nb::handle b, nb::handle hermitian, nb::handle vectors,
           nb::handle index_range, nb::handle value_range) {
            bool v = flag(vectors, "eig", "vectors");
            la::EigRange range;
            double x = 0;
            double y = 0;
            if (pair_arg(index_range, "eig", "index_range", x, y)) {
                range.by_index = true;
                range.first = static_cast<std::int64_t>(x);
                range.last = static_cast<std::int64_t>(y);
            }
            if (pair_arg(value_range, "eig", "value_range", x, y)) {
                if (range.by_index) {
                    throw ValueError("eig: give index_range or value_range, not both");
                }
                range.by_value = true;
                range.low = x;
                range.high = y;
            }
            NDArray bb;
            if (!b.is_none()) {
                bb = array_arg(b, "eig", "b");
            }
            NDArray w;
            NDArray vec;
            la::eig(array_arg(a, "eig", "a"), b.is_none() ? nullptr : &bb,
                    flag(hermitian, "eig", "hermitian"), v, range, w, vec);
            return v ? named("Eig", nb::cast(w), nb::cast(vec)) : nb::cast(w);
        },
        nb::arg("a"), nb::arg("b") = nb::none(), nb::kw_only(), nb::arg("hermitian") = false,
        nb::arg("vectors") = true, nb::arg("index_range") = nb::none(),
        nb::arg("value_range") = nb::none(),
        "Eigenvalues w and right eigenvectors (columns of v) of a, or of the pencil (a, b).");
    m.def(
        "least_squares",
        [](nb::handle a, nb::handle b, nb::handle rtol, const std::string& method) {
            if (method != "qr" && method != "svd") {
                throw ValueError("least_squares: method must be \"qr\" or \"svd\"");
            }
            NDArray x;
            NDArray rank;
            if (is_sparse(a)) {
                const auto& m = nb::cast<const sparse::SparseMatrix&>(a);
                if (method != "qr") {
                    throw TypeError("least_squares: method=\"" + method +
                                    "\" is not supported for a sparse matrix, which is solved by "
                                    "sparse QR; convert with pyst.sparse.to_dense(a) for the "
                                    "dense methods");
                }
                if (!rtol.is_none()) {
                    throw TypeError("least_squares: rtol is not supported for a sparse matrix "
                                    "(sparse QR is not rank-revealing); convert with "
                                    "pyst.sparse.to_dense(a) for a rank-revealing solve");
                }
                x = sparse::least_squares(m, array_arg(b, "least_squares", "b"));
                return named("LeastSquares", nb::cast(x), nb::cast(std::min(m.rows, m.cols)));
            }
            la::least_squares(array_arg(a, "least_squares", "a"),
                              array_arg(b, "least_squares", "b"), rtol_arg(rtol, "least_squares"),
                              method == "svd", x, rank);
            return named("LeastSquares", nb::cast(x), result(rank));
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("rtol") = nb::none(),
        nb::arg("method") = "qr",
        "Minimum-norm least-squares solution of a x = b and the effective rank of a.");
    m.def(
        "rank",
        [](nb::handle a, nb::handle rtol, nb::handle hermitian) {
            return result(la::rank(array_arg(a, "rank", "a"), rtol_arg(rtol, "rank"),
                                   flag(hermitian, "rank", "hermitian")));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("rtol") = nb::none(), nb::arg("hermitian") = false,
        "Numerical rank: singular values (|eigenvalues| when Hermitian) above rtol times the "
        "largest.");
    m.def(
        "pinv",
        [](nb::handle a, nb::handle rtol, nb::handle hermitian) {
            return nb::cast(la::pinv(array_arg(a, "pinv", "a"), rtol_arg(rtol, "pinv"),
                                     flag(hermitian, "pinv", "hermitian")));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("rtol") = nb::none(), nb::arg("hermitian") = false,
        "Moore-Penrose pseudo-inverse from the SVD (the eigendecomposition when Hermitian).");
    m.def(
        "matrix_norm",
        [](nb::handle a, nb::handle ord, nb::handle keepdims) {
            if (is_sparse(a)) {
                const auto& m = nb::cast<const sparse::SparseMatrix&>(a);
                la::MatrixOrd o = matrix_ord(ord, "matrix_norm");
                if (o == la::MatrixOrd::Two || o == la::MatrixOrd::Nuc) {
                    throw TypeError("matrix_norm: the 2-norm and the nuclear norm of a sparse "
                                    "matrix need its singular values; use "
                                    "pyst.linalg.partial_svd");
                }
                double v = sparse::matrix_norm(
                    m, o == la::MatrixOrd::One ? 1.0 : std::numeric_limits<double>::infinity(),
                    o == la::MatrixOrd::Fro);
                DType real = m.dtype() == DType::Float32 || m.dtype() == DType::Complex64
                                 ? DType::Float32
                                 : DType::Float64;
                NDArray r = NDArray::allocate(DType::Float64, {});
                *reinterpret_cast<double*>(r.data()) = v;
                WarningFlags ignored;
                r = cast(r, real, ignored);
                if (flag(keepdims, "matrix_norm", "keepdims")) {
                    r = r.reshaped({1, 1});
                }
                return result(r);
            }
            return result(la::matrix_norm(array_arg(a, "matrix_norm", "a"),
                                          matrix_ord(ord, "matrix_norm"),
                                          flag(keepdims, "matrix_norm", "keepdims")));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("ord") = "fro", nb::arg("keepdims") = false,
        "Matrix norm over the last two axes: \"fro\", \"nuc\", or the induced 1, 2 or inf "
        "norm.");
    m.def(
        "vector_norm",
        [](nb::handle x, nb::handle ord, nb::handle axis, nb::handle keepdims) {
            if (PyBool_Check(ord.ptr()) ||
                (!PyFloat_Check(ord.ptr()) && !PyLong_Check(ord.ptr()))) {
                throw TypeError("vector_norm: ord must be a positive number or inf");
            }
            std::vector<int> axes;
            bool all = axis.is_none();
            if (!all) {
                if (nb::isinstance<nb::tuple>(axis)) {
                    for (nb::handle h : nb::borrow<nb::tuple>(axis)) {
                        axes.push_back(static_cast<int>(index_arg(h, "vector_norm", "axis")));
                    }
                } else {
                    axes.push_back(static_cast<int>(index_arg(axis, "vector_norm", "axis")));
                }
            }
            if (is_sparse(x)) {
                const auto& m = nb::cast<const sparse::SparseMatrix&>(x);
                double p = nb::cast<double>(ord);
                if (!(p > 0)) {
                    throw ValueError("vector_norm: ord must be positive (inf for the largest "
                                     "magnitude)");
                }
                std::optional<int> ax;
                if (!all) {
                    std::vector<std::int64_t> raw(axes.begin(), axes.end());
                    std::vector<int> n = normalize_axes(raw, 2, "vector_norm");
                    if (n.size() == 1) {
                        ax = n[0];
                    }
                }
                NDArray r = sparse::vector_norm(m, p, ax);
                if (flag(keepdims, "vector_norm", "keepdims")) {
                    r = r.reshaped(!ax        ? Shape{1, 1}
                                   : *ax == 1 ? Shape{m.rows, 1}
                                              : Shape{1, m.cols});
                }
                return result(r);
            }
            return result(la::vector_norm(array_arg(x, "vector_norm", "x"), nb::cast<double>(ord),
                                          axes, all, flag(keepdims, "vector_norm", "keepdims")));
        },
        nb::arg("x"), nb::kw_only(), nb::arg("ord") = 2, nb::arg("axis") = nb::none(),
        nb::arg("keepdims") = false,
        "Vector p-norm over the given axes (all of them by default); ord=inf gives the largest "
        "magnitude.");
    m.def(
        "cond",
        [](nb::handle a, nb::handle ord, nb::handle estimate) {
            return result(la::cond(array_arg(a, "cond", "a"), matrix_ord(ord, "cond"),
                                   flag(estimate, "cond", "estimate")));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("ord") = 2, nb::arg("estimate") = false,
        "Condition number: from singular values (ord=2), exactly from the inverse (1, inf, "
        "\"fro\"), or the 1-norm estimate after LU (estimate=True).");
    m.def(
        "cross",
        [](nb::handle a, nb::handle b, int axis) {
            return nb::cast(
                la::cross(array_arg(a, "cross", "a"), array_arg(b, "cross", "b"), axis));
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("axis") = -1,
        "Vector products of the 3-vectors along `axis`, broadcasting.");
    m.def(
        "kron",
        [](nb::handle a, nb::handle b) {
            if (is_sparse(a) || is_sparse(b)) {
                if (!is_sparse(a) || !is_sparse(b)) {
                    throw TypeError("kron: sparse and dense matrices do not mix; convert with "
                                    "pyst.sparse.from_dense or pyst.sparse.to_dense");
                }
                return nb::cast(sparse::kron(nb::cast<sparse::SparseMatrix>(a),
                                             nb::cast<sparse::SparseMatrix>(b)));
            }
            return nb::cast(la::kron(array_arg(a, "kron", "a"), array_arg(b, "kron", "b")));
        },
        nb::arg("a"), nb::arg("b"), "Kronecker product of the matrices in the last two axes.");
    m.def(
        "block_diag",
        [](nb::args arrays) {
            bool any_sparse = false;
            for (nb::handle h : arrays) {
                any_sparse = any_sparse || is_sparse(h);
            }
            if (any_sparse) {
                std::vector<sparse::SparseMatrix> parts;
                for (nb::handle h : arrays) {
                    if (!is_sparse(h)) {
                        throw TypeError("block_diag: sparse and dense matrices do not mix; "
                                        "convert with pyst.sparse.from_dense");
                    }
                    parts.push_back(nb::cast<sparse::SparseMatrix>(h));
                }
                return nb::cast(sparse::block_diag(parts));
            }
            std::vector<NDArray> blocks;
            for (nb::handle h : arrays) {
                blocks.push_back(array_arg(h, "block_diag", "arrays"));
            }
            return nb::cast(la::block_diag(blocks));
        },
        "Block-diagonal matrix of the given matrices, leading axes broadcast.");
    m.def(
        "partial_eig",
        [](nb::handle a, nb::handle k, nb::handle hermitian_, nb::handle which_, nb::handle sigma,
           nb::handle v0, nb::handle rtol, nb::handle max_iter, nb::handle rng) {
            const char* name = "partial_eig";
            std::int64_t kk = index_arg(k, name, "k");
            bool hermitian = flag(hermitian_, name, "hermitian");
            if (!which_.is_none() && !sigma.is_none()) {
                throw ValueError("partial_eig: which does not apply with sigma (the eigenvalues "
                                 "nearest sigma are found); give one of them");
            }
            if (!which_.is_none() && !nb::isinstance<nb::str>(which_)) {
                throw TypeError(std::string("partial_eig: expected a str for 'which', got ") +
                                nb::type_name(which_.type()).c_str());
            }
            std::string which = which_.is_none() ? (hermitian ? "largest" : "largest_magnitude")
                                                 : nb::cast<std::string>(which_);
            nb::object out = each_matrix(a, name, [&](nb::handle m) {
                la::PartialOptions o = partial_options(kk, which, v0, rtol, max_iter, rng, name);
                o.precision = precision_of(m);
                la::Operator op;
                if (!sigma.is_none()) {
                    std::complex<double> s = nb::cast<std::complex<double>>(sigma);
                    if (hermitian && s.imag() != 0) {
                        throw ValueError("partial_eig: sigma must be real with hermitian=True");
                    }
                    o.shift_invert = true;
                    o.sigma = s;
                    op = shift_invert(m, s, hermitian, name);
                } else {
                    op = operator_arg(m, name, "a", false);
                }
                la::PartialResult r = without_gil(
                    [&] { return hermitian ? la::partial_eigh(op, o) : la::partial_eig(op, o); });
                WarningFlags ignored;
                DType real = o.precision == DType::Float32 || o.precision == DType::Complex64
                                 ? DType::Float32
                                 : DType::Float64;
                DType vec = r.v.dtype() == DType::Complex128
                                ? (real == DType::Float32 ? DType::Complex64 : DType::Complex128)
                                : real;
                DType wd = r.w.dtype() == DType::Complex128 ? vec : real;
                return std::pair{
                    std::vector<NDArray>{cast(r.w, wd, ignored), cast(r.v, vec, ignored)},
                    r.converged};
            });
            nb::tuple t = nb::borrow<nb::tuple>(out);
            nb::list arrays = nb::borrow<nb::list>(t[0]);
            return named("PartialEig", arrays[0], arrays[1], t[1]);
        },
        nb::arg("a"), nb::arg("k"), nb::kw_only(), nb::arg("hermitian") = false,
        nb::arg("which") = nb::none(), nb::arg("sigma") = nb::none(), nb::arg("v0") = nb::none(),
        nb::arg("rtol") = nb::none(), nb::arg("max_iter") = nb::none(), nb::arg("rng") = nb::none(),
        "k eigenpairs of a matrix or operator: thick-restart Lanczos with hermitian=True (w "
        "ascending; which \"largest\" by default), Krylov-Schur otherwise (the most wanted first; "
        "which \"largest_magnitude\" by default); with sigma, the eigenvalues nearest sigma by "
        "shift-invert. converged means the returned pairs are accurate; for "
        "which=\"smallest_magnitude\" use sigma=0 to be sure no nearer eigenvalue is skipped.");
    m.def(
        "partial_svd",
        [](nb::handle a, nb::handle k, const std::string& method, nb::handle v0, nb::handle rtol,
           nb::handle max_iter, nb::handle oversamples, nb::handle power_iterations,
           nb::handle rng) {
            const char* name = "partial_svd";
            std::int64_t kk = index_arg(k, name, "k");
            if (method != "lanczos" && method != "randomized") {
                throw ValueError(
                    "partial_svd: method must be \"lanczos\" or \"randomized\", got \"" + method +
                    "\"");
            }
            bool randomized = method == "randomized";
            if (!randomized && (!oversamples.is_none() || !power_iterations.is_none())) {
                throw ValueError("partial_svd: oversamples and power_iterations apply to "
                                 "method=\"randomized\" only");
            }
            if (randomized && (!v0.is_none() || !rtol.is_none() || !max_iter.is_none())) {
                throw ValueError("partial_svd: v0, rtol and max_iter apply to "
                                 "method=\"lanczos\" only");
            }
            std::int64_t over =
                oversamples.is_none() ? 10 : index_arg(oversamples, name, "oversamples");
            std::int64_t power = power_iterations.is_none()
                                     ? 2
                                     : index_arg(power_iterations, name, "power_iterations");
            nb::object out = each_matrix(a, name, [&](nb::handle m) {
                la::PartialOptions o =
                    partial_options(kk, "largest", v0, rtol, max_iter, rng, name);
                o.precision = precision_of(m);
                la::Operator op = operator_arg(m, name, "a", false);
                la::PartialResult r =
                    without_gil([&] { return la::partial_svd(op, o, method, over, power); });
                WarningFlags ignored;
                DType real = o.precision == DType::Float32 || o.precision == DType::Complex64
                                 ? DType::Float32
                                 : DType::Float64;
                DType vec = r.u.dtype() == DType::Complex128
                                ? (real == DType::Float32 ? DType::Complex64 : DType::Complex128)
                                : real;
                return std::pair{std::vector<NDArray>{cast(r.u, vec, ignored),
                                                      cast(r.w, real, ignored),
                                                      cast(r.v, vec, ignored)},
                                 r.converged};
            });
            nb::tuple t = nb::borrow<nb::tuple>(out);
            nb::list arrays = nb::borrow<nb::list>(t[0]);
            return named("PartialSVD", arrays[0], arrays[1], arrays[2], t[1]);
        },
        nb::arg("a"), nb::arg("k"), nb::kw_only(), nb::arg("method") = "lanczos",
        nb::arg("v0") = nb::none(), nb::arg("rtol") = nb::none(), nb::arg("max_iter") = nb::none(),
        nb::arg("oversamples") = nb::none(), nb::arg("power_iterations") = nb::none(),
        nb::arg("rng") = nb::none(),
        "The k largest singular triplets by Lanczos on [[0, a], [a^H, 0]] or by randomized range "
        "finding (method=\"randomized\": oversamples, default 10, and power_iterations, default "
        "2).");
    m.def(
        "toeplitz",
        [](nb::handle c, nb::handle r) {
            NDArray rr;
            if (!r.is_none()) {
                rr = array_arg(r, "toeplitz", "r");
            }
            return nb::cast(
                la::toeplitz(array_arg(c, "toeplitz", "c"), r.is_none() ? nullptr : &rr));
        },
        nb::arg("c"), nb::arg("r") = nb::none(),
        "Toeplitz matrix with first column c and first row r (r[0] is not read; without r, "
        "conj(c), a Hermitian Toeplitz matrix).");
    m.def(
        "circulant",
        [](nb::handle c) { return nb::cast(la::circulant(array_arg(c, "circulant", "c"))); },
        nb::arg("c"), "Circulant matrix with first column c.");
    m.def(
        "hankel",
        [](nb::handle c, nb::handle r) {
            NDArray rr;
            if (!r.is_none()) {
                rr = array_arg(r, "hankel", "r");
            }
            return nb::cast(la::hankel(array_arg(c, "hankel", "c"), r.is_none() ? nullptr : &rr));
        },
        nb::arg("c"), nb::arg("r") = nb::none(),
        "Hankel matrix with first column c and last row r (r[0] is not read; zeros without r).");
    m.def(
        "matrix_power",
        [](nb::handle a, std::int64_t n) {
            la::Conditioning c;
            NDArray x = la::matrix_power(array_arg(a, "matrix_power", "a"), n, c);
            warn_conditioning("matrix_power", c);
            return nb::cast(x);
        },
        nb::arg("a"), nb::arg("n"),
        "Integer matrix power by repeated squaring; a negative n inverts first.");
    m.def(
        "ldl",
        [](nb::handle a, nb::handle hermitian) {
            NDArray l;
            NDArray d;
            NDArray perm;
            la::ldl(array_arg(a, "ldl", "a"), flag(hermitian, "ldl", "hermitian"), l, d, perm);
            return named("LDL", nb::cast(l), nb::cast(d), nb::cast(perm));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("hermitian") = true,
        "Bunch-Kaufman factorization a[perm][:, perm] = l @ d @ l^H of a symmetric or Hermitian "
        "matrix (its lower triangle).");
    m.def(
        "cholesky_update",
        [](nb::handle c, nb::handle v, nb::handle downdate, nb::handle upper) {
            return nb::cast(la::cholesky_update(array_arg(c, "cholesky_update", "c"),
                                                array_arg(v, "cholesky_update", "v"),
                                                flag(downdate, "cholesky_update", "downdate"),
                                                flag(upper, "cholesky_update", "upper")));
        },
        nb::arg("c"), nb::arg("v"), nb::kw_only(), nb::arg("downdate") = false,
        nb::arg("upper") = false,
        "Cholesky factor of a + v v^H (a - v v^H with downdate=True) from the factor c of a.");
    m.def(
        "solve_banded",
        [](nb::handle ab, nb::handle b, std::int64_t lower, std::int64_t upper,
           const std::string& structure) {
            if (structure != "general" && structure != "positive_definite") {
                throw ValueError(
                    "solve_banded: structure must be \"general\" or \"positive_definite\"");
            }
            la::Conditioning c;
            NDArray x = la::solve_banded(array_arg(ab, "solve_banded", "ab"),
                                         array_arg(b, "solve_banded", "b"), lower, upper,
                                         structure == "positive_definite", c);
            warn_conditioning("solve_banded", c);
            return nb::cast(x);
        },
        nb::arg("ab"), nb::arg("b"), nb::kw_only(), nb::arg("lower"), nb::arg("upper"),
        nb::arg("structure") = "general",
        "Solve a banded system in LAPACK band storage ab[upper + i - j, j] = a[i, j].");
    m.def(
        "solve_toeplitz",
        [](nb::handle c, nb::handle r, nb::handle b) {
            la::Conditioning cond;
            NDArray x = la::solve_toeplitz(array_arg(c, "solve_toeplitz", "c"),
                                           array_arg(r, "solve_toeplitz", "r"),
                                           array_arg(b, "solve_toeplitz", "b"), cond);
            warn_conditioning(
                "solve_toeplitz", cond,
                "matrices had a nearly singular leading minor (smallest pivot ratio %.2g)");
            return nb::cast(x);
        },
        nb::arg("c"), nb::arg("r"), nb::arg("b"),
        "Solve a Toeplitz system (first column c, first row r) by Levinson's recursion in "
        "O(n^2).");
    m.def(
        "qr_update",
        [](nb::handle q, nb::handle r, nb::handle u, nb::handle v) {
            NDArray qo;
            NDArray ro;
            la::qr_update(array_arg(q, "qr_update", "q"), array_arg(r, "qr_update", "r"),
                          array_arg(u, "qr_update", "u"), array_arg(v, "qr_update", "v"), qo, ro);
            return named("QR", nb::cast(qo), nb::cast(ro));
        },
        nb::arg("q"), nb::arg("r"), nb::arg("u"), nb::arg("v"),
        "QR factors of a + u v^H from the factors (complete or thin) of a, in O(n^2).");
    m.def(
        "qr_insert",
        [](nb::handle q, nb::handle r, nb::handle x, std::int64_t k, int axis) {
            NDArray qo;
            NDArray ro;
            la::qr_insert(array_arg(q, "qr_insert", "q"), array_arg(r, "qr_insert", "r"),
                          array_arg(x, "qr_insert", "x"), k, axis, qo, ro);
            return named("QR", nb::cast(qo), nb::cast(ro));
        },
        nb::arg("q"), nb::arg("r"), nb::arg("x"), nb::arg("k"), nb::kw_only(), nb::arg("axis"),
        "QR factors after inserting rows (axis=0) or columns (axis=1) x before index k.");
    m.def(
        "qr_delete",
        [](nb::handle q, nb::handle r, std::int64_t k, std::int64_t count, int axis) {
            NDArray qo;
            NDArray ro;
            la::qr_delete(array_arg(q, "qr_delete", "q"), array_arg(r, "qr_delete", "r"), k, count,
                          axis, qo, ro);
            return named("QR", nb::cast(qo), nb::cast(ro));
        },
        nb::arg("q"), nb::arg("r"), nb::arg("k"), nb::kw_only(), nb::arg("count") = 1,
        nb::arg("axis"),
        "QR factors after deleting `count` rows (axis=0) or columns (axis=1) "
        "from index k on.");
    auto sort_arg = [](nb::handle sort, const char* function) {
        if (sort.is_none()) {
            return la::SchurSort::None;
        }
        if (!nb::isinstance<nb::str>(sort)) {
            throw TypeError(std::string(function) + ": sort must be a string or None");
        }
        return la::parse_sort(nb::cast<std::string>(sort), function);
    };
    auto output_arg = [](const std::string& output, const char* function) {
        if (output != "real" && output != "complex") {
            throw ValueError(std::string(function) + ": output must be \"real\" or \"complex\"");
        }
        return output == "complex";
    };
    m.def(
        "hessenberg",
        [](nb::handle a) {
            NDArray h;
            NDArray q;
            la::hessenberg(array_arg(a, "hessenberg", "a"), h, q);
            return named("Hessenberg", nb::cast(h), nb::cast(q));
        },
        nb::arg("a"), "Hessenberg form a = q @ h @ q^H.");
    m.def(
        "schur",
        [sort_arg, output_arg](nb::handle a, const std::string& output, nb::handle sort) {
            NDArray t;
            NDArray z;
            NDArray c;
            la::schur(array_arg(a, "schur", "a"), output_arg(output, "schur"),
                      sort_arg(sort, "schur"), t, z, c);
            return named("Schur", nb::cast(t), nb::cast(z), result(c));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("output") = "real", nb::arg("sort") = nb::none(),
        "Schur form a = z @ t @ z^H; with `sort` the `count` selected eigenvalues come first, so "
        "that z[:, :count] spans their invariant subspace.");
    m.def(
        "qz",
        [sort_arg, output_arg](nb::handle a, nb::handle b, const std::string& output,
                               nb::handle sort) {
            NDArray aa;
            NDArray bb;
            NDArray q;
            NDArray z;
            NDArray c;
            la::qz(array_arg(a, "qz", "a"), array_arg(b, "qz", "b"), output_arg(output, "qz"),
                   sort_arg(sort, "qz"), aa, bb, q, z, c);
            return named("QZ", nb::cast(aa), nb::cast(bb), nb::cast(q), nb::cast(z), result(c));
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("output") = "real",
        nb::arg("sort") = nb::none(),
        "Generalized Schur form a = q @ aa @ z^H, b = q @ bb @ z^H; with `sort` the `count` "
        "selected eigenvalues come first.");
    m.def(
        "polar",
        [](nb::handle a, const std::string& side) {
            if (side != "right" && side != "left") {
                throw ValueError("polar: side must be \"right\" or \"left\"");
            }
            NDArray u;
            NDArray p;
            la::polar(array_arg(a, "polar", "a"), side == "left", u, p);
            return named("Polar", nb::cast(u), nb::cast(p));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("side") = "right",
        "Polar decomposition a = u @ p (side=\"right\") or p @ u (\"left\").");
    m.def(
        "null_space",
        [](nb::handle a, nb::handle rtol) {
            return nb::cast(
                la::null_space(array_arg(a, "null_space", "a"), rtol_arg(rtol, "null_space")));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("rtol") = nb::none(),
        "Orthonormal basis (columns) of the null space of a matrix.");
    m.def(
        "column_space",
        [](nb::handle a, nb::handle rtol) {
            return nb::cast(la::column_space(array_arg(a, "column_space", "a"),
                                             rtol_arg(rtol, "column_space")));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("rtol") = nb::none(),
        "Orthonormal basis (columns) of the range of a matrix.");
    m.def(
        "subspace_angles",
        [](nb::handle a, nb::handle b) {
            return nb::cast(la::subspace_angles(array_arg(a, "subspace_angles", "a"),
                                                array_arg(b, "subspace_angles", "b")));
        },
        nb::arg("a"), nb::arg("b"),
        "Principal angles between the column spaces of a and b, ascending.");
    m.def(
        "eig_tridiagonal",
        [](nb::handle d, nb::handle e, nb::handle vectors, nb::handle index_range,
           nb::handle value_range) {
            bool v = flag(vectors, "eig_tridiagonal", "vectors");
            la::EigRange range;
            double x = 0;
            double y = 0;
            if (pair_arg(index_range, "eig_tridiagonal", "index_range", x, y)) {
                range.by_index = true;
                range.first = static_cast<std::int64_t>(x);
                range.last = static_cast<std::int64_t>(y);
            }
            if (pair_arg(value_range, "eig_tridiagonal", "value_range", x, y)) {
                if (range.by_index) {
                    throw ValueError("eig_tridiagonal: give index_range or value_range, not both");
                }
                range.by_value = true;
                range.low = x;
                range.high = y;
            }
            NDArray w;
            NDArray vec;
            la::eig_tridiagonal(array_arg(d, "eig_tridiagonal", "d"),
                                array_arg(e, "eig_tridiagonal", "e"), v, range, w, vec);
            return v ? named("Eig", nb::cast(w), nb::cast(vec)) : nb::cast(w);
        },
        nb::arg("d"), nb::arg("e"), nb::kw_only(), nb::arg("vectors") = true,
        nb::arg("index_range") = nb::none(), nb::arg("value_range") = nb::none(),
        "Eigenvalues (ascending) and vectors of the symmetric tridiagonal matrix with diagonal d "
        "and off-diagonal e.");
    m.def(
        "expm",
        [](nb::handle a, nb::handle hermitian) {
            return nb::cast(
                la::expm(array_arg(a, "expm", "a"), flag(hermitian, "expm", "hermitian")));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("hermitian") = false,
        "Matrix exponential (scaling and squaring with Pade approximants).");
    m.def(
        "sqrtm",
        [](nb::handle a, nb::handle hermitian) {
            return nb::cast(
                la::sqrtm(array_arg(a, "sqrtm", "a"), flag(hermitian, "sqrtm", "hermitian")));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("hermitian") = false,
        "Principal matrix square root (blocked Schur method); nan for real input without a real "
        "root.");
    m.def(
        "logm",
        [](nb::handle a, nb::handle hermitian) {
            return nb::cast(
                la::logm(array_arg(a, "logm", "a"), flag(hermitian, "logm", "hermitian")));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("hermitian") = false,
        "Principal matrix logarithm (inverse scaling and squaring); nan for real input without a "
        "real logarithm.");
    m.def(
        "solve_sylvester",
        [](nb::handle a, nb::handle b, nb::handle c) {
            la::Conditioning cond;
            NDArray x = la::solve_sylvester(array_arg(a, "solve_sylvester", "a"),
                                            array_arg(b, "solve_sylvester", "b"),
                                            array_arg(c, "solve_sylvester", "c"), cond);
            warn_conditioning("solve_sylvester", cond,
                              "equations were nearly singular (a and -b share an eigenvalue; "
                              "smallest separation %.2g)");
            return nb::cast(x);
        },
        nb::arg("a"), nb::arg("b"), nb::arg("c"), "Solve a @ x + x @ b = c (Bartels-Stewart).");
    m.def(
        "solve_lyapunov",
        [](nb::handle a, nb::handle q, nb::handle discrete) {
            la::Conditioning cond;
            NDArray x = la::solve_lyapunov(array_arg(a, "solve_lyapunov", "a"),
                                           array_arg(q, "solve_lyapunov", "q"),
                                           flag(discrete, "solve_lyapunov", "discrete"), cond);
            warn_conditioning("solve_lyapunov", cond,
                              "equations were nearly singular (eigenvalues of a and -a^H meet; "
                              "smallest separation %.2g)");
            return nb::cast(x);
        },
        nb::arg("a"), nb::arg("q"), nb::kw_only(), nb::arg("discrete") = false,
        "Solve a @ x + x @ a^H + q = 0, or a @ x @ a^H - x + q = 0 with discrete=True.");
    m.def(
        "solve_riccati",
        [](nb::handle a, nb::handle b, nb::handle q, nb::handle r, nb::handle discrete,
           nb::handle s, nb::handle e) {
            NDArray ss;
            NDArray ee;
            if (!s.is_none()) {
                ss = array_arg(s, "solve_riccati", "s");
            }
            if (!e.is_none()) {
                ee = array_arg(e, "solve_riccati", "e");
            }
            return nb::cast(la::solve_riccati(
                array_arg(a, "solve_riccati", "a"), array_arg(b, "solve_riccati", "b"),
                array_arg(q, "solve_riccati", "q"), array_arg(r, "solve_riccati", "r"),
                flag(discrete, "solve_riccati", "discrete"), s.is_none() ? nullptr : &ss,
                e.is_none() ? nullptr : &ee));
        },
        nb::arg("a"), nb::arg("b"), nb::arg("q"), nb::arg("r"), nb::kw_only(),
        nb::arg("discrete") = false, nb::arg("s") = nb::none(), nb::arg("e") = nb::none(),
        "Stabilizing solution of the continuous (or discrete) algebraic Riccati equation.");
}

} // namespace pyst::bind

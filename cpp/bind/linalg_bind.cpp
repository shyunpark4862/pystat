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
#include "bind/linalg_args.hpp"
#include "linalg/element.hpp"
#include "linalg/linalg.hpp"
#include "linalg/partial.hpp"
#include "sparse/factor.hpp"
#include "sparse/matrix.hpp"
#include "sparse/oneshot.hpp"
#include "sparse/structure.hpp"

namespace pyst::bind {

namespace {

namespace la = pyst::linalg;
using la::detail::is_complex;
using la::detail::u;
using linalg_args::array_arg;
using linalg_args::choice_arg;

bool flag(nb::handle value, const char* function, const char* parameter) {
    if (!PyBool_Check(value.ptr())) {
        throw TypeError(std::string(function) + ": '" + parameter +
                        "' must be True or False; pass " + parameter + "=True or " + parameter +
                        "=False");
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

/** The relative tolerance of a rank decision: None gives -1 (the default), otherwise a number
 * >= 0. */
double rtol_arg(nb::handle value, const char* function) {
    return linalg_args::tolerance_arg(value, function, "rtol").value_or(-1.0);
}

/** A real number option (not a bool): true and its value in `out`. */
bool real_number(nb::handle value, double& out) {
    if (PyBool_Check(value.ptr()) || (!PyFloat_Check(value.ptr()) && !PyLong_Check(value.ptr()))) {
        return false;
    }
    out = nb::cast<double>(value);
    return true;
}

/** ord of matrix_norm and cond: 1, 2, inf, "fro" or "nuc" (cond: not "nuc"). A value outside
 * the set, of any type, is a ValueError (conventions section 7, defaults and dtypes). */
la::MatrixOrd matrix_ord(nb::handle value, const char* function, bool nuclear = true) {
    const char* set = nuclear ? "1, 2, inf, \"fro\" or \"nuc\"" : "1, 2, inf or \"fro\"";
    if (nb::isinstance<nb::str>(value)) {
        std::string s = nb::cast<std::string>(value);
        if (s == "fro") {
            return la::MatrixOrd::Fro;
        }
        if (s == "nuc" && nuclear) {
            return la::MatrixOrd::Nuc;
        }
    } else if (double v = 0; real_number(value, v)) {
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
    throw ValueError(std::string(function) + ": ord must be " + set + ", got " +
                     nb::cast<std::string>(nb::repr(value)) + "; pass one of these");
}

constexpr std::array<std::pair<la::Structure, const char*>, 6> kStructureNames{{
    {la::Structure::General, "general"},
    {la::Structure::Symmetric, "symmetric"},
    {la::Structure::Hermitian, "hermitian"},
    {la::Structure::PositiveDefinite, "positive_definite"},
    {la::Structure::Lower, "lower"},
    {la::Structure::Upper, "upper"},
}};

const char* structure_name(la::Structure s) {
    for (const auto& [k, name] : kStructureNames) {
        if (k == s) {
            return name;
        }
    }
    return "general";
}

/**
 * The structure= option (conventions section 7, matrix structure) of a function that accepts the
 * structures in `allowed`: a TypeError for another type than str, a ValueError naming the
 * accepted values for any other string.
 */
la::Structure structure_arg(nb::handle value, const char* function,
                            std::initializer_list<la::Structure> allowed) {
    auto names = [&] {
        std::string text;
        std::size_t i = 0;
        for (la::Structure a : allowed) {
            text += std::string(i == 0 ? "" : (i + 1 == allowed.size() ? " or " : ", ")) + "\"" +
                    structure_name(a) + "\"";
            ++i;
        }
        return text;
    };
    if (!nb::isinstance<nb::str>(value)) {
        throw TypeError(std::string(function) + ": expected a str for 'structure', got " +
                        nb::type_name(value.type()).c_str() + "; pass structure=" + names());
    }
    std::string s = nb::cast<std::string>(value);
    for (la::Structure a : allowed) {
        if (s == structure_name(a)) {
            return a;
        }
    }
    throw ValueError(std::string(function) + ": structure must be " + names() + ", got \"" + s +
                     "\"; pass one of these");
}

const std::initializer_list<la::Structure> kAllStructures = {
    la::Structure::General,          la::Structure::Symmetric, la::Structure::Hermitian,
    la::Structure::PositiveDefinite, la::Structure::Lower,     la::Structure::Upper};

/**
 * Whether structure s (general, symmetric or hermitian) asks for the Hermitian eigensolvers.
 * For real input "symmetric" and "hermitian" are the same; for complex input "symmetric" is a
 * complex symmetric matrix, which these solvers do not take: a TypeError, since the option
 * conflicts with the dtype.
 */
bool hermitian_arg(la::Structure s, bool complex_input, const char* function) {
    if (s == la::Structure::Symmetric && complex_input) {
        throw TypeError(std::string(function) +
                        ": structure=\"symmetric\" with complex input is a complex symmetric "
                        "matrix, which has no symmetric solver here; use structure=\"hermitian\" "
                        "or \"general\"");
    }
    return s != la::Structure::General;
}

const std::initializer_list<la::Structure> kSpectralStructures = {
    la::Structure::General, la::Structure::Symmetric, la::Structure::Hermitian};

/** An option of one mode (conventions section 7): None, or a bool given where it applies. */
bool optional_flag(nb::handle value, const char* function, const char* parameter, bool applies,
                   const std::string& where) {
    if (value.is_none()) {
        return false;
    }
    bool v = flag(value, function, parameter);
    if (!applies) {
        throw ValueError(std::string(function) + ": " + parameter + " applies to " + where +
                         " only; leave it out otherwise");
    }
    return v;
}

/** Arrays at or above this many elements are computed with the GIL released. */
constexpr std::int64_t kReleaseElements = 1024;

/** Run `body` with the GIL released when `elements` reaches kReleaseElements. */
template <class F>
decltype(auto) compute(std::int64_t elements, F&& body) {
    if (elements >= kReleaseElements) {
        return without_gil(std::forward<F>(body));
    }
    return body();
}

/** An axis option: an int (not a bool). */
int axis_arg(nb::handle value, const char* function) {
    return static_cast<int>(index_arg(value, function, "axis"));
}

/** The result dtype of the partial decompositions: the real dtype of the input's precision, or
 * its complex dtype for complex results. */
DType partial_dtype(DType precision, bool complex) {
    return complex ? la::detail::complex_dtype(precision) : la::detail::real_dtype(precision);
}

/** One matrix of a partial decomposition: the result arrays and whether it converged. */
using PartialParts = std::pair<std::vector<NDArray>, bool>;

/** The dtype and shape of one result array of one matrix. */
using PartialLayout = std::vector<std::pair<DType, Shape>>;

/** The shift-invert operator (a - sigma I)^-1 of a sparse or dense square matrix. */
la::Operator shift_invert(nb::handle a, std::complex<double> sigma, bool hermitian,
                          const char* function) {
    la::Operator op;
    bool complex_shift = sigma.imag() != 0;
    if (is_sparse(a)) {
        sparse::SparseMatrix m = nb::cast<sparse::SparseMatrix>(a);
        if (m.rows != m.cols) {
            throw ValueError(std::string(function) + ": a must be square, got (" +
                             std::to_string(m.rows) + ", " + std::to_string(m.cols) +
                             "); shift-invert needs a square matrix, so pass one of shape (n, n)");
        }
        DType d = is_complex(m.dtype()) || complex_shift ? DType::Complex128 : DType::Float64;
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
            throw ValueError(std::string(function) + ": a must be a square matrix; pass a "
                                                     "two-dimensional array of shape (n, n)");
        }
        std::int64_t n = m.shape()[0];
        bool cx = is_complex(m.dtype()) || complex_shift;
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
        // lu does not fail on a zero pivot; a solve with it would divide by zero.
        for (std::int64_t i = 0; i < n; ++i) {
            const char* p = lu.data() + i * lu.strides()[0] + i * lu.strides()[1];
            bool zero = cx ? *reinterpret_cast<const std::complex<double>*>(p) == 0.0
                           : *reinterpret_cast<const double*>(p) == 0.0;
            if (zero) {
                throw LinAlgError(std::string(function) +
                                  ": the matrix is singular (a - sigma I has a zero pivot, so "
                                  "sigma is an eigenvalue); pass a sigma that is not an "
                                  "eigenvalue");
            }
        }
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

/**
 * Run f on each matrix of a dense stack (or once for other operands) and stack the parts. An
 * empty stack runs nothing: `layout(rows, cols)` gives the dtype and shape of each result of
 * one matrix.
 */
template <class F, class Layout>
nb::object each_matrix(nb::handle a, const char* function, F f, Layout layout) {
    const char* what = "matrices did not converge in max_iter restarts";
    const char* handled = "and hold the last Ritz approximations";
    if (nb::isinstance<NDArray>(a) && nb::cast<NDArray>(a).ndim() > 2) {
        NDArray x = nb::cast<NDArray>(a);
        Shape lead(x.shape().begin(), x.shape().begin() + (x.ndim() - 2));
        std::int64_t count = 1;
        for (std::int64_t e : lead) {
            count *= e;
        }
        std::int64_t rows = x.shape()[u(x.ndim() - 2)], cols = x.shape().back();
        std::vector<PartialParts> parts;
        if (count > 0) {
            NDArray flat = x.reshaped({count, rows, cols});
            for (std::int64_t b = 0; b < count; ++b) {
                NDArray m = flat.with_geometry(flat.offset() + b * flat.strides()[0],
                                               {flat.shape()[1], flat.shape()[2]},
                                               {flat.strides()[1], flat.strides()[2]});
                parts.push_back(f(nb::cast(m)));
            }
        }
        PartialLayout one;
        if (count > 0) {
            for (const NDArray& r : parts[0].first) {
                one.emplace_back(r.dtype(), r.shape());
            }
        } else {
            one = layout(rows, cols);
        }
        std::vector<NDArray> stacked;
        for (std::size_t q = 0; q < one.size(); ++q) {
            Shape s = lead;
            s.insert(s.end(), one[q].second.begin(), one[q].second.end());
            NDArray out = NDArray::allocate(one[q].first, s);
            std::int64_t size = 1;
            for (std::int64_t e : one[q].second) {
                size *= e;
            }
            std::int64_t bytes = size * info(one[q].first).itemsize;
            for (std::int64_t b = 0; b < count; ++b) {
                std::memcpy(out.data() + b * bytes, parts[u(b)].first[q].data(),
                            static_cast<std::size_t>(bytes));
            }
            stacked.push_back(out);
        }
        NDArray conv = NDArray::allocate(DType::Bool, lead);
        std::int64_t failed = 0;
        for (std::int64_t b = 0; b < count; ++b) {
            reinterpret_cast<bool*>(conv.data())[b] = parts[u(b)].second;
            failed += parts[u(b)].second ? 0 : 1;
        }
        linalg_args::warn_not_converged(function, failed, count, what, handled);
        return nb::make_tuple(stacked, nb::cast(conv));
    }
    auto [arrays, converged] = f(nb::borrow(a));
    linalg_args::warn_not_converged(function, converged ? 0 : 1, 1, what, handled);
    return nb::make_tuple(arrays, nb::cast(converged));
}

/** The options of one partial decomposition, checked; the draws are left to each matrix. */
la::PartialOptions partial_options(std::int64_t k, const std::string& which, nb::handle v0,
                                   nb::handle rtol, nb::handle max_iter, nb::handle rng,
                                   const char* function) {
    la::PartialOptions o;
    o.k = k;
    o.which = which;
    o.tol = linalg_args::tolerance_arg(rtol, function, "rtol");
    o.max_iter = linalg_args::count_arg(max_iter, function, "max_iter", 1);
    if (!v0.is_none()) {
        o.v0 = array_arg(v0, function, "v0");
    }
    // The draws are reserved per matrix, by the caller; here the generator is only checked.
    generator_arg(rng, function);
    return o;
}

} // namespace

void bind_linalg(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("linalg", "Dense linear algebra.");

    m.def(
        "solve",
        [](nb::handle a, nb::handle b, nb::handle structure, nb::handle transpose,
           nb::handle unit_diagonal) {
            la::Structure s = structure_arg(structure, "solve", kAllStructures);
            bool triangular = s == la::Structure::Lower || s == la::Structure::Upper;
            bool unit = optional_flag(unit_diagonal, "solve", "unit_diagonal", triangular,
                                      "structure=\"lower\" or \"upper\"");
            bool t = flag(transpose, "solve", "transpose");
            if (is_sparse(a)) {
                const auto& sa = nb::cast<const sparse::SparseMatrix&>(a);
                NDArray rhs = array_arg(b, "solve", "b");
                return nb::cast(without_gil([&] { return sparse::solve(sa, rhs, s, t, unit); }));
            }
            NDArray x = array_arg(a, "solve", "a");
            NDArray y = array_arg(b, "solve", "b");
            la::Conditioning c;
            NDArray out =
                compute(x.size() + y.size(), [&] { return la::solve(x, y, s, t, unit, c); });
            warn_conditioning("solve", c);
            return nb::cast(out);
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("structure").none() = "general",
        nb::arg("transpose") = false, nb::arg("unit_diagonal") = nb::none(),
        "Solve a x = b for square a; `structure` selects the factorization.");
    m.def(
        "inv",
        [](nb::handle a, nb::handle structure) {
            la::Structure s = structure_arg(structure, "inv", kAllStructures);
            NDArray x = array_arg(a, "inv", "a");
            la::Conditioning c;
            NDArray out = compute(x.size(), [&] { return la::inv(x, s, c); });
            warn_conditioning("inv", c);
            return nb::cast(out);
        },
        nb::arg("a"), nb::kw_only(), nb::arg("structure").none() = "general",
        "Return the inverse of square a; `structure` selects the factorization.");
    m.def(
        "det",
        [](nb::handle a) {
            NDArray x = array_arg(a, "det", "a");
            return result(compute(x.size(), [&] { return la::det(x); }));
        },
        nb::arg("a"), "Return the determinant of square a.");
    m.def(
        "logdet",
        [](nb::handle a) {
            NDArray sign;
            NDArray value;
            if (is_sparse(a)) {
                const auto& sa = nb::cast<const sparse::SparseMatrix&>(a);
                without_gil([&] { sparse::logdet(sa, sign, value); });
                return named("LogDet", result(sign), result(value));
            }
            NDArray x = array_arg(a, "logdet", "a");
            compute(x.size(), [&] { la::logdet(x, sign, value); });
            return named("LogDet", result(sign), result(value));
        },
        nb::arg("a"), "Return (sign, log_abs_det) of the determinant of square a.");
    m.def(
        "lu",
        [](nb::handle a, nb::handle packed) {
            bool p = flag(packed, "lu", "packed");
            NDArray x = array_arg(a, "lu", "a");
            NDArray l;
            NDArray u;
            NDArray perm;
            compute(x.size(), [&] { la::lu(x, p, l, u, perm); });
            if (p) {
                return named("LUPacked", nb::cast(l), nb::cast(perm));
            }
            return named("LU", nb::cast(l), nb::cast(u), nb::cast(perm));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("packed") = false,
        "LU factorization with partial pivoting: a[permutation] = l @ u.");
    m.def(
        "lu_solve",
        [](nb::handle lu, nb::handle permutation, nb::handle b, nb::handle transpose) {
            NDArray f = array_arg(lu, "lu_solve", "lu");
            NDArray p = array_arg(permutation, "lu_solve", "permutation");
            NDArray y = array_arg(b, "lu_solve", "b");
            bool t = flag(transpose, "lu_solve", "transpose");
            return nb::cast(compute(f.size() + y.size(), [&] { return la::lu_solve(f, p, y, t); }));
        },
        nb::arg("lu"), nb::arg("permutation"), nb::arg("b"), nb::kw_only(),
        nb::arg("transpose") = false,
        "Solve a x = b with the packed factor of lu(a, packed=True).");
    m.def(
        "cholesky",
        [](nb::handle a, nb::handle output, nb::handle pivoting) {
            bool u = choice_arg(output, "cholesky", "output", {"lower", "upper"}) == "upper";
            NDArray x = array_arg(a, "cholesky", "a");
            if (flag(pivoting, "cholesky", "pivoting")) {
                NDArray c;
                NDArray perm;
                NDArray rank;
                compute(x.size(), [&] { la::cholesky_pivoted(x, u, c, perm, rank); });
                return named("CholeskyPivoted", nb::cast(c), nb::cast(perm), result(rank));
            }
            return nb::cast(compute(x.size(), [&] { return la::cholesky(x, u); }));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("output").none() = "lower",
        nb::arg("pivoting") = false,
        "Cholesky factor of a positive definite a: lower (a = c @ c^H) or upper (a = c^H @ c).");
    m.def(
        "cholesky_solve",
        [](nb::handle c, nb::handle b, nb::handle structure) {
            la::Structure s = structure_arg(structure, "cholesky_solve",
                                            {la::Structure::Lower, la::Structure::Upper});
            NDArray f = array_arg(c, "cholesky_solve", "c");
            NDArray y = array_arg(b, "cholesky_solve", "b");
            return nb::cast(compute(f.size() + y.size(), [&] {
                return la::cholesky_solve(f, y, s == la::Structure::Upper);
            }));
        },
        nb::arg("c"), nb::arg("b"), nb::kw_only(), nb::arg("structure").none() = "lower",
        "Solve a x = b with the Cholesky factor c of a (structure: the triangle of c).");
    m.def(
        "trace",
        [](nb::handle a, nb::handle k_value) {
            std::int64_t k = index_arg(k_value, "trace", "k");
            if (is_sparse(a)) {
                // The sum of the diagonal, in the dtype of the dense trace.
                const auto& sm = nb::cast<const sparse::SparseMatrix&>(a);
                NDArray d = sparse::diagonal(sm, k);
                DType out = la::trace(NDArray::allocate(sm.dtype(), {1, 1}, true), 0).dtype();
                ReduceOptions o;
                WarningFlags ignored;
                return result(cast(pyst::reduce(Reduce::Sum, d, o, "trace"), out, ignored));
            }
            NDArray x = array_arg(a, "trace", "a");
            return result(la::trace(x, k));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("k").none() = 0,
        "Return the sum of diagonal k over the last two axes (k > 0 above the main diagonal).");
    m.def(
        "qr",
        [](nb::handle a, nb::handle mode_value, nb::handle pivoting) {
            std::string mode = choice_arg(mode_value, "qr", "mode", {"reduced", "complete", "r"});
            la::QrMode md = mode == "complete" ? la::QrMode::Complete
                            : mode == "r"      ? la::QrMode::R
                                               : la::QrMode::Reduced;
            bool piv = flag(pivoting, "qr", "pivoting");
            NDArray x = array_arg(a, "qr", "a");
            NDArray q;
            NDArray r;
            NDArray perm;
            compute(x.size(), [&] { la::qr(x, md, piv, q, r, perm); });
            if (md == la::QrMode::R) {
                return piv ? named("RPivoted", nb::cast(r), nb::cast(perm)) : nb::cast(r);
            }
            return piv ? named("QRPivoted", nb::cast(q), nb::cast(r), nb::cast(perm))
                       : named("QR", nb::cast(q), nb::cast(r));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("mode").none() = "reduced",
        nb::arg("pivoting") = false,
        "Householder QR: a = q @ r, or a[:, permutation] = q @ r with column pivoting.");
    m.def(
        "svd",
        [](nb::handle a, nb::handle full, nb::handle vectors) {
            bool v = flag(vectors, "svd", "vectors");
            bool f = optional_flag(full, "svd", "full", v, "vectors=True");
            NDArray x = array_arg(a, "svd", "a");
            NDArray u;
            NDArray s;
            NDArray vh;
            compute(x.size(), [&] { la::svd(x, f, v, u, s, vh); });
            return v ? named("SVD", nb::cast(u), nb::cast(s), nb::cast(vh)) : nb::cast(s);
        },
        nb::arg("a"), nb::kw_only(), nb::arg("full") = nb::none(), nb::arg("vectors") = true,
        "Singular value decomposition a = u @ diag(s) @ vh, singular values descending.");
    m.def(
        "eig",
        [](nb::handle a, nb::handle b, nb::handle structure, nb::handle vectors,
           nb::handle index_range, nb::handle value_range) {
            la::Structure s = structure_arg(structure, "eig", kSpectralStructures);
            bool v = flag(vectors, "eig", "vectors");
            la::EigRange range = linalg_args::eig_range(index_range, value_range, "eig");
            NDArray aa = array_arg(a, "eig", "a");
            NDArray bb;
            if (!b.is_none()) {
                bb = array_arg(b, "eig", "b");
            }
            bool cx = is_complex(aa.dtype()) || (!b.is_none() && is_complex(bb.dtype()));
            bool hermitian = hermitian_arg(s, cx, "eig");
            NDArray w;
            NDArray vec;
            compute(aa.size() + (b.is_none() ? 0 : bb.size()),
                    [&] { la::eig(aa, b.is_none() ? nullptr : &bb, hermitian, v, range, w, vec); });
            return v ? named("Eig", nb::cast(w), nb::cast(vec)) : nb::cast(w);
        },
        nb::arg("a"), nb::kw_only(), nb::arg("b") = nb::none(),
        nb::arg("structure").none() = "general", nb::arg("vectors") = true,
        nb::arg("index_range") = nb::none(), nb::arg("value_range") = nb::none(),
        "Eigenvalues w and right eigenvectors (columns of v) of a, or of the pencil (a, b).");
    m.def(
        "least_squares",
        [](nb::handle a, nb::handle b, nb::handle rtol, nb::handle method_value) {
            std::string method = choice_arg(method_value, "least_squares", "method", {"qr", "svd"});
            NDArray x;
            NDArray rank;
            if (is_sparse(a)) {
                const auto& sm = nb::cast<const sparse::SparseMatrix&>(a);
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
                NDArray rhs = array_arg(b, "least_squares", "b");
                x = without_gil([&] { return sparse::least_squares(sm, rhs); });
                return named("LeastSquares", nb::cast(x), nb::cast(std::min(sm.rows, sm.cols)));
            }
            NDArray aa = array_arg(a, "least_squares", "a");
            NDArray bb = array_arg(b, "least_squares", "b");
            double tol = rtol_arg(rtol, "least_squares");
            compute(aa.size() + bb.size(),
                    [&] { la::least_squares(aa, bb, tol, method == "svd", x, rank); });
            return named("LeastSquares", nb::cast(x), result(rank));
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("rtol") = nb::none(),
        nb::arg("method").none() = "qr",
        "Minimum-norm least-squares solution of a x = b and the effective rank of a.");
    m.def(
        "rank",
        [](nb::handle a, nb::handle rtol, nb::handle structure) {
            la::Structure s = structure_arg(structure, "rank", kSpectralStructures);
            NDArray x = array_arg(a, "rank", "a");
            double tol = rtol_arg(rtol, "rank");
            bool h = hermitian_arg(s, is_complex(x.dtype()), "rank");
            return result(compute(x.size(), [&] { return la::rank(x, tol, h); }));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("rtol") = nb::none(),
        nb::arg("structure").none() = "general",
        "Numerical rank: singular values (|eigenvalues| for a symmetric or Hermitian structure) "
        "above rtol times the largest.");
    m.def(
        "pinv",
        [](nb::handle a, nb::handle rtol, nb::handle structure) {
            la::Structure s = structure_arg(structure, "pinv", kSpectralStructures);
            NDArray x = array_arg(a, "pinv", "a");
            double tol = rtol_arg(rtol, "pinv");
            bool h = hermitian_arg(s, is_complex(x.dtype()), "pinv");
            return nb::cast(compute(x.size(), [&] { return la::pinv(x, tol, h); }));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("rtol") = nb::none(),
        nb::arg("structure").none() = "general",
        "Moore-Penrose pseudo-inverse from the SVD (the eigendecomposition for a symmetric or "
        "Hermitian structure).");
    m.def(
        "matrix_norm",
        [](nb::handle a, nb::handle ord, nb::handle keepdims) {
            la::MatrixOrd o = matrix_ord(ord, "matrix_norm");
            bool keep = flag(keepdims, "matrix_norm", "keepdims");
            if (is_sparse(a)) {
                const auto& sm = nb::cast<const sparse::SparseMatrix&>(a);
                if (o == la::MatrixOrd::Two || o == la::MatrixOrd::Nuc) {
                    throw TypeError("matrix_norm: the 2-norm and the nuclear norm of a sparse "
                                    "matrix need its singular values; use "
                                    "pyst.linalg.partial_svd or pyst.sparse.to_dense");
                }
                double v = sparse::matrix_norm(
                    sm, o == la::MatrixOrd::One ? 1.0 : std::numeric_limits<double>::infinity(),
                    o == la::MatrixOrd::Fro);
                DType real = la::detail::real_dtype(sm.dtype());
                NDArray r = NDArray::allocate(DType::Float64, {});
                *reinterpret_cast<double*>(r.data()) = v;
                WarningFlags ignored;
                r = cast(r, real, ignored);
                if (keep) {
                    r = r.reshaped({1, 1});
                }
                return result(r);
            }
            NDArray x = array_arg(a, "matrix_norm", "a");
            return result(compute(x.size(), [&] { return la::matrix_norm(x, o, keep); }));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("ord") = "fro", nb::arg("keepdims") = false,
        "Matrix norm over the last two axes: \"fro\", \"nuc\", or the induced 1, 2 or inf "
        "norm.");
    m.def(
        "vector_norm",
        [](nb::handle x, nb::handle ord, nb::handle axis, nb::handle keepdims) {
            double p = 0;
            if (!real_number(ord, p) || !(p > 0)) {
                throw ValueError("vector_norm: ord must be a positive number or inf, got " +
                                 nb::cast<std::string>(nb::repr(ord)) +
                                 "; pass for example 1, 2 or inf");
            }
            bool keep = flag(keepdims, "vector_norm", "keepdims");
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
                const auto& sm = nb::cast<const sparse::SparseMatrix&>(x);
                std::optional<int> ax;
                if (!all) {
                    std::vector<std::int64_t> raw(axes.begin(), axes.end());
                    std::vector<int> n = normalize_axes(raw, 2, "vector_norm");
                    if (n.size() == 1) {
                        ax = n[0];
                    }
                }
                NDArray r = sparse::vector_norm(sm, p, ax);
                if (keep) {
                    r = r.reshaped(!ax        ? Shape{1, 1}
                                   : *ax == 1 ? Shape{sm.rows, 1}
                                              : Shape{1, sm.cols});
                }
                return result(r);
            }
            NDArray v = array_arg(x, "vector_norm", "x");
            return result(
                compute(v.size(), [&] { return la::vector_norm(v, p, axes, all, keep); }));
        },
        nb::arg("x"), nb::kw_only(), nb::arg("ord") = 2, nb::arg("axis").none() = nb::none(),
        nb::arg("keepdims") = false,
        "Vector p-norm over the given axes (all of them by default); ord=inf gives the largest "
        "magnitude.");
    m.def(
        "cond",
        [](nb::handle a, nb::handle ord, nb::handle estimate) {
            la::MatrixOrd o = matrix_ord(ord, "cond", false);
            bool e = optional_flag(estimate, "cond", "estimate", o == la::MatrixOrd::One,
                                   "ord=1 (the 1-norm estimate after LU)");
            NDArray x = array_arg(a, "cond", "a");
            return result(compute(x.size(), [&] { return la::cond(x, o, e); }));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("ord") = 2, nb::arg("estimate") = nb::none(),
        "Condition number: from singular values (ord=2), exactly from the inverse (1, inf, "
        "\"fro\"), or the 1-norm estimate after LU (ord=1, estimate=True).");
    m.def(
        "cross",
        [](nb::handle a, nb::handle b, nb::handle axis_value) {
            int axis = axis_arg(axis_value, "cross");
            NDArray x = array_arg(a, "cross", "a");
            NDArray y = array_arg(b, "cross", "b");
            return nb::cast(compute(x.size() + y.size(), [&] { return la::cross(x, y, axis); }));
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("axis").none() = -1,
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
            NDArray x = array_arg(a, "kron", "a");
            NDArray y = array_arg(b, "kron", "b");
            return nb::cast(compute(x.size() * std::max<std::int64_t>(y.size(), 1),
                                    [&] { return la::kron(x, y); }));
        },
        nb::arg("a"), nb::arg("b"), "Kronecker product of the matrices in the last two axes.");
    m.def(
        "block_diag",
        [](nb::handle arrays) {
            if (!nb::isinstance<nb::list>(arrays) && !nb::isinstance<nb::tuple>(arrays)) {
                throw TypeError(std::string("block_diag: expected a list or tuple of matrices "
                                            "for 'arrays', got ") +
                                nb::type_name(arrays.type()).c_str() +
                                "; pass the matrices as one list, block_diag([a, b])");
            }
            nb::sequence items = nb::borrow<nb::sequence>(arrays);
            bool any_sparse = false;
            for (nb::handle h : items) {
                any_sparse = any_sparse || is_sparse(h);
            }
            if (any_sparse) {
                std::vector<sparse::SparseMatrix> parts;
                for (nb::handle h : items) {
                    if (!is_sparse(h)) {
                        throw TypeError("block_diag: sparse and dense matrices do not mix; "
                                        "convert with pyst.sparse.from_dense");
                    }
                    parts.push_back(nb::cast<sparse::SparseMatrix>(h));
                }
                return nb::cast(sparse::block_diag(parts));
            }
            std::vector<NDArray> blocks;
            std::int64_t elements = 0;
            for (nb::handle h : items) {
                if (!nb::isinstance<NDArray>(h)) {
                    throw TypeError(std::string("block_diag: expected pystat.ndarray for each "
                                                "element of 'arrays', got ") +
                                    nb::type_name(h.type()).c_str() + array_hint(h, "a"));
                }
                blocks.push_back(nb::cast<NDArray>(h));
                elements += blocks.back().size();
            }
            return nb::cast(compute(elements, [&] { return la::block_diag(blocks); }));
        },
        nb::arg("arrays"), "Block-diagonal matrix of the given matrices, leading axes broadcast.");
    m.def(
        "partial_eig",
        [](nb::handle a, nb::handle k, nb::handle structure, nb::handle which_,
           nb::handle sigma_value, nb::handle v0, nb::handle rtol, nb::handle max_iter,
           nb::handle rng) {
            const char* name = "partial_eig";
            std::int64_t kk = index_arg(k, name, "k");
            la::Structure st = structure_arg(structure, name, kSpectralStructures);
            DType precision = precision_of(a);
            bool hermitian = hermitian_arg(st, is_complex(precision), name);
            if (!which_.is_none() && !sigma_value.is_none()) {
                throw ValueError("partial_eig: which does not apply with sigma (the eigenvalues "
                                 "nearest sigma are found); give one of them");
            }
            if (!which_.is_none() && !nb::isinstance<nb::str>(which_)) {
                throw TypeError(std::string("partial_eig: expected a str for 'which', got ") +
                                nb::type_name(which_.type()).c_str() +
                                "; pass a name such as which=\"largest_magnitude\", or None");
            }
            std::optional<std::complex<double>> sigma;
            if (!sigma_value.is_none()) {
                PyObject* p = sigma_value.ptr();
                if (PyBool_Check(p) ||
                    !(PyFloat_Check(p) || PyLong_Check(p) || PyComplex_Check(p))) {
                    throw TypeError(
                        std::string("partial_eig: expected a number for 'sigma', got ") +
                        nb::type_name(sigma_value.type()).c_str() +
                        "; pass a Python int, float or complex, or None");
                }
                sigma = nb::cast<std::complex<double>>(sigma_value);
                if (hermitian && sigma->imag() != 0) {
                    throw ValueError("partial_eig: sigma must be real for a symmetric or "
                                     "Hermitian structure; pass a real sigma, or "
                                     "structure=\"general\" for a complex shift");
                }
            }
            std::string which = which_.is_none() ? (hermitian ? "largest" : "largest_magnitude")
                                                 : nb::cast<std::string>(which_);
            la::PartialOptions checked = partial_options(kk, which, v0, rtol, max_iter, rng, name);
            bool complex_vectors = !hermitian || is_complex(precision) ||
                                   (checked.v0.buffer() && is_complex(checked.v0.dtype()));
            auto layout = [&](std::int64_t rows, std::int64_t cols) {
                if (rows != cols) {
                    throw ValueError("partial_eig: the operator must be square, got " +
                                     std::to_string(rows) + " x " + std::to_string(cols) +
                                     "; use partial_svd for a rectangular operator");
                }
                la::check_k(kk, rows, name);
                return PartialLayout{{partial_dtype(precision, !hermitian), {kk}},
                                     {partial_dtype(precision, complex_vectors), {rows, kk}}};
            };
            nb::object out = each_matrix(
                a, name,
                [&](nb::handle m) {
                    la::PartialOptions o = checked;
                    o.draws = generator_arg(rng, name).reserve();
                    o.precision = precision_of(m);
                    la::Operator op;
                    if (sigma) {
                        o.shift_invert = true;
                        o.sigma = *sigma;
                        op = shift_invert(m, *sigma, hermitian, name);
                    } else {
                        op = operator_arg(m, name, "a", false);
                    }
                    la::PartialResult r = without_gil([&] {
                        return hermitian ? la::partial_eigh(op, o) : la::partial_eig(op, o);
                    });
                    WarningFlags ignored;
                    DType wd = partial_dtype(o.precision, is_complex(r.w.dtype()));
                    DType vd = partial_dtype(o.precision, is_complex(r.v.dtype()));
                    return PartialParts{{cast(r.w, wd, ignored), cast(r.v, vd, ignored)},
                                        r.converged};
                },
                layout);
            nb::tuple t = nb::borrow<nb::tuple>(out);
            nb::list arrays = nb::borrow<nb::list>(t[0]);
            return named("PartialEig", arrays[0], arrays[1], t[1]);
        },
        nb::arg("a"), nb::arg("k").none(), nb::kw_only(), nb::arg("structure").none() = "general",
        nb::arg("which") = nb::none(), nb::arg("sigma") = nb::none(), nb::arg("v0") = nb::none(),
        nb::arg("rtol") = nb::none(), nb::arg("max_iter") = nb::none(), nb::arg("rng") = nb::none(),
        "k eigenpairs of a matrix or operator: thick-restart Lanczos for structure=\"symmetric\" "
        "or \"hermitian\" (w ascending; which \"largest\" by default), Krylov-Schur otherwise (the "
        "most wanted first; "
        "which \"largest_magnitude\" by default); with sigma, the eigenvalues nearest sigma by "
        "shift-invert. converged means the returned pairs are accurate; for "
        "which=\"smallest_magnitude\" use sigma=0 to be sure no nearer eigenvalue is skipped.");
    m.def(
        "partial_svd",
        [](nb::handle a, nb::handle k, nb::handle method_value, nb::handle v0, nb::handle rtol,
           nb::handle max_iter, nb::handle oversamples, nb::handle power_iterations,
           nb::handle rng) {
            const char* name = "partial_svd";
            std::int64_t kk = index_arg(k, name, "k");
            std::string method =
                choice_arg(method_value, name, "method", {"lanczos", "randomized"});
            bool randomized = method == "randomized";
            if (!randomized && (!oversamples.is_none() || !power_iterations.is_none())) {
                throw ValueError("partial_svd: oversamples and power_iterations apply to "
                                 "method=\"randomized\" only; omit them or pass "
                                 "method=\"randomized\"");
            }
            if (randomized && (!v0.is_none() || !rtol.is_none() || !max_iter.is_none())) {
                throw ValueError("partial_svd: v0, rtol and max_iter apply to "
                                 "method=\"lanczos\" only; omit them or pass "
                                 "method=\"lanczos\"");
            }
            std::int64_t over =
                linalg_args::count_arg(oversamples, name, "oversamples", 0).value_or(10);
            std::int64_t power =
                linalg_args::count_arg(power_iterations, name, "power_iterations", 0).value_or(2);
            la::PartialOptions checked =
                partial_options(kk, "largest", v0, rtol, max_iter, rng, name);
            DType precision = precision_of(a);
            bool complex_vectors =
                is_complex(precision) || (checked.v0.buffer() && is_complex(checked.v0.dtype()));
            auto layout = [&](std::int64_t rows, std::int64_t cols) {
                la::check_k(kk, std::min(rows, cols), name);
                DType vd = partial_dtype(precision, complex_vectors);
                return PartialLayout{
                    {vd, {rows, kk}}, {partial_dtype(precision, false), {kk}}, {vd, {kk, cols}}};
            };
            nb::object out = each_matrix(
                a, name,
                [&](nb::handle m) {
                    la::PartialOptions o = checked;
                    o.draws = generator_arg(rng, name).reserve();
                    o.precision = precision_of(m);
                    la::Operator op = operator_arg(m, name, "a", false);
                    la::PartialResult r =
                        without_gil([&] { return la::partial_svd(op, o, method, over, power); });
                    WarningFlags ignored;
                    DType vd = partial_dtype(o.precision, is_complex(r.u.dtype()));
                    return PartialParts{{cast(r.u, vd, ignored),
                                         cast(r.w, partial_dtype(o.precision, false), ignored),
                                         cast(r.v, vd, ignored)},
                                        r.converged};
                },
                layout);
            nb::tuple t = nb::borrow<nb::tuple>(out);
            nb::list arrays = nb::borrow<nb::list>(t[0]);
            return named("PartialSVD", arrays[0], arrays[1], arrays[2], t[1]);
        },
        nb::arg("a"), nb::arg("k").none(), nb::kw_only(), nb::arg("method").none() = "lanczos",
        nb::arg("v0") = nb::none(), nb::arg("rtol") = nb::none(), nb::arg("max_iter") = nb::none(),
        nb::arg("oversamples") = nb::none(), nb::arg("power_iterations") = nb::none(),
        nb::arg("rng") = nb::none(),
        "The k largest singular triplets by thick-restart Golub-Kahan-Lanczos bidiagonalization "
        "or by randomized range finding (method=\"randomized\": oversamples, default 10, and "
        "power_iterations, default 2).");
    m.def(
        "toeplitz",
        [](nb::handle c, nb::handle r) {
            NDArray cc = array_arg(c, "toeplitz", "c");
            NDArray rr;
            if (!r.is_none()) {
                rr = array_arg(r, "toeplitz", "r");
            }
            return nb::cast(la::toeplitz(cc, r.is_none() ? nullptr : &rr));
        },
        nb::arg("c"), nb::kw_only(), nb::arg("r") = nb::none(),
        "Toeplitz matrix with first column c and first row r (r[0] is not read; without r, "
        "conj(c), a Hermitian Toeplitz matrix).");
    m.def(
        "circulant",
        [](nb::handle c) { return nb::cast(la::circulant(array_arg(c, "circulant", "c"))); },
        nb::arg("c"), "Circulant matrix with first column c.");
    m.def(
        "hankel",
        [](nb::handle c, nb::handle r) {
            NDArray cc = array_arg(c, "hankel", "c");
            NDArray rr;
            if (!r.is_none()) {
                rr = array_arg(r, "hankel", "r");
            }
            return nb::cast(la::hankel(cc, r.is_none() ? nullptr : &rr));
        },
        nb::arg("c"), nb::kw_only(), nb::arg("r") = nb::none(),
        "Hankel matrix with first column c and last row r (r[0] is not read; zeros without r).");
    m.def(
        "matrix_power",
        [](nb::handle a, nb::handle n_value) {
            std::int64_t n = index_arg(n_value, "matrix_power", "n");
            NDArray x = array_arg(a, "matrix_power", "a");
            la::Conditioning c;
            NDArray out = compute(x.size(), [&] { return la::matrix_power(x, n, c); });
            warn_conditioning("matrix_power", c);
            return nb::cast(out);
        },
        nb::arg("a"), nb::arg("n").none(),
        "Integer matrix power by repeated squaring; a negative n inverts first.");
    m.def(
        "ldl",
        [](nb::handle a, nb::handle structure) {
            la::Structure s = structure_arg(structure, "ldl",
                                            {la::Structure::Symmetric, la::Structure::Hermitian});
            NDArray x = array_arg(a, "ldl", "a");
            NDArray l;
            NDArray d;
            NDArray perm;
            compute(x.size(), [&] { la::ldl(x, s == la::Structure::Hermitian, l, d, perm); });
            return named("LDL", nb::cast(l), nb::cast(d), nb::cast(perm));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("structure").none() = "hermitian",
        "Bunch-Kaufman factorization a[permutation][:, permutation] = l @ d @ l^H (l^T for a "
        "complex symmetric matrix) from the lower triangle.");
    m.def(
        "cholesky_update",
        [](nb::handle c, nb::handle v, nb::handle downdate, nb::handle structure) {
            la::Structure s = structure_arg(structure, "cholesky_update",
                                            {la::Structure::Lower, la::Structure::Upper});
            NDArray f = array_arg(c, "cholesky_update", "c");
            NDArray x = array_arg(v, "cholesky_update", "v");
            bool down = flag(downdate, "cholesky_update", "downdate");
            return nb::cast(compute(f.size(), [&] {
                return la::cholesky_update(f, x, down, s == la::Structure::Upper);
            }));
        },
        nb::arg("c"), nb::arg("v"), nb::kw_only(), nb::arg("downdate") = false,
        nb::arg("structure").none() = "lower",
        "Cholesky factor of a + v v^H (a - v v^H with downdate=True) from the factor c of a, in "
        "the same triangle.");
    m.def(
        "solve_banded",
        [](nb::handle ab, nb::handle b, nb::handle lower_value, nb::handle upper_bandwidth,
           nb::handle structure) {
            std::int64_t lower_bandwidth =
                index_arg(lower_value, "solve_banded", "lower_bandwidth");
            la::Structure s =
                structure_arg(structure, "solve_banded",
                              {la::Structure::General, la::Structure::PositiveDefinite});
            bool pd = s == la::Structure::PositiveDefinite;
            std::int64_t upper = 0;
            if (pd && !upper_bandwidth.is_none()) {
                throw ValueError("solve_banded: upper_bandwidth applies to structure=\"general\" "
                                 "only; a positive definite band is stored by its lower band");
            }
            if (!pd) {
                if (upper_bandwidth.is_none()) {
                    throw ValueError("solve_banded: structure=\"general\" needs upper_bandwidth, "
                                     "the number of bands above the diagonal; pass "
                                     "upper_bandwidth=0 or more");
                }
                upper = index_arg(upper_bandwidth, "solve_banded", "upper_bandwidth");
            }
            NDArray x = array_arg(ab, "solve_banded", "ab");
            NDArray y = array_arg(b, "solve_banded", "b");
            la::Conditioning c;
            NDArray out = compute(x.size() + y.size(), [&] {
                return la::solve_banded(x, y, lower_bandwidth, upper, pd, c);
            });
            warn_conditioning("solve_banded", c);
            return nb::cast(out);
        },
        nb::arg("ab"), nb::arg("b"), nb::kw_only(), nb::arg("lower_bandwidth").none(),
        nb::arg("upper_bandwidth") = nb::none(), nb::arg("structure").none() = "general",
        "Solve a banded system in LAPACK band storage ab[upper_bandwidth + i - j, j] = a[i, j] "
        "(the lower band ab[i - j, j] for structure=\"positive_definite\").");
    m.def(
        "solve_toeplitz",
        [](nb::handle c, nb::handle r, nb::handle b) {
            NDArray cc = array_arg(c, "solve_toeplitz", "c");
            NDArray rr = array_arg(r, "solve_toeplitz", "r");
            NDArray bb = array_arg(b, "solve_toeplitz", "b");
            la::Conditioning cond;
            NDArray x = compute(cc.size() * std::max<std::int64_t>(bb.size(), 1),
                                [&] { return la::solve_toeplitz(cc, rr, bb, cond); });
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
            NDArray qq = array_arg(q, "qr_update", "q");
            NDArray rr = array_arg(r, "qr_update", "r");
            NDArray uu = array_arg(u, "qr_update", "u");
            NDArray vv = array_arg(v, "qr_update", "v");
            NDArray qo;
            NDArray ro;
            compute(qq.size() + rr.size(), [&] { la::qr_update(qq, rr, uu, vv, qo, ro); });
            return named("QR", nb::cast(qo), nb::cast(ro));
        },
        nb::arg("q"), nb::arg("r"), nb::arg("u"), nb::arg("v"),
        "QR factors of a + u v^H from the factors (complete or thin) of a, in O(n^2).");
    m.def(
        "qr_insert",
        [](nb::handle q, nb::handle r, nb::handle x, nb::handle k_value, nb::handle axis_value) {
            std::int64_t k = index_arg(k_value, "qr_insert", "k");
            int axis = axis_arg(axis_value, "qr_insert");
            NDArray qq = array_arg(q, "qr_insert", "q");
            NDArray rr = array_arg(r, "qr_insert", "r");
            NDArray xx = array_arg(x, "qr_insert", "x");
            NDArray qo;
            NDArray ro;
            compute(qq.size() + rr.size(), [&] { la::qr_insert(qq, rr, xx, k, axis, qo, ro); });
            return named("QR", nb::cast(qo), nb::cast(ro));
        },
        nb::arg("q"), nb::arg("r"), nb::arg("x"), nb::arg("k").none(), nb::kw_only(),
        nb::arg("axis").none(),
        "QR factors after inserting rows (axis=0) or columns (axis=1) x before index k.");
    m.def(
        "qr_delete",
        [](nb::handle q, nb::handle r, nb::handle k_value, nb::handle count_value,
           nb::handle axis_value) {
            std::int64_t k = index_arg(k_value, "qr_delete", "k");
            std::int64_t count = index_arg(count_value, "qr_delete", "count");
            int axis = axis_arg(axis_value, "qr_delete");
            NDArray qq = array_arg(q, "qr_delete", "q");
            NDArray rr = array_arg(r, "qr_delete", "r");
            NDArray qo;
            NDArray ro;
            compute(qq.size() + rr.size(), [&] { la::qr_delete(qq, rr, k, count, axis, qo, ro); });
            return named("QR", nb::cast(qo), nb::cast(ro));
        },
        nb::arg("q"), nb::arg("r"), nb::arg("k").none(), nb::kw_only(), nb::arg("count").none() = 1,
        nb::arg("axis").none(),
        "QR factors after deleting `count` rows (axis=0) or columns (axis=1) "
        "from index k on.");
    auto sort_arg = [](nb::handle sort, const char* function) {
        if (sort.is_none()) {
            return la::SchurSort::None;
        }
        if (!nb::isinstance<nb::str>(sort)) {
            throw ValueError(std::string(function) +
                             ": sort must be None, \"left_half_plane\", \"right_half_plane\", "
                             "\"inside_unit_circle\" or \"outside_unit_circle\", got " +
                             nb::type_name(sort.type()).c_str() +
                             "; pass one of these strings or None");
        }
        return la::parse_sort(nb::cast<std::string>(sort), function);
    };
    // output=None follows the input: the real form for real input, the complex form for complex
    // input. "real" with complex input conflicts with the dtype (TypeError).
    auto output_arg = [](nb::handle output, bool complex_input, const char* function) {
        if (output.is_none()) {
            return complex_input;
        }
        std::string value = nb::isinstance<nb::str>(output) ? nb::cast<std::string>(output) : "";
        if (value != "real" && value != "complex") {
            throw ValueError(std::string(function) +
                             ": output must be None, \"real\" or \"complex\", got " +
                             nb::cast<std::string>(nb::repr(output)) +
                             "; use output=None, \"real\" or \"complex\"");
        }
        if (value == "real" && complex_input) {
            throw TypeError(std::string(function) +
                            ": output=\"real\" conflicts with complex input, which has no real "
                            "form; use output=None or \"complex\"");
        }
        return value == "complex";
    };
    m.def(
        "hessenberg",
        [](nb::handle a) {
            NDArray x = array_arg(a, "hessenberg", "a");
            NDArray h;
            NDArray q;
            compute(x.size(), [&] { la::hessenberg(x, h, q); });
            return named("Hessenberg", nb::cast(h), nb::cast(q));
        },
        nb::arg("a"), "Hessenberg form a = q @ h @ q^H.");
    m.def(
        "schur",
        [sort_arg, output_arg](nb::handle a, nb::handle output, nb::handle sort) {
            NDArray x = array_arg(a, "schur", "a");
            bool cx = output_arg(output, is_complex(x.dtype()), "schur");
            la::SchurSort srt = sort_arg(sort, "schur");
            NDArray t;
            NDArray z;
            NDArray c;
            compute(x.size(), [&] { la::schur(x, cx, srt, t, z, c); });
            return named("Schur", nb::cast(t), nb::cast(z), result(c));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("output").none() = nb::none(),
        nb::arg("sort") = nb::none(),
        "Schur form a = z @ t @ z^H; with `sort` the `count` selected eigenvalues come first, so "
        "that z[:, :count] spans their invariant subspace.");
    m.def(
        "qz",
        [sort_arg, output_arg](nb::handle a, nb::handle b, nb::handle output, nb::handle sort) {
            NDArray x = array_arg(a, "qz", "a");
            NDArray y = array_arg(b, "qz", "b");
            bool cx = output_arg(output, is_complex(x.dtype()) || is_complex(y.dtype()), "qz");
            la::SchurSort srt = sort_arg(sort, "qz");
            NDArray aa;
            NDArray bb;
            NDArray q;
            NDArray z;
            NDArray c;
            compute(x.size() + y.size(), [&] { la::qz(x, y, cx, srt, aa, bb, q, z, c); });
            return named("QZ", nb::cast(aa), nb::cast(bb), nb::cast(q), nb::cast(z), result(c));
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("output").none() = nb::none(),
        nb::arg("sort") = nb::none(),
        "Generalized Schur form a = q @ aa @ z^H, b = q @ bb @ z^H; with `sort` the `count` "
        "selected eigenvalues come first.");
    m.def(
        "polar",
        [](nb::handle a, nb::handle side_value) {
            std::string side = choice_arg(side_value, "polar", "side", {"right", "left"});
            NDArray x = array_arg(a, "polar", "a");
            NDArray u;
            NDArray p;
            compute(x.size(), [&] { la::polar(x, side == "left", u, p); });
            return named("Polar", nb::cast(u), nb::cast(p));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("side").none() = "right",
        "Polar decomposition a = u @ p (side=\"right\") or p @ u (\"left\").");
    m.def(
        "null_space",
        [](nb::handle a, nb::handle rtol) {
            NDArray x = array_arg(a, "null_space", "a");
            double tol = rtol_arg(rtol, "null_space");
            return nb::cast(compute(x.size(), [&] { return la::null_space(x, tol); }));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("rtol") = nb::none(),
        "Orthonormal basis (columns) of the null space of a matrix.");
    m.def(
        "column_space",
        [](nb::handle a, nb::handle rtol) {
            NDArray x = array_arg(a, "column_space", "a");
            double tol = rtol_arg(rtol, "column_space");
            return nb::cast(compute(x.size(), [&] { return la::column_space(x, tol); }));
        },
        nb::arg("a"), nb::kw_only(), nb::arg("rtol") = nb::none(),
        "Orthonormal basis (columns) of the range of a matrix.");
    m.def(
        "subspace_angles",
        [](nb::handle a, nb::handle b) {
            NDArray x = array_arg(a, "subspace_angles", "a");
            NDArray y = array_arg(b, "subspace_angles", "b");
            return nb::cast(
                compute(x.size() + y.size(), [&] { return la::subspace_angles(x, y); }));
        },
        nb::arg("a"), nb::arg("b"),
        "Principal angles between the column spaces of a and b, ascending.");
    m.def(
        "eig_tridiagonal",
        [](nb::handle d, nb::handle e, nb::handle vectors, nb::handle index_range,
           nb::handle value_range) {
            bool v = flag(vectors, "eig_tridiagonal", "vectors");
            la::EigRange range =
                linalg_args::eig_range(index_range, value_range, "eig_tridiagonal");
            NDArray dd = array_arg(d, "eig_tridiagonal", "d");
            NDArray ee = array_arg(e, "eig_tridiagonal", "e");
            NDArray w;
            NDArray vec;
            // The work grows with the square of the order when vectors are wanted.
            compute(dd.size() * (v ? std::max<std::int64_t>(dd.size(), 1) : 1),
                    [&] { la::eig_tridiagonal(dd, ee, v, range, w, vec); });
            return v ? named("Eig", nb::cast(w), nb::cast(vec)) : nb::cast(w);
        },
        nb::arg("d"), nb::arg("e"), nb::kw_only(), nb::arg("vectors") = true,
        nb::arg("index_range") = nb::none(), nb::arg("value_range") = nb::none(),
        "Eigenvalues (ascending) and vectors of the symmetric tridiagonal matrix with diagonal d "
        "and off-diagonal e.");
    auto matrix_function = [&m](const char* name, NDArray (*f)(const NDArray&, bool),
                                const char* doc) {
        m.def(
            name,
            [name, f](nb::handle a, nb::handle structure) {
                la::Structure s = structure_arg(structure, name, kSpectralStructures);
                NDArray x = array_arg(a, name, "a");
                bool h = hermitian_arg(s, is_complex(x.dtype()), name);
                return nb::cast(compute(x.size(), [&] { return f(x, h); }));
            },
            nb::arg("a"), nb::kw_only(), nb::arg("structure").none() = "general", doc);
    };
    matrix_function("expm", &la::expm,
                    "Matrix exponential (scaling and squaring with Taylor polynomials).");
    matrix_function("sqrtm", &la::sqrtm,
                    "Principal matrix square root (blocked Schur method); nan for real input "
                    "without a real root.");
    matrix_function("logm", &la::logm,
                    "Principal matrix logarithm (inverse scaling and squaring); nan for real "
                    "input without a real logarithm.");
    m.def(
        "solve_sylvester",
        [](nb::handle a, nb::handle b, nb::handle c) {
            NDArray x = array_arg(a, "solve_sylvester", "a");
            NDArray y = array_arg(b, "solve_sylvester", "b");
            NDArray z = array_arg(c, "solve_sylvester", "c");
            la::Conditioning cond;
            NDArray out = compute(x.size() + y.size() + z.size(),
                                  [&] { return la::solve_sylvester(x, y, z, cond); });
            warn_conditioning("solve_sylvester", cond,
                              "equations were nearly singular (a and -b nearly share an "
                              "eigenvalue; smallest relative separation %.2g)");
            return nb::cast(out);
        },
        nb::arg("a"), nb::arg("b"), nb::arg("c"), "Solve a @ x + x @ b = c (Bartels-Stewart).");
    m.def(
        "solve_lyapunov",
        [](nb::handle a, nb::handle q, nb::handle discrete) {
            NDArray x = array_arg(a, "solve_lyapunov", "a");
            NDArray y = array_arg(q, "solve_lyapunov", "q");
            bool disc = flag(discrete, "solve_lyapunov", "discrete");
            la::Conditioning cond;
            NDArray out =
                compute(x.size() + y.size(), [&] { return la::solve_lyapunov(x, y, disc, cond); });
            warn_conditioning("solve_lyapunov", cond,
                              disc ? "equations were nearly singular (eigenvalues of a with "
                                     "lambda_i conj(lambda_j) near 1; smallest relative "
                                     "separation %.2g)"
                                   : "equations were nearly singular (eigenvalues of a and -a^H "
                                     "nearly meet; smallest relative separation %.2g)");
            return nb::cast(out);
        },
        nb::arg("a"), nb::arg("q"), nb::kw_only(), nb::arg("discrete") = false,
        "Solve a @ x + x @ a^H + q = 0, or a @ x @ a^H - x + q = 0 with discrete=True.");
    m.def(
        "solve_riccati",
        [](nb::handle a, nb::handle b, nb::handle q, nb::handle r, nb::handle discrete,
           nb::handle s, nb::handle e) {
            NDArray aa = array_arg(a, "solve_riccati", "a");
            NDArray bb = array_arg(b, "solve_riccati", "b");
            NDArray qq = array_arg(q, "solve_riccati", "q");
            NDArray rr = array_arg(r, "solve_riccati", "r");
            bool disc = flag(discrete, "solve_riccati", "discrete");
            NDArray ss;
            NDArray ee;
            if (!s.is_none()) {
                ss = array_arg(s, "solve_riccati", "s");
            }
            if (!e.is_none()) {
                ee = array_arg(e, "solve_riccati", "e");
            }
            la::Conditioning cond;
            NDArray out = compute(aa.size() + bb.size() + qq.size(), [&] {
                return la::solve_riccati(aa, bb, qq, rr, disc, s.is_none() ? nullptr : &ss,
                                         e.is_none() ? nullptr : &ee, cond);
            });
            warn_conditioning("solve_riccati", cond,
                              "equations had a nearly singular basis of the stable subspace "
                              "(smallest reciprocal condition number %.2g)");
            return nb::cast(out);
        },
        nb::arg("a"), nb::arg("b"), nb::arg("q"), nb::arg("r"), nb::kw_only(),
        nb::arg("discrete") = false, nb::arg("s") = nb::none(), nb::arg("e") = nb::none(),
        "Stabilizing solution of the continuous (or discrete) algebraic Riccati equation.");
}

} // namespace pyst::bind

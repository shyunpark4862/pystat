// SPDX-License-Identifier: MIT
/**
 * @file
 * Factor kinds and their names, and the conversion of each kind's parts to and from the arrays
 * of the saved state.
 */

#include "sparse/factor.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "base/assert.hpp"
#include "base/error.hpp"
#include "linalg/element.hpp"
#include "sparse/factor_detail.hpp"

namespace pyst::sparse {

namespace {

constexpr std::array<std::pair<FactorKind, const char*>, 6> kKindNames{{
    {FactorKind::Cholesky, "cholesky"},
    {FactorKind::Ldlt, "ldlt"},
    {FactorKind::Lu, "lu"},
    {FactorKind::Qr, "qr"},
    {FactorKind::IncompleteLu, "incomplete_lu"},
    {FactorKind::IncompleteCholesky, "incomplete_cholesky"},
}};

/** Reads the saved arrays in order, checking each one's dtype and that the count matches. */
class Reader {
public:
    Reader(const std::vector<NDArray>& arrays, std::size_t expected, const char* kind)
        : arrays_(arrays), kind_(kind) {
        if (arrays.size() != expected) {
            throw ValueError(
                std::string("Factor: the saved state of a ") + kind_ + " factor has " +
                std::to_string(arrays.size()) + " arrays, expected " + std::to_string(expected) +
                "; restore a Factor only from a state that pickling a Factor produced");
        }
    }

    /** The next array, which must be one-dimensional with dtype d (contiguous on return). */
    NDArray next(DType d) {
        const NDArray& a = arrays_[pos_];
        if (a.ndim() != 1 || a.dtype() != d) {
            throw ValueError(
                std::string("Factor: array ") + std::to_string(pos_) + " of the saved state of a " +
                kind_ + " factor must be a 1-d " + std::string(info(d).name) + " array, got " +
                std::to_string(a.ndim()) + "-d " + std::string(info(a.dtype()).name) +
                "; restore a Factor only from a state that pickling a Factor produced");
        }
        ++pos_;
        return a.c_contiguous() ? a : a.copy();
    }

    /** The next array, which must be one-dimensional with dtype d, as a vector of V (the element
     * type of d). */
    template <class V>
    std::vector<V> vector(DType d) {
        NDArray a = next(d);
        std::vector<V> v(static_cast<std::size_t>(a.size()));
        if (!v.empty()) {
            std::memcpy(v.data(), a.data(), v.size() * sizeof(V));
        }
        return v;
    }

    /** The value of the next array, which must hold one element of dtype d. */
    template <class V>
    V scalar(DType d) {
        std::size_t at = pos_;
        NDArray a = next(d);
        if (a.size() != 1) {
            throw ValueError(
                std::string("Factor: array ") + std::to_string(at) + " of the saved state of a " +
                kind_ + " factor must have one element, got " + std::to_string(a.size()) +
                "; restore a Factor only from a state that pickling a Factor produced");
        }
        V v;
        std::memcpy(&v, a.data(), sizeof(V));
        return v;
    }

private:
    const std::vector<NDArray>& arrays_;
    const char* kind_;
    std::size_t pos_ = 0;
};

template <class V>
NDArray one_element(V v, DType d) {
    NDArray a = NDArray::allocate(d, {1});
    std::memcpy(a.data(), &v, sizeof(V));
    return a;
}

} // namespace

const char* factor_kind_name(FactorKind kind) {
    for (const auto& [k, name] : kKindNames) {
        if (k == kind) {
            return name;
        }
    }
    // kKindNames names every kind.
    PYST_ASSERT(false);
    return "";
}

std::optional<FactorKind> factor_kind_from_name(const std::string& name) {
    for (const auto& [k, n] : kKindNames) {
        if (name == n) {
            return k;
        }
    }
    return std::nullopt;
}

std::vector<NDArray> CholeskyParts::to_arrays() const {
    return {};
}

CholeskyParts CholeskyParts::from_arrays(const std::vector<NDArray>& arrays, DType) {
    Reader r(arrays, 0, "cholesky");
    return {};
}

std::vector<NDArray> LdltParts::to_arrays() const {
    return {front_ptr, idx, npiv, lptr, psize, d, e, a_values};
}

LdltParts LdltParts::from_arrays(const std::vector<NDArray>& arrays, DType dtype) {
    Reader r(arrays, 8, "ldlt");
    LdltParts p;
    p.front_ptr = r.next(DType::Int64);
    p.idx = r.next(DType::Int32);
    p.npiv = r.next(DType::Int64);
    p.lptr = r.next(DType::Int64);
    p.psize = r.next(DType::UInt8);
    p.d = r.next(dtype);
    p.e = r.next(dtype);
    p.a_values = r.next(dtype);
    return p;
}

std::vector<NDArray> LuParts::to_arrays() const {
    return {Lp, Li, Lx, Up, Ui, Ux, pinv, q};
}

LuParts LuParts::from_arrays(const std::vector<NDArray>& arrays, DType dtype) {
    Reader r(arrays, 8, "lu");
    LuParts p;
    p.Lp = r.next(DType::Int64);
    p.Li = r.next(DType::Int32);
    p.Lx = r.next(dtype);
    p.Up = r.next(DType::Int64);
    p.Ui = r.next(DType::Int32);
    p.Ux = r.next(dtype);
    p.pinv = r.next(DType::Int32);
    p.q = r.next(DType::Int32);
    return p;
}

std::vector<NDArray> QrParts::to_arrays() const {
    return {front,
            cols_ptr,
            cols,
            rows_ptr,
            rows,
            h_ptr,
            vlen,
            tau,
            v_ptr,
            v,
            r_ptr,
            r,
            one_element(m, DType::Int64),
            one_element(static_cast<std::uint8_t>(transposed ? 1 : 0), DType::UInt8)};
}

QrParts QrParts::from_arrays(const std::vector<NDArray>& arrays, DType dtype) {
    Reader r(arrays, 14, "qr");
    QrParts p;
    p.front = r.next(DType::Int64);
    p.cols_ptr = r.next(DType::Int64);
    p.cols = r.next(DType::Int32);
    p.rows_ptr = r.next(DType::Int64);
    p.rows = r.next(DType::Int32);
    p.h_ptr = r.next(DType::Int64);
    p.vlen = r.next(DType::Int32);
    p.tau = r.next(dtype);
    p.v_ptr = r.next(DType::Int64);
    p.v = r.next(dtype);
    p.r_ptr = r.next(DType::Int64);
    p.r = r.next(dtype);
    p.m = r.scalar<std::int64_t>(DType::Int64);
    p.transposed = r.scalar<std::uint8_t>(DType::UInt8) != 0;
    return p;
}

std::vector<NDArray> IncompleteLuParts::to_arrays() const {
    return {indptr, indices, values, diag};
}

IncompleteLuParts IncompleteLuParts::from_arrays(const std::vector<NDArray>& arrays, DType dtype) {
    Reader r(arrays, 4, "incomplete_lu");
    IncompleteLuParts p;
    p.indptr = r.next(DType::Int64);
    p.indices = r.next(DType::Int32);
    p.values = r.next(dtype);
    p.diag = r.next(DType::Int64);
    return p;
}

std::vector<NDArray> IncompleteCholeskyParts::to_arrays() const {
    return {indptr, indices, values};
}

IncompleteCholeskyParts IncompleteCholeskyParts::from_arrays(const std::vector<NDArray>& arrays,
                                                             DType dtype) {
    Reader r(arrays, 3, "incomplete_cholesky");
    IncompleteCholeskyParts p;
    p.indptr = r.next(DType::Int64);
    p.indices = r.next(DType::Int32);
    p.values = r.next(dtype);
    return p;
}

std::vector<NDArray> symbolic_to_arrays(const Symbolic& s) {
    using linalg::detail::to_array;
    return {to_array(s.perm, DType::Int32),
            to_array(s.super, DType::Int64),
            to_array(s.rows_ptr, DType::Int64),
            to_array(s.rows, DType::Int32),
            to_array(s.value_ptr, DType::Int64),
            to_array(s.col_super, DType::Int32),
            to_array(s.amap, DType::Int64),
            to_array(s.aconj, DType::UInt8),
            s.a_indptr,
            s.a_indices,
            to_array(s.sparent, DType::Int64),
            to_array(s.lptr, DType::Int64),
            to_array(s.lrow, DType::Int32),
            to_array(s.lsrc, DType::Int64),
            to_array(s.lconj, DType::UInt8)};
}

std::shared_ptr<Symbolic> symbolic_from_arrays(std::int64_t n, bool a_csr,
                                               const std::vector<NDArray>& arrays) {
    Reader r(arrays, 15, "symbolic analysis of a");
    auto s = std::make_shared<Symbolic>();
    s->n = n;
    s->perm = r.vector<std::int32_t>(DType::Int32);
    s->super = r.vector<std::int64_t>(DType::Int64);
    s->rows_ptr = r.vector<std::int64_t>(DType::Int64);
    s->rows = r.vector<std::int32_t>(DType::Int32);
    s->value_ptr = r.vector<std::int64_t>(DType::Int64);
    s->col_super = r.vector<std::int32_t>(DType::Int32);
    s->amap = r.vector<std::int64_t>(DType::Int64);
    s->aconj = r.vector<char>(DType::UInt8);
    s->a_csr = a_csr;
    s->a_indptr = r.next(DType::Int64);
    s->a_indices = r.next(DType::Int32);
    s->sparent = r.vector<std::int64_t>(DType::Int64);
    s->lptr = r.vector<std::int64_t>(DType::Int64);
    s->lrow = r.vector<std::int32_t>(DType::Int32);
    s->lsrc = r.vector<std::int64_t>(DType::Int64);
    s->lconj = r.vector<char>(DType::UInt8);
    return s;
}

void derive_parts(Factor& f) {
    if (f.kind == FactorKind::Ldlt) {
        detail::ldlt_derive(f);
    }
}

std::vector<NDArray> parts_to_arrays(const Factor& f) {
    return std::visit([](const auto& p) { return p.to_arrays(); }, f.parts);
}

FactorParts parts_from_arrays(FactorKind kind, DType dtype, const std::vector<NDArray>& arrays) {
    switch (kind) {
    case FactorKind::Cholesky:
        return CholeskyParts::from_arrays(arrays, dtype);
    case FactorKind::Ldlt:
        return LdltParts::from_arrays(arrays, dtype);
    case FactorKind::Lu:
        return LuParts::from_arrays(arrays, dtype);
    case FactorKind::Qr:
        return QrParts::from_arrays(arrays, dtype);
    case FactorKind::IncompleteLu:
        return IncompleteLuParts::from_arrays(arrays, dtype);
    case FactorKind::IncompleteCholesky:
        return IncompleteCholeskyParts::from_arrays(arrays, dtype);
    }
    // The switch covers every kind.
    PYST_ASSERT(false);
    return {};
}

} // namespace pyst::sparse

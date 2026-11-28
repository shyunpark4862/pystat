// SPDX-License-Identifier: MIT
/**
 * @file
 * Element-wise functions on string arrays (`pyst.strings`). Positions count Unicode code points;
 * patterns are literal text. Case mapping, normalization and white space come from utf8proc.
 */

#include <algorithm>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <utf8proc.h>

#include "array/ndarray.hpp"
#include "array/string_heap.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"

namespace pyst::bind {

namespace {

/** A string array argument, or a Python str as a broadcastable one-element array. */
NDArray text_arg(nb::handle value, const char* name, const char* parameter) {
    if (nb::isinstance<NDArray>(value)) {
        NDArray a = nb::cast<NDArray>(value);
        if (a.dtype() != DType::String) {
            throw TypeError(std::string(name) + ": '" + parameter +
                            "' must be a string array; convert with astype(pyst.string)");
        }
        return a;
    }
    if (scalar_kind(value) == PyScalar::Str) {
        WarningFlags ignored;
        NDArray one = scalar_array(value, DType::String, ignored, name);
        return one.with_geometry(one.offset(), {}, {});
    }
    throw TypeError(std::string(name) + ": '" + parameter +
                    "' must be a str or a string array, got " +
                    nb::type_name(value.type()).c_str() + array_hint(value, parameter));
}

std::vector<utf8proc_int32_t> code_points(std::string_view s) {
    std::vector<utf8proc_int32_t> out;
    const auto* p = reinterpret_cast<const utf8proc_uint8_t*>(s.data());
    utf8proc_ssize_t left = static_cast<utf8proc_ssize_t>(s.size());
    while (left > 0) {
        utf8proc_int32_t c = 0;
        utf8proc_ssize_t n = utf8proc_iterate(p, left, &c);
        if (n <= 0) {
            throw ValueError("strings: invalid UTF-8");
        }
        out.push_back(c);
        p += n;
        left -= n;
    }
    return out;
}

std::string encode(const std::vector<utf8proc_int32_t>& cps, std::size_t begin, std::size_t end) {
    std::string out;
    utf8proc_uint8_t buffer[4];
    for (std::size_t i = begin; i < end; ++i) {
        utf8proc_ssize_t n = utf8proc_encode_char(cps[i], buffer);
        out.append(reinterpret_cast<const char*>(buffer), static_cast<std::size_t>(n));
    }
    return out;
}

/** Byte offset of each code point, plus the total length. */
std::vector<std::size_t> boundaries(std::string_view s) {
    std::vector<std::size_t> out;
    const auto* p = reinterpret_cast<const utf8proc_uint8_t*>(s.data());
    std::size_t at = 0;
    while (at < s.size()) {
        out.push_back(at);
        utf8proc_int32_t c = 0;
        utf8proc_ssize_t n =
            utf8proc_iterate(p + at, static_cast<utf8proc_ssize_t>(s.size() - at), &c);
        if (n <= 0) {
            throw ValueError("strings: invalid UTF-8");
        }
        at += static_cast<std::size_t>(n);
    }
    out.push_back(s.size());
    return out;
}

bool is_space(utf8proc_int32_t c) {
    if (c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r' || (c >= 0x1c && c <= 0x1f) ||
        c == 0x85) {
        return true;
    }
    utf8proc_category_t cat = utf8proc_category(c);
    return cat == UTF8PROC_CATEGORY_ZS || cat == UTF8PROC_CATEGORY_ZL ||
           cat == UTF8PROC_CATEGORY_ZP;
}

std::string map_text(std::string_view s, utf8proc_option_t options) {
    utf8proc_uint8_t* out = nullptr;
    utf8proc_ssize_t n = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(s.data()),
                                      static_cast<utf8proc_ssize_t>(s.size()), &out, options);
    if (n < 0) {
        throw ValueError(std::string("strings: ") + utf8proc_errmsg(n));
    }
    std::string text(reinterpret_cast<const char*>(out), static_cast<std::size_t>(n));
    std::free(out);
    return text;
}

/** Broadcast the arguments and call `f` with the strings at each position. */
template <class F>
void each(const std::vector<NDArray>& args, const Shape& shape, F f) {
    std::vector<Shape> strides;
    for (const NDArray& a : args) {
        strides.push_back(broadcast_strides(a, shape));
    }
    std::int64_t n = shape_size(shape, "strings");
    Shape index(shape.size(), 0);
    std::vector<std::string_view> views(args.size());
    // Inline strings live inside their element, so the elements stay here while views exist.
    std::vector<StringElement> held(args.size());
    for (std::int64_t k = 0; k < n; ++k) {
        for (std::size_t j = 0; j < args.size(); ++j) {
            const char* p = args[j].data();
            for (std::size_t d = 0; d < shape.size(); ++d) {
                p += index[d] * strides[j][d];
            }
            std::memcpy(&held[j], p, sizeof(StringElement));
            views[j] = string_of(held[j], args[j].strings().get());
        }
        f(k, views);
        for (std::size_t d = shape.size(); d-- > 0;) {
            if (++index[d] < shape[d]) {
                break;
            }
            index[d] = 0;
        }
    }
}

Shape joint_shape(const std::vector<NDArray>& args, const char* name) {
    Shape s;
    for (const NDArray& a : args) {
        s = broadcast_shapes(s, a.shape(), name);
    }
    return s;
}

nb::object finish(const NDArray& r) {
    if (r.ndim() == 0) {
        return first_to_python(r);
    }
    return nb::cast(r);
}

/** Apply `f` to broadcast arguments, producing strings. */
template <class F>
nb::object strings_out(const std::vector<NDArray>& args, const char* name, F f) {
    Shape shape = joint_shape(args, name);
    NDArray out = NDArray::allocate(DType::String, shape);
    StringHeap* heap = out.strings().get();
    auto* o = reinterpret_cast<StringElement*>(out.data());
    each(args, shape,
         [&](std::int64_t k, const std::vector<std::string_view>& v) { o[k] = heap->make(f(v)); });
    return finish(out);
}

/** Apply `f` to broadcast arguments, producing values of type T stored in dtype `d`. */
template <class T, class F>
nb::object values_out(const std::vector<NDArray>& args, DType d, const char* name, F f) {
    Shape shape = joint_shape(args, name);
    NDArray out = NDArray::allocate(d, shape);
    auto* o = reinterpret_cast<T*>(out.data());
    each(args, shape, [&](std::int64_t k, const std::vector<std::string_view>& v) { o[k] = f(v); });
    return finish(out);
}

std::int64_t count_of(std::string_view s, std::string_view pattern) {
    if (pattern.empty()) {
        return static_cast<std::int64_t>(boundaries(s).size());
    }
    std::int64_t n = 0;
    for (std::size_t at = s.find(pattern); at != std::string_view::npos;
         at = s.find(pattern, at + pattern.size())) {
        ++n;
    }
    return n;
}

/** Code-point index of a byte offset. */
std::int64_t code_point_index(std::string_view s, std::size_t byte) {
    std::vector<std::size_t> b = boundaries(s);
    return static_cast<std::int64_t>(std::lower_bound(b.begin(), b.end(), byte) - b.begin());
}

} // namespace

void bind_strings(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("strings", "Element-wise functions on string arrays.");

    m.def(
        "length",
        [](nb::handle x, const std::string& unit) {
            if (unit != "code_points" && unit != "bytes") {
                throw ValueError("length: unit must be \"code_points\" or \"bytes\", got \"" +
                                 unit + "\"; pass unit=\"code_points\" or unit=\"bytes\"");
            }
            bool bytes = unit == "bytes";
            return values_out<std::int64_t>(
                {text_arg(x, "length", "x")}, DType::Int64, "length", [bytes](const auto& v) {
                    return bytes ? static_cast<std::int64_t>(v[0].size())
                                 : static_cast<std::int64_t>(code_points(v[0]).size());
                });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("unit") = "code_points",
        "Length of each string in code points (or bytes of UTF-8).");

    m.def(
        "lower",
        [](nb::handle x, nb::handle fold) {
            if (!PyBool_Check(fold.ptr())) {
                throw TypeError("lower: 'fold' must be True or False; pass fold=True or "
                                "fold=False");
            }
            bool full_fold = fold.ptr() == Py_True;
            return strings_out({text_arg(x, "lower", "x")}, "lower", [full_fold](const auto& v) {
                if (full_fold) {
                    return map_text(
                        v[0], static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_CASEFOLD));
                }
                std::vector<utf8proc_int32_t> cps = code_points(v[0]);
                for (auto& c : cps) {
                    c = utf8proc_tolower(c);
                }
                return encode(cps, 0, cps.size());
            });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("fold") = false,
        "Lower case; fold=True applies full Unicode case folding for caseless comparison.");

    m.def(
        "upper",
        [](nb::handle x) {
            return strings_out({text_arg(x, "upper", "x")}, "upper", [](const auto& v) {
                std::vector<utf8proc_int32_t> cps = code_points(v[0]);
                for (auto& c : cps) {
                    c = utf8proc_toupper(c);
                }
                return encode(cps, 0, cps.size());
            });
        },
        nb::arg("x"), "Upper case by the simple Unicode case mappings.");

    m.def(
        "normalize",
        [](nb::handle x, const std::string& form) {
            int options = UTF8PROC_STABLE;
            if (form == "NFC") {
                options |= UTF8PROC_COMPOSE;
            } else if (form == "NFD") {
                options |= UTF8PROC_DECOMPOSE;
            } else if (form == "NFKC") {
                options |= UTF8PROC_COMPOSE | UTF8PROC_COMPAT;
            } else if (form == "NFKD") {
                options |= UTF8PROC_DECOMPOSE | UTF8PROC_COMPAT;
            } else {
                throw ValueError("normalize: form must be \"NFC\", \"NFD\", \"NFKC\" or \"NFKD\", "
                                 "got \"" +
                                 form + "\"; pass one of these, for example form=\"NFC\"");
            }
            return strings_out({text_arg(x, "normalize", "x")}, "normalize",
                               [options](const auto& v) {
                                   return map_text(v[0], static_cast<utf8proc_option_t>(options));
                               });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("form") = "NFC", "Unicode normalization form.");

    m.def(
        "strip",
        [](nb::handle x, nb::handle chars, const std::string& side) {
            if (side != "both" && side != "left" && side != "right") {
                throw ValueError("strip: side must be \"both\", \"left\" or \"right\", got \"" +
                                 side + "\"; pass one of these, for example side=\"left\"");
            }
            std::optional<std::vector<utf8proc_int32_t>> set;
            if (!chars.is_none()) {
                if (scalar_kind(chars) != PyScalar::Str) {
                    throw TypeError("strip: 'chars' must be a str; pass the characters to "
                                    "remove as one str, for example chars=\" .\"");
                }
                set = code_points(nb::cast<std::string>(chars));
            }
            bool left = side != "right", right = side != "left";
            return strings_out({text_arg(x, "strip", "x")}, "strip", [&](const auto& v) {
                std::vector<utf8proc_int32_t> cps = code_points(v[0]);
                auto drop = [&](utf8proc_int32_t c) {
                    return set ? std::find(set->begin(), set->end(), c) != set->end() : is_space(c);
                };
                std::size_t b = 0, e = cps.size();
                while (left && b < e && drop(cps[b])) {
                    ++b;
                }
                while (right && e > b && drop(cps[e - 1])) {
                    --e;
                }
                return encode(cps, b, e);
            });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("chars") = nb::none(), nb::arg("side") = "both",
        "Remove white space (or the given characters) from one or both ends.");

    m.def(
        "pad",
        [](nb::handle x, nb::handle width_value, const std::string& side, const std::string& fill) {
            std::int64_t width = index_arg(width_value, "pad", "length");
            if (side != "both" && side != "left" && side != "right") {
                throw ValueError("pad: side must be \"left\", \"right\" or \"both\", got \"" +
                                 side + "\"; pass one of these, for example side=\"right\"");
            }
            std::vector<utf8proc_int32_t> f = code_points(fill);
            if (f.size() != 1) {
                throw ValueError("pad: value must be one character; pass a str of length 1, "
                                 "for example value=\" \"");
            }
            std::string unit = encode(f, 0, 1);
            return strings_out({text_arg(x, "pad", "x")}, "pad", [&](const auto& v) {
                std::int64_t n = static_cast<std::int64_t>(code_points(v[0]).size());
                std::int64_t missing = std::max<std::int64_t>(0, width - n);
                std::int64_t before = side == "left" ? missing : side == "right" ? 0 : missing / 2;
                std::string out;
                for (std::int64_t i = 0; i < before; ++i) {
                    out += unit;
                }
                out += v[0];
                for (std::int64_t i = 0; i < missing - before; ++i) {
                    out += unit;
                }
                return out;
            });
        },
        nb::arg("x"), nb::arg("length"), nb::kw_only(), nb::arg("side") = "left",
        nb::arg("value") = " ",
        "Pad to at least `width` code points; side=\"left\" pads before the text.");

    m.def(
        "contains",
        [](nb::handle x, nb::handle pattern) {
            return values_out<bool>(
                {text_arg(x, "contains", "x"), text_arg(pattern, "contains", "pattern")},
                DType::Bool, "contains",
                [](const auto& v) { return v[0].find(v[1]) != std::string_view::npos; });
        },
        nb::arg("x"), nb::arg("pattern"), "True where the text contains the pattern.");

    m.def(
        "starts_with",
        [](nb::handle x, nb::handle prefix) {
            return values_out<bool>(
                {text_arg(x, "starts_with", "x"), text_arg(prefix, "starts_with", "prefix")},
                DType::Bool, "starts_with", [](const auto& v) { return v[0].starts_with(v[1]); });
        },
        nb::arg("x"), nb::arg("prefix"), "True where the text starts with the prefix.");

    m.def(
        "ends_with",
        [](nb::handle x, nb::handle suffix) {
            return values_out<bool>(
                {text_arg(x, "ends_with", "x"), text_arg(suffix, "ends_with", "suffix")},
                DType::Bool, "ends_with", [](const auto& v) { return v[0].ends_with(v[1]); });
        },
        nb::arg("x"), nb::arg("suffix"), "True where the text ends with the suffix.");

    m.def(
        "count",
        [](nb::handle x, nb::handle pattern) {
            return values_out<std::int64_t>(
                {text_arg(x, "count", "x"), text_arg(pattern, "count", "pattern")}, DType::Int64,
                "count", [](const auto& v) { return count_of(v[0], v[1]); });
        },
        nb::arg("x"), nb::arg("pattern"), "Number of non-overlapping occurrences of the pattern.");

    m.def(
        "find",
        [](nb::handle x, nb::handle pattern, nb::handle from_end) {
            if (!PyBool_Check(from_end.ptr())) {
                throw TypeError("find: 'from_end' must be True or False; pass from_end=True or "
                                "from_end=False");
            }
            bool last = from_end.ptr() == Py_True;
            return values_out<std::int64_t>(
                {text_arg(x, "find", "x"), text_arg(pattern, "find", "pattern")}, DType::Int64,
                "find", [last](const auto& v) {
                    std::size_t at = last ? v[0].rfind(v[1]) : v[0].find(v[1]);
                    return at == std::string_view::npos ? std::int64_t{-1}
                                                        : code_point_index(v[0], at);
                });
        },
        nb::arg("x"), nb::arg("pattern"), nb::kw_only(), nb::arg("from_end") = false,
        "Code-point position of the first (or last) occurrence, or -1.");

    m.def(
        "replace",
        [](nb::handle x, nb::handle old_value, nb::handle new_value, nb::handle count_value) {
            std::int64_t limit =
                count_value.is_none() ? -1 : index_arg(count_value, "replace", "max_replacements");
            return strings_out({text_arg(x, "replace", "x"), text_arg(old_value, "replace", "old"),
                                text_arg(new_value, "replace", "new")},
                               "replace", [limit](const auto& v) {
                                   std::string out;
                                   std::string_view s = v[0], old = v[1], repl = v[2];
                                   if (old.empty()) {
                                       return std::string(s);
                                   }
                                   std::size_t at = 0;
                                   std::int64_t done = 0;
                                   while (limit < 0 || done < limit) {
                                       std::size_t hit = s.find(old, at);
                                       if (hit == std::string_view::npos) {
                                           break;
                                       }
                                       out.append(s.substr(at, hit - at));
                                       out.append(repl);
                                       at = hit + old.size();
                                       ++done;
                                   }
                                   out.append(s.substr(at));
                                   return out;
                               });
        },
        nb::arg("x"), nb::arg("old"), nb::arg("new"), nb::kw_only(),
        nb::arg("max_replacements") = nb::none(),
        "Replace occurrences of `old` with `new`, at most `count` times when given.");

    m.def(
        "slice",
        [](nb::handle x, nb::handle start, nb::handle stop) {
            std::optional<std::int64_t> a, b;
            if (!start.is_none()) {
                a = index_arg(start, "slice", "start");
            }
            if (!stop.is_none()) {
                b = index_arg(stop, "slice", "stop");
            }
            return strings_out({text_arg(x, "slice", "x")}, "slice", [&](const auto& v) {
                std::vector<utf8proc_int32_t> cps = code_points(v[0]);
                auto n = static_cast<std::int64_t>(cps.size());
                auto clamp = [n](std::int64_t i) {
                    return std::clamp<std::int64_t>(i < 0 ? i + n : i, 0, n);
                };
                std::int64_t lo = a ? clamp(*a) : 0, hi = b ? clamp(*b) : n;
                return hi > lo
                           ? encode(cps, static_cast<std::size_t>(lo), static_cast<std::size_t>(hi))
                           : std::string();
            });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("start") = nb::none(), nb::arg("stop") = nb::none(),
        "Code points [start, stop) of each string; negative positions count from the end.");

    m.def(
        "concat",
        [](nb::handle arrays_value, const std::string& sep) {
            nb::tuple xs = sequence_arg(arrays_value, "strings.concat", "arrays");
            std::vector<NDArray> args;
            for (nb::handle h : xs) {
                args.push_back(text_arg(h, "concat", "xs"));
            }
            if (args.empty()) {
                throw ValueError("concat: needs at least one array; pass a non-empty list of "
                                 "arrays");
            }
            return strings_out(args, "concat", [&sep](const auto& v) {
                std::string out;
                for (std::size_t i = 0; i < v.size(); ++i) {
                    if (i > 0) {
                        out += sep;
                    }
                    out.append(v[i]);
                }
                return out;
            });
        },
        nb::arg("arrays"), nb::kw_only(), nb::arg("separator") = "",
        "Element-wise concatenation of the strings of several arrays (a list or tuple), with "
        "`separator` between the parts.");

    m.def(
        "split",
        [](nb::handle x, nb::handle sep_value, nb::handle max_value) {
            NDArray a = text_arg(x, "split", "x");
            if (a.ndim() != 1) {
                throw ValueError("split: x must be one-dimensional; flatten it with "
                                 "x.reshape(-1)");
            }
            std::optional<std::string> sep;
            if (!sep_value.is_none()) {
                sep = nb::cast<std::string>(sep_value);
                if (sep->empty()) {
                    throw ValueError(
                        "split: separator must not be empty; leave it out to split at whitespace");
                }
            }
            std::int64_t limit =
                max_value.is_none() ? -1 : index_arg(max_value, "split", "max_splits");
            std::vector<std::string> parts;
            std::vector<std::int64_t> offsets{0};
            each({a}, a.shape(), [&](std::int64_t, const std::vector<std::string_view>& v) {
                std::string_view s = v[0];
                std::int64_t splits = 0;
                if (sep) {
                    std::size_t at = 0;
                    while (limit < 0 || splits < limit) {
                        std::size_t hit = s.find(*sep, at);
                        if (hit == std::string_view::npos) {
                            break;
                        }
                        parts.emplace_back(s.substr(at, hit - at));
                        at = hit + sep->size();
                        ++splits;
                    }
                    parts.emplace_back(s.substr(at));
                } else {
                    // Runs of white space separate the parts, and none are empty.
                    std::vector<utf8proc_int32_t> cps = code_points(s);
                    std::size_t i = 0;
                    while (i < cps.size()) {
                        while (i < cps.size() && is_space(cps[i])) {
                            ++i;
                        }
                        if (i == cps.size()) {
                            break;
                        }
                        std::size_t j = i;
                        if (limit >= 0 && splits >= limit) {
                            std::size_t e = cps.size();
                            while (e > i && is_space(cps[e - 1])) {
                                --e;
                            }
                            parts.push_back(encode(cps, i, e));
                            break;
                        }
                        while (j < cps.size() && !is_space(cps[j])) {
                            ++j;
                        }
                        parts.push_back(encode(cps, i, j));
                        ++splits;
                        i = j;
                    }
                }
                offsets.push_back(static_cast<std::int64_t>(parts.size()));
            });
            NDArray values =
                NDArray::allocate(DType::String, {static_cast<std::int64_t>(parts.size())});
            auto* o = reinterpret_cast<StringElement*>(values.data());
            for (std::size_t k = 0; k < parts.size(); ++k) {
                o[k] = values.strings()->make(parts[k]);
            }
            NDArray off =
                NDArray::allocate(DType::Int64, {static_cast<std::int64_t>(offsets.size())});
            std::memcpy(off.data(), offsets.data(), offsets.size() * sizeof(std::int64_t));
            return nb::make_tuple(values, off);
        },
        nb::arg("x"), nb::kw_only(), nb::arg("separator") = nb::none(),
        nb::arg("max_splits") = nb::none(),
        "Split each string; returns (values, offsets): the parts of string i are "
        "values[offsets[i]:offsets[i + 1]]. Without sep, runs of white space separate parts.");

    m.def(
        "join",
        [](nb::handle values_value, nb::handle offsets_value, const std::string& sep) {
            NDArray values = text_arg(values_value, "join", "values");
            if (!nb::isinstance<NDArray>(offsets_value)) {
                throw TypeError("join: offsets must be an int64 array; pass the offsets "
                                "returned by pyst.strings.split");
            }
            NDArray offsets = nb::cast<NDArray>(offsets_value);
            if (offsets.dtype() != DType::Int64 || offsets.ndim() != 1 || offsets.size() < 1) {
                throw ValueError(
                    "join: offsets must be a one-dimensional int64 array with at "
                    "least one entry; pass the offsets returned by pyst.strings.split");
            }
            NDArray flat_values = values.reshaped({values.size()}).copy();
            NDArray off = offsets.copy();
            const auto* o = reinterpret_cast<const std::int64_t*>(off.data());
            const auto* e = reinterpret_cast<const StringElement*>(flat_values.data());
            std::int64_t n = off.size() - 1;
            NDArray out = NDArray::allocate(DType::String, {n});
            auto* w = reinterpret_cast<StringElement*>(out.data());
            for (std::int64_t i = 0; i < n; ++i) {
                if (o[i] < 0 || o[i + 1] < o[i] || o[i + 1] > flat_values.size()) {
                    throw ValueError("join: offsets must be increasing and within values; pass "
                                     "offsets from 0 to the length of values in increasing order");
                }
                std::string joined;
                for (std::int64_t k = o[i]; k < o[i + 1]; ++k) {
                    if (k > o[i]) {
                        joined += sep;
                    }
                    joined.append(string_of(e[k], flat_values.strings().get()));
                }
                w[i] = out.strings()->make(joined);
            }
            return out;
        },
        nb::arg("values"), nb::arg("offsets"), nb::kw_only(), nb::arg("separator") = "",
        "Join segments values[offsets[i]:offsets[i + 1]] into one string each, the inverse of "
        "split.");

    m.def(
        "_layout",
        [](const NDArray& x) {
            if (x.dtype() != DType::String) {
                throw TypeError("_layout: x must be a string array; pass an array of dtype "
                                "string");
            }
            // Elements in C order, then the written bytes of every heap block.
            NDArray c = x.copy();
            nb::bytes elements(c.data(),
                               static_cast<std::size_t>(c.size()) * sizeof(StringElement));
            nb::list blocks;
            for (std::string_view b : c.strings()->contents()) {
                blocks.append(nb::bytes(b.data(), b.size()));
            }
            return nb::make_tuple(elements, blocks);
        },
        nb::arg("x"),
        "The element bytes and heap blocks of a string array, for checks of the heap layout.");
}

} // namespace pyst::bind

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
#include "strings/functions.hpp"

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

/** A str option, or TypeError naming the function `name` and the option. */
std::string str_option(nb::handle value, const char* name, const char* parameter,
                       const char* example) {
    if (scalar_kind(value) != PyScalar::Str) {
        throw TypeError(std::string(name) + ": '" + parameter + "' must be a str, got " +
                        nb::type_name(value.type()).c_str() + "; pass a str, for example " +
                        parameter + "=" + example);
    }
    return nb::cast<std::string>(value);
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

nb::object finish(const NDArray& r) {
    if (r.ndim() == 0) {
        return first_to_python(r);
    }
    return nb::cast(r);
}

/** Run a kernel on `elements` elements, without the GIL when there are many. */
template <class F>
nb::object run(std::int64_t elements, F&& kernel) {
    return finish(maybe_without_gil(elements, std::forward<F>(kernel)));
}

std::int64_t joint_size(const std::vector<NDArray>& args) {
    std::int64_t n = 1;
    for (const NDArray& a : args) {
        n = std::max(n, a.size());
    }
    return n;
}

nb::object search_of(nb::handle x, nb::handle pattern, strings::Search kind, const char* name,
                     const char* parameter) {
    std::vector<NDArray> args{text_arg(x, name, "x"), text_arg(pattern, name, parameter)};
    return run(joint_size(args), [&] { return strings::search(args, kind, name); });
}

} // namespace

void bind_strings(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("strings", "Element-wise functions on string arrays.");

    m.def(
        "length",
        [](nb::handle x, nb::handle unit_value) {
            std::string unit = str_option(unit_value, "length", "unit", "\"bytes\"");
            if (unit != "code_points" && unit != "bytes") {
                throw ValueError("length: unit must be \"code_points\" or \"bytes\", got \"" +
                                 unit + "\"; pass unit=\"code_points\" or unit=\"bytes\"");
            }
            NDArray a = text_arg(x, "length", "x");
            return run(a.size(), [&] { return strings::length(a, unit == "bytes"); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("unit").none() = "code_points",
        "Length of each string in code points (or bytes of UTF-8).");

    m.def(
        "lower",
        [](nb::handle x, nb::handle fold) {
            if (!PyBool_Check(fold.ptr())) {
                throw TypeError("lower: 'fold' must be True or False; pass fold=True or "
                                "fold=False");
            }
            NDArray a = text_arg(x, "lower", "x");
            strings::CaseMap map =
                fold.ptr() == Py_True ? strings::CaseMap::Fold : strings::CaseMap::Lower;
            return run(a.size(), [&] { return strings::change_case(a, map); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("fold") = false,
        "Lower case; fold=True applies full Unicode case folding for caseless comparison.");

    m.def(
        "upper",
        [](nb::handle x) {
            NDArray a = text_arg(x, "upper", "x");
            return run(a.size(), [&] { return strings::change_case(a, strings::CaseMap::Upper); });
        },
        nb::arg("x"), "Upper case by the simple Unicode case mappings.");

    m.def(
        "normalize",
        [](nb::handle x, nb::handle form_value) {
            std::string form = str_option(form_value, "normalize", "form", "\"NFC\"");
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
            NDArray a = text_arg(x, "normalize", "x");
            return run(a.size(), [&] { return strings::normalize(a, options); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("form").none() = "NFC", "Unicode normalization form.");

    m.def(
        "strip",
        [](nb::handle x, nb::handle chars, nb::handle side_value) {
            std::string side = str_option(side_value, "strip", "side", "\"left\"");
            if (side != "both" && side != "left" && side != "right") {
                throw ValueError("strip: side must be \"both\", \"left\" or \"right\", got \"" +
                                 side + "\"; pass one of these, for example side=\"left\"");
            }
            std::optional<std::string> set;
            if (!chars.is_none()) {
                if (scalar_kind(chars) != PyScalar::Str) {
                    throw TypeError("strip: 'chars' must be a str; pass the characters to "
                                    "remove as one str, for example chars=\" .\"");
                }
                set = nb::cast<std::string>(chars);
            }
            NDArray a = text_arg(x, "strip", "x");
            bool left = side != "right", right = side != "left";
            return run(a.size(), [&] { return strings::strip(a, set, left, right); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("chars") = nb::none(), nb::arg("side").none() = "both",
        "Remove white space (or the given characters) from one or both ends.");

    m.def(
        "pad",
        [](nb::handle x, nb::handle length_value, nb::handle side_value, nb::handle fill_value) {
            std::int64_t width = index_arg(length_value, "pad", "length");
            std::string side = str_option(side_value, "pad", "side", "\"right\"");
            std::string fill = str_option(fill_value, "pad", "value", "\"0\"");
            if (side != "both" && side != "left" && side != "right") {
                throw ValueError("pad: side must be \"left\", \"right\" or \"both\", got \"" +
                                 side + "\"; pass one of these, for example side=\"right\"");
            }
            if (code_points(fill).size() != 1) {
                throw ValueError("pad: value must be one character; pass a str of length 1, "
                                 "for example value=\" \"");
            }
            NDArray a = text_arg(x, "pad", "x");
            strings::Side where = side == "left"    ? strings::Side::Left
                                  : side == "right" ? strings::Side::Right
                                                    : strings::Side::Both;
            return run(a.size(), [&] { return strings::pad(a, width, where, fill); });
        },
        nb::arg("x"), nb::arg("length"), nb::kw_only(), nb::arg("side").none() = "left",
        nb::arg("value").none() = " ",
        "Pad to at least `length` code points; side=\"left\" pads before the text.");

    m.def(
        "contains",
        [](nb::handle x, nb::handle pattern) {
            return search_of(x, pattern, strings::Search::Contains, "contains", "pattern");
        },
        nb::arg("x"), nb::arg("pattern"), "True where the text contains the pattern.");

    m.def(
        "starts_with",
        [](nb::handle x, nb::handle prefix) {
            return search_of(x, prefix, strings::Search::StartsWith, "starts_with", "prefix");
        },
        nb::arg("x"), nb::arg("prefix"), "True where the text starts with the prefix.");

    m.def(
        "ends_with",
        [](nb::handle x, nb::handle suffix) {
            return search_of(x, suffix, strings::Search::EndsWith, "ends_with", "suffix");
        },
        nb::arg("x"), nb::arg("suffix"), "True where the text ends with the suffix.");

    m.def(
        "count",
        [](nb::handle x, nb::handle pattern) {
            return search_of(x, pattern, strings::Search::Count, "count", "pattern");
        },
        nb::arg("x"), nb::arg("pattern"), "Number of non-overlapping occurrences of the pattern.");

    m.def(
        "find",
        [](nb::handle x, nb::handle pattern, nb::handle from_end) {
            if (!PyBool_Check(from_end.ptr())) {
                throw TypeError("find: 'from_end' must be True or False; pass from_end=True or "
                                "from_end=False");
            }
            return search_of(x, pattern,
                             from_end.ptr() == Py_True ? strings::Search::FindLast
                                                       : strings::Search::Find,
                             "find", "pattern");
        },
        nb::arg("x"), nb::arg("pattern"), nb::kw_only(), nb::arg("from_end") = false,
        "Code-point position of the first (or last) occurrence, or -1.");

    m.def(
        "replace",
        [](nb::handle x, nb::handle old_value, nb::handle new_value, nb::handle count_value) {
            std::int64_t limit =
                count_value.is_none() ? -1 : index_arg(count_value, "replace", "max_replacements");
            std::vector<NDArray> args{text_arg(x, "replace", "x"),
                                      text_arg(old_value, "replace", "old"),
                                      text_arg(new_value, "replace", "new")};
            return run(joint_size(args), [&] { return strings::replace(args, limit); });
        },
        nb::arg("x"), nb::arg("old"), nb::arg("new"), nb::kw_only(),
        nb::arg("max_replacements") = nb::none(),
        "Replace occurrences of `old` with `new`, at most `max_replacements` times when given.");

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
            NDArray t = text_arg(x, "slice", "x");
            return run(t.size(), [&] { return strings::slice(t, a, b); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("start") = nb::none(), nb::arg("stop") = nb::none(),
        "Code points [start, stop) of each string; negative positions count from the end.");

    m.def(
        "concat",
        [](nb::handle arrays_value, nb::handle separator_value) {
            nb::tuple xs = sequence_arg(arrays_value, "concat", "arrays");
            std::string sep = str_option(separator_value, "concat", "separator", "\", \"");
            std::vector<NDArray> args;
            for (nb::handle h : xs) {
                args.push_back(text_arg(h, "concat", "arrays"));
            }
            if (args.empty()) {
                throw ValueError("concat: needs at least one array; pass a non-empty list of "
                                 "arrays");
            }
            return run(joint_size(args), [&] { return strings::concat(args, sep); });
        },
        nb::arg("arrays"), nb::kw_only(), nb::arg("separator").none() = "",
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
                sep = str_option(sep_value, "split", "separator", "\",\"");
                if (sep->empty()) {
                    throw ValueError(
                        "split: separator must not be empty; leave it out to split at whitespace");
                }
            }
            std::int64_t limit =
                max_value.is_none() ? -1 : index_arg(max_value, "split", "max_splits");
            auto [values, offsets] =
                maybe_without_gil(a.size(), [&] { return strings::split(a, sep, limit); });
            return nb::make_tuple(values, offsets);
        },
        nb::arg("x"), nb::kw_only(), nb::arg("separator") = nb::none(),
        nb::arg("max_splits") = nb::none(),
        "Split each string; returns (values, offsets): the parts of string i are "
        "values[offsets[i]:offsets[i + 1]]. Without `separator`, runs of white space separate "
        "parts.");

    m.def(
        "join",
        [](nb::handle values_value, nb::handle offsets_value, nb::handle separator_value) {
            NDArray values = text_arg(values_value, "join", "values");
            if (!nb::isinstance<NDArray>(offsets_value)) {
                throw TypeError("join: offsets must be an int64 array; pass the offsets "
                                "returned by pyst.strings.split");
            }
            NDArray offsets = nb::cast<NDArray>(offsets_value);
            if (offsets.dtype() != DType::Int64) {
                throw TypeError("join: offsets must be an int64 array, got dtype " +
                                std::string(info(offsets.dtype()).name) +
                                "; pass the offsets returned by pyst.strings.split");
            }
            if (offsets.ndim() != 1 || offsets.size() < 1) {
                throw ValueError("join: offsets must be one-dimensional with at least one entry; "
                                 "pass the offsets returned by pyst.strings.split");
            }
            std::string sep = str_option(separator_value, "join", "separator", "\" \"");
            return maybe_without_gil(values.size(),
                                     [&] { return strings::join(values, offsets, sep); });
        },
        nb::arg("values"), nb::arg("offsets"), nb::kw_only(), nb::arg("separator").none() = "",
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

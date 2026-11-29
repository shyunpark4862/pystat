# SPDX-License-Identifier: MIT
"""Check the format of error and warning messages in the C++ and Python sources.

Usage: .venv/bin/python tools/check_messages.py [--list] [PATH ...]

Error messages follow `<function>: <what is wrong and why>; <how to fix it>` and warning messages
start with `<function>: ` (docs/conventions.md, sections 5 and 7). The check reads the message of
every `throw` and `PyErr_SetString` in cpp/ and of every `raise` and `warnings.warn` in
src/pystat/, joins its string literals and writes every other part as `{}`, then requires:

- a prefix: a name (or `{}`, the function's name held in a variable) followed by `: `;
- for errors, a fix hint: `; ` after the prefix in the literal text.

Messages listed in EXEMPT are skipped; an entry that matches no message is reported as stale.

`--list` prints every message template found, with its verdict. Exit status 0 means every message
passed, 1 means problems were reported.
"""

import argparse
import ast
import pathlib
import re
import sys
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
CPP_DIRS = ("cpp",)
PY_DIRS = ("src/pystat",)
CPP_SUFFIXES = {".hpp", ".cpp", ".h"}

# Exceptions that carry no message of their own: they re-raise a Python error that is already set
# or report an allocation failure that the bindings translate.
_NO_MESSAGE = {"nb::python_error", "std::bad_alloc", "la::PythonErrorPending", "PythonErrorPending"}

_PREFIX = re.compile(r"^(\{\}|[A-Za-z_][\w.]*)(\(\))?: ")

# Messages exempt from the format, keyed by file and the start of the template, with the reason.
# Internal invariants are not user errors; they should become assertions, not user-facing
# exceptions, and stay listed here until then.
_INVARIANT = "internal invariant, not a user error; it should be an assertion"
EXEMPT: dict[tuple[str, str], str] = {
    ("cpp/array/format.cpp", "format_number: not a numeric dtype"): _INVARIANT,
    ("cpp/array/format.cpp", "format_array: zero-dimensional arrays"): _INVARIANT,
    ("cpp/array/indexing.cpp", "index: unsupported element size"): _INVARIANT,
    ("cpp/array/matmul.cpp", "__matmul__: not defined for these dtypes"): _INVARIANT,
    ("cpp/bind/array_bind.cpp", "expected a pystat.ndarray"): _INVARIANT,
    ("cpp/bind/sort_bind.cpp", "sorting string arrays is not available"): _INVARIANT,
    ("cpp/bind/strings_bind.cpp", "strings: invalid UTF-8"): _INVARIANT,
    ("cpp/strings/functions.cpp", "strings: {}"): _INVARIANT,
    ("cpp/linalg/operator.cpp", "LinearMap: applied with a buffer"): _INVARIANT,
    ("cpp/sparse/factor.cpp", "Factor: unrecognized kind"): _INVARIANT,
    ("cpp/array/string_heap.cpp", "string: too many string blocks"): (
        "a capacity limit of the string heap (2^32 data blocks) that no argument changes"
    ),
    ("cpp/linalg/partial.cpp", "partial_eig: reordering the Schur form failed"): (
        "a failure inside LAPACK's Schur reordering with no action open to the caller"
    ),
    ("cpp/probe/probe.cpp", "block {} failed"): "the internal test probe; tests read the text",
}


@dataclass
class Message:
    path: pathlib.Path
    line: int
    kind: str  # "error" or "warning"
    template: str
    checkable: bool = True

    def problems(self) -> list[str]:
        if self.exempt():
            return []
        if not self.checkable:
            return ["the message has no string literal; build it from literals at the throw site"]
        found = []
        match = _PREFIX.match(self.template)
        if match is None:
            found.append("start the message with '<function>: '")
        if self.kind == "error":
            rest = self.template[match.end() :] if match else self.template
            if "; " not in rest:
                found.append("end the message with '; <how to fix it>'")
        return found

    def exemptions(self) -> set[tuple[str, str]]:
        key = str(self.path.relative_to(ROOT))
        return {(f, t) for f, t in EXEMPT if key == f and self.template.startswith(t)}

    def exempt(self) -> bool:
        return bool(self.exemptions())


def mask_comments(source: str) -> str:
    """Replace C++ comments with spaces, keeping string literals and line numbers."""
    out = []
    i, n = 0, len(source)
    while i < n:
        if source.startswith("//", i):
            end = source.find("\n", i)
            end = n if end < 0 else end
            out.append(" " * (end - i))
            i = end
        elif source.startswith("/*", i):
            end = source.find("*/", i + 2)
            end = n if end < 0 else end + 2
            out.append(re.sub(r"[^\n]", " ", source[i:end]))
            i = end
        elif source.startswith('R"', i):
            end = raw_string_end(source, i)
            out.append(source[i:end])
            i = end
        elif source[i] in "\"'":
            end = quoted_end(source, i)
            out.append(source[i:end])
            i = end
        else:
            out.append(source[i])
            i += 1
    return "".join(out)


def quoted_end(source: str, i: int) -> int:
    quote, j = source[i], i + 1
    while j < len(source) and source[j] != quote and source[j] != "\n":
        j += 2 if source[j] == "\\" else 1
    return j + 1


def raw_string_end(source: str, i: int) -> int:
    open_paren = source.find("(", i + 2)
    delim = source[i + 2 : open_paren]
    end = source.find(")" + delim + '"', open_paren)
    return len(source) if end < 0 else end + len(delim) + 2


def call_argument(source: str, start: int) -> str:
    """The text from `start` (just after an opening parenthesis) to its closing parenthesis."""
    depth, i = 1, start
    while i < len(source):
        c = source[i]
        if source.startswith('R"', i):
            i = raw_string_end(source, i)
            continue
        if c in "\"'":
            i = quoted_end(source, i)
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return source[start:i]
        i += 1
    return source[start:]


_GLUE = re.compile(r"(\s|\+|\(|\)|std::string_view|std::string)*")
# A variable that holds the "<function>: " prefix, and calls that return a "; <how to fix it>" part.
_PREFIX_PART = re.compile(r"^[\s+(]*\bhead\b[\s+)]*$")
_HINT_PART = re.compile(r"\b(array_hint|fix|hint)\b")


def cpp_template(expression: str) -> tuple[str, bool]:
    """Join the string literals of `expression`; every other part becomes `{}`."""
    parts: list[str] = []
    found = False
    i, gap_start = 0, 0

    def gap(text: str) -> None:
        if _GLUE.fullmatch(text) is not None:
            return
        if not parts and _PREFIX_PART.match(text):
            parts.append("{}: ")
        elif _HINT_PART.search(text):
            parts.append("{}; {}")
        elif not parts or not parts[-1].endswith("{}"):
            parts.append("{}")

    while i < len(expression):
        c = expression[i]
        if c == '"' or expression.startswith('R"', i):
            gap(expression[gap_start:i])
            if c == '"':
                end = quoted_end(expression, i)
                text = expression[i + 1 : end - 1]
                text = text.replace('\\"', '"').replace("\\'", "'").replace("\\n", "\n")
            else:
                end = raw_string_end(expression, i)
                open_paren = expression.find("(", i)
                text = expression[open_paren + 1 : expression.rfind(")", 0, end)]
            parts.append(text)
            found = True
            i = gap_start = end
        elif c == "'":
            i = quoted_end(expression, i)
        else:
            i += 1
    gap(expression[gap_start:])
    return "".join(parts), found


_CPP_SITE = re.compile(
    r"\bthrow\s+(?P<type>[A-Za-z_][\w:]*)\s*\("
    r"|\bPyErr_SetString\s*\(\s*(?P<settype>[\w:.>()-]+?)\s*,"
    r"|\bstd::string\s+message\s*=(?P<warning>)"
)


def cpp_messages(path: pathlib.Path) -> list[Message]:
    source = mask_comments(path.read_text(encoding="utf-8"))
    messages = []
    for match in _CPP_SITE.finditer(source):
        line = source.count("\n", 0, match.start()) + 1
        if match.group("warning") is not None:
            end = source.find(";", match.end())
            argument, kind = source[match.end() : end], "warning"
            # The assignment is followed by the call that raises or warns with it.
            following = source[end : end + 400]
            if "throw" in following.split("PyErr_WarnEx")[0]:
                kind = "error"
        elif match.group("type") is not None:
            if match.group("type") in _NO_MESSAGE:
                continue
            argument, kind = call_argument(source, match.end()), "error"
            if argument.strip() in ("", "message", "message.c_str()"):
                continue
        else:
            argument, kind = call_argument(source, match.end()), "error"
            if argument.strip() in ("e.what()", "message.c_str()"):
                continue
        template, found = cpp_template(argument)
        messages.append(Message(path, line, kind, template, found))
    return messages


def py_template(node: ast.expr) -> tuple[str, bool]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, True
    if isinstance(node, ast.JoinedStr):
        text = "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
        return text, True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, a = py_template(node.left)
        right, b = py_template(node.right)
        return left + right, a or b
    return "{}", False


_PY_EXCEPTIONS = re.compile(r"(Error|Exception)$")


def py_messages(path: pathlib.Path) -> list[Message]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    messages = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            func = node.exc.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if _PY_EXCEPTIONS.search(name) and node.exc.args:
                template, found = py_template(node.exc.args[0])
                messages.append(Message(path, node.lineno, "error", template, found))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = node.func.value
            if (
                node.func.attr == "warn"
                and isinstance(owner, ast.Name)
                and owner.id in ("warnings", "_warnings")
                and node.args
            ):
                template, found = py_template(node.args[0])
                messages.append(Message(path, node.lineno, "warning", template, found))
    return messages


def project_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for directory in CPP_DIRS:
        files += [p for p in (ROOT / directory).rglob("*") if p.suffix in CPP_SUFFIXES]
    for directory in PY_DIRS:
        files += list((ROOT / directory).rglob("*.py"))
    return sorted(files)


def messages_of(path: pathlib.Path) -> list[Message]:
    return cpp_messages(path) if path.suffix in CPP_SUFFIXES else py_messages(path)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Check error and warning message formats.")
    parser.add_argument("--list", action="store_true", help="print every message template")
    parser.add_argument("paths", nargs="*", type=pathlib.Path)
    args = parser.parse_args(argv)
    paths = [p.resolve() for p in args.paths] if args.paths else project_files()
    count, failed = 0, 0
    used: set[tuple[str, str]] = set()
    for path in paths:
        for message in messages_of(path):
            count += 1
            used |= message.exemptions()
            problems = message.problems()
            where = f"{path.relative_to(ROOT)}:{message.line}"
            if problems:
                failed += 1
                print(f"{where}: {'; '.join(problems)}: {message.template!r}")
            elif args.list:
                print(f"{where}: ok: {message.template!r}")
    if not args.paths:
        for file, start in sorted(EXEMPT.keys() - used):
            failed += 1
            print(f"{file}: the exemption {start!r} matches no message; remove it")
    if failed:
        print(f"{failed} of {count} messages do not follow docs/conventions.md")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

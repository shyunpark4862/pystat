# SPDX-License-Identifier: MIT
"""Check the comment rules of docs/style.md in C++ and Python sources.

Usage: .venv/bin/python tools/check_comments.py [PATH ...]

Without paths, every C++ and Python file of the project is checked. Exit status 0 means no
problems, 1 means problems were reported.
"""

import ast
import io
import pathlib
import re
import sys
import tokenize
from dataclasses import dataclass

from _cli import CPP_SUFFIXES, ROOT, source_files

SOURCE_DIRS = ("cpp", "src", "tests", "tools", "bench")
SPDX = "SPDX-License-Identifier: MIT"

_COMPARATORS = r"(numpy|scipy|pandas|polars|scikit-learn|sklearn|statsmodels)"
_FORBIDDEN = [
    ("date", re.compile(r"\b(19|20)\d\d-\d\d-\d\d\b")),
    (
        "history",
        re.compile(
            r"\b(previously|formerly|used to be|was changed|changed from|no longer|originally)\b",
            re.IGNORECASE,
        ),
    ),
    ("decision-id", re.compile(r"\b[A-Z]-\d+\b")),
    ("decision-id", re.compile(r"\b(decision|review)\s+#?\s*\d+", re.IGNORECASE)),
    (
        "comparison",
        re.compile(
            r"\b(same as|like|as in|matches|match|mirrors?|following|compatible with|"
            r"consistent with)\s+" + _COMPARATORS + r"\b",
            re.IGNORECASE,
        ),
    ),
    ("comparison", re.compile(r"\b(same as|like|as in|matches|match|mirrors?) R\b")),
    ("marker", re.compile(r"\b(FIXME|XXX|HACK)\b")),
]
_TODO = re.compile(r"\bTODO\b")
_TODO_OK = re.compile(r"\bTODO: \S.{9,}")
# Built from two parts so that this file does not trip its own rule.
_OLD_PROJECT = re.compile("star" + "dust", re.IGNORECASE)
# Library code holds finished features only: a missing part is an open item of the module's status
# file (docs/status/<module>.md), not a marked comment or a stub that raises.
_LIBRARY_DIRS = ("cpp", "src/pystat")
_STUB = re.compile(
    r"\bTODO\b|NotImplementedError|\bnot (yet )?implemented\b|\bnot (available|supported) yet\b",
    re.IGNORECASE,
)


@dataclass
class Comment:
    line: int
    kind: str  # "line", "doc" or "block"
    text: str


@dataclass
class Problem:
    path: pathlib.Path
    line: int
    rule: str
    message: str

    def __str__(self) -> str:
        return f"{self.path.relative_to(ROOT)}:{self.line}: {self.rule}: {self.message}"


def cpp_comments(source: str) -> list[Comment]:
    """Extract comments from C++ source, skipping string and character literals."""
    comments: list[Comment] = []
    i, line, n = 0, 1, len(source)
    while i < n:
        c = source[i]
        if c == "\n":
            line += 1
            i += 1
        elif source.startswith("//", i):
            end = source.find("\n", i)
            end = n if end < 0 else end
            comments.append(Comment(line, "line", source[i + 2 : end]))
            i = end
        elif source.startswith("/*", i):
            end = source.find("*/", i + 2)
            end = n if end < 0 else end + 2
            text = source[i:end]
            kind = "doc" if text.startswith("/**") and not text.startswith("/**/") else "block"
            comments.append(Comment(line, kind, text))
            line += text.count("\n")
            i = end
        elif source.startswith('R"', i):
            delim_end = source.find("(", i + 2)
            delim = source[i + 2 : delim_end]
            end = source.find(")" + delim + '"', delim_end)
            end = n if end < 0 else end + len(delim) + 2
            line += source.count("\n", i, end)
            i = end
        elif c in "\"'":
            j = i + 1
            while j < n and source[j] != c and source[j] != "\n":
                j += 2 if source[j] == "\\" else 1
            i = j + 1
        else:
            i += 1
    return comments


def python_comments(source: str) -> list[Comment]:
    """Extract `#` comments and docstrings from Python source."""
    comments: list[Comment] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            comments.append(Comment(token.start[0], "line", token.string[1:]))
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
        ):
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                comments.append(Comment(first.lineno, "doc", first.value.value))
    return comments


def check_text(path: pathlib.Path, comments: list[Comment]) -> list[Problem]:
    problems: list[Problem] = []
    for comment in comments:
        for offset, text in enumerate(comment.text.splitlines() or [""]):
            line = comment.line + offset
            for rule, pattern in _FORBIDDEN:
                match = pattern.search(text)
                if match:
                    problems.append(Problem(path, line, rule, f"remove {match.group(0)!r}"))
            if _TODO.search(text) and not _TODO_OK.search(text):
                problems.append(
                    Problem(path, line, "todo", "write TODOs as 'TODO: <what and why>'")
                )
    return problems


def check_cpp(path: pathlib.Path, source: str) -> list[Problem]:
    problems: list[Problem] = []
    lines = source.splitlines()
    if not lines or lines[0] != f"// {SPDX}":
        problems.append(Problem(path, 1, "header", f"first line must be '// {SPDX}'"))
    comments = cpp_comments(source)
    if not any(c.kind == "doc" and "@file" in c.text and c.line <= 15 for c in comments):
        problems.append(Problem(path, 1, "header", "add a /** @file ... */ block near the top"))
    for comment in comments:
        if comment.kind == "block":
            problems.append(
                Problem(path, comment.line, "block", "use // or a /** */ documentation comment")
            )
    problems += check_text(path, comments)
    return problems


def check_python(path: pathlib.Path, source: str) -> list[Problem]:
    problems: list[Problem] = []
    lines = source.splitlines()
    if not lines or lines[0] != f"# {SPDX}":
        problems.append(Problem(path, 1, "header", f"first line must be '# {SPDX}'"))
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [Problem(path, error.lineno or 1, "syntax", str(error))]
    if ast.get_docstring(tree) is None:
        problems.append(Problem(path, 1, "header", "add a module docstring"))
    problems += check_text(path, python_comments(source))
    return problems


def project_files() -> list[pathlib.Path]:
    return source_files(SOURCE_DIRS, CPP_SUFFIXES | {".py"})


def _is_library(path: pathlib.Path) -> bool:
    relative = path.resolve().relative_to(ROOT).as_posix()
    return relative.startswith(tuple(d + "/" for d in _LIBRARY_DIRS))


def check_file(path: pathlib.Path) -> list[Problem]:
    source = path.read_text(encoding="utf-8")
    problems = (
        check_cpp(path, source) if path.suffix in CPP_SUFFIXES else check_python(path, source)
    )
    for number, text in enumerate(source.splitlines(), start=1):
        if _OLD_PROJECT.search(text):
            problems.append(Problem(path, number, "name", "do not refer to the earlier project"))
        if _is_library(path) and _STUB.search(text):
            problems.append(
                Problem(
                    path,
                    number,
                    "stub",
                    "finish the feature, or remove it and list it in docs/status/<module>.md",
                )
            )
    return problems


def main(argv: list[str]) -> int:
    paths = [pathlib.Path(a).resolve() for a in argv] if argv else project_files()
    problems = [p for path in paths for p in check_file(path)]
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

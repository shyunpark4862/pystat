# SPDX-License-Identifier: MIT
"""The scope tables (docs/scope/<module>.md) and the code agree.

Every included row names functions that exist, the row that defines a function gives its
signature as the code has it, and every public function of a module is named by an included row.
"""

import ast
import inspect
import pathlib
import re

import pytest

import pystat

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULES = {
    "array": pystat,
    "strings": pystat.strings,
    "random": pystat.random,
    "special": pystat.special,
    "linalg": pystat.linalg,
    "fft": pystat.fft,
    "sparse": pystat.sparse,
}
_CALL = re.compile(r"`([A-Za-z_][\w.]*)\(([^`]*)\)`")
_NAME = re.compile(r"`([A-Za-z_][\w.]*)`")
# Python built-ins that the tables name as the way to reach a special method.
_BUILTINS = {"abs", "round"}


def _included_rows(module):
    """The name cells of the rows decided `include`."""
    for line in (ROOT / "docs" / "scope" / f"{module}.md").read_text().splitlines():
        if line.startswith("| ") and not line.startswith(("| Name", "|---")):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 2 and cells[1] == "include":
                yield cells[0]


def _resolve(module, name):
    """The object a table name refers to, or None; `pyst.` names start at the top level."""
    if name.startswith("pyst."):
        obj, parts = pystat, name.split(".")[1:]
    else:
        obj, parts = MODULES[module], name.split(".")
    for part in parts:
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def _scope_parameters(text):
    """(name, kind) of each parameter of a signature written in a table, or None if not one."""
    try:
        args = ast.parse(f"def f({text}): pass").body[0].args
    except SyntaxError:
        return None
    out = [(a.arg, "positional") for a in args.posonlyargs + args.args]
    if args.vararg:
        out.append((args.vararg.arg, "variadic"))
    out += [(a.arg, "keyword") for a in args.kwonlyargs]
    return out


_KINDS = {
    inspect.Parameter.POSITIONAL_ONLY: "positional",
    inspect.Parameter.POSITIONAL_OR_KEYWORD: "positional",
    inspect.Parameter.VAR_POSITIONAL: "variadic",
    inspect.Parameter.KEYWORD_ONLY: "keyword",
}


def _code_parameters(obj):
    try:
        signature = inspect.signature(obj)
    except TypeError, ValueError:
        return None
    return [(n, _KINDS.get(p.kind, "other")) for n, p in signature.parameters.items()]


def _defines(text):
    """Whether a call written in a table gives a whole signature, not one option value
    (`factorize(kind="lu")` names a variant of the row that defines `factorize`)."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return not parts or any("=" not in p for p in parts)


def _problems(module):
    problems, named = [], set()
    for cell in _included_rows(module):
        calls = _CALL.findall(cell)
        for name in _NAME.findall(cell) + [n for n, _ in calls]:
            named.add(name.split(".")[-1])
        for name, text in calls:
            if name in _BUILTINS or re.match(r"[a-z]\.", name):
                continue  # a built-in or a method of an example object (`a.astype`)
            obj = _resolve(module, name)
            if obj is None:
                problems.append(f"{name} is included but does not exist")
                continue
            if name.startswith("pyst.") or isinstance(obj, type) or not _defines(text):
                continue
            want, got = _scope_parameters(text), _code_parameters(obj)
            if want is not None and got is not None and want != got:
                problems.append(f"{name}: the table gives {want}, the code {got}")
    namespace = MODULES[module]
    for name in getattr(namespace, "__all__", []):
        value = getattr(namespace, name)
        if callable(value) and not isinstance(value, type) and name not in named:
            problems.append(f"{name} is public but no included row names it")
    return problems


@pytest.mark.parametrize("module", sorted(MODULES))
def test_scope_table_matches_the_code(module):
    problems = _problems(module)
    assert not problems, f"docs/scope/{module}.md and the code disagree:\n" + "\n".join(problems)

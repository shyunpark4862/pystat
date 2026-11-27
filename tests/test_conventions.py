# SPDX-License-Identifier: MIT
"""Rules of docs/conventions.md and docs/modules.md that can be checked mechanically."""

import ast
import pathlib
import re
import types

import layers
import pytest

import pystat

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "pystat"
CPP = ROOT / "cpp"

# Computation is done by functions, not methods (conventions section 1).
ARRAY_METHODS = {
    "shape",
    "dtype",
    "ndim",
    "size",
    "T",
    "astype",
    "copy",
    "reshape",
    "item",
    "to_numpy",
}


def public_modules() -> list[tuple[str, types.ModuleType]]:
    found, stack = [], [("pystat", pystat)]
    while stack:
        path, module = stack.pop()
        found.append((path, module))
        for name in getattr(module, "__all__", []):
            value = getattr(module, name)
            if isinstance(value, types.ModuleType):
                stack.append((f"{path}.{name}", value))
    return found


def public_objects() -> list[tuple[str, object]]:
    objects = []
    for path, module in public_modules():
        for name in module.__all__:
            value = getattr(module, name)
            if not isinstance(value, types.ModuleType):
                objects.append((f"{path}.{name}", value))
    return objects


def test_every_public_module_declares_all():
    for path, module in public_modules():
        assert hasattr(module, "__all__"), f"{path} has no __all__"
        for name in module.__all__:
            assert hasattr(module, name), f"{path}.__all__ lists missing name {name!r}"


def test_one_feature_one_name():
    paths: dict[int, list[str]] = {}
    for path, value in public_objects():
        if callable(value):
            paths.setdefault(id(value), []).append(path)
    duplicates = [p for p in paths.values() if len(p) > 1]
    assert not duplicates, f"features with more than one public name: {duplicates}"


def test_public_objects_have_docstrings():
    missing = [path for path, value in public_objects() if callable(value) and not value.__doc__]
    assert not missing, f"public objects without a docstring: {missing}"


def test_modules_are_documented():
    text = (ROOT / "docs" / "modules.md").read_text()
    for path, _ in public_modules()[1:]:
        assert f"`pyst.{path.split('.', 1)[1]}`" in text, f"{path} is not in docs/modules.md"


def test_array_has_no_computation_methods():
    ndarray = getattr(pystat, "ndarray", None)
    if ndarray is None:
        pytest.skip("pystat.ndarray does not exist yet")
    extra = {n for n in dir(ndarray) if not n.startswith("_")} - ARRAY_METHODS
    assert not extra, f"ndarray methods outside the allowed set: {sorted(extra)}"


def _python_module(path: pathlib.Path) -> str:
    relative = path.relative_to(SRC)
    return relative.parts[0].removesuffix(".py")


def test_python_layer_dependencies():
    problems = []
    for path in SRC.rglob("*.py"):
        own = _python_module(path)
        if own in layers.EXEMPT:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("pystat")
            ):
                parts = node.module.split(".")
                names = [parts[1]] if len(parts) > 1 else [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name.split(".")[1] for a in node.names if a.name.startswith("pystat.")]
            for name in names:
                if name in layers.EXEMPT or name.startswith("_core"):
                    continue
                if layers.LAYERS.get(name, 99) > layers.LAYERS.get(own, -1):
                    problems.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not problems, f"imports from higher layers: {problems}"


_INCLUDE = re.compile(r'#include\s+"([a-z_]+)/')


def test_cpp_layer_dependencies():
    problems = []
    for path in CPP.rglob("*"):
        if path.suffix not in {".hpp", ".cpp"}:
            continue
        own = path.relative_to(CPP).parts[0]
        if own in layers.EXEMPT:
            continue
        assert own in layers.LAYERS, f"cpp/{own} has no layer in tools/layers.py"
        for match in _INCLUDE.finditer(path.read_text()):
            other = match.group(1)
            if layers.LAYERS.get(other, 99) > layers.LAYERS[own]:
                problems.append(f"{path.relative_to(ROOT)} includes {other}")
    assert not problems, f"includes from higher layers: {problems}"

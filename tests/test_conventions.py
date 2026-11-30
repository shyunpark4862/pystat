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
                if not layers.may_depend(own, name):
                    problems.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not problems, f"imports from higher layers or later L0 modules: {problems}"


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
            if not layers.may_depend(own, other):
                problems.append(f"{path.relative_to(ROOT)} includes {other}")
    assert not problems, f"includes from higher layers or later L0 modules: {problems}"


# Call errors and wrong-typed arguments (conventions section 7, Errors) ----------------------------


def _instances():
    """An instance of each public class whose methods are implemented in C++."""
    return {
        "ndarray": pystat.array([0.25, 0.5]),
        "SparseMatrix": pystat.sparse.from_dense(pystat.array([[2.0, 0.0], [1.0, 3.0]])),
    }


def public_functions() -> list[tuple[str, object]]:
    """The public functions implemented in C++, and the public methods of the C++ classes."""
    found = [(p, v) for p, v in public_objects() if isinstance(v, types.BuiltinFunctionType)]
    for path, value in public_objects():
        if isinstance(value, type) and value.__name__ in _instances():
            for n in sorted(vars(value)):
                method = vars(value)[n]
                if not n.startswith("_") and isinstance(method, types.MethodDescriptorType):
                    found.append((f"{path}.{n}", method))
    return found


def _bound(path, f):
    """A method bound to an instance of its class; functions unchanged."""
    if isinstance(f, types.MethodDescriptorType):
        return getattr(_instances()[f.__objclass__.__name__], f.__name__)
    return f


def _kits():
    m = pystat.array([[2.0, 1.0], [1.0, 3.0]])
    v = pystat.array([0.25, 0.5])
    return [m, v, 1, pystat.array(["a b", "c"]), pystat.sparse.from_dense(m), [v, v], 0.5]


def _call_quietly(f, *args, **kwargs):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def _data_arguments(f, required):
    """Values for the required parameters with which a call with the defaults succeeds, if any."""
    for kit in _kits():
        args = {p.name: kit for p in required}
        try:
            _call_quietly(f, **args)
        except Exception:
            continue
        return args
    return {p.name: object() for p in required}


def _expect_own_error(name, f, *args, **kwargs):
    try:
        _call_quietly(f, *args, **kwargs)
    except (TypeError, ValueError) as e:
        return None if str(e).startswith(f"{name}: ") else f"{name}: {e}"
    return f"{name}: accepted the call"


def test_public_functions_have_signatures():
    import inspect

    missing = []
    for path, f in public_functions():
        try:
            inspect.signature(f)
        except ValueError:
            missing.append(path)
    assert not missing, f"functions without a text signature: {missing}"


# Functions of pyst.strings whose results are numbers or bools; the others give strings.
STRINGS_NUMERIC = {"length", "contains", "starts_with", "ends_with", "count", "find"}


def test_out_follows_the_kind_of_function():
    """Element-wise functions, reductions and cumulative operations take out=, except those with
    string results (conventions section 7). A reduction is recognized by keepdims."""
    import inspect

    wrong = []
    for path, f in public_functions():
        parameters = inspect.signature(f).parameters
        name = path.rsplit(".", 1)[1]
        if path.startswith("pystat.strings."):
            wanted = name in STRINGS_NUMERIC
        elif path.startswith("pystat.special."):
            wanted = True
        elif "keepdims" in parameters or name.startswith("cum"):
            wanted = True
        else:
            continue
        if ("out" in parameters) != wanted:
            wrong.append(f"{path} {'needs' if wanted else 'must not take'} out=")
    assert not wrong, wrong


def test_call_errors_name_the_function():
    import inspect

    threads = pystat.get_num_threads()
    problems = []
    try:
        for path, f in public_functions():
            f = _bound(path, f)
            name = f.__name__
            parameters = list(inspect.signature(f).parameters.values())
            problems.append(_expect_own_error(name, f, no_such_argument=1))
            positional = [p for p in parameters if p.kind is p.POSITIONAL_OR_KEYWORD]
            problems.append(_expect_own_error(name, f, *[1] * (len(positional) + 1)))
            required = [p for p in parameters if p.default is p.empty]
            if required:
                problems.append(_expect_own_error(name, f))
            data = _data_arguments(f, required)
            # Every option of the wrong type is rejected in the pystat format, never with the
            # binding library's generic text.
            for p in parameters:
                if p.default is p.empty:
                    continue
                problems.append(_expect_own_error(name, f, **data, **{p.name: object()}))
    finally:
        pystat.set_num_threads(threads)
        pystat.random.seed(None)
    problems = [p for p in problems if p is not None]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: pystat.linalg.matrix_power(pystat.eye(2), True), "matrix_power: expected an int"),
        (lambda: pystat.linalg.cross(pystat.eye(3), pystat.eye(3), axis=True), "cross: expected"),
        (lambda: pystat.linalg.trace(pystat.eye(2), k=1.5), "trace: expected an int for 'k'"),
        (lambda: pystat.set_num_threads(True), "set_num_threads: expected an int for 'n'"),
        (lambda: pystat.sum(pystat.eye(2), nan=None), "sum: expected a str for 'nan'"),
        (lambda: pystat.linspace(0, 1, 3, endpoint=1), "linspace: 'endpoint' must be True"),
        (lambda: pystat.special.gamma_inc(1.0, 2.0, upper=None), "gamma_inc: 'upper' must be"),
        (
            lambda: pystat.sparse.drop_zeros(pystat.sparse.from_dense(pystat.eye(2)), atol=True),
            "drop_zeros: expected a number for 'atol'",
        ),
    ],
)
def test_options_of_the_wrong_type(call, message):
    # A bool is never a number, and None is a wrong type like any other.
    with pytest.raises(TypeError, match=f"^{re.escape(message)}"):
        call()


def test_shape_errors_name_the_function():
    with pytest.raises(ValueError, match="^uniform: shape extents must be non-negative"):
        pystat.random.uniform(shape=(-1,))
    with pytest.raises(ValueError, match="^integers: the shape has too many elements"):
        pystat.random.integers(0, 3, shape=(2**40, 2**40))


def test_python_scalar_casts_name_the_loss():
    with pytest.warns(pystat.warnings.CastWarning, match="^full: 1 of 1 values were out of range"):
        pystat.full((4,), 300, dtype=pystat.uint8)

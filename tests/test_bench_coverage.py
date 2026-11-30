# SPDX-License-Identifier: MIT
"""Every public function and ndarray method is called by a benchmark case (docs/process.md 5.4,
rule 1), unless bench/exempt.toml names it with a reason.

Each case's pystat implementation runs once at its smallest size under a profiler that records
the public functions and ndarray methods it calls directly; the case's setup is not traced.
Properties of ndarray are not calls, so they are replaced by recording properties while tracing.
"""

import collections
import sys
import tomllib
import warnings

import pytest

import bench
import pystat

EXEMPT = bench._cli.ROOT / "bench" / "exempt.toml"
MEASURED_ELSEWHERE = "measured through another case"
MODULES = {
    "": pystat,
    "strings": pystat.strings,
    "random": pystat.random,
    "special": pystat.special,
    "linalg": pystat.linalg,
    "fft": pystat.fft,
    "sparse": pystat.sparse,
}


def _public() -> tuple[dict[int, str], dict[str, str], dict[str, str], set[str]]:
    """Public functions by id, ndarray methods and properties by attribute name, dtype objects."""
    functions, dtypes = {}, set()
    for prefix, module in MODULES.items():
        for name in module.__all__:
            value = getattr(module, name)
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(value, pystat.DType):
                dtypes.add(full)
            elif callable(value) and not isinstance(value, type):
                functions[id(value)] = full
    methods, properties = {}, {}
    for name, value in vars(pystat.ndarray).items():
        if name.startswith("_"):
            continue
        target = properties if hasattr(value, "__get__") and not callable(value) else methods
        target[name] = f"ndarray.{name}"
    return functions, methods, properties, dtypes


def _case_names() -> list[tuple[str, object]]:
    return [(p.stem, c) for p in sorted(bench.CASES.glob("*.py")) for c in bench.load_cases(p.stem)]


@pytest.fixture(scope="module")
def traced() -> tuple[dict[str, set[str]], set[str], list[str]]:
    """The cases calling each public name, every public name, and cases that raised."""
    functions, methods, properties, dtypes = _public()
    seen: dict[str, set[str]] = collections.defaultdict(set)
    current = [""]

    def profile(frame, event, arg):
        if event != "c_call":
            return
        name = functions.get(id(arg))
        if name is None and isinstance(getattr(arg, "__self__", None), pystat.ndarray):
            name = methods.get(getattr(arg, "__name__", ""))
        if name is not None:
            seen[name].add(current[0])

    def recording(attribute, original):
        def get(self):
            seen[properties[attribute]].add(current[0])
            return original.__get__(self, type(self))

        return property(get)

    originals = {name: vars(pystat.ndarray)[name] for name in properties}
    errors = []
    try:
        for name, original in originals.items():
            setattr(pystat.ndarray, name, recording(name, original))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for module, case in _case_names():
                try:
                    call = case.impls["pystat"](case.setup(min(case.sizes)))
                    current[0] = f"{module}/{case.name}"
                    sys.setprofile(profile)
                    try:
                        call()
                    finally:
                        sys.setprofile(None)
                except Exception as error:
                    errors.append(f"{module}/{case.name}: {type(error).__name__}: {error}")
    finally:
        for name, original in originals.items():
            setattr(pystat.ndarray, name, original)
    every = set(functions.values()) | set(methods.values()) | set(properties.values()) | dtypes
    return seen, every, errors


def _exempt() -> dict[str, dict]:
    return tomllib.loads(EXEMPT.read_text())


def test_exemptions_are_well_formed(traced):
    _, every, _ = traced
    cases = {f"{module}/{case.name}" for module, case in _case_names()}
    problems = []
    for name, entry in _exempt().items():
        if name not in every:
            problems.append(f"{name}: not a public function, method or dtype object")
        if not entry.get("reason"):
            problems.append(f"{name}: no reason")
        if set(entry) - {"reason", "case"}:
            problems.append(f"{name}: unknown keys {sorted(set(entry) - {'reason', 'case'})}")
        if entry.get("reason") == MEASURED_ELSEWHERE and entry.get("case") not in cases:
            problems.append(f"{name}: names no existing case ({entry.get('case')!r})")
    assert not problems, "\n".join(problems)


def test_cases_run_at_their_smallest_size(traced):
    _, _, errors = traced
    assert not errors, "\n".join(errors)


@pytest.mark.xfail(
    strict=True,
    reason="benchmark cases for these functions are being written (docs/process.md 5.4, rule 1)",
)
def test_every_public_name_has_a_case(traced):
    seen, every, _ = traced
    missing = sorted(every - set(seen) - set(_exempt()))
    assert not missing, f"{len(missing)} public names without a case: {' '.join(missing)}"

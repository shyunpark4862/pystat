# SPDX-License-Identifier: MIT
"""Measure accuracy against the reference values and check the contracts.

Usage: .venv/bin/python tools/accuracy.py [MODULE ...] [--match PATTERN] [--jobs N] [--out FILE]

For each contract entry the sweep set is generated if needed (tools/refs.py), the function is
evaluated at every point, and the error is measured in units in the last place (ULP) of the
reference (or of a local envelope, and divided by the condition number where the entry names
one). The table goes to the console and to ``build/accuracy/<module>.json`` (or ``--out``).
Exit status 1 means that some entry exceeds its tolerance inside its guaranteed domain.
"""

import importlib
import json
import math
import re
import subprocess
import sys
from dataclasses import asdict, dataclass

import _cli

import refs


@dataclass
class Result:
    ident: str
    count: int
    max_ulp: float
    p99_ulp: float
    mean_ulp: float
    tolerance_ulp: float
    worst_input: list[float]
    passed: bool


def ulp32(value: float) -> float:
    """The spacing of the float32 numbers at |value| (the smallest subnormal below 2^-126)."""
    magnitude = abs(value)
    if magnitude < 2.0**-126:
        return 2.0**-149
    return math.ldexp(1.0, math.frexp(magnitude)[1] - 24)


def ulp_error(
    value: float,
    reference: float,
    envelope: float | None = None,
    dtype: str = "float64",
    condition: float | None = None,
) -> float:
    """Error of `value` in ULP of `reference`, or of the envelope of an oscillating function when
    it is larger; nan and inf count as exact only when both agree. With dtype "float32" or
    "complex64" the ULP is that of float32, and a reference beyond the float32 range counts as
    the infinity it rounds to.

    With `condition`, the condition number of the function at the point (the relative change of
    the result per relative change of the inputs), the error is divided by it where it exceeds 1
    (process section 5.2): an algorithm that is exact for inputs perturbed by a few ULP scores a
    few units however ill-conditioned the point is. A condition number that is not finite (at a
    zero of the function) does not reduce the error."""
    narrow = dtype in ("float32", "complex64")
    if narrow and math.isfinite(reference):
        reference = (
            reference if abs(reference) <= refs.FLOAT32_MAX else refs.round_float32(reference)
        )
    if math.isnan(reference) or math.isnan(value):
        return 0.0 if math.isnan(reference) and math.isnan(value) else math.inf
    if math.isinf(reference) or math.isinf(value):
        return 0.0 if value == reference else math.inf
    scale = reference if envelope is None else max(abs(envelope), abs(reference))
    error = abs(value - reference) / (ulp32(scale) if narrow else math.ulp(scale))
    if condition is not None and math.isfinite(condition) and abs(condition) > 1.0:
        error /= abs(condition)
    return error


def entry_errors(entry: refs.Entry, values: list, reference: list, sweep: bool) -> list[float]:
    """The error of every value of a contract entry against its stored reference, in the entry's
    dtype, measured against the envelope and relative to the condition number where the entry
    has them."""
    envelope = refs.load_column(entry.module, entry.name, "envelope", sweep=sweep)
    condition = refs.load_column(entry.module, entry.name, "condition", sweep=sweep)
    dtype = entry.table.get("dtype", "float64")
    return [
        ulp_error(
            values[i],
            reference[i],
            None if envelope is None else envelope[i],
            dtype,
            None if condition is None else condition[i],
        )
        for i in range(len(reference))
    ]


def resolve(path: str) -> object:
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def split_inputs(table: dict, values: list) -> tuple[list, dict]:
    """The positional and keyword arguments of a call of a contract entry, from one value per
    input in the order of `inputs`: the inputs named by `keyword_inputs` are passed by keyword."""
    keywords = table.get("keyword_inputs", [])
    args = [v for name, v in zip(table["inputs"], values, strict=True) if name not in keywords]
    kwargs = {name: v for name, v in zip(table["inputs"], values, strict=True) if name in keywords}
    return args, kwargs


def evaluate_all(
    function: object,
    inputs: list,
    options: dict,
    output: int | str | None = None,
    argument: str | None = None,
    keyword_inputs: dict | None = None,
    dtype: str | None = None,
) -> list[float]:
    """The function at every point: one call on float64 arrays when it is element-wise (pystat's
    element-wise functions give the same bits for arrays and scalars, and run on all threads),
    otherwise one call per point. `output` selects one element of a tuple result, or "real" or
    "imag" of a complex one; `argument = "complex"` passes the first two inputs as the real and
    imaginary parts of one complex argument, and so on for every further pair of inputs.
    `keyword_inputs` maps argument names to input columns passed by keyword, after the positional
    `inputs`. `dtype` ("float32", "complex64") is the dtype of the arrays passed; their values are
    representable in it."""
    import pystat

    keyword_inputs = keyword_inputs or {}
    count = len(inputs[0])
    if argument == "complex":
        inputs = [
            [complex(a, b) for a, b in zip(inputs[k], inputs[k + 1], strict=True)]
            for k in range(0, len(inputs), 2)
        ]
    kind = None if dtype is None else getattr(pystat, dtype)
    expected = pystat.float32 if dtype in ("float32", "complex64") else pystat.float64

    def make(column: object) -> object:
        return (
            pystat.array(list(column)) if kind is None else pystat.array(list(column), dtype=kind)
        )

    def scalar(value: object) -> object:
        # A narrow dtype reaches the function as a one-element array; its result is unpacked.
        if kind is None:
            return value
        return pystat.array([value], dtype=kind)

    def pick(value: object) -> object:
        if output == "real":
            return pystat.real(value) if isinstance(value, pystat.ndarray) else value.real
        if output == "imag":
            return pystat.imag(value) if isinstance(value, pystat.ndarray) else value.imag
        return value if output is None else value[output]

    try:
        arrays = {name: make(column) for name, column in keyword_inputs.items()}
        result = pick(function(*(make(column) for column in inputs), **arrays, **options))
    except TypeError:
        result = None
    if isinstance(result, pystat.ndarray) and result.shape == (count,) and result.dtype == expected:
        return list(memoryview(result))
    values = []
    for i in range(count):
        value = pick(
            function(
                *(scalar(column[i]) for column in inputs),
                **{name: scalar(column[i]) for name, column in keyword_inputs.items()},
                **options,
            )
        )
        values.append(value if kind is None else value.item())
    return values


def evaluate_entry(entry: refs.Entry, inputs: list) -> list[float]:
    """The function of a contract entry at every point of `inputs` (one column per input)."""
    table = entry.table
    positional, keywords = split_inputs(table, inputs)
    return evaluate_all(
        resolve(table["function"]),
        positional,
        table.get("options", {}),
        table.get("output"),
        table.get("argument"),
        keywords,
        table.get("dtype"),
    )


def measure(entry: refs.Entry, jobs: int) -> Result:
    if not refs.is_current(entry, sweep=True):
        refs.generate(entry, sweep=True, jobs=jobs)
    inputs, reference = refs.load(entry.module, entry.name, sweep=True)
    values = evaluate_entry(entry, inputs)
    errors = entry_errors(entry, values, reference, sweep=True)
    worst, worst_index = -1.0, 0
    for i, error in enumerate(errors):
        if error > worst:
            worst, worst_index = error, i
    ordered = sorted(errors)
    tolerance = float(entry.table["tolerance_ulp"])
    return Result(
        ident=entry.ident,
        count=len(errors),
        max_ulp=worst,
        p99_ulp=ordered[min(len(ordered) - 1, int(0.99 * len(ordered)))],
        mean_ulp=sum(errors) / len(errors),
        tolerance_ulp=tolerance,
        worst_input=[column[worst_index] for column in inputs],
        passed=worst <= tolerance,
    )


def _keyword_expression(patterns: list[str]) -> str:
    """A pytest -k expression for the --match patterns: substrings joined by "or"; a glob keeps
    the pieces between its wildcards, all of which must occur."""
    terms = []
    for pattern in patterns:
        pieces = [p for p in re.split(r"[*?]+", pattern) if p]
        terms.append("(" + " and ".join(pieces) + ")" if pieces else "")
    return " or ".join(t for t in terms if t)


def run_measured(modules: list[str], match: list[str]) -> bool:
    """Run the pytest accuracy file of each module; True when every contract test passes."""
    ok = True
    for module in modules:
        files = sorted((_cli.ROOT / "tests" / module).glob("test_*accuracy*.py"))
        if not files:
            continue
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *map(str, files)]
        expression = _keyword_expression(match)
        if expression:
            command += ["-k", expression]
        done = subprocess.run(command, cwd=_cli.ROOT, capture_output=True, text=True)
        summary = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else done.stderr
        print(f"{module:<32} measured by {', '.join(f.name for f in files)}: {summary}")
        ok = ok and done.returncode == 0
    return ok


def main() -> int:
    parser = _cli.parser(__doc__.splitlines()[0])
    args = parser.parse_args()
    jobs = _cli.check_jobs(args.jobs)
    selected = [e for e in refs.load_contracts(args.modules) if _cli.matches(e.ident, args.match)]
    entries = [e for e in selected if e.table.get("reference") in refs.REFERENCE_KINDS]
    # Entries measured by a function (no reference data) are checked by their module's pytest
    # accuracy file, whose test is parametrized over the contract entries.
    measured = sorted(
        {e.module for e in selected if "reference" not in e.table and e.module != "probe"}
    )
    measured_ok = run_measured(measured, args.match)
    if not entries:
        if measured:
            return 0 if measured_ok else 1
        print("no contract entries selected", file=sys.stderr)
        return 1
    results = [measure(entry, jobs) for entry in entries]
    print(f"{'entry':<32} {'points':>8} {'max':>8} {'p99':>8} {'mean':>8} {'limit':>6}  status")
    for r in results:
        status = "ok" if r.passed else f"EXCEEDS at {r.worst_input}"
        print(
            f"{r.ident:<32} {r.count:>8} {r.max_ulp:>8.3g} {r.p99_ulp:>8.3g} "
            f"{r.mean_ulp:>8.3g} {r.tolerance_ulp:>6g}  {status}"
        )
    by_module: dict[str, list[dict]] = {}
    for r in results:
        by_module.setdefault(r.ident.split("/")[0], []).append(asdict(r))
    for module, rows in by_module.items():
        out = args.out or _cli.ROOT / "build" / "accuracy" / f"{module}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=2) + "\n")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())

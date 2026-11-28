# SPDX-License-Identifier: MIT
"""Measure accuracy against the reference values and check the contracts.

Usage: .venv/bin/python tools/accuracy.py [MODULE ...] [--match PATTERN] [--jobs N] [--out FILE]

For each contract entry the sweep set is generated if needed (tools/refs.py), the function is
evaluated at every point, and the error is measured in units in the last place (ULP) of the
reference. The table goes to the console and to ``build/accuracy/<module>.json`` (or ``--out``).
Exit status 1 means that some entry exceeds its tolerance inside its guaranteed domain.
"""

import importlib
import json
import math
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


def ulp_error(value: float, reference: float, envelope: float | None = None) -> float:
    """Error of `value` in ULP of `reference`, or of the envelope of an oscillating function when
    it is larger; nan and inf count as exact only when both agree."""
    if math.isnan(reference) or math.isnan(value):
        return 0.0 if math.isnan(reference) and math.isnan(value) else math.inf
    if math.isinf(reference) or math.isinf(value):
        return 0.0 if value == reference else math.inf
    scale = reference if envelope is None else max(abs(envelope), abs(reference))
    return abs(value - reference) / math.ulp(scale)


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
) -> list[float]:
    """The function at every point: one call on float64 arrays when it is element-wise (pystat's
    element-wise functions give the same bits for arrays and scalars, and run on all threads),
    otherwise one call per point. `output` selects one element of a tuple result, or "real" or
    "imag" of a complex one; `argument = "complex"` passes the first two inputs as the real and
    imaginary parts of one complex argument. `keyword_inputs` maps argument names to input
    columns passed by keyword, after the positional `inputs`."""
    import pystat

    keyword_inputs = keyword_inputs or {}
    count = len(inputs[0])
    if argument == "complex":
        inputs = [[complex(a, b) for a, b in zip(inputs[0], inputs[1], strict=True)], *inputs[2:]]

    def pick(value: object) -> object:
        if output == "real":
            return pystat.real(value) if isinstance(value, pystat.ndarray) else value.real
        if output == "imag":
            return pystat.imag(value) if isinstance(value, pystat.ndarray) else value.imag
        return value if output is None else value[output]

    try:
        arrays = {name: pystat.array(list(column)) for name, column in keyword_inputs.items()}
        result = pick(
            function(*(pystat.array(list(column)) for column in inputs), **arrays, **options)
        )
    except TypeError:
        result = None
    if (
        isinstance(result, pystat.ndarray)
        and result.shape == (count,)
        and (result.dtype == pystat.float64)
    ):
        return list(memoryview(result))
    return [
        pick(
            function(
                *(column[i] for column in inputs),
                **{name: column[i] for name, column in keyword_inputs.items()},
                **options,
            )
        )
        for i in range(count)
    ]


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
    )


def measure(entry: refs.Entry, jobs: int) -> Result:
    if not refs.is_current(entry, sweep=True):
        refs.generate(entry, sweep=True, jobs=jobs)
    inputs, reference = refs.load(entry.module, entry.name, sweep=True)
    values = evaluate_entry(entry, inputs)
    envelope = refs.load_envelope(entry.module, entry.name, sweep=True)
    errors = []
    worst, worst_index = -1.0, 0
    for i in range(len(reference)):
        error = ulp_error(values[i], reference[i], None if envelope is None else envelope[i])
        errors.append(error)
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


def run_measured(modules: list[str], match: str | None) -> bool:
    """Run the pytest accuracy file of each module; True when every contract test passes."""
    ok = True
    for module in modules:
        files = sorted((_cli.ROOT / "tests" / module).glob("test_*accuracy*.py"))
        if not files:
            continue
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *map(str, files)]
        if match:
            command += ["-k", match]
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

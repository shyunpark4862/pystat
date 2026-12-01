# SPDX-License-Identifier: MIT
"""Benchmark pystat against the comparators chosen for each function.

Usage: .venv/bin/python tools/bench.py [MODULE ...] [--match PATTERN] [--rounds N] [--out FILE]
                                       [--compare] [--promote]
       .venv/bin/python tools/bench.py --check-results [MODULE ...] [--match PATTERN]

Results go to ``build/bench/<module>.json``, or to ``--out`` when one module is benchmarked. There
is no ``--jobs``: cases run one at a time, since parallel runs would disturb the timings.

Every case runs in a fresh process under two conditions: 1 thread and the default thread count
(10), with the comparators' threads set to the same value. Each size is timed on the variants of
its input that tools/benchkit.py draws (up to 8 independently drawn data sets of the same shape),
cycled call by call and identical for every implementation, so that the branch predictor cannot
learn one input. For each comparator the geometric mean
of time(comparator) / time(pystat) over the size sweep must be at least 1.0 in both conditions.
``--compare`` also fails when pystat is more than 10% slower than the stored baseline;
``--promote`` stores the run as the new baseline. Only one benchmark may run at a time.

``--check-results`` measures nothing: it runs every case once at its smallest size and once at its
middle size, in this process, and compares pystat's output with each comparator's by the case's
`compare` (tools/benchkit.py), on input variant 0 and, at the smallest size, also on variant 1.
It exits with 1 and lists the mismatches when any output differs or an implementation raises.
Each implementation gets its own fresh input from the case's setup, so in-place work on one side
cannot change the input of the other.

The table of shortfalls in docs/status/ is written from the baselines by tools/bench_table.py.
"""

import importlib.util
import json
import math
import os
import statistics
import sys
import time
import warnings

import _cli

CASES = _cli.ROOT / "bench" / "cases"
BASELINES = _cli.ROOT / "bench" / "baselines"
CONDITIONS = (1, 10)
MIN_SECONDS = 0.05
SLOWDOWN = 1.10
THREAD_VARIABLES = (
    "PYSTAT_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def load_cases(module: str) -> list:
    # Case files are named after pystat's modules, some of which share a name with the standard
    # library (random, array); they are loaded from their path under a private name instead of
    # from sys.path, where they would shadow it.
    sys.path.insert(0, str(_cli.ROOT / "tools"))
    spec = importlib.util.spec_from_file_location(f"_bench_{module}", CASES / f"{module}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded.cases()


def _cycle(functions: list, passes: int) -> float:
    """Seconds for `passes` passes over `functions`, one call of each per pass."""
    if len(functions) == 1:
        function = functions[0]
        start = time.perf_counter()
        for _ in range(passes):
            function()
        return time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(passes):
        for function in functions:
            function()
    return time.perf_counter() - start


def _passes(functions: list) -> tuple[int, float]:
    """The number of passes over `functions` that lasts at least MIN_SECONDS, and the seconds per
    call of that calibrating run."""
    _cycle(functions, 1)
    passes = 1
    while True:
        elapsed = _cycle(functions, passes)
        if elapsed >= MIN_SECONDS:
            return passes, elapsed / (passes * len(functions))
        passes *= 2 if elapsed == 0 else max(2, int(MIN_SECONDS / elapsed * 1.2))


def time_implementations(timed: dict[str, list], rounds: int) -> dict[str, tuple[float, float]]:
    """The minimum and median over `rounds` of the seconds per call of each implementation, where
    consecutive calls cycle through its functions (the variants of one input). The rounds of the
    implementations alternate, in an order that turns each round, so that a change of the
    machine's state during the measurement (clock or cache mode) falls on all of them alike
    instead of on whichever ran last."""
    names = list(timed)
    passes, samples = {}, {}
    for name in names:
        passes[name], first = _passes(timed[name])
        samples[name] = [first]
    for k in range(rounds - 1):
        for name in names[k % len(names) :] + names[: k % len(names)]:
            functions = timed[name]
            samples[name].append(_cycle(functions, passes[name]) / (passes[name] * len(functions)))
    return {name: (min(v), statistics.median(v)) for name, v in samples.items()}


def time_callable(functions: list, rounds: int) -> tuple[float, float]:
    """The minimum and median over `rounds` of the seconds per call of one implementation."""
    return time_implementations({"": functions}, rounds)[""]


def worker(module: str, name: str, rounds: int | str) -> int:
    case = next(c for c in load_cases(module) if c.name == name)
    if rounds == "check":
        # Each case is checked in a process of its own, as it is timed: comparators that load
        # their own runtimes (R, OpenMP) cannot share one process.
        json.dump(check_case(case), sys.stdout)
        return 0
    rows = []
    for size in case.sizes:
        inputs = case.inputs(size)
        timed = {impl: [factory(data) for data in inputs] for impl, factory in case.impls.items()}
        for impl, (best, median) in time_implementations(timed, rounds).items():
            rows.append(
                {"size": size, "impl": impl, "variants": len(inputs), "min": best, "median": median}
            )
    json.dump(rows, sys.stdout)
    return 0


def ratios(rows: list[dict]) -> dict[str, float]:
    ours = {r["size"]: r["min"] for r in rows if r["impl"] == "pystat"}
    result = {}
    for impl in sorted({r["impl"] for r in rows} - {"pystat"}):
        logs = [math.log(r["min"] / ours[r["size"]]) for r in rows if r["impl"] == impl]
        result[impl] = math.exp(sum(logs) / len(logs))
    return result


def check_sizes(case) -> list[int]:
    """The smallest and the middle size of the case's sweep."""
    sizes = sorted(case.sizes)
    return sorted({sizes[0], sizes[len(sizes) // 2]})


def check_case(case) -> list[str]:
    """The mismatches between pystat's outputs and the comparators' outputs, one line each."""
    if case.compare is None:
        return []
    problems = []
    sizes = check_sizes(case)
    runs = [(size, 0) for size in sizes]
    if case.variants != 1:
        runs.insert(1, (sizes[0], 1))
    for size, variant in runs:
        where = f"size {size}" + (f" variant {variant}" if variant else "")
        outputs = {}
        for impl, factory in case.impls.items():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    outputs[impl] = factory(case.input(size, variant))()
            except Exception as error:
                problems.append(f"{where}: {impl} raised {type(error).__name__}: {error}")
        if "pystat" not in outputs:
            continue
        for impl, output in outputs.items():
            if impl == "pystat":
                continue
            try:
                problem = case.compare(outputs["pystat"], output)
            except Exception as error:
                problem = f"compare raised {type(error).__name__}: {error}"
            if problem is not None:
                problems.append(f"{where}: against {impl}: {problem}")
    return problems


def check_results(modules: list[str], patterns: list[str]) -> int:
    log = _cli.log_path("bench")
    status = 0
    checked = unchecked = 0
    for module in modules:
        for case in load_cases(module):
            ident = f"{module}/{case.name}"
            if not _cli.matches(ident, patterns):
                continue
            if case.compare is None:
                unchecked += 1
                continue
            checked += 1
            output = _cli.call_worker(__file__, [module, case.name, "check"], dict(os.environ), log)
            problems = json.loads(output) if output is not None else [f"worker failed, see {log}"]
            for problem in problems:
                print(f"{ident}: {problem}", flush=True)
                status = 1
    print(f"{checked} cases checked, {unchecked} not compared by their own choice")
    return status


def main() -> int:
    parser = _cli.parser(__doc__.splitlines()[0], out=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--check-results", action="store_true")
    args = parser.parse_args()
    if args.check_results:
        if args.compare or args.promote or args.out:
            parser.error(
                "--check-results measures nothing; it takes no --compare, --promote or --out"
            )
        return check_results(args.modules or sorted(p.stem for p in CASES.glob("*.py")), args.match)

    lock = _cli.machine_lock("bench")
    if lock is None:
        print("another benchmark is running in some checkout; wait for it", file=sys.stderr)
        return 2

    modules = args.modules or sorted(p.stem for p in CASES.glob("*.py"))
    selected = {
        module: [c for c in load_cases(module) if _cli.matches(f"{module}/{c.name}", args.match)]
        for module in modules
    }
    total = sum(len(cases) for cases in selected.values()) * len(CONDITIONS)
    progress = _cli.Progress("bench", total, " ".join(sys.argv[1:]) or "all modules")
    status = 0
    log = _cli.log_path("bench")
    for module in modules:
        run: dict[str, dict] = {}
        for case in selected[module]:
            ident = f"{module}/{case.name}"
            for threads in CONDITIONS:
                env = dict(os.environ, **{v: str(threads) for v in THREAD_VARIABLES})
                output = _cli.call_worker(__file__, [module, case.name, args.rounds], env, log)
                if output is None:
                    print(f"{ident} [{threads}t]: worker failed, see {log}", file=sys.stderr)
                    status = 2
                    continue
                rows = json.loads(output)
                run[f"{ident} [{threads}t]"] = {"rows": rows, "ratios": ratios(rows)}
                progress.step(f"{ident} [{threads}t]")
        baseline_path = BASELINES / f"{module}.json"
        baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}
        for key, record in run.items():
            ours = min(r["min"] for r in record["rows"] if r["impl"] == "pystat")
            parts = [f"{impl} {ratio:.2f}x" for impl, ratio in record["ratios"].items()]
            slow = [impl for impl, ratio in record["ratios"].items() if ratio < 1.0]
            note = f"  SLOWER than {', '.join(slow)}" if slow else ""
            if args.compare and key in baseline:
                before = min(r["min"] for r in baseline[key]["rows"] if r["impl"] == "pystat")
                if ours > before * SLOWDOWN:
                    note += f"  REGRESSION {ours / before:.2f}x of baseline"
                    status = max(status, 1)
            if slow:
                status = max(status, 1)
            print(f"{key:<40} {ours * 1e9:>10.1f} ns  {'  '.join(parts)}{note}")
        _cli.out_path(args.out, "bench", module).write_text(json.dumps(run, indent=2) + "\n")
        if args.promote:
            BASELINES.mkdir(parents=True, exist_ok=True)
            baseline_path.write_text(json.dumps(run, indent=2) + "\n")
            print(f"baseline written: {baseline_path.relative_to(_cli.ROOT)}")
    progress.finish()
    return status


if __name__ == "__main__":
    sys.exit(_cli.run(main, worker))

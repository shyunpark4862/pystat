# SPDX-License-Identifier: MIT
"""Benchmark pystat against the comparators chosen for each function.

Usage: .venv/bin/python tools/bench.py [MODULE ...] [--match PATTERN] [--rounds N] [--out FILE]
                                       [--compare] [--promote]

Every case runs in a fresh process under two conditions: 1 thread and the default thread count
(10), with the comparators' threads set to the same value. For each comparator the geometric mean
of time(comparator) / time(pystat) over the size sweep must be at least 1.0 in both conditions.
``--compare`` also fails when pystat is more than 10% slower than the stored baseline;
``--promote`` stores the run as the new baseline. Only one benchmark may run at a time.
"""

import fcntl
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time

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


def time_callable(function, rounds: int) -> tuple[float, float]:
    function()
    number = 1
    while True:
        start = time.perf_counter()
        for _ in range(number):
            function()
        elapsed = time.perf_counter() - start
        if elapsed >= MIN_SECONDS:
            break
        number *= 2 if elapsed == 0 else max(2, int(MIN_SECONDS / elapsed * 1.2))
    samples = [elapsed / number]
    for _ in range(rounds - 1):
        start = time.perf_counter()
        for _ in range(number):
            function()
        samples.append((time.perf_counter() - start) / number)
    return min(samples), statistics.median(samples)


def worker(module: str, name: str, rounds: int) -> int:
    case = next(c for c in load_cases(module) if c.name == name)
    rows = []
    for size in case.sizes:
        data = case.setup(size)
        for impl, factory in case.impls.items():
            best, median = time_callable(factory(data), rounds)
            rows.append({"size": size, "impl": impl, "min": best, "median": median})
    json.dump(rows, sys.stdout)
    return 0


def ratios(rows: list[dict]) -> dict[str, float]:
    ours = {r["size"]: r["min"] for r in rows if r["impl"] == "pystat"}
    result = {}
    for impl in sorted({r["impl"] for r in rows} - {"pystat"}):
        logs = [math.log(r["min"] / ours[r["size"]]) for r in rows if r["impl"] == impl]
        result[impl] = math.exp(sum(logs) / len(logs))
    return result


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        return worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    parser = _cli.parser(__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()

    lock_path = _cli.ROOT / "build" / "bench.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another benchmark is running; wait for it to finish", file=sys.stderr)
        return 2

    modules = args.modules or sorted(p.stem for p in CASES.glob("*.py"))
    status = 0
    log = _cli.log_path("bench")
    for module in modules:
        run: dict[str, dict] = {}
        for case in load_cases(module):
            ident = f"{module}/{case.name}"
            if not _cli.matches(ident, args.match):
                continue
            for threads in CONDITIONS:
                env = dict(os.environ, **{v: str(threads) for v in THREAD_VARIABLES})
                command = [
                    sys.executable,
                    __file__,
                    "--worker",
                    module,
                    case.name,
                    str(args.rounds),
                ]
                with log.open("a") as stream:
                    result = subprocess.run(
                        command, env=env, capture_output=True, text=True, cwd=_cli.ROOT
                    )
                    stream.write(result.stderr)
                if result.returncode != 0:
                    print(f"{ident} [{threads}t]: worker failed, see {log}", file=sys.stderr)
                    status = 2
                    continue
                rows = json.loads(result.stdout)
                run[f"{ident} [{threads}t]"] = {"rows": rows, "ratios": ratios(rows)}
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
        out = args.out or _cli.ROOT / "build" / "bench" / f"{module}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(run, indent=2) + "\n")
        if args.promote:
            BASELINES.mkdir(parents=True, exist_ok=True)
            baseline_path.write_text(json.dumps(run, indent=2) + "\n")
            print(f"baseline written: {baseline_path.relative_to(_cli.ROOT)}")
    return status


if __name__ == "__main__":
    sys.exit(main())

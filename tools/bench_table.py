# SPDX-License-Identifier: MIT
"""Write the table of L0 benchmark shortfalls, docs/status/bench-L0.md, from bench/baselines/.

Usage: .venv/bin/python tools/bench_table.py [--check]

``--check`` only compares the file with the generated text: exit status 1 when it differs, so
that the table cannot fall behind the baselines (tools/check.py runs it). The history columns of
the summary are fixed numbers from earlier runs, kept here because their baselines are gone.
"""

import json
import math
import sys

import _cli

BASELINES = _cli.ROOT / "bench" / "baselines"
TABLE = _cli.ROOT / "docs" / "status" / "bench-L0.md"
NO_MARGIN = 1.2

# Cases below 1.0 / between 1.0 and 1.2 at worst, per module, after each earlier stage.
HISTORY_TITLES = (
    "After pass 9",
    "After pass 9, one input",
    "After pass 7",
    "Cases overhauled",
    "After review 2",
    "After pass 6",
    "After pass 5",
    "After passes 2 to 4",
    "After pass 1",
    "Before",
)
HISTORY = {
    "array": (
        "6 / 38",
        "6 / 41",
        "11 / 41",
        "41 / 55",
        "5 / 5",
        "4 / 7",
        "4 / 7",
        "5 / 24",
        "23 / 44",
        "64 / 43",
    ),
    "fft": (
        "0 / 0",
        "0 / 0",
        "1 / 1",
        "14 / 3",
        "0 / 0",
        "0 / 0",
        "0 / 0",
        "0 / 0",
        "0 / 2",
        "5 / 3",
    ),
    "linalg": (
        "0 / 28",
        "1 / 29",
        "4 / 25",
        "9 / 58",
        "0 / 8",
        "0 / 8",
        "0 / 8",
        "0 / 8",
        "2 / 12",
        "3 / 10",
    ),
    "random": (
        "0 / 0",
        "0 / 0",
        "0 / 0",
        "2 / 0",
        "0 / 0",
        "0 / 0",
        "0 / 0",
        "0 / 0",
        "0 / 0",
        "4 / 4",
    ),
    "sparse": (
        "0 / 5",
        "0 / 6",
        "1 / 7",
        "6 / 10",
        "0 / 2",
        "0 / 2",
        "0 / 2",
        "0 / 2",
        "2 / 4",
        "10 / 4",
    ),
    "special": (
        "2 / 8",
        "2 / 11",
        "3 / 17",
        "29 / 22",
        "2 / 12",
        "2 / 12",
        "7 / 10",
        "15 / 9",
        "36 / 7",
        "41 / 3",
    ),
    "strings": (
        "0 / 3",
        "0 / 2",
        "0 / 2",
        "3 / 5",
        "0 / 0",
        "0 / 0",
        "0 / 0",
        "0 / 0",
        "0 / 2",
        "21 / 3",
    ),
}

INTRO = """\
# L0 benchmark shortfalls

The cases of `bench/cases/` whose geometric-mean speed ratio (comparator time / pystat time
over the size sweep) is below 1.0, and those between 1.0 and 1.2 (no clear margin), for the
1-thread and 10-thread conditions. Each row is one case in one condition; the ratio is that of
its slowest comparison, and other comparators below 1.2 are listed after it. The last column
gives the ratio of the slowest comparison at each size. The baselines are in
`bench/baselines/`; `tools/bench_table.py` writes this file from them.

A size below 1.0 is a shortfall of its own (docs/process.md 5.4, rule 6): the last section lists
every size below 1.0 in a case whose geometric mean is at least 1.0.

Measured with `tools/bench.py --rounds 3 --promote` (minimum of three rounds per size, each size
timed on up to eight independently drawn inputs cycled call by call), Apple M4 Pro on AC power,
release build, after eleven optimization passes, with no other heavy process running. The
history columns from "After pass 9, one input" on timed one input per size.

Where pystat and the comparator share a floor, parity (0.9) is the target (docs/process.md 5.4):
scalar calls against `math`, `to_numpy`, and `astype` with the CastWarning the conventions require.

Accepted by the owner: `hyp2f1` at 1 thread. Its series needs extended-precision terms to keep
the 4-ULP tolerance with a rigorous error bound; a plain float64 series, as scipy uses, would
exceed the 8-ULP limit of docs/process.md 5.2 inside the guaranteed domain. Scrambled `sobol` at
large point counts, 1 thread: each point is scrambled by a nested Owen-type hash, while scipy
applies one linear matrix scramble and digital shift per sequence, a weaker randomization.
`astype` from float64 to integers at 10 to 10^3 elements: every call in these cases emits a
CastWarning, and CPython's warning machinery alone costs more than the comparator's whole call.
`strings/length bytes` against pyarrow: pystat reads 16-byte string views and writes int64
lengths, about three times the memory traffic of Arrow's int32 offsets and int32 output.
`linalg/eig_tridiagonal` with vectors near 10^3: new arrays are always C-contiguous, so the
column-major eigenvectors from LAPACK are transposed, while scipy returns them F-ordered.
`linalg/cholesky complex128` at 1024 to 2048, 1 thread: the recursive factorization is 3 to 9%
slower than one zpotrf call at 1 thread but 13 to 36% faster at 10 threads, and the bits may
not depend on the thread count, so one algorithm serves both."""


def size_text(size: int) -> str:
    exponent = round(math.log10(size)) if size > 0 else 0
    return f"1e{exponent}" if size >= 1000 and 10**exponent == size else str(size)


def per_size(rows: list[dict], impl: str) -> dict[int, float]:
    ours = {r["size"]: r["min"] for r in rows if r["impl"] == "pystat"}
    return {r["size"]: r["min"] / ours[r["size"]] for r in rows if r["impl"] == impl}


def load() -> tuple[list[tuple], list[tuple], dict[str, set[str]]]:
    """Rows of (ratio, module, case, condition, comparators, sizes) for the slowest comparison of
    each case and condition; rows of (ratio, module, case, condition, size, comparator) for sizes
    below 1.0 in passing comparisons; the case names of each module."""
    rows, sizes, cases = [], [], {}
    for path in sorted(BASELINES.glob("*.json")):
        module = path.stem
        cases[module] = set()
        for key, record in json.loads(path.read_text()).items():
            ident, condition = key.rsplit(" [", 1)
            name = ident.split("/", 1)[1]
            cases[module].add(name)
            ratios = sorted(record["ratios"].items(), key=lambda t: t[1])
            if not ratios:
                continue
            condition = "1 thread" if condition == "1t]" else "10 threads"
            others = ", ".join(f"{c} {x:.2f}" for c, x in ratios[1:] if x < NO_MARGIN)
            slowest = ratios[0][0]
            sweep = per_size(record["rows"], slowest)
            sweep_text = ", ".join(f"{size_text(s)}: {x:.2f}" for s, x in sorted(sweep.items()))
            comparators = slowest + (", " + others if others else "")
            rows.append((ratios[0][1], module, name, condition, comparators, sweep_text))
            for impl, mean in ratios:
                if round(mean, 2) < 1.0:
                    continue
                for size, ratio in per_size(record["rows"], impl).items():
                    if round(ratio, 2) < 1.0:
                        sizes.append((ratio, module, name, condition, size, impl))
    return sorted(rows), sorted(sizes), cases


def generate() -> str:
    rows, sizes, cases = load()
    below = [r for r in rows if round(r[0], 2) < 1.0]
    middle = [r for r in rows if 1.0 <= round(r[0], 2) <= NO_MARGIN]

    def worst(module: str) -> tuple[int, int]:
        lowest: dict[str, float] = {}
        for r in rows:
            if r[1] == module:
                lowest[r[2]] = min(lowest.get(r[2], math.inf), round(r[0], 2))
        values = lowest.values()
        return sum(x < 1.0 for x in values), sum(1.0 <= x <= NO_MARGIN for x in values)

    out = [INTRO, "", "## Summary", ""]
    head = ["Module", "Cases", "Below 1.0 in a condition", "1.0 to 1.2 at worst", *HISTORY_TITLES]
    out.append("| " + " | ".join(head) + " |")
    out.append("|---|" + "---:|" * (len(head) - 1))
    for module in sorted(cases):
        a, b = worst(module)
        history = HISTORY.get(module, ("",) * len(HISTORY_TITLES))
        out.append(f"| {module} | {len(cases[module])} | {a} | {b} | {' | '.join(history)} |")
    sections = (
        (f"Below 1.0 ({len(below)} rows), slowest first", below),
        (f"Between 1.0 and 1.2 ({len(middle)} rows)", middle),
    )
    for title, selected in sections:
        out += ["", "## " + title, ""]
        out.append("| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |")
        out.append("|---:|---|---|---|---:|---|---|")
        for i, r in enumerate(selected, 1):
            out.append(f"| {i} | {r[1]} | {r[2]} | {r[3]} | {r[0]:.2f} | {r[4]} | {r[5]} |")
    out += ["", f"## Sizes below 1.0 in cases that pass on the geometric mean ({len(sizes)} rows)"]
    out += ["", "| # | Module | Case | Condition | Size | Ratio | Comparator |"]
    out.append("|---:|---|---|---|---:|---:|---|")
    for i, r in enumerate(sizes, 1):
        out.append(f"| {i} | {r[1]} | {r[2]} | {r[3]} | {size_text(r[4])} | {r[0]:.2f} | {r[5]} |")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = _cli.parser(__doc__.splitlines()[0], modules=False, match=False)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = generate()
    if args.check:
        if TABLE.read_text() != text:
            print(f"{TABLE.relative_to(_cli.ROOT)} is out of date; run tools/bench_table.py")
            return 1
        return 0
    TABLE.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

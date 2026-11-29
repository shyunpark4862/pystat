# SPDX-License-Identifier: MIT
"""Record and check bit-exact results of public functions.

Usage: .venv/bin/python tools/golden.py check|record|list [MODULE ...] [--match PATTERN]
                                        [--threads 1,3,10]

``--match`` selects cases by the id ``<module>/<name>``. Workers' standard error goes to
``build/logs/golden/``.

Cases come from ``tests/golden/cases_<module>.py``: a generator ``cases()`` yielding
``(name, callable)`` pairs whose inputs are literals or come from fixed seeds. Every module runs in
a separate process for each thread count; the results must be identical across thread counts, and
``check`` compares them with ``tests/golden/data/<module>.json``. Floats are stored with
``float.hex`` so that every bit, including the sign of zero and nan payloads, is compared. Errors
are results too: they are stored as class name and message.

Optimizations may change bits. Re-record when the changed cases still meet their accuracy contracts
and say why in the commit message (docs/process.md section 5.3).
"""

import hashlib
import importlib
import json
import math
import os
import pathlib
import sys

import _cli

GOLDEN = _cli.ROOT / "tests" / "golden"

# Arrays up to this size are stored element by element; larger ones as a digest.
INLINE_ELEMENTS = 64
INLINE_HEAD = 8
DATA = GOLDEN / "data"


def encode(value: object) -> object:
    """Turn a result into JSON that compares equal only when the bits are equal."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return {"int": str(value)}
    if isinstance(value, float):
        if math.isnan(value):
            return {"float": value.hex(), "nan_bits": _float_bits(value)}
        return {"float": value.hex()}
    if isinstance(value, complex):
        return {"complex": [encode(value.real), encode(value.imag)]}
    if isinstance(value, (list, tuple)):
        return {type(value).__name__: [encode(v) for v in value]}
    if isinstance(value, dict):
        return {"dict": [[encode(k), encode(v)] for k, v in sorted(value.items(), key=repr)]}
    if type(value).__module__.startswith("pystat") and type(value).__name__ == "ndarray":
        flat = value.reshape(-1)
        out = {"ndarray": value.dtype.name, "shape": list(value.shape)}
        if flat.size <= INLINE_ELEMENTS:
            out["values"] = [encode(flat[i]) for i in range(flat.size)]
            return out
        # Large arrays keep a digest of their bits and the first few values for diagnosis.
        out["head"] = [encode(flat[i]) for i in range(INLINE_HEAD)]
        out["sha256"] = hashlib.sha256(_array_bytes(flat)).hexdigest()
        return out
    if type(value).__module__.startswith("pystat") and type(value).__name__ == "SparseMatrix":
        return {
            "SparseMatrix": value.format,
            "shape": list(value.shape),
            "data": encode(value.data),
            "indices": encode(value.indices),
            "indptr": encode(value.indptr),
        }
    to_golden = getattr(value, "_golden", None)
    if callable(to_golden):
        return {"object": type(value).__qualname__, "state": encode(to_golden())}
    raise TypeError(f"golden: cannot encode {type(value).__qualname__}")


def _array_bytes(flat) -> bytes:
    if flat.dtype.name == "string":
        return "\x00".join(flat[i] for i in range(flat.size)).encode()
    return bytes(memoryview(flat.copy()))


def _float_bits(value: float) -> str:
    import struct

    return struct.pack("<d", value).hex()


def run_cases(module: str, patterns: list[str]) -> dict[str, object]:
    sys.path.insert(0, str(GOLDEN))
    cases = importlib.import_module(f"cases_{module}").cases()
    results = {}
    for name, function in cases:
        if not _cli.matches(f"{module}/{name}", patterns):
            continue
        try:
            results[name] = encode(function())
        except Exception as error:  # noqa: BLE001 - errors are recorded results
            results[name] = {"error": type(error).__qualname__, "message": str(error)}
    return results


def worker(module: str, patterns: list[str]) -> int:
    json.dump(run_cases(module, patterns), sys.stdout, sort_keys=True)
    return 0


def collect(
    module: str, patterns: list[str], threads: list[int], log: pathlib.Path
) -> dict[int, dict]:
    outputs = {}
    for count in threads:
        env = dict(os.environ, PYSTAT_NUM_THREADS=str(count))
        output = _cli.call_worker(__file__, [module, patterns], env, log)
        if output is None:
            print(f"{module} [{count} threads]: worker failed, see {log}", file=sys.stderr)
            raise SystemExit(2)
        outputs[count] = json.loads(output)
    return outputs


def main() -> int:
    parser = _cli.parser(__doc__.splitlines()[0], commands=("check", "record", "list"))
    parser.add_argument("--threads", default="1,3,10")
    args = parser.parse_args()
    threads = [int(t) for t in args.threads.split(",")]
    modules = args.modules or sorted(p.stem[len("cases_") :] for p in GOLDEN.glob("cases_*.py"))
    status = 0
    log = _cli.log_path("golden")
    for module in modules:
        outputs = collect(module, args.match, threads, log)
        first = outputs[threads[0]]
        if args.command == "list":
            print(f"{module}: {len(first)} cases")
            continue
        dependent = sorted(
            name for name in first if any(outputs[t].get(name) != first[name] for t in threads)
        )
        for name in dependent:
            print(f"{module}/{name}: result depends on the thread count")
            status = 1
        path = DATA / f"{module}.json"
        if args.command == "record":
            stored = json.loads(path.read_text()) if path.exists() else {}
            if not args.match:
                stored = {}
            stored.update({k: v for k, v in first.items() if k not in dependent})
            DATA.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")
            print(f"{module}: recorded {len(first) - len(dependent)} cases")
            continue
        stored = json.loads(path.read_text()) if path.exists() else {}
        changed = [n for n in first if n in stored and stored[n] != first[n]]
        new = [n for n in first if n not in stored]
        gone = [n for n in stored if n not in first and _cli.matches(f"{module}/{n}", args.match)]
        for label, names in (("CHANGED", changed), ("NEW", new), ("GONE", gone)):
            for name in names:
                print(f"{module}/{name}: {label}")
        if changed or new or gone:
            status = 1
        else:
            print(f"{module}: {len(first)} cases identical at threads {args.threads}")
    return status


if __name__ == "__main__":
    sys.exit(_cli.run(main, worker))

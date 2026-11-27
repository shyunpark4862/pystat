# SPDX-License-Identifier: MIT
"""Run the test suite with a progress bar.

Usage: .venv/bin/python tools/test.py [MODULE ...] [--tier quick|deep|all]
           [--build release|asan|debug] [--match PATTERN] [--jobs N] [-- PYTEST_ARGS]

Tests run in parallel worker processes first; tests marked ``serial`` run alone afterwards. The
pytest output goes to the log file; the console shows the progress bar and the summary.
"""

import pathlib
import subprocess
import sys

import _cli

TIERS = ("quick", "deep", "all")
BUILDS = ("release", "asan", "debug")


def main() -> int:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1 :]
    parser = _cli.parser(__doc__.splitlines()[0])
    parser.add_argument("--tier", choices=TIERS, default="quick")
    parser.add_argument("--build", choices=BUILDS, default="release")
    args = parser.parse_args(argv)
    jobs = _cli.check_jobs(args.jobs)

    paths = [str(_cli.ROOT / "tests" / m) for m in args.modules] or [str(_cli.ROOT / "tests")]
    for path in paths:
        if not pathlib.Path(path).exists():
            print(f"no tests for module {pathlib.Path(path).name!r}", file=sys.stderr)
            return 2

    command, env = _cli.python_for_build(args.build)
    env["PYSTAT_TIER"] = args.tier
    env["PYSTAT_MATCH"] = "\x1f".join(args.match)
    env["PYTHONPATH"] = str(_cli.ROOT / "tools") + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    base = [*command, "-m", "pytest", "-p", "pytest_progress", "-q", "-rfE", *paths, *extra]
    if args.build == "asan":
        # Worker processes would not inherit the sanitizer preload, so everything runs in one
        # process. Sanitizer runs happen in review steps and once a day, not on every commit.
        stages = [("asan", [*base, "-p", "no:xdist"])]
    else:
        stages = [
            ("parallel", [*base, "-m", "not serial", "-n", str(jobs)]),
            ("serial", [*base, "-m", "serial", "-p", "no:xdist"]),
        ]

    log = _cli.log_path("test")
    status = 0
    with log.open("w") as stream:
        for name, stage in stages:
            print(f"[{name}]", file=sys.stderr)
            stream.write(f"$ {' '.join(stage)}\n")
            stream.flush()
            result = subprocess.run(stage, cwd=_cli.ROOT, env=env, stdout=stream)
            # Exit code 5 means that no test was selected in this stage.
            if result.returncode not in (0, 5):
                status = 1 if result.returncode == 1 else 2
    summary = [
        line
        for line in log.read_text().splitlines()
        if line.startswith(("FAILED", "ERROR")) or " passed" in line or " failed" in line
    ]
    print("\n".join(summary) or "no tests selected", file=sys.stderr)
    print(f"log: {log.relative_to(_cli.ROOT)}", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())

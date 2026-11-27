# SPDX-License-Identifier: MIT
"""Conventions shared by the command-line tools.

Every tool takes the same options with the same meaning:

- ``MODULE ...``: positional module names (``array``, ``linalg`` ...); none means all.
- ``--match PATTERN``: keep ids that match. A pattern with ``*`` or ``?`` is a glob over the whole
  id; any other pattern is a substring. Repeatable; one match is enough.
- ``--jobs N``: worker processes, default 8, at most 10 (the performance cores).
- ``--out FILE``: where to write the result file.

Exit status: 0 success, 1 failures or regressions, 2 usage or tool errors. Full output of
subprocesses goes to ``build/logs/<tool>/<timestamp>.log``; the 20 newest logs are kept.
"""

import argparse
import datetime
import fnmatch
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAX_JOBS = 10
DEFAULT_JOBS = 8
KEEP_LOGS = 20


def parser(description: str, *, modules: bool = True) -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=description)
    if modules:
        result.add_argument("modules", nargs="*", metavar="MODULE", help="modules (default all)")
    result.add_argument("--match", action="append", default=[], metavar="PATTERN")
    result.add_argument("--jobs", type=int, default=DEFAULT_JOBS, metavar="N")
    result.add_argument("--out", type=pathlib.Path, metavar="FILE")
    return result


def check_jobs(jobs: int) -> int:
    if not 1 <= jobs <= MAX_JOBS:
        print(f"--jobs must be between 1 and {MAX_JOBS}, got {jobs}", file=sys.stderr)
        sys.exit(2)
    return jobs


def matches(identifier: str, patterns: list[str]) -> bool:
    if not patterns:
        return True
    for pattern in patterns:
        if any(c in pattern for c in "*?"):
            if fnmatch.fnmatchcase(identifier, pattern):
                return True
        elif pattern in identifier:
            return True
    return False


def log_path(tool: str) -> pathlib.Path:
    directory = ROOT / "build" / "logs" / tool
    directory.mkdir(parents=True, exist_ok=True)
    logs = sorted(directory.glob("*.log"))
    for old in logs[: max(0, len(logs) - KEEP_LOGS + 1)]:
        old.unlink()
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return directory / f"{stamp}.log"


def python_for_build(build: str) -> tuple[list[str], dict[str, str]]:
    """Return the interpreter command and environment that load the given build.

    The sanitizer runtime must be loaded before the interpreter starts. The framework launcher
    re-executes the real interpreter and loses the preload, so the real binary is used directly.
    """
    env = dict(os.environ)
    if build == "release":
        env.pop("PYSTAT_BUILD", None)
        return [sys.executable], env
    env["PYSTAT_BUILD"] = build
    if build == "asan":
        import subprocess
        import sysconfig

        runtime = subprocess.check_output(
            ["clang++", "-print-file-name=libclang_rt.asan_osx_dynamic.dylib"], text=True
        ).strip()
        app = pathlib.Path(sys.base_prefix) / "Resources/Python.app/Contents/MacOS/Python"
        site = sysconfig.get_paths()["purelib"]
        env["DYLD_INSERT_LIBRARIES"] = runtime
        env["ASAN_OPTIONS"] = "detect_leaks=0:abort_on_error=1"
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), site])
        return [str(app)], env
    return [sys.executable], env

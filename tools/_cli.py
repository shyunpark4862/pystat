# SPDX-License-Identifier: MIT
"""Conventions shared by the command-line tools.

A tool offers those of the shared options that it supports, always with the same meaning:

- ``MODULE ...``: positional module names (``array``, ``linalg`` ...); none means all.
- ``--match PATTERN``: keep the ids that match: ``<module>/<name>``, or the pytest node id for
  tests. A pattern with ``*`` or ``?`` is a glob over the whole id; any other pattern is a
  substring. Repeatable; one match is enough.
- ``--jobs N``: worker processes, default 8, at most 10 (the performance cores).
- ``--out FILE``: where to write the result file instead of ``build/<tool>/<module>.json``; it
  needs exactly one MODULE, since every module has a result file of its own.

Exit status: 0 success, 1 failures or regressions, 2 usage or tool errors. Full output of
subprocesses goes to ``build/logs/<tool>/<timestamp>.log``; the 20 newest logs are kept.
"""

import argparse
import datetime
import fnmatch
import json
import os
import pathlib
import subprocess
import sys
from collections.abc import Callable, Iterable

ROOT = pathlib.Path(__file__).resolve().parents[1]
CPP_SUFFIXES = frozenset({".hpp", ".cpp", ".h"})
MAX_JOBS = 10
DEFAULT_JOBS = 8
KEEP_LOGS = 20


class _Parser(argparse.ArgumentParser):
    """An argument parser that also checks the shared options against each other."""

    def parse_args(self, args=None, namespace=None):
        result = super().parse_args(args, namespace)
        jobs = getattr(result, "jobs", DEFAULT_JOBS)
        if not 1 <= jobs <= MAX_JOBS:
            self.error(f"--jobs must be between 1 and {MAX_JOBS}, got {jobs}")
        if getattr(result, "out", None) is not None and len(getattr(result, "modules", [])) != 1:
            self.error("--out FILE writes the result of one module; name exactly one MODULE")
        return result


def parser(
    description: str,
    *,
    commands: tuple[str, ...] = (),
    modules: bool = True,
    match: bool = True,
    jobs: bool = False,
    out: bool = False,
) -> argparse.ArgumentParser:
    """An argument parser offering the shared options that the tool supports. With `commands`,
    the first positional argument is one of them, before the modules."""
    result = _Parser(description=description)
    if commands:
        result.add_argument("command", choices=commands)
    if modules:
        result.add_argument("modules", nargs="*", metavar="MODULE", help="modules (default all)")
    if match:
        result.add_argument("--match", action="append", default=[], metavar="PATTERN")
    if jobs:
        result.add_argument("--jobs", type=int, default=DEFAULT_JOBS, metavar="N")
    if out:
        result.add_argument("--out", type=pathlib.Path, metavar="FILE")
    return result


def out_path(out: pathlib.Path | None, tool: str, module: str) -> pathlib.Path:
    """The result file of `module`: `out` when given, otherwise ``build/<tool>/<module>.json``."""
    path = out or ROOT / "build" / tool / f"{module}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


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


def source_files(directories: Iterable[str], suffixes: Iterable[str]) -> list[pathlib.Path]:
    """Every file with one of `suffixes` below the given project directories, sorted."""
    wanted = set(suffixes)
    files: list[pathlib.Path] = []
    for directory in directories:
        base = ROOT / directory
        if base.exists():
            files += [p for p in base.rglob("*") if p.suffix in wanted]
    return sorted(files)


def log_path(tool: str) -> pathlib.Path:
    directory = ROOT / "build" / "logs" / tool
    directory.mkdir(parents=True, exist_ok=True)
    logs = sorted(directory.glob("*.log"))
    for old in logs[: max(0, len(logs) - KEEP_LOGS + 1)]:
        old.unlink()
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return directory / f"{stamp}.log"


class Progress:
    """Progress of a long run, shown as one flushed line per step and kept in
    ``build/logs/<tool>/progress.txt``, which another process can read at any time.

    Each step reports how many of `total` are done, the last item, the elapsed time and an
    estimate of the time left from the mean time per step so far.
    """

    def __init__(self, tool: str, total: int, what: str):
        self.path = ROOT / "build" / "logs" / tool / "progress.txt"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.total, self.what, self.done = total, what, 0
        self.start = datetime.datetime.now()
        self._write("running", "")

    def step(self, item: str) -> None:
        self.done += 1
        print(self._write("running", item), flush=True)

    def finish(self, state: str = "finished") -> None:
        self._write(state, "")

    def _write(self, state: str, item: str) -> str:
        now = datetime.datetime.now()
        elapsed = (now - self.start).total_seconds()
        line = f"[{self.done}/{self.total}] {item}  elapsed {_clock(elapsed)}"
        if self.done:
            line += f"  left about {_clock(elapsed / self.done * (self.total - self.done))}"
        self.path.write_text(
            f"run: {self.what}\nstate: {state}\nstarted: {self.start:%Y-%m-%d %H:%M:%S}\n"
            f"updated: {now:%Y-%m-%d %H:%M:%S}\n{line}\n"
        )
        return line


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}"


def machine_lock(name: str):
    """An exclusive lock shared by every checkout and worktree of the repository, or None when
    another process holds it; benchmarks take it so that no two run at the same time."""
    import fcntl

    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    path = pathlib.Path(common or ROOT / "build") / f"pystat-{name}.lock"
    lock = path.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    return lock


def run_logged(command: list[str], log: pathlib.Path) -> int:
    """Run `command` in the project root, showing its output and appending it to `log`."""
    with log.open("a") as stream:
        stream.write(f"$ {' '.join(command)}\n")
        stream.flush()
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        for line in process.stdout:
            sys.stdout.write(line)
            stream.write(line)
        return process.wait()


def call_worker(script: str, arguments: list, env: dict[str, str], log: pathlib.Path) -> str | None:
    """Run the worker of `script` (see `run`) in a fresh process on JSON-encodable `arguments`.

    Returns what the worker wrote to its standard output, or None when it failed; its standard
    error goes to `log`."""
    command = [sys.executable, script, "--worker", json.dumps(arguments)]
    result = subprocess.run(command, env=env, capture_output=True, text=True, cwd=ROOT)
    with log.open("a") as stream:
        stream.write(result.stderr)
    return result.stdout if result.returncode == 0 else None


def run(main: Callable[[], int], worker: Callable[..., int] | None = None) -> int:
    """The exit status of the tool: `worker` when `call_worker` started the process, else `main`."""
    if worker is not None and sys.argv[1:2] == ["--worker"]:
        return worker(*json.loads(sys.argv[2]))
    return main()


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

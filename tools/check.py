# SPDX-License-Identifier: MIT
"""Run every source check without changing files: formatting, lint, comment and message rules,
whether STATUS.md matches docs/status/ and whether the benchmark shortfall table matches
bench/baselines/.

Usage: python tools/check.py

Exit status 0 means every check passed, 1 means at least one failed, 2 means a tool is missing.
The script needs ruff and clang-format on the path or in .venv/bin; it does not import pystat,
so it also runs where the extension is not built (for example in CI). The output of every check is
also written to ``build/logs/check/``.
"""

import shutil
import sys

import _cli

CPP_DIRS = ("cpp",)


def tool(name: str) -> str | None:
    local = _cli.ROOT / ".venv" / "bin" / name
    return str(local) if local.exists() else shutil.which(name)


def cpp_files() -> list[str]:
    return [str(p) for p in _cli.source_files(CPP_DIRS, _cli.CPP_SUFFIXES)]


def main() -> int:
    _cli.parser(__doc__.splitlines()[0], modules=False, match=False).parse_args()
    ruff, clang_format = tool("ruff"), tool("clang-format")
    if ruff is None or clang_format is None:
        print("missing tool: install ruff and clang-format (pinned in pyproject.toml)")
        return 2
    checks = [
        ("ruff format", [ruff, "format", "--check", "--quiet", "."]),
        ("ruff lint", [ruff, "check", "--quiet", "."]),
        ("clang-format", [clang_format, "--dry-run", "--Werror", *cpp_files()]),
        ("comments", [sys.executable, str(_cli.ROOT / "tools" / "check_comments.py")]),
        ("messages", [sys.executable, str(_cli.ROOT / "tools" / "check_messages.py")]),
        ("status", [sys.executable, str(_cli.ROOT / "tools" / "status.py"), "--check"]),
        ("bench table", [sys.executable, str(_cli.ROOT / "tools" / "bench_table.py"), "--check"]),
    ]
    log = _cli.log_path("check")
    failed = []
    for name, command in checks:
        returncode = _cli.run_logged(command, log)
        print(f"{name}: {'ok' if returncode == 0 else 'FAILED'}", flush=True)
        if returncode != 0:
            failed.append(name)
    if failed:
        hint = (
            "run tools/format.py to fix formatting, tools/status.py to regenerate STATUS.md and"
            " tools/bench_table.py to regenerate the benchmark table"
        )
        print(f"failed: {', '.join(failed)}; {hint}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

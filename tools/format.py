# SPDX-License-Identifier: MIT
"""Apply the formatters in place: ruff for Python, clang-format for C++.

Usage: .venv/bin/python tools/format.py
"""

import subprocess
import sys

import _cli
from check import cpp_files, tool


def main() -> int:
    ruff, clang_format = tool("ruff"), tool("clang-format")
    if ruff is None or clang_format is None:
        print("missing tool: install ruff and clang-format (pinned in pyproject.toml)")
        return 2
    steps = [
        [ruff, "check", "--quiet", "--fix", "--select", "I", "."],
        [ruff, "format", "--quiet", "."],
        [clang_format, "-i", *cpp_files()],
    ]
    for command in steps:
        if subprocess.run(command, cwd=_cli.ROOT).returncode != 0:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

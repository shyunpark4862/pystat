# SPDX-License-Identifier: MIT
"""Prepare a development checkout: put src/ on the virtual environment's path and install hooks.

Usage: .venv/bin/python tools/setup_dev.py
"""

import pathlib
import subprocess
import sys
import sysconfig

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    if sys.prefix == sys.base_prefix:
        print("run this with the virtual environment's interpreter (.venv/bin/python)")
        return 2
    site = pathlib.Path(sysconfig.get_paths()["purelib"])
    (site / "pystat-dev.pth").write_text(f"{ROOT / 'src'}\n")
    subprocess.run(["git", "config", "core.hooksPath", "tools/hooks"], cwd=ROOT, check=True)
    print(f"added {ROOT / 'src'} to {site}; git hooks point to tools/hooks")
    return 0


if __name__ == "__main__":
    sys.exit(main())

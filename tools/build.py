# SPDX-License-Identifier: MIT
"""Configure and build the C++ extension with one of the CMake presets.

Usage: .venv/bin/python tools/build.py [release|debug|asan] [--clean]
"""

import argparse
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRESETS = ("release", "debug", "asan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("preset", nargs="?", default="release", choices=PRESETS)
    parser.add_argument("--clean", action="store_true", help="delete the build directory first")
    args = parser.parse_args()

    build_dir = ROOT / "build" / args.preset
    if args.clean and build_dir.exists():
        shutil.rmtree(build_dir)
    if not (build_dir / "build.ninja").exists():
        result = subprocess.run(["cmake", "--preset", args.preset], cwd=ROOT)
        if result.returncode != 0:
            return 1
    result = subprocess.run(["cmake", "--build", "--preset", args.preset], cwd=ROOT)
    return 0 if result.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

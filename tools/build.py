# SPDX-License-Identifier: MIT
"""Configure and build the C++ extension with one of the CMake presets.

Usage: .venv/bin/python tools/build.py [release|debug|asan] [--clean]

The output of CMake and the compiler is shown and also written to ``build/logs/build/``.
"""

import shutil
import sys

import _cli

PRESETS = ("release", "debug", "asan")


def main() -> int:
    parser = _cli.parser(__doc__.splitlines()[0], modules=False, match=False)
    parser.add_argument("preset", nargs="?", default="release", choices=PRESETS)
    parser.add_argument("--clean", action="store_true", help="delete the build directory first")
    args = parser.parse_args()

    build_dir = _cli.ROOT / "build" / args.preset
    if args.clean and build_dir.exists():
        shutil.rmtree(build_dir)
    log = _cli.log_path("build")
    if not (build_dir / "build.ninja").exists():
        if _cli.run_logged(["cmake", "--preset", args.preset], log) != 0:
            return 1
    return 0 if _cli.run_logged(["cmake", "--build", "--preset", args.preset], log) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

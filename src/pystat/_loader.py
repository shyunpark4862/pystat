# SPDX-License-Identifier: MIT
"""Locate and import the compiled extension module."""

import importlib
import importlib.machinery
import importlib.util
import os
import pathlib
import sys
from types import ModuleType

# Development builds other than release live outside the package directory. Setting
# PYSTAT_BUILD selects one of them; the release build sits next to this file.
_BUILD_VARIABLE = "PYSTAT_BUILD"
_DEV_BUILDS = ("debug", "asan")


def load_core() -> ModuleType:
    build = os.environ.get(_BUILD_VARIABLE, "")
    if not build or build == "release":
        return importlib.import_module("pystat._core")
    if build not in _DEV_BUILDS:
        raise ImportError(
            f"pystat: {_BUILD_VARIABLE}={build!r} is not a known build; use one of "
            f"'release', {', '.join(repr(b) for b in _DEV_BUILDS)}"
        )
    root = pathlib.Path(__file__).resolve().parents[2]
    directory = root / "build" / build / "core"
    suffixes = importlib.machinery.EXTENSION_SUFFIXES
    candidates = [p for s in suffixes for p in directory.glob(f"_core{s}")]
    if not candidates:
        raise ImportError(
            f"pystat: no {build} build of pystat._core in {directory}; run `tools/build.py {build}`"
        )
    spec = importlib.util.spec_from_file_location("pystat._core", candidates[0])
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["pystat._core"] = module
    spec.loader.exec_module(module)
    return module

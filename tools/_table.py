# SPDX-License-Identifier: MIT
"""The command line shared by the generators of constant tables (``tools/*_table.py``).

A generator computes the text of one ``.inc`` file. Without arguments the file is written;
``--check`` only compares it with the computed text and reports a stale file (exit status 1).
"""

import pathlib
import sys
from collections.abc import Callable

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main(target: pathlib.Path, render: Callable[[], str], tool: str) -> int:
    """Write `target` from `render()`, or with ``--check`` compare them; `tool` names the script."""
    text = render()
    if "--check" in sys.argv[1:]:
        if not target.exists() or target.read_text() != text:
            print(f"{target.relative_to(ROOT)} is out of date; run tools/{tool}")
            return 1
        return 0
    target.write_text(text)
    return 0

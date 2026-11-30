# SPDX-License-Identifier: MIT
"""Show the progress of every long run in this checkout and its worktrees.

Long tools (bench, refs) keep ``build/logs/<tool>/progress.txt`` up to date whatever happens to
their standard output, so a run whose output is piped or redirected can still be followed. This
tool prints each running one with its last step, and flags a run whose file has not changed for
longer than ``--stale`` minutes (default 15) as possibly stuck.
"""

import argparse
import datetime
import pathlib
import subprocess
import sys

from _cli import ROOT


def checkouts() -> list[pathlib.Path]:
    out = subprocess.run(
        ["git", "worktree", "list", "--porcelain"], cwd=ROOT, capture_output=True, text=True
    ).stdout
    return [pathlib.Path(line[9:]) for line in out.splitlines() if line.startswith("worktree ")]


def read(path: pathlib.Path) -> dict[str, str]:
    fields, last = {}, ""
    for line in path.read_text().splitlines():
        key, sep, value = line.partition(": ")
        if sep and key in {"run", "state", "started", "updated"}:
            fields[key] = value
        else:
            last = line
    fields["last"] = last
    return fields


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="also show finished runs")
    parser.add_argument("--stale", type=float, default=15.0, help="minutes without an update")
    args = parser.parse_args()
    now = datetime.datetime.now()
    shown = 0
    for checkout in checkouts():
        for path in sorted(checkout.glob("build/logs/*/progress.txt")):
            fields = read(path)
            if fields.get("state") != "running" and not args.all:
                continue
            updated = datetime.datetime.strptime(fields["updated"], "%Y-%m-%d %H:%M:%S")
            idle = (now - updated).total_seconds() / 60
            where = checkout.name if checkout != ROOT else "main"
            note = f"  NO UPDATE FOR {idle:.0f} MIN" if idle > args.stale else ""
            print(
                f"{where} {path.parent.name} ({fields.get('run', '')}), state {fields['state']}, "
                f"since {fields.get('started', '?')}: {fields['last']}{note}"
            )
            shown += 1
    if not shown:
        print("no long run in progress")
    return 0


if __name__ == "__main__":
    sys.exit(main())

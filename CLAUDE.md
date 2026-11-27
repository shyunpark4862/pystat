# Working on pystat

pystat (`import pystat as pyst`) is a numerical computing and statistics library for Python,
implemented in C++ with nanobind and tuned for one machine (Apple M4 Pro, macOS 26).

## Read before working
1. [docs/process.md](docs/process.md): priorities, phases, the layer cycle, done criteria.
2. [docs/conventions.md](docs/conventions.md): API rules. Every public function follows them.
3. [docs/style.md](docs/style.md): code and comment style.
4. [docs/modules.md](docs/modules.md): which module owns which feature.
5. [STATUS.md](STATUS.md): where each module stands.

## Non-negotiable
- Speed first, then guaranteed accuracy, then consistency. Never cite another library's behaviour
  as the reason for a choice, in code or docs.
- One feature, one name: no aliases, no re-exports, no computation methods.
- No implicit conversion of objects or shapes; casting never raises.
- No external code beyond nanobind, Kiwi and utf8proc; no assembly; no runtime dependencies.
- Code, comments, docs and commit messages in English. No history, dates or decision numbers in
  code or docstrings.
- Results are bit-identical for a fixed thread count, and across thread counts unless registered.

## Commands
```bash
.venv/bin/python tools/setup_dev.py      # once per checkout: src/ on the path, git hooks
.venv/bin/python tools/build.py          # release build into src/pystat (also: debug, asan)
.venv/bin/python -m pytest -q            # quick tests
.venv/bin/python tools/format.py         # apply formatters
.venv/bin/python tools/check.py          # formatting, lint, comment rules
```

## Before each commit
The done criteria in docs/process.md section 4. Commit small, to `main`, with an English message.

## Ask the owner
Scope tables, the L0 foundation design, design-changing review findings, API questions the
conventions do not answer, accuracy or speed compromises, new external code or data.

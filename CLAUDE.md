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
- Speed first, then guaranteed accuracy, then consistency.
- API choices follow the rules in docs/conventions.md, never "another library does it this way".
  If no rule answers a question, propose a new general rule; do not make a one-off exception.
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
.venv/bin/python tools/test.py           # quick tests (--tier deep|all, --build asan)
.venv/bin/python tools/format.py         # apply formatters
.venv/bin/python tools/check.py          # formatting, lint, comment rules
.venv/bin/python tools/refs.py MODULE    # reference values from contracts/ (--sweep for large sets)
.venv/bin/python tools/accuracy.py MODULE  # error against the contracts
.venv/bin/python tools/bench.py MODULE   # speed against the chosen comparators (--compare, --promote)
.venv/bin/python tools/bench.py --check-results MODULE  # outputs of pystat and comparators agree
.venv/bin/python tools/bench_table.py    # shortfall table docs/status/bench-L0.md from the baselines
.venv/bin/python tools/golden.py check MODULE  # bit-exact results at 1, 3 and 10 threads
.venv/bin/python tools/status.py         # STATUS.md from docs/status/<module>.md (--check compares)
.venv/bin/python tools/progress.py       # progress of every long run here and in the worktrees
```
All tools build on tools/_cli.py and offer those of its options they support (`MODULE ...`,
`--match`, `--jobs`, `--out FILE` for one module; see `--help`); exit status 0 success, 1 failure,
2 usage or tool error; logs in `build/logs/<tool>/`.

## Long runs
- A run expected to take more than 30 minutes is reported on every 10 minutes by whoever started
  it: what is done, what is left and the estimated end.
- Long tools (bench, refs) keep `build/logs/<tool>/progress.txt` current whatever happens to their
  output; a long script of your own writes one too, through `_cli.Progress`.
- Follow a long run through that file (`tools/progress.py`), never through its piped output:
  `| tail`, `| head` or a redirection shows nothing until the run ends. Start such runs in the
  background with their full output in a log file.
- Benchmarks take a lock shared by every worktree; only one runs on the machine at a time.
- Wait for a background process by its PID (`while kill -0 PID; do sleep 5; done`), never by
  `pgrep -f <pattern>`: the waiting shell's own command line contains the pattern, so the loop
  never ends.

## Before each commit
The done criteria in docs/process.md section 4. Commit small, to `main`, with an English message.

## Ask the owner
Scope tables, the L0 foundation design, design-changing review findings, API questions the
conventions do not answer, accuracy or speed compromises, new external code or data.

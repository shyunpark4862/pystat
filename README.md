# pystat

Numerical computing and statistics for Python, implemented in C++ and tuned for Apple silicon.

The library is under construction. See [docs/modules.md](docs/modules.md) for the planned modules
and [STATUS.md](STATUS.md) for progress.

```python
import pystat as pyst
```

## Building

pystat is built from source for the machine it runs on. It needs Python 3.15, CMake, Ninja and
Apple clang.

```bash
uv venv --python 3.15 .venv
uv pip install --python .venv/bin/python --group dev
.venv/bin/python tools/setup_dev.py
.venv/bin/python tools/build.py
```

## License

MIT. See [LICENSE](LICENSE).

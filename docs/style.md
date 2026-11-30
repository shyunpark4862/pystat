# Code style

Formatting is done by tools; this page lists the rules that tools cannot apply by themselves.
`tools/format.py` formats, `tools/check.py` checks (it also runs as the pre-commit hook and in CI).

## Common

- English, UTF-8, LF line endings, no trailing whitespace, one final newline.
- Indentation 4 spaces, line length 100.
- Every source file starts with a license line, then a short description of the file:
  - C++: `// SPDX-License-Identifier: MIT`, then a `/** @file ... */` block.
  - Python: `# SPDX-License-Identifier: MIT`, then a module docstring.

## C++

- C++23, Apple clang, `#pragma once`, file names in `snake_case` with `.hpp` and `.cpp`.
- clang-format (configuration in `.clang-format`): braces on the same line, `double* x`, includes
  grouped as own header, standard library, operating system, third party, project.
- No `using namespace` in headers. No naked `new` or `delete`; ownership is expressed with RAII.
- Errors are thrown as pystat exception types and translated to Python exceptions in the bindings.
- Zero compiler warnings: the project's sources build with `-Werror` and the warning set in
  `CMakeLists.txt`. Code under `third_party/` is built separately with its own flags.
- No inline assembly and no assembly files. NEON and SME intrinsics are allowed.

Names:

| Entity | Form | Example |
|---|---|---|
| Types and template parameters | `PascalCase` | `NDArray`, `ThreadPool` |
| Functions and variables | `snake_case` | `solve_lower`, `n_rows` |
| Data members | `snake_case_` | `size_` |
| Constants (`constexpr`) | `kPascalCase` | `kBlockSize` |
| Macros | `PYST_UPPER_CASE` | `PYST_ASSERT` |
| Namespaces | `pyst::<module>`, internal parts in `detail` | `pyst::linalg::detail` |

## Python

- ruff (configuration in `pyproject.toml`), double quotes.
- Public functions carry type hints. Stubs (`.pyi`) for the extension are generated with nanobind's
  stub generator.
- Internal modules are named `_name`. The public names of a module are exactly its `__all__`.

## Comments

Two kinds of comments, with the same sections in both languages:

| Kind | C++ | Python | Content |
|---|---|---|---|
| Documentation | Doxygen `/** ... */` above the declaration | numpydoc docstring | what it does and its contract |
| Implementation | `//` | `#` | why it is done this way |

| numpydoc section | Doxygen |
|---|---|
| summary line | first sentence (`@brief` is implied) |
| Parameters | `@param`, `@tparam` |
| Returns | `@return` |
| Raises | `@throws` |
| Notes | `@note`, `@pre`, `@post` |
| References | `@see` or a citation in the text |

```cpp
/**
 * Solve the lower-triangular system L x = b in place.
 *
 * Uses column-oriented forward substitution; the backward error is bounded by
 * n * eps * |L| |x| (Higham, Accuracy and Stability of Numerical Algorithms, 2002, Thm. 8.5).
 *
 * @param l  Lower-triangular matrix, n x n, column-major.
 * @param b  Right-hand side; overwritten with the solution.
 * @pre      The diagonal of l has no zeros.
 */
```

### Write
- The reason for an algorithm, constant or branch. Let the code say what it does.
- Numerical grounds: the method, its source (author, title, year, equation or theorem), error
  bounds, the handling of ill-conditioned cases.
- Contracts: preconditions, invariants, complexity, thread safety when not obvious.
- The origin of every non-obvious constant, for example the script that generated a table of
  coefficients.

### Do not write
- History ("previously", "changed from"), dates, decision or review numbers.
- Comparisons with other libraries as justification ("same as ...").
- Commented-out code.
- TODO in library code (`cpp/`, `src/pystat`), where a missing part is an open item of the
  module's status file instead ([process](process.md) section 4). Elsewhere (tests, tools) the only
  allowed form is `TODO: <what and why>`, and all TODOs are resolved before the API freeze. `FIXME`, `XXX` and `HACK` are not allowed.

### Form
- `/* */` is used only for documentation comments (`/** */`).
- Full English sentences ending with a period.
- Clang's `-Wdocumentation` checks `@param` names against the declarations.

### Public docstrings
- Functions implemented in C++ get their numpydoc docstring from a raw string constant in a
  per-module `*_doc.hpp`, passed to the binding. Internal Doxygen comments are separate because the
  readers differ.
- While implementing, write the skeleton (summary, Parameters, Returns). Descriptions and examples
  are completed after the API freeze.

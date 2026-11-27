# Scope files

One file per module, `docs/scope/<module>.md`, written in step 1 of the layer cycle
([process](../process.md) section 3). After the owner's review the file is the module's fixed
scope; later additions happen only between layers.

## Format

```markdown
# <module> scope

One paragraph: what the module is for and where its boundary with neighbouring modules lies.

## Functions

| Name | Decision | Reason | Cost | Depends on | Frames |
|---|---|---|---|---|---|
| `solve(a, b)` | include | Solving linear systems underlies most numerical work | S | LU | no |
| `sqrtm(a)` | exclude | Rarely needed; costly to make accurate | M | Schur | no |

## Needed by upper layers
Features that higher layers will rely on, so that the module provides them from the start.

## Rows to review
The rows where a different judgement is plausible, with the argument for each side.
```

## Rules for the table

- **Decision** is `include` or `exclude`; there is no third category and nothing is planned after
  version 1.
- **Reason** gives the use or the mathematical role. "Another library has it" is never a reason
  (candidates may be found anywhere, but they are judged on their own merits).
- **Name** follows [conventions](../conventions.md): one feature, one name; computation is a
  function, not a method; standard mathematical abbreviations stay, everything else is spelled
  out; options instead of near-duplicate functions.
- **Cost** is S (days), M (about a week), L (more).
- **Frames** says whether the function accepts `Series` and `DataFrame` (only when the result
  carries the input's labels).

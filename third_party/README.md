# Third-party code

Code in this directory is not pystat's own. It is built with its own compiler flags and is exempt
from the project's formatting, comment and zero-warning rules. Each entry records where it came
from, its version and license, and any change made to it.

| Directory | Source | Version | License | Changes |
|---|---|---|---|---|
| `utf8proc/` | https://github.com/JuliaStrings/utf8proc (files `utf8proc.c`, `utf8proc.h`, `utf8proc_data.c`, `LICENSE.md`) | v2.12.0, archive SHA-256 `f564011d38b2888d583d510b08e69ffa15aa117155db1b9b49ef1dfe1fa25111` | MIT (Unicode data under the Unicode license; see `LICENSE.md`) | none |

Data files used by the library or its tools (models, reference datasets) are not stored here;
their sources are listed in `docs/decisions.md` and fetched by scripts.

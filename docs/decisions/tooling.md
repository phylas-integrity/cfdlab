# Tooling decisions

## 2026-11-16 Phase 0

### Verbatim files and the formatter

The Appendix A and C Python files were extracted byte for byte from KICKOFF_FULL.md, then passed
through `ruff format` (the PostToolUse hook would do the same on every edit). Formatting only
changes whitespace and line breaks. Lint-driven changes beyond formatting:

- `core/interfaces.py`: removed the unused `jax` and `jax.numpy` imports, completed every
  docstring as D1 requires, and made the typing changes in interfaces.md.
- `testing/tolerances.py`: added type annotations and one-line docstrings; split one long
  f-string; `np.polyfit` coefficients and the R^2 sums are converted with `float(...)`. No
  constant, comparison or formula changed (see tolerances.md).
- `testing/provenance.py`: added type annotations and docstrings; reads the registry as UTF-8.
- `scripts/gate.py`, `scripts/guard_tests.py`: unchanged apart from formatting; per-file
  ignores cover D1, E501, E741, PLW1510 and SIM102.

### Ruff

- `line-length = 120`, `target-version = "py312"`.
- Ignored globally: F722 (jaxtyping shape strings), UP040/UP046/UP047. The D1 interfaces use
  `TypeVar`/`Generic` and `TypeAlias`. PEP 695 `type` aliases create `TypeAliasType` objects that
  Equinox, jaxtyping and beartype do not handle uniformly.
- Per-file: scripts are CLI tools with module docstrings (D1); tests need no module or package
  docstrings (D100, D104); conftest fixtures need no docstrings (D103).

### Pyright

- `typeCheckingMode = "standard"`, strict on core, testing, linalg and time, as specified.
- Rule settings in the config do not override the strict list (measured: they had no effect).
  Strict files may relax exactly two rules with a file-level comment preceded by a `# why:` line:
  `reportUnknownMemberType` (several `jax.numpy` and `jax.checkpoint` signatures are partially
  Unknown in jax 0.12.0.1) and `reportMissingTypeStubs` (lineax ships no `py.typed`).
- `jaxtyping.PyTree` is deliberately opaque to static checkers. `cfdlab.core.interfaces` exports
  `PyTree = Any` under `TYPE_CHECKING` and the jaxtyping type at runtime.

### The jaxtyping/beartype import hook

The hook decorates every function in cfdlab during pytest, nested functions included. Three
consequences, each measured:

- `numpy.typing.ArrayLike` and `DTypeLike` are not reliably checkable (beartype rejected a plain
  float for `ArrayLike`). tolerances.py uses `DType = str | type | np.dtype`,
  `FloatSeq = Sequence[float] | NDArray`, and `Any` for raw arrays.
- Hypothesis' `DrawFn` is a non-runtime-checkable Protocol, so `@st.composite` functions in
  cfdlab cannot be decorated. strategies.py builds strategies with `st.tuples(...).map`.
- beartype spot-checks `list[...]` arguments by sampling with the global `random` module, which
  Hypothesis forbids inside strategies (HypothesisDeprecationWarning, an error under
  `filterwarnings = ["error"]`). `.map` callbacks therefore take `Any`.

### Versioning

hatch-vcs reads only `vX.Y.Z` tags (`tag_regex`, `git describe --match v[0-9]*`), with
`fallback_version = "0.0.0"`. Gate tags (`gate-NN`) are not versions.

### Subagents in Phase 0

`.claude/agents/*.md` load only at session start, so this initializer session could not call the
`verifier` agent type. The Phase 0 gate review used a fresh general-purpose agent given the
verbatim verifier.md instructions. It ran read-only plus Bash and never wrote the code it
judged. From Phase 1 on, the named agents are used.

## 2026-11-17 Phase 01: docs cross-reference ambiguity

With `cfdlab.grids.uniform` added to the API pages, `sphinx-build -W` failed with "more than one
target found for cross-reference 'shape': cfdlab.core.interfaces.AbstractGrid.shape,
cfdlab.grids.uniform.UniformGrid.shape" (7 times). Napoleon renders NumPy return types such as
"Array of shape ``(*pts, ndim)``" as Python cross-references word by word. docs/conf.py sets
`suppress_warnings = ["ref.python"]`, which suppresses only ambiguous or unresolved Python-domain
references. Every other Sphinx warning is still an error.

## 2026-11-17 Phase 01: ruff formats Markdown

ruff 0.17.5 formats Python code blocks inside Markdown files. Commit b5f54ae (the Phase 01
contract) failed `ruff format --check` until 50fb6fc reformatted it (whitespace only). Docs with
Python blocks must be run through `uv run ruff format` before committing.

### 2026-11-17: pytest import mode (Phase 01 step 0b)

Phase 01 `tests/verification/fd/test_orders.py` and Phase 02 `tests/verification/time/test_orders.py`
share a basename, which collides under the default prepend import mode (no `__init__.py` in
tests/). `[tool.pytest]` now has `--import-mode=importlib` in `addopts` and
`pythonpath = ["tests/harness"]`. importlib alone breaks `tests/harness/test_hooks.py` and
`test_init.py` (`ModuleNotFoundError: No module named '_bash'`); `pythonpath` restores it.

Counts, before (unchanged tree) and after (change committed, so test_init's fresh clone saw it):

| Command | Before | After |
|---|---|---|
| `uv run pytest -m "not slow and not gpu and not network and not openfoam" -q -p no:cacheprovider` | 145 passed, 146 deselected | 145 passed, 146 deselected |
| `uv run pytest -q -p no:cacheprovider tests/harness` (no marker filter, includes slow test_init) | 203 passed | 203 passed |
| `uv run pytest --collect-only -q -p no:cacheprovider tests` | 291 collected | 291 collected |
| `uv run pytest -q -p no:cacheprovider tests/unit/core/test_interfaces.py` (gate.py form) | 16 passed | 16 passed |

Probe: `tests/_probe_a/test_dup.py` and `tests/_probe_b/test_dup.py` (same basename) gave
"2 passed" with the change and a collection error ("import file mismatch") without it. Both
files were deleted and never committed. Basenames stay prefixed in Phase 01 for log clarity.

## 2026-11-30: documentation book on sphinx-book-theme

The docs site is laid out as a book in the style of Jupyter Book (J. Schoeberl, "Interactive Finite Elements").
docs/conf.py switches `html_theme` from pydata-sphinx-theme to sphinx-book-theme 1.1.3 (the Jupyter Book theme,
built on pydata-sphinx-theme 0.24.0) and adds sphinx-copybutton 0.5.2 and sphinx-design 0.8.0 to the `dev`
dependency group, which is the group the docs workflow installs with `uv sync --frozen`. The workflow is unchanged.

- Chapters are notebooks under `docs/book/<part>/NN_<slug>.ipynb`, executed in place with outputs saved;
  `nb_execution_mode` stays `"off"`, so the site never executes them.
- MathJax 3 is pinned to 3.2.2 through `mathjax_path`.
- Part numbers: each part index holds a `:numbered:` toctree, which Sphinx numbers from 1 within the part. An
  `env-get-updated` handler in docs/conf.py (priority 900, after the TocTreeCollector) prefixes the part number
  from `BOOK_PARTS`, so chapter 2 of part 3 reads 3.2. Sphinx resets the numbers every build, so the prefix is
  applied once per build.
- No new warning category is suppressed. `suppress_warnings` is still only `["ref.python"]` (above), and
  `sphinx-build -W --keep-going` passes.

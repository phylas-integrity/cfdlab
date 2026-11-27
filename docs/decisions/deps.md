# Dependency decisions

## 2026-11-16 Phase 0: toolchain and JAX stack pins

### uv

- Installed: `uv 0.13.8 (3d97a6aad 2026-11-12 x86_64-pc-windows-msvc)` at `%USERPROFILE%\.local\bin`.
- `[tool.uv] required-version = "==0.13.8"` in pyproject.toml.
- How it was updated: `uv self update` refused on both copies on PATH (0.6.11 standalone, 0.6.12
  from an anaconda env), and `winget upgrade astral-sh.uv` reported "No installed package found".
  The 0.6.11 binaries were renamed to `uv.old-0.6.11.exe` and friends (they were locked by
  running uvx processes), then the Astral standalone installer
  (`irm https://astral.sh/uv/install.ps1 | iex`) installed 0.13.8.
- Open issue: `C:\ProgramData\anaconda3\envs\main\Scripts\uv.exe` (0.6.12) is admin-owned and
  comes before `%USERPROFILE%\.local\bin` on PATH. Any shell that resolves `uv` to it fails the
  `required-version` check. It must be updated or removed with administrator rights (BLOCKERS.md).

### Python

- `.python-version` = 3.13 (CPython 3.13.1). `requires-python = ">=3.12"`.
- Why not `>=3.11` as in the Appendix A18 excerpt: the newest JAX (0.12.0.1) requires Python 3.12+.
  With 3.11 allowed, `uv lock` forked into jax 0.10.2 (3.11) and 0.12.0.1 (3.12+), so the JAX
  stack could not be pinned to one exact version.

### JAX stack (exact pins, resolved by `uv lock` on 2026-11-16)

| Package | Pin | Why |
| --- | --- | --- |
| jax, jaxlib | 0.12.0.1 | newest release; CPU wheels for Windows; `jax.export` window starts here |
| equinox | 0.13.8 | newest; `filter_checkpoint` present; `strict=True` is a legacy no-op (see interfaces.md) |
| lineax | 0.1.1 | newest; required by optimistix 0.1.0 |
| optimistix | 0.1.0 | see below |
| diffrax (extra `ode`) | 0.7.2 | newest; resolves with optimistix 0.1.0 |
| jaxtyping | 0.3.11 | newest; provides the pytest import hook used by `--jaxtyping-packages` |
| beartype (dev) | 0.23.1 | newest; runtime checker behind the jaxtyping hook |

Other dependencies are locked in `uv.lock` but not pinned in pyproject.toml.

### Optimistix and issue #221

Read on 2026-11-16 with `gh issue view 221 -R patrick-kidger/optimistix` and `gh release list`:

- Releases: v0.1.0 (2026-02-16, latest), v0.0.11 (2025-10-17). No release after 0.1.0.
- #221 "Number of steps increased in diffrax using optimistix 0.1.0 compared to 0.0.11": a stiff
  Robertson problem with `diffrax.Kvaerno5` took 845 steps on 0.1.0 versus 238 on 0.0.11. Root
  cause (jpbrodrick89, agreed by the maintainer): with non-Cauchy (Hairer-Wanner) termination the
  0.1.0 `cond_fun` always stops after two iterations and reports success or divergence, so
  `max_steps` has no effect and the step controller shrinks dt. Fixed in PRs on main; the issue
  closed on 2026-05-13. A comment from 2026-10-26 confirms that no release contains the fix.
- Scope: non-Cauchy termination, used by diffrax's `VeryChord` root finder inside implicit ODE
  solvers. Measured on the pinned version: `inspect.signature(optx.Newton.__init__)` shows
  `cauchy_termination: bool = True`, so default Newton solves take the Cauchy path.
- Decision: pin optimistix 0.1.0. Pinning 0.0.11 would hold back lineax and diffrax, and the
  regression does not touch the Cauchy path cfdlab uses for Newton and JFNK.
- Obligations: the Phase 02 contract must construct Newton/Chord solvers with
  `cauchy_termination=True` and its JFNK test (P02-C10) must log Newton iteration counts.
  Any diffrax implicit solver (optional extra) must be treated as affected until a release that
  contains the #221 fix is pinned in a dedicated upgrade commit.

### jq and CRLF (why the hooks strip CR)

- jq 1.8.2 was installed with `winget install jqlang.jq`
  (`%LOCALAPPDATA%\Microsoft\WinGet\Packages\jqlang.jq_Microsoft.Winget.Source_8wekyb3d8bbwe`).
- Measured: native Windows jq ends every output line with CRLF
  (`jq -r '.tool_input.file_path, .stop_hook_active' | od -c` printed `x . p y \r \n t r u e \r \n`).
  `jq -b` prints LF only.
- Correction, measured later the same day: Git for Windows bash (GNU bash 5.2.37, msys) already
  drops a trailing CR in command substitution (`x=$(printf 'true\r\n'); [ "$x" = true ]` holds,
  with `igncr` off). So the original A12/A13 hooks, which read jq through `$(...)`, would not
  have failed open under Git Bash. They would under a POSIX bash that calls a Windows `jq.exe`
  (WSL, some Cygwin setups), which is the case the A12/A13/A13b hooks now guard with
  `tr -d '\r'`. On this machine a mutant hook without CR stripping still passes the CRLF-shim
  tests; those cases discriminate only under Linux or WSL bash (CI).
- The human-owned decision (KICKOFF_FULL.md A13c) to use `tr -d '\r'` instead of `-b` stands:
  it works with every jq build and platform.

## 2026-11-19 Phase 06: exponax 0.2.1 in the dev group

Contract docs/design/phase-06.md section 13 (Q1 accepted in review 1). Measured in this worktree.

- Change: `"exponax==0.2.1"` appended to `[dependency-groups] dev` in pyproject.toml, then `uv lock`
  and `uv sync --frozen`. Pin `==0.2.1`.
- Licence: MIT, read from `.venv/Lib/site-packages/exponax-0.2.1.dist-info/licenses/LICENSE.txt`
  ("MIT License", "Copyright (c) 2024 Felix Koehler").
- Role: in-process test oracle for P06-C06 only. It is imported by
  tests/validation/spectral/test_exponax_oracle.py and never by `src/cfdlab`. It is not a GPL code,
  so it is not a `gpl_oracles` subprocess oracle and needs no NOTICE code entry; NOTICE cites it as
  APEBench (Koehler, Niedermayr, Westermann and Thuerey 2024, doi:10.48550/arXiv.2411.00180).
- Lock impact: `uv lock` resolved 142 packages (unchanged count). `git diff uv.lock` shows exactly two
  added lines, both in the `cfdlab` package entry: `{ name = "exponax" }` in its `dev`
  dependency-group list and `{ name = "exponax", specifier = "==0.2.1" }` in
  `[package.metadata.requires-dev]`. No version of any package changes; exponax 0.2.1 and its
  dependencies were already locked through the `oracle` extra.
- Sync impact: `uv export --frozen --no-hashes --group dev` lists 123 packages before and 131 after.
  `uv sync --frozen` installed the 8 added packages: exponax 0.2.1, matplotlib 3.11.2,
  contourpy 1.4.0, cycler 0.12.1, fonttools 4.68.0, kiwisolver 1.5.1, pillow 13.0.0, pyparsing 3.3.3.
- Pinned stack unchanged: jax 0.12.0.1, equinox 0.13.8, jaxtyping 0.3.11 (printed after the sync).

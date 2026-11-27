# Interface decisions

## 2026-11-16 Phase 0

### No postponed annotations in core/interfaces.py

- Hypothesis H2: with `from __future__ import annotations`, Equinox sees `"eqx.AbstractVar[int]"` as
  a string. It recognizes only strings starting with `"AbstractVar["`, so the attribute becomes an
  ordinary field.
- Measurement with D1 as written: `dataclasses.fields(AbstractGrid)` returned
  `['ndim', 'shape', 'halo']`, and a subclass implementing only the methods was "abstract" only
  because `__init__` required three positional arguments.
- Fix: interfaces.py does not use postponed annotations. Forward references to `AbstractModel` and
  `Case` in `SolverEntry` are quoted. After the fix `dataclasses.fields(AbstractGrid) == []` and
  the subclass raises `Can't instantiate abstract class ... with abstract attributes {'halo',
  'shape', 'ndim'}`. Regression test: `tests/unit/core/test_interfaces.py::test_abstract_vars_are_not_fields`.
- Rule for later phases: never put `from __future__ import annotations` in a module that declares
  `AbstractVar` or `AbstractClassVar`.

### AbstractClassVar import pattern

`eqx.AbstractClassVar[...]` is not recognized by pyright as a ClassVar (pyright#4965), so every
concrete `ClassVar` implementation was flagged as an incompatible override. interfaces.py uses
the pattern documented by Equinox: `from typing import ClassVar as AbstractClassVar` under
`TYPE_CHECKING`, `from equinox import AbstractClassVar` at runtime.

### Equinox strict=True

`class X(eqx.Module, strict=True)` is accepted by Equinox 0.13.8 but does nothing: the metaclass
deletes the argument. Measured: subclassing a concrete class, overriding a concrete method, and an
abstract class without the `Abstract` prefix were all accepted. cfdlab does not pass
`strict=True`. The abstract/final rule is enforced by `tests/unit/core/test_class_hierarchy.py`,
whose detectors are themselves tested on a synthetic violating hierarchy.

### Time arguments are ScalarLike

`integrate` passes the Python float `dt` to `stepper.step`, and the jaxtyping hook checks it at
runtime, so `Scalar` (an Array) rejected it. Every time argument (`t`, `t0`, `dt`) in the
interfaces is `jaxtyping.ScalarLike`. Return values such as `max_stable_dt` stay `Scalar`.

### Fixture models

`cfdlab.testing.fixtures` holds toy models (`LinearDecay`, `CubicDecay`, `Identity`), an RK4
stepper and observables. They are not solvers and are not registered. The hierarchy test exempts
`cfdlab.testing` from rule (c), "registered exactly once", but still requires their invariants
to exist in CATALOG.

### IC-1: AbstractOperator.order and stencil_width are AbstractVar

`AbstractOperator.order` and `stencil_width` changed from `AbstractClassVar[int | None]` to
`AbstractVar[int | None]` (Phase 01 contract section 13, approved by the verifier). Reason: the
`Derivative` operator wraps an injected stencil, so its order is an instance property; a class
variable would force one class per (scheme, order) pair or an `order = None` that hides the design
order. Implementation rule (measured, contract section 2): declare a static field of exactly
`int | None`, with `init=False` and a default when the class fixes the order. A `ClassVar`
implementation is rejected by pyright and is not allowed. A plain class attribute still satisfies
the AbstractVar at runtime (the `Triple` operator in `test_linearize_is_jacobian`). No
`AbstractOperator` subclass existed before this change. Tests: `test_abstract_vars_are_not_fields`
(strengthened), `test_operator_order_field`, `test_operator_missing_order_raises`. The remaining
`AbstractClassVar` declarations and the `TYPE_CHECKING` import pattern are unchanged.

## 2026-11-19 Shape of `cfdlab.registry.entries.ALL` across Phases 03, 05 and 06 (conductor ruling)

The first commit that registers a row (Phase 03 step 9 or Phase 05 step 10, whichever lands first) converts
`ALL = ()` into a multi-line tuple literal of per-family splats or entries, for example
`ALL: tuple[SolverEntry, ...] = (\n    *FV1D_ROWS,\n)`. Every later phase appends exactly one line per commit (a splat
or a single entry) and adds its import at the sorted position (ruff I is enabled); no commit edits or reorders an
existing line, and the conductor merges concurrent branches serially, running the fast tier after each merge. Each
family's registry tests count only their own family's rows (for example `family="fv"`), never `len(ALL)`, so a
later phase's rows cannot turn an earlier phase's tests red. Source: Phase 06 contract review 2, Phase 05 contract
section 14.

## 2026-11-19 Phase 05: IC-1 and IC-2 (approved with the contract)

Approved with docs/design/phase-05.md revision 8 (CONTRACT-OK, section 13). Recorded by build step 0; the code
change to `src/cfdlab/core/interfaces.py` and its tests are build step 1 (conductor).

### IC-1: AbstractEnergyBudget, AbstractGalilean, EnergyBudget

Additive in `core/interfaces.py`: the final record `EnergyBudget(terms: dict[str, Scalar], scale: Scalar)` (signed
contributions to `dE/dt` and the summed term magnitudes of `<dE/ds, F>`, the round-off scale of the identity) and
two abstract mixins, `AbstractEnergyBudget` (`kinetic_energy(s)`, `energy_budget(s, t, params)`) and
`AbstractGalilean` (`boost(s, velocity)`, `galilean_lengths()`, `None` on wall axes, see invariants.md). Reason: the
CATALOG checks in `cfdlab.testing` and the models in `cfdlab.incompressible` both need the types, and nothing
outside `cfdlab.testing` may import it. Rejected: duck typing (no abstract/final enforcement, silent attribute
errors), new `AbstractModel` methods (forces every model to implement them), a `Case` field (the energy is a
property of the model, not of a run). Migration: no existing class changes; `__all__` gains three names;
tests/unit/core/test_interfaces.py adds the two mixins to `ABSTRACT` and a construction test for `EnergyBudget`;
the hierarchy test is unchanged (mixins are abstract, final models implement them).

### IC-2: SolverEntry.refine

A trailing, defaulted field `refine: Callable[[int], "Case"] | None = None` of the frozen `SolverEntry` dataclass:
`refine(k)` is level `k` of a refinement family (spacing `h_0 / 2^k`, the same physical problem and final time, a
time step stable under the check's boost). Reason: `galilean` converges at design order for non-spectral schemes
(Appendix C7), which needs several resolutions, while CATALOG checks receive one `Case`. The default keeps every
existing construction valid (Phase 03 rows written without it included). Migration: the field and a unit test in
tests/unit/core/test_interfaces.py (`refine` defaults to None, a callable round-trips); only rows claiming
`galilean` set it.

## 2026-11-23 Phase 04: IC-1 (harness), `run_case` and `_record` compiled once per model structure

Owner: Phase 04 build step H (docs/design/phase-04.md section 14.1). `run_case(case, *, state0=None, dt=None,
n_steps=None)` keeps its signature and semantics; its body calls `_run_compiled = eqx.filter_jit(_run_body)` with
`(model, stepper, state0, params, dt, n_steps)`, where `_run_body` is the former `integrate(..., n_snapshots=1,
recorder=SnapshotRecorder((), every=n_steps), checkpoint_inner=False)`. The model, stepper, initial state and
parameters are pytree arguments (array leaves traced, static fields hashed); `dt` and `n_steps` are Python scalars
(static). `_record` (positivity, entropy) calls `_record_compiled = eqx.filter_jit(_record_body)` with the probe set
as a further pytree argument. Reason: `integrate` outside `jit` recompiled every run, so a check with re-runs
(translation 2, rotation_reflection `1 + |actions|`) paid one compile per run, and the Phase 04 rows could not meet
the 10 s per-case runtime ruling (invariants.md, 2026-11-23). Now equal-structure calls (a fresh `smoke_case()`, or
a new initial state of the same shape, dtype and weak type) reuse one program. Limits: a new initial state with a
different weak type (for example a strong `jnp.mean` of a weakly typed state) retraces once; `dt_independence`
still compiles once per `dt` level; `energy_budget` and `galilean` keep their own jitted rollouts. A model whose
step needs concrete values of its own array fields (Python control flow on them) cannot run under `run_case` any
more; none of the registered rows does. Rejected: caching compiled programs by key in a module dict (duplicates
`eqx.filter_jit`'s cache and its hashing rules), and fewer smoke steps alone (section 15: program size, not step
count, sets the compile cost). Migration evidence (step H commit): every record of the callers of `run_case`,
`_record` and `CATALOG` (17 files, fast and slow parts) compared before and after, bitwise or within the record's
own round-off bound; unit tests in tests/unit/testing/test_invariants.py (compiled `run_case` equals uncompiled
`integrate` at round-off; one trace for equal-structure cases of `run_case` and of `_record`).

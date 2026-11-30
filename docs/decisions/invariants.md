# Invariants catalog decisions

## 2026-11-16 Phase 0

`cfdlab.testing.invariants.CATALOG` holds all twelve names from KICKOFF Appendix C7.

Implemented in Phase 0, because they need only the core interfaces:

| Name | Check |
| --- | --- |
| conservation | `conserved_totals` drift over `case.n_steps` via `assert_roundoff(scale=max abs total, n_ops=n_steps * ops_per_step)`. A model claiming conservation with an empty total raises ValueError. |
| steady_state | the smoke case state after `n_steps` equals the initial state to round-off |
| translation | `roll(step(s)) == step(roll(s))` for a one-cell periodic shift along axis 0, to round-off |
| dt_independence | Richardson differences of runs at dt, dt/2, ..., dt/16 converge at the stepper order (`assert_convergence_order`, 4 levels) |

Deferred: these raise NotImplementedError naming the phase that supplies the operators they need.
A solver claiming one fails its generated invariant test until that phase implements it:
free_stream and rotation_reflection (Phase 01 grids), positivity and entropy (Phase 03),
galilean, similarity, energy_budget and limits (Phase 05).

Each implemented check is tested on fixture models in both directions: it passes where the
invariant holds (`Identity`; RK4 on `LinearDecay`) and fails where it does not (decay is not
steady; a spatially varying decay rate breaks translation; forward Euler declared as order 4
fails dt_independence).

Finding (hypothesis H3, confirmed): RK4 on `CubicDecay` from dt = 0.1 is pre-asymptotic. Local
slopes of the Richardson differences were 5.89, 2.53, 3.65, 3.86, 3.94, and the error against the
exact solution showed the same pattern (5.61, 2.66, 3.67, 3.87, 3.94, 3.99). A first version of
the test passed on a fitted order of 3.87 from those non-asymptotic levels, a pass for the wrong
reason. The test now uses `LinearDecay`. In the logged run the fit uses 3 levels (observed 4.033, local
4.044 and 4.022). The finest difference, 1.71e-11, is still a clean ratio-16 level, but it falls
below the plateau floor 1.50e-10 and is dropped and logged. The floor uses
`n_ops_hint = n_steps * 16 * ops_per_step` for the finest run, which is conservative and discards
real asymptotic data near round-off. It is not changed in Phase 0: the floor policy belongs to
tolerances.py.

## 2026-11-16 Phase 0 gate review: generated invariant tests

The verifier found that the registry-generated `test_invariant` of Appendix C7 was missing.
`tests/invariants/test_generated_invariants.py` now parametrizes over
`invariant_cases(registry.ALL + fixtures.HARNESS_ENTRIES)`. `HARNESS_ENTRIES` holds the
`Identity` fixture (conservation, steady_state, translation), so the parameter set is never empty.
pyproject sets `empty_parameter_set_mark = "fail_at_collect"`, which turns any empty parametrize
into a collection error instead of a skip.

## 2026-11-17 Phase 01 step 14: Operator identities in tests/invariants/test_mimetic.py

`.claude/rules/tests.md` says invariant tests parametrize over `registry.select(...)`. The file
`tests/invariants/test_mimetic.py` (criterion P01-C08) is a scoped exception: it tests discrete
operator identities of `cfdlab.fd.mac` (div curl = 0, curl grad = 0, div grad = Laplacian,
Laplacian symmetric negative semi-definite with a constant null space). These involve no
`SolverEntry` and are not CATALOG invariants, so the tests parametrize over grid configurations
(2D shape (8, 6) and 3D shape (6, 5, 4), periodic and wall variants, unequal spacings) instead.
The exception applies to that one file only. Every other test in tests/invariants keeps
parametrizing over `registry.select(...)` or `invariant_cases(...)`.

Scales (summed term magnitudes, not the near-zero result): div curl and curl grad use
`4 max|f| / (h_0 h_1)` with `n_ops = 8`; div grad versus the Laplacian uses `sum_d 4 max|p| / h_d^2`;
the spectrum uses `max|lambda|` with `n_ops = n_unknowns`.

## 2026-11-18 Phase 01 step 22: free_stream implemented, rotation_reflection re-deferred

`CATALOG["free_stream"]` is implemented (uniform-state preservation, motivated by the discrete
geometric conservation law but not a test of it, see the "what free_stream actually checks" entry
below; Thomas and Lombard
1979, doi:10.2514/3.61273; Visbal and Gaitonde 2002, doi:10.1006/jcph.2002.7089). It replaces
each leaf of `case.state0` by its per-component mean, raises `ValueError` for a zero state, runs the
case and asserts the defect is at round-off with label `f"{key}:free_stream"`. Fixtures
`StretchedAdvection` (in `HARNESS_ENTRIES`, generated id `toy.stretched_advection-free_stream`) and
`NonUniformSource` (not in `HARNESS_ENTRIES`, failing case only) were added.

Removed test case: `test_deferred_invariants_raise[free_stream]` (8 cases to 7), because
`free_stream` leaves the deferred set. This change is made in this commit (branch
`wt/s22-freestream`, step 22). It is compensated by `test_free_stream_passes_stretched_advection`,
`test_free_stream_detects_nonuniform_source`, `test_free_stream_zero_state_raises` and
`test_deferred_invariant_phases`, which pins the exact deferred set and phase per name so a later
shrink of the list fails a named test.

`rotation_reflection` is re-deferred to Phase 04. A generic check must know how a symmetry acts on
the state (vector components that flip or permute, how parameters such as a wind transform, whether
the BCs are symmetric); neither `SolverMetadata` nor `Case` carries that action, and the first
consumer is P04-C04. The Phase 04 architect should propose a defaulted trailing field
`Case.symmetries`; designing it now without a consumer would be speculative.

## 2026-11-18 Review fix: what free_stream actually checks

`CATALOG["free_stream"]` checks that the semi-discrete operator preserves a uniform state. It is
not the discrete geometric conservation law proper (metric identities, P04-C03 / P7F-C06): the
paired-antisymmetric stencil of `StretchedAdvection` gives `D(const) = 0` bitwise for any Jacobian
(measured defect 0.0), so that fixture passes independently of the metric. A metric-dependent
negative control, `InconsistentMetricAdvection` (`u_t = -(1/J) d(J u)/dxi` with an inconsistent `J`,
not in `HARNESS_ENTRIES`), fails `free_stream` with `ToleranceError`.

State convention tightened: leaves must be `Field` objects, arrays with `ndim <= 1`, or arrays with
an explicit trailing component axis (`ndim >= 3`). A bare 2D array is ambiguous and raises
`ValueError` (previously its last axis was silently treated as components).

## 2026-11-18 Phase 02 stepper properties

Phase 02 ships time steppers and solvers, not models, so it adds no CATALOG name and no deferred
name becomes implemented. `registry.ALL == ()`: there is no `SolverEntry` in Phase 02, because a
registry row is a model plus discretization with a smoke case, and registering toy models would add
rule (c) rows with no physics. The first rows come with Phase 03 (FV schemes using SSPRK3).
`HARNESS_ENTRIES` is unchanged, so `tests/invariants/test_generated_invariants.py` keeps 4 cases
and needs no edit.

Properties claimed in docstrings (properties, not CATALOG names), each gated directly by a P02
criterion:

- SSP total-variation diminishing under the forward-Euler CFL (SSPRK2, SSPRK3).
- Symplecticity and time reversibility (VelocityVerlet).
- A- and L-stability (BackwardEuler, BDF2, SDIRK2, SDIRK3, implicit parts of the IMEX methods).
- A-stability without L-stability (CrankNicolson).
- Asymptotic preservation (IMEXARS222).
- Symmetry and positive semi-definiteness (PoissonProblem, the RB-SGS preconditioner, symmetric
  multigrid cycles).

Scoped exceptions to the `registry.select(...)` parametrize rule of `.claude/rules/tests.md`, same
precedent and rationale as `tests/invariants/test_mimetic.py` (entry of 2026-11-17 above):

- `tests/invariants/test_ssp.py` (P02-C03) tests stepper properties and parametrizes over stepper
  and step-size configurations.
- `tests/invariants/test_symplectic.py` (P02-C06) tests stepper properties and parametrizes over
  stepper and step-size configurations.

Neither involves a `SolverEntry`, and with `registry.ALL == ()` there is nothing to select. Each
exception applies to its one file only. Every other test in `tests/invariants` keeps
parametrizing over `registry.select(...)` or `invariant_cases(...)`. The exception for
`tests/ad/test_implicit_solves.py` is recorded in docs/decisions/solvers.md.

## 2026-11-19 Phase 05 step 0: operator properties, re-deferrals, Phase 05 scope of the new checks

Recorded by Phase 05 build step 0 (docs/design/phase-05.md revision 8, CONTRACT-OK, sections 6.1, 9 and 15).

### Phase 05 operator properties (scoped exceptions)

Same precedent and rationale as `tests/invariants/test_mimetic.py` (entry of 2026-11-17) and the Phase 02
stepper files (entry of 2026-11-18). Two Phase 05 files hold tests that do not parametrize over
`registry.select(...)`:

- `tests/invariants/test_energy_budget.py` (P05-C04) also holds operator identities parametrized over grid
  configurations: `test_skew_identity_incompressible` (periodic 16 x 16 and 64 x 64, `<u, C_skew(u)>_W = 0` for a
  non-solenoidal `u`, with the divergence form as negative control) and `test_inviscid_energy_incompressible`
  (the semi-discrete energy identity with `nu = 0` on the MAC and vorticity smoke cases).
- `tests/ad/test_incompressible_ad.py` parametrizes the fractional-step steppers (`ChorinProjection`,
  `IncrementalPressureCorrection`) and `PISO` over the stepper configurations of contract section 8, in addition
  to the registry entries.

Each exception applies to the named functions of these two files only. Every other test in `tests/invariants`
and `tests/ad` keeps parametrizing over `registry.select(...)` or `invariant_cases(...)`.

Properties claimed in docstrings and gated directly (not CATALOG names): projection idempotent, orthogonal,
self-adjoint and gauge invariant in the `prod h` face inner product (P05-C01); Rhie-Chow null space is the
constants and the SIMPLE fixed point does not depend on the relaxation factors (P05-C05); IBM adjointness, kernel
moments, force and torque conservation and translation invariance (P05-C13).

### Re-deferral of similarity and limits (contract Q4)

`similarity` is re-deferred from Phase 05 to Phase 13 (no criterion of any phase consumes it) and `limits` from
Phase 05 to Phase 10 (its first consumer is P10-C03, "laminar limit reproduces Poiseuille"). Phase 05 implements
`energy_budget` and `galilean` only. The pinned values of
`tests/unit/testing/test_invariants.py::DEFERRED_PHASES` and `IMPLEMENTED` change in the commit of build step 19
(the conductor merges that edit with Phase 03's edit of the same sets), compensated by new pass and fail tests of
the two implemented checks on the fixtures `RotatingHarmonic`, `LeakyEnergy` and `ViscousBurgers1D` (the Phase 01
step 22 precedent). This entry records the decision only; no test or CATALOG code changes in step 0.

### energy_budget raises on wall axes in Phase 05

`CATALOG["energy_budget"]` raises `ValueError` if any grid axis of the model is not periodic. A wall budget needs a
`boundary_work` term with an independent boundary-flux formula, which Phase 05 does not provide. The check is
applied to fully periodic models only (the MAC and vorticity rows); a later phase that adds a boundary-work term
lifts the restriction with its own entry here.

### galilean_lengths returns None on wall axes

`AbstractGalilean.galilean_lengths()` (IC-1) returns one entry per grid axis: the period length on a periodic axis
and `None` on a wall axis, where no uniform boost is a symmetry of the boundary conditions. `CATALOG["galilean"]`
raises `ValueError` if every entry is `None`, and boosts along the first periodic axis only.

## 2026-11-19 Phase 03 positivity and entropy

Contract: docs/design/phase-03.md section 7. `CATALOG["positivity"]` and `CATALOG["entropy"]` are implemented
in Phase 03 (build step 13) and leave the deferred set. `CATALOG` keeps its twelve names. The checks find the
quantities through two runtime-checkable Protocols in `cfdlab.testing.invariants`, not through a core interface
change: `PositivityModel.positive_parts(s)` and `EntropyModel.total_entropy(s)`, `EntropyModel.entropy_scale(s)`.

| Name | Check |
| --- | --- |
| positivity | `ValueError` unless the model is a `PositivityModel` with `npos > 0`. Runs the case recording `min` over cells and parts of `positive_parts` at every step (`every = 1`, `n_snapshots = case.n_steps`); every recorded minimum and the initial one must be finite and `> 0` through `assert_positive` (proposal T1, contract section 14), `scale = max abs positive_parts(state0)`, label `f"{key}:positivity"`. |
| entropy | `ValueError` unless the model is an `EntropyModel`. Runs the case recording `total_entropy` `S` and `entropy_scale` `A` at every step and asserts, for every step `k`, `assert_roundoff(max(S_{k+1} - S_k, 0), scale = A_k + A_{k+1}, n_ops = ops_per_step)`. On a periodic domain the total entropy of an entropy-satisfying scheme cannot increase (Tadmor 1987, doi:10.1090/S0025-5718-1987-0890255-3; Osher 1984, doi:10.1137/0721016, for E-schemes). |

Prototype (contract section 12 finding 8) on the smoke data: largest per-step change -3.0e-5 (Burgers Rusanov
PC, entropy scale 0.132) and -3.3e-4 (Euler Rusanov PC, scale 0.609), against tolerances of about 8e-11. WENO-Z
with Rusanov or HLL on Euler showed +5.1e-7 on other smooth data, so no WENO or MUSCL row claims `entropy`.

Removed test cases: `test_deferred_invariants_raise[positivity]` and `test_deferred_invariants_raise[entropy]`
(7 cases to 5; the parametrization is computed from the deferred set). They are compensated by:

- `test_positivity_passes_local_fv_model` (a test-local first-order Euler model over `FiniteVolume1D`);
- `test_positivity_detects_negative_part` (a local test model whose part crosses zero);
- `test_positivity_requires_protocol`;
- `test_entropy_passes_local_fv_model` (a test-local first-order Burgers model);
- `test_entropy_detects_increase` (a local model whose entropy grows);
- `test_entropy_requires_protocol`;
- the updated `test_deferred_invariant_phases`, which pins the deferred set to `rotation_reflection: 04`,
  `galilean`, `similarity`, `energy_budget`, `limits: 05`.

The test-local models live in tests/unit/testing/test_invariants.py and are outside hierarchy rule (c), as the
Phase 02 local test models were. The change is made by build step 13 only, as the Phase 01 `free_stream`
precedent did.

## 2026-11-19 Phase 03 scoped exceptions

Scoped exception to the `registry.select(...)` parametrize rule of `.claude/rules/tests.md`, same precedent and
rationale as `tests/invariants/test_mimetic.py` (2026-11-17) and `tests/invariants/test_ssp.py` (2026-11-18):

- `tests/invariants/test_tvd.py` (P03-C03) tests limiter and scheme properties (Sweby region of each limiter,
  `slope(a, b) = phi(b/a) a`, total variation of the MUSCL plus SSPRK3 update on linear advection) and
  parametrizes over the limiter classes and CFL numbers. No `SolverEntry` is involved: the property belongs to the
  limiter, and the scheme under test is built in the file from `LinearAdvection(a = 1)`, `MUSCL(limiter)` and
  `Rusanov` (contract section 10, P03-C03).

The exception applies to that one file only. Every other Phase 03 test in tests/invariants
(`test_conservation.py`, `test_positivity.py`, `test_generated_invariants.py`) parametrizes over
`registry.select(...)` or `invariant_cases(...)`.

## 2026-11-19 Phase 06 spectral properties

CATALOG is unchanged by Phase 06 and no deferred name becomes implemented (contract
docs/design/phase-06.md section 7). Claims of the five `family="spectral"` rows: `conservation`
(`spectral.burgers1d`, `spectral.ks1d`, `spectral.ins3d.rotational`), `dt_independence`
(`spectral.ins2d.vorticity`), `steady_state` (`spectral.ins2d.kolmogorov`). Not claimed, with reason:
`translation` and `free_stream` (states are `rfftn` coefficient arrays, so `jnp.roll` and component
means are not physical shifts or uniform states); `positivity` and `entropy` (no such structure);
`energy_budget`, `galilean`, `similarity`, `limits` (deferred to Phase 05 operators).

Properties claimed in docstrings (properties, not CATALOG names), each gated directly by a P06
criterion: Galerkin conservation of energy and enstrophy (2D, two_thirds rule) and of energy and
helicity (3D rotational form); exactness of the 3/2 and 2/3 dealiased products; GLL quadrature
exactness to degree `2p - 1`; symmetry and positive definiteness of the Dirichlet-reduced
`SEMPoisson.operator`.

Scoped exception to the `registry.select(...)` parametrize rule of `.claude/rules/tests.md`, same
precedent as `tests/invariants/test_ssp.py` (entry of 2026-11-18 above):

- `tests/invariants/test_spectral_invariants.py` (P06-C04) tests semi-discrete and fully discrete
  quadratic invariants of the 2D and 3D models on configurations that differ from the smoke cases
  (inviscid, broadband data, SSPRK3 levels), so it parametrizes over configurations. It builds
  models only from `registry.select(family="spectral", equations=...)` factories.

The exception applies to that file only. Every other test in `tests/invariants` keeps parametrizing
over `registry.select(...)` or `invariant_cases(...)`.

## 2026-11-23 Runtime budget of tests/invariants/test_generated_invariants.py (conductor ruling, all later phases)

The generated-invariants file is parametrized from the registry, so it grows with every phase's rows and cannot hold
a fixed per-file limit (50.79 s idle at 7e10203 with the Phase 03, 05 and 06 rows). From Phase 07 on it is exempt from
the 60 s per-file rule. Instead: every generated case stays at or below 10 s, and each phase's new rows may add at
most 15 s to the file, both measured on an idle machine (no other agent running) against a baseline run in the same
session. A phase that exceeds either bound stops and amends its smoke cases (fewer cells or steps, same claims) with
verifier review. All other test files keep the 60 s per-file rule.

## 2026-11-23 Phase 07 DG claims

CATALOG is unchanged by Phase 07 and no deferred name becomes implemented (contract
docs/design/phase-07.md sections 4 and 14). FEM problems are steady solvers without a time-dependent
model and get no registry row. Claims of the five `family="dg"` rows (7 generated cases):

- `dg1d.advection.upwind.p3.ssprk3`: `conservation`, `entropy`;
- `dg1d.advection.central.p3.ssprk3`: `conservation`;
- `dg1d.burgers.rusanov.tvb.p2.ssprk3`: `conservation`;
- `dg1d.euler.hllc.tvb.p2.ssprk3`: `conservation`;
- `dg2d.advection.upwind.p2.ssprk3`: `conservation`, `entropy`.

Not claimed, with reason: `energy_budget`, because its closure test expects order `min(q, 2) = 2` while
the SSPRK3 stage error dominates the trapezoid error at any practical `dt` (measured closure order
2.994 for the upwind row, which fails the check). The extended set (`translation`, `free_stream` and
`dt_independence` on the 1D rows, measured passing: dt_independence fits 2.998 upwind, 2.941 central)
costs 26.5 s under load and is not claimed.

Contract measurements (prototype, loaded machine, order of magnitude only): conserved totals nonzero
(0.5, 0.5, 1.0, Euler `(1.0, 0.5, 2.63)`, 0.5); conservation drifts 5.6e-16, 7.8e-16, 1.6e-15,
4.4e-16, 2.2e-16 against tolerances 6.1e-11, 6.1e-11, 8.2e-11, 2.7e-11, 3.4e-10; entropy defects 0.0
(tolerances 3.0e-12 and 2.2e-11). Per-case runtime 1.08, 1.27, 0.57, 1.01, 1.89, 0.51, 0.69 s, total
7.02 s for 7 cases (largest 1.89 s).

Runtime rule (entry "2026-11-23 Runtime budget" above): step 25 measures the file idle, on main
(baseline) and on its branch in the same session, with
`uv run pytest tests/invariants/test_generated_invariants.py -q --durations=0`. If a case exceeds 10 s
or the difference exceeds 15 s, the step stops before committing and the conductor amends the smoke
cases (fewer cells or steps, same claims) with verifier review.

## 2026-11-23 Phase 04 step 0: free_stream correction and Visbal-Gaitonde DOI

Correction to the 2026-11-18 entries "Phase 01 step 22" and "Review fix: what free_stream actually checks"
(contract docs/design/phase-04.md section 12 P04-C03 and open question Q7):

- Free-stream preservation of a tensor-product finite-volume update is structural: every face flux of a uniform
  state is the same `f(u)` (and the viscous flux of a uniform state is exactly zero), so the telescoping
  difference vanishes whatever the cell widths. P04-C03 confirms that the implementation keeps this property
  (reconstruction, boundary rules and primitive maps included) on strongly stretched grids, to round-off. It does
  not test the metric geometric conservation law of curvilinear or moving meshes (face normals and areas, Thomas
  and Lombard 1979, doi:10.2514/3.61273); that belongs to P7F-C06, not to P04-C03. The phrase "P04-C03 / P7F-C06"
  of the earlier entries is corrected accordingly.
- The Visbal and Gaitonde 2002 DOI of the 2026-11-18 entry, doi:10.1006/jcph.2002.7089, resolves to Wan, Patnaik
  and Wei 2002 (a different paper). The correct DOI is doi:10.1006/jcph.2002.7117 ("On the Use of Higher-Order
  Finite-Difference Schemes on Curvilinear and Deforming Meshes", Visbal and Gaitonde; doi.org 302 and Crossref
  title checked on 2026-11-23). The `_free_stream` docstring in src/cfdlab/testing/invariants.py is corrected in
  the same commit; the earlier entry is kept unchanged as the record.

## 2026-11-23 Phase 04 rotation_reflection

Contract: docs/design/phase-04.md section 10. `CATALOG["rotation_reflection"]` is implemented in Phase 04 (build
step 13) and leaves the deferred set. `CATALOG` keeps its twelve names; the deferred set becomes `similarity: 13`,
`limits: 10`.

The symmetry action is found through a runtime-checkable Protocol `SymmetricModel` in `cfdlab.testing.invariants`
(method `symmetry_actions()`, returning `(name, g)` pairs), not through the defaulted field `Case.symmetries`
suggested by the 2026-11-18 entry: the symmetry group and its action on the state depend on the model's grid,
boundary condition and state layout, which the model owns, so every case of a model would otherwise repeat it and
a case builder could declare an action the model does not commute with (contract section 17). No change to
src/cfdlab/core/interfaces.py; the Phase 03 `PositivityModel` precedent.

| Name | Check |
| --- | --- |
| rotation_reflection | `ValueError` unless `case.model` is a `SymmetricModel` with at least one action. `s1 = run_case(case)`; for every `(name, g)`: `ValueError` if `max abs(g(s0) - s0) <= roundoff_atol(n_ops, max abs s0)` (the action does not move the initial state, so the check would prove nothing; the `free_stream` zero-state precedent), else `assert_array_roundoff(run_case(case, state0 = g(s0)), g(s1), n_ops = case.n_steps x ops_per_step, label = f"{key}:rotation_reflection:{name}")` per leaf (scale `max abs g(s1)`). Models whose parameters transform under the symmetry (a body force, a wind) return only the actions under which the parameters are invariant. |

Removed test case: `test_deferred_invariants_raise[rotation_reflection]` (3 cases to 2; the parametrization is
computed from the deferred set). It is compensated by four appended tests in tests/unit/testing/test_invariants.py
with test-local models (outside hierarchy rule (c), the Phase 03 precedent):

- `test_rotation_reflection_passes_local_model` (isotropic periodic diffusion `u_t = Laplacian u` on a 12 x 12
  grid, one component, the four actions of the square without sign flips);
- `test_rotation_reflection_detects_asymmetric_model` (first-order upwind advection with wind `(1, 0)` declaring
  `rotate01`: `ToleranceError`);
- `test_rotation_reflection_requires_protocol`;
- `test_rotation_reflection_vacuous_action_raises` (an initial state invariant under the action);
- the updated pinned sets `IMPLEMENTED` and `DEFERRED_PHASES` of that file, changed in the same commit.

The change is made by build step 13 only.

## 2026-11-24 Phase 09 particle claims

CATALOG is unchanged by Phase 09; no deferred name is claimed and no new Protocol is needed (contract
docs/design/phase-09.md section 7). Claims of the ten particle rows (section 4), one generated `conservation` case
each:

- `sph.deltawcsph.wendland2.kdk`, `sph.wcsph.av.wendland2.kdk`, `sph.tvf.wendland2.kdk`,
  `sph.isph.wendland2.projection`: `conservation`;
- `vortex.blobs.gaussian.rk4`, `vortex.pse.gaussian.rk4`, `vortex.vic.m4.rk4`: `conservation`;
- `dem.linear.kdk`, `dem.hertz_mindlin.kdk`: `conservation`;
- `cfd_dem.unresolved.stokes.peskin4`: `conservation`.

Not claimed, with reason (section 7): `translation`, `free_stream`, `rotation_reflection` (the CATALOG checks roll
or average array axes, which are slot indices, not space, for particle states); `steady_state` (no row has an exact
steady state); `dt_independence` (runtime budget, five runs per case; the time orders are gated directly by P09-C07
and C09); `energy_budget` (the KDK modified energy is not the discrete `E` of the CATALOG closure); `galilean`
(minimum-image periodic SPH is Galilean invariant, but `boost` would need a refinement family and the SPH rows have
no design order); `positivity`, `entropy`, `similarity`, `limits` (no such structure or deferred).

Properties claimed in docstrings and gated directly (not CATALOG names, section 7): kernel normalization, support,
symmetry, lattice consistency (C01); neighbour-list equality with brute force and overflow detection (C02); linear
and angular momentum of central pairwise forces under KDK (C03); exact discrete ISPH projection (C04); circulation
and linear impulse under RK4, uniform pair translation, Kirchhoff rotation, core-spreading and PSE moment
identities (C06); Hertz exponent and the self-similarity of Tsuji damping (C07, C08); Coulomb cap and angular
momentum about the contact point (C09); exact exchange, volume consistency and continuity of the coupled CFD-DEM
step (C10).

Scoped exceptions to the `registry.select(...)` parametrize rule of `.claude/rules/tests.md` (contract sections 8
and 15; Phase 02 and Phase 03 precedents, entries of 2026-11-18 and 2026-11-19 above):

- `tests/invariants/test_dem.py` (P09-C08): the contact-law tests `test_restitution_linear_order`,
  `test_tsuji_restitution_velocity_independent`, `test_frictionless_energy_bounded` and `test_coulomb_limit` test
  contact laws, not rows. `test_momentum_roundoff[entry]` parametrizes over `registry.select(family="dem")` (keys
  starting `dem.`).
- `tests/invariants/test_cfd_dem.py` (P09-C10): the operator identities (configurations, not rows) on configuration
  `C` (8^3 periodic `StaggeredGrid` on the unit cube, 40 spheres `d = 0.08`, kernels `Peskin4` and `Roma3`).
  `test_coupled_momentum[entry]` parametrizes over `registry.select(family="cfd_dem")` (keys starting `cfd_dem.`).
- `tests/invariants/test_conservation.py` SPH functions (P09-C03): `test_sph_angular_momentum_droplet[model]`
  (`WCSPH` alpha 0.1; `DeltaWCSPH` alpha 0.1, delta 0.1) and `test_sph_angular_momentum_negative_control` run on
  `droplet_state(16, omega=2)` (no walls, not periodic), and `test_sph_hydrostatic_pressure_order` runs on
  `hydrostatic_tank_state(nx)` (`nx = 10, 20` fast, `nx = 40` slow); these are configurations, not smoke cases.
  `test_sph_linear_momentum_periodic[entry]` selects `SPH = tuple(e for e in registry.select(family="sph") if
  e.metadata.key.startswith("sph."))` (key-scoped). The appended functions all contain `sph` in their names and no
  existing line of the file changes.

The exceptions apply to those files and functions only. Every other Phase 09 test in tests/invariants parametrizes
over `registry.select(...)` or `invariant_cases(...)`.

Runtime budget (contract section 14; entry "2026-11-23 Runtime budget" above): each generated case at most 10 s
including compile, and the ten rows add at most 15 s to tests/invariants/test_generated_invariants.py, both measured
on an idle machine against a same-session baseline. Every case runs through the compiled runner of Phase 04 IC-1.
Build step B (before the first row lands) measures throwaway versions of the ten smoke programs in `.scratch/` (not
committed); each family's row step re-measures its own cases and the cumulative delta, and a case above 10 s or a
cumulative delta above 15 s stops the step before committing.

Pre-registered fallback (section 14, extended to the TVF and ISPH rows by conductor ruling OQ1, section 17.1),
applied in this order, each only as far as needed, with a verifier-reviewed amendment:

1. Halve the smoke length (SPH 100 to 50 steps, TVF 20 to 10, ISPH 10 to 5, blobs 20 to 10, DEM 100 to 50, CFD-DEM
   10 to 5) with the same claims.
2. Drop the generated `conservation` claim of rows whose conservation is also gated by a direct test of this phase,
   in this order: `vortex.vic.m4.rk4` (P09-C06 `test_circulation_and_impulse`), `sph.wcsph.av.wendland2.kdk`
   (P09-C03), `dem.linear.kdk` (P09-C08), `vortex.pse.gaussian.rk4` (P09-C06),
   `cfd_dem.unresolved.stokes.peskin4` (P09-C10 `test_coupled_momentum`), `sph.isph.wendland2.projection` (P09-C04
   `test_projection_idempotent_and_conservative`), `sph.tvf.wendland2.kdk` (tests/unit/sph/test_tvf.py momentum
   test and P09-C04 `test_tvf_taylor_green_decay_order`, which also asserts the momentum).
3. Rows that keep their generated claims in every case: `sph.deltawcsph.wendland2.kdk`, `vortex.blobs.gaussian.rk4`,
   `dem.hertz_mindlin.kdk`.

A row without a CATALOG claim keeps `invariants = frozenset()`, stays registered (AD tests and smoke case), and the
direct gate test still covers its conservation; no assertion changes.

## 2026-11-24 Phase 08 lattice Boltzmann claims

Contract: docs/design/phase-08.md sections 4, 4.1, 7 and 14 (build step 0). CATALOG is unchanged by Phase 08 and no
deferred name is claimed (section 7). The models satisfy the runtime-checkable `SymmetricModel` protocol
structurally (no import of `cfdlab.testing`).

Claims of the nine `family="lbm"` rows (27 generated cases, section 4): `conservation`, `translation` and
`rotation_reflection` on every row:

- `lbm.d2q9.bgk` (`BGK(tau = 0.8)`);
- `lbm.d2q9.trt` (`TRT(tau = 0.8, magic = 3/16)`);
- `lbm.d2q9.mrt` (`MRT(tau = 0.8)`);
- `lbm.d2q9.kbc` (`KBC(tau = 0.8)`);
- `lbm.d3q19.bgk` (`BGK(0.8)`);
- `lbm.d3q19.trt` (`TRT(0.8, 3/16)`);
- `lbm.d3q27.bgk` (`BGK(0.8)`);
- `lbm.d3q27.trt` (`TRT(0.8, 3/16)`);
- `lbm.d3q27.kbc` (`KBC(0.8)`).

Not claimed, with reason (section 7):

- `galilean`: the CATALOG check boosts by one period per final time (`U = L / T`, order of 1 in lattice units),
  far outside the low-Mach range, and expects convergence in `h`; the lattice Galilean defect is a velocity
  scaling (`O(u^3)`), gated by P08-C06 with its own test (scoped exception, below).
- `free_stream`: the per-population mean of a non-uniform equilibrium state is not an equilibrium (the equilibrium
  is quadratic in `u`), so the collision moves it; the check would fail for a correct scheme.
- `dt_independence`: the lattice time step is fixed to 1 (the stepper raises for other `dt`).
- `steady_state`: the smoke data are not a steady state (one smoke case per row).
- `positivity`, `entropy`: no LB scheme here guarantees positive populations or a discrete H-theorem per step
  (KBC's `gamma` is the quadratic estimate of the entropy maximiser, not a guarantee); P08-C07 measures the minimum
  population as a diagnostic only.
- `energy_budget`, `similarity`, `limits`: no such structure, or deferred.

Properties claimed in docstrings and gated directly (not CATALOG names, section 7): weights sum to 1 and isotropy
to fourth order in exact arithmetic, fifth-order odd moments vanish, sixth-order isotropy fails (P08-C01);
equilibrium moments of order 0, 1 and 2 exact and the third moment equal to the isotropic part without `rho u u u`
(P08-C01); node-wise mass and momentum conservation of every collision and momentum change `F` with Guo forcing
(P08-C02, C05); streaming and streaming with bounce-back are permutations (P08-C02); viscosity `c_s^2 (tau - 1/2)`
and sound speed `1/sqrt(3)` in the limit `k -> 0` at order 2 (P08-C03); TRT `Lambda = 3/16` bounce-back Poiseuille
exactness and the derived slip law (P08-C04); Zou-He moment imposition (P08-C05); `O(u^3)` Galilean defect for BGK
and KBC (P08-C06); KBC stability margin over BGK (P08-C07).

### Phase 08 scoped exceptions

Scoped exceptions to the `registry.select(...)` parametrize rule of `.claude/rules/tests.md` (section 7), same
precedent as `tests/invariants/test_mimetic.py`, `test_ssp.py` and `test_spectral_invariants.py`:

- `tests/invariants/test_conservation.py`, the `*_lbm_*` functions of P08-C02: the node-wise collision tests and
  the streaming permutation tests parametrize over (lattice, collision) configurations built from
  `registry.select(family="lbm")` factories and over boundary configurations; the CATALOG part parametrizes over
  `registry.select(family="lbm")` by key.
- `tests/invariants/test_galilean.py`, the `*_lbm_*` functions of P08-C06: a velocity-scaling Galilean test, not
  `CATALOG["galilean"]`, parametrized over `registry.select(family="lbm")` restricted by key to the BGK and KBC
  rows, plus a TRT negative control.

Each exception applies to the named functions only. Every other test in `tests/invariants` keeps parametrizing over
`registry.select(...)` or `invariant_cases(...)`.

### Phase 08 generated-invariants budget

Runtime rule (entry "2026-11-23 Runtime budget" above, section 4.1): every generated case at most 10 s including
compile, and the nine rows add at most 15 s to tests/invariants/test_generated_invariants.py, both measured idle
against a same-session baseline. Marking generated cases `slow` is not allowed (Phase 04 ruling).

Contract prototype (section 4.1; prototype row classes run through `CATALOG[inv](entry, entry.smoke_case())` in one
process in registry order; machine loaded by other agents, 27 Python processes), per-case seconds, compile
included:

| Row | conservation | translation | rotation_reflection |
| --- | --- | --- | --- |
| d2q9.bgk | 4.01 (includes the first JAX compile of the process) | 0.11 | 0.96 |
| d2q9.trt | 0.96 | 0.007 | 0.08 |
| d2q9.mrt | 0.62 | 0.007 | 0.03 |
| d2q9.kbc | 0.84 | 0.03 | 0.04 |
| d3q19.bgk | 2.58 | 0.12 | 0.84 |
| d3q19.trt | 0.97 | 0.02 | 0.07 |
| d3q27.bgk | 1.77 | 0.12 | 0.81 |
| d3q27.trt | 1.27 | 0.01 | 0.06 |
| d3q27.kbc | 1.17 | 0.01 | 0.08 |

Sum 17.6 s for 27 cases, largest 4.01 s. The 17.6 s includes the process's first JAX compile, which the generated
file has already paid when the LBM rows run (they are last in `ALL`), so the idle increment is expected near or
below 15 s but is not proven by these loaded figures (section 4.1). Step B (before step 8, idle machine scheduled by
the conductor) times every claimed check cold in a fresh process and in pytest order after the baseline file run in
the same session; acceptance: every case at most 10 s and the sum over the 27 new cases at most 15 s.

Remedy if step B fails (pre-registered, the 2026-11-23 ruling's remedy: fewer cells or steps, same claims; section
4.1): every row keeps its three claims and its smoke case shrinks to grid `8 x 8` (2D) or `4^3` (3D) and
`n_steps = 1`; the smoke state formula is unchanged, so the totals stay nonzero (mass 64 in both, momenta of order
`0.05 x` mass) and every symmetry action still moves the state. Contract measurement (one session, heavily loaded
machine; the ratios are the evidence): sum over 27 cases 41.06 s (current: `16 x 16`, `6^3`, 8 steps), 35.02 s
(`16 x 16`, `6^3`, 1 step), 28.65 s (remedy, ratio 0.70), expected near `0.70 x 17.6 = 12.3 s` scaled to the first
measurement. If step B fails, step B re-measures the remedy idle; if it passes, step 8 registers the remedy smoke
cases, the generated-case and AD numbers of sections 4.1 and 6 are re-measured at step 8 with the same `h0`, start
condition and assertions (the AD objective then uses `n_snapshots = 1`), and the conductor records the amendment
with verifier review before step 8 commits.

Proposed exception, not a ruling (section 4.1; applies only if the remedy also fails idle, and needs conductor and
verifier approval): keep the generated claims for a prefix of the following order (cheapest compile first, one row
of each collision family before the 3D duplicates) while the cumulative idle sum stays at most 15 s, with the remedy
smoke cases. Loaded cost of the 3 cases of each row, current smoke (s), cumulative in brackets: 1 `lbm.d2q9.mrt`
0.66 (0.66); 2 `lbm.d2q9.kbc` 0.91 (1.57); 3 `lbm.d2q9.trt` 1.05 (2.62); 4 `lbm.d2q9.bgk` 5.08, first compile
(7.70); 5 `lbm.d3q27.kbc` 1.26 (8.96); 6 `lbm.d3q19.trt` 1.06 (10.02); 7 `lbm.d3q27.trt` 1.34 (11.36); 8
`lbm.d3q19.bgk` 3.54 (14.90); 9 `lbm.d3q27.bgk` 2.70 (17.60). Under that exception a dropped claim never removes a
gate case: P08-C02 (tests/invariants/test_conservation.py `-k lbm`) runs `CATALOG["conservation"]` on every
`family = "lbm"` row selected by key (not by claimed invariant), and tests/unit/lbm/test_models.py runs
`CATALOG["translation"]` and `CATALOG["rotation_reflection"]` on all nine rows by key whatever step B decides. The
metadata of a row lists only the claims it keeps, its docstring names the dropped claims and the test that checks
them, and the approval is recorded as a Phase 08 amendment before step 8 commits.

## 2026-11-28 Phase 10 step 0: limits implemented in Phase 10

Contract: docs/design/phase-10.md revision 2, sections 7.1 and 7.2 (build step 0 records the decision; step L
records the code). This entry records the decision only; no test or CATALOG code changes in step 0.

- `limits` (re-deferred from Phase 05 to Phase 10 by the 2026-11-19 entry "Re-deferral of similarity and limits";
  first consumer P10-C03) is implemented in `cfdlab.testing.invariants` through the runtime-checkable Protocol
  `LimitModel` (method `limits() -> tuple[LimitSpec, ...]`) and the frozen dataclass `LimitSpec` (`name`, `state0`,
  `reduced`, `project`, `n_ops`), the Phase 03 `PositivityModel` precedent; no core interface change.
- `CATALOG["limits"](entry, case)` raises `ValueError` unless `case.model` is a `LimitModel` with at least one spec.
  For each spec: `a = project(run_case(case, state0 = spec.state0))`, `b = run_case(spec.reduced, state0 =
  project(spec.state0))` with the full case's `dt` and `n_steps`, then `assert_array_roundoff(a, b, n_ops =
  case.n_steps * spec.n_ops)` leafwise (scale `max |b|` inside the helper), label `f"{key}:limits:{name}"`. `n_ops`
  of a channel spec counts the implicit solve, `n_newton * (ops_residual + M^3)` per step, `M = (1 + nvar) m` the
  unknowns of the dense LU, `n_newton = 8`; LES specs use `ops_per_step()` of the base model.
- Specs: SA channel `nu_tilde = 0` and SST channel `k = 0` with the smoke `omega` (reduced `LaminarChannel1D` on the
  same grid, `project(s) = ChannelState(s.U, q[:0])`); Smagorinsky and WALE rows `C_s = 0`, `C_w = 0` in
  `params["coeffs"]` (reduced the base `RotationalNS3D` row's model on the same grid, `project = identity`).
  `KEpsilon` claims no `limits` (no laminar fixed point); the dynamic row claims none (no coefficient parameter).
- Removed test case `test_deferred_invariants_raise[limits]`, compensated in tests/unit/testing/test_invariants.py
  (step L) by `test_limits_passes_local_model`, `test_limits_detects_mismatch`, `test_limits_requires_protocol` and
  the updated pinned sets `IMPLEMENTED` (gains `limits`) and `DEFERRED_PHASES = {"similarity": "13"}`, in the same
  commit.
- Claims of the new rows (section 7.2): positivity (decay, SA, SST), dt_independence (decay), steady_state
  (laminar), limits (SA, SST, Smagorinsky, WALE), conservation (LES). Not claimed, with the contract's reasons:
  translation, rotation_reflection, free_stream, galilean, energy_budget, entropy, similarity (deferred to 13).

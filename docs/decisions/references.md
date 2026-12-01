# Reference and band decisions

Bands, band formulas and validation rulings for criteria that compare against registry values or use proposed
bands. Numbers that depend on later runs (the per-point bands of P05-C07 and the bands of P05-C12) are recorded
here by the conductor as decision D2; this file never changes a registry value or status (the
provenance-auditor owns `src/cfdlab/references/registry.toml`).

## 2026-11-19 Phase 05 step 0

Recorded by Phase 05 build step 0 from docs/design/phase-05.md revision 8 (CONTRACT-OK), sections 10, 14 and 15.
Conductor rulings Q1, Q2, Q3 and Q6 of contract review 1, and the later review rulings quoted below, are recorded
here as decided; nothing in this entry is a numerical band computed from a run.

### P05-C11: critical Rayleigh number band and sign bands

- Band: `assert_within_band(Ra_h, ref = Ra_ref, band = 0.01 Ra_ref, band_kind = "proposed")`. The 1 percent is
  the criterion text of P05-C11. Free-free: `Ra_ref = 27 pi^4 / 4` and `k = pi / sqrt 2` are derived by the test
  in SymPy (gates.md rule 1); rigid-rigid: `Ra_ref` and `k` from `chandrasekhar1961_ra_c.rigid_rigid` and
  `.rigid_rigid_k` (rule 2; cross-check Reid and Harris 1958, doi:10.1063/1.1705871).
- Sign bands of the secant bracket: `assert_within_band(sign(sigma(0.99 Ra_ref)), ref = -1, band = 0, ...)` and
  `assert_within_band(sign(sigma(1.01 Ra_ref)), ref = +1, band = 0, ...)`, `band_kind = "proposed"`. A sign is
  exact, so the band is zero.

### P05-C02: PISO dt agreement (Q3 condition)

`PISO_DT_AGREEMENT = 0.10`. Ruling Q3 accepts PISO as first order in time on the condition that `test_tg_piso`
runs `dt = h/32` beside `dt = h/16` at every gated level (n = 16, 32, 64) and asserts
`assert_within_band(e(h/32) / e(h/16), ref = 1, band = PISO_DT_AGREEMENT, band_kind = "proposed")`. Prototype
ratios 0.946, 1.052, 1.078 (inside) and 1.105 at n = 128 (outside, so n = 128 is not a gated level). If the JAX
build gives a ratio above 1.10 at n = 64, the conductor records an amendment with the measurement; the band is
not widened.

### P05-C07: V&V20 band formula (Q6), Ghia-side u_ref, Botella-Peyret route, D2 freeze

Per point `i` of Ghia, Ghia and Shin 1982 (doi:10.1016/0021-9991(82)90058-4), `assert_within_band(value, ref =
ref_i, band = b_i, band_kind = "proposed")` with the V&V20-style band (ASME V&V 20-2009, validation uncertainty
without input uncertainty)

`b_i = sqrt(u_num,i^2 + u_ref,i^2)`.

- `u_num,i` (cfdlab side): grid convergence index of the cfdlab value at n = 128 from n = 32, 64, 128 (Roache
  1994, doi:10.1115/1.2910291): `F_s = 1.25`, `u_num = F_s |f_64 - f_128| / (2^p - 1)` with `p` the observed
  order of the three levels clipped to `[1, 2]`.
- `u_ref,i` (Ghia side only, conductor ruling of review 2; revision 2's reuse of cfdlab runs at Ghia's spacing
  double-counted cfdlab's own error and is withdrawn): `u_ref,i = sqrt((0.5 x 10^(-q_i))^2 + d_ind,i^2)`, `q_i`
  the number of decimals Ghia print for that entry (recorded by the auditor in the CSV header), and
  `d_ind,i = |Ghia_i - BP_i|` with `BP` the audited Re 1000 solution of Botella and Peyret 1998
  (doi:10.1016/S0045-7930(98)00002-4) read through `reference("botella_peyret1998.re1000_u")` and `.re1000_v` at
  the points both tabulate; at Ghia points without a Botella-Peyret value, `d_ind` is the maximum over the common
  points. Re 100 has no independent key, so `d_ind = 0` there.
- `botella_peyret1998` is a new rule-2 key (sub-keys `re1000_u`, `re1000_v`); step P adds its seed-test entries to
  `ADDED_KEYS` in tests/harness/test_provenance.py. It is not in P05-C07's `reference_keys`: if it stays
  UNVERIFIED, `u_ref` is the half-digit term only and P05-C07 is not blocked by it.
- D2 freeze (conductor ruling, review 3): the formula above is frozen; D2 uses the inputs that are VERIFIED when
  step 30 starts. A later verification of `botella_peyret1998` changes D2 only through an amendment with verifier
  review. The test reads the key inside `try ... except UnverifiedReference` and records the branch
  (`u_ref=half_digit` or `u_ref=half_digit+botella`) in every assertion label and band record.
- If Re 1000 fails while `botella_peyret1998` is UNVERIFIED, the conductor reports the failure and the branch to
  the human (BLOCKERS entry); `gate.py --block --kind reference` is refused for it and it is not routed to the
  debugger. A Re 100 failure, or a Re 1000 failure on the Botella-Peyret branch, is an ordinary failing criterion.

The per-point numbers are D2, recorded below by the conductor after S2 and step P, before step 30 runs.

### P05-C12: conductor ruling on the configuration (Q1)

Ruling of review 1, under the human's ambiguity authority: P05-C12 follows the named source, Ouertatani, Ben
Cheikh, Ben Beya and Lili 2008 (doi:10.1016/j.crme.2008.02.004), a square Rayleigh-Benard enclosure: bottom wall
hot, top wall cold, side walls adiabatic, no-slip everywhere, `Pr = 0.71`. The criterion's "differentially heated"
is read as "hot and cold walls". Discretization: `BoussinesqMAC`, `gravity_axis = 1`, `T = 1` at `y = 0`, `T = 0`
at `y = 1`, no-slip order 2, SSPRK3 from `T0 = 1 - y + 0.01 cos(pi x) sin(pi y)` (perturbation
`0.01 cos(pi x) sin(pi y)`), `u = 0`. Final resolution n = 128 for Ra 1e4 and 1e5; levels n = 32, 64, 128.

### P05-C12: V&V20 band formula, Table 2 order clip and non-monotone fallback, VERIFIED-only rule

`b = sqrt(u_num^2 + u_ref^2)` with `band_kind = "proposed"`:

- `u_num`: the GCI of cfdlab at n = 32, 64, 128 (`F_s = 1.25`, order clipped to `[1, 2]`), as in P05-C07.
- `u_ref`: from the paper's own grid study, read only through `reference()` from the audited sub-keys
  `ouertatani2008_nu.table2_ra1e5_n32`, `_n64`, `_n128`, `_n256` (Table 2, Nu_H at Ra 1e5):
  `u_ref = |Nu_256 - Nu_128| / (2^p - 1)` with `p = log2(|Nu_128 - Nu_64| / |Nu_256 - Nu_128|)` clipped to
  `[1, 2]`. Non-monotone fallback: if `Nu_64 - Nu_128` and `Nu_128 - Nu_256` have opposite signs, or
  `|Nu_256 - Nu_128| >= |Nu_128 - Nu_64|`, then `u_ref = |Nu_128 - Nu_256|` (the `p = 1` value, the more
  conservative choice); the branch is logged in the label. At Ra 1e4 (no grid study in the paper) `u_ref` is
  applied as a relative uncertainty, in quadrature with half a unit of the 4th printed decimal of Table 5.
- D2 for P05-C12 uses only VERIFIED sub-keys. If any of `ouertatani2008_nu.ra1e4`, `.ra1e5` or the four Table 2
  sub-keys stays UNVERIFIED, P05-C12 is blocked with kind `reference` (gates.md rule 2) and D2 is not computed for
  it.

### P05-C12: roll thresholds PSI_C and U75

`assert_within_band(psi_c, ref = PSI_C[Ra], band = 0.5 |PSI_C[Ra]|, band_kind = "proposed")` and the same for
`u(0.5, 0.75)` with `U75[Ra]`, where `psi_c = psi(0.5, 0.5) = sum_{j < n/2} u(0.5, y_j) h`:

| Ra | `PSI_C` | `U75` |
| --- | --- | --- |
| 1e4 | -6.94 | 20.2 |
| 1e5 | -25.98 | 67.7 |

These are the n = 64 prototype values (contract section 10, P05-C12): the band requires the right sign (the
clockwise roll selected by the `cos(pi x)` perturbation) and at least half the magnitude. A counter-clockwise
roll fails it, as intended. The `sin(pi x)` start at Ra 1e4 is the negative control (`psi_c = 0` lies outside).

### P05-C12: symmetric control under MirrorSymmetric

Revision 4's `1e-6` bands on the symmetric two-roll state are withdrawn (review 4). Revision 5: the control
`test_roll_pattern_symmetric_control` (Ra 1e4, n = 32, `sin(pi x)` start, 12000 SSPRK3 steps, `dt = 2.7509e-4`)
imposes mirror symmetry about `x = 0.5` after every step through a test-local stepper wrapper
`MirrorSymmetric(inner)` (`u` odd on the `face0` index, `v` and `T` even on the cell index), chosen over a
half-domain solve because it needs no new boundary rule. Review 5 ruling: `psi_c` and `u(0.5, 0.75)` read only the
centre face line, which the odd projection zeroes for any state, so they are not asserted under the wrapper
(revision 5's round-off assertions on them are withdrawn). Revision 6: the assertions that depend on the run are

- (a) steady residual under the wrapper, `assert_roundoff(max(res - 0.5 STEADY_TOL_NU, 0), ...)` with the P05-C07
  scale and `n_ops`;
- (b) the inner step preserves the symmetry by itself: from a symmetric input, the mirror defect of the inner
  step's output `max(max |u_i + u_{n-i}|, max |v_i - v_{n-1-i}|)` at round-off with `scale = max |u^{n+1}| +
  dt max |Ra Pr T^n|` and `n_ops = 3 (40 + 4 ceil(log2 N_cells) + 8) = 264`;
- (c) the temperature mirror defect `max |T_i - T_{n-1-i}|` at round-off with `scale = max |T^{n+1}|`, same
  `n_ops`.

Revision 7: `test_symmetric_control_rejected_by_band` (the two-roll Nusselt number of the wrapped run is rejected
by the one-roll band of `test_nusselt_matches_reference[1e4]`, `pytest.raises(ToleranceError)`) reads
`ouertatani2008_nu.ra1e4` and D2, so it belongs to the reference group of P05-C12 and is blocked with kind
`reference` while that sub-key is UNVERIFIED.

### P05-C07 and P05-C12: steady margin set by S2, and the S2 failure rule

- `STEADY_TOL = 1.0e-8` (P05-C07, `res = max over unknown faces |explicit_rhs(s)|`) and `STEADY_TOL_NU = 1.0e-7`
  (P05-C12, `res = max(max |T_t|, max |u_t| / (1 + max |u|))`) never change. Margin rule (review 2): spike S2 fixes
  the step count of every gated level so that the measured residual is at most `0.5 STEADY_TOL` (`0.5
  STEADY_TOL_NU`); the tests run exactly those counts and assert the residual against the tolerance.
- S2 failure rule (pre-registered): if at any gated level the residual does not reach the 0.5 margin or the run
  exceeds its budget (P05-C07: Re 100 up to `T = 40`, Re 1000 up to `T = 250`; P05-C12: about 3.5 minutes per Ra at
  n = 128), the conductor writes an amendment with the S2 measurement, reviewed by the verifier, choosing (1) more
  steps at the same `dt`, up to twice the budget, or, if that is not enough, (2) the fallback steady solve:
  `NewtonSolver(rtol = 0, atol = 0.1 STEADY_TOL, max_steps = 20, linear_solver = GMRES(rtol = 0, atol = 0.01
  STEADY_TOL, restart = 50), adjoint_solver = GMRES(rtol = 0, atol = 0.01 STEADY_TOL, restart = 50), throw = True)`
  from the time-marched state on the Galerkin residual `R(psi) = C^T W explicit_rhs(C psi)` in the streamfunction
  basis (`psi` at interior nodes, `u = fd.mac.mac_curl_potential(psi)`; for P05-C12 the cell temperatures are
  appended unchanged). The same residual assertion follows.

### P05-C08: DFG 2D-1 force model by the pre-registered spike S1 (Q2)

Ruling of review 1: revision 1's extrapolation ruling is replaced by the pre-registered spike S1 (contract section
10, P05-C08): options (a3), (a5) multi-direct forcing (Luo et al. 2007, doi:10.1103/PhysRevE.76.066709), (b)
implicit Lagrangian force solve (Taira and Colonius 2007, doi:10.1016/j.jcp.2007.03.005), (c) Brinkman
penalization, at `D/h = 10, 20, 40`, with the selection rule stated there. The gate compares only the finest
computed `c_D` and `c_L` with the registry interval of `schafer_turek1996_2d1` (Schafer and Turek 1996,
doi:10.1007/978-3-322-89849-4_39); no Richardson-extrapolated value is ever compared. If no option satisfies the
rule, P05-C08 (and P05-C09) is blocked with kind `other`.

### P05-C05: negative-control bands

`test_no_checkerboard[variant]` negative control (`rhie_chow=False` test-local flux): the checkerboard amplitude
stays at the initial `0.1`, asserted with `assert_within_band(amplitude, ref = 0.1, band = 0.05, band_kind =
"proposed")` (at least half the initial amplitude survives; measured 0.1000). The same band applies to the PISO
negative control of `test_no_checkerboard_piso` (linear interpolation of `d grad_c p`; measured 0.1000).

### Registration rule for AD modes

A registry row declares an AD mode in its metadata only after a clean measurement of that mode's checks (contract
section 8): until step 29 the four Phase 05 rows declare `ad_modes = {"none"}`; step 29 upgrades one row per commit
(29a MAC, 29b vorticity, 29c collocated, 29d Boussinesq) to `{"jvp", "vjp_unrolled", "vjp_checkpointed"}`
together with that row's passing tests in tests/ad/test_incompressible_ad.py. A later failure of a registered mode
is a bug for the debugger, not a withdrawal of the claim.

### Registry delivery rule and append-only multi-writer files

- Delivery rule (review 4): each final model step (7, 9, 10, 13) delivers its `SolverEntry` row in the same commit
  as the model, claiming only checks already implemented in CATALOG and `ad_modes = {"none"}`; step 21 adds
  `energy_budget` and `galilean` after step 19 implements them; step 29 upgrades the AD modes (above). No commit
  adds an unregistered final `AbstractModel` or claims a `_deferred` CATALOG entry.
- Identity rule (review 6): for each row `entry.metadata is ModelClass.metadata` (the factory passes the class
  attribute itself); steps 21 and 29 change claims only through the `ClassVar`. Enforced by
  `tests/unit/registry/test_incompressible_rows.py::test_row_metadata_is_class_metadata`.
- Append-only (review 5 and review 7): `src/cfdlab/registry/entries.py` (one line appended to `ALL` by each of
  steps 7, 9, 10, 13) and `tests/unit/registry/test_incompressible_rows.py` (created by step 10 with its case; one
  case appended by each of steps 7, 9, 13). No step edits or reorders an existing line or case; the conductor
  merges the wave's branches serially, keeps every appended line and runs the fast tier after each merge.

## D2 (recorded 2026-11-23 by the conductor, after spike S2 and step P)

P05-C12 (all six `ouertatani2008_nu` leaves VERIFIED, step P merge 3b716e8). Formula of contract section 10 P05-C12,
inputs from spike S2 (cfdlab Nu_H at n = 32, 64, 128) and Table 2 read through the audited sub-keys:

| Ra | cfdlab Nu_H (32 / 64 / 128) | u_num (GCI, F_s 1.25, p) | u_ref | band b | reference | measured n = 128 diff |
| --- | --- | --- | --- | --- | --- | --- |
| 1e4 | 2.16973 / 2.16100 / 2.15881 | 9.167e-4 (p 1.995) | 1.212e-4 (relative 5.115e-5 of the Ra 1e5 study, in quadrature with half a unit of the 4th decimal) | 9.247e-4 | 2.1581 | 7.1e-4 |
| 1e5 | 3.93348 / 3.91640 / 3.91199 | 1.919e-3 (p 1.953) | 2.000e-4 (Table 2 differences -2.5e-3, -6.0e-4: monotone, p = log2(4.17) clipped to 2, scaled branch) | 1.929e-3 | 3.9103 | 1.69e-3 |

These bands are frozen for step 33; the test computes them from the same inputs and asserts the frozen values match.
P05-C07: not computed. `ghia1982` is UNVERIFIED, so P05-C07 is blocked with kind reference (BLOCKERS.md); D2 for it is
computed when the key is verified, from the S2 cavity runs recorded in phase05-contract-amendments item 21.

## D2 (history)

Recorded by the conductor after spike S2 and step P, before steps 30 and 33 (contract section 14, row D2).

## P04-C10 reference: the benchmark's own reference solution (human decision, 2026-11-23)

Ruling (human): `tgv_compressible_reference` is the reference the benchmark definition itself names. HiOCFD problem
C3.5 (case_c3.5.pdf, sha256 8497332831fef0ab04d9e394d114a97e2db4ceccc1c998cbc46cd677fde9909e) defines the Mach 0.10
compressible variant (section 3: "The Mach number used is small enough that the solutions obtained for the velocity
and pressure fields are indeed very close to those obtained assuming an incompressible flow: M0 = V0/c0 = 0.10") and
section 9 "Reference data" states: "The results will be compared to a reference incompressible flow solution", the UCL
dealiased pseudo-spectral 512^3 file spectral_Re1600_512.gdiag (the source of `hiocfd_tgv1600`).

- The key is split (split-key rule) into `.series` (columns Time, Energy, Dissipation rate of the gdiag file),
  `.peak_dissipation` and `.peak_time`, VERIFIED by the provenance-auditor from the same file with locator C3.5
  section 9. Phase 04 amendment 10 records the test changes.
- The compressibility gap is measured, not absorbed into the band. With d(Ma, N) the absolute deviation of the
  computed dissipation-rate history from the reference (at the peak and as a max over t in [0, 20]):
  (b) on the finest grid, d(0.10)/d(0.05) lies in [3, 5] (Ma^2 scaling gives 4), and both are logged;
  (c) d(0.10, N) decreases monotonically over N = 64, 128, 256, and the grid part at N = 256 is bounded by half the
      measured Ma^2 term, d(0.10, 256) - g <= 0.5 g, where g = (4/3) (d(0.10, 256) - d(0.05, 256)) is the measured
      compressibility term at Ma 0.10 (from d = C Ma^2 + e_h with e_h shared by the two Mach runs).
  Pass: (b) and (c) hold and the peak deviation satisfies d_peak(0.10, 256) <= 1.5 g_peak (band_kind "proposed").
- Band justification: 1.5 g allows the measured Ma^2 term (factor 1) plus the grid part that (c) bounds at 0.5 g. It
  is set from the measured term and not from tolerance; the [3, 5] window admits the O(Ma^4) term (at most 1/4 of
  Ma^2 at Ma 0.10 by the ratio of the two runs) and the shared grid part. On the first run on the GPU queue
  (Vast.ai), the conductor freezes the measured g_peak and band value into this entry; later runs assert that the
  in-test value matches the frozen one to the D2 rule.
- Env stays gpu (N = 256).

## Standing rule (human, 2026-11-23): benchmark-defined references

When a benchmark's own definition names its reference solution, the conductor uses that reference without asking,
provided the test measures any modeling gap explicitly (as in P04-C10 (b)) and does not absorb it into the band. Each
use is reported at the next gate.

## Phase 09 proposed bands and spike conditions (2026-11-24)

Recorded by the conductor at step 0 (contract docs/design/phase-09.md sections 8, 15 and 17.1). src/cfdlab/testing/
tolerances.py is not changed.

### P09-C03: hydrostatic tank band `TANK_BAND_MA_FACTOR = 1` (proposed band, diagnostic only)

- Form (conductor ruling OQ2, 2026-11-24; section 8 P09-C03): `assert_within_band(max_n max_i |v_i| / sqrt(g H),
  ref = 0, band = TANK_BAND_MA_FACTOR x Ma, band_kind = "proposed")` with `Ma = sqrt(g H) / c0` (`c0 = 10 sqrt(g H)`,
  so `Ma = 0.1`) and the named constant `TANK_BAND_MA_FACTOR = 1`; `max |v|` sampled at every step, run to
  `t = 20 sqrt(H / g)`.
- Justification (weakly compressible error, set before measurement): the acoustic velocity of an `O(Ma^2)` density
  error is `c0 Ma^2 = Ma sqrt(g H)`, so the band is one Mach-scaled acoustic velocity.
- Status after ruling OQ2: not gated. The prototype meets the band at every level (margins 6.4, 8.0, 3.1 at
  `nx = 10, 20, 40`) and the no-`g`-term wall negative control fails it (6.9 times the band), but the `nx = 40` run
  is not bounded or decaying (second-half maximum 3.22e-2 against 2.04e-2 in the first half). "At rest" is not
  asserted on velocity at any level; the gate is `test_sph_hydrostatic_pressure_order`, conditional on spike S-TANK.
  The `nx = 40` velocity growth is reported to the human whatever S-TANK finds.

### Spike S-TANK (before step 9, scratch; section 8 P09-C03)

Run: the three tank levels `nx = 10, 20, 40` with the every-step average the test prescribes (root-mean-square
pressure deviation from `rho0 g (H - y)` over the fluid particles, divided by `rho0 g H`, averaged over every step of
`t in [18, 20] sqrt(H/g)`), plus the negative control (Adami wall without its `g` term) at the same three levels.
Pass condition, fixed now, all of:

1. monotone errors and a fit within 0.15 of 1 for the correct wall;
2. the no-`g`-term wall raises `ToleranceError` on the same `assert_convergence_order` over `nx = 10, 20, 40`.

The missing `g . rho_f x_wf` term is `O(dx)`, so the control might itself converge at order 1; if it does, (2) fails
and S-TANK fails (a kind-`other` block, not a pass). No level, averaging window or expected order changes.

### Spike S-TVF (before step 10, conductor's debugger, scratch only; section 8 P09-C04)

Run: re-derive the TVF update from Adami, Hu and Adams 2013 (time levels of `v~`, `A` and the background term;
initial pressure of the Taylor-Green field), then rerun `test_tvf_taylor_green_decay_order` at `n = 32, 48, 64`.
Pass condition, fixed now: monotone errors and a fit within 0.15 of 2 over `n = 32, 48, 64` at `h = 3 dx`,
`c0 = 10`. Up to 3 debug cycles may change `src` (the TVF formulation), never the test, the levels, `h / dx`, `c0` or
the expected order.

### Block route (sections 8, 17 and 18 risk R7)

- `gate.py --block` acts on a whole criterion. A failed S-TANK blocks all of P09-C03 with kind `other` (its linear
  and angular momentum tests must still pass and are still run). A failed S-TVF blocks all of P09-C04 with
  `gate.py --block 09 P09-C04 --kind other` (the operator and ISPH tests of C04 must still pass and are still run),
  and the human is asked (outside rules 1 to 3).
- Risk R7: if either spike fails its fixed pass condition after 3 debug cycles, the whole criterion (C03 or C04) is
  blocked with kind `other` and reported to the human, who decides between a reformulation and a criterion change
  (the conductor cannot loosen either).
- A kind-`other` block leaves Phase 09 not done: `gate.py --mark 09` refuses it, so the phase is neither `passed` nor
  `passed_with_blocks` (gates.md rule 3) until the human rules. The spike outcomes are recorded in
  docs/decisions/phase09-contract-amendments.md and reported to the human at the gate.

## Phase 7F step 0: P7F-C03 added-mass bound formula (2026-11-28)

Recorded by the conductor at step 0 from docs/design/phase-7F.md revision 2, section 8 P7F-C03, section 16 OQ3 and
section 17 gap 1. The entry records the formula, not a number: the band is computed in the test and logged with
both parts. src/cfdlab/testing/tolerances.py is not changed; revision 1's `ADDED_MASS_BAND = 0.02` is withdrawn.

- Reference (rule 1, derived in the test with SymPy): `omega_0 = sqrt(k / (m_s + m_a))`, `m_a(R, R_o) = rho_f pi
  R^2 (R_o^2 + R^2) / (R_o^2 - R^2)` (contract section 3.12); for `R_o = 2 R`, `m_a = (5/3) rho_f pi R^2`.
- Geometric part: the diffuse interface places each effective wall within `dR = dR_o = c h` of its nominal radius,
  with `c = 1/2`. Justification (section 8 P7F-C03): the Phase 05 retraction was calibrated so the circular-Couette
  torque zero sits on the nominal radius, and the calibrated zeros (0.443 / 0.412 / 0.399 h over D / h = 10 / 20 /
  40; 0.39 to 0.42 h over the forcing options) all stay below h / 2; the calibration measures the effective radius
  directly, so the kernel support does not enter separately. Then `b_geom = (1/2) (|dm_a/dR| dR + |dm_a/dR_o| dR_o)
  / (m_s + m_a)` (frequency `~ (m_s + m_a)^{-1/2}`), derivatives by SymPy. Any fallback resolution recomputes
  `b_geom` from its own `h`.
- Viscous part (modeling gap measured, never absorbed into a fixed band; standing rule of this file): runs at Stokes
  numbers `beta = omega R^2 / nu = 250` and `1000`; the Stokes-layer gap scales as `beta^{-1/2}` (Stokes 1851), so
  `f_inf = 2 f(1000) - f(250)`. The unresolved Stokes-layer part is bounded by one full measured viscous difference,
  `b_visc = |f(1000) - f(250)| / f_0`, added to the bound. `f(1000) > f(250)` is asserted.
- Frequency: zero crossings of `X(t)` over periods 2 and 3 give the damped `omega_d`; the damping ratio `zeta` from
  the logarithmic decrement of successive extrema corrects it, `omega = omega_d / sqrt(1 - zeta^2)`, before the
  extrapolation.
- Assertion: `assert_within_band(f_inf / f_0, ref = 1, band = b_geom + b_visc, band_kind = "proposed")`.
- Pre-registered spike S-AM (contract section 9) decides before step 16; a failed spike after 3 cycles blocks
  P7F-C03 with kind `other` (section 15).

## Phase 7F step P: Turek-Hron proposed bands (OQ2, 2026-11-28)

Recorded by the provenance-auditor at step P (docs/design/phase-7F.md revision 2, sections 10, 16 OQ2 and 17), before
any 7F run. Source: the authors' Featflow FSI benchmark pages (TU Dortmund mirror; the chapter
doi:10.1007/3-540-34596-5_15 is closed); locators, quotes, sha256 and the per-level printed values are in each
`turek_hron2006_*` registry entry. Rule: value = the finest printed level; band = half the spread of the two finest
printed levels (by ndof; for the time-periodic cases, the two finest space levels at the finest printed step),
computed in exact decimals from the printed strings; where those two levels print the same digits, half a unit of the
last printed digit (`half_digit`, the P05-C07 rule). The measured cfdlab discretization gap (two `D / h` levels) is
printed by the tests and never added to these bands (section 16 H2).

| Leaf | Value | Band | Levels (finest, second) | Rule |
| --- | --- | --- | --- | --- |
| `csm.csm1.ux` | -7.18767e-3 m | 1.4e-7 | 5+1, 5+0 | half spread |
| `csm.csm1.uy` | -66.1023e-3 m | 7e-7 | 5+1, 5+0 | half spread |
| `csm.csm2.ux` | -0.469000e-3 m | 9.5e-9 | 5+1, 5+0 | half spread |
| `csm.csm2.uy` | -16.9739e-3 m | 2e-7 | 5+1, 5+0 | half spread |
| `csm.csm3.ux_mean` | -14.305e-3 m | 3e-6 | 4+0, 3+0 at dt 0.005 | half spread |
| `csm.csm3.ux_amp` | 14.305e-3 m | 3e-6 | 4+0, 3+0 at dt 0.005 | half spread |
| `csm.csm3.uy_mean` | -63.607e-3 m | 6.5e-6 | 4+0, 3+0 at dt 0.005 | half spread |
| `csm.csm3.uy_amp` | 65.160e-3 m | 3e-6 | 4+0, 3+0 at dt 0.005 | half spread |
| `csm.csm3.freq_x`, `.freq_y` | 1.0995 | 5e-5 | 4+0, 3+0 at dt 0.005 | half digit |
| `cfd.cfd1.drag` | 14.2929 | 5e-5 | 6+0, 5+3 | half digit |
| `cfd.cfd1.lift` | 1.11905 | 5e-6 | 6+0, 5+3 | half digit |
| `cfd.cfd2.drag` | 136.700 | 5e-4 | 6+0, 5+3 | half spread |
| `cfd.cfd2.lift` | 10.5343 | 1.5e-4 | 6+0, 5+3 | half spread |
| `fsi1.ux` | 2.270493e-5 m | 1.725e-9 | 7+0, 6+0 | half spread |
| `fsi1.uy` | 8.208773e-4 m | 1.125e-8 | 7+0, 6+0 | half spread |
| `fsi1.drag` | 14.29426 | 1.25e-4 | 7+0, 6+0 | half spread |
| `fsi1.lift` | 0.7637460 | 5.05e-6 | 7+0, 6+0 | half spread |
| `fsi2.ux_mean` | -1.485e-2 m | 1.85e-4 | 4+0, 3+0 at dt 0.0005 (as printed) | half spread |
| `fsi2.ux_amp` | 1.270e-2 m | 1.25e-4 | 4+0, 3+0 at dt 0.0005 | half spread |
| `fsi2.uy_mean` | 1.30e-3 m | 3e-5 | 4+0, 3+0 at dt 0.0005 | half spread |
| `fsi2.uy_amp` | 8.16e-2 m | 4.5e-4 | 4+0, 3+0 at dt 0.0005 | half spread |
| `fsi2.freq_x` / `.freq_y` | 3.86 / 1.93 | 5e-3 | 4+0, 3+0 at dt 0.0005 | half digit |
| `fsi3.ux_mean` | -2.88e-3 m | 5.5e-5 | 4+0, 3+0 at dt 0.00025 | half spread |
| `fsi3.ux_amp` | 2.72e-3 m | 5.5e-5 | 4+0, 3+0 at dt 0.00025 | half spread |
| `fsi3.uy_mean` | 1.47e-3 m | 2e-5 | 4+0, 3+0 at dt 0.00025 | half spread |
| `fsi3.uy_amp` | 3.499e-2 m | 2.8e-4 | 4+0, 3+0 at dt 0.00025 | half spread |
| `fsi3.freq_x` / `.freq_y` | 10.93 / 5.46 | 5e-3 | 4+0, 3+0 at dt 0.00025 | half digit |

Notes for the conductor: (1) the `.params` tables are benchmark definitions (band 0). (2) The chapter itself was not
seen; the Featflow FSI page HTML holds commented-out "old version" / "old values" tables that differ from the
displayed ones, and only displayed tables were used (registry notes). (3) The FSI2 finest-step heading prints
`Delta=0.0005` (possibly 0.005); recorded as printed. (4) Forces (drag, lift) carry no printed unit. These bands are
fixed; they are never widened after a run (section 16 H2).

### Phase 7F step P conductor rulings (2026-11-28)
- Source: the Featflow FSI benchmark pages (TU Dortmund mirror) are the authors' own data pages and are named as
  the data source by Turek et al. 2010, whose FSI1 rows match; they are accepted as the primary source for the
  turek_hron2006_* leaves. Only the displayed tables are used; the hidden "old version" and "old values" tables in
  the page source are not.
- FSI2 finest time step is recorded as printed ("Delta=0.0005"). Any FSI2 gate test reports the dt it ran and the
  mismatch, if any, as a measured quantity; the value is not reinterpreted.
- CSM3 result blocks carry no dt labels; they are assigned in the heading's order (0.02, 0.01, 0.005). The CSM3
  gate test compares against the dt = 0.005 block only, and records this assignment in its evidence.

## P10-C04 D2 freeze (2026-11-30, Phase 10 step 19)

Criterion P10-C04 (docs/design/phase-10.md section 8; amendment 14: SA only, row `rans1d.channel.sa.be`). First run of
tests/validation/turbulence/test_channel_rans.py on the VERIFIED leaves `mkm1999.re180`, `.re395`, `.re590`, read only
through `reference(key)`; `Re_tau` is each leaf's centreline y+ (178.12, 392.24, 587.19). Grid `beta = 3`, `n = 65, 129,
257`, `solve_channel` from the default guess; every solve's final residual is below its Newton atol (residual 4.49e-10,
3.47e-9, 7.05e-9 at n 65, 129, 257 for all three Re_tau). Definitions as in section 8: `e_i^n = U+_n(y_i) - U+_DNS,i`
over the DNS points `0 < y/h <= 1` (RANS nodes, walls included, interpolated linearly), `g^n = max_i |e_i^n|`, `d_129 =
max_i |U+_257 - U+_129|`, `d_65 = max_i |U+_129 - U+_65|`, band `b_i = sqrt(u_num,i^2 + u_ref,i^2)` with `u_num,i =
|U+_257 - U+_129|` and `u_ref,i` half a unit in the 5th significant digit of `Umean_i`. The band holds numerical and
reference uncertainty only; the gaps below are modeling gaps (SA against DNS), reported as such and never as a pass
margin. These numbers supersede the unverified design evidence of section 9 (which they reproduce to the printed digits
at 178 and 587; at 392 the prototype used even n).

| Re_tau (leaf) | g^65 | g^129 | g^257 (frozen gap) | abs(g^257 - g^129) | d_65 | d_129 | b_i range | points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 178.12 (`mkm1999.re180`) | 0.2642 | 0.280559 | 0.291799582398 | 1.1241e-02 | 9.8469e-02 | 3.2554e-02 | 3.862e-06 to 3.256e-02 | 64 |
| 392.24 (`mkm1999.re395`) | 0.3966 | 0.455240 | 0.4694794575 | 1.4240e-02 | 1.3259e-01 | 3.9532e-02 | 3.672e-06 to 3.954e-02 | 128 |
| 587.19 (`mkm1999.re590`) | 0.5968 | 0.454773 | 0.470053528248 | 1.5281e-02 | 1.5529e-01 | 4.5440e-02 | 5.477e-06 to 4.544e-02 | 128 |

Frozen per-point gaps `e_i^257` (12 significant digits, leaf row order over `0 < y/h <= 1`; the test holds the same
values as the module constant `FROZEN` and asserts each within `b_i` with `assert_within_band`, `band_kind =
"proposed"`):

`mkm1999.re180` (64 values):

-1.94950913109e-06, -1.5315720682e-05, -1.0709154192e-05, 7.43585188109e-05, 0.000543641282008, 0.00215159347275,
0.00720087601538, 0.0196001499424, 0.0441641289103, 0.0856711266939, 0.142869807164, 0.208109704812, 0.262393613846,
0.291799582398, 0.289445149415, 0.254211148645, 0.2032987457, 0.142073056887, 0.0834583180028, 0.0329775474955,
-0.00837522391824, -0.0372291573956, -0.0523730188536, -0.0563120292407, -0.0506410476523, -0.0376802074873,
-0.0175970248688, 0.00579431722189, 0.0301380008449, 0.0573878420547, 0.0821025410273, 0.108419052562, 0.131716759999,
0.154420321351, 0.174327375645, 0.19166310504, 0.20697784602, 0.218998204248, 0.22920578354, 0.237714452225,
0.245123802556, 0.250245159003, 0.253693952083, 0.25552327503, 0.256714801225, 0.255963370936, 0.254014362763,
0.251272080643, 0.247641100714, 0.242131493288, 0.235588295558, 0.226925801388, 0.218017141941, 0.206759692981,
0.195991204483, 0.185295998032, 0.174872118811, 0.165562286246, 0.157224185797, 0.149699897131, 0.143854844456,
0.139524818859, 0.137597229498, 0.136965965394

`mkm1999.re395` (128 values):

-6.61158662571e-06, 4.73392177287e-06, 7.70365041853e-05, 0.000184497025878, 0.000446455820897, 0.000806326495177,
0.00187669765478, 0.00391253498818, 0.0085060387884, 0.0175792411136, 0.0339185985315, 0.0606239085311, 0.101037742734,
0.155221312097, 0.222878004338, 0.295663479141, 0.364872512383, 0.42107433487, 0.45697297155, 0.4694794575,
0.457872273042, 0.425731271295, 0.381635671203, 0.332479925853, 0.276417733639, 0.224396506789, 0.174579921917,
0.130422119275, 0.0927914941217, 0.0625547154669, 0.0372806841859, 0.018870763242, 0.00777148545243, -0.000258644267575,
-0.00361201589348, -0.00187588907662, 0.0026087301121, 0.00909973146229, 0.0190313647331, 0.0308609523938,
0.0427003902016, 0.056165509812, 0.0697081435275, 0.0831654818023, 0.0959458051926, 0.109404170651, 0.122363103442,
0.134845830354, 0.14604386342, 0.15829189541, 0.169422835112, 0.179855770216, 0.190557504897, 0.20063475412,
0.21118576707, 0.219769089942, 0.227568980921, 0.234075937728, 0.240254146524, 0.246288452004, 0.25030978092,
0.253905170735, 0.256537044209, 0.260067633179, 0.260689795852, 0.262210514825, 0.263788086992, 0.265095329791,
0.265675457128, 0.26653538751, 0.26746324085, 0.26641393284, 0.265606302797, 0.263092944992, 0.258532701466,
0.253323921291, 0.247237687743, 0.239337272607, 0.230881434346, 0.221164901366, 0.210002483206, 0.200368379734,
0.188954624263, 0.178710392409, 0.167579273067, 0.155709924642, 0.144422646588, 0.133378236522, 0.122483644553,
0.112662346794, 0.102134915903, 0.0932364592673, 0.0833139180878, 0.0748266393784, 0.0649087970619, 0.0547958873073,
0.0458086571431, 0.0350321652057, 0.0259420594684, 0.0155292505749, 0.00674819448174, -0.00287764649608,
-0.0123970666372, -0.0212832400554, -0.0315633483449, -0.0408200961349, -0.0509174100868, -0.0605948024353,
-0.0705449563086, -0.0797700933529, -0.0895931507861, -0.0967546562999, -0.105208350111, -0.112353343398,
-0.119517827351, -0.125716888687, -0.130654915063, -0.135979339882, -0.140769826535, -0.14528797586, -0.149005240215,
-0.152765600403, -0.155477794601, -0.158562373805, -0.159324578704, -0.161777572389, -0.161643820493, -0.162506066288

`mkm1999.re590` (128 values):

-2.20061224321e-05, -0.000170229605612, -0.000407171001176, -0.000664336974211, -0.000636997114693, 5.8157860805e-05,
0.00315383658531, 0.0116954430884, 0.0305069172617, 0.0659930072526, 0.1225030578, 0.200827655314, 0.291359520241,
0.377340766174, 0.442956895825, 0.470053528248, 0.457149500239, 0.413228821527, 0.347994497661, 0.273039828207,
0.196450518159, 0.121354051392, 0.0570352748565, 0.00265515986538, -0.044192718637, -0.0797469037653, -0.106995345254,
-0.125528806893, -0.137690674618, -0.143255009193, -0.144644392409, -0.140998499528, -0.133620304568, -0.12502621055,
-0.114313423402, -0.102631154218, -0.0896304590475, -0.076296143429, -0.0634109839102, -0.0496854664654,
-0.0371554829826, -0.0253691053978, -0.0129770103701, -0.00321438273454, 0.00725329161831, 0.0167211576121,
0.0259693534568, 0.0339877632618, 0.0419345380036, 0.0491028607147, 0.0563038559867, 0.0629328655501, 0.0689405639976,
0.0744188526721, 0.0784534903583, 0.0826048664553, 0.0860396811274, 0.089233082389, 0.0921434730971, 0.0939500957121,
0.0957909181082, 0.0972373465162, 0.0977454981985, 0.098175360926, 0.0977259001432, 0.0961928160602, 0.0937311616898,
0.0920149969428, 0.0885880655755, 0.0854501214624, 0.0813891599469, 0.0763637629081, 0.07058581413, 0.0641079545081,
0.0565919077682, 0.0494309788741, 0.0423967819224, 0.0345536384647, 0.0281574357474, 0.0215036807285, 0.0144066764118,
0.0078395646916, 0.000495009372145, -0.00667891808979, -0.0137386960657, -0.0215357773215, -0.0287502035832,
-0.0367214661824, -0.0455426876554, -0.0532904662405, -0.0627448301868, -0.0715700801624, -0.0814203132222,
-0.0908354854062, -0.0996820402298, -0.108724483234, -0.117641829646, -0.127349963794, -0.137371861474, -0.147718747916,
-0.156434202713, -0.166996410397, -0.177453204501, -0.188278294312, -0.198499052536, -0.209697627369, -0.220739210392,
-0.232361597482, -0.245259936623, -0.256433615649, -0.269209053314, -0.281323448248, -0.293733579715, -0.304836120695,
-0.316961424859, -0.327123048993, -0.338026576973, -0.347318941279, -0.357079945637, -0.365571769358, -0.373264897268,
-0.380004984944, -0.38569870744, -0.390769452176, -0.39351914696, -0.396965004078, -0.397824940899, -0.398686909261

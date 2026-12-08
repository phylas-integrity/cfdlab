"""Turek-Hron benchmark parts: CSM1-3 (structure only) and CFD1-2 (rigid flag) (criterion P7F-C07).

Benchmark checked: Turek and Hron (2006, doi:10.1007/3-540-34596-5_15), the CSM and CFD subtests, against the
VERIFIED registry leaves ``turek_hron2006_csm.*`` and ``turek_hron2006_cfd.*`` (rule 2, ``band_kind`` proposed:
half the spread of the two finest printed levels, docs/decisions/references.md "Phase 7F step P"). Every number of
the setup is read from the ``.params`` leaves. Contract docs/design/phase-7F.md revision 2, section 8 P7F-C07.

- CSM1, CSM2: ``SaintVenantKirchhoff2D.static_solve`` on ``flag_mesh``, Q2, levels ``20 x 2, 40 x 4, 80 x 8``,
  gravity ``(0, -g)``, plane-strain ``lambda = 2 mu nu / (1 - 2 nu)``; tip displacement at A of the finest level
  against the band; the level differences decrease (the discretization gap is printed, never added to a band).
- CSM3: the same flag, ``80 x 8``, dynamic from rest under gravity, implicit midpoint with the key's ``dt``; mean
  ``(max + min) / 2``, amplitude ``(max - min) / 2`` and frequency ``2 / (t_peak[-1] - t_peak[-3])`` (parabola-refined
  maxima) over the last 2 periods (the Featflow "Quantities" definitions).
- CFD1, CFD2: option b with fixed markers on cylinder and flag (``body_markers``): the ``DirectForcingSSPRK3``
  step with the exact CG forcing solve on the assembled ``J P S`` (the P05-C08 path; ``IBMFluid`` with
  ``x0 = x1 = 0`` is the same step with a matrix-free CG, more than 3 times slower in S-TH); parabolic inflow
  ``6 U y (H - y) / H^2``, no-slip walls, flux-corrected convective outflow (as P05-C08); steady by pseudo-time to
  ``max |u^{n+1} - u^n| / dt <= 0.5 STEADY_TOL`` (Phase 05); drag and lift of the whole body (``drag_lift``) at
  ``D / h = 32`` against the band, ``D / h = 16`` printed as the measured gap (spike S-TH fallback, section 9: the
  ``D / h = 40`` estimate of 4.98 h exceeded the 4 h budget).

A miss with VERIFIED keys is a pre-registered kind-other block (section 16 H2); bands are never widened.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.bc.ghost import ConvectiveOutflow, Inflow, NoSlip
from cfdlab.bc.staggered import StaggeredVelocityBC
from cfdlab.fem.space import FunctionSpace
from cfdlab.fsi.svk import SaintVenantKirchhoff2D
from cfdlab.fsi.turek_hron import TurekHronGeometry, body_markers, drag_lift, flag_boundary, flag_mesh
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.direct_forcing import DirectForcingSSPRK3, assemble_forcing_matrix
from cfdlab.ibm.kernels import Peskin4
from cfdlab.incompressible.mac_model import MACNavierStokes
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.krylov import CG
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import assert_within_band

# Withdrawn from the 7F gate as a CPU-resolution limitation (human ruling 2026-12-05); kept, marked, bands unchanged.
pytestmark = [pytest.mark.validation, pytest.mark.slow, pytest.mark.known_shortfall]

CSM_LEVELS = ((20, 2), (40, 4), (80, 8))
CFD_LEVELS = (16, 32)  # D / h: S-TH fallback (t_40 estimate 4.98 h > 4 h; t_32 estimate 2.05 h); the gate compares 32
STEADY_TOL = 1.0e-8  # Phase 05 steady tolerance on max |u^{n+1} - u^n| / dt (P05-C08 protocol: <= 0.5 STEADY_TOL)
MAX_T = 2000.0  # pseudo-time cap (Phase 05 DFG protocol)
CHUNK = 200
# Solver settings (not assertion tolerances): Newton to round-off; option b CG as P05-C08 (Phase 02 amendment 22).
NEWTON_RTOL, NEWTON_ATOL, NEWTON_STEPS = 1.0e-12, 1.0e-14, 40
CG_RTOL, CG_ATOL, CG_MAX_STEPS = 1.0e-12, 1.0e-10, 20000
CSM3_PERIODS = 2  # quantities over the last 2 periods (contract)
CSM3_T_END = 10.0  # run length [s] (about 11 periods of the 1.1 Hz reference; the benchmark plots 0 to 10 s)


def _row(key, k):
    return np.atleast_2d(np.asarray(reference(f"turek_hron2006_{key}.params").value))[k]


def _newton():
    return NewtonSolver(
        rtol=NEWTON_RTOL,
        atol=NEWTON_ATOL,
        max_steps=NEWTON_STEPS,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=False,
    )


def _flag(k, nx, ny):
    """SVK flag of CSM row ``k``: rho_s, nu_s, mu_s, gravity and geometry from the params leaf."""
    row = _row("csm", k)
    rho_s, nu_s, mu_s, g = (float(row[i]) for i in (0, 1, 2, 7))
    geom = TurekHronGeometry.from_params(row)
    space = FunctionSpace(flag_mesh(geom, nx, ny), 2, components=2)
    clamped, wet = flag_boundary(space, geom)
    lam = 2.0 * mu_s * nu_s / (1.0 - 2.0 * nu_s)  # plane strain
    svk = SaintVenantKirchhoff2D(
        space=space, rho_s=rho_s, lame_mu=mu_s, lame_lambda=lam, clamped_dofs=clamped, wet_nodes=wet, newton=_newton()
    )
    return svk, geom, (0.0, -g), row


def _static_tips(k):
    tips = []
    for nx, ny in CSM_LEVELS:
        svk, geom, body, _ = _flag(k, nx, ny)
        u = svk.static_solve(jnp.zeros(2 * svk.wet_nodes.shape[0]), body, None)
        tips.append(np.asarray(svk.tip_displacement(u, (geom.point_a_x, geom.point_a_y))))
    return np.asarray(tips)


def _check(value, key, label):
    ref = reference(key)
    assert_within_band(value, ref=float(ref.value), band=float(ref.band), label=label, band_kind=ref.band_kind)


@pytest.mark.parametrize("case", [1, 2])
def test_csm_static_tip(case):
    """Turek-Hron CSM1/CSM2: static SVK tip displacement at A, Q2 80 x 8, inside the published-level band."""
    tips = _static_tips(case - 1)
    gaps = np.abs(np.diff(tips, axis=0))
    print(f"CSM{case} tips {tips.tolist()} level gaps {gaps.tolist()}")
    assert np.all(gaps[1] < gaps[0])  # the level differences decrease (measured discretization gap)
    _check(tips[-1, 0], f"turek_hron2006_csm.csm{case}.ux", f"csm{case}_ux")
    _check(tips[-1, 1], f"turek_hron2006_csm.csm{case}.uy", f"csm{case}_uy")


def _peaks(t, y):
    """Return times and values of the interior local maxima of ``y``, refined by the parabola through 3 samples."""
    k = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
    a, b, c = y[k - 1], y[k], y[k + 1]
    den = a - 2.0 * b + c
    s = 0.5 * (a - c) / den
    dt = t[1] - t[0]
    return t[k] + s * dt, b - 0.25 * (a - c) * s


def _periodic_quantities(t, y):
    """Mean ``(max + min) / 2``, amplitude ``(max - min) / 2`` and frequency over the last CSM3_PERIODS periods."""
    tp, yp = _peaks(t, y)
    tq, yq = _peaks(t, -y)
    t0 = tp[-1 - CSM3_PERIODS]
    hi = float(np.max(yp[tp >= t0]))
    lo = float(-np.max(yq[tq >= t0]))
    freq = CSM3_PERIODS / float(tp[-1] - t0)
    return 0.5 * (hi + lo), 0.5 * (hi - lo), freq


def test_csm3_dynamic_tip():
    """Turek-Hron CSM3: dynamic SVK flag under gravity, tip quantities at A inside the published-level bands.

    Implicit midpoint with the key's dt on 80 x 8 Q2; mean, amplitude and frequency over the last 2 periods.
    """
    nx, ny = CSM_LEVELS[-1]
    svk, geom, body, row = _flag(2, nx, ny)
    dt = float(row[8])
    nodes = np.asarray(svk.space.nodes)
    i_a = int(np.argmin(np.hypot(nodes[:, 0] - geom.point_a_x, nodes[:, 1] - geom.point_a_y)))
    n = svk.space.dofmap.n_dofs
    load = jnp.zeros(2 * svk.wet_nodes.shape[0])
    params = {"body_force": jnp.asarray(body)}
    n_steps = round(CSM3_T_END / dt)

    @eqx.filter_jit
    def run(ss):
        def step(s, _):
            s1 = svk.solve(s, load, dt, params)
            return s1, s1[0][i_a]

        return jax.lax.scan(step, ss, None, length=n_steps)[1]

    tip = np.asarray(run((jnp.zeros((n, 2)), jnp.zeros((n, 2)))))
    t = dt * np.arange(1, n_steps + 1)
    q = {c: _periodic_quantities(t, tip[:, i]) for i, c in enumerate("xy")}
    print(f"CSM3 (dt {dt}, reference block dt = 0.005 by heading order) quantities {q}")
    for c in "xy":
        mean, amp, freq = q[c]
        _check(mean, f"turek_hron2006_csm.csm3.u{c}_mean", f"csm3_u{c}_mean")
        _check(amp, f"turek_hron2006_csm.csm3.u{c}_amp", f"csm3_u{c}_amp")
        _check(freq, f"turek_hron2006_csm.csm3.freq_{c}", f"csm3_freq_{c}")


class _Parabola(eqx.Module):
    """Turek-Hron inflow ``u = 1.5 U y (H - y) / (H / 2)^2``, ``v = 0`` (static, time independent)."""

    u_mean: float = eqx.field(static=True)
    height: float = eqx.field(static=True)

    def __call__(self, x, t, params):
        """Return the inflow velocity at the face points ``x``."""
        y = x[..., 1]
        u = 6.0 * self.u_mean * y * (self.height - y) / self.height**2
        return jnp.stack([u, jnp.zeros_like(u)], axis=-1)


class FluxCorrectedBC(StaggeredVelocityBC):
    """Orlanski outflow tendency minus its face mean (P05-C08): the outflow flux keeps the inflow flux."""

    def outflow_tendency(self, u, grid, t, params):
        """Return the Orlanski tendency with the mean of the outflow-face column removed."""
        r = StaggeredVelocityBC.outflow_tendency(self, u, grid, t, params)
        col = r[0][-1, :]
        return (r[0].at[-1, :].set(col - jnp.mean(col)), *r[1:])


def _cfd_case(k, dh):
    """Channel model, fixed body markers and the option b stepper (assembled J P S) of CFD row ``k`` at ``dh``."""
    row = _row("cfd", k)
    rho_f, nu, u_mean = (float(row[i]) for i in (0, 1, 2))
    geom = TurekHronGeometry.from_params(row)
    h = geom.diameter / dh
    g = StaggeredGrid(
        shape=(round(geom.length / h), round(geom.height / h)),
        lower=(0.0, 0.0),
        upper=(geom.length, geom.height),
        periodic=(False, False),
        halo=1,
    )
    wall = NoSlip((0.0, 0.0))
    inflow = _Parabola(u_mean=u_mean, height=geom.height)
    bc = FluxCorrectedBC(rules=((Inflow(inflow), ConvectiveOutflow(1.5 * u_mean)), (wall, wall)), order=2)
    pb = poisson_problem_for(g)
    proj = MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))
    model = MACNavierStokes(grid=g, bc=bc, projection=proj, forcing=(), form="skew")
    body = body_markers(geom, h, None)
    cg = CG(rtol=CG_RTOL, atol=CG_ATOL, max_steps=CG_MAX_STEPS)
    plain = DirectForcingSSPRK3(body=body, kernel=Peskin4(), n_forcing_iterations=1, force_solver=cg)
    mat = jax.jit(lambda: assemble_forcing_matrix(plain, model))()
    stepper = DirectForcingSSPRK3(
        body=body, kernel=Peskin4(), n_forcing_iterations=1, force_solver=cg, forcing_matrix=mat
    )
    u0 = inflow(g.coordinates("face0"), 0.0, None)[..., 0]
    state = (u0, jnp.zeros((g.shape[0], g.shape[1] + 1)))  # Poiseuille, solenoidal and flux compatible
    dt = min(0.35 * h / (1.5 * 1.5 * u_mean), 0.2 * h * h / nu)  # P05-C08 step rule with U_max = 1.5 U
    return model, stepper, geom, state, dt, {"nu": nu}, rho_f


def _steady_forces(k, dh):
    """Run CFD row ``k`` to the Phase 05 steady tolerance; return (drag, lift), the residual and the step count."""
    model, st, geom, s, dt, params, rho_f = _cfd_case(k, dh)

    @jax.jit
    def chunk(s):
        s = jax.lax.fori_loop(0, CHUNK - 1, lambda i, s: st.step(model, s, None, 0.0, dt, params)[0], s)
        s1 = st.step(model, s, None, 0.0, dt, params)[0]
        return s1, jnp.maximum(jnp.max(jnp.abs(s1[0] - s[0])), jnp.max(jnp.abs(s1[1] - s[1]))) / dt

    steps, res = 0, math.inf
    while steps * dt < MAX_T:
        s, r = chunk(s)
        steps, res = steps + CHUNK, float(r)
        if res <= 0.5 * STEADY_TOL or not np.isfinite(res):
            break
    force = st.marker_force(model, s, 0.0, dt, params)
    return np.asarray(drag_lift((force, st.body), geom, {"rho_f": rho_f})), res, steps


@pytest.mark.parametrize("case", [1, 2])
def test_cfd_rigid_flag_forces(case):
    """Turek-Hron CFD1/CFD2 (rigid flag, Re 20 and 100, steady): drag and lift at D / h = 32 inside the bands.

    Drag and lift of cylinder plus flag; the D / h = 16 result is printed as the measured discretization gap.
    """
    out = {dh: _steady_forces(case - 1, dh) for dh in CFD_LEVELS}
    for dh, (f, res, steps) in out.items():
        print(f"CFD{case} D/h={dh}: drag {f[0]:.6f} lift {f[1]:.6f} residual {res:.3e} steps {steps}")
    f40, res40, _ = out[CFD_LEVELS[-1]]
    print(f"CFD{case} gap D/h 16 -> 32: {(f40 - out[CFD_LEVELS[0]][0]).tolist()}")
    assert res40 <= 0.5 * STEADY_TOL  # reached the steady tolerance, not the MAX_T cap
    _check(f40[0], f"turek_hron2006_cfd.cfd{case}.drag", f"cfd{case}_drag")
    _check(f40[1], f"turek_hron2006_cfd.cfd{case}.lift", f"cfd{case}_lift")

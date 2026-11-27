"""Schafer and Turek DFG 2D-1 (cylinder in a channel, Re 20): drag and lift coefficients (criterion P05-C08).

Benchmark checked: the steady 2D-1 case of Schafer and Turek 1996, ``c_D`` and ``c_L`` of the cylinder against
the published lower and upper bounds (``reference("schafer_turek1996_2d1.c_d")`` and ``.c_l``, value = midpoint,
band = half-width, band_kind published). Contract docs/design/phase-05.md section 10 P05-C08 with the option
selected by human ruling (docs/decisions/phase05-contract-amendments.md item 27): S1 option b.

Configuration: channel ``[0, 2.2] x [0, 0.41]``, cylinder centre (0.2, 0.2), ``D = 0.1``, ``nu = 1e-3``, parabolic
inflow ``U_max = 0.3`` (``U_mean = 0.2``), no-slip walls, ``ConvectiveOutflow(1.5 U_mean)`` with flux correction
(the outflow tendency minus its face mean, so the outflow flux keeps the inflow flux of the Poiseuille initial
state), FFT Neumann projection, skew convection, ``MACNavierStokes``. Body: ``circle_body`` with the regularized
retraction ``r_d/h = 0.42`` (Breugem 2012), fixed before any DFG run as the circular-Couette torque zero at the
finest level (amendment 26/27, cycle 3). Stepper: ``DirectForcingSSPRK3`` with the J P u~ forcing and the exact
CG solve of ``(J P S) F = (U_b - J P u~)/(b dt)`` on the assembled forcing matrix (Taira and Colonius 2007).
``dt = min(0.35 h / (1.5 U_max), 0.2 h^2 / nu)`` at ``D/h = 40`` (880 x 164) from the Poiseuille state, run until
the steady residual ``max |u^{n+1} - u^n| / dt <= 0.5 STEADY_TOL`` (S1 protocol). The gate compares the D/h = 40
values only; no extrapolated value is compared. Measured (cycle 3, warm start): c_D 5.58357, c_L 0.010772, marker
slip 2.4e-15, wall about 1.8 h on the loaded laptop.

References
----------
- Schafer, M. and Turek, S. (1996). Benchmark computations of laminar flow around a cylinder. In Flow Simulation
  with High-Performance Computers II, Notes Numer. Fluid Mech. 52, 547-566. doi:10.1007/978-3-322-89849-4_39
- Taira, K. and Colonius, T. (2007). The immersed boundary method: a projection approach. J. Comput. Phys. 225,
  2118-2137. doi:10.1016/j.jcp.2007.03.005
- Breugem, W.-P. (2012). A second-order accurate immersed boundary method for fully resolved simulations of
  particle-laden flows. J. Comput. Phys. 231, 4469-4498. doi:10.1016/j.jcp.2012.02.026
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.bc.ghost import ConvectiveOutflow, Inflow, NoSlip
from cfdlab.bc.staggered import StaggeredVelocityBC
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.direct_forcing import DirectForcingSSPRK3, ImmersedForce, assemble_forcing_matrix
from cfdlab.ibm.kernels import Peskin4
from cfdlab.ibm.transfer import circle_body
from cfdlab.incompressible.mac_model import MACNavierStokes
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.krylov import CG
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import assert_within_band

pytestmark = [pytest.mark.validation, pytest.mark.slow]

L, H, XC, YC, D, NU, UMAX = 2.2, 0.41, 0.2, 0.2, 0.1, 1.0e-3, 0.3
UMEAN = 2.0 * UMAX / 3.0
LEVEL = 40  # D/h of the gate run
RD_OVER_H = 0.42  # retraction fixed by the Couette calibration (amendment 27)
STEADY_TOL = 1.0e-8
MAX_T = 2000.0
CHUNK = 200
CG_RTOL = 1.0e-12  # forcing-solve configuration (Phase 02 amendment 22: atol > 0, PISO lesson)
CG_ATOL = 1.0e-10
CG_MAX_STEPS = 20000


def _profile(x, t, params):
    y = x[..., 1]
    u = 4.0 * UMAX * y * (H - y) / H**2
    return jnp.stack([u, jnp.zeros_like(u)], axis=-1)


class FluxCorrectedBC(StaggeredVelocityBC):
    """Orlanski outflow tendency minus its face mean: the net outflow flux stays equal to the inflow flux."""

    def outflow_tendency(self, u, grid, t, params):
        """Return the Orlanski tendency with the mean of the outflow-face column removed."""
        r = StaggeredVelocityBC.outflow_tendency(self, u, grid, t, params)
        col = r[0][-1, :]
        return (r[0].at[-1, :].set(col - jnp.mean(col)), *r[1:])


def make_case(dh, option="b", rd_over_h=RD_OVER_H):
    """Channel model, body and stepper at ``D/h = dh`` for S1 option ``b`` (gate) or ``a3`` (negative control)."""
    h = D / dh
    g = StaggeredGrid(
        shape=(round(L / h), round(H / h)), lower=(0.0, 0.0), upper=(L, H), periodic=(False, False), halo=1
    )
    wall = NoSlip((0.0, 0.0))
    bc = FluxCorrectedBC(rules=((Inflow(_profile), ConvectiveOutflow(1.5 * UMEAN)), (wall, wall)), order=2)
    pb = poisson_problem_for(g)
    proj = MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))
    model = MACNavierStokes(grid=g, bc=bc, projection=proj, forcing=(), form="skew")
    cap = math.ceil(2.0 * math.pi * (D / 2) / h) + 4
    body = circle_body((XC, YC), D / 2, h, cap, jnp.float64, retraction=rd_over_h * h)
    if option == "a3":
        return model, body, DirectForcingSSPRK3(body=body, kernel=Peskin4(), n_forcing_iterations=3), h
    solver = CG(rtol=CG_RTOL, atol=CG_ATOL, max_steps=CG_MAX_STEPS)
    plain = DirectForcingSSPRK3(body=body, kernel=Peskin4(), n_forcing_iterations=1, force_solver=solver)
    mat = jax.jit(lambda: assemble_forcing_matrix(plain, model))()
    st = DirectForcingSSPRK3(
        body=body, kernel=Peskin4(), n_forcing_iterations=1, force_solver=solver, forcing_matrix=mat
    )
    return model, body, st, h


def steady_coefficients(dh, option="b", state=None, rd_over_h=RD_OVER_H):
    """Run to the S1 steady tolerance and return ``(c_D, c_L, residual, max marker slip, state)``."""
    model, body, st, h = make_case(dh, option, rd_over_h)
    dt = min(0.35 * h / (1.5 * UMAX), 0.2 * h * h / NU)
    params = {"nu": NU}
    if state is None:  # Poiseuille profile on every u face, v = 0 (solenoidal, flux compatible)
        u = _profile(model.grid.coordinates("face0"), 0.0, None)[..., 0]
        state = (u, jnp.zeros((model.grid.shape[0], model.grid.shape[1] + 1)))

    @jax.jit
    def chunk(s, t0):
        s = jax.lax.fori_loop(0, CHUNK - 1, lambda k, s: st.step(model, s, None, t0 + k * dt, dt, params)[0], s)
        s1 = st.step(model, s, None, t0 + (CHUNK - 1) * dt, dt, params)[0]
        return s1, jnp.maximum(jnp.max(jnp.abs(s1[0] - s[0])), jnp.max(jnp.abs(s1[1] - s[1]))) / dt

    s, steps, res = state, 0, math.inf
    while steps * dt < MAX_T:
        s, r = chunk(s, steps * dt)
        steps, res = steps + CHUNK, float(r)
        if res <= 0.5 * STEADY_TOL or not np.isfinite(res):
            break
    force = np.asarray(ImmersedForce(stepper=st, dt=dt, model=model)(s, steps * dt, params))
    act = body.markers.active[:, None]
    slip = float(jnp.max(jnp.where(act, jnp.abs(st._interp(model, s) - body.velocity), 0.0)))
    cd, cl = (2.0 * f / (UMEAN**2 * D) for f in force)
    return float(cd), float(cl), res, slip, s


def check_coefficients(cd, cl, label):
    """Assert the P05-C08 comparison: finest computed ``c_D`` and ``c_L`` inside the published intervals."""
    for key, value in (("c_d", cd), ("c_l", cl)):
        ref = reference(f"schafer_turek1996_2d1.{key}")
        assert_within_band(
            value, ref=float(ref.value), band=float(ref.band), label=f"{label}_{key}", band_kind=ref.band_kind
        )


def test_dfg_2d1_drag_and_lift():
    """Schafer and Turek (1996) 2D-1: c_D and c_L of S1 option b at D/h = 40 inside the published intervals."""
    cd, cl, res, _, _ = steady_coefficients(LEVEL, "b")
    assert res <= 0.5 * STEADY_TOL  # reached the S1 steady tolerance (not the MAX_T cap)
    check_coefficients(cd, cl, "dfg2d1_b_40")

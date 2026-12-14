"""Reproduce the Phase 05 circular-Couette calibration of the marker retraction ``r_d/h`` (amendments 23, 26, 27).

Setup (self-contained; the original calibration lived only in scratch): a rigid inner cylinder of radius
``R = D/2`` (``D = 1``) rotates at ``omega = 1`` inside a concentric outer cylinder of radius ``R_o = 2 R`` at rest,
the annulus filled with fluid of ``nu = 1`` in a no-slip box ``[0, 3]^2``. Both cylinders are immersed bodies
(``DirectForcingSSPRK3``, ``Peskin4``): inner markers on the circle ``R - r_d`` with velocity ``omega x (X - c)``, outer
markers on ``R_o + r_d`` at rest. The exact steady torque per unit length on the inner cylinder is
``T = 4 pi nu omega R^2 R_o^2 / (R_o^2 - R^2)``. The torque of the IBM solution is ``sum_k (X_k - c) x F_k Delta V_k``
over the inner markers (steady flow). ``r_d/h`` is the zero of ``T_ibm - T_exact`` found by secant iteration at the
given ``D/h``; no Schafer-Turek data is used. Option ``b`` is the exact solve of
``(J P S) F = (U_b - J P u~)/(b dt)`` on the assembled matrix; option ``a3`` is three Richardson passes (a3/a5 of
amendment 26 use 3 and 5 passes).

Option ``b`` deviations from the DFG case, all forced by the two-ring geometry and none changing the solved system:
both rings carry one common marker weight (``J P S`` is symmetric only then; the exact solve sees only
``F_k Delta V_k``, so the flow and torque are invariant to it); and the system is solved by an LU factorization made
once (``FactoredSolve``) instead of ``CG(rtol=1e-12, atol=1e-10)``. On this matrix (condition number about 4e5,
near-null modes on the outer ring, ``|F|`` up to 1e4) lineax CG cannot meet its second, solution-space test
``|dy_i| <= atol + rtol |y_i|`` and runs into ``max_steps`` (measured at the first step). The LU solution is checked
at every solve against the CG's own residual test ``|A F - b|_i <= atol + rtol |b_i|`` with the same atol and rtol, and
the run stops if it fails. Every run is warm started from the exact steady field, the enclosed core rotating rigidly.

Usage: ``python scripts/repro/p05_couette_calibration.py [--dh 40] [--option b|a3|a5]``. It prints the calibrated
``r_d/h``, to be compared with ``RETRACTION_OVER_H`` (0.42 for option b at ``D/h = 40``).
"""

import argparse
import math

import jax

jax.config.update("jax_enable_x64", True)

import equinox as eqx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.scipy.linalg as jsl  # noqa: E402

from cfdlab.bc.ghost import NoSlip  # noqa: E402
from cfdlab.bc.staggered import StaggeredVelocityBC  # noqa: E402
from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution  # noqa: E402
from cfdlab.fsi.ibm_fluid import RETRACTION_OVER_H  # noqa: E402
from cfdlab.grids.staggered import StaggeredGrid  # noqa: E402
from cfdlab.ibm.direct_forcing import DirectForcingSSPRK3, assemble_forcing_matrix  # noqa: E402
from cfdlab.ibm.kernels import Peskin4  # noqa: E402
from cfdlab.ibm.transfer import LagrangianBody, circle_body  # noqa: E402
from cfdlab.incompressible.mac_model import MACNavierStokes  # noqa: E402
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for  # noqa: E402
from cfdlab.linalg.fft_poisson import FFTPoissonSolver  # noqa: E402
from cfdlab.linalg.krylov import CG  # noqa: E402
from cfdlab.particles.container import add_particles, empty_container  # noqa: E402

D, NU, OMEGA, BOX = 1.0, 1.0, 1.0, 3.0
R, RO = D / 2, D
CENTER = (BOX / 2, BOX / 2)
T_EXACT = 4.0 * math.pi * NU * OMEGA * R**2 * RO**2 / (RO**2 - R**2)
STEADY_TOL = 1.0e-7
MAX_STEPS = 400000
CHUNK = 500
OUTER_RETRACTED = True  # False (--outer-on-ro): outer markers on R_o itself (geometry-sensitivity variant)
CG_RTOL, CG_ATOL = 1.0e-12, 1.0e-10  # the option-b CG configuration of the DFG case; used here as the residual test


class FactoredSolve(AbstractLinearSolver):
    """Exact solve with a fixed LU factorization of the forcing matrix, checked against the CG residual test."""

    lu: jnp.ndarray
    piv: jnp.ndarray

    def solve(self, op, b, *, x0=None):
        """Return ``A^{-1} b``; raise at run time if ``|A x - b|_i > atol + rtol |b_i|`` for any ``i``."""
        del x0
        x = jsl.lu_solve((self.lu, self.piv), b)
        r = jnp.abs(op.mv(x) - b)
        x = eqx.error_if(x, jnp.any(r > CG_ATOL + CG_RTOL * jnp.abs(b)), "LU solve misses the CG residual test")
        return LinearSolution(
            value=x, num_steps=jnp.zeros((), jnp.int32), residual_norm=jnp.max(r), converged=jnp.asarray(True)
        )


def build(dh, option, rd_over_h):
    """Return ``(model, stepper, h, n_inner)`` with both cylinders as one body (inner markers first)."""
    h = D / dh
    n = round(BOX / h)
    g = StaggeredGrid(shape=(n, n), lower=(0.0, 0.0), upper=(BOX, BOX), periodic=(False, False), halo=1)
    wall = NoSlip((0.0, 0.0))
    bc = StaggeredVelocityBC(rules=((wall, wall), (wall, wall)), order=2)
    pb = poisson_problem_for(g)
    model = MACNavierStokes(
        grid=g,
        bc=bc,
        projection=MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb)),
        forcing=(),
        form="skew",
    )
    rd = rd_over_h * h
    cap_i, cap_o = math.ceil(2 * math.pi * R / h) + 4, math.ceil(2 * math.pi * (RO + rd) / h) + 4
    bi = circle_body(CENTER, R, h, cap_i, jnp.float64, retraction=rd)
    r_out = RO + rd if OUTER_RETRACTED else RO  # default: outer markers retracted outward into the solid
    bo = circle_body(CENTER, r_out, h, cap_o, jnp.float64)
    rel = bi.markers.positions - jnp.asarray(CENTER)
    vi = jnp.where(bi.markers.active[:, None], OMEGA * jnp.stack([-rel[:, 1], rel[:, 0]], axis=-1), 0.0)
    pos = jnp.concatenate([bi.markers.positions, bo.markers.positions])
    act = jnp.concatenate([bi.markers.active, bo.markers.active])
    wts = jnp.concatenate([bi.weights, bo.weights])
    if option == "b":
        # J P S is symmetric only for equal marker weights (assemble_forcing_matrix); the two rings have different arc
        # spacings, and CG on the unequal-weight matrix diverges. The exact solve sees only F_k Delta V_k (spread and
        # torque), so one common weight leaves the option-b flow and torque unchanged and restores symmetry.
        wts = jnp.where(act, jnp.max(bi.weights), 0.0)
    mk = add_particles(empty_container(cap_i + cap_o, 2, jnp.float64), pos, jnp.zeros_like(pos), wts, act)
    body = LagrangianBody(
        markers=mk, weights=jnp.where(mk.active, mk.volumes, 0.0), velocity=jnp.concatenate([vi, jnp.zeros((cap_o, 2))])
    )
    if option == "b":
        cg = CG(rtol=CG_RTOL, atol=CG_ATOL, max_steps=20000)  # only to build the matrix (the solver is not used there)
        plain = DirectForcingSSPRK3(body=body, kernel=Peskin4(), n_forcing_iterations=1, force_solver=cg)
        mat = jax.jit(lambda: assemble_forcing_matrix(plain, model))()
        solver = FactoredSolve(*jsl.lu_factor(mat))
        st = DirectForcingSSPRK3(
            body=body, kernel=Peskin4(), n_forcing_iterations=1, force_solver=solver, forcing_matrix=mat
        )
    else:
        st = DirectForcingSSPRK3(body=body, kernel=Peskin4(), n_forcing_iterations=int(option[1:]))
    return model, st, h, cap_i


def exact_state(grid):
    """Return the exact steady velocity on the MAC faces (rigid core, Couette annulus, rest outside ``R_o``).

    Inside the inner cylinder (``r <= R``) the enclosed fluid co-rotates rigidly (``omega r``).
    """
    out = []
    for loc, comp in (("face0", 0), ("face1", 1)):
        x = grid.coordinates(loc) - jnp.asarray(CENTER)
        r = jnp.sqrt(x[..., 0] ** 2 + x[..., 1] ** 2)
        utheta = OMEGA * R**2 / (RO**2 - R**2) * (RO**2 / jnp.maximum(r, 1e-12) - r)
        utheta = jnp.where(r <= R, OMEGA * r, jnp.where(r < RO, utheta, 0.0))
        e = -x[..., 1] / jnp.maximum(r, 1e-12) if comp == 0 else x[..., 0] / jnp.maximum(r, 1e-12)
        out.append(utheta * e)
    return tuple(out)


def torque_error(dh, option, rd_over_h):
    """Return ``T_ibm - T_exact`` (relative to ``T_exact``) at the steady state for retraction ``rd_over_h * h``."""
    model, st, h, cap_i = build(dh, option, rd_over_h)
    dt = min(0.35 * h / (1.5 * OMEGA * R), 0.2 * h * h / NU)
    params = {"nu": NU}
    s = exact_state(model.grid)  # warm start from the exact annulus field (the steady state of the continuous problem)

    @jax.jit
    def chunk(s, t0):
        s = jax.lax.fori_loop(0, CHUNK - 1, lambda k, s: st.step(model, s, None, t0 + k * dt, dt, params)[0], s)
        s1 = st.step(model, s, None, t0 + (CHUNK - 1) * dt, dt, params)[0]
        return s1, jnp.maximum(jnp.max(jnp.abs(s1[0] - s[0])), jnp.max(jnp.abs(s1[1] - s[1]))) / dt

    steps, res = 0, math.inf
    while steps < MAX_STEPS:
        s, r = chunk(s, steps * dt)
        steps, res = steps + CHUNK, float(r)
        if (steps // CHUNK) % 20 == 0:
            print(f"    step {steps} residual {res:.2e}", flush=True)
        if res <= STEADY_TOL or not math.isfinite(res):
            break
    f = st.marker_force(model, s, steps * dt, dt, params)
    X = st.body.markers.positions - jnp.asarray(CENTER)
    tq = jnp.where(st.body.markers.active, X[:, 0] * f[:, 1] - X[:, 1] * f[:, 0], 0.0) * st.body.weights
    t_ibm = float(jnp.sum(tq[:cap_i]))
    return abs(t_ibm) / T_EXACT - 1.0, res


def calibrate(dh, option, x0=0.3, x1=0.5, tol=2.0e-3, maxit=8):
    """Secant zero of the relative torque error in ``r_d/h``; return ``(r_d/h, error, residual)``."""
    f0, _ = torque_error(dh, option, x0)
    f1, r1 = torque_error(dh, option, x1)
    print(f"  r_d/h {x0:.4f}: torque error {f0:+.5f}\n  r_d/h {x1:.4f}: torque error {f1:+.5f}", flush=True)
    for _ in range(maxit):
        if abs(f1) < 1e-4 or f1 == f0:
            break
        x0, f0, x1 = x1, f1, x1 - f1 * (x1 - x0) / (f1 - f0)
        f1, r1 = torque_error(dh, option, x1)
        print(f"  r_d/h {x1:.4f}: torque error {f1:+.5f}", flush=True)
    return x1, f1, r1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dh", type=int, default=40, help="D/h of the calibration level (default 40)")
    ap.add_argument("--option", default="b", choices=["b", "a3", "a5"])
    ap.add_argument("--outer-on-ro", action="store_true", help="variant: outer markers on R_o (not retracted)")
    a = ap.parse_args()
    OUTER_RETRACTED = not a.outer_on_ro
    print(
        f"circular Couette, D/h = {a.dh}, option {a.option}, outer ring {'R_o + r_d' if OUTER_RETRACTED else 'R_o'}, "
        f"T_exact = {T_EXACT:.6f}",
        flush=True,
    )
    x, err, res = calibrate(a.dh, a.option)
    print(f"calibrated r_d/h = {x:.4f} (torque error {err:+.2e}, steady residual {res:.1e})")
    print(f"RETRACTION_OVER_H in src = {RETRACTION_OVER_H}; rounded calibrated value = {round(x, 2)}")

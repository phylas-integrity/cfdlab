"""ISPH exact discrete projection: divergence below tolerance (criterion P09-C04).

``ISPH.project`` solves ``A phi = b`` with ``A = -V D G`` and ``b = -V D v* / dt`` (``G`` the symmetric sum-form
gradient, ``D`` the difference divergence, ``V`` the particle volumes; Cummins and Rudman 1999) and sets ``v = v* -
dt G phi``. Algebraically ``D v = -dt (b - A phi) / V = -dt r / V``, so after the solve the divergence is bounded by
the solver residual ``r``, which the test recomputes from ``phi`` itself. The Taylor-Green field (Taylor and Green
1937) on a lattice perturbed by ``0.1 dx`` normal noise (``default_rng(0)``) is stepped with the viscous predictor
``v* = v + dt Morris(v)``, the projection and the drift ``x += dt v`` (the ``ISPHStepper`` step, with the pair list
rebuilt at each ``x_n``), and the identity and bound are asserted after every projection. The solver is
``CG`` with relative tolerance 1e-10 and absolute tolerance 1e-10 ``s_b`` (``s_b`` from ``ISPH.rhs_scale``); with a
zero absolute tolerance the pointwise criterion never converges (documented by ``test_atol_zero_does_not_converge``).

References
----------
- Cummins, S. J. and Rudman, M. (1999). An SPH projection method. J. Comput. Phys. 152, 584-607.
  doi:10.1006/jcph.1999.6246
- Taylor, G. I. and Green, A. E. (1937). Mechanism of the production of small eddies from large ones. Proc. R. Soc.
  Lond. A 158, 499-521. doi:10.1098/rspa.1937.0036
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest

from cfdlab.linalg.krylov import CG
from cfdlab.particles.cell_list import CellListSpec, neighbour_list
from cfdlab.particles.container import ParticleContainer
from cfdlab.sph.cases import taylor_green_state
from cfdlab.sph.isph import ISPH, ISPHState, isph_state
from cfdlab.sph.kernels import WendlandC2
from cfdlab.sph.operators import divergence_difference, gradient_sum, pair_geometry
from cfdlab.testing.tolerances import assert_positive, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.verification

F64 = "float64"
SOLVER_RTOL = 1.0e-10  # solver configuration of contract section 3.7 (not an assertion tolerance)
SOLVER_ATOL_FACTOR = 1.0e-10  # absolute solver tolerance = factor * s_b
SOLVER_ATOL_ZERO = 0.0
NU = 0.01
T_END = 0.1
MAX_NEIGHBOURS = 64
TAU = 2.0 * math.pi


def _spec(h: float) -> CellListSpec:
    return CellListSpec(
        lower=(0.0, 0.0),
        upper=(1.0, 1.0),
        periodic=(True, True),
        cutoff=2.0 * h,
        max_per_cell=32,
        max_neighbours=MAX_NEIGHBOURS,
        ndim=2,
    )


def _model(n: int, atol: float) -> ISPH:
    h = 2.0 / n
    return ISPH(
        kernel=WendlandC2(ndim=2),
        spec=_spec(h),
        h=h,
        nu=NU,
        eta=0.0,
        rho0=1.0,
        solver=CG(rtol=SOLVER_RTOL, atol=atol),
        cap=n * n,
    )


def _perturbed_state(n: int) -> ISPHState:
    """Taylor-Green field on the lattice perturbed by ``0.1 dx`` normal noise from ``default_rng(0)``."""
    s, x0 = taylor_green_state(n, h_ratio=2.0)
    x = x0 + 0.1 / n * jnp.asarray(np.random.default_rng(0).standard_normal(x0.shape))
    cx, sx = jnp.cos(TAU * x[:, 0]), jnp.sin(TAU * x[:, 0])
    cy, sy = jnp.cos(TAU * x[:, 1]), jnp.sin(TAU * x[:, 1])
    v = jnp.stack([-cx * sy, sx * cy], axis=-1)
    c = eqx.tree_at(lambda q: (q.positions, q.velocities), s.particles, (x, v))
    return ISPHState(particles=c, nl_overflow=s.nl_overflow)


def _geometry(model: ISPH, p: ParticleContainer) -> Any:
    nl = neighbour_list(p, model.spec)
    assert not bool(nl.overflow)
    return pair_geometry(p.positions, p.active, nl, model.spec, model.kernel, model.h)


def _abs_terms(pg: Any, vol: Any, v_star: Any, phi: Any, dt: float) -> tuple[Any, Any]:
    """Return per-particle summed magnitudes of the terms of ``A phi`` and ``b`` (contract section 2.2 scale rule)."""
    mask = pg.mask
    absg = jnp.where(mask[..., None], jnp.abs(pg.gW), 0.0)
    pj = jnp.where(mask, jnp.abs(phi)[pg.j], 0.0)
    g_abs = jnp.sum((vol[pg.j] * (jnp.abs(phi)[:, None] + pj))[..., None] * absg, axis=1)
    d_abs = jnp.sum(vol[pg.j] * jnp.sum((g_abs[pg.j] + g_abs[:, None, :]) * absg, axis=-1) * mask, axis=1)
    vj = jnp.where(mask[..., None], jnp.abs(v_star)[pg.j], 0.0)
    b_abs = jnp.sum(vol[pg.j] * jnp.sum((vj + jnp.abs(v_star)[:, None, :]) * absg, axis=-1) * mask, axis=1)
    return vol * d_abs, vol * b_abs / dt


def _assert_divergence_matches_residual(
    dv: np.ndarray, r: np.ndarray, vol: np.ndarray, dt: float, s_d: float, n_ops: int, label: str
) -> None:
    """Assert the projection identity ``D v = -dt r / V`` at round-off and ``max|D v| <= dt max|r| / min V``.

    Same helper as P09-C10 (test modules cannot import each other); the bound's only slack is ``roundoff_atol``.
    """
    assert_roundoff(float(np.max(np.abs(dv + dt * r / vol))), scale=s_d, n_ops=n_ops, dtype=F64, label=label)
    margin = dt * float(np.max(np.abs(r))) / float(np.min(vol)) + roundoff_atol(n_ops, s_d, F64)
    assert_positive([margin - float(np.max(np.abs(dv)))], scale=s_d, label=f"{label}_bound")


def _run(n: int, record_property: Any) -> None:
    h = 2.0 / n
    n_steps = math.ceil(32 * NU * T_END / h**2)
    dt = T_END / n_steps
    s = _perturbed_state(n)
    s_b = float(_model(n, SOLVER_ATOL_FACTOR).rhs_scale(s, s.particles.velocities, dt))
    model = _model(n, SOLVER_ATOL_FACTOR * s_b)
    vol = model._volumes(s)
    vol_np = np.asarray(vol)
    worst_dv = worst_res = worst_defect = worst_before = 0.0
    for k in range(n_steps):
        p = s.particles
        pg = _geometry(model, p)
        v_star = p.velocities + dt * model.explicit_rhs(s, 0.0, {}).particles.velocities
        res = model.project(s, v_star, dt)
        assert bool(res.solve.converged), f"CG did not converge at step {k}"
        b = -vol * divergence_difference(pg, vol, v_star) / dt
        a_phi = -vol * divergence_difference(pg, vol, gradient_sum(pg, vol, res.phi))
        r = np.asarray(b - a_phi)
        dv = np.asarray(divergence_difference(pg, vol, res.v))
        a_abs, b_abs = _abs_terms(pg, vol, v_star, res.phi, dt)
        s_d = float(np.max(dt * (np.asarray(a_abs) + np.asarray(b_abs)) / vol_np))
        _assert_divergence_matches_residual(dv, r, vol_np, dt, s_d, 4 * n * MAX_NEIGHBOURS, f"isph_div_n{n}_step{k}")
        worst_dv = max(worst_dv, float(np.max(np.abs(dv))))
        worst_res = max(worst_res, float(np.max(np.abs(r))))
        worst_defect = max(worst_defect, float(np.max(np.abs(dv + dt * r / vol_np))))
        worst_before = max(worst_before, float(jnp.max(jnp.abs(divergence_difference(pg, vol, v_star)))))
        x_new = p.positions + dt * res.v
        c = eqx.tree_at(lambda q: (q.positions, q.velocities), p, (x_new, res.v))
        s = ISPHState(particles=c, nl_overflow=s.nl_overflow)
    record_property("max_div_after", worst_dv)
    record_property("max_div_before", worst_before)
    record_property("max_residual", worst_res)
    record_property("max_identity_defect", worst_defect)
    record_property("s_b", s_b)
    record_property("n_steps", n_steps)
    assert worst_before > worst_dv, "the projection must reduce the divergence"


@pytest.mark.slow  # measured 19.5 s (n = 16) and 103 s (n = 32) on the loaded laptop
@pytest.mark.parametrize("n", [16, 32])
def test_projection_divergence_below_tolerance(n, record_property):
    """Projection identity ``D v = -dt r / V`` and bound ``max|D v| <= dt max|r| / min V`` (Cummins and Rudman 1999).

    After every projection of a viscous Taylor-Green step on the perturbed lattice, with ``r = b - A phi``
    recomputed from ``phi``; the only slack in the bound is the round-off allowance.
    """
    _run(n, record_property)


def test_projection_idempotent_and_conservative(record_property):
    """Projection ``P`` is idempotent, ``P P v = P v``, and conserves ``sum V v`` (``G`` is antisymmetric in ``V``).

    Cummins and Rudman (1999): the correction ``dt G phi`` has zero ``V``-weighted sum for the sum-form gradient.
    """
    n = 16
    dt = T_END / math.ceil(32 * NU * T_END / (2.0 / n) ** 2)
    s = _perturbed_state(n)
    s_b = float(_model(n, SOLVER_ATOL_FACTOR).rhs_scale(s, s.particles.velocities, dt))
    model = _model(n, SOLVER_ATOL_FACTOR * s_b)
    vol = np.asarray(model._volumes(s))
    v0 = s.particles.velocities
    r1 = model.project(s, v0, dt)
    r2 = model.project(s, r1.v, dt)
    n_cg = int(r1.solve.num_steps)
    assert n_cg > 0
    change = float(jnp.max(jnp.abs(r1.v - v0)))
    assert change > 0.0, "the first projection must change the field"
    v1 = np.asarray(r1.v)
    record_property("cg_steps", n_cg)
    assert_roundoff(
        float(jnp.max(jnp.abs(r2.v - r1.v))),
        scale=float(np.max(np.abs(v1))),
        n_ops=n_cg * n * MAX_NEIGHBOURS,
        dtype=F64,
        label="isph_idempotent",
    )
    sum_before = np.sum(vol[:, None] * np.asarray(v0), axis=0)
    sum_after = np.sum(vol[:, None] * v1, axis=0)
    scale = float(np.max(np.sum(vol[:, None] * np.abs(v1), axis=0)))
    assert_roundoff(
        float(np.max(np.abs(sum_after - sum_before))),
        scale=scale,
        n_ops=n_cg * n * MAX_NEIGHBOURS,
        dtype=F64,
        label="isph_sum_V_v",
    )


def test_atol_zero_does_not_converge(record_property):
    """Solver rule (contract section 10 item 9): CG with a zero absolute tolerance never converges here.

    On the regular lattice ``b`` is round-off (``D v = 0`` by symmetry), so the componentwise criterion
    ``|r| <= rtol |b|`` cannot be met and the step limit is reached (Hestenes and Stiefel 1952).
    """
    n = 16
    h = 2.0 / n
    model = _model(n, SOLVER_ATOL_FACTOR)
    s0, _ = taylor_green_state(n, h_ratio=2.0)
    s = isph_state(s0)
    pg = _geometry(model, s.particles)
    vol = model._volumes(s)
    dt = T_END / 3

    def apply_a(phi: Any) -> Any:
        return -vol * divergence_difference(pg, vol, gradient_sum(pg, vol, phi))

    b = -vol * divergence_difference(pg, vol, s.particles.velocities) / dt
    op = lx.FunctionLinearOperator(
        apply_a,
        jax.ShapeDtypeStruct(b.shape, b.dtype),
        tags=(lx.symmetric_tag, lx.positive_semidefinite_tag),
    )
    sol = CG(rtol=SOLVER_RTOL, atol=SOLVER_ATOL_ZERO, throw=False).solve(op, b)
    record_property("rhs_norm", float(jnp.max(jnp.abs(b))))
    record_property("residual_norm", float(sol.residual_norm))
    assert h > 0.0
    assert not bool(sol.converged)

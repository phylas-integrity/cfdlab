"""Exact incompressible solutions on the wall-bounded MAC model (criterion P05-C03).

Plane Poiseuille flow (a quadratic profile driven by a body force between no-slip walls) and plane Couette flow
(linear profile under a moving lid) are steady solutions that the MAC model with the order-4 staggered wall
closure reproduces to round-off (the closure is exact on quadratics; Couette also with order 2); the order-2
closure is not exact on Poiseuille (negative control for decision 4). Kovasznay (1948) flow with inflow data on
all four sides and Stokes' first problem (Stokes 1851, the impulsively started wall, ``u = erfc(y / 2 sqrt(nu t))``)
converge at design order 2 in space under SSPRK3 (Shu and Osher 1988). Contract docs/design/phase-05.md section
10, P05-C03; order assertions use ``n_ops_hint = N_steps(finest) x 4 x c`` with ``c = 40 + 4 ceil(log2 N_cells)
+ 8``. No reference-registry key is used.

References
----------
- Kovasznay, L. I. G. (1948). Laminar flow behind a two-dimensional grid. Math. Proc. Cambridge Philos. Soc. 44,
  58-62. doi:10.1017/S0305004100023999
- Harlow, F. H. and Welch, J. E. (1965). Numerical calculation of time-dependent viscous incompressible flow
  of fluid with free surface. Physics of Fluids 8, 2182-2189. doi:10.1063/1.1761178
- Shu, C.-W. and Osher, S. (1988). Efficient implementation of essentially non-oscillatory shock-capturing
  schemes. J. Comput. Phys. 77, 439-471. doi:10.1016/0021-9991(88)90177-5
- Stokes, G. G. (1851). On the effect of the internal friction of fluids on the motion of pendulums. Trans.
  Cambridge Philos. Soc. 9, part II, 8-106 (no DOI).
"""

import math

import jax
import jax.numpy as jnp
import pytest

from cfdlab.bc.ghost import Inflow, NoSlip, Periodic
from cfdlab.bc.staggered import StaggeredVelocityBC
from cfdlab.core.interfaces import Case
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.base import ConstantBodyForce
from cfdlab.incompressible.mac_model import MACNavierStokes
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.testing.invariants import run_case
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff, roundoff_atol
from cfdlab.time.ssp import SSPRK3
from cfdlab.verification.exact.incompressible import couette, kovasznay, on_faces, poiseuille, stokes_first_problem

pytestmark = pytest.mark.verification

F64 = "float64"
NU = 0.1
NEGATIVE_FACTOR = 1000.0  # the order-2 closure must miss Poiseuille by this many round-off tolerances
OPS_PER_RHS = 40  # section 10: dependent chain of one right-hand side before the solve
EXACT_STEPS = 200
KOVASZNAY_RE = 40.0
STOKES_NU = 0.01
STOKES_T0 = 0.25


def _model(shape, lower, upper, periodic, rules, order, forcing=()):
    """MAC model with ``StaggeredVelocityBC(rules, order)`` and the FFT/DCT pressure solve."""
    g = StaggeredGrid(shape=shape, lower=lower, upper=upper, periodic=periodic, halo=max(1, order // 2))
    bc = StaggeredVelocityBC(rules=rules, order=order)
    pb = poisson_problem_for(g)
    proj = MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))
    return MACNavierStokes(grid=g, bc=bc, projection=proj, forcing=forcing, form="skew")


def _channel(ny, order, lid=0.0, forcing=()):
    """Periodic ``x`` (``nx = 8``) on ``[0, 1]^2``; no-slip walls at ``y = 0`` and ``y = 1`` (lid speed ``lid``)."""
    rules = ((Periodic(), Periodic()), (NoSlip((0.0, 0.0)), NoSlip((lid, 0.0))))
    return _model((8, ny), (0.0, 0.0), (1.0, 1.0), (True, False), rules, order, forcing)


def _c(grid):
    """``c = 40 + 4 ceil(log2 N_cells) + 8`` (section 10 order-test policy)."""
    return OPS_PER_RHS + 4 * math.ceil(math.log2(math.prod(grid.shape))) + 8


def _objective(s):
    """Sum of squares of every state leaf (the ``Case`` objective; unused by these order tests)."""
    leaves = jax.tree.leaves(s)
    total = jnp.sum(leaves[0] * leaves[0])
    for x in leaves[1:]:
        total = total + jnp.sum(x * x)
    return total


def _run_exact(m, fn, params):
    """Start at the exact steady field and take ``EXACT_STEPS`` SSPRK3 steps of ``dt = 0.2 h^2 / nu``."""
    h = m.grid.spacing[1]
    s0 = on_faces(fn, m.grid, 0.0, params)
    dt = 0.2 * h * h / params["nu"]
    return run_case(Case(m, SSPRK3(), s0, params, dt, EXACT_STEPS, _objective)), s0


def _poiseuille_params():
    return {"nu": NU, "force": (1.0, 0.0)}


@pytest.mark.parametrize("ny", [8, 16, 32])
def test_poiseuille_exact(ny):
    """Plane Poiseuille flow ``u = G y (1 - y) / (2 nu)`` is a steady solution of the order-4 MAC model.

    ``0 = nu u'' + G`` holds discretely because the three-point Laplacian and the order-4 wall closure are exact on
    quadratics. 200 SSPRK3 steps of ``dt = 0.2 h^2 / nu`` from the exact profile: ``assert_array_roundoff(u,
    exact, n_ops = 200 ops_per_step)`` (scale ``max u`` = 1.230 to 1.249) and ``max |v|`` at round-off with the
    same scale. Contract: 0.0 for ``u`` and ``v`` (bitwise).
    """
    params = _poiseuille_params()
    m = _channel(ny, 4, forcing=(ConstantBodyForce(),))
    (u, v), (u0, _) = _run_exact(m, poiseuille, params)
    n_ops = EXACT_STEPS * m.ops_per_step()
    assert_array_roundoff(u, u0, n_ops=n_ops, dtype=F64, label=f"poiseuille_u_ny{ny}")
    scale = float(jnp.max(jnp.abs(u0)))
    assert_roundoff(float(jnp.max(jnp.abs(v))), scale=scale, n_ops=n_ops, dtype=F64, label=f"poiseuille_v_ny{ny}")


def test_poiseuille_order2_closure_not_exact():
    """Negative control (decision 4): the order-2 wall closure is not exact on the Poiseuille quadratic.

    Same runs as ``test_poiseuille_exact`` with ``order = 2``: ``max |u - exact|`` exceeds ``1000 roundoff_atol(200
    ops_per_step, max u)`` at every ``ny``. Contract: 1.95e-2, 4.75e-3, 1.17e-3.
    """
    params = _poiseuille_params()
    for ny in (8, 16, 32):
        m = _channel(ny, 2, forcing=(ConstantBodyForce(),))
        (u, _), (u0, _) = _run_exact(m, poiseuille, params)
        bad = float(jnp.max(jnp.abs(u - u0)))
        tol = roundoff_atol(EXACT_STEPS * m.ops_per_step(), float(jnp.max(jnp.abs(u0))), F64)
        assert bad > NEGATIVE_FACTOR * tol, (ny, bad, tol)


@pytest.mark.parametrize("order", [2, 4])
def test_couette_exact(order):
    """Plane Couette flow ``u = U y`` under the lid ``NoSlip((1, 0))`` is a steady solution of the MAC model.

    Linear profiles are reproduced by the three-point Laplacian and by both wall closures. 200 SSPRK3 steps of
    ``dt = 0.2 h^2 / nu`` on ``ny = 16`` from the exact profile: ``u`` and ``max |v|`` at round-off with scale
    ``max u``. Contract: 0.0 for both orders.
    """
    params = {"nu": NU, "U": 1.0}
    m = _channel(16, order, lid=1.0)
    (u, v), (u0, _) = _run_exact(m, couette, params)
    n_ops = EXACT_STEPS * m.ops_per_step()
    assert_array_roundoff(u, u0, n_ops=n_ops, dtype=F64, label=f"couette_u_order{order}")
    scale = float(jnp.max(jnp.abs(u0)))
    assert_roundoff(float(jnp.max(jnp.abs(v))), scale=scale, n_ops=n_ops, dtype=F64, label=f"couette_v_order{order}")


def _kovasznay_profile(x, t, params):
    """Inflow data ``(u, v)`` of Kovasznay flow at face points ``x`` (last axis the coordinates)."""
    u, v, _ = kovasznay(x[..., 0], x[..., 1], t, params)
    return jnp.stack((u, v), axis=-1)


def _kovasznay_model(k):
    """``[-0.5, 1] x [-0.5, 1.5]`` with ``h = 1/k`` and Kovasznay inflow on all four sides, order 4."""
    side = Inflow(profile=_kovasznay_profile)
    rules = ((side, side), (side, side))
    return _model((3 * k // 2, 2 * k), (-0.5, -0.5), (1.0, 1.5), (False, False), rules, 4)


def _kovasznay_level(k, params):
    """Return the max MAC-point error at ``T = 1``, ``max |exact|``, the step count and the removed-mean check."""
    m = _kovasznay_model(k)
    h = 1.0 / k
    n_steps = math.ceil(1.0 / min(0.16 * h, 0.2 * h * h / params["nu"]))
    s0 = m.bc.apply_normal(on_faces(kovasznay, m.grid, 0.0, params), m.grid, 0.0, params)
    final = run_case(Case(m, SSPRK3(), s0, params, 1.0 / n_steps, n_steps, _objective))
    err = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(final, s0, strict=True))
    ref = max(float(jnp.max(jnp.abs(b))) for b in s0)
    # Removed mean of the pressure right-hand side b = -D u (projection.py): the net boundary flux over the area.
    removed_mean = float(jnp.mean(-m.projection.divergence(s0)))
    u, v = s0
    area = 1.5 * 2.0
    flux_abs = h * float(jnp.sum(jnp.abs(u[0]) + jnp.abs(u[-1])) + jnp.sum(jnp.abs(v[:, 0]) + jnp.abs(v[:, -1])))
    n_boundary = 2 * u.shape[1] + 2 * v.shape[0]
    return err, ref, n_steps, (removed_mean, flux_abs / area, n_boundary), m


@pytest.mark.slow
def test_kovasznay_order():
    """Kovasznay (1948) flow at ``Re = 40`` with inflow data on all sides: MAC error O(h^2) at ``T = 1``.

    Start from the exact field, SSPRK3 with ``dt = T / ceil(T / min(0.16 h, 0.2 h^2 / nu))``, ``h = 1/k``,
    ``k = 16, 32, 64`` (grids 24 x 32 to 96 x 128); ``reference_abs = max |exact|`` (2.58). The boundary data are
    compatible, so the removed mean of ``b = -D u`` is round-off: ``assert_roundoff(removed_mean, scale = sum over
    boundary faces of |u.n| h / area, n_ops = N_boundary_faces)``. Contract: errors 1.720e-2, 4.366e-3, 1.097e-3
    (local 1.978, 1.993), floor 6.1e-8 (512 steps at k = 64); means 4.2e-17, -3.2e-17, -3.2e-17 at scale 1.489.
    """
    params = {"Re": KOVASZNAY_RE, "nu": 1.0 / KOVASZNAY_RE}
    hs, errs, refs = [], [], []
    for k in (16, 32, 64):
        err, ref, n_steps, (mean, scale, n_b), m = _kovasznay_level(k, params)
        assert_roundoff(mean, scale=scale, n_ops=n_b, dtype=F64, label=f"kovasznay_removed_mean_k{k}")
        hs.append(1.0 / k)
        errs.append(err)
        refs.append(ref)
    assert_convergence_order(
        hs, errs, expected=2.0, reference_abs=max(refs), label="kovasznay", n_ops_hint=n_steps * 4 * _c(m.grid)
    )


@pytest.mark.slow
def test_stokes_first_problem_order():
    """Stokes' first problem ``u = erfc(y / (2 sqrt(nu t)))`` under an impulsively moved wall: MAC error O(h^2).

    Periodic ``x`` (``nx = 4``), wall ``y = 0`` with ``NoSlip((1, 0))``, wall at rest at ``y = 1``, ``nu = 0.01``,
    order 4; start at ``t0 = 0.25`` from the exact profile, SSPRK3 with ``dt = 0.75 / ceil(0.75 / (0.25 h^2 /
    nu))`` to ``T = 1`` (``erfc(5) = 1.5e-12`` at the far wall); ``ny = 32, 64, 128``, ``reference_abs = 1``.
    Contract: 1.620e-3, 4.183e-4, 1.050e-4 (local 1.954, 1.994), floor 1.8e-8.
    """
    params = {"nu": STOKES_NU, "U": 1.0}
    rules = ((Periodic(), Periodic()), (NoSlip((1.0, 0.0)), NoSlip((0.0, 0.0))))
    hs, errs = [], []
    for ny in (32, 64, 128):
        m = _model((4, ny), (0.0, 0.0), (1.0, 1.0), (True, False), rules, 4)
        h = 1.0 / ny
        n_steps = math.ceil((1.0 - STOKES_T0) / (0.25 * h * h / STOKES_NU))
        s0 = m.bc.apply_normal(on_faces(stokes_first_problem, m.grid, STOKES_T0, params), m.grid, 0.0, params)
        final = run_case(Case(m, SSPRK3(), s0, params, (1.0 - STOKES_T0) / n_steps, n_steps, _objective))
        exact = on_faces(stokes_first_problem, m.grid, 1.0, params)
        errs.append(max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(final, exact, strict=True)))
        hs.append(h)
    assert_convergence_order(
        hs, errs, expected=2.0, reference_abs=1.0, label="stokes_first_problem", n_ops_hint=n_steps * 4 * _c(m.grid)
    )

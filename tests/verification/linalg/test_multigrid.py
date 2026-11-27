"""Criterion P02-C08: geometric multigrid V-cycle factor < 0.15 and h-independent over 4 levels.

Law: two-grid analysis bounds the multigrid convergence factor independently of the mesh width ``h``
(Brandt 1977; Briggs, Henson and McCormick 2000, ch. 4; Trottenberg, Oosterlee and Schuller 2001, section 2.4).
The asymptotic factor is estimated by a normalized power iteration on the error propagator ``e -> cycle_once(e, 0)``
(contract phase-02 section 10, P02-C08). The bound 0.15 is the criterion text (no registry key).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.multigrid import MultigridSolver
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.verification

LEVELS = (32, 64, 128, 256)
N_CYCLES = 20
VCYCLE_BOUND = 0.15
RHO_CONVERGED = 0.02
H_INDEPENDENCE_RATIO = 1.5
REQUESTED_RTOL = 1.0e-10
REQUESTED_ATOL = 0.0
SOLVE_CYCLE_LIMIT = math.ceil(math.log(1.0e-10) / math.log(VCYCLE_BOUND)) + 2  # 15
JACOBI_WEIGHT = 0.8
BCS = ("dirichlet", "neumann")


def _problem(n, bc):
    grid = UniformGrid(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    return PoissonProblem(grid=grid, kinds=((bc, bc), (bc, bc)), sigma=0.0)


def _solver(problem, cycle="V", smoother="rbgs", pre=2, post=2, max_cycles=SOLVE_CYCLE_LIMIT, throw=True):
    return MultigridSolver(
        problem=problem,
        cycle=cycle,
        smoother=smoother,
        pre_sweeps=pre,
        post_sweeps=post,
        jacobi_weight=JACOBI_WEIGHT,
        coarsest=2,
        rtol=REQUESTED_RTOL,
        atol=REQUESTED_ATOL,
        max_cycles=max_cycles,
        throw=throw,
    )


def _power_iteration(solver, n, bc):
    """Return ``rho_0 .. rho_19``: ``rho_k = max |cycle_once(e_k, 0)|`` with ``e_{k+1}`` the normalized output."""
    cycle = jax.jit(solver.cycle_once)
    e = jax.random.normal(jax.random.key(0), (n, n), jnp.float64)
    if bc == "neumann":
        e = e - jnp.mean(e)
    zero = jnp.zeros((n, n), jnp.float64)
    rhos = []
    for _ in range(N_CYCLES):
        out = cycle(e, zero)
        rho = float(jnp.max(jnp.abs(out)))
        rhos.append(rho)
        e = out / rho
    return rhos


def _assert_factor(rhos, label):
    """Assert estimate convergence and the conservative bound.

    Estimate convergence ``|rho_19 - rho_18| <= RHO_CONVERGED rho_19`` and the conservative bound ``rho_19 (1 +
    RHO_CONVERGED) < VCYCLE_BOUND``, both as non-negative excesses at round-off (scale 1, n_ops 1).
    """
    r17, r18, r19 = rhos[17], rhos[18], rhos[19]
    tag = f"{label}:rho17={r17:.4f},rho18={r18:.4f},rho19={r19:.4f}"
    assert_roundoff(
        max(abs(r19 - r18) - RHO_CONVERGED * r19, 0.0), scale=1.0, n_ops=1, dtype="float64", label=f"{tag}:converged"
    )
    assert_roundoff(
        max(r19 * (1.0 + RHO_CONVERGED) - VCYCLE_BOUND, 0.0), scale=1.0, n_ops=1, dtype="float64", label=tag
    )
    return r19


@pytest.mark.slow
@pytest.mark.parametrize("bc", BCS)
def test_vcycle_factor(bc):
    """P02-C08: V(2,2) red-black factor below 0.15 and h-independent.

    P02-C08: V(2,2) with red-black Gauss-Seidel has an asymptotic factor below 0.15 at n = 32, 64, 128, 256 and is
    h-independent: ``max_n rho_19 / min_n rho_19 <= 1.5`` over all four levels (two-grid analysis bounds the factor
    independently of ``h``; Brandt 1977; Trottenberg, Oosterlee and Schuller 2001, section 2.4).
    """
    factors = []
    for n in LEVELS:
        rhos = _power_iteration(_solver(_problem(n, bc)), n, bc)
        factors.append(_assert_factor(rhos, f"mg.{bc}.n{n}"))
    spread = max(factors) / min(factors)
    assert_roundoff(
        max(spread - H_INDEPENDENCE_RATIO, 0.0),
        scale=1.0,
        n_ops=1,
        dtype="float64",
        label=f"mg.{bc}:spread={spread:.3f}",
    )


VARIANTS = {
    "W11_rbgs": {"cycle": "W", "pre": 1, "post": 1},
    "F11_rbgs": {"cycle": "F", "pre": 1, "post": 1},
    "F22_rbgs": {"cycle": "F", "pre": 2, "post": 2},
    "V33_jacobi": {"smoother": "jacobi", "pre": 3, "post": 3},
}


@pytest.mark.slow
@pytest.mark.parametrize("bc", BCS)
@pytest.mark.parametrize("config", list(VARIANTS))
def test_cycle_variants_factor(config, bc):
    """P02-C08: the W, F and Jacobi cycle variants stay below 0.15.

    W(1,1), F(1,1), F(2,2) red-black Gauss-Seidel and V(3,3) weighted Jacobi (weight 4/5) also stay below 0.15 at
    all four levels (Trottenberg, Oosterlee and Schuller 2001, section 2.4; Briggs, Henson and McCormick 2000, ch.
    4).
    """
    for n in LEVELS:
        rhos = _power_iteration(_solver(_problem(n, bc), **VARIANTS[config]), n, bc)
        r17, r18, r19 = rhos[17], rhos[18], rhos[19]
        assert_roundoff(
            max(r19 - VCYCLE_BOUND, 0.0),
            scale=1.0,
            n_ops=1,
            dtype="float64",
            label=f"mg.{config}.{bc}.n{n}:rho17={r17:.4f},rho18={r18:.4f},rho19={r19:.4f}",
        )


@pytest.mark.slow
@pytest.mark.parametrize("bc", BCS)
def test_mg_solver_reaches_tolerance(bc):
    """P02-C08: the solver reaches rtol 1e-10 within the factor-implied cycles.

    ``MultigridSolver.solve`` at n = 128 meets ``max |b - A x| <= atol + rtol max |b|`` with relative tolerance
    1e-10 in at most
    ``ceil(log(1e-10) / log(0.15)) + 2 = 15`` cycles, the count implied by the gated factor (Brandt 1977). Defect
    form of P02-C07: scale ``max(|A||x| + |b|)``, n_ops = 6.
    """
    n = 128
    p = _problem(n, bc)
    b = jax.random.normal(jax.random.key(1), (n, n), jnp.float64)
    if bc == "neumann":
        b = b - jnp.mean(b)
    solver = _solver(p, throw=False)
    sol = jax.jit(lambda rhs: solver.solve(p.operator(jnp.float64), rhs))(b)
    x = sol.value
    r = np.asarray(b - p.apply(x))
    bmax = float(jnp.max(jnp.abs(b)))
    defect = max(float(np.max(np.abs(r))) - (REQUESTED_ATOL + REQUESTED_RTOL * bmax), 0.0)
    scale = float(jnp.max(p.apply_abs(x) + jnp.abs(b)))
    assert_roundoff(
        defect, scale=scale, n_ops=6, dtype="float64", label=f"mg.solve.{bc}.n{n}:cycles={int(sol.num_steps)}"
    )
    assert bool(sol.converged)
    assert int(sol.num_steps) <= SOLVE_CYCLE_LIMIT

"""P11-C05: the unrolled pseudo-time gradient converges to the implicit-function-theorem gradient of the steady state.

Law: the derivative of a convergent fixed-point iteration converges to the implicit-function-theorem derivative of
the fixed point, geometrically with the iteration's contraction factor (Christianson 1994,
doi:10.1080/10556789408805572; Gilbert 1992, doi:10.1080/10556789208805503; contract section 3.5). For an explicit
Runge-Kutta map with stability function ``R`` the iterate's derivative tends to ``-F_s^{-1} F_p`` with the factor
``rho(R(dt F_s)) < 1``.

Problem (contract section 8 P11-C05): Bratu with a source, ``F(u; lam, f) = A u - lam e^u - f``, ``A = -Lap_h``
(``PoissonProblem``, cell-centered, homogeneous Dirichlet) on ``8 x 8`` cells of ``[0, 1]^2`` through
``cfdlab.testing.problems.bratu_residual`` minus ``f``; ``lam = 1``, ``f0(x, y) = sin(pi x) (1 + y)``; parameters
``p = (lam, f)`` (65 reals); ``J(u) = mean(u^2) + mean(u x)``. The model is the test-local final
``_BratuPseudoTime`` with ``explicit_rhs = -F`` and ``implicit_rhs = 0``; its key is not registered (contract
decision 5, the Phase 07 ``_OperatorModel`` precedent). Every gradient is the ragged pytree ``(dJ/dlam, dJ/df)``
and is raveled with ``jax.flatten_util.ravel_pytree`` to one 65-vector before any comparison (section 17 gap 3).
"""

from collections import Counter
from math import ceil
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from cfdlab.adjoint.checkpoint import TwoLevel
from cfdlab.adjoint.steady_ift import model_residual, pseudo_time_state, steady_state
from cfdlab.adjoint.taylor import select_h0, step_sequence, taylor_remainders
from cfdlab.core.interfaces import AbstractModel, SolverMetadata
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.testing.fixtures import RK4
from cfdlab.testing.jaxprs import backward_jaxpr, primitive_counts
from cfdlab.testing.problems import bratu_residual, bratu_residual_scale
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_exponential_convergence,
    assert_positive,
    assert_roundoff,
    assert_taylor_slopes,
)

pytestmark = pytest.mark.ad

N = 8  # cells per axis
M = N * N  # unknowns
NEWTON_TOL = 1.0e-11  # Phase 02 P02-C11 configuration (solver setting, not an assertion tolerance)
MU_MAX = 510.91  # largest eigenvalue of F_u at the root (contract section 8 P11-C05, NumPy eigvals of jacfwd)
DT0 = 2.5 / MU_MAX  # 4.893e-3: dt mu_max <= 2.5 inside the RK4 real stability interval 2.785
SEGMENT = 16  # TwoLevel(16) segment; n_steps is a multiple of it
T_LEVELS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
N_STEPS_CONTRACT = (64, 112, 160, 208, 256, 320)
T_LONG = 2.0
N_LONG_CONTRACT = 416
OPS_PER_STEP = 64 * M  # RK4: 4 stages x 16 operations per cell (stencil, exponential, update), 64 cells
STENCIL_OPS = 16  # residual operations per cell
G_REF = 3.19e-2  # max |b_ift| (contract measurement), the reference magnitude of the exponential fit
D = "dirichlet"

_META = SolverMetadata(
    key="test.bratu_pseudo_time_8x8",
    family="toy",
    equations="du/dtau=-(A u - lam e^u - f)",
    ad_modes=frozenset(),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)


class _BratuPseudoTime(AbstractModel[Any]):
    """Final test model ``du/dtau = -F(u; lam, f)`` with ``F = A u - lam e^u - f``."""

    metadata: ClassVar[SolverMetadata] = _META
    problem: PoissonProblem

    def explicit_rhs(self, s, t, params):
        """Return ``-F(s; lam, f)``."""
        lam, f = params
        return -(bratu_residual(s, lam, self.problem) - f)

    def implicit_rhs(self, s, t, params):
        """Return zeros (pure explicit pseudo time)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        """Return ``2.5 / mu_max`` (the tests set ``dt`` themselves)."""
        return jnp.asarray(DT0, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: no conserved total."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return ``64 N^2`` (RK4: 4 stages, 16 operations per cell)."""
        return OPS_PER_STEP


def _problem() -> PoissonProblem:
    grid = UniformGrid(shape=(N, N), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    return PoissonProblem(grid=grid, kinds=((D, D), (D, D)), sigma=0.0)


PROBLEM = _problem()
MODEL = _BratuPseudoTime(PROBLEM)
XY = PROBLEM.grid.coordinates("cell")  # (N, N, 2)
ZEROS = jnp.zeros((N, N))


def _params() -> tuple[jax.Array, jax.Array]:
    f0 = jnp.sin(jnp.pi * XY[..., 0]) * (1.0 + XY[..., 1])
    return (jnp.asarray(1.0), f0)


def _newton() -> NewtonSolver:
    return NewtonSolver(
        rtol=NEWTON_TOL,
        atol=NEWTON_TOL,
        max_steps=50,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=True,
    )


def _J(u: jax.Array) -> jax.Array:
    """Quantity of interest ``J(u) = mean(u^2) + mean(u x)``."""
    return jnp.mean(u**2) + jnp.mean(u * XY[..., 0])


def _n_steps(t_final: float) -> int:
    """Schedule ``n_steps = 16 ceil(T / (16 dt0))`` (so ``dt mu_max <= 2.5``)."""
    return SEGMENT * ceil(t_final / (SEGMENT * DT0))


def _loss_ift(p: Any) -> jax.Array:
    return _J(steady_state(MODEL, ZEROS, p, _newton()))


def _loss_pseudo(p: Any, t_final: float) -> jax.Array:
    n = _n_steps(t_final)
    s = pseudo_time_state(MODEL, RK4(), ZEROS, p, dt=t_final / n, n_steps=n, policy=TwoLevel(SEGMENT))
    return _J(s)


def _grad_ift() -> jax.Array:
    """Raveled IFT gradient ``b_ift`` (65-vector)."""
    return ravel_pytree(jax.jit(jax.grad(_loss_ift))(_params()))[0]


def _grad_pseudo(t_final: float) -> jax.Array:
    """Raveled unrolled pseudo-time gradient ``b_T`` (65-vector)."""
    return ravel_pytree(jax.jit(jax.grad(lambda q: _loss_pseudo(q, t_final)))(_params()))[0]


# Call wrappers that only group equations (equinox filter_jit, jax.jit, custom_jvp of the implicit adjoint);
# "top level" means the jaxpr with these inlined, as in P02-C11 (tests/ad/test_implicit_solves.py).
TRANSPARENT = frozenset({"jit", "pjit", "closed_call", "core_call", "custom_jvp_call", "custom_vjp_call"})


def _sub_jaxprs(value: Any) -> list[Any]:
    """Jaxprs held in one equation parameter (also inside lists and tuples)."""
    if hasattr(value, "eqns") or hasattr(value, "jaxpr"):
        return [value]
    if isinstance(value, (list, tuple)):
        return [s for item in value for s in _sub_jaxprs(item)]
    return []


def _top_level_counts(jaxpr: Any) -> Counter[str]:
    """Count primitives of ``jaxpr`` with the TRANSPARENT call wrappers inlined (no other recursion)."""
    out: Counter[str] = Counter()
    for eqn in getattr(jaxpr, "jaxpr", jaxpr).eqns:
        name = str(eqn.primitive.name)
        if name in TRANSPARENT:
            for value in eqn.params.values():
                for sub in _sub_jaxprs(value):
                    out += _top_level_counts(sub)
        else:
            out[name] += 1
    return out


def test_problem_setup():
    """Newton root of F at round-off (Kelley 2003); -F_u stable with dt0 mu_max = 2.5 inside RK4's interval 2.785.

    Also checks the pre-registered schedule ``n_steps = 16 ceil(T / (16 dt0))`` against the contract's counts.
    """
    assert tuple(_n_steps(t) for t in T_LEVELS) == N_STEPS_CONTRACT
    assert _n_steps(T_LONG) == N_LONG_CONTRACT
    p = _params()
    s_star = steady_state(MODEL, ZEROS, p, _newton())
    res = model_residual(MODEL)(s_star, p)
    scale = bratu_residual_scale(s_star, 1.0, PROBLEM) + float(jnp.max(jnp.abs(p[1])))
    print(f"root residual {float(jnp.max(jnp.abs(res))):.3e}, scale {scale:.3e}")
    assert_roundoff(
        float(jnp.max(jnp.abs(res))), scale=scale, n_ops=STENCIL_OPS, dtype="float64", label="p11c05.root_residual"
    )
    jac = np.asarray(jax.jacfwd(lambda u: model_residual(MODEL)(u, p))(s_star)).reshape(M, M)
    mu = -np.linalg.eigvals(jac)  # jac is d(-F)/du, so mu are the eigenvalues of F_u (stable when Re mu > 0)
    mu_re, mu_im = np.real(mu), np.imag(mu)
    print(f"spectrum of F_u: {mu_re.min():.4f} to {mu_re.max():.4f}, max |imag| {np.abs(mu_im).max():.2e}")
    assert_positive(mu_re, scale=float(mu_re.max()), label="p11c05.spectrum_stable")
    assert_positive([2.785 - DT0 * float(mu_re.max())], scale=2.785, label="p11c05.rk4_stability")


def test_taylor_ift_gradient():
    """Taylor's theorem for ``J o steady_state`` on the raveled 65-vector: r0 = O(h), r1 = O(h^2) with ``b_ift``.

    Start from ``adjoint.taylor.select_h0`` (first ladder rung with ``h0 |dJ| / r1 >= 10``, Phase 06 amendment 9).
    """
    flat, unravel = ravel_pytree(_params())
    jfun = jax.jit(lambda x: _loss_ift(unravel(x)))
    d = jax.random.normal(jax.random.key(0), flat.shape, flat.dtype)
    dj = float(jnp.vdot(_grad_ift(), d))
    h0 = select_h0(jfun, flat, d, dj)
    rec = taylor_remainders(jfun, flat, d, dj, step_sequence(h0))
    print(f"J = {rec.j0:.6e}, dJ = {dj:.6e}, h0 = {h0:.0e}, start ratio {rec.start_ratio:.2f}, r1 = {rec.r1}")
    assert_positive([rec.start_ratio - 10.0], scale=10.0, label="p11c05.taylor.start_ratio")
    assert_taylor_slopes(rec.hs, rec.r0, rec.r1, scale=abs(rec.j0), label="p11c05.taylor")


@pytest.mark.slow
def test_unrolled_converges_to_ift():
    """Christianson (1994): ``e_k = max |b_T - b_ift|`` decays exponentially in pseudo time T (six levels).

    ``b`` is the ``ravel_pytree`` 65-vector of ``(dJ/dlam, dJ/df)``; RK4 with ``TwoLevel(16)``.
    """
    b_ift = _grad_ift()
    errs = []
    for t_final in T_LEVELS:
        b_t = _grad_pseudo(t_final)
        assert b_t.shape == b_ift.shape == (M + 1,)
        errs.append(float(jnp.max(jnp.abs(b_t - b_ift))))
    rates = [-np.log(errs[k + 1] / errs[k]) / (T_LEVELS[k + 1] - T_LEVELS[k]) for k in range(len(errs) - 1)]
    fit = np.polyfit(np.asarray(T_LEVELS), np.log(np.asarray(errs)), 1)
    print(f"max|b_ift| = {float(jnp.max(jnp.abs(b_ift))):.4e}, dJ/dlam = {float(b_ift[0]):.12e}")
    resid = np.log(np.asarray(errs)) - np.polyval(fit, np.asarray(T_LEVELS))
    r2 = 1.0 - float(np.sum(resid**2)) / float(np.sum((np.log(errs) - np.mean(np.log(errs))) ** 2))
    print(f"e_k = {[f'{e:.3e}' for e in errs]}; local rates {[f'{r:.2f}' for r in rates]}")
    print(f"fitted rate {-fit[0]:.3f} per unit time (mu_min = 18.34), R^2 = {r2:.5f}")
    assert_exponential_convergence(
        ns=np.asarray(T_LEVELS), errs=errs, reference_abs=G_REF, label="p11c05.unrolled_to_ift"
    )


def test_long_pseudo_time_equals_ift():
    """Christianson (1994): at T = 2 (416 RK4 steps) the unrolled gradient equals ``b_ift`` at round-off.

    The geometric bound ``e^{-mu_min T}`` (about 1.2e-16) is below the round-off floor; the scale is ``max |b_ift|``.
    """
    b_ift = _grad_ift()
    b_t = _grad_pseudo(T_LONG)
    print(
        f"T = 2: max|b_T - b_ift| = {float(jnp.max(jnp.abs(b_t - b_ift))):.3e}, max|b_ift| = "
        f"{float(jnp.max(jnp.abs(b_ift))):.3e}"
    )
    assert b_t.shape == b_ift.shape == (M + 1,)
    assert_array_roundoff(
        b_t, b_ift, n_ops=N_LONG_CONTRACT * OPS_PER_STEP, dtype="float64", label="p11c05.long_pseudo_time"
    )


def test_implicit_backward_has_no_unrolled_loop():
    """Implicit differentiation (P02-C11 rule): the backward jaxpr of ``J o steady_state`` has no top-level scan.

    Its single top-level ``while`` is the forward Newton loop (equal to the forward-only jaxpr's count), so the
    gradient is one adjoint linear solve; the pseudo-time backward pass by contrast holds the unrolled scan.
    """
    p = _params()
    top = _top_level_counts(backward_jaxpr(_loss_ift, p))
    forward = _top_level_counts(jax.make_jaxpr(_loss_ift)(p))
    nested = primitive_counts(backward_jaxpr(_loss_ift, p))
    pseudo = _top_level_counts(backward_jaxpr(lambda q: _loss_pseudo(q, T_LEVELS[0]), p))
    keys = ("while", "scan", "linear_solve", "custom_linear_solve")
    print(
        f"steady_state backward top { ({k: top[k] for k in keys}) }, forward top { ({k: forward[k] for k in keys}) }, "
        f"recursive { ({k: nested[k] for k in keys}) }; pseudo-time backward top { ({k: pseudo[k] for k in keys}) }"
    )
    assert top["scan"] == 0
    assert top["while"] == forward["while"] == 1
    assert top["linear_solve"] == 1  # the adjoint solve; the forward Newton solves sit inside the while loop
    assert nested["scan"] == 0
    assert pseudo["scan"] >= 1

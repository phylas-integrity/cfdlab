"""Unit tests for cfdlab.adjoint.steady_ift (Phase 11 contract section 3.5, build step 7).

Problem: Bratu with a source, ``F(u; lam, f) = A u - lam e^u - f`` with ``A = -Lap_h`` (``PoissonProblem``,
cell-centered, homogeneous Dirichlet) on ``4 x 4`` cells of ``[0, 1]^2``, ``lam = 1``, ``f = sin(pi x) (1 + y)``,
through ``cfdlab.testing.problems.bratu_residual`` minus ``f``. The test-local final model ``_BratuPseudoTime`` has
``explicit_rhs = -F`` and ``implicit_rhs = 0`` (``split=True`` moves ``lam e^u + f`` to ``implicit_rhs``); its key is
not registered (contract section 8 P11-C05, the Phase 07 ``_OperatorModel`` precedent).

Laws checked: the one Newton step from ``u = 0`` is ``(A - lam I)^{-1} (lam + f)`` with ``A`` assembled by hand from
the 5-point stencil; the implicit function theorem ``ds*/dp = -F_s^{-1} F_p`` (Kelley 2003,
doi:10.1137/1.9780898718898) against the dense formula with ``F_s`` and ``F_p`` from ``jax.jacfwd`` of the residual;
Taylor's theorem for ``J o steady_state``; and the convergence of the pseudo-time state and its unrolled gradient to
the root and the IFT gradient (Christianson 1994, doi:10.1080/10556789408805572).
"""

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from jax.test_util import check_grads

from cfdlab.adjoint.checkpoint import Recursive, TwoLevel, Unrolled
from cfdlab.adjoint.steady_ift import model_residual, pseudo_time_state, steady_state
from cfdlab.core.interfaces import AbstractModel, SolverMetadata
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.nonlinear.linearized import OneStepNewton
from cfdlab.testing.fixtures import RK4
from cfdlab.testing.problems import HarmonicOscillator, bratu_residual, bratu_residual_scale
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.unit

N = 4  # cells per axis
M = N * N  # unknowns
H = 1.0 / N
NEWTON_TOL = 1.0e-11  # Phase 02 P02-C11 configuration (solver setting, not an assertion tolerance)
DENSE_OPS = M**3  # dense LU of the M x M system
STENCIL_OPS = 16  # 5-point stencil, exponential and source per cell
T_LONG = 2.0  # pseudo time with e^{-mu_min T} below round-off (mu_min about 17.7)
N_LONG = 128  # dt = 1/64, dt mu_max about 2.0 < 2.785 (RK4 real stability interval)
TAYLOR_HS = [1.0e-2 / 2**k for k in range(5)]
D = "dirichlet"

_META = SolverMetadata(
    key="test.bratu_pseudo_time",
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
    """Final test model ``du/dtau = -F(u; lam, f)``; ``split`` puts ``lam e^u + f`` in ``implicit_rhs``."""

    metadata: ClassVar[SolverMetadata] = _META
    problem: PoissonProblem
    split: bool = eqx.field(static=True, default=False)

    def explicit_rhs(self, s, t, params):
        """Return ``-F(s)``, or ``-A s`` when split."""
        lam, f = params
        if self.split:
            return -self.problem.apply(s)
        return -(bratu_residual(s, lam, self.problem) - f)

    def implicit_rhs(self, s, t, params):
        """Return zeros, or ``lam e^s + f`` when split."""
        lam, f = params
        if self.split:
            return jnp.asarray(lam, s.dtype) * jnp.exp(s) + f
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused: the tests set ``dt`` themselves)."""
        return jnp.asarray(2.5 / 128.0, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: no conserved total."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return ``4 * 16 * N^2`` (RK4: 4 stages, 16 operations per cell)."""
        return 4 * STENCIL_OPS * M


def _problem() -> PoissonProblem:
    grid = UniformGrid(shape=(N, N), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    return PoissonProblem(grid=grid, kinds=((D, D), (D, D)), sigma=0.0)


PROBLEM = _problem()
MODEL = _BratuPseudoTime(PROBLEM)
MODEL_SPLIT = _BratuPseudoTime(PROBLEM, split=True)
XY = PROBLEM.grid.coordinates("cell")  # (N, N, 2)


def _params(dtype=jnp.float64, lam=1.0):
    f = jnp.sin(jnp.pi * XY[..., 0]) * (1.0 + XY[..., 1])
    return (jnp.asarray(lam, dtype), f.astype(dtype))


def _zeros(dtype=jnp.float64):
    return jnp.zeros((N, N), dtype)


def _newton():
    return NewtonSolver(
        rtol=NEWTON_TOL,
        atol=NEWTON_TOL,
        max_steps=50,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=True,
    )


def _one_step():
    return OneStepNewton(linear_solver=DenseLU(throw=True), tags=frozenset())


def _J(u):
    """Quantity of interest ``mean(u^2) + mean(u x)`` (contract section 8 P11-C05)."""
    return jnp.mean(u**2) + jnp.mean(u * XY[..., 0].astype(u.dtype))


def _laplacian_matrix() -> np.ndarray:
    """Assemble ``A = -Lap_h`` by hand.

    1D ``-D^2`` has diagonal 2/h^2 (3/h^2 at the ends, ghost ``-u_0``) and off-diagonal -1/h^2.
    """
    t = (2.0 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / H**2
    t[0, 0] = t[-1, -1] = 3.0 / H**2
    return np.kron(t, np.eye(N)) + np.kron(np.eye(N), t)  # row-major (i, j) -> i N + j


def _roll(policy, p, n_steps=N_LONG, t_final=T_LONG, s0=None, model=MODEL):
    s0 = _zeros(p[1].dtype) if s0 is None else s0
    return pseudo_time_state(model, RK4(), s0, p, dt=t_final / n_steps, n_steps=n_steps, policy=policy)


def _F(s, p):
    """Independent residual ``F(s; lam, f) = A s - lam e^s - f`` (the root of ``model_residual`` is its root)."""
    lam, f = p
    return bratu_residual(s, lam, PROBLEM) - f


def _jac_matrix(jac_tree) -> np.ndarray:
    """Return the columns ``(d/dlam, d/df_flat)`` of a Jacobian pytree as an ``M x (M + 1)`` matrix."""
    d_lam, d_f = jac_tree
    return np.concatenate([np.asarray(d_lam).reshape(M, 1), np.asarray(d_f).reshape(M, M)], axis=1)


def _ift_reference(s_star, p) -> np.ndarray:
    """Dense IFT derivative ``-F_s^{-1} F_p`` with ``F_s``, ``F_p`` from ``jax.jacfwd`` (float64 NumPy solve)."""
    fs = np.asarray(jax.jacfwd(_F, argnums=0)(s_star, p)).reshape(M, M)
    fp = _jac_matrix(jax.jacfwd(_F, argnums=1)(s_star, p))
    return -np.linalg.solve(fs, fp)


def test_model_residual_value():
    """``model_residual`` is ``explicit_rhs + implicit_rhs``: at ``u = 0`` it is ``lam + f`` (hand value)."""
    p = _params()
    got = model_residual(MODEL)(_zeros(), p)
    assert got.shape == (N, N)
    assert got.dtype == jnp.float64
    assert_array_roundoff(got, p[0] + p[1], n_ops=STENCIL_OPS, dtype="float64", label="steady_ift.residual.zero")


def test_model_residual_sums_split_parts():
    """Leafwise sum: the IMEX split model (``-A u`` explicit, ``lam e^u + f`` implicit) has the unsplit residual."""
    p = _params()
    s = jax.random.normal(jax.random.key(3), (N, N))
    a = model_residual(MODEL_SPLIT)(s, p)
    b = model_residual(MODEL)(s, p)
    assert_array_roundoff(a, b, n_ops=STENCIL_OPS, dtype="float64", label="steady_ift.residual.split")


def test_model_residual_pytree_state():
    """On the tuple state of ``HarmonicOscillator`` the residual is ``(p, -omega^2 q)`` leafwise (bitwise)."""
    q, mom = jnp.asarray([1.0, -2.0]), jnp.asarray([0.5, 3.0])
    got = model_residual(HarmonicOscillator(omega=2.0), t=0.5)((q, mom), None)
    assert isinstance(got, tuple)
    assert bool(jnp.array_equal(got[0], mom))
    assert bool(jnp.array_equal(got[1], -4.0 * q))


def test_bratu_one_step_hand_value():
    """One Newton step from 0 on ``-F``: ``u_1 = (A - lam I)^{-1} (lam + f)``, A assembled from the 5-point stencil."""
    p = _params()
    got = steady_state(MODEL, _zeros(), p, _one_step())
    a = _laplacian_matrix()
    want = np.linalg.solve(a - float(p[0]) * np.eye(M), float(p[0]) + np.asarray(p[1]).ravel()).reshape(N, N)
    print(
        f"one step: max|u1 - u1_hand| = {float(np.max(np.abs(np.asarray(got) - want))):.3e}, "
        f"max|u1| = {np.max(np.abs(want)):.3e}"
    )
    assert got.shape == (N, N)
    assert_array_roundoff(got, jnp.asarray(want), n_ops=DENSE_OPS, dtype="float64", label="steady_ift.one_step")


def test_newton_steady_state_is_root():
    """Newton's root has residual at round-off of the summed term magnitudes of ``F`` (Kelley 2003)."""
    p = _params()
    s_star = steady_state(MODEL, _zeros(), p, _newton())
    res = float(jnp.max(jnp.abs(_F(s_star, p))))
    scale = bratu_residual_scale(s_star, 1.0, PROBLEM) + float(jnp.max(jnp.abs(p[1])))
    print(f"root residual {res:.3e}, scale {scale:.3e}")
    assert_roundoff(res, scale=scale, n_ops=STENCIL_OPS, dtype="float64", label="steady_ift.root_residual")


@pytest.mark.parametrize("mode", ["jacrev", "jacfwd"])
def test_ift_gradient_matches_dense(mode):
    """Implicit function theorem: ``ds*/dp`` (vjp_implicit and jvp) equals ``-F_s^{-1} F_p`` from ``jax.jacfwd``."""
    p = _params()
    solver = _newton()
    s_star = steady_state(MODEL, _zeros(), p, solver)
    jac_fn = jax.jacrev if mode == "jacrev" else jax.jacfwd
    got = _jac_matrix(jac_fn(lambda q: steady_state(MODEL, _zeros(), q, solver))(p))
    want = _ift_reference(s_star, p)
    print(f"{mode}: max|ds/dp - IFT| = {np.max(np.abs(got - want)):.3e}, max|IFT| = {np.max(np.abs(want)):.3e}")
    assert got.shape == (M, M + 1)
    assert_array_roundoff(
        jnp.asarray(got), jnp.asarray(want), n_ops=DENSE_OPS, dtype="float64", label=f"steady_ift.ift.{mode}"
    )


def test_taylor_steady_state():
    """Taylor's theorem for ``J o steady_state``: remainders r0 = O(h), r1 = O(h^2) with the implicit gradient."""
    p = _params()
    solver = _newton()
    flat, unravel = ravel_pytree(p)

    @jax.jit
    def jfun(x):
        return _J(steady_state(MODEL, _zeros(), unravel(x), solver))

    d = jax.random.normal(jax.random.key(0), flat.shape, flat.dtype)
    j0 = float(jfun(flat))
    dj = float(jnp.vdot(jax.grad(jfun)(flat), d))
    r0 = [abs(float(jfun(flat + h * d)) - j0) for h in TAYLOR_HS]
    r1 = [abs(float(jfun(flat + h * d)) - j0 - h * dj) for h in TAYLOR_HS]
    ratio = TAYLOR_HS[0] * abs(dj) / r1[0]
    print(f"J = {j0:.6e}, dJ = {dj:.6e}, start ratio {ratio:.2f}, r1 = {r1}")
    assert_positive([ratio - 10.0], scale=10.0, label="steady_ift.taylor.start_ratio")
    assert_taylor_slopes(TAYLOR_HS, r0, r1, scale=abs(j0), label="steady_ift.taylor")


def test_check_grads_steady_state():
    """Declared modes jvp and vjp_implicit: derivatives of the root match finite differences (order 1)."""
    solver = _newton()
    lam, f = _params()
    root = jax.jit(lambda a, b: steady_state(MODEL, _zeros(), (a, b), solver))
    check_grads(
        lambda a, b: root(jnp.asarray(a), jnp.asarray(b)),
        (lam, f),
        order=1,
        modes=("fwd", "rev"),
    )


POLICIES_16 = {"unrolled": Unrolled(), "twolevel4": TwoLevel(4), "recursive44": Recursive((4, 4))}
POLICIES_LONG = {"unrolled": Unrolled(), "twolevel16": TwoLevel(16)}


@pytest.mark.parametrize("name", sorted(POLICIES_16))
def test_pseudo_time_is_policy_rollout(name):
    """``pseudo_time_state`` is ``policy.rollout(model, stepper, s0, t0 = 0, dt, n_steps, params)`` (bitwise)."""
    policy, p = POLICIES_16[name], _params()
    got = jax.jit(lambda q: _roll(policy, q, n_steps=16, t_final=0.25))(p)
    want = jax.jit(lambda q: policy.rollout(MODEL, RK4(), _zeros(), t0=0.0, dt=0.25 / 16, n_steps=16, params=q))(p)
    assert got.shape == (N, N)
    assert bool(jnp.array_equal(got, want))


def test_pseudo_time_converges_to_root():
    """Long pseudo time: the RK4 iterate converges to the root geometrically (factor e^{-mu_min T}, about 4e-16)."""
    p = _params()
    s_star = steady_state(MODEL, _zeros(), p, _newton())
    got = _roll(TwoLevel(16), p)
    print(
        f"max|s_T - s*| = {float(jnp.max(jnp.abs(got - s_star))):.3e}, max|s*| = {float(jnp.max(jnp.abs(s_star))):.3e}"
    )
    ops = N_LONG * MODEL.ops_per_step()
    assert_array_roundoff(got, s_star, n_ops=ops, dtype="float64", label="steady_ift.pseudo_time.state")


@pytest.mark.parametrize("name", sorted(POLICIES_LONG))
def test_pseudo_time_gradient_equals_ift(name):
    """Christianson (1994): the unrolled gradient of ``J o pseudo_time_state`` tends to the IFT gradient (T = 2)."""
    p, solver = _params(), _newton()
    g_ift = ravel_pytree(jax.grad(lambda q: _J(steady_state(MODEL, _zeros(), q, solver)))(p))[0]
    g_t = ravel_pytree(jax.grad(lambda q: _J(_roll(POLICIES_LONG[name], q)))(p))[0]
    print(
        f"{name}: max|g_T - g_ift| = {float(jnp.max(jnp.abs(g_t - g_ift))):.3e}, "
        f"max|g_ift| = {float(jnp.max(jnp.abs(g_ift))):.3e}"
    )
    assert g_t.shape == (M + 1,)
    ops = N_LONG * 64 * M  # contract P11-C05: n_steps * 64 * cells
    assert_array_roundoff(g_t, g_ift, n_ops=ops, dtype="float64", label=f"steady_ift.pseudo_time.grad.{name}")


INVALID = {
    "n_steps_zero": (
        lambda: pseudo_time_state(MODEL, RK4(), _zeros(), _params(), dt=0.01, n_steps=0, policy=Unrolled()),
        "n_steps",
    ),
    "n_steps_negative": (
        lambda: pseudo_time_state(MODEL, RK4(), _zeros(), _params(), dt=0.01, n_steps=-4, policy=TwoLevel(4)),
        "n_steps",
    ),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rule of section 3.5: ``n_steps < 1`` raises ValueError naming ``n_steps``."""
    fn, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        fn()


def test_int_config_accepted():
    """Int ``t`` and ``dt`` (``float | int``) give the float results bitwise."""
    p, s = _params(), jax.random.normal(jax.random.key(4), (N, N))
    assert bool(jnp.array_equal(model_residual(MODEL, 0)(s, p), model_residual(MODEL, 0.0)(s, p)))
    a = steady_state(MODEL, _zeros(), p, _one_step(), t=0)
    b = steady_state(MODEL, _zeros(), p, _one_step(), t=0.0)
    assert bool(jnp.array_equal(a, b))
    small = 1e-3 * s
    a = pseudo_time_state(MODEL, RK4(), small, p, dt=1, n_steps=1, policy=Unrolled())
    b = pseudo_time_state(MODEL, RK4(), small, p, dt=1.0, n_steps=1, policy=Unrolled())
    assert bool(jnp.array_equal(a, b))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract: float32 stays float32 (float64 too); jitted results of both maps equal eager ones."""
    p, tag = _params(dtype), np.dtype(dtype).name
    solver = _one_step()
    eager = steady_state(MODEL, _zeros(dtype), p, solver)
    jitted = eqx.filter_jit(lambda sv, q: steady_state(MODEL, _zeros(dtype), q, sv))(solver, p)
    assert eager.dtype == jitted.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=DENSE_OPS, dtype=tag, label=f"steady_ift.jit.steady.{tag}")
    eager = _roll(TwoLevel(4), p, n_steps=16, t_final=0.25)
    jitted = eqx.filter_jit(lambda pol, q: _roll(pol, q, n_steps=16, t_final=0.25))(TwoLevel(4), p)
    assert eager.dtype == jitted.dtype == dtype
    assert eager.shape == (N, N)
    ops = 16 * MODEL.ops_per_step()
    assert_array_roundoff(jitted, eager, n_ops=ops, dtype=tag, label=f"steady_ift.jit.pseudo.{tag}")


def test_vmap_over_params():
    """Both maps batch over the parameters: vmap equals the per-parameter loop (lam in {0.5, 1, 1.5})."""
    lams = jnp.asarray([0.5, 1.0, 1.5])
    f = _params()[1]
    solver = _newton()
    roots = jax.vmap(lambda a: steady_state(MODEL, _zeros(), (a, f), solver))(lams)
    rolls = jax.vmap(lambda a: _roll(TwoLevel(4), (a, f), n_steps=16, t_final=0.25))(lams)
    assert roots.shape == rolls.shape == (3, N, N)
    for b in range(3):
        one = steady_state(MODEL, _zeros(), (lams[b], f), solver)
        assert_array_roundoff(roots[b], one, n_ops=DENSE_OPS, dtype="float64", label="steady_ift.vmap.steady")
        one = _roll(TwoLevel(4), (lams[b], f), n_steps=16, t_final=0.25)
        ops = 16 * MODEL.ops_per_step()
        assert_array_roundoff(rolls[b], one, n_ops=ops, dtype="float64", label="steady_ift.vmap.pseudo")


def test_no_retracing():
    """Repeated calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(solver, q):
        return steady_state(MODEL, _zeros(), q, solver), _roll(TwoLevel(4), q, n_steps=16, t_final=0.25)

    solver, f = _newton(), _params()[1]
    a = run(solver, (jnp.asarray(1.0), f))
    b = run(solver, (jnp.asarray(1.5), f))
    assert a[0].shape == b[0].shape == (N, N)
    assert not bool(jnp.array_equal(a[0], b[0]))
    assert not bool(jnp.array_equal(a[1], b[1]))


@pytest.mark.parametrize("name", sorted(POLICIES_16))
def test_check_grads_pseudo_time(name):
    """Modes jvp and the policy's reverse mode: derivatives of the pseudo-time state match finite differences."""
    lam, f = _params()
    policy = POLICIES_16[name]
    roll = jax.jit(lambda a, b: _roll(policy, (a, b), n_steps=16, t_final=0.25))
    check_grads(
        lambda a, b: roll(jnp.asarray(a), jnp.asarray(b)),
        (lam, f),
        order=1,
        modes=("fwd", "rev"),
    )

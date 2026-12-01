"""Unit tests of cfdlab.fsi.coupling (contract docs/design/phase-7F.md revision 2, sections 3.2 and 8 C01).

Accelerators of the interface fixed point ``x = F(x)``: constant relaxation (``omega = 1`` is Gauss-Seidel
substitution), Aitken dynamic relaxation (Kuttler and Wall 2008, doi:10.1007/s00466-008-0255-5) and IQN-ILS
(Degroote, Bathe and Vierendeels 2009, doi:10.1016/j.compstruc.2008.11.013), and ``solve_interface`` on optimistix
with implicit differentiation (implicit function theorem, ``dx*/dp = (I - F_x)^{-1} F_p``).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fsi.base import CouplingSolution
from cfdlab.fsi.coupling import (
    COUPLING_ATOL,
    COUPLING_MAX_ITER,
    COUPLING_RTOL,
    IQNILS,
    AbstractCouplingAccelerator,
    Aitken,
    ConstantRelaxation,
    solve_interface,
)
from cfdlab.linalg.dense import DenseLU
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

# coupling solver settings (they configure the solver, they are not assertion tolerances)
F32_RTOL = 1.0e-5
F32_ATOL = 1.0e-6
NEGATIVE_RTOL = -COUPLING_RTOL  # an invalid setting for the ValueError case


def _affine(n, seed, radius):
    """Return ``(A, b)`` of an affine map ``F(x) = A x + b`` with spectral norm ``radius`` (float64)."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    a *= radius / np.linalg.norm(a, 2)
    return jnp.asarray(a), jnp.asarray(rng.standard_normal(n))


def _affine_fn(x, params):
    """Affine fixed-point map ``F(x) = A x + b`` with ``params = (A, b)``."""
    a, b = params
    return a @ x + b


def _solve(fn, x0, params, acc, *, rtol=COUPLING_RTOL, max_iter=COUPLING_MAX_ITER, scale=1.0):
    return solve_interface(
        fn,
        x0,
        params,
        acc,
        rtol=rtol,
        atol=COUPLING_ATOL * scale,
        max_iter=max_iter,
        adjoint_solver=DenseLU(throw=False),
    )


def _bound(x, scale=1.0):
    """Return the exit bound ``B = atol + rtol ||x||_2`` of the coupling test."""
    return COUPLING_ATOL * scale + COUPLING_RTOL * float(np.linalg.norm(np.asarray(x)))


# ---------------------------------------------------------------------------------------------------------------
# accelerator hand values


def test_constant_relaxation_one_is_plain_substitution():
    """``ConstantRelaxation(1.0)`` returns ``F(x)`` itself (Gauss-Seidel substitution, bitwise)."""
    acc = ConstantRelaxation(1.0)
    x, fx = jnp.array([1.0, 2.0, 3.0]), jnp.array([0.1, -0.7, 1.0 / 3.0])
    new, _ = acc.update(x, fx, acc.init(x, fx))
    assert bool(jnp.array_equal(new, fx))


def test_constant_relaxation_substitution_sequence():
    """GS iterates with ``max_iter = k`` are ``F^k(x0)`` (plain substitution, one product per step)."""
    a, b = _affine(4, 1, 0.5)
    x0 = jnp.zeros(4)
    sol = _solve(_affine_fn, x0, (a, b), ConstantRelaxation(1.0), max_iter=3)
    x = x0
    for _ in range(3):
        x = a @ x + b
    assert int(sol.n_iter) == 3
    assert not bool(sol.converged)
    assert_array_roundoff(sol.x, x, n_ops=3 * 8, dtype="float64", label="relax1.sequence")


def test_constant_relaxation_hand_value():
    """``x+ = x + omega (F(x) - x)``: omega 0.5, x = (1, 2), F = (3, 0) gives (2, 1)."""
    acc = ConstantRelaxation(0.5)
    x, fx = jnp.array([1.0, 2.0]), jnp.array([3.0, 0.0])
    new, _ = acc.update(x, fx, acc.init(x, fx))
    assert bool(jnp.array_equal(new, jnp.array([2.0, 1.0])))


def _aitken_two_steps(acc):
    """Two Aitken updates on ``F(x) = diag(0.5, -0.5) x`` from ``x0 = (1, 1)``."""
    a = jnp.diag(jnp.array([0.5, -0.5]))
    x0 = jnp.array([1.0, 1.0])
    state = acc.init(x0, a @ x0)
    x1, state = acc.update(x0, a @ x0, state)
    x2, state = acc.update(x1, a @ x1, state)
    return x1, x2


def test_aitken_kuttler_wall_hand_value():
    """Kuttler-Wall ``omega_1 = -omega_0 r_0.(r_1 - r_0) / |r_1 - r_0|^2`` = 28/41; ``x_2 = (81, -1)/164``."""
    x1, x2 = _aitken_two_steps(Aitken(omega0=0.5, omega_max=1.0))
    assert_array_roundoff(x1, np.array([0.75, 0.25]), n_ops=2, dtype="float64", label="aitken.x1")
    assert_array_roundoff(x2, np.array([81.0, -1.0]) / 164.0, n_ops=12, dtype="float64", label="aitken.x2")


def test_aitken_omega_cap():
    """``omega_max = 0.6`` caps ``omega_1 = 28/41 > 0.6`` (sign kept): ``x_2 = x_1 + 0.6 r_1 = (0.525, 0.025)``."""
    _, x2 = _aitken_two_steps(Aitken(omega0=0.5, omega_max=0.6))
    assert_array_roundoff(x2, np.array([0.525, 0.025]), n_ops=4, dtype="float64", label="aitken.cap")


def test_aitken_negative_omega_cap():
    """A negative Aitken factor is capped at ``-omega_max`` (``jnp.where`` on the sign).

    ``F(x) = 3 x`` (scalar): ``r = 2 x``; from ``x0 = 1``, omega0 = 1: ``x1 = 3``, ``r1 = 6``, ``omega_1 = -1 (2)(4)
    / 16 = -0.5``; with ``omega_max = 0.25`` the step uses ``-0.25``: ``x2 = 3 - 1.5 = 1.5``.
    """
    acc = Aitken(omega0=1.0, omega_max=0.25)
    x0 = jnp.array([1.0])
    s = acc.init(x0, 3.0 * x0)
    x1, s = acc.update(x0, 3.0 * x0, s)
    x2, _ = acc.update(x1, 3.0 * x1, s)
    assert bool(jnp.array_equal(x1, jnp.array([3.0])))
    assert bool(jnp.array_equal(x2, jnp.array([1.5])))


def test_aitken_zero_difference_keeps_previous_omega():
    """Equal consecutive residuals (``r_1 = r_0``) keep ``omega_0`` instead of dividing by zero."""
    acc = Aitken(omega0=0.5, omega_max=1.0)
    x0, x1 = jnp.array([0.0, 0.0]), jnp.array([1.0, 0.0])
    s = acc.init(x0, x0 + 1.0)
    _, s = acc.update(x0, x0 + 1.0, s)
    x2, _ = acc.update(x1, x1 + 1.0, s)
    assert bool(jnp.array_equal(x2, jnp.array([1.5, 0.5])))


def test_iqnils_first_step_is_relaxed():
    """Without history (``k = 0``) IQN-ILS takes ``x_1 = x_0 + omega0 r_0`` (Degroote et al. 2009, section 3)."""
    acc = IQNILS(omega0=0.25, history=3)
    x, fx = jnp.array([1.0, 2.0]), jnp.array([5.0, -2.0])
    new, _ = acc.update(x, fx, acc.init(x, fx))
    assert bool(jnp.array_equal(new, jnp.array([2.0, 1.0])))


def test_iqnils_rank_deficient_history():
    """Parallel difference columns (rank 1) give the minimum-norm least-squares update, finite and exact.

    Iterates ``(x, F(x))`` = ``(0, 1), (1, 3), (2, 5)`` on the first axis give residuals 1, 2, 3, so
    ``V = [1, 1]``, ``W = [2, 2]``: ``c = (-1.5, -1.5)`` and ``x_3 = 5 + 2 (-3) = -1``, the root of ``r = x + 1``
    (R2 of the contract: SVD-based lstsq with ``rcond = n_if eps``).
    """
    acc = IQNILS(omega0=0.5, history=4)
    pairs = [([0.0, 0.0], [1.0, 0.0]), ([1.0, 0.0], [3.0, 0.0]), ([2.0, 0.0], [5.0, 0.0])]
    s = acc.init(jnp.zeros(2), jnp.zeros(2))
    new = jnp.zeros(2)
    for x, fx in pairs:
        new, s = acc.update(jnp.asarray(x), jnp.asarray(fx), s)
    assert bool(jnp.all(jnp.isfinite(new)))
    assert_array_roundoff(new, np.array([-1.0, 0.0]), n_ops=40, dtype="float64", label="iqnils.rankdef")


@pytest.mark.parametrize("n", [1, 2, 5, 8])
def test_iqnils_affine_converges_within_n_plus_one(n):
    """IQN-ILS on an affine map of dimension ``n`` is exact after at most ``n + 1`` updates.

    Degroote et al. 2009, section 3.3: the least-squares update spans the Krylov space of the linear residual.
    Here on a map with spectral norm 3 where Gauss-Seidel diverges; the fixed point matches ``(I - A)^{-1} b`` to
    ``||(I - A)^{-1}||_2 B`` plus round-off.
    """
    a, b = _affine(n, 10 + n, 3.0)
    sol = _solve(_affine_fn, jnp.zeros(n), (a, b), IQNILS(omega0=0.5, history=n), max_iter=n + 2)
    assert bool(sol.converged)
    assert int(sol.n_iter) <= n + 1
    m = np.eye(n) - np.asarray(a)
    x_star = np.linalg.solve(m, np.asarray(b))
    c_map = float(np.linalg.norm(np.linalg.inv(m), 2))
    err = float(np.linalg.norm(np.asarray(sol.x) - x_star))
    assert_roundoff(
        max(0.0, err - c_map * _bound(sol.x)),
        scale=float(np.linalg.norm(x_star)),
        n_ops=n**3,
        dtype="float64",
        label=f"iqnils.affine.n{n}",
    )


@pytest.mark.parametrize("name", ["relax", "aitken", "iqnils"])
def test_converged_solution_fields(name):
    """Exit criterion of section 2.2: on a contractive affine map the exit residual is ``||F(x) - x||_2 <= B``.

    The map has norm 0.5; ``residual_norm`` equals the recomputed residual. The residual ``F(x) - x`` cancels
    operands of interface size, so its round-off scale is ``max(||x||, ||F(x)||)``, not the residual itself
    (tolerance policy; Phase 7F amendment 13).
    """
    acc = {"relax": ConstantRelaxation(1.0), "aitken": Aitken(0.5, 1.0), "iqnils": IQNILS(0.5, 6)}[name]
    a, b = _affine(6, 3, 0.5)
    sol = _solve(_affine_fn, jnp.zeros(6), (a, b), acc)
    assert isinstance(sol, CouplingSolution)
    assert isinstance(acc, AbstractCouplingAccelerator)
    assert sol.x.shape == (6,)
    assert sol.x.dtype == jnp.float64
    assert sol.n_iter.shape == sol.residual_norm.shape == sol.converged.shape == ()
    assert bool(sol.converged)
    assert 1 <= int(sol.n_iter) < COUPLING_MAX_ITER
    fx = _affine_fn(sol.x, (a, b))
    rec = float(jnp.linalg.norm(fx - sol.x))
    operands = max(float(jnp.linalg.norm(sol.x)), float(jnp.linalg.norm(fx)))
    assert_roundoff(float(sol.residual_norm) - rec, scale=operands, n_ops=16, dtype="float64", label=f"{name}.resnorm")
    assert_roundoff(max(0.0, rec - _bound(sol.x)), scale=1.0, n_ops=8, dtype="float64", label=f"{name}.exit")


def test_fixed_point_start_takes_no_update():
    """Starting at the fixed point returns ``x0`` bitwise with ``n_iter = 0`` (one test evaluation)."""
    a = jnp.diag(jnp.array([0.5, 0.25]))
    x0 = jnp.array([2.0, 4.0])
    sol = _solve(_affine_fn, x0, (a, x0 - a @ x0), Aitken(0.5, 1.0))
    assert bool(sol.converged)
    assert int(sol.n_iter) == 0
    assert bool(jnp.array_equal(sol.x, x0))


def test_max_iter_exhausted_reports_unconverged():
    """Gauss-Seidel on a map of norm 3 diverges: ``max_iter = 4`` gives converged False and ``n_iter = 4``.

    ``residual_norm`` is the recomputed residual of the returned iterate.
    """
    a, b = _affine(3, 5, 3.0)
    sol = _solve(_affine_fn, jnp.zeros(3), (a, b), ConstantRelaxation(1.0), max_iter=4)
    assert not bool(sol.converged)
    assert int(sol.n_iter) == 4
    rec = float(jnp.linalg.norm(_affine_fn(sol.x, (a, b)) - sol.x))
    assert_roundoff(float(sol.residual_norm) - rec, scale=rec, n_ops=16, dtype="float64", label="unconverged.res")


@pytest.mark.parametrize("omega", [1.0, 0.5])
def test_overflow_to_inf_reports_unconverged(omega):
    """A divergent map run to IEEE overflow is not converged (amendment 9: ``inf <= atol + rtol inf`` is no exit).

    Relaxation on a map of spectral norm ``1e10`` overflows float64 within about 32 updates; the loop must end
    early on the non-finite iterate with ``converged`` False and a non-finite residual, not run to ``max_iter``.
    """
    a, b = _affine(3, 5, 1.0e10)
    sol = _solve(_affine_fn, jnp.zeros(3), (a, b), ConstantRelaxation(omega), max_iter=200)
    assert not bool(sol.converged)
    assert not bool(jnp.isfinite(sol.residual_norm))
    assert int(sol.n_iter) < 200


# ---------------------------------------------------------------------------------------------------------------
# D4 checklist: jit, dtype, vmap, retracing, configuration, gradients


def _accs():
    return [ConstantRelaxation(0.7), Aitken(0.5, 1.0), IQNILS(0.5, 3)]


@pytest.mark.parametrize("k", [0, 1, 2])
def test_update_jit_equals_eager(k):
    """Three accelerator updates under ``jax.jit`` equal the eager updates (same operations, round-off)."""
    acc = _accs()[k]
    a, b = _affine(4, 7, 0.9)

    def run(x0):
        s, x, out = acc.init(x0, x0), x0, []
        for _ in range(3):
            x, s = acc.update(x, a @ x + b, s)
            out.append(x)
        return jnp.stack(out)

    x0 = jnp.ones(4)
    eager, jitted = run(x0), jax.jit(run)(x0)
    assert_array_roundoff(jitted, eager, n_ops=64, dtype="float64", label=f"acc{k}.jit")


@pytest.mark.parametrize("k", [0, 1, 2])
def test_float32_stays_float32(k):
    """A float32 interface stays float32 through the accelerator and ``solve_interface``."""
    acc = _accs()[k]
    a, b = _affine(4, 8, 0.5)
    a32, b32 = a.astype(jnp.float32), b.astype(jnp.float32)
    x0 = jnp.zeros(4, jnp.float32)
    new, _ = acc.update(x0, a32 @ x0 + b32, acc.init(x0, x0))
    assert new.dtype == jnp.float32
    sol = solve_interface(
        _affine_fn, x0, (a32, b32), acc, rtol=F32_RTOL, atol=F32_ATOL, max_iter=50, adjoint_solver=DenseLU(throw=False)
    )
    assert sol.x.dtype == jnp.float32
    assert sol.residual_norm.dtype == jnp.float32
    assert bool(sol.converged)


def test_vmap_over_params():
    """``jax.vmap`` over a batch of right-hand sides equals the per-sample solves (IQN-ILS)."""
    a, _ = _affine(3, 9, 2.0)
    bs = jnp.asarray(np.random.default_rng(1).standard_normal((4, 3)))
    acc = IQNILS(0.5, 3)
    batched = jax.vmap(lambda b: _solve(_affine_fn, jnp.zeros(3), (a, b), acc, max_iter=6).x)(bs)
    assert batched.shape == (4, 3)
    for i in range(4):
        single = _solve(_affine_fn, jnp.zeros(3), (a, bs[i]), acc, max_iter=6).x
        assert_array_roundoff(batched[i], single, n_ops=64, dtype="float64", label=f"vmap.{i}")


def test_no_retracing_on_equal_shapes():
    """Repeated solves with equal shapes and configuration trace once."""
    a, _ = _affine(3, 4, 0.5)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(b):
        return _solve(_affine_fn, jnp.zeros(3), (a, b), IQNILS(0.5, 3)).x

    for s in (0.0, 1.0, 2.0):
        jax.block_until_ready(run(jnp.full(3, s)))


_INVALID = {
    "rtol_negative": lambda: _solve(
        _affine_fn, jnp.zeros(1), (jnp.eye(1), jnp.ones(1)), ConstantRelaxation(1.0), rtol=NEGATIVE_RTOL
    ),
    "atol_nonpositive": lambda: _solve(
        _affine_fn, jnp.zeros(1), (jnp.eye(1), jnp.ones(1)), ConstantRelaxation(1.0), scale=0.0
    ),
    "max_iter_below_one": lambda: _solve(
        _affine_fn, jnp.zeros(1), (jnp.eye(1), jnp.ones(1)), ConstantRelaxation(1.0), max_iter=0
    ),
    "relax_omega_zero": lambda: ConstantRelaxation(0.0),
    "relax_omega_above_one": lambda: ConstantRelaxation(1.5),
    "aitken_omega0": lambda: Aitken(omega0=0.0, omega_max=1.0),
    "aitken_omega_max": lambda: Aitken(omega0=0.5, omega_max=0.0),
    "iqnils_omega0": lambda: IQNILS(omega0=1.5, history=2),
    "iqnils_history": lambda: IQNILS(omega0=0.5, history=0),
}


@pytest.mark.parametrize("rule", sorted(_INVALID))
def test_invalid_config_raises(rule):
    """Each value-range rule of section 3.2 raises ValueError."""
    with pytest.raises(ValueError, match="must"):
        _INVALID[rule]()


def test_int_config_accepted():
    """Integer static configuration is coerced to float (section 2.1)."""
    assert ConstantRelaxation(1).omega == 1.0
    assert isinstance(Aitken(1, 2).omega_max, float)
    assert isinstance(IQNILS(1, 2).omega0, float)


def _nonlinear_fn(x, p):
    """Contractive nonlinear map ``F(x, p) = 0.4 tanh(C x) + p`` with a fixed coupling matrix ``C``."""
    c = jnp.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 1.0]])
    return 0.4 * jnp.tanh(c @ x) + p


@pytest.mark.slow  # measured 11.2 s on the loaded laptop (7.4 s in an earlier run)
def test_implicit_gradient_matches_dense_ift():
    """``jax.grad`` of ``w . x*(p)`` equals the implicit-function value ``w^T (I - F_x)^{-1} F_p`` (dense float64).

    The defect is bounded by ``kappa(I - F_x)`` times the coupling bound plus round-off (section 6).
    """
    p = jnp.array([0.3, -0.2, 0.5])
    w = jnp.array([1.0, 2.0, -1.0])

    def j(pp):
        return jnp.vdot(w, _solve(_nonlinear_fn, jnp.zeros(3), pp, IQNILS(0.5, 3)).x)

    g = np.asarray(jax.grad(j)(p))
    xs = _solve(_nonlinear_fn, jnp.zeros(3), p, IQNILS(0.5, 3)).x
    fx = np.asarray(jax.jacfwd(_nonlinear_fn, argnums=0)(xs, p))
    fp = np.asarray(jax.jacfwd(_nonlinear_fn, argnums=1)(xs, p))
    m = np.eye(3) - fx
    ref = np.linalg.solve(m.T, np.asarray(w)) @ fp
    kappa = float(np.linalg.cond(m))
    err = float(np.max(np.abs(g - ref)))
    scale = float(np.max(np.abs(ref)))
    assert_roundoff(
        max(0.0, err - kappa * scale * _bound(xs)), scale=scale, n_ops=27, dtype="float64", label="ift.grad"
    )


def test_check_grads_forward_and_reverse():
    """``check_grads`` (finite differences, orders 1, modes fwd and rev) on ``x*(p)`` of the nonlinear map."""
    check_grads(
        lambda pp: _solve(_nonlinear_fn, jnp.zeros(3), pp, Aitken(0.5, 1.0)).x,
        (jnp.array([0.3, -0.2, 0.5]),),
        order=1,
        modes=("fwd", "rev"),
    )

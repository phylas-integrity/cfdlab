"""cfdlab.adjoint.taylor: Taylor remainders, the h0 ladder, the dot-product defect, the generic rollout.

Phase 11 contract section 3.2 and docs/decisions/adjoint.md decision 2. Sections: helpers, step_sequence,
taylor_remainders and select_h0 (analytic objective, scaled-derivative negative control), dot_product_defect
(dense matrix, wrong custom VJP negative control), case_rollout (fv1d smoke case against integrate), validation,
jit/vmap/dtype/AD/retracing.
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.adjoint.realview import flatten_real
from cfdlab.adjoint.taylor import (
    H0_LADDER,
    MIN_STEP_RATIO,
    DotProductRecord,
    TaylorRecord,
    case_rollout,
    dot_product_defect,
    select_h0,
    step_sequence,
    taylor_remainders,
)
from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.registry import get
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.tolerances import (
    ToleranceError,
    assert_array_roundoff,
    assert_convergence_order,
    assert_positive,
    assert_roundoff,
    assert_taylor_slopes,
)
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

_SMOKE_KEY = "fv1d.advection.rusanov.pc.ssprk3"
_N, _M = 7, 5


def _j_sin(x: jax.Array) -> jax.Array:
    """``J(x) = sum sin(x) x^2`` (section 3.2 unit objective)."""
    return jnp.sum(jnp.sin(x) * x**2)


def _grad_sin(x: jax.Array) -> jax.Array:
    """Analytic gradient ``cos(x) x^2 + 2 x sin(x)`` of ``_j_sin``."""
    return jnp.cos(x) * x**2 + 2.0 * x * jnp.sin(x)


def _point(dtype: Any = jnp.float64) -> tuple[jax.Array, jax.Array, float]:
    """Return ``(x0, d, dJ)`` with ``x0`` from key(4), ``d`` from key(0) and the analytic ``dJ = <grad J, d>``."""
    x0 = jax.random.normal(jax.random.key(4), (_N,), dtype)
    d = jax.random.normal(jax.random.key(0), (_N,), dtype)
    return x0, d, float(jnp.vdot(_grad_sin(x0), d))


def _dense() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Dense ``A`` (m x n) from key(3), base point, tangent ``v`` (key 1) and cotangent ``w`` (key 2)."""
    a = jax.random.normal(jax.random.key(3), (_M, _N))
    x0 = jax.random.normal(jax.random.key(4), (_N,))
    v = jax.random.normal(jax.random.key(1), (_N,))
    w = jax.random.normal(jax.random.key(2), (_M,))
    return a, x0, v, w


def _wrong_adjoint(a: jax.Array) -> Callable[[jax.Array], jax.Array]:
    """``x -> A x`` whose custom adjoint rule returns ``2 A^T w`` (an inconsistent tangent/adjoint pair).

    ``lax.custom_linear_solve`` with the identity matvec and ``solve = id`` is the identity in value and in jvp,
    but its transpose is the supplied ``transpose_solve = 2 id``, so ``J v = A v`` while ``J^T w = 2 A^T w``. (A
    ``jax.custom_vjp`` function cannot be used: JAX refuses its jvp.)
    """

    def f(x: jax.Array) -> jax.Array:
        y = jax.lax.custom_linear_solve(
            lambda z: z,
            x,
            solve=lambda _, b: b,
            transpose_solve=lambda _, b: 2.0 * b,
        )
        return a @ y

    return f


def _direct_final(case, flag: bool) -> jax.Array:
    """Real view of the final state of ``integrate`` called directly with the section 2.2 schedule."""
    g = math.gcd(case.n_steps, 4)
    s, _ = integrate(
        case.model,
        case.stepper,
        case.state0,
        t0=0.0,
        dt=case.dt,
        n_snapshots=g,
        recorder=SnapshotRecorder((), case.n_steps // g),
        params=case.params,
        checkpoint_inner=flag,
    )
    return flatten_real(s)[0]


# ---------------------------------------------------------------- step_sequence


def test_step_sequence_hand_value():
    """Step sequence hs = h0 2^-k, k = 0..n-1 (docs/decisions/adjoint.md decision 2), exact powers of two."""
    assert step_sequence(1e-2) == (1e-2, 5e-3, 2.5e-3, 1.25e-3, 6.25e-4)
    assert step_sequence(1.0, 3) == (1.0, 0.5, 0.25)
    assert all(type(h) is float for h in step_sequence(1e-3, 4))


def test_ladder_constants():
    """The pre-registered ladder (1e-2, 1e-3, 1e-4, 1e-5) and the start ratio 10 (Phase 06 amendment 9)."""
    assert H0_LADDER == (1e-2, 1e-3, 1e-4, 1e-5)
    assert MIN_STEP_RATIO == 10.0


# ---------------------------------------------------------------- taylor_remainders and select_h0


def test_taylor_remainders_hand_value():
    """J = |x|^2 at x0 = (1, 2), d = (1, 0), dJ = 2: J_h = 5 + 2h + h^2, so r0 = 2h + h^2 and r1 = h^2 exactly."""
    x0, d = jnp.asarray([1.0, 2.0]), jnp.asarray([1.0, 0.0])
    rec = taylor_remainders(lambda x: jnp.sum(x**2), x0, d, 2.0, (0.5, 0.25))
    assert isinstance(rec, TaylorRecord)
    assert (rec.hs, rec.j0, rec.dj) == ((0.5, 0.25), 5.0, 2.0)
    assert rec.r0 == (1.25, 0.5625)
    assert rec.r1 == (0.25, 0.0625)
    assert rec.start_ratio == 4.0  # h0 |dJ| / r1(h0) = 0.5 * 2 / 0.25
    assert all(type(r) is float for r in rec.r0 + rec.r1)


def test_taylor_remainders_linear_ratio_is_inf():
    """For a linear J the first-order remainder vanishes exactly, so start_ratio = h0 |dJ| / 0 is inf."""
    x0, d = jnp.asarray([1.0, 2.0]), jnp.asarray([1.0, 0.0])
    rec = taylor_remainders(lambda x: 4.0 * x[0], x0, d, 4.0, (0.5, 0.25, 0.125))
    assert rec.r1 == (0.0, 0.0, 0.0)
    assert rec.start_ratio == math.inf


def test_taylor_slopes_analytic_gradient():
    """Taylor's theorem (Farrell et al. 2013): with the exact dJ of sum sin(x) x^2, r0 = O(h), r1 = O(h^2)."""
    x0, d, dj = _point()
    j = jax.jit(_j_sin)
    h0 = select_h0(j, x0, d, dj)
    assert h0 == 1e-2
    rec = taylor_remainders(j, x0, d, dj, step_sequence(h0))
    print(f"sin x^2: J0={rec.j0:.6g} dJ={rec.dj:.6g} start_ratio={rec.start_ratio:.6g} r1={rec.r1}")
    assert_positive([rec.start_ratio - MIN_STEP_RATIO], scale=MIN_STEP_RATIO, label="taylor_utils.sin.start")
    assert_taylor_slopes(rec.hs, rec.r0, rec.r1, scale=abs(rec.j0), label="taylor_utils.sin")


def test_scaled_derivative_has_r1_slope_one_and_no_rung():
    """A derivative scaled by 1.5 leaves r1 = 0.5 h |dJ| + O(h^2): slope 1 and every ratio near 2 (< 10)."""
    x0, d, dj = _point()
    j = jax.jit(_j_sin)
    rec = taylor_remainders(j, x0, d, 1.5 * dj, step_sequence(1e-2))
    assert_convergence_order(rec.hs, rec.r1, expected=1.0, reference_abs=abs(rec.j0), label="taylor_utils.scaled.r1")
    with pytest.raises(ToleranceError, match="Taylor slopes"):
        assert_taylor_slopes(rec.hs, rec.r0, rec.r1, scale=abs(rec.j0), label="taylor_utils.scaled")
    ratios = [taylor_remainders(j, x0, d, 1.5 * dj, (h,)).start_ratio for h in H0_LADDER]
    print(f"scaled-derivative ratios over the ladder: {ratios}")
    assert_positive([MIN_STEP_RATIO - r for r in ratios], scale=MIN_STEP_RATIO, label="taylor_utils.scaled.below")
    assert_positive([r - 1.0 for r in ratios], scale=2.0, label="taylor_utils.scaled.above_one")
    with pytest.raises(ValueError, match="ratios"):
        select_h0(j, x0, d, 1.5 * dj)


def test_select_h0_takes_first_admissible_rung():
    """The ladder returns the first rung meeting the start condition, not the smallest step (decision 2)."""
    x0, d = jnp.asarray([1.0, 2.0]), jnp.asarray([1.0, 0.0])
    # J = |x|^2: ratio(h) = 2h / h^2 = 2 / h, so 1e-2 gives 200 >= 10 and a threshold of 1e3 needs 1e-3.
    j = jax.jit(lambda x: jnp.sum(x**2))
    assert select_h0(j, x0, d, 2.0) == 1e-2
    assert select_h0(j, x0, d, 2.0, min_ratio=1e3) == 1e-3
    assert select_h0(j, x0, d, 2.0, ladder=(0.5, 0.25), min_ratio=4.0) == 0.5


# ---------------------------------------------------------------- dot_product_defect


def test_dot_product_hand_value():
    """f(x) = (x0 x1, 3 x1) at x = (1, 2): J = [[2, 1], [0, 3]], v = (1, 1), w = (1, 2): <w, Jv> = 9 = <J^T w, v>."""
    rec = dot_product_defect(
        lambda x: jnp.stack([x[0] * x[1], 3.0 * x[1]]),
        jnp.asarray([1.0, 2.0]),
        jnp.asarray([1.0, 1.0]),
        jnp.asarray([1.0, 2.0]),
    )
    assert isinstance(rec, DotProductRecord)
    assert (rec.lhs, rec.rhs, rec.scale) == (9.0, 9.0, 18.0)
    assert all(type(t) is float for t in (rec.lhs, rec.rhs, rec.scale))


def test_dot_product_dense_matrix():
    """Adjoint identity <w, A v> = <A^T w, v> (Griewank and Walther 2008, ch. 3) at round-off, n_ops = 2 n m."""
    a, x0, v, w = _dense()
    rec = dot_product_defect(lambda x: a @ x, x0, v, w)
    print(f"dense: lhs={rec.lhs:.6g} defect={rec.lhs - rec.rhs:.3e} scale={rec.scale:.6g}")
    assert_roundoff(rec.lhs - rec.rhs, scale=rec.scale, n_ops=2 * _N * _M, dtype="float64", label="taylor_utils.dot")


def test_dot_product_wrong_adjoint_fails():
    """Negative control: an adjoint rule returning 2 A^T w breaks the adjoint identity and fails assert_roundoff."""
    a, x0, v, w = _dense()
    rec = dot_product_defect(_wrong_adjoint(a), x0, v, w)
    print(f"wrong adjoint: lhs={rec.lhs:.6g} rhs={rec.rhs:.6g} scale={rec.scale:.6g}")
    assert rec.rhs != rec.lhs
    with pytest.raises(ToleranceError):
        assert_roundoff(
            rec.lhs - rec.rhs, scale=rec.scale, n_ops=2 * _N * _M, dtype="float64", label="taylor_utils.dot_wrong"
        )


# ---------------------------------------------------------------- case_rollout


@pytest.mark.parametrize("flag", [True, False], ids=["checkpointed", "unrolled"])
def test_case_rollout_equals_integrate(flag: bool):
    """Section 2.2: case_rollout is flatten_real of integrate's final state (g = gcd(n_steps, 4)), bitwise."""
    case = require_ad_mode(get(_SMOKE_KEY), "vjp_checkpointed" if flag else "vjp_unrolled")
    phi, x0 = case_rollout(case, flag)
    np.testing.assert_array_equal(np.asarray(x0), np.asarray(flatten_real(case.state0)[0]))
    out = phi(x0)
    ref = _direct_final(case, flag)
    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))


_BOOL_KEY = "sph.deltawcsph.wendland2.kdk"  # state carries bool leaves (active mask, overflow flags)


# checkpointed case measured 10.8 s loaded (over the 10 s case limit), unrolled 3.6 s
@pytest.mark.parametrize(
    "flag", [pytest.param(True, id="checkpointed", marks=pytest.mark.slow), pytest.param(False, id="unrolled")]
)
def test_case_rollout_bool_leaves_static(flag: bool):
    """Real view of the inexact part only: bool leaves stay static (eqx.partition), values bitwise as integrate.

    One step of the SPH smoke case: ``x0`` is the real view of the inexact leaves of ``state0``, ``Phi(x0)`` is the
    real view of the inexact leaves of integrate's final state, and the reverse gradient is finite.
    """
    # The row withdrew its reverse modes (Phase 09 amendment 16); this tests case_rollout itself, so it builds the
    # smoke case directly rather than through require_ad_mode.
    case = dataclasses.replace(get(_BOOL_KEY).smoke_case(), n_steps=1)
    leaves = jax.tree.leaves(case.state0)
    assert any(jnp.asarray(leaf).dtype == jnp.bool_ for leaf in leaves)
    phi, x0 = case_rollout(case, flag)
    dyn0 = eqx.filter(case.state0, eqx.is_inexact_array_like)
    np.testing.assert_array_equal(np.asarray(x0), np.asarray(flatten_real(dyn0)[0]))
    g = math.gcd(case.n_steps, 4)
    final, _ = integrate(
        case.model,
        case.stepper,
        case.state0,
        t0=0.0,
        dt=case.dt,
        n_snapshots=g,
        recorder=SnapshotRecorder((), case.n_steps // g),
        params=case.params,
        checkpoint_inner=flag,
    )
    ref = flatten_real(eqx.filter(final, eqx.is_inexact_array_like))[0]
    out = jax.jit(phi)(x0)
    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))
    grad = jax.jit(jax.grad(lambda x: jnp.sum(phi(x) ** 2)))(x0)
    assert grad.shape == x0.shape
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_case_rollout_check_grads():
    """The rollout is differentiable in forward and reverse mode (check_grads, order 1, float64)."""
    case = require_ad_mode(get(_SMOKE_KEY), "vjp_checkpointed")
    phi, x0 = case_rollout(case, True)
    check_grads(jax.jit(phi), (x0,), order=1, modes=("fwd", "rev"))


# ---------------------------------------------------------------- validation


def _quadratic(x: jax.Array) -> jax.Array:
    return jnp.sum(x**2)


_X2, _D2 = jnp.asarray([1.0, 2.0]), jnp.asarray([1.0, 0.0])


_RULES = [
    ("step_h0_zero", lambda: step_sequence(0.0), "h0"),
    ("step_h0_negative", lambda: step_sequence(-1e-2), "h0"),
    ("step_n_below_min_levels", lambda: step_sequence(1e-2, 2), "n"),
    ("taylor_empty_hs", lambda: taylor_remainders(_quadratic, _X2, _D2, 2.0, ()), "hs"),
    ("select_empty_ladder", lambda: select_h0(_quadratic, _X2, _D2, 2.0, ladder=()), "ladder"),
    ("select_min_ratio_zero", lambda: select_h0(_quadratic, _X2, _D2, 2.0, min_ratio=0.0), "min_ratio"),
    ("select_min_ratio_negative", lambda: select_h0(_quadratic, _X2, _D2, 2.0, min_ratio=-1.0), "min_ratio"),
]


@pytest.mark.parametrize(("rule", "call", "field"), _RULES, ids=[r[0] for r in _RULES])
def test_invalid_config_raises(rule: str, call: Callable[[], object], field: str):
    """Value-range rules of section 3.2 raise ValueError naming the field."""
    with pytest.raises(ValueError, match=field):
        call()


def test_invalid_config_raises_case_rollout_n_steps():
    """case_rollout rejects case.n_steps < 1 (section 3.2) before tracing anything."""
    case = dataclasses.replace(get(_SMOKE_KEY).smoke_case(), n_steps=0)
    with pytest.raises(ValueError, match="n_steps"):
        case_rollout(case, True)


def test_int_config_accepted():
    """Integer h0, dJ and min_ratio are accepted and coerced to float (section 2.1 convention)."""
    assert step_sequence(1, 3) == (1.0, 0.5, 0.25)
    rec = taylor_remainders(_quadratic, _X2, _D2, 2, (0.5,))
    assert rec.dj == 2.0
    assert type(rec.dj) is float
    assert select_h0(jax.jit(_quadratic), _X2, _D2, 2, min_ratio=10) == 1e-2


# ---------------------------------------------------------------- jit, vmap, dtype, AD, retracing


def test_jit_equals_eager():
    """Remainders of a jitted J equal those of the eager J at round-off (Higham 2002 summation bound).

    Each r0 combines two evaluations of J, so the scale is the summed term magnitude at x0 and at x0 + h d, with
    n_ops = 4 N per evaluation (sin, square, product, sum).
    """
    x0, d, dj = _point()
    hs = step_sequence(1e-2)
    a = taylor_remainders(jax.jit(_j_sin), x0, d, dj, hs)
    b = taylor_remainders(_j_sin, x0, d, dj, hs)
    terms0 = float(jnp.sum(jnp.abs(jnp.sin(x0) * x0**2)))
    assert_roundoff(a.j0 - b.j0, scale=terms0, n_ops=4 * _N, dtype="float64", label="taylor_utils.jit.j0")
    for h, ra, rb in zip(hs, a.r0, b.r0, strict=True):
        xh = x0 + h * d
        scale = terms0 + float(jnp.sum(jnp.abs(jnp.sin(xh) * xh**2)))
        assert_roundoff(ra - rb, scale=scale, n_ops=4 * _N, dtype="float64", label="taylor_utils.jit.r0")


def test_float32_inputs_stay_float32():
    """float32 x0 and d evaluate J in float32 and the dense dot product in float32 (defect at float32 round-off)."""
    x0, d, dj = _point(jnp.float32)
    seen: list[jnp.dtype] = []

    def j(x: jax.Array) -> jax.Array:
        seen.append(x.dtype)
        return _j_sin(x)

    taylor_remainders(j, x0, d, dj, (1e-2, 5e-3, 2.5e-3))
    assert set(seen) == {jnp.dtype(jnp.float32)}
    a, x, v, w = (t.astype(jnp.float32) for t in _dense())
    out: list[jnp.dtype] = []

    def f(y: jax.Array) -> jax.Array:
        r = a @ y
        out.append(r.dtype)
        return r

    rec = dot_product_defect(f, x, v, w)
    assert set(out) == {jnp.dtype(jnp.float32)}
    assert_roundoff(rec.lhs - rec.rhs, scale=rec.scale, n_ops=2 * _N * _M, dtype="float32", label="taylor_utils.f32")


def test_vmap_rollout_batches():
    """Batching by vmap: the rollout over a batch of two states equals the per-member rollouts at round-off."""
    case = require_ad_mode(get(_SMOKE_KEY), "vjp_unrolled")
    phi, x0 = case_rollout(case, False)
    xs = jnp.stack([x0, x0 + 1e-3 * jax.random.normal(jax.random.key(0), x0.shape)])
    batched = jax.jit(jax.vmap(phi))(xs)
    single = jnp.stack([jax.jit(phi)(x) for x in xs])
    assert batched.shape == (2, *x0.shape)
    n_ops = case.n_steps * case.model.ops_per_step()
    assert_array_roundoff(batched, single, n_ops=n_ops, dtype="float64", label="taylor_utils.vmap")


def test_no_retrace():
    """Repeated jitted rollouts and repeated dot-product calls with equal shapes trace once."""
    case = require_ad_mode(get(_SMOKE_KEY), "vjp_checkpointed")
    phi, x0 = case_rollout(case, True)
    traced = eqx.debug.assert_max_traces(phi, max_traces=1)
    jitted = jax.jit(traced)
    jitted(x0)
    jitted(x0 + 1.0)
    a, x, v, w = _dense()
    lin = eqx.debug.assert_max_traces(lambda y: a @ y, max_traces=2)  # one jvp trace and one vjp trace per call
    dot_product_defect(lin, x, v, w)

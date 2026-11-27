"""Unit tests for cfdlab.dg.stepping: SSPRK3 with a limiter after every stage (contract section 3.15).

Cockburn and Shu 1989 (doi:10.1090/S0025-5718-1989-0983311-4): the RKDG step applies the limiter to every
Runge-Kutta stage and to the result; Shu and Osher 1988 (doi:10.1016/0021-9991(88)90177-5) for the SSPRK3 form.
The D4 checklist: hand values (limit = a u on y' = lambda y), the identity-limit reduction to Phase 02 SSPRK3,
conservation with the active TVB limiter, TypeError for unlimited models, dtypes, jit, vmap, check_grads, retracing.
LimitedSSPRK3 has no static configuration and therefore no ValueError rule.
"""

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractModel, SnapshotRecorder, SolverMetadata
from cfdlab.dg.limiters import TVBLimiter
from cfdlab.dg.mesh1d import DGMesh1D
from cfdlab.dg.operators import DGOperator1D
from cfdlab.dg.stepping import AbstractLimitedModel, LimitedSSPRK3
from cfdlab.fv.laws import Burgers
from cfdlab.fv.riemann.fluxes import Rusanov
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.unit

_META = SolverMetadata(
    key="test.limited_toy",
    family="toy",
    equations="local",
    ad_modes=frozenset({"jvp"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)


class _Scaled(AbstractModel[Any], AbstractLimitedModel):
    """Final test model. ``y' = lam y + c cos(t)`` with the linear 'limiter' ``limit(u) = a u``."""

    metadata: ClassVar[SolverMetadata] = _META
    lam: float = eqx.field(static=True)
    c: float = eqx.field(static=True, default=0.0)
    a: float = eqx.field(static=True, default=1.0)

    def explicit_rhs(self, s, t, params):
        """Return ``lam y + c cos(t)``."""
        return self.lam * s + self.c * jnp.cos(t)

    def implicit_rhs(self, s, t, params):
        """Return zeros (explicit model)."""
        return jnp.zeros_like(s)

    def limit(self, s):
        """Return ``a s``."""
        return self.a * s

    def conserved_totals(self, s):
        """Return an empty array: no conserved total is claimed."""
        return jnp.zeros((0,), s.dtype)

    def max_stable_dt(self, s, params):
        """Return 1 (the tests choose dt)."""
        return 1.0

    def ops_per_step(self) -> int:
        """Return 8."""
        return 8


class _Unlimited(AbstractModel[Any]):
    """Final test model without the limiter mixin."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return ``-s``."""
        return -s

    def implicit_rhs(self, s, t, params):
        """Return zeros."""
        return jnp.zeros_like(s)

    def conserved_totals(self, s):
        """Return an empty array: no conserved total is claimed."""
        return jnp.zeros((0,), s.dtype)

    def max_stable_dt(self, s, params):
        """Return 1 (the tests choose dt)."""
        return 1.0

    def ops_per_step(self) -> int:
        """Return 8."""
        return 8


class _BurgersTVB(AbstractModel[Any], AbstractLimitedModel):
    """Final test model. Strong-form DG Burgers (Rusanov) with the TVB limiter (Cockburn and Shu 1989)."""

    metadata: ClassVar[SolverMetadata] = _META
    operator: DGOperator1D
    limiter: TVBLimiter

    def explicit_rhs(self, s, t, params):
        """Return the DG right-hand side."""
        return self.operator.rhs(s)

    def implicit_rhs(self, s, t, params):
        """Return zeros."""
        return jnp.zeros_like(s)

    def limit(self, s):
        """Return the TVB-limited state."""
        return self.limiter(s, self.operator.mesh)[0]

    def conserved_totals(self, s):
        """Return the integral of u."""
        return self.operator.totals(s)

    def max_stable_dt(self, s, params):
        """Return 1 (the tests choose dt)."""
        return 1.0

    def ops_per_step(self) -> int:
        """Return 8."""
        return 8


def _burgers(m, k=16, p=2):
    op = DGOperator1D(DGMesh1D(k, p, 0.0, 1.0), Burgers(), Rusanov())
    s = 1.0 + 0.2 * jnp.sin(2.0 * jnp.pi * op.mesh.coordinates("dof"))
    return _BurgersTVB(op, TVBLimiter(m)), s


@pytest.mark.parametrize("a", [1.0, 0.9])
def test_hand_value_scaled_limit(a):
    """Hand value: y' = lam y with limit(u) = a u after every stage and the result (Cockburn and Shu 1989).

    With z = lam dt: u1 = a (1 + z), u2 = a (3/4 + u1 (1 + z)/4), y1 = a (1/3 + 2 u2 (1 + z)/3); a = 1 gives the
    SSPRK3 stability function 1 + z + z^2/2 + z^3/6 (z = -0.4: 0.669333...).
    """
    lam, dt = -2.0, 0.2
    z = lam * dt
    u1 = a * (1 + z)
    u2 = a * (0.75 + u1 * (1 + z) / 4)
    want = a * (1 / 3 + 2 * u2 * (1 + z) / 3)
    if a == 1.0:
        assert_roundoff(abs(want - (1 + z + z**2 / 2 + z**3 / 6)), scale=2.0, n_ops=8, dtype="float64", label="lssp.R")
    stepper = LimitedSSPRK3()
    model = _Scaled(lam, a=a)
    assert stepper.init(model, jnp.ones(1), 0.0, dt, None) is None
    got, ss = stepper.step(model, jnp.ones(1), None, 0.0, dt, None)
    assert ss is None
    assert_roundoff(abs(float(got[0]) - want), scale=2.0, n_ops=16, dtype="float64", label=f"lssp.hand.{a}")
    assert LimitedSSPRK3.order == 3


def test_identity_limit_is_ssprk3():
    """With limit = identity the step equals Phase 02 SSPRK3 (stage times t, t + dt, t + dt/2 included)."""
    model = _Scaled(-1.3, c=0.7)
    s = jnp.asarray([0.4, -1.1, 2.0])
    for t in (0.0, 0.35, 1.7):
        got = LimitedSSPRK3().step(model, s, None, t, 0.1, None)[0]
        want = SSPRK3().step(model, s, None, t, 0.1, None)[0]
        assert_array_roundoff(got, want, n_ops=24, dtype="float64", label="lssp.identity")


def test_inactive_tvb_equals_ssprk3():
    """TVB with M = sup|u''| = 0.2 (2 pi)^2 leaves smooth Burgers data alone: one step equals SSPRK3 of the DG model."""
    model, s = _burgers(0.2 * (2.0 * np.pi) ** 2)
    got = LimitedSSPRK3().step(model, s, None, 0.0, 0.01, None)[0]
    want = SSPRK3().step(model, s, None, 0.0, 0.01, None)[0]
    n_ops = 4 * 3**2 * 3
    assert_array_roundoff(got, want, n_ops=n_ops, dtype="float64", label="lssp.tvb_inactive")


def test_conservation_with_active_limiter():
    """Global conservation of the limited RKDG step: TVB (M = 0) preserves cell means, the scheme is conservative.

    integrate (Phase 02) over 8 steps, dt = 0.01; |totals(T) - totals(0)| at round-off with scale sum |w u| and
    n_ops = 8 steps times 4 (p + 1)^2 operations per element.
    """
    model, s = _burgers(0.0, k=8)
    limited = model.limiter(s, model.operator.mesh)[1]
    assert int(jnp.sum(limited)) > 0
    final, _ = integrate(
        model, LimitedSSPRK3(), s, t0=0.0, dt=0.01, n_snapshots=2, recorder=SnapshotRecorder((), 4), params=None
    )
    t0, t1 = model.operator.totals(s), model.operator.totals(final)
    scale = float(model.operator.totals(jnp.abs(s))[0])
    assert_roundoff(float(jnp.abs(t1 - t0)[0]), scale=scale, n_ops=8 * 4 * 9, dtype="float64", label="lssp.totals")


def test_requires_limited_model():
    """A model without AbstractLimitedModel raises TypeError in init and step (contract section 3.15)."""
    with pytest.raises(TypeError, match="AbstractLimitedModel"):
        LimitedSSPRK3().init(_Unlimited(), jnp.ones(2), 0.0, 0.1, None)
    with pytest.raises(TypeError, match="AbstractLimitedModel"):
        LimitedSSPRK3().step(_Unlimited(), jnp.ones(2), None, 0.0, 0.1, None)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract: float32 stays float32 (float64 too); the jitted step equals the eager one."""
    model, s = _burgers(0.0, k=8)
    s = s.astype(dtype)
    eager = LimitedSSPRK3().step(model, s, None, 0.0, 0.01, None)[0]
    jitted = eqx.filter_jit(lambda m, v: LimitedSSPRK3().step(m, v, None, 0.0, 0.01, None)[0])(model, s)
    assert eager.dtype == dtype
    assert eager.shape == s.shape
    tag = np.dtype(dtype).name
    assert_array_roundoff(jitted, eager, n_ops=4 * 9 * 3, dtype=tag, label=f"lssp.jit.{tag}")


def test_vmap_step():
    """The step batches over states: vmap equals the per-state loop."""
    model = _Scaled(-0.8, c=0.3, a=0.95)
    batch = jax.random.normal(jax.random.key(0), (4, 3))
    out = jax.vmap(lambda v: LimitedSSPRK3().step(model, v, None, 0.2, 0.1, None)[0])(batch)
    assert out.shape == batch.shape
    for k in range(4):
        want = LimitedSSPRK3().step(model, batch[k], None, 0.2, 0.1, None)[0]
        assert_array_roundoff(out[k], want, n_ops=24, dtype="float64", label="lssp.vmap")


def test_check_grads():
    """The step is smooth in the state, t and dt for a smooth limit: check_grads (fwd and rev)."""
    model = _Scaled(-0.8, c=0.3, a=0.95)

    def step(v, t, dt):
        return LimitedSSPRK3().step(model, v, None, t, dt, None)[0]

    args = (jnp.asarray([0.3, -0.7]), jnp.asarray(0.4), jnp.asarray(0.1))
    check_grads(jax.jit(step), args, order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted steps with equal shapes and traced t, dt trace once (eqx.debug.assert_max_traces)."""
    model, s = _burgers(0.0, k=8)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m, v, t, dt):
        return LimitedSSPRK3().step(m, v, None, t, dt, None)[0]

    first = run(model, s, jnp.asarray(0.0), jnp.asarray(0.01))
    second = run(model, first, jnp.asarray(0.01), jnp.asarray(0.01))
    assert first.shape == second.shape == s.shape


def test_int_config_accepted():
    """No static configuration; int t and dt are accepted (ScalarLike) and the state stays float."""
    out = LimitedSSPRK3().step(_Scaled(-1.0, a=1.0), jnp.ones(1), None, 0, 1, None)[0]
    assert out.dtype == jnp.float64
    assert_roundoff(abs(float(out[0]) - (1 - 1 + 0.5 - 1 / 6)), scale=3.0, n_ops=16, dtype="float64", label="lssp.int")

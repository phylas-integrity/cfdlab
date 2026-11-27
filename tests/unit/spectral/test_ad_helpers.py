"""cfdlab.spectral.ad: rollout_objective, the scalar rollout QoI used by the spectral AD tests.

Laws checked: ``rollout_objective`` is the composition ``qoi(integrate(model, stepper, to_state(u0),
...)[0])`` of Phase 0 ``cfdlab.time.integrate`` (contract section 3.9), so jitted and checkpointed it
equals the eager unrolled composition at round-off (section 9 table); a hand-computable forward Euler
step; two-level checkpointing leaves the gradient unchanged (Griewank and Walther 2000); plus the D4
unit-test checklist. The model is the test-local ``ToyDecay`` (``s' = -s^3 - s``); this file imports
neither ``cfdlab.registry`` nor ``cfdlab.registry.admodes`` (build step 7). No reference-registry key.
"""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractModel, SnapshotRecorder, SolverMetadata
from cfdlab.spectral.ad import rollout_objective
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.explicit import RK4, ForwardEuler
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

_META = SolverMetadata(
    key="test.ad_helpers_local",
    family="toy",
    equations="local",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)

DT = 0.05
N_SNAPSHOTS = 4
EVERY = 10
OPS_PER_STEP = 4


class ToyDecay(AbstractModel[jax.Array]):
    """Final test model. ``s' = -s^3`` (explicit) ``- s`` (implicit), section 9 table."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return the cubic decay ``-s^3``."""
        return -(s**3)

    def implicit_rhs(self, s, t, params):
        """Return the linear decay ``-s``."""
        return -s

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return OPS_PER_STEP


def _identity(u):
    return u


def _mean_square(s):
    return jnp.mean(s**2)


def _objective(checkpoint_inner, stepper=None, dt=DT, n_snapshots=N_SNAPSHOTS, every=EVERY):
    return rollout_objective(
        ToyDecay(),
        RK4() if stepper is None else stepper,
        dt,
        n_snapshots,
        every,
        {},
        to_state=_identity,
        qoi=_mean_square,
        checkpoint_inner=checkpoint_inner,
    )


def _u0(dtype=jnp.float64):
    return jnp.linspace(0.1, 1.0, 8, dtype=dtype)


def test_rollout_objective_matches_integrate():
    """Section 9: jit(rollout_objective, checkpointed) equals eager qoi(integrate(...)) at round-off."""
    u0 = _u0()
    got = jax.jit(_objective(True))(u0)
    with jax.disable_jit():
        s_final, _ = integrate(
            ToyDecay(),
            RK4(),
            u0,
            t0=0.0,
            dt=DT,
            n_snapshots=N_SNAPSHOTS,
            recorder=SnapshotRecorder((), EVERY),
            params={},
            checkpoint_inner=False,
        )
        ref = _mean_square(s_final)
    n_steps = N_SNAPSHOTS * EVERY
    assert_roundoff(
        float(got - ref),
        scale=float(jnp.abs(ref)),
        n_ops=n_steps * 4 * OPS_PER_STEP,
        dtype="float64",
        label="rollout_vs_integrate",
    )


def test_hand_value_forward_euler():
    """One forward Euler step s1 = s0 + dt (-s0^3 - s0): s0 = (1, 2), dt = 1/4 gives (1/2, -1/2), J = 1/4."""
    J = _objective(False, stepper=ForwardEuler(), dt=0.25, n_snapshots=1, every=1)
    val = J(jnp.array([1.0, 2.0]))
    assert_roundoff(float(val - 0.25), scale=0.25, n_ops=8, dtype="float64", label="rollout_hand_value")


def test_to_state_and_qoi_are_applied():
    """J(u0) = qoi(integrate(to_state(u0))): to_state = 2 u and qoi = sum composes as stated (section 3.9)."""
    J = rollout_objective(
        ToyDecay(),
        ForwardEuler(),
        0.25,
        1,
        1,
        {},
        to_state=lambda u: 2.0 * u,
        qoi=jnp.sum,
        checkpoint_inner=True,
    )
    # to_state(0.5, 1.0) = (1, 2) -> forward Euler (1/2, -1/2) -> sum 0.
    val = J(jnp.array([0.5, 1.0]))
    assert_roundoff(float(val), scale=1.0, n_ops=8, dtype="float64", label="rollout_compose")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("checkpoint_inner", [False, True])
def test_shape_dtype_and_jit_equals_eager(dtype, checkpoint_inner):
    """Scalar output; float32 stays float32; jit and eager agree at round-off of the dtype."""
    J = _objective(checkpoint_inner)
    u0 = _u0(dtype)
    eager = J(u0)
    jitted = jax.jit(J)(u0)
    assert eager.shape == ()
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    n_ops = N_SNAPSHOTS * EVERY * 4 * OPS_PER_STEP
    assert_roundoff(
        float(jitted - eager), scale=float(jnp.abs(eager)), n_ops=n_ops, dtype=dtype, label="rollout_jit_eager"
    )


def test_vmap_over_initial_states():
    """Batching by jax.vmap over initial states equals the per-sample objective."""
    J = _objective(True)
    batch = jnp.stack([_u0(), 0.5 * _u0(), _u0()[::-1]])
    got = jax.vmap(J)(batch)
    ref = jnp.stack([J(u) for u in batch])
    assert got.shape == (3,)
    assert_array_roundoff(got, ref, n_ops=N_SNAPSHOTS * EVERY * 4 * OPS_PER_STEP, dtype="float64", label="rollout_vmap")


@pytest.mark.parametrize("checkpoint_inner", [False, True])
def test_check_grads(checkpoint_inner):
    """check_grads order 1 in forward and reverse mode (jvp, vjp_unrolled, vjp_checkpointed)."""
    J = _objective(checkpoint_inner)
    check_grads(jax.jit(J), (_u0(),), order=1, modes=["fwd", "rev"])


def test_checkpointed_gradient_equals_unrolled():
    """Two-level checkpointing changes memory, not the gradient (Griewank and Walther 2000)."""
    u0 = _u0()
    g_ckpt = jax.grad(_objective(True))(u0)
    g_plain = jax.grad(_objective(False))(u0)
    assert g_ckpt.dtype == jnp.float64
    assert_array_roundoff(
        g_ckpt, g_plain, n_ops=N_SNAPSHOTS * EVERY * 4 * OPS_PER_STEP, dtype="float64", label="rollout_ckpt_grad"
    )


@pytest.mark.parametrize(("field", "kwargs"), [("n_snapshots", {"n_snapshots": 0}), ("every", {"every": 0})])
def test_invalid_config_raises(field, kwargs):
    """n_snapshots < 1 and every < 1 define no rollout: ValueError naming the field."""
    with pytest.raises(ValueError, match=field):
        _objective(True, **kwargs)


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    J = _objective(True)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(u):
        return J(u)

    for scale in (1.0, 0.5, 0.25):
        f(scale * _u0())

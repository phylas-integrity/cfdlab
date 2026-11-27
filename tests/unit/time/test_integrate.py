"""cfdlab.time.integrate: nested scan with two-level checkpointing (criterion P00-C10).

Checks the four Phase 0 properties of KICKOFF Appendix D2: bitwise agreement with a Python
loop, checkpointed gradient equal to the plain gradient to round-off, memory scaling, and
whether eqx.filter_checkpoint is needed for models with non-array leaves.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.testing.fixtures import RK4, CubicDecay, LinearDecay, TotalMass, TraceEcho
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

PARAMS = {"k": jnp.asarray(0.7)}


def _run(model, u0, *, n_snap, every, dt=1e-2, params=PARAMS, ckpt=True, observables=None):
    rec = SnapshotRecorder(observables=(TotalMass(),) if observables is None else observables, every=every)
    return integrate(
        model, RK4(), u0, t0=0.0, dt=dt, n_snapshots=n_snap, recorder=rec, params=params, checkpoint_inner=ckpt
    )


def _u0(n=64):
    return jnp.linspace(0.5, 1.5, n)


@pytest.mark.parametrize("model", [LinearDecay(), CubicDecay()], ids=["linear", "cubic"])
def test_scan_equals_python_loop_bitwise(model):
    """The jitted nested scan reproduces a Python loop of jitted RK4 steps bit for bit on CPU."""
    n_snap, every, dt = 5, 7, 1e-2
    s_scan, (mass,) = jax.jit(lambda u: _run(model, u, n_snap=n_snap, every=every, dt=dt))(_u0())
    step = jax.jit(lambda s, t: RK4().step(model, s, None, t, dt, PARAMS)[0])
    s, t, masses = _u0(), jnp.asarray(0.0), []
    for _ in range(n_snap):
        for _ in range(every):
            s, t = step(s, t), t + dt
        masses.append(jnp.sum(s))
    assert jnp.array_equal(s_scan, s)
    assert jnp.array_equal(mass, jnp.stack(masses))


def test_snapshot_times():
    """Snapshot j is recorded at t = (j + 1) * every * dt."""
    _, (times,) = _run(LinearDecay(), _u0(), n_snap=4, every=3, dt=0.25, observables=(TraceEcho(),))
    assert_array_roundoff(times, 0.25 * 3 * np.arange(1, 5), n_ops=12, dtype="float64", label="snapshot_times")


def test_rk4_order_through_integrate():
    """RK4 driven by integrate converges at order 4 to u0 exp(-k t) (Hairer, Norsett, Wanner 1993)."""
    u0, t_end, k = _u0(8), 1.0, 0.7
    hs, errs = [], []
    for n in (8, 16, 32, 64):
        s, _ = _run(LinearDecay(), u0, n_snap=1, every=n, dt=t_end / n)
        hs.append(t_end / n)
        errs.append(float(jnp.max(jnp.abs(s - u0 * jnp.exp(-k * t_end)))))
    assert_convergence_order(hs, errs, expected=4.0, reference_abs=float(jnp.max(u0)), label="rk4_integrate")


def _loss(model, ckpt, n_snap=8, every=8):
    def J(u0, k):
        s, (mass,) = _run(model, u0, n_snap=n_snap, every=every, params={"k": k}, ckpt=ckpt)
        return jnp.sum(s**2) + jnp.sum(mass)

    return J


def test_checkpointed_gradient_equals_plain():
    """Rematerialization changes memory, not values: gradients agree to round-off."""
    u0, k = _u0(), jnp.asarray(0.7)
    g_ck = jax.grad(_loss(CubicDecay(), True), argnums=(0, 1))(u0, k)
    g_pl = jax.grad(_loss(CubicDecay(), False), argnums=(0, 1))(u0, k)
    n_ops = 64 * CubicDecay().ops_per_step() * 2
    for a, b in zip(g_ck, g_pl, strict=True):
        assert_array_roundoff(a, b, n_ops=n_ops, dtype="float64", label="ckpt_vs_plain_grad")


def test_forward_mode_matches_reverse():
    """Declared jvp mode: the directional derivative equals <grad J, v>."""
    u0 = _u0()
    v = jax.random.normal(jax.random.key(1), u0.shape)
    J = lambda u: _loss(CubicDecay(), True)(u, jnp.asarray(0.7))  # noqa: E731
    _, jv = jax.jvp(J, (u0,), (v,))
    vjp = jnp.vdot(jax.grad(J)(u0), v)
    assert_array_roundoff(jv, vjp, n_ops=64 * 32 * 4, dtype="float64", label="jvp_vs_vjp")


def _temp_bytes(n_snap, every, ckpt, n=2000):
    J = _loss(CubicDecay(), ckpt, n_snap=n_snap, every=every)
    compiled = jax.jit(jax.grad(J)).lower(jnp.ones(n), jnp.asarray(0.7)).compile()
    return compiled.memory_analysis().temp_size_in_bytes, n * 8


# Working buffers beyond the saved carries (cotangent, current carry, RK4 stage temporaries).
# Measured in Phase 0 at exactly 2 states for every configuration; 4 leaves headroom.
WORK_STATES = 4


@pytest.mark.parametrize(("n_snap", "every"), [(16, 16), (32, 32), (16, 64), (64, 16)])
def test_memory_two_level_checkpointing(n_snap, every):
    """Checkpointed reverse mode stores O(n_snapshots + every) states; plain stores O(total steps).

    Griewank and Walther (2000), doi:10.1145/347837.347846: two-level checkpointing keeps one
    carry per snapshot plus one carry per step of the single segment being replayed.
    """
    ck, state = _temp_bytes(n_snap, every, True)
    plain, _ = _temp_bytes(n_snap, every, False)
    total = n_snap * every
    msg = (
        f"ckpt={ck / state:.1f} states, plain={plain / state:.1f} states, n_snap+every={n_snap + every}, total={total}"
    )
    assert ck <= (n_snap + every + WORK_STATES) * state, msg
    assert plain >= total * state, msg


def test_filter_checkpoint_and_non_array_leaves():
    """eqx.filter_checkpoint exists in the pinned Equinox; integrate does not need it.

    integrate closes over the model, so jax.checkpoint never sees its non-array leaves (the
    str field LinearDecay.label). Passing such a model as an argument does need filtering.
    """
    assert hasattr(eqx, "filter_checkpoint")
    model = LinearDecay(label="non-array leaf")
    g = jax.grad(lambda u: jnp.sum(_run(model, u, n_snap=2, every=3)[0]))(_u0())
    assert g.shape == (64,)

    def rhs(m, u):
        return m.explicit_rhs(u, 0.0, PARAMS)

    with pytest.raises(TypeError):
        jax.checkpoint(rhs)(model, _u0())
    out = eqx.filter_checkpoint(rhs)(model, _u0())
    assert jnp.array_equal(out, rhs(model, _u0()))

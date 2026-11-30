"""cfdlab.ml.optim: Adam (Kingma and Ba, Algorithm 1) and BFGS refinement (Phase 12 section 3.6).

Measured runtime (loaded laptop, step 2): see the commit message; no case above 10 s.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.ml.optim import AdamState, adam_init, adam_update, refine_bfgs, train_adam
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff

pytestmark = pytest.mark.unit

LR, B1, B2, EPS = 1e-3, 0.9, 0.999, 1e-8  # contract section 2.2 defaults
P0 = np.asarray([0.5, -1.0, 2.0])
G1 = np.asarray([0.3, -0.2, 1.5])
G2 = np.asarray([-0.1, 0.4, 0.7])
ADAM_OPS = 24  # two updates of about a dozen flops per entry (moments, bias corrections, sqrt, divide, axpy)
BFGS_OPS = 16  # flops of the loss gradient: the converged minimizer is fixed to the round-off of its evaluation


class _Net(eqx.Module):
    """Module with an inexact weight, an integer array leaf and a static field (partition test)."""

    w: jax.Array
    idx: jax.Array
    name: str = eqx.field(static=True)


def _hand_two_steps(p0, g1, g2):
    """Hand-expanded Algorithm 1 of Kingma and Ba for t = 1, 2 (NumPy float64)."""
    p1 = p0 - LR * (g1 / (np.abs(g1) + EPS))  # t = 1: m_hat = g1, v_hat = g1^2
    m2 = B1 * (1 - B1) * g1 + (1 - B1) * g2
    v2 = B2 * (1 - B2) * g1**2 + (1 - B2) * g2**2
    p2 = p1 - LR * ((m2 / (1 - B1**2)) / (np.sqrt(v2 / (1 - B2**2)) + EPS))
    return p1, p2, m2, v2


def _quad_loss(p):
    c = jnp.asarray([1.0, -2.0, 0.5], p["a"].dtype)
    return 0.5 * jnp.sum((p["a"] - c) ** 2) + jnp.sum(jnp.sin(p["b"]) ** 2)


def _quad_params(dtype=jnp.float64):
    return {"a": jnp.asarray([0.0, 0.0, 0.0], dtype), "b": jnp.asarray([0.3, -0.7], dtype)}


def _rosenbrock(p):
    return (1.0 - p["x"]) ** 2 + 100.0 * (p["y"] - p["x"] ** 2) ** 2


def test_adam_init_zero_moments():
    """Algorithm 1 initialization: m_0 = v_0 = 0, t = 0; non-inexact leaves carry no moments."""
    net = _Net(w=jnp.asarray([1.0, 2.0]), idx=jnp.asarray([0, 1]), name="n")
    st = adam_init(net)
    assert isinstance(st, AdamState)
    assert int(st.count) == 0
    assert jnp.issubdtype(st.count.dtype, jnp.integer)
    assert st.count.shape == ()
    np.testing.assert_array_equal(np.asarray(st.m.w), np.zeros(2))
    np.testing.assert_array_equal(np.asarray(st.v.w), np.zeros(2))
    assert st.m.idx is None
    assert st.v.idx is None


def test_adam_two_step_hand_case():
    """Kingma and Ba (2015) Algorithm 1, two bias-corrected steps against the hand-expanded update."""
    p1_ref, p2_ref, m2_ref, v2_ref = _hand_two_steps(P0, G1, G2)
    params = {"p": jnp.asarray(P0)}
    st = adam_init(params)
    params1, st = adam_update({"p": jnp.asarray(G1)}, st, params)
    assert int(st.count) == 1
    assert_array_roundoff(params1["p"], p1_ref, n_ops=ADAM_OPS, dtype="float64", label="optim.adam_hand.p1")
    params2, st = adam_update({"p": jnp.asarray(G2)}, st, params1)
    assert int(st.count) == 2
    assert_array_roundoff(params2["p"], p2_ref, n_ops=ADAM_OPS, dtype="float64", label="optim.adam_hand.p2")
    assert_array_roundoff(st.m["p"], m2_ref, n_ops=ADAM_OPS, dtype="float64", label="optim.adam_hand.m2")
    assert_array_roundoff(st.v["p"], v2_ref, n_ops=ADAM_OPS, dtype="float64", label="optim.adam_hand.v2")
    # The first step has magnitude lr |g| / (|g| + eps), just below lr (Kingma and Ba section 2.1).
    step1 = np.abs(np.asarray(params1["p"]) - P0)
    assert_positive(LR - step1, scale=LR, label="optim.adam_hand.step_below_lr")


def test_adam_static_parts_pass_through():
    """Partition by eqx.is_inexact_array: integer leaves and static fields are returned unchanged."""
    net = _Net(w=jnp.asarray([1.0, 2.0]), idx=jnp.asarray([3, 4]), name="n")
    grads = eqx.filter_grad(lambda m: jnp.sum(m.w**2))(net)
    new, st = adam_update(grads, adam_init(net), net)
    np.testing.assert_array_equal(np.asarray(new.idx), np.asarray([3, 4]))
    assert new.name == "n"
    assert st.m.idx is None
    assert_array_roundoff(
        new.w,
        np.asarray([1.0, 2.0]) - LR * (np.asarray([2.0, 4.0]) / (np.asarray([2.0, 4.0]) + EPS)),
        n_ops=ADAM_OPS,
        dtype="float64",
        label="optim.adam_static.w",
    )


def test_train_adam_equals_update_loop():
    """train_adam is the scan of adam_update on filter_value_and_grad; losses are the pre-update values."""
    n = 20
    p_scan, losses = train_adam(_quad_loss, _quad_params(), n, lr=1e-2)
    p, st, ref = _quad_params(), adam_init(_quad_params()), []
    for _ in range(n):
        val, g = eqx.filter_value_and_grad(_quad_loss)(p)
        ref.append(float(val))
        p, st = adam_update(g, st, p, lr=1e-2)
    assert losses.shape == (n,)
    assert losses.dtype == jnp.float64
    assert_array_roundoff(losses, np.asarray(ref), n_ops=20 * n, dtype="float64", label="optim.train_loop.losses")
    for k in ("a", "b"):
        assert_array_roundoff(p_scan[k], p[k], n_ops=20 * n, dtype="float64", label=f"optim.train_loop.{k}")
    assert_positive(losses[0] - losses[-1], scale=float(losses[0]), label="optim.train_loop.decrease")


def test_train_adam_one_trace():
    """One lax.scan, one compile: the loss is traced once for any n_steps."""
    calls = []

    def loss(p):
        calls.append(1)
        return _quad_loss(p)

    _, losses = train_adam(loss, _quad_params(), 7)
    assert losses.shape == (7,)
    assert len(calls) == 1


def test_refine_bfgs_rosenbrock():
    """BFGS (Nocedal and Wright, Algorithm 6.1) reaches the Rosenbrock minimum (1, 1) from (-1.2, 1)."""
    p0 = {"x": jnp.asarray(-1.2), "y": jnp.asarray(1.0)}
    p, n = refine_bfgs(_rosenbrock, p0, max_steps=200)
    assert isinstance(n, int)
    err = max(abs(float(p["x"]) - 1.0), abs(float(p["y"]) - 1.0))
    f = float(_rosenbrock(p))
    print(f"rosenbrock: steps {n}, err {err:.3e}, f {f:.3e}")
    assert_positive([200 - n], scale=200.0, label="optim.bfgs_rosenbrock.steps_below_cap")
    # Superlinear convergence: the error is at round-off of the minimizer x* = (1, 1) (scale 1).
    assert_roundoff(err, scale=1.0, n_ops=BFGS_OPS, dtype="float64", label="optim.bfgs_rosenbrock.err")


def test_refine_bfgs_module_static_parts():
    """refine_bfgs ravels only the inexact leaves: integer and static parts of a Module pass through."""
    net = _Net(w=jnp.asarray([0.0, 3.0]), idx=jnp.asarray([5]), name="q")
    new, _ = refine_bfgs(lambda m: jnp.sum((m.w - jnp.asarray([1.0, -1.0])) ** 2), net, max_steps=50)
    np.testing.assert_array_equal(np.asarray(new.idx), np.asarray([5]))
    assert new.name == "q"
    assert_array_roundoff(new.w, np.asarray([1.0, -1.0]), n_ops=BFGS_OPS, dtype="float64", label="optim.bfgs_quad.w")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit(dtype):
    """Dtype contract: float32 stays float32, float64 stays float64; jitted adam_update equals eager."""
    params = {"p": jnp.asarray(P0, dtype)}
    grads = {"p": jnp.asarray(G1, dtype)}
    st = adam_init(params)
    eager, st_e = adam_update(grads, st, params)
    jitted, st_j = eqx.filter_jit(adam_update)(grads, st, params)
    assert eager["p"].dtype == dtype
    assert st_e.m["p"].dtype == dtype
    assert st_e.v["p"].dtype == dtype
    assert_array_roundoff(jitted["p"], eager["p"], n_ops=ADAM_OPS, dtype=dtype, label=f"optim.jit.{dtype.__name__}")
    assert int(st_j.count) == int(st_e.count) == 1
    p, losses = train_adam(_quad_loss, _quad_params(dtype), 3)
    assert losses.dtype == dtype
    assert p["a"].dtype == dtype


def test_vmap_adam_update():
    """adam_update is elementwise: vmap over a batch of parameters equals the per-item loop."""
    pb = jnp.stack([jnp.asarray(P0), jnp.asarray(G2)])
    gb = jnp.stack([jnp.asarray(G1), jnp.asarray(P0)])
    out, st = jax.vmap(lambda p, g: adam_update({"p": g}, adam_init({"p": p}), {"p": p}))(pb, gb)
    assert out["p"].shape == (2, 3)
    assert st.count.shape == (2,)
    for b in range(2):
        one, _ = adam_update({"p": gb[b]}, adam_init({"p": pb[b]}), {"p": pb[b]})
        assert_array_roundoff(out["p"][b], one["p"], n_ops=ADAM_OPS, dtype="float64", label="optim.vmap")


def test_check_grads_adam_update():
    """adam_update is smooth in (grads, params) for nonzero moments: check_grads order 1, forward and reverse."""
    st = adam_init({"p": jnp.asarray(P0)})
    _, st = adam_update({"p": jnp.asarray(G1)}, st, {"p": jnp.asarray(P0)})

    def f(g, p):
        return adam_update({"p": g}, st, {"p": p})[0]["p"]

    check_grads(f, (jnp.asarray(G2), jnp.asarray(P0)), order=1, modes=("fwd", "rev"))


def test_no_retracing():
    """Repeated jitted adam_update calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def step(g, st, p):
        return adam_update(g, st, p)

    params = {"p": jnp.asarray(P0)}
    st = adam_init(params)
    p1, st = step({"p": jnp.asarray(G1)}, st, params)
    p2, st = step({"p": jnp.asarray(G2)}, st, p1)
    assert int(st.count) == 2
    assert not bool(jnp.array_equal(p1["p"], p2["p"]))


_P = {"p": jnp.asarray(P0)}
_G = {"p": jnp.asarray(G1)}
INVALID = {
    "lr_zero": (lambda: adam_update(_G, adam_init(_P), _P, lr=0.0), "lr"),
    "lr_negative": (lambda: adam_update(_G, adam_init(_P), _P, lr=-1e-3), "lr"),
    "b1_negative": (lambda: adam_update(_G, adam_init(_P), _P, b1=-0.1), "b1"),
    "b1_one": (lambda: adam_update(_G, adam_init(_P), _P, b1=1.0), "b1"),
    "b2_negative": (lambda: adam_update(_G, adam_init(_P), _P, b2=-0.5), "b2"),
    "b2_one": (lambda: adam_update(_G, adam_init(_P), _P, b2=1.0), "b2"),
    "train_lr_zero": (lambda: train_adam(_quad_loss, _quad_params(), 3, lr=0.0), "lr"),
    "n_steps_zero": (lambda: train_adam(_quad_loss, _quad_params(), 0), "n_steps"),
    "max_steps_zero": (
        lambda: refine_bfgs(_rosenbrock, {"x": jnp.asarray(0.0), "y": jnp.asarray(0.0)}, max_steps=0),
        "max_steps",
    ),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of section 3.6 (lr > 0, b1 and b2 in [0, 1), step counts >= 1) raise ValueError."""
    make, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()

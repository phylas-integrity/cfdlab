"""cfdlab.ml.deeponet: DeepONet (Phase 12 section 3.9, unit-tested only).

Measured runtime (loaded laptop, step 10): see the commit message; no case above 10 s.
"""

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.ml.deeponet import DeepONet
from cfdlab.ml.layers import MLP
from cfdlab.ml.optim import train_adam
from cfdlab.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

ONET_OPS = 256  # two small MLPs (dot products of length <= 16, one activation per entry) and a p-term sum

M, DY, P = 8, 1, 5
BRANCH = (M, 12, P)
TRUNK = (DY, 12, P)


def _net(seed=0, activation: Literal["tanh", "gelu"] = "tanh"):
    return DeepONet(BRANCH, TRUNK, activation, key=jax.random.key(seed))


def _set_mlp(mlp, ws, bs):
    return eqx.tree_at(lambda m: (m.weights, m.biases), mlp, (tuple(ws), tuple(bs)))


def _inputs(seed=1, q=6, dtype=jnp.float64):
    ku, ky = jax.random.split(jax.random.key(seed))
    return jax.random.normal(ku, (M,), dtype), jax.random.uniform(ky, (q, DY), dtype)


def test_hand_case():
    """G(u)(y) = sum_k b_k(u) t_k(y) + b0 (Lu et al. 2021, eq. 2), t = tanh(W_t y + c_t), b linear, vs NumPy."""
    wb = np.asarray([[1.0, -0.5], [0.25, 2.0]])
    bb = np.asarray([0.1, -0.2])
    wt = np.asarray([[0.5], [-1.5]])
    bt = np.asarray([0.3, 0.05])
    net = DeepONet((2, 2), (1, 2), "tanh", key=jax.random.key(0))
    net = eqx.tree_at(lambda n: n.branch, net, _set_mlp(net.branch, [jnp.asarray(wb)], [jnp.asarray(bb)]))
    net = eqx.tree_at(lambda n: n.trunk, net, _set_mlp(net.trunk, [jnp.asarray(wt)], [jnp.asarray(bt)]))
    net = eqx.tree_at(lambda n: n.b0, net, jnp.asarray(0.7))
    u = np.asarray([0.4, -1.1])
    y = np.asarray([[0.0], [0.5], [-2.0]])
    b = wb @ u + bb
    ref = np.tanh(y @ wt.T + bt) @ b + 0.7  # trunk output activated (amendment 6), branch output linear
    out = net(jnp.asarray(u), jnp.asarray(y))
    assert out.shape == (3,)
    assert_array_roundoff(out, ref, n_ops=8, dtype="float64", label="deeponet.hand")


def test_components_and_init():
    """Branch MLP(m -> p) and trunk MLP(d_y -> p) are the layers.MLP of split(key); b0 initialized to zero."""
    key = jax.random.key(3)
    net = DeepONet(BRANCH, TRUNK, "gelu", key=key)
    kb, kt = jax.random.split(key)
    ref_b = MLP(BRANCH, "gelu", key=kb)
    ref_t = MLP(TRUNK, "gelu", key=kt)
    got = jax.tree.leaves(net.branch) + jax.tree.leaves(net.trunk)
    for a, r in zip(got, jax.tree.leaves((ref_b, ref_t)), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(r))
    assert net.branch.sizes == BRANCH
    assert net.trunk.sizes == TRUNK
    assert net.b0.shape == ()
    assert float(net.b0) == 0.0


def test_linear_in_branch_output():
    """For a fixed trunk G is affine in the branch output (Lu et al. 2021, branch-trunk dot product).

    With the branch output layer W = a W1 + c W2 (bias likewise), G - b0 = a (G1 - b0) + c (G2 - b0).
    """
    net = eqx.tree_at(lambda n: n.b0, _net(), jnp.asarray(0.3))
    u, y = _inputs()
    k1, k2, k3, k4 = jax.random.split(jax.random.key(9), 4)
    w1, w2 = jax.random.normal(k1, (P, 12)), jax.random.normal(k2, (P, 12))
    c1, c2 = jax.random.normal(k3, (P,)), jax.random.normal(k4, (P,))
    a, c = 1.7, -0.6

    def with_last(w, bias):
        return eqx.tree_at(lambda n: (n.branch.weights[-1], n.branch.biases[-1]), net, (w, bias))

    g1 = with_last(w1, c1)(u, y) - net.b0
    g2 = with_last(w2, c2)(u, y) - net.b0
    g = with_last(a * w1 + c * w2, a * c1 + c * c2)(u, y) - net.b0
    assert_array_roundoff(g, a * g1 + c * g2, n_ops=ONET_OPS, dtype="float64", label="deeponet.branch_linearity")


def test_pointwise_in_y_and_vmap():
    """The trunk acts per query point: G(u)(y)[i] = G(u)(y[i:i+1]); vmap over a batch of (u, y) equals the loop."""
    net = _net()
    u, y = _inputs(q=7)
    full = net(u, y)
    assert full.shape == (7,)
    for i in range(7):
        assert_array_roundoff(
            full[i : i + 1], net(u, y[i : i + 1]), n_ops=ONET_OPS, dtype="float64", label="deeponet.pointwise"
        )
    ub = jax.random.normal(jax.random.key(4), (3, M))
    yb = jax.random.uniform(jax.random.key(5), (3, 7, DY))
    batch = jax.vmap(net)(ub, yb)
    assert batch.shape == (3, 7)
    for b in range(3):
        assert_array_roundoff(batch[b], net(ub[b], yb[b]), n_ops=ONET_OPS, dtype="float64", label="deeponet.vmap")
    shared = jax.vmap(lambda yy: net(u, yy))(yb)
    assert shared.shape == (3, 7)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_jit(dtype):
    """Dtype contract (float32 stays float32) and jit equals eager."""
    net = _net(seed=2, activation="gelu")
    u, y = _inputs(seed=6, dtype=dtype)
    eager = net(u, y)
    jitted = eqx.filter_jit(lambda n, a, b: n(a, b))(net, u, y)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=ONET_OPS, dtype=dtype, label=f"deeponet.jit.{dtype.__name__}")


@pytest.mark.parametrize("activation", ["tanh", "gelu"])
def test_check_grads(activation):
    """DeepONet is smooth in u, y, the branch and trunk weights and b0: check_grads order 1 (float64)."""
    net = _net(seed=7, activation=activation)
    u, y = _inputs(seed=8, q=3)

    def f(u, y, wb, wt, b0):
        # check_grads passes NumPy arrays; beartype requires jax arrays (section 2.1).
        n = eqx.tree_at(
            lambda n: (n.branch.weights[0], n.trunk.weights[-1], n.b0),
            net,
            (jnp.asarray(wb), jnp.asarray(wt), jnp.asarray(b0)),
        )
        return n(jnp.asarray(u), jnp.asarray(y))

    args = (u, y, net.branch.weights[0], net.trunk.weights[-1], jnp.asarray(0.2))
    check_grads(f, args, order=1, modes=("fwd", "rev"))


def test_no_retracing():
    """Repeated jitted DeepONet calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(n, u, y):
        return n(u, y)

    net = _net()
    u1, y1 = _inputs(seed=10)
    u2, y2 = _inputs(seed=11)
    assert not bool(jnp.array_equal(run(net, u1, y1), run(net, u2, y2)))


# ---------------------------------------------------------------- training on the antiderivative operator

N_FUNC, N_SENS, N_Q, N_MODES, N_STEPS = 64, 32, 16, 4, 500


def _antiderivative_data():
    """Antiderivative data: 64 random Fourier inputs on 32 sensors and their exact integrals at 16 query points.

    u(x) = sum_k (a_k sin 2 pi k x + c_k cos 2 pi k x) / k, k = 1..4, a, c ~ N(0, 1) from key 20, and
    s(y) = int_0^y u = sum_k (a_k (1 - cos 2 pi k y) + c_k sin 2 pi k y) / (2 pi k^2).
    """
    ka, kc = jax.random.split(jax.random.key(20))
    k = jnp.arange(1, N_MODES + 1, dtype=jnp.float64)
    a = jax.random.normal(ka, (N_FUNC, N_MODES)) / k
    c = jax.random.normal(kc, (N_FUNC, N_MODES)) / k
    x = jnp.arange(N_SENS, dtype=jnp.float64) / N_SENS
    yq = jnp.arange(N_Q, dtype=jnp.float64) / N_Q
    u = a @ jnp.sin(2 * jnp.pi * k[:, None] * x) + c @ jnp.cos(2 * jnp.pi * k[:, None] * x)
    two_pi_k = 2 * jnp.pi * k[:, None]
    s = a @ ((1 - jnp.cos(two_pi_k * yq)) / two_pi_k) + c @ (jnp.sin(two_pi_k * yq) / two_pi_k)
    return u, yq[:, None], s


@pytest.mark.slow  # measured 55 s loaded; ratio 9.01 vs 10 (amendment 6)
@pytest.mark.known_shortfall  # withdrawn as a recorded shortfall by human ruling 2026-12-02; threshold unchanged
def test_antiderivative_training_reduces_loss():
    """Universal approximation of operators (Chen and Chen 1995; Lu et al. 2021): training reduces the loss.

    500 Adam steps (lr 1e-3, keys 20 and 21) on the antiderivative operator of 64 random Fourier inputs reduce
    the mean-square loss by a factor >= 10 (section 3.9).
    """
    u, yq, s = _antiderivative_data()
    net = DeepONet((N_SENS, 32, 16), (1, 32, 16), "tanh", key=jax.random.key(21))

    def loss(n):
        pred = jax.vmap(lambda ui: n(ui, yq))(u)
        return jnp.mean((pred - s) ** 2)

    trained, hist = train_adam(loss, net, N_STEPS, lr=1e-3)
    final = float(loss(trained))
    ratio = float(hist[0]) / final
    print(f"deeponet.train: loss0 {float(hist[0]):.3e} final {final:.3e} ratio {ratio:.1f}")
    assert hist.shape == (N_STEPS,)
    assert ratio >= 10.0


# ---------------------------------------------------------------- invalid configuration

_K = jax.random.key(0)
INVALID = {
    "latent_mismatch": (lambda: DeepONet((4, 8, 5), (1, 8, 6), "tanh", key=_K), "latent"),
    "branch_one_size": (lambda: DeepONet((5,), (1, 5), "tanh", key=_K), "sizes"),
    "trunk_zero_size": (lambda: DeepONet((4, 5), (1, 0, 5), "tanh", key=_K), "sizes"),
    "u_length": (lambda: _net()(jnp.zeros(M + 1), jnp.zeros((3, DY))), "sensors"),
    "y_dim": (lambda: _net()(jnp.zeros(M), jnp.zeros((3, DY + 1))), "d_y"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules: equal branch and trunk latent width p, MLP size rules, u of length m and y of width d_y."""
    make, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()

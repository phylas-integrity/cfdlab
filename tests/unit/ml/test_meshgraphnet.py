"""cfdlab.ml.meshgraphnet: MeshGraphNet encode-process-decode (Phase 12 section 3.9).

Measured runtime (loaded laptop, step 11): 160 s for the file; check_grads 80 s, dense loop 14 s, dtype/jit/vmap
13 s, ring shift 10 s (marked slow by measurement); every other case below 7 s.
"""

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.ml.layers import MLP
from cfdlab.ml.meshgraphnet import MeshGraphNet
from cfdlab.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

# Rounding budget of one forward pass: each MLP layer is a dot product of length <= 3 width plus one activation,
# four MLPs per message step, and the sum aggregation adds at most `degree` terms per node. With width 8 and 2
# message steps: about 2 (4 MLPs x 3 layers x 24) + degree, rounded up.
MGN_OPS = 1024


def _graph():
    """Build a directed graph on 5 nodes with unequal in-degrees (node 4 has none), plus features."""
    senders = jnp.asarray([0, 1, 2, 3, 0, 2, 1], dtype=jnp.int32)
    receivers = jnp.asarray([1, 2, 3, 0, 2, 0, 0], dtype=jnp.int32)
    nodes = jax.random.normal(jax.random.key(11), (5, 3))
    edges = jax.random.normal(jax.random.key(12), (7, 2))
    return nodes, senders, receivers, edges


def _net(n_message=2, width=8, out=2, seed=0, activation: Literal["tanh", "gelu"] = "gelu"):
    return MeshGraphNet(3, 2, width, n_message, out, key=jax.random.key(seed), activation=activation)


def _dense_loop(net, nodes, senders, receivers, edges):
    """Evaluate the reference pass: one MLP call per node and edge, an explicit Python sum per receiver."""
    v, e = nodes.shape[0], edges.shape[0]
    snd = [int(s) for s in np.asarray(senders)]
    rcv = [int(r) for r in np.asarray(receivers)]
    h = [net.node_encoder(nodes[i]) for i in range(v)]
    g = [net.edge_encoder(edges[k]) for k in range(e)]
    for edge_mlp, node_mlp in zip(net.edge_mlps, net.node_mlps, strict=True):
        g = [g[k] + edge_mlp(jnp.concatenate([g[k], h[snd[k]], h[rcv[k]]])) for k in range(e)]
        agg = []
        for i in range(v):
            s = jnp.zeros_like(h[i])
            for k in range(e):
                if rcv[k] == i:
                    s = s + g[k]
            agg.append(s)
        h = [h[i] + node_mlp(jnp.concatenate([h[i], agg[i]])) for i in range(v)]
    return jnp.stack([net.decoder(h[i]) for i in range(v)])


@pytest.mark.slow  # measured above 10 s on the loaded laptop (step 11)
@pytest.mark.parametrize("activation", ["tanh", "gelu"])
def test_against_dense_loop(activation: Literal["tanh", "gelu"]):
    """Encode-process-decode with segment-sum aggregation equals the per-edge loop (Pfaff et al. 2021, eqs 1-2)."""
    net = _net(activation=activation)
    nodes, senders, receivers, edges = _graph()
    y = net(nodes, senders, receivers, edges)
    ref = _dense_loop(net, nodes, senders, receivers, edges)
    assert y.shape == (5, 2)
    assert_array_roundoff(y, ref, n_ops=MGN_OPS, dtype="float64", label=f"meshgraphnet.dense_loop.{activation}")


def test_structure_and_key_split():
    """Init: split(key, 2 n_message + 3) feeds node encoder, edge encoder, the processor pairs, then the decoder."""
    key = jax.random.key(5)
    net = MeshGraphNet(3, 2, 8, 2, 4, key=key)
    keys = jax.random.split(key, 2 * 2 + 3)
    assert net.node_encoder.sizes == (3, 8, 8, 8)
    assert net.edge_encoder.sizes == (2, 8, 8, 8)
    assert len(net.edge_mlps) == len(net.node_mlps) == 2
    assert all(m.sizes == (24, 8, 8, 8) for m in net.edge_mlps)
    assert all(m.sizes == (16, 8, 8, 8) for m in net.node_mlps)
    assert net.decoder.sizes == (8, 8, 8, 4)
    expect = [
        (net.node_encoder, MLP((3, 8, 8, 8), "gelu", key=keys[0])),
        (net.edge_encoder, MLP((2, 8, 8, 8), "gelu", key=keys[1])),
        (net.edge_mlps[1], MLP((24, 8, 8, 8), "gelu", key=keys[4])),
        (net.node_mlps[1], MLP((16, 8, 8, 8), "gelu", key=keys[5])),
        (net.decoder, MLP((8, 8, 8, 4), "gelu", key=keys[6])),
    ]
    for got, ref in expect:
        for wg, wr in zip(got.weights, ref.weights, strict=True):
            np.testing.assert_array_equal(np.asarray(wg), np.asarray(wr))


def test_receptive_field_is_n_message_hops():
    """Receptive field: k message steps reach k hops; on a path graph a node 3 hops away cannot change node 0."""
    v = 6
    senders = jnp.asarray(list(range(1, v)) + list(range(v - 1)), dtype=jnp.int32)
    receivers = jnp.asarray(list(range(v - 1)) + list(range(1, v)), dtype=jnp.int32)
    nodes = jax.random.normal(jax.random.key(1), (v, 3))
    edges = jax.random.normal(jax.random.key(2), (senders.shape[0], 2))
    net = _net(n_message=2)
    y0 = net(nodes, senders, receivers, edges)
    y1 = net(nodes.at[3].add(1.0), senders, receivers, edges)
    np.testing.assert_array_equal(np.asarray(y0[:1]), np.asarray(y1[:1]))
    assert bool(jnp.any(y0[1] != y1[1]))  # control: 2 hops away does change


def test_permutation_equivariance():
    """Relabelling nodes (and reordering edges) permutes the output: f(P x, P E) = P f(x, E) (sum is symmetric)."""
    net = _net()
    nodes, senders, receivers, edges = _graph()
    perm = np.asarray([3, 0, 4, 1, 2], dtype=np.int64)  # new label of old node i is perm[i]
    inv = np.argsort(perm)
    eperm = np.asarray([6, 2, 0, 5, 1, 3, 4], dtype=np.int64)
    p_nodes = nodes[jnp.asarray(inv)]
    p_snd = jnp.asarray(perm[np.asarray(senders, dtype=np.int64)][eperm], dtype=jnp.int32)
    p_rcv = jnp.asarray(perm[np.asarray(receivers, dtype=np.int64)][eperm], dtype=jnp.int32)
    y = net(nodes, senders, receivers, edges)
    yp = net(p_nodes, p_snd, p_rcv, edges[jnp.asarray(eperm)])
    assert_array_roundoff(yp, y[jnp.asarray(inv)], n_ops=MGN_OPS, dtype="float64", label="meshgraphnet.perm")


def _ring(n=32):
    """Ring graph i -> i +- 1 with periodic relative coordinates x_j - x_i as edge features (P12-C06 setup)."""
    i = np.arange(n)
    senders = np.concatenate([(i + 1) % n, (i - 1) % n])
    receivers = np.concatenate([i, i])
    dx = np.concatenate([np.full(n, 1.0 / n), np.full(n, -1.0 / n)])
    return jnp.asarray(senders, dtype=jnp.int32), jnp.asarray(receivers, dtype=jnp.int32), jnp.asarray(dx[:, None])


@pytest.mark.slow  # measured above 10 s on the loaded laptop (step 11)
@pytest.mark.parametrize("shift", [1, 7])
def test_ring_shift_equivariance(shift):
    """On the periodic ring, relabelling i -> i + s mod 32 maps the edge set onto itself: f(roll(x)) = roll(f(x))."""
    senders, receivers, edges = _ring()
    net = MeshGraphNet(1, 1, 16, 2, 1, key=jax.random.key(0))
    x = jnp.arange(32, dtype=jnp.float64)[:, None] / 32
    nodes = jnp.sin(2 * jnp.pi * x) + 0.5 * jnp.cos(6 * jnp.pi * x + 0.3)
    lhs = net(jnp.roll(nodes, shift, axis=0), senders, receivers, edges)
    rhs = jnp.roll(net(nodes, senders, receivers, edges), shift, axis=0)
    assert_array_roundoff(lhs, rhs, n_ops=MGN_OPS, dtype="float64", label=f"meshgraphnet.ring_shift.{shift}")


@pytest.mark.slow  # measured above 10 s on the loaded laptop (step 11)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_jit_vmap(dtype):
    """Dtype contract (float32 stays float32), jit equals eager, vmap over node batches equals the per-item loop."""
    net = _net()
    _, senders, receivers, edges = _graph()
    nb = jax.random.normal(jax.random.key(3), (3, 5, 3), dtype)
    edges = edges.astype(dtype)
    eager = net(nb[0], senders, receivers, edges)
    jitted = eqx.filter_jit(lambda m, x: m(x, senders, receivers, edges))(net, nb[0])
    assert eager.shape == (5, 2)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=MGN_OPS, dtype=dtype, label=f"meshgraphnet.jit.{dtype.__name__}")
    batch = jax.vmap(lambda x: net(x, senders, receivers, edges))(nb)
    assert batch.shape == (3, 5, 2)
    for b in range(3):
        ref = net(nb[b], senders, receivers, edges)
        assert_array_roundoff(batch[b], ref, n_ops=MGN_OPS, dtype=dtype, label="meshgraphnet.vmap")


@pytest.mark.slow  # measured above 10 s on the loaded laptop (step 11)
def test_check_grads():
    """MeshGraphNet is smooth in node features, edge features and weights: check_grads order 1, fwd and rev."""
    net = _net(width=4)
    nodes, senders, receivers, edges = _graph()

    def f(x, e, w):
        # check_grads passes NumPy arrays; beartype requires jax arrays (section 2.1).
        m = eqx.tree_at(lambda m: m.edge_mlps[0].weights[0], net, jnp.asarray(w))
        return m(jnp.asarray(x), senders, receivers, jnp.asarray(e))

    check_grads(f, (nodes, edges, net.edge_mlps[0].weights[0]), order=1, modes=("fwd", "rev"))


def test_no_retracing():
    """Repeated jitted calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m, x, s, r, e):
        return m(x, s, r, e)

    net = _net()
    nodes, senders, receivers, edges = _graph()
    y1 = run(net, nodes, senders, receivers, edges)
    y2 = run(net, nodes + 1.0, receivers, senders, edges)
    assert not bool(jnp.array_equal(y1, y2))


_K = jax.random.key(0)
INVALID = {
    "node_in_zero": (lambda: MeshGraphNet(0, 2, 8, 2, 1, key=_K), "node_in"),
    "edge_in_zero": (lambda: MeshGraphNet(3, 0, 8, 2, 1, key=_K), "edge_in"),
    "width_zero": (lambda: MeshGraphNet(3, 2, 0, 2, 1, key=_K), "width"),
    "n_message_zero": (lambda: MeshGraphNet(3, 2, 8, 0, 1, key=_K), "n_message"),
    "out_zero": (lambda: MeshGraphNet(3, 2, 8, 2, 0, key=_K), "out"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules (node_in, edge_in, width, n_message, out all >= 1) raise ValueError."""
    make, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()

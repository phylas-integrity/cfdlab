"""cfdlab.rom.autoencoder: ConvAutoencoder (Phase 12 section 3.5, Lee and Carlberg 2020).

Measured runtime (loaded laptop, step 12): fast part 316 s loaded (decided at the idle re-time, as step 5);
the training case 21 to 65 s, marked slow by measurement.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.ml.optim import train_adam
from cfdlab.rom.autoencoder import ConvAutoencoder
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive

pytestmark = pytest.mark.unit

N = 16
LATENT = 3


def _ops(n: int) -> int:
    """Flop bound per output entry, doubled for the encoder-decoder composition.

    Two 5-tap convolutions over 8 channels (2 x 80), the dense map over 2n inputs (2 x 2n multiply-adds), pooling
    and tanh (a few dozen).
    """
    return 2 * (160 + 4 * n + 64)


def _np_conv(w, b, x):
    """y[o, i] = b_o + sum_{c, j} W[o, c, j] x[c, (i + j - k // 2) mod n] (layers section 3.7), by np.roll."""
    k = w.shape[2]
    y = np.zeros((w.shape[0], x.shape[1])) + b[:, None]
    for j in range(k):
        y += np.einsum("oc,cn->on", w[:, :, j], np.roll(x, -(j - k // 2), axis=1))
    return y


def _np_pool(x):
    return 0.5 * (x[:, 0::2] + x[:, 1::2])


def _np_dense(m):
    return np.asarray(m.weights[0]), np.asarray(m.biases[0])


def _np_encode(ae, u):
    """NumPy reference of the encoder: conv, tanh, pool, conv, tanh, pool, flatten (channel major), dense."""
    h = np.asarray(u)[None, :]
    for conv in ae.encoder_convs:
        h = _np_pool(np.tanh(_np_conv(np.asarray(conv.weight), np.asarray(conv.bias), h)))
    w, b = _np_dense(ae.encoder_dense)
    return w @ h.ravel() + b


def _np_decode(ae, z):
    """NumPy reference of the decoder: dense, tanh, reshape (8, n/4), then (upsample, conv) twice, tanh between."""
    w, b = _np_dense(ae.decoder_dense)
    h = np.tanh(w @ np.asarray(z) + b).reshape(8, ae.n // 4)
    last = len(ae.decoder_convs) - 1
    for i, conv in enumerate(ae.decoder_convs):
        h = _np_conv(np.asarray(conv.weight), np.asarray(conv.bias), np.repeat(h, 2, axis=1))
        if i < last:
            h = np.tanh(h)
    return h[0]


def _randomize_biases(ae, seed=11):
    """Nonzero biases so that every bias enters the reference comparison (init sets them to zero)."""
    leaves = [ae.encoder_convs[0].bias, ae.encoder_convs[1].bias, ae.decoder_convs[0].bias, ae.decoder_convs[1].bias]
    keys = jax.random.split(jax.random.key(seed), len(leaves))
    new = [0.3 * jax.random.normal(k, b.shape) for k, b in zip(keys, leaves, strict=True)]
    return eqx.tree_at(
        lambda m: (m.encoder_convs[0].bias, m.encoder_convs[1].bias, m.decoder_convs[0].bias, m.decoder_convs[1].bias),
        ae,
        tuple(new),
    )


def _ae(n=N, latent=LATENT, seed=0):
    return ConvAutoencoder(n, latent, key=jax.random.key(seed))


def _bumps(n: int, count: int):
    """Rows: the count cyclic shifts s = j / count of the periodic bump exp(cos(2 pi (x - s)) - 1), cell centres."""
    x = (jnp.arange(n, dtype=jnp.float64) + 0.5) / n
    s = jnp.arange(count, dtype=jnp.float64) / count
    return jnp.exp(jnp.cos(2 * jnp.pi * (x[None, :] - s[:, None])) - 1.0)


# ---------------------------------------------------------------- values and structure


def test_architecture_shapes():
    """Section 3.5 architecture: convolutions (1 -> 8 -> 8), kernel 5, dense 2n -> p; decoder the mirror."""
    ae = _ae()
    assert [c.weight.shape for c in ae.encoder_convs] == [(8, 1, 5), (8, 8, 5)]
    assert [c.weight.shape for c in ae.decoder_convs] == [(8, 8, 5), (1, 8, 5)]
    assert ae.encoder_dense.sizes == (8 * (N // 4), LATENT)
    assert ae.decoder_dense.sizes == (LATENT, 8 * (N // 4))
    assert (ae.n, ae.latent) == (N, LATENT)


def test_encode_decode_against_numpy():
    """Encoder and decoder compositions (conv, tanh, average pool, dense; and the mirror) against NumPy."""
    ae = _randomize_biases(_ae())
    u = jax.random.normal(jax.random.key(1), (N,))
    z = ae.encode(u)
    assert z.shape == (LATENT,)
    assert_array_roundoff(z, _np_encode(ae, u), n_ops=_ops(N), dtype="float64", label="autoencoder.encode_numpy")
    y = ae.decode(z)
    assert y.shape == (N,)
    assert_array_roundoff(y, _np_decode(ae, z), n_ops=_ops(N), dtype="float64", label="autoencoder.decode_numpy")
    assert_array_roundoff(
        ae(u), _np_decode(ae, _np_encode(ae, u)), n_ops=_ops(N), dtype="float64", label="autoencoder.call_numpy"
    )


def test_hand_case_constant_decoder():
    """Hand case: decode(z) = 5 sum_c tanh(b_c) + b_out with zero dense and first-conv weights.

    The hidden field is then tanh(b) per channel, constant in space, and unit last-conv weights sum it over 8
    channels and 5 taps, for every z and every cell.
    """
    ae = _ae()
    b8 = jnp.asarray([0.1, -0.2, 0.3, 0.0, 0.5, -0.4, 0.2, 0.05])
    ae = eqx.tree_at(
        lambda m: (
            m.decoder_dense.weights[0],
            m.decoder_convs[0].weight,
            m.decoder_convs[0].bias,
            m.decoder_convs[1].weight,
            m.decoder_convs[1].bias,
        ),
        ae,
        (jnp.zeros((8 * N // 4, LATENT)), jnp.zeros((8, 8, 5)), b8, jnp.ones((1, 8, 5)), jnp.asarray([0.25])),
    )
    ref = 5.0 * float(np.sum(np.tanh(np.asarray(b8)))) + 0.25
    y = ae.decode(jnp.asarray([1.0, -2.0, 3.0]))
    assert_array_roundoff(y, np.full(N, ref), n_ops=64, dtype="float64", label="autoencoder.hand_constant")


def test_constant_field_encoder():
    """Periodic convolution maps a constant field to a constant per channel; average pooling keeps it.

    So the encoder hidden fields of a constant input are spatially constant; encode matches the NumPy reference.
    """
    ae = _randomize_biases(_ae())
    u = jnp.full((N,), 0.7)
    h = u[None, :]
    for conv in ae.encoder_convs:
        h = jnp.tanh(conv(h))
        h = 0.5 * (h[:, 0::2] + h[:, 1::2])
    assert_array_roundoff(
        h, jnp.broadcast_to(h[:, :1], h.shape), n_ops=_ops(N), dtype="float64", label="autoencoder.constant_encoder"
    )
    ref = _np_encode(ae, u)
    assert_array_roundoff(ae.encode(u), ref, n_ops=_ops(N), dtype="float64", label="autoencoder.constant_encode")


def test_init_key_split():
    """Construction is deterministic in the key and different keys give different parameters."""
    a, b, c = _ae(seed=5), _ae(seed=5), _ae(seed=6)
    for la, lb in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(np.asarray(la), np.asarray(lb))
    assert not bool(jnp.array_equal(a.encoder_convs[0].weight, c.encoder_convs[0].weight))
    assert not bool(jnp.array_equal(a.encoder_convs[0].weight, a.decoder_convs[0].weight[:, :1, :]))


# ---------------------------------------------------------------- dtype, jit, vmap, AD, tracing


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_jit_vmap(dtype):
    """Dtype contract (float32 stays float32), jit equals eager, vmap over a batch equals the per-item loop."""
    ae = _randomize_biases(_ae())
    ub = jax.random.normal(jax.random.key(2), (3, N), dtype)
    for name, f in (("encode", lambda m, u: m.encode(u)), ("call", lambda m, u: m(u))):
        eager = f(ae, ub[0])
        jitted = eqx.filter_jit(f)(ae, ub[0])
        assert eager.dtype == dtype
        assert jitted.dtype == dtype
        assert_array_roundoff(jitted, eager, n_ops=_ops(N), dtype=dtype, label=f"autoencoder.jit.{name}")
        batch = jax.vmap(lambda u, f=f: f(ae, u))(ub)
        assert batch.shape == (3, eager.shape[0])
        for b in range(3):
            assert_array_roundoff(batch[b], f(ae, ub[b]), n_ops=_ops(N), dtype=dtype, label=f"autoencoder.vmap.{name}")
    z = ae.encode(ub[0])
    assert ae.decode(z).dtype == dtype
    assert ae.decode(z).shape == (N,)


def test_check_grads_input():
    """Encode and decode are smooth (tanh, linear pooling): check_grads order 1 in the input, fwd and rev."""
    ae = _randomize_biases(_ae())
    u = jax.random.normal(jax.random.key(3), (N,))
    check_grads(lambda u: ae.encode(jnp.asarray(u)), (u,), order=1, modes=("fwd", "rev"))
    z = jax.random.normal(jax.random.key(4), (LATENT,))
    check_grads(lambda z: ae.decode(jnp.asarray(z)), (z,), order=1, modes=("fwd", "rev"))


def test_check_grads_parameters():
    """The reconstruction is smooth in the encoder and decoder weights: check_grads order 1, fwd and rev (float64)."""
    ae = _randomize_biases(_ae())
    u = jax.random.normal(jax.random.key(5), (N,))

    def f(w_enc, w_dense, w_dec):
        m = eqx.tree_at(
            lambda m: (m.encoder_convs[1].weight, m.encoder_dense.weights[0], m.decoder_convs[1].weight),
            ae,
            (jnp.asarray(w_enc), jnp.asarray(w_dense), jnp.asarray(w_dec)),
        )
        return m(u)

    args = (ae.encoder_convs[1].weight, ae.encoder_dense.weights[0], ae.decoder_convs[1].weight)
    check_grads(f, args, order=1, modes=("fwd", "rev"))


def test_no_retracing_and_no_leaks():
    """Repeated jitted calls with the same shapes reuse one trace (assert_max_traces); no tracer leaks."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m, u):
        return m(u)

    ae = _ae()
    with jax.checking_leaks():
        y1 = run(ae, jax.random.normal(jax.random.key(6), (N,)))
        y2 = run(ae, jax.random.normal(jax.random.key(7), (N,)))
    assert not bool(jnp.array_equal(y1, y2))


# ---------------------------------------------------------------- training (section 3.5)

TRAIN_N = 32
TRAIN_LATENT = 2
TRAIN_STEPS = 300


@pytest.mark.slow  # measured 21 to 65 s loaded (15.5 s outside pytest)
def test_training_reduces_loss_tenfold():
    """Section 3.5 training law: 300 Adam steps reduce the reconstruction loss at least tenfold.

    Adam (lr 1e-3, Kingma and Ba) on the mean squared reconstruction of 32 shifted periodic bumps on 32 cells (a
    one-parameter circle manifold, embedded with latent dim 2), key 8. Measured at build: ratio 55.7.
    """
    data = _bumps(TRAIN_N, 32)
    ae = ConvAutoencoder(TRAIN_N, TRAIN_LATENT, key=jax.random.key(8))

    def loss(m):
        return jnp.mean((jax.vmap(m)(data) - data) ** 2)

    _, losses = train_adam(loss, ae, TRAIN_STEPS)
    assert losses.shape == (TRAIN_STEPS,)
    l0, l_end = float(losses[0]), float(losses[-1])
    print(f"autoencoder training: loss {l0:.4e} -> {l_end:.4e}, ratio {l0 / l_end:.2f}")
    assert_positive([l0 - 10.0 * l_end], scale=l0, label="autoencoder.train_tenfold")


# ---------------------------------------------------------------- invalid configuration

_K = jax.random.key(0)
INVALID = {
    "n_not_divisible_by_4": (lambda: ConvAutoencoder(18, 2, key=_K), "n"),
    "n_zero": (lambda: ConvAutoencoder(0, 2, key=_K), "n"),
    "latent_zero": (lambda: ConvAutoencoder(16, 0, key=_K), "latent"),
    "input_length_mismatch": (lambda: ConvAutoencoder(16, 2, key=_K).encode(jnp.zeros(20)), "n"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of section 3.5 (n divisible by 4 and positive, latent >= 1, input length n) raise."""
    make, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()

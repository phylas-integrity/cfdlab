"""cfdlab.ml.layers: MLP, PeriodicConv1d and SpectralConv1d (Phase 12 section 3.7).

Measured runtime (loaded laptop, step 5): see the commit message; no case above 10 s.
"""

import itertools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.ml.layers import MLP, PeriodicConv1d, SpectralConv1d
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_statistical

pytestmark = pytest.mark.unit

MLP_OPS = 32  # a few dot products of length <= 4 plus one activation per entry
CONV_OPS = 64  # c_in k multiply-adds per output entry (c_in = 2, k = 5) plus the bias


def _np_gelu(z):
    return 0.5 * z * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def _fft_ops(n: int, c: int = 1) -> int:
    """Flop count of rfft, a c x c mode mix and irfft: about c (5 n log2 n) + 8 c^2 per entry."""
    return int(c * (10 * n * math.log2(n)) + 8 * c * c + 16)


def _grid(n: int):
    return jnp.arange(n, dtype=jnp.float64) / n


def _band7(x):
    """Band-limited test input (highest wavenumber 7), as in P12-C06."""
    return jnp.sin(2 * jnp.pi * x) + 0.5 * jnp.cos(6 * jnp.pi * x + 0.3) + 0.2 * jnp.sin(14 * jnp.pi * x)


def _set_mlp(mlp, ws, bs):
    return eqx.tree_at(lambda m: (m.weights, m.biases), mlp, (tuple(ws), tuple(bs)))


# ---------------------------------------------------------------- MLP


@pytest.mark.parametrize("activation", ["tanh", "gelu"])
def test_mlp_hand_case(activation):
    """Feed-forward map y = W2 sigma(W1 x + b1) + b2 with a linear output layer, against NumPy."""
    w1 = np.asarray([[0.5, -1.0], [0.25, 2.0], [-0.75, 0.1]])
    b1 = np.asarray([0.1, -0.2, 0.3])
    w2 = np.asarray([[1.0, -0.5, 2.0]])
    b2 = np.asarray([0.05])
    mlp = MLP((2, 3, 1), activation, key=jax.random.key(0))
    mlp = _set_mlp(mlp, [jnp.asarray(w1), jnp.asarray(w2)], [jnp.asarray(b1), jnp.asarray(b2)])
    x = np.asarray([0.7, -0.3])
    act = np.tanh if activation == "tanh" else _np_gelu
    ref = w2 @ act(w1 @ x + b1) + b2
    y = mlp(jnp.asarray(x))
    assert y.shape == (1,)
    assert_array_roundoff(y, ref, n_ops=MLP_OPS, dtype="float64", label=f"layers.mlp_hand.{activation}")


def test_mlp_init_glorot_key_split():
    """Glorot-normal init: W_l = N(0, 1) sqrt(2 / (fan_in + fan_out)) from split(key, L)[l]; zero biases."""
    sizes = (3, 5, 4, 2)
    key = jax.random.key(7)
    mlp = MLP(sizes, "tanh", key=key)
    keys = jax.random.split(key, len(sizes) - 1)
    assert len(mlp.weights) == len(mlp.biases) == 3
    for i, (fi, fo) in enumerate(itertools.pairwise(sizes)):
        w_ref = jax.random.normal(keys[i], (fo, fi)) * math.sqrt(2.0 / (fi + fo))
        assert mlp.weights[i].shape == (fo, fi)
        assert mlp.biases[i].shape == (fo,)
        assert_array_roundoff(mlp.weights[i], w_ref, n_ops=4, dtype="float64", label=f"layers.mlp_init.w{i}")
        np.testing.assert_array_equal(np.asarray(mlp.biases[i]), np.zeros(fo))


def test_mlp_glorot_variance():
    """Glorot and Bengio (2010): Var(W) = 2 / (fan_in + fan_out), so E[W^2 / sigma^2] = 1 (chi-square mean)."""
    mlp = MLP((300, 400), "gelu", key=jax.random.key(1))
    sigma2 = 2.0 / 700.0
    assert_statistical(np.asarray(mlp.weights[0]).ravel() ** 2 / sigma2, target=1.0, label="layers.mlp_glorot_var")
    assert_statistical(np.asarray(mlp.weights[0]).ravel(), target=0.0, label="layers.mlp_glorot_mean")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_mlp_dtype_jit_vmap(dtype):
    """Dtype contract (float32 stays float32), jit equals eager, vmap over a batch equals the per-item loop."""
    mlp = MLP((3, 8, 8, 2), "gelu", key=jax.random.key(2))
    xb = jax.random.normal(jax.random.key(3), (4, 3), dtype)
    eager = mlp(xb[0])
    jitted = eqx.filter_jit(lambda m, x: m(x))(mlp, xb[0])
    assert eager.shape == (2,)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=MLP_OPS, dtype=dtype, label=f"layers.mlp_jit.{dtype.__name__}")
    batch = jax.vmap(mlp)(xb)
    assert batch.shape == (4, 2)
    for b in range(4):
        assert_array_roundoff(batch[b], mlp(xb[b]), n_ops=MLP_OPS, dtype=dtype, label="layers.mlp_vmap")


@pytest.mark.parametrize("activation", ["tanh", "gelu"])
def test_mlp_check_grads(activation):
    """MLP is smooth in its input and weights: check_grads order 1, forward and reverse (float64)."""
    mlp = MLP((3, 6, 2), activation, key=jax.random.key(4))
    x = jax.random.normal(jax.random.key(5), (3,))

    def f(x, w0, b1):
        # check_grads passes NumPy arrays; beartype requires jax arrays (section 2.1).
        m = eqx.tree_at(lambda m: (m.weights[0], m.biases[1]), mlp, (jnp.asarray(w0), jnp.asarray(b1)))
        return m(jnp.asarray(x))

    check_grads(f, (x, mlp.weights[0], jnp.asarray([0.1, -0.2])), order=1, modes=("fwd", "rev"))


def test_mlp_no_retracing():
    """Repeated jitted MLP calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m, x):
        return m(x)

    mlp = MLP((2, 4, 1), "tanh", key=jax.random.key(6))
    y1 = run(mlp, jnp.asarray([0.1, 0.2]))
    y2 = run(mlp, jnp.asarray([0.3, -0.4]))
    assert not bool(jnp.array_equal(y1, y2))


# ---------------------------------------------------------------- PeriodicConv1d


def _np_periodic_conv(w, b, x):
    """Direct loop of y[o, i] = b_o + sum_{c, j} W[o, c, j] x[c, (i + j - k // 2) mod n] (section 3.7)."""
    c_out, c_in, k = w.shape
    n = x.shape[1]
    y = np.zeros((c_out, n))
    for o in range(c_out):
        for i in range(n):
            s = b[o]
            for c in range(c_in):
                for j in range(k):
                    s += w[o, c, j] * x[c, (i + j - k // 2) % n]
            y[o, i] = s
    return y


def _conv(c_in=2, c_out=3, kernel=5, seed=0, scale=1.0):
    return PeriodicConv1d(c_in, c_out, kernel, key=jax.random.key(seed), scale=scale)


def test_conv_against_direct_loop():
    """Circular cross-correlation with centred stencil against the direct sum (random weights and bias)."""
    conv = _conv()
    conv = eqx.tree_at(lambda m: m.bias, conv, jnp.asarray([0.3, -0.1, 0.7]))
    x = jax.random.normal(jax.random.key(1), (2, 11))
    ref = _np_periodic_conv(np.asarray(conv.weight), np.asarray(conv.bias), np.asarray(x))
    y = conv(x)
    assert y.shape == (3, 11)
    assert_array_roundoff(y, ref, n_ops=CONV_OPS, dtype="float64", label="layers.conv_loop")


def test_conv_delta_kernels():
    """A unit weight at tap j is the cyclic shift x[(i + j - k // 2) mod n]; the centre tap is the identity."""
    x = jax.random.normal(jax.random.key(2), (1, 9))
    for j in range(5):
        w = jnp.zeros((1, 1, 5)).at[0, 0, j].set(1.0)
        conv = eqx.tree_at(lambda m: m.weight, _conv(1, 1, 5), w)
        np.testing.assert_array_equal(np.asarray(conv(x)), np.asarray(jnp.roll(x, -(j - 2), axis=1)))


def test_conv_init():
    """Init: weight (c_out, c_in, k) = scale N(0, 1) / sqrt(c_in k), zero bias; E[W^2] (c_in k) / scale^2 = 1."""
    conv = _conv(8, 40, 7, seed=3, scale=0.5)
    assert conv.weight.shape == (40, 8, 7)
    assert conv.bias.shape == (40,)
    np.testing.assert_array_equal(np.asarray(conv.bias), np.zeros(40))
    w = np.asarray(conv.weight).ravel()
    assert_statistical(w**2 * (8 * 7) / 0.25, target=1.0, label="layers.conv_init_var")
    assert_statistical(w, target=0.0, label="layers.conv_init_mean")


@pytest.mark.parametrize("shift", [1, 4, 13])
def test_conv_shift_equivariance(shift):
    """Circular convolution commutes with cyclic shifts: f(roll(x, s)) = roll(f(x), s) (P12-C06 law)."""
    conv = _conv()
    x = jax.random.normal(jax.random.key(4), (2, 16))
    lhs = conv(jnp.roll(x, shift, axis=1))
    rhs = jnp.roll(conv(x), shift, axis=1)
    assert_array_roundoff(lhs, rhs, n_ops=CONV_OPS, dtype="float64", label=f"layers.conv_shift.{shift}")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_conv_dtype_jit_vmap(dtype):
    """Dtype contract (float32 stays float32), jit equals eager, vmap over a batch equals the per-item loop."""
    conv = _conv()
    xb = jax.random.normal(jax.random.key(5), (3, 2, 12), dtype)
    eager = conv(xb[0])
    jitted = eqx.filter_jit(lambda m, x: m(x))(conv, xb[0])
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=CONV_OPS, dtype=dtype, label=f"layers.conv_jit.{dtype.__name__}")
    batch = jax.vmap(conv)(xb)
    assert batch.shape == (3, 3, 12)
    for b in range(3):
        assert_array_roundoff(batch[b], conv(xb[b]), n_ops=CONV_OPS, dtype=dtype, label="layers.conv_vmap")


def test_conv_check_grads():
    """PeriodicConv1d is linear in input, weight and bias: check_grads order 1, forward and reverse (float64)."""
    conv = _conv(2, 2, 3)
    x = jax.random.normal(jax.random.key(6), (2, 7))

    def f(x, w, b):
        return eqx.tree_at(lambda m: (m.weight, m.bias), conv, (jnp.asarray(w), jnp.asarray(b)))(jnp.asarray(x))

    check_grads(f, (x, conv.weight, jnp.asarray([0.2, -0.3])), order=1, modes=("fwd", "rev"))


def test_conv_no_retracing():
    """Repeated jitted PeriodicConv1d calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m, x):
        return m(x)

    conv = _conv()
    y1 = run(conv, jax.random.normal(jax.random.key(7), (2, 10)))
    y2 = run(conv, jax.random.normal(jax.random.key(8), (2, 10)))
    assert not bool(jnp.array_equal(y1, y2))


# ---------------------------------------------------------------- SpectralConv1d


def _spec(c_in=1, c_out=1, modes=8, seed=0):
    return SpectralConv1d(c_in, c_out, modes, key=jax.random.key(seed))


def _set_r(spec, r):
    return eqx.tree_at(lambda m: m.weights, spec, jnp.asarray(r))


def test_spectral_identity_and_derivative():
    """With R_k = 1 the layer is the projection onto modes < 8 (identity on band 7); with R_k = 2 pi i k it is d/dx."""
    n, modes = 32, 8
    x = _grid(n)
    u = _band7(x)[None, :]
    ident = _set_r(_spec(modes=modes), np.ones((modes, 1, 1), complex))
    assert_array_roundoff(ident(u), u, n_ops=_fft_ops(n), dtype="float64", label="layers.spec_identity")
    k = np.arange(modes)
    deriv = _set_r(_spec(modes=modes), (2j * np.pi * k)[:, None, None])
    du = (
        2 * jnp.pi * jnp.cos(2 * jnp.pi * x)
        - 3 * jnp.pi * jnp.sin(6 * jnp.pi * x + 0.3)
        + 2.8 * jnp.pi * jnp.cos(14 * jnp.pi * x)
    )
    assert_array_roundoff(deriv(u)[0], du, n_ops=_fft_ops(n), dtype="float64", label="layers.spec_derivative")
    # Truncation: a mode at k = modes is removed exactly (to round-off of the transform).
    high = jnp.sin(2 * jnp.pi * modes * x)[None, :]
    out = ident(high)
    assert_roundoff(
        float(jnp.max(jnp.abs(out))), scale=1.0, n_ops=_fft_ops(n), dtype="float64", label="layers.spec_truncation"
    )


def test_spectral_against_numpy_mixing():
    """Mode mixing y = irfft(sum_c R[k, o, c] xhat[c, k], k < modes, zero above) against NumPy, 2 -> 3 channels."""
    n, modes = 20, 6
    spec = _spec(2, 3, modes, seed=1)
    x = jax.random.normal(jax.random.key(2), (2, n))
    xh = np.fft.rfft(np.asarray(x), axis=-1)[:, :modes]
    mixed = np.einsum("koc,ck->ok", np.asarray(spec.weights), xh)
    full = np.zeros((3, n // 2 + 1), complex)
    full[:, :modes] = mixed
    ref = np.fft.irfft(full, n=n, axis=-1)
    y = spec(x)
    assert y.shape == (3, n)
    assert_array_roundoff(y, ref, n_ops=_fft_ops(n, 2), dtype="float64", label="layers.spec_numpy")


def test_spectral_resolution_invariance():
    """Section 9 finding 4: for an input band-limited below modes, f_64 sampled on every second point equals f_32."""
    spec = _spec(1, 2, 8, seed=3)
    f32 = spec(_band7(_grid(32))[None, :])
    f64 = spec(_band7(_grid(64))[None, :])
    assert_array_roundoff(f64[:, ::2], f32, n_ops=_fft_ops(64, 2), dtype="float64", label="layers.spec_resolution")


@pytest.mark.parametrize("shift", [1, 5, 17])
def test_spectral_shift_equivariance(shift):
    """The FFT diagonalizes cyclic shifts: f(roll(u, s)) = roll(f(u), s) (P12-C06 law)."""
    spec = _spec(2, 2, 10, seed=4)
    x = jax.random.normal(jax.random.key(5), (2, 32))
    lhs = spec(jnp.roll(x, shift, axis=1))
    rhs = jnp.roll(spec(x), shift, axis=1)
    assert_array_roundoff(lhs, rhs, n_ops=_fft_ops(32, 2), dtype="float64", label=f"layers.spec_shift.{shift}")


def test_spectral_init():
    """Init: weights (modes, c_out, c_in) = (N(0, 1) + i N(0, 1)) / c_in, so E[(c_in Re R)^2] = E[(c_in Im R)^2] = 1."""
    spec = _spec(4, 30, 20, seed=6)
    assert spec.weights.shape == (20, 30, 4)
    assert jnp.issubdtype(spec.weights.dtype, jnp.complexfloating)
    w = np.asarray(spec.weights).ravel() * 4
    assert_statistical(w.real**2, target=1.0, label="layers.spec_init_re_var")
    assert_statistical(w.imag**2, target=1.0, label="layers.spec_init_im_var")
    assert_statistical(w.real * w.imag, target=0.0, label="layers.spec_init_independent")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_spectral_dtype_jit_vmap(dtype):
    """Dtype contract (float32 stays float32), jit equals eager, vmap over a batch equals the per-item loop."""
    spec = _spec(2, 3, 5, seed=7)
    xb = jax.random.normal(jax.random.key(8), (4, 2, 16), dtype)
    eager = spec(xb[0])
    jitted = eqx.filter_jit(lambda m, x: m(x))(spec, xb[0])
    assert eager.shape == (3, 16)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    ops = _fft_ops(16, 2)
    assert_array_roundoff(jitted, eager, n_ops=ops, dtype=dtype, label=f"layers.spec_jit.{dtype.__name__}")
    batch = jax.vmap(spec)(xb)
    assert batch.shape == (4, 3, 16)
    for b in range(4):
        assert_array_roundoff(batch[b], spec(xb[b]), n_ops=ops, dtype=dtype, label="layers.spec_vmap")


def test_spectral_check_grads():
    """SpectralConv1d is linear in the input and in Re R, Im R: check_grads order 1, forward and reverse (float64)."""
    spec = _spec(2, 2, 4, seed=9)
    x = jax.random.normal(jax.random.key(10), (2, 12))

    def f(x, wr, wi):
        return eqx.tree_at(lambda m: m.weights, spec, jnp.asarray(wr) + 1j * jnp.asarray(wi))(jnp.asarray(x))

    check_grads(f, (x, spec.weights.real, spec.weights.imag), order=1, modes=("fwd", "rev"))


def test_spectral_no_retracing():
    """Repeated jitted SpectralConv1d calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m, x):
        return m(x)

    spec = _spec(1, 1, 4)
    y1 = run(spec, jax.random.normal(jax.random.key(11), (1, 16)))
    y2 = run(spec, jax.random.normal(jax.random.key(12), (1, 16)))
    assert not bool(jnp.array_equal(y1, y2))


# ---------------------------------------------------------------- invalid configuration

_K = jax.random.key(0)
INVALID = {
    "mlp_one_size": (lambda: MLP((3,), "tanh", key=_K), "sizes"),
    "mlp_zero_size": (lambda: MLP((3, 0, 1), "tanh", key=_K), "sizes"),
    "conv_c_in_zero": (lambda: PeriodicConv1d(0, 2, 3, key=_K), "c_in"),
    "conv_c_out_zero": (lambda: PeriodicConv1d(2, 0, 3, key=_K), "c_out"),
    "conv_kernel_zero": (lambda: PeriodicConv1d(2, 2, 0, key=_K), "kernel"),
    "conv_kernel_even": (lambda: PeriodicConv1d(2, 2, 4, key=_K), "kernel"),
    "spec_c_in_zero": (lambda: SpectralConv1d(0, 2, 3, key=_K), "c_in"),
    "spec_c_out_zero": (lambda: SpectralConv1d(2, 0, 3, key=_K), "c_out"),
    "spec_modes_zero": (lambda: SpectralConv1d(2, 2, 0, key=_K), "modes"),
    "spec_modes_above_half_n": (lambda: SpectralConv1d(1, 1, 9, key=_K)(jnp.zeros((1, 16))), "modes"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of section 3.7 (sizes >= 1, at least two MLP sizes, odd kernel, modes <= n // 2) raise."""
    make, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()

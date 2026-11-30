"""cfdlab.ml.fno: FNO1d (Phase 12 section 3.8).

Measured runtime (loaded laptop, step 7): see the commit message; no case above 10 s.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.ml.fno import FNO1d
from cfdlab.ml.layers import SpectralConv1d
from cfdlab.testing.tolerances import assert_array_roundoff, assert_statistical

pytestmark = pytest.mark.unit


def _fno_ops(n: int, width: int, depth: int) -> int:
    """Section 8 P12-C06 count: W (W + 5 log2 n + 8) per Fourier layer, plus lifting and projection."""
    return int(depth * width * (width + 5 * math.log2(n) + 8) + 4 * width)


def _grid(n: int):
    return jnp.arange(n, dtype=jnp.float64) / n


def _band7(x):
    """Band-limited test input (highest wavenumber 7), as in P12-C06."""
    return jnp.sin(2 * jnp.pi * x) + 0.5 * jnp.cos(6 * jnp.pi * x + 0.3) + 0.2 * jnp.sin(14 * jnp.pi * x)


def _np_gelu(z):
    return 0.5 * z * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def _np_fno(fno: FNO1d, u):
    """Direct NumPy evaluation of section 3.8: lifting, gelu(W v + b + K v) per layer, projection."""
    u = np.asarray(u)
    n = u.shape[-1]
    x = np.concatenate([u, np.sin(2 * np.pi * np.arange(n) / n)[None, :]]) if fno.positional else u
    v = np.asarray(fno.lift_weight) @ x + np.asarray(fno.lift_bias)[:, None]
    for w, b, spec in zip(fno.weights, fno.biases, fno.spectral, strict=True):
        vh = np.fft.rfft(v, axis=-1)[:, : fno.modes]
        full = np.zeros((v.shape[0], n // 2 + 1), complex)
        full[:, : fno.modes] = np.einsum("koc,ck->ok", np.asarray(spec.weights), vh)
        kv = np.fft.irfft(full, n=n, axis=-1)
        v = _np_gelu(np.asarray(w) @ v + np.asarray(b)[:, None] + kv)
    return np.asarray(fno.proj_weight) @ v + np.asarray(fno.proj_bias)[:, None]


def _with_biases(fno: FNO1d, seed: int) -> FNO1d:
    """Replace the zero-initialized biases with random ones so the reference checks their placement."""
    ks = jax.random.split(jax.random.key(seed), fno.depth + 2)
    return eqx.tree_at(
        lambda m: (m.lift_bias, m.biases, m.proj_bias),
        fno,
        (
            0.1 * jax.random.normal(ks[0], fno.lift_bias.shape),
            tuple(0.1 * jax.random.normal(k, b.shape) for k, b in zip(ks[1:-1], fno.biases, strict=True)),
            0.1 * jax.random.normal(ks[-1], fno.proj_bias.shape),
        ),
    )


# ---------------------------------------------------------------- values


@pytest.mark.parametrize("positional", [False, True])
def test_fno_against_numpy(positional):
    """Li et al. (2021) layer law v <- gelu(W v + b + K v) between lifting P and projection Q, against NumPy."""
    fno = _with_biases(FNO1d(2, 6, 4, 3, 3, key=jax.random.key(0), positional=positional), seed=1)
    u = jax.random.normal(jax.random.key(2), (2, 16))
    y = fno(u)
    assert y.shape == (3, 16)
    ref = _np_fno(fno, u)
    assert_array_roundoff(y, ref, n_ops=_fno_ops(16, 6, 3), dtype="float64", label=f"fno.numpy.{positional}")


def test_fno_hand_constant():
    """Hand case: with W_l = 0 and K_l = 0 every layer is the constant gelu(b_l); y = Q gelu(b_depth) + q."""
    fno = FNO1d(1, 2, 2, 2, 1, key=jax.random.key(3))
    zero_w = tuple(jnp.zeros_like(w) for w in fno.weights)
    zero_k = tuple(eqx.tree_at(lambda s: s.weights, s, jnp.zeros_like(s.weights)) for s in fno.spectral)
    fno = eqx.tree_at(
        lambda m: (m.weights, m.spectral, m.biases, m.proj_weight, m.proj_bias),
        fno,
        (zero_w, zero_k, (jnp.zeros(2), jnp.asarray([1.0, -1.0])), jnp.asarray([[2.0, 3.0]]), jnp.asarray([0.5])),
    )
    y = fno(jax.random.normal(jax.random.key(4), (1, 8)))
    # gelu(1) = Phi(1) = (1 + erf(1 / sqrt 2)) / 2, gelu(-1) = -Phi(-1) = -(1 - erf(1 / sqrt 2)) / 2.
    e = math.erf(1.0 / math.sqrt(2.0))
    expected = 2.0 * (1.0 + e) / 2.0 - 3.0 * (1.0 - e) / 2.0 + 0.5
    assert_array_roundoff(y, np.full((1, 8), expected), n_ops=16, dtype="float64", label="fno.hand_constant")


def test_fno_init_key_split():
    """Init: split(key, 2 depth + 2) gives P, (W_l, K_l) per layer, Q; dense weights N(0, 1) / sqrt(fan_in)."""
    key = jax.random.key(5)
    c_in, width, modes, depth, c_out = 2, 5, 3, 2, 4
    for positional in (False, True):
        fno = FNO1d(c_in, width, modes, depth, c_out, key=key, positional=positional)
        keys = jax.random.split(key, 2 * depth + 2)
        c_lift = c_in + int(positional)
        lift_ref = jax.random.normal(keys[0], (width, c_lift)) / math.sqrt(c_lift)
        assert_array_roundoff(fno.lift_weight, lift_ref, n_ops=2, dtype="float64", label="fno.init.lift")
        assert len(fno.weights) == len(fno.biases) == len(fno.spectral) == depth
        for layer in range(depth):
            w_ref = jax.random.normal(keys[1 + 2 * layer], (width, width)) / math.sqrt(width)
            assert_array_roundoff(fno.weights[layer], w_ref, n_ops=2, dtype="float64", label="fno.init.w")
            spec_ref = SpectralConv1d(width, width, modes, key=keys[2 + 2 * layer])
            np.testing.assert_array_equal(np.asarray(fno.spectral[layer].weights), np.asarray(spec_ref.weights))
            np.testing.assert_array_equal(np.asarray(fno.biases[layer]), np.zeros(width))
        proj_ref = jax.random.normal(keys[-1], (c_out, width)) / math.sqrt(width)
        assert_array_roundoff(fno.proj_weight, proj_ref, n_ops=2, dtype="float64", label="fno.init.proj")
        np.testing.assert_array_equal(np.asarray(fno.lift_bias), np.zeros(width))
        np.testing.assert_array_equal(np.asarray(fno.proj_bias), np.zeros(c_out))


def test_fno_init_variance():
    """Dense weights N(0, 1) / sqrt(fan_in): E[fan_in W^2] = 1 and E[W] = 0 (chi-square and normal means)."""
    fno = FNO1d(3, 64, 2, 1, 2, key=jax.random.key(6))
    w = np.asarray(fno.weights[0]).ravel()
    assert_statistical(64 * w**2, target=1.0, label="fno.init_var")
    assert_statistical(w, target=0.0, label="fno.init_mean")


# ---------------------------------------------------------------- invariance laws


def test_fno_resolution_invariance_one_layer():
    """Section 9 finding 4: one Fourier layer on an input band-limited below modes gives f_128[::2] = f_64."""
    fno = FNO1d(1, 8, 8, 1, 1, key=jax.random.key(7))
    f64 = fno(_band7(_grid(64))[None, :])
    f128 = fno(_band7(_grid(128))[None, :])
    assert_array_roundoff(f128[:, ::2], f64, n_ops=_fno_ops(128, 8, 1), dtype="float64", label="fno.resolution")


@pytest.mark.parametrize("shift", [1, 5, 17])
def test_fno_shift_equivariance(shift):
    """Pointwise maps and circular convolutions commute with cyclic shifts: f(roll(u, s)) = roll(f(u), s)."""
    fno = FNO1d(1, 8, 6, 3, 2, key=jax.random.key(8))
    u = jax.random.normal(jax.random.key(9), (1, 32))
    lhs = fno(jnp.roll(u, shift, axis=1))
    rhs = jnp.roll(fno(u), shift, axis=1)
    assert_array_roundoff(lhs, rhs, n_ops=_fno_ops(32, 8, 3), dtype="float64", label=f"fno.shift.{shift}")


def test_fno_positional_breaks_equivariance():
    """Negative control: the grid channel sin(2 pi i / n) is not shift invariant, so equivariance fails."""
    fno = FNO1d(1, 8, 6, 3, 2, key=jax.random.key(8), positional=True)
    u = _band7(_grid(32))[None, :]
    lhs = fno(jnp.roll(u, 5, axis=1))
    rhs = jnp.roll(fno(u), 5, axis=1)
    with pytest.raises(AssertionError):
        assert_array_roundoff(lhs, rhs, n_ops=_fno_ops(32, 8, 3), dtype="float64", label="fno.positional_control")


# ---------------------------------------------------------------- checklist


@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_fno_dtype_jit_vmap(dtype, positional):
    """Dtype contract (float32 stays float32), jit equals eager, vmap over a batch equals the per-item loop."""
    fno = FNO1d(2, 6, 4, 2, 3, key=jax.random.key(10), positional=positional)
    ub = jax.random.normal(jax.random.key(11), (3, 2, 16), dtype)
    eager = fno(ub[0])
    jitted = eqx.filter_jit(lambda m, x: m(x))(fno, ub[0])
    assert eager.shape == (3, 16)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    ops = _fno_ops(16, 6, 2)
    assert_array_roundoff(jitted, eager, n_ops=ops, dtype=dtype, label=f"fno.jit.{dtype.__name__}")
    batch = jax.vmap(fno)(ub)
    assert batch.shape == (3, 3, 16)
    assert batch.dtype == dtype
    for b in range(3):
        assert_array_roundoff(batch[b], fno(ub[b]), n_ops=ops, dtype=dtype, label="fno.vmap")


def test_fno_check_grads():
    """FNO1d is smooth (GELU) in its input and parameters: check_grads order 1, forward and reverse (float64)."""
    fno = FNO1d(1, 4, 3, 2, 1, key=jax.random.key(12), positional=True)
    u = jax.random.normal(jax.random.key(13), (1, 8))

    def f(u, lift, w1, spec_re):
        # check_grads passes NumPy arrays; beartype requires jax arrays (section 2.1).
        spec_im = fno.spectral[0].weights.imag
        m = eqx.tree_at(
            lambda m: (m.lift_weight, m.weights[1], m.spectral[0].weights),
            fno,
            (jnp.asarray(lift), jnp.asarray(w1), jnp.asarray(spec_re) + 1j * spec_im),
        )
        return m(jnp.asarray(u))

    args = (u, fno.lift_weight, fno.weights[1], fno.spectral[0].weights.real)
    check_grads(f, args, order=1, modes=("fwd", "rev"))


def test_fno_no_retracing():
    """Repeated jitted FNO1d calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m, x):
        return m(x)

    fno = FNO1d(1, 4, 3, 2, 1, key=jax.random.key(14))
    y1 = run(fno, jax.random.normal(jax.random.key(15), (1, 16)))
    y2 = run(fno, jax.random.normal(jax.random.key(16), (1, 16)))
    assert not bool(jnp.array_equal(y1, y2))


# ---------------------------------------------------------------- invalid configuration

_K = jax.random.key(0)
INVALID = {
    "c_in_zero": (lambda: FNO1d(0, 4, 2, 1, 1, key=_K), "c_in"),
    "width_zero": (lambda: FNO1d(1, 0, 2, 1, 1, key=_K), "width"),
    "modes_zero": (lambda: FNO1d(1, 4, 0, 1, 1, key=_K), "modes"),
    "depth_zero": (lambda: FNO1d(1, 4, 2, 0, 1, key=_K), "depth"),
    "c_out_zero": (lambda: FNO1d(1, 4, 2, 1, 0, key=_K), "c_out"),
    "n_odd": (lambda: FNO1d(1, 4, 2, 1, 1, key=_K)(jnp.zeros((1, 9))), "even"),
    "n_below_two_modes": (lambda: FNO1d(1, 4, 5, 1, 1, key=_K)(jnp.zeros((1, 8))), "modes"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of section 3.8 (sizes >= 1, depth >= 1, even n >= 2 modes) raise ValueError."""
    make, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()

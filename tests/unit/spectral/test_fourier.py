"""cfdlab.spectral.fourier: FourierGrid, spectral derivatives, Parseval, Helmholtz (criterion P06-C01, Fourier part)."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractGrid, AbstractOperator, Field
from cfdlab.spectral.fourier import (
    FourierDerivative,
    FourierGrid,
    fourier_derivative,
    half_spectrum_weights,
    helmholtz_solve,
    nyquist_free_mask,
    parseval_mean_square,
    to_physical,
    to_spectral,
    wavenumbers,
)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def _log2(n: int) -> int:
    return math.ceil(math.log2(n))


def _grid1(n: int, length: float = 2 * math.pi) -> FourierGrid:
    return FourierGrid(shape=(n,), lower=(0.0,), upper=(length,))


# ---------------------------------------------------------------------------------------------
# P06-C01 criterion tests
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("n", [8, 16, 32, 64, 128, 256, 512, 1024])
def test_derivative_exact_bandlimited_1d(n, m):
    """Fourier differentiation is exact for band-limited trigonometric data (Trefethen 2000, ch. 3).

    Exact-phase data th_k = 2 pi ((k j) mod N) / N on modes {1, K//3, K//2, K}, K = N/2 - 1, period
    3 pi; the exact m-th derivative rotates (c_k, s_k) m times by pi/2 and scales by (2 pi k / L)^m.
    """
    length = 3 * math.pi
    g = _grid1(n, length)
    big_k = n // 2 - 1
    modes = sorted({1, big_k // 3, big_k // 2, big_k} - {0})
    rng = np.random.default_rng(1)
    coef = rng.standard_normal((len(modes), 2))
    j = np.arange(n)
    u = np.full(n, 0.7)
    du = np.zeros(n)
    scale = 0.0
    for (c, s), k in zip(coef, modes, strict=True):
        th = 2 * np.pi * ((k * j) % n) / n
        u += c * np.cos(th) + s * np.sin(th)
        kk = 2 * np.pi * k / length
        cm, sm = c, s
        for _ in range(m):
            cm, sm = sm, -cm
        du += kk**m * (cm * np.cos(th) + sm * np.sin(th))
        scale += kk**m * (abs(c) + abs(s))
    orders = (m,)
    got = to_physical(fourier_derivative(to_spectral(jnp.asarray(u), g), g, orders), g)
    assert_roundoff(
        float(np.max(np.abs(np.asarray(got) - du))),
        scale=scale,
        n_ops=2 * _log2(n) + 2,
        dtype="float64",
        label=f"fourier_d{m}_N{n}",
    )


def _phase_matrix(n: int, modes: np.ndarray) -> np.ndarray:
    """E[j, q] = exp(2 pi i ((n_q j) mod N) / N) with exact integer phases."""
    j = np.arange(n)
    return np.exp(2j * np.pi * ((np.outer(j, modes)) % n) / n)


@pytest.mark.parametrize("n", [8, 16])
def test_derivative_exact_3d(n):
    """3D Fourier derivative along axis 2 equals the direct (non-FFT) triple sum of i k_z s_n e^{i k.x}."""
    g = FourierGrid(shape=(n, n, n), lower=(0.0, 0.0, 0.0), upper=(2 * math.pi,) * 3)
    kmax = n // 2 - 1
    modes = np.arange(-kmax, kmax + 1)
    rng = np.random.default_rng(2)
    spec = rng.standard_normal((modes.size,) * 3) + 1j * rng.standard_normal((modes.size,) * 3)
    e = _phase_matrix(n, modes)

    def synth(c: np.ndarray) -> np.ndarray:
        return np.einsum("ia,jb,kc,abc->ijk", e, e, e, c, optimize=True).real / n**3

    u = synth(spec)
    du = synth(spec * (1j * modes)[None, None, :])
    got = to_physical(fourier_derivative(to_spectral(jnp.asarray(u), g), g, (0, 0, 1)), g)
    scale = float(np.sum(np.abs(spec) * np.abs(modes)[None, None, :]) / n**3)
    assert_roundoff(
        float(np.max(np.abs(np.asarray(got) - du))),
        scale=scale,
        n_ops=6 * _log2(n) + 2,
        dtype="float64",
        label=f"fourier_3d_dz_N{n}",
    )


@pytest.mark.parametrize("shape", [(8,), (64,), (512,), (4096,), (8, 8), (64, 64), (16, 16, 16), (32, 32, 32)], ids=str)
def test_parseval(shape):
    """Parseval for the half spectrum: mean(u^2) = sum(w |u_hat|^2) / prod(N)^2 (section 2.2 weights)."""
    d = len(shape)
    g = FourierGrid(shape=shape, lower=(0.0,) * d, upper=(3.0,) * d)
    u = np.random.default_rng(3).standard_normal(shape)
    physical = float(np.mean(u**2))
    got = float(parseval_mean_square(to_spectral(jnp.asarray(u), g), g))
    assert_roundoff(
        physical - got,
        scale=physical,
        n_ops=int(np.prod(shape)) + 2 * d * _log2(shape[0]),
        dtype="float64",
        label=f"parseval_{'x'.join(map(str, shape))}",
    )


# ---------------------------------------------------------------------------------------------
# Section 9 table
# ---------------------------------------------------------------------------------------------


def _field(g: FourierGrid, data: jax.Array) -> Field:
    return Field(data=data, domain=g, location="node", names=("u", "v"))


def test_fourier_derivative_operator_matches_function():
    """FourierDerivative applies fourier_derivative to the Field data with no other arithmetic (bitwise)."""
    g = FourierGrid(shape=(8, 12), lower=(0.0, -1.0), upper=(2.0, 2.0))
    data = jnp.asarray(np.random.default_rng(4).standard_normal((8, 12, 2)))
    for axis, m in ((0, 1), (1, 2), (1, 3)):
        out = FourierDerivative(grid=g, axis=axis, derivative_order=m)(_field(g, data), 0.0, None)
        orders = tuple(m if d == axis else 0 for d in range(2))
        comps = jnp.moveaxis(data, -1, 0)
        ref = jnp.moveaxis(to_physical(fourier_derivative(to_spectral(comps, g), g, orders), g), 0, -1)
        assert jnp.array_equal(out.data, ref)
        assert out.location == "node"
        assert out.domain is g


# ---------------------------------------------------------------------------------------------
# D4 checklist: hand values, shapes, dtypes, jit/eager, vmap, invalid config, grads, retracing
# ---------------------------------------------------------------------------------------------


def test_grid_geometry_hand_values():
    """Periodic nodes x_j = lower + j L / N (j < N) with weights L / N; spectral shape (N_0, N_1 // 2 + 1)."""
    g = FourierGrid(shape=(4, 6), lower=(0.0, -1), upper=(2.0, 2))
    assert isinstance(g, AbstractGrid)
    assert g.halo == 0
    assert g.ndim == 2
    assert g.lower == (0.0, -1.0)
    assert g.lengths() == (2.0, 3.0)
    assert g.spectral_shape() == (4, 4)
    x = g.coordinates("node")
    assert x.shape == (4, 6, 2)
    assert_array_roundoff(x[:, 0, 0], [0.0, 0.5, 1.0, 1.5], n_ops=2, dtype="float64", label="fgrid_x0")
    assert_array_roundoff(x[0, :, 1], [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5], n_ops=2, dtype="float64", label="fgrid_x1")
    w = g.measure("node")
    assert w.shape == (4, 6)
    assert_array_roundoff(w, np.full((4, 6), 0.25), n_ops=2, dtype="float64", label="fgrid_measure")
    assert_roundoff(float(jnp.sum(w)) - 6.0, scale=6.0, n_ops=24, dtype="float64", label="fgrid_volume")


@pytest.mark.parametrize("location", ["cell", "face0", "particle", "dof"])
def test_invalid_location_raises(location):
    """FourierGrid holds only "node" points; other locations raise ValueError naming the location."""
    g = _grid1(8)
    with pytest.raises(ValueError, match=location):
        g.coordinates(location)
    with pytest.raises(ValueError, match=location):
        g.measure(location)


def test_wavenumbers_hand_values():
    """k_d = 2 pi n_d / L_d, fftfreq order on leading axes and rfftfreq order on the last axis."""
    g = FourierGrid(shape=(4, 4), lower=(0.0, 0.0), upper=(math.pi, 2 * math.pi))
    k0, k1 = wavenumbers(g)
    assert k0.shape == (4, 1)
    assert k1.shape == (1, 3)
    assert_array_roundoff(k0[:, 0], [0.0, 2.0, -4.0, -2.0], n_ops=2, dtype="float64", label="k0")
    assert_array_roundoff(k1[0], [0.0, 1.0, 2.0], n_ops=2, dtype="float64", label="k1")
    assert wavenumbers(g, jnp.float32)[0].dtype == jnp.float32


def test_nyquist_mask_and_weights_hand_values():
    """Nyquist-free mask |n_d| <= N_d/2 - 1; half-spectrum weights 1, 2, ..., 2, 1 on the last axis (N even)."""
    g = FourierGrid(shape=(4, 6), lower=(0.0, 0.0), upper=(1.0, 1.0))
    mask = np.asarray(nyquist_free_mask(g))
    assert mask.shape == (4, 4)
    expected = np.outer([True, True, False, True], [True, True, True, False])
    assert np.array_equal(mask, expected)
    w = np.asarray(half_spectrum_weights(g))
    assert w.shape == (4, 4)
    assert np.array_equal(w, np.broadcast_to([1.0, 2.0, 2.0, 1.0], (4, 4)))
    assert half_spectrum_weights(g, jnp.float32).dtype == jnp.float32


def test_derivative_hand_value_and_nyquist_rule():
    """d/dx sin x = cos x, d2/dx2 sin x = -sin x on N = 4; odd orders zero the Nyquist mode, even orders keep it."""
    g = _grid1(4)
    x = g.coordinates("node")[:, 0]
    s = to_spectral(jnp.sin(x), g)
    d1 = to_physical(fourier_derivative(s, g, (1,)), g)
    d2 = to_physical(fourier_derivative(s, g, (2,)), g)
    assert_array_roundoff(d1, jnp.cos(x), n_ops=6, dtype="float64", label="d1_sin_N4")
    assert_array_roundoff(d2, -jnp.sin(x), n_ops=6, dtype="float64", label="d2_sin_N4")
    nyq = to_spectral(jnp.cos(2 * x), g)  # (1, -1, 1, -1): pure Nyquist mode
    assert jnp.array_equal(fourier_derivative(nyq, g, (1,)), jnp.zeros_like(nyq))
    d2n = fourier_derivative(nyq, g, (2,))
    assert_array_roundoff(d2n, -4.0 * nyq, n_ops=2, dtype="float64", label="d2_nyquist_kept")
    assert jnp.array_equal(fourier_derivative(s, g, (0,)), s)


def test_helmholtz_hand_value():
    """-u'' + sigma u = f with u = sin 2x + cos 3y: f = (4 + sigma) sin 2x + (9 + sigma) cos 3y (Canuto 2006, 2.1)."""
    g = FourierGrid(shape=(16, 16), lower=(0.0, 0.0), upper=(2 * math.pi, 2 * math.pi))
    c = g.coordinates("node")
    x, y = c[..., 0], c[..., 1]
    sigma = 1.5
    u = jnp.sin(2 * x) + jnp.cos(3 * y)
    f = (4 + sigma) * jnp.sin(2 * x) + (9 + sigma) * jnp.cos(3 * y)
    assert_array_roundoff(helmholtz_solve(f, g, sigma), u, n_ops=4 * 4 + 4, dtype="float64", label="helmholtz_2d")


def test_spectral_roundtrip_and_shapes():
    """to_physical(to_spectral(u)) = u; leading component axes are batched; spectral shape (N, ..., N_last//2+1)."""
    g = FourierGrid(shape=(8, 6, 4), lower=(0.0,) * 3, upper=(1.0,) * 3)
    u = jnp.asarray(np.random.default_rng(5).standard_normal((3, 8, 6, 4)))
    s = to_spectral(u, g)
    assert s.shape == (3, *g.spectral_shape())
    assert jnp.iscomplexobj(s)
    assert_array_roundoff(to_physical(s, g), u, n_ops=4 * 3 * 3, dtype="float64", label="roundtrip_3d")


def test_dtypes_preserved_and_jit_matches_eager():
    """float32 stays float32 and complex64 stays complex64; jit and eager agree; float64 stays float64."""
    g = FourierGrid(shape=(16, 8), lower=(0.0, 0.0), upper=(1.0, 2.0))
    u64 = jnp.asarray(np.random.default_rng(6).standard_normal((16, 8)))
    for dtype, cdtype in ((jnp.float32, jnp.complex64), (jnp.float64, jnp.complex128)):
        u = u64.astype(dtype)
        s = to_spectral(u, g)
        assert s.dtype == cdtype
        ds = fourier_derivative(s, g, (1, 2))
        assert ds.dtype == cdtype
        assert to_physical(ds, g).dtype == dtype
        assert parseval_mean_square(s, g).dtype == dtype
        assert helmholtz_solve(u, g, 2.0).dtype == dtype
        f = FourierDerivative(grid=g, axis=1, derivative_order=1)
        fd = f(Field(data=u[..., None], domain=g, location="node", names=("u",)), 0.0, None)
        assert fd.data.dtype == dtype

    def pipeline(v):
        s = to_spectral(v, g)
        return to_physical(fourier_derivative(s, g, (1, 1)), g), parseval_mean_square(s, g), helmholtz_solve(v, g, 1.0)

    eager = pipeline(u64)
    jitted = jax.jit(pipeline)(u64)
    for a, b in zip(eager, jitted, strict=True):
        assert_array_roundoff(a, b, n_ops=4 * 3 * 4, dtype="float64", label="fourier_jit_eager")


def test_vmap_matches_batch():
    """Batching law: vmap over initial states equals the batched (leading-axis) evaluation."""
    g = FourierGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 1.0))
    u = jnp.asarray(np.random.default_rng(7).standard_normal((5, 8, 8)))

    def single(v):
        return to_physical(fourier_derivative(to_spectral(v, g), g, (2, 1)), g)

    vm = jax.vmap(single)(u)
    batch = single(u)
    assert vm.shape == (5, 8, 8)
    assert_array_roundoff(vm, batch, n_ops=4 * 3 * 3, dtype="float64", label="fourier_vmap")
    hv = jax.vmap(lambda v: helmholtz_solve(v, g, 1.0))(u)
    assert_array_roundoff(hv, helmholtz_solve(u, g, 1.0), n_ops=4 * 3 * 3, dtype="float64", label="helm_vmap")
    pv = jax.vmap(lambda v: parseval_mean_square(to_spectral(v, g), g))(u)
    assert pv.shape == (5,)


def test_check_grads_linear_maps():
    """Linear maps (derivative, Helmholtz, FourierDerivative) and the quadratic Parseval sum pass check_grads."""
    g = FourierGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 2.0))
    u = jnp.asarray(np.random.default_rng(8).standard_normal((8, 8)))
    op = FourierDerivative(grid=g, axis=0, derivative_order=3)
    fns = [
        lambda v: to_physical(fourier_derivative(to_spectral(v, g), g, (1, 2)), g),
        lambda v: helmholtz_solve(v, g, 0.5),
        lambda v: parseval_mean_square(to_spectral(v, g), g),
        lambda v: op(Field(data=v[..., None], domain=g, location="node", names=("u",)), 0.0, None).data,
    ]
    for fn in fns:
        check_grads(jax.jit(fn), (u,), order=1, modes=["fwd", "rev"])


def test_fourier_derivative_operator_linearize_and_names():
    """FourierDerivative is an AbstractOperator with order = stencil_width = None; names follow d^m u / dx^m."""
    g = FourierGrid(shape=(8,), lower=(0.0,), upper=(2 * math.pi,))
    op1 = FourierDerivative(grid=g, axis=0, derivative_order=1)
    op2 = FourierDerivative(grid=g, axis=0, derivative_order=2)
    assert isinstance(op1, AbstractOperator)
    assert op1.order is None
    assert op1.stencil_width is None
    x = g.coordinates("node")
    f = Field(data=jnp.sin(x), domain=g, location="node", names=("u",))
    assert op1(f, 0.0, None).names == ("du/dx0",)
    assert op2(f, 0.0, None).names == ("d2u/dx02",)
    jac = op1.linearize(f, 0.0, None)
    out = jac.mv(f)
    assert_array_roundoff(out.data, jnp.cos(x), n_ops=8, dtype="float64", label="fourier_op_linearize")


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    g = FourierGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 1.0))

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(v):
        s = to_spectral(v, g)
        return to_physical(fourier_derivative(s, g, (1, 0)), g) + helmholtz_solve(v, g, 1.0)

    for seed in range(3):
        run(jnp.asarray(np.random.default_rng(seed).standard_normal((8, 8))))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"shape": (), "lower": (), "upper": ()}, "shape"),
        ({"shape": (4, 4, 4, 4), "lower": (0.0,) * 4, "upper": (1.0,) * 4}, "shape"),
        ({"shape": (4, 4), "lower": (0.0,), "upper": (1.0, 1.0)}, "lower"),
        ({"shape": (4, 4), "lower": (0.0, 0.0), "upper": (1.0,)}, "upper"),
        ({"shape": (5,), "lower": (0.0,), "upper": (1.0,)}, "shape"),
        ({"shape": (2,), "lower": (0.0,), "upper": (1.0,)}, "shape"),
        ({"shape": (4,), "lower": (1.0,), "upper": (1.0,)}, "upper"),
        ({"shape": (4,), "lower": (0.0,), "upper": (math.inf,)}, "upper"),
    ],
    ids=["ndim0", "ndim4", "lower_len", "upper_len", "odd", "small", "upper_le_lower", "nonfinite"],
)
def test_invalid_config_raises(kwargs, match):
    """FourierGrid ValueError rules of section 2.2: ndim, bound lengths, even N >= 4, ordered finite bounds."""
    with pytest.raises(ValueError, match=match):
        FourierGrid(**kwargs)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda g: FourierDerivative(grid=g, axis=2, derivative_order=1), "axis"),
        (lambda g: FourierDerivative(grid=g, axis=0, derivative_order=-1), "derivative_order"),
        (lambda g: fourier_derivative(jnp.zeros((8, 5), complex), g, (1, -1)), "orders"),
        (lambda g: fourier_derivative(jnp.zeros((8, 5), complex), g, (1,)), "orders"),
        (lambda g: helmholtz_solve(jnp.zeros((8, 8)), g, 0.0), "sigma"),
    ],
    ids=["axis", "operator_order", "negative_order", "orders_len", "sigma"],
)
def test_invalid_derivative_config_raises(call, match):
    """Derivative ValueError rules of section 2.2: axis < ndim, orders >= 0, len(orders) == ndim; sigma > 0."""
    g = FourierGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 1.0))
    with pytest.raises(ValueError, match=match):
        call(g)


def test_operator_rejects_non_node_field():
    """FourierDerivative acts on "node" Fields on its own FourierGrid only (ValueError otherwise)."""
    g = FourierGrid(shape=(8,), lower=(0.0,), upper=(1.0,))
    op = FourierDerivative(grid=g, axis=0, derivative_order=1)
    with pytest.raises(ValueError, match="location"):
        op(Field(data=jnp.zeros((8, 1)), domain=g, location="cell", names=("u",)), 0.0, None)

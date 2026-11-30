"""cfdlab.turbulence.les.dynamic: Germano identity and the dynamic Smagorinsky coefficient (sections 3.6, 8, P10-C06).

Germano et al. (1991): L_ij = T_ij - hat(tau_ij) at round-off with bar = BoxFilter(Delta), hat = GaussianFilter(2
Delta); a single-mode hand value of L; Lilly (1992) least-squares coefficient with the clip max(<LM> / <MM>, 0) on
direct arrays; the dynamic coefficient against an independent NumPy evaluation, its Galilean and amplitude
invariance and its positive margin on the smoke field (section 6); shapes and dtypes (complex64 maps to float32, jit
equals eager, vmap), invalid configuration, gradients and retracing.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.spectral.cases import random_velocity3d
from cfdlab.spectral.fourier import FourierGrid, to_spectral
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff
from cfdlab.turbulence.les.dynamic import DynamicSmagorinsky, GermanoTerms, germano_terms, lilly_coefficient
from cfdlab.turbulence.les.filters import BoxFilter, GaussianFilter

pytestmark = pytest.mark.unit

N = 16
DELTA = 2 * (2 * math.pi / N)  # twice the grid spacing on a 2 pi box
N_OPS_IDENTITY = 60 * math.ceil(math.log2(N**3))  # contract section 8: 60 log2 N^3
N_OPS_COEFF = 200 * math.ceil(math.log2(N**3))  # about 20 FFT passes, products, sums and one division


def _grid(n: int = N) -> FourierGrid:
    return FourierGrid(shape=(n, n, n), lower=(0.0,) * 3, upper=(2 * math.pi,) * 3)


def _field(seed: int, n: int = N, mean: tuple[float, float, float] = (0.3, -0.2, 0.1)) -> jax.Array:
    return random_velocity3d(_grid(n), seed=seed, k0=3, amp=1.0, mean=mean)


def _outer(a: np.ndarray) -> np.ndarray:
    return a[:, None] * a[None, :]


@pytest.mark.slow  # why: measured over 10 s on the loaded laptop
def test_germano_identity():
    """Germano identity L_ij = T_ij - hat(tau_ij) (Germano et al. 1991, eq. 7) at round-off on a random N = 16 field.

    tau = bar(u_i u_j) - bar u_i bar u_j, T = hat(bar(u_i u_j)) - hat(bar u_i) hat(bar u_j), L = hat(bar u_i bar u_j)
    - hat(bar u_i) hat(bar u_j); bar = BoxFilter(Delta), hat = GaussianFilter(2 Delta), products in physical space.
    Controls: L, T and hat tau are each nonzero (the identity is not 0 = 0).
    """
    grid = _grid()
    t = germano_terms(_field(1), grid, BoxFilter(DELTA), GaussianFilter(2 * DELTA))
    assert isinstance(t, GermanoTerms)
    assert t.L.shape == (3, 3, N, N, N)
    assert t.T.shape == t.hat_tau.shape == t.L.shape
    defect = float(jnp.max(jnp.abs(t.L - t.T + t.hat_tau)))
    scale = float(jnp.max(jnp.abs(t.L) + jnp.abs(t.T) + jnp.abs(t.hat_tau)))
    assert_roundoff(defect, scale=scale, n_ops=N_OPS_IDENTITY, dtype="float64", label="les_germano_identity")
    for name, arr in (("L", t.L), ("T", t.T), ("hat_tau", t.hat_tau)):
        assert_positive(jnp.max(jnp.abs(arr)), scale=scale, label=f"les_germano_nonzero_{name}")


@pytest.mark.slow  # why: measured over 10 s on the loaded laptop
def test_germano_single_mode_hand_value():
    """Field u = (A sin y, 0, 0): L_11 = (A B_1)^2 / 2 [(1 - H_1^2) + (H_1^2 - H_2) cos 2y], other L_ij = 0 bitwise.

    B_k = sinc(k Delta / 2) (box), H_k = exp(-k^2 (2 Delta)^2 / 24) (Gaussian test filter); the products of
    single modes are exact on N = 8 (mode 2 resolved), so the value holds at round-off (Germano et al. 1991).
    """
    n, a, d = 8, 1.5, 0.6
    grid = _grid(n)
    y = np.asarray(grid.coordinates("node"))[..., 1]
    u = np.zeros((3, n, n, n))
    u[0] = a * np.sin(y)
    t = germano_terms(to_spectral(jnp.asarray(u), grid), grid, BoxFilter(d), GaussianFilter(2 * d))
    b1 = math.sin(d / 2) / (d / 2)
    h1, h2 = math.exp(-((2 * d) ** 2) / 24), math.exp(-4 * (2 * d) ** 2 / 24)
    ref = (a * b1) ** 2 / 2 * ((1 - h1**2) + (h1**2 - h2) * np.cos(2 * y))
    assert_array_roundoff(t.L[0, 0], jnp.asarray(ref), n_ops=60 * 9, dtype="float64", label="les_germano_mode")
    mask = np.ones((3, 3), bool)
    mask[0, 0] = False
    assert bool(jnp.all(t.L[jnp.asarray(mask)] == 0.0))


def test_lilly_clip():
    """Lilly (1992) least squares C = <L_ij M_ij> / <M_ij M_ij>, clipped to 0 where <LM> < 0 (direct arrays)."""
    rng = np.random.default_rng(2)
    m = jnp.asarray(rng.standard_normal((3, 3, 4, 5)))
    assert_roundoff(float(lilly_coefficient(3.0 * m, m)) - 3.0, scale=3.0, n_ops=200, dtype="float64", label="lilly_3")
    assert float(lilly_coefficient(-2.0 * m, m)) == 0.0
    ln = rng.standard_normal((3, 3, 4, 5))
    mn = rng.standard_normal((3, 3, 4, 5))
    r = float(np.sum(ln * mn) / np.sum(mn * mn))
    sc = float(np.sum(np.abs(ln * mn)) / np.sum(mn * mn))  # operand size of the cancelling sum
    got = float(lilly_coefficient(jnp.asarray(ln), jnp.asarray(mn)))
    if r > 0:
        assert_roundoff(got - r, scale=sc, n_ops=400, dtype="float64", label="lilly_random")
    else:
        assert got == 0.0
    lo = jnp.asarray(rng.standard_normal((3, 3, 4, 5)))
    assert float(lilly_coefficient(-lo * lo, lo * lo)) == 0.0  # <LM> < 0 strictly
    assert float(lilly_coefficient(lo, jnp.zeros_like(lo))) == 0.0  # <MM> = 0: no division


def test_lilly_clip_both_branches_seen():
    """Both clip branches over 20 random (L, M) pairs: each value is 0 or the NumPy ratio (Lilly 1992)."""
    rng = np.random.default_rng(3)
    signs = set()
    for _ in range(20):
        ln, mn = rng.standard_normal((2, 3, 3, 2))
        r = float(np.sum(ln * mn) / np.sum(mn * mn))
        sc = float(np.sum(np.abs(ln * mn)) / np.sum(mn * mn))
        got = float(lilly_coefficient(jnp.asarray(ln), jnp.asarray(mn)))
        signs.add(r > 0)
        if r > 0:
            assert_roundoff(got - r, scale=sc, n_ops=40, dtype="float64", label="lilly_branch")
        else:
            assert got == 0.0
    assert signs == {True, False}


def _np_dynamic(s: np.ndarray, n: int, delta: float) -> tuple[float, float]:
    """Independent NumPy evaluation of Lilly's C_s^2 and the operand scale sum|LM| / sum MM (2 pi box)."""
    ax = (-3, -2, -1)
    kx = np.fft.fftfreq(n, 1.0 / n)
    kz = np.fft.rfftfreq(n, 1.0 / n)
    kd = [kx.reshape(-1, 1, 1), kx.reshape(1, -1, 1), kz.reshape(1, 1, -1)]
    gt = np.exp(-(kd[0] ** 2 + kd[1] ** 2 + kd[2] ** 2) * (2 * delta) ** 2 / 24)
    kodd = [np.where(np.abs(k) == n // 2, 0.0, k) for k in kd]  # Nyquist zeroed for odd derivatives

    def phys(f):
        return np.fft.irfftn(f, s=(n, n, n), axes=ax)

    def hat(f):
        return phys(gt * np.fft.rfftn(f, axes=ax))

    def strain(sp):
        g = np.stack([np.stack([phys(1j * kodd[j] * sp[i]) for j in range(3)]) for i in range(3)])
        st = (g + np.swapaxes(g, 0, 1)) / 2
        return st, np.sqrt(2 * np.sum(st * st, axis=(0, 1)))

    u, uh = phys(s), phys(gt * s)
    st, mag = strain(s)
    sth, magh = strain(gt * s)
    lt = hat(_outer(u)) - _outer(uh)
    mt = 2 * delta**2 * (hat(mag * st) - 4 * magh * sth)
    lm, mm = float(np.sum(lt * mt)), float(np.sum(mt * mt))
    return max(lm / mm, 0.0), float(np.sum(np.abs(lt * mt))) / mm


@pytest.mark.slow  # why: measured over 10 s on the loaded laptop
def test_coefficient_matches_numpy_and_margin():
    """Dynamic C_s^2 = max(<L M> / <M M>, 0) (Germano et al. 1991, Lilly 1992) equals an independent NumPy evaluation.

    L = hat(u_i u_j) - hat u_i hat u_j, M = 2 Delta^2 (hat(|S| S) - 4 |hat S| hat S), hat = GaussianFilter(2 Delta).
    Both clip branches on random-phase R3 fields (k0 = 3), whose <LM> / <MM> sign is not fixed (no cascade):
    seed 4 is on the positive branch (margin by assert_positive), seed 5 on the clipped branch (exactly 0).
    """
    got = DynamicSmagorinsky(DELTA).coefficient(_field(4), _grid())
    assert got.shape == ()
    ref, sc = _np_dynamic(np.asarray(_field(4)), N, DELTA)
    assert_roundoff(float(got) - ref, scale=sc, n_ops=N_OPS_COEFF, dtype="float64", label="les_dynamic_numpy")
    assert_positive(got, scale=sc, label="les_dynamic_margin")
    assert float(DynamicSmagorinsky(DELTA).coefficient(_field(5), _grid())) == 0.0
    s5 = np.asarray(_field(5))
    assert _np_dynamic(s5, N, DELTA)[0] == 0.0  # the NumPy reference clips too (its raw ratio is < 0)


def test_coefficient_galilean_invariance():
    """Galilean invariance (Germano et al. 1991): a uniform U cancels in L, M uses gradients: C_s^2 is unchanged."""
    grid = _grid()
    a = DynamicSmagorinsky(DELTA).coefficient(_field(3, mean=(0.0, 0.0, 0.0)), grid)
    b = DynamicSmagorinsky(DELTA).coefficient(_field(3, mean=(2.0, -1.0, 0.5)), grid)
    _, sc = _np_dynamic(np.asarray(_field(3, mean=(0.0, 0.0, 0.0))), N, DELTA)
    assert_positive(a, scale=sc, label="les_dyn_gal_branch")  # unclipped branch: the check is not 0 = 0
    assert_roundoff(float(a - b), scale=sc * (1 + 2.0) ** 2, n_ops=N_OPS_COEFF, dtype="float64", label="les_dyn_gal")


def test_coefficient_amplitude_invariance():
    """L and M are both quadratic in u, so C_s^2(3 u) = C_s^2(u) (dimensionless coefficient, Lilly 1992)."""
    grid, s = _grid(), _field(1)
    a = DynamicSmagorinsky(DELTA).coefficient(s, grid)
    b = DynamicSmagorinsky(DELTA).coefficient(3.0 * s, grid)
    _, sc = _np_dynamic(np.asarray(s), N, DELTA)
    assert_positive(a, scale=sc, label="les_dyn_amp_branch")
    assert_roundoff(float(a - b), scale=sc, n_ops=N_OPS_COEFF, dtype="float64", label="les_dyn_amplitude")


@pytest.mark.slow  # why: measured over 10 s on the loaded laptop
def test_coefficient_zero_field():
    """Zero and uniform u: M = 0, so <MM> = 0 and the guarded ratio returns C_s^2 = 0, finite."""
    grid = _grid(8)
    s = jnp.zeros((3, *grid.spectral_shape()), jnp.complex128)
    assert float(DynamicSmagorinsky(0.5).coefficient(s, grid)) == 0.0
    s = s.at[:, 0, 0, 0].set(jnp.asarray([1.0, 2.0, 3.0]) * 8**3)
    assert float(DynamicSmagorinsky(0.5).coefficient(s, grid)) == 0.0


def test_test_filter_is_gaussian_two_delta():
    """The test filter is GaussianFilter(2 Delta): filter-width ratio a = 2 (section 3.6, Germano et al. 1991)."""
    m = DynamicSmagorinsky(0.25)
    assert isinstance(m.test_filter, GaussianFilter)
    assert m.test_filter.width == 0.5
    assert m.ratio == 2.0


def test_int_config_accepted():
    """Integer width is coerced with float() (section 2.1 int rule): width = 1 equals width = 1.0."""
    grid, s = _grid(8), _field(5, n=8)
    assert DynamicSmagorinsky(1).width == 1.0
    a, b = DynamicSmagorinsky(1).coefficient(s, grid), DynamicSmagorinsky(1.0).coefficient(s, grid)
    assert_roundoff(float(a - b), scale=float(abs(a)), n_ops=1, dtype="float64", label="les_dyn_int")


@pytest.mark.parametrize("width", [0.0, -1.0, math.inf], ids=["zero", "negative", "inf"])
def test_invalid_config_raises(width):
    """ValueError rule of DynamicSmagorinsky: the grid-filter width must be finite and > 0."""
    with pytest.raises(ValueError, match="width"):
        DynamicSmagorinsky(width)


def test_germano_terms_rejects_non_3d_grid():
    """germano_terms needs a 3D grid (three velocity components on three axes): ValueError names grid.ndim."""
    grid = FourierGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 1.0))
    s = jnp.zeros((3, *grid.spectral_shape()), jnp.complex128)
    with pytest.raises(ValueError, match="ndim"):
        germano_terms(s, grid, BoxFilter(0.1), GaussianFilter(0.2))


@pytest.mark.slow  # why: measured over 10 s on the loaded laptop
def test_shapes_dtypes_jit_vmap():
    """complex64 maps to float32 and complex128 to float64; jit equals eager; vmap over two spectra equals a loop."""
    grid = _grid(8)
    s = _field(5, n=8)
    m = DynamicSmagorinsky(0.5)
    for cdt, fdt in ((jnp.complex64, jnp.float32), (jnp.complex128, jnp.float64)):
        c = m.coefficient(s.astype(cdt), grid)
        assert c.dtype == fdt
        t = germano_terms(s.astype(cdt), grid, BoxFilter(0.5), GaussianFilter(1.0))
        assert t.L.dtype == t.T.dtype == t.hat_tau.dtype == fdt
    eager = m.coefficient(s, grid)
    jitted = eqx.filter_jit(m.coefficient)(s, grid)
    assert_roundoff(float(jitted - eager), scale=float(abs(eager)), n_ops=N_OPS_COEFF, dtype="float64", label="dj")
    tj = eqx.filter_jit(germano_terms)(s, grid, BoxFilter(0.5), GaussianFilter(1.0))
    te = germano_terms(s, grid, BoxFilter(0.5), GaussianFilter(1.0))
    assert_array_roundoff(tj.L, te.L, n_ops=N_OPS_IDENTITY, dtype="float64", label="les_germano_jit")
    batch = jnp.stack([s, _field(2, n=8)])
    vm = jax.vmap(lambda x: m.coefficient(x, grid))(batch)
    assert vm.shape == (2,)
    for i in range(2):
        one = m.coefficient(batch[i], grid)
        assert_roundoff(float(vm[i] - one), scale=float(abs(one)), n_ops=N_OPS_COEFF, dtype="float64", label="dv")


@pytest.mark.slow  # why: measured over 10 s on the loaded laptop
def test_check_grads():
    """C_s^2 is smooth where <LM> > 0 and <MM> > 0 and |S| > 0: check_grads order 1 (fwd, rev) in u; Lilly order 2."""
    n = 8
    grid = _grid(n)
    u0 = jnp.asarray(np.fft.irfftn(np.asarray(_field(14, n=n)), s=(n, n, n), axes=(-3, -2, -1)))
    m = DynamicSmagorinsky(0.5)
    assert float(m.coefficient(to_spectral(u0, grid), grid)) > 0.0  # on the smooth branch
    check_grads(jax.jit(lambda u: m.coefficient(to_spectral(u, grid), grid)), (u0,), order=1, modes=["fwd", "rev"])
    rng = np.random.default_rng(11)
    mm = jnp.asarray(rng.standard_normal((3, 3, 4)))
    ll = mm + 0.3 * jnp.asarray(rng.standard_normal((3, 3, 4)))
    check_grads(jax.jit(lilly_coefficient), (ll, mm), order=2, modes=["fwd", "rev"])
    check_grads(
        jax.jit(lambda u: germano_terms(to_spectral(u, grid), grid, BoxFilter(0.5), GaussianFilter(1.0)).L),
        (u0,),
        order=1,
        modes=["fwd", "rev"],
    )


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    grid = _grid(8)
    m = DynamicSmagorinsky(0.5)

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(x):
        return m.coefficient(x, grid)

    for seed in range(3):
        run(_field(20 + seed, n=8))

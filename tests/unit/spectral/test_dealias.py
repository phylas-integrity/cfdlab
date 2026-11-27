"""cfdlab.spectral.dealias: 3/2 and 2/3 products against exact truncated convolutions (criterion P06-C03).

Sections: P06-C03 product cases (build step 4), the D4 checklist, then the pile-up case appended by
build step 13 at the end of the file.
"""

import math
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.signal
from jax.test_util import check_grads

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import FourierGrid, nyquist_free_mask, to_physical, to_spectral
from cfdlab.spectral.models1d import Burgers1D
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff
from cfdlab.time.exponential import ETDRK4
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

Rule = Literal["none", "two_thirds", "three_halves"]


def _log2(n: int) -> int:
    return math.ceil(math.log2(n))


def _grid(shape: tuple[int, ...]) -> FourierGrid:
    d = len(shape)
    return FourierGrid(shape=shape, lower=(0.0,) * d, upper=(2 * math.pi,) * d)


def _hermitian_box(rng: np.random.Generator, kmax: int, d: int) -> np.ndarray:
    """Integer complex spectrum on the mode box |n_d| <= kmax (index n + kmax) plus its conjugate reflection."""
    shape = (2 * kmax + 1,) * d
    g = rng.integers(-8, 9, size=shape) + 1j * rng.integers(-8, 9, size=shape)
    return g + np.conj(np.flip(g))


def _box_to_half(box: np.ndarray, kmax: int, grid: FourierGrid) -> np.ndarray:
    """Scatter a full mode box |n_d| <= kmax into the rfftn half-spectrum layout of ``grid``."""
    d = grid.ndim
    out = np.zeros(grid.spectral_shape(), dtype=complex)
    modes = np.arange(-kmax, kmax + 1)
    lead = [np.mod(modes, n) for n in grid.shape[:-1]]
    keep_last = modes >= 0
    sub = box[(slice(None),) * (d - 1) + (keep_last,)]
    out[np.ix_(*lead, modes[keep_last])] = sub
    return out


def _exact_product(a_box: np.ndarray, b_box: np.ndarray, kmax: int, grid: FourierGrid) -> tuple[np.ndarray, float]:
    """Exact truncated convolution (direct, integer arithmetic) / prod(N) and its scale max sum |A_p||B_q| / prod(N)."""
    full = scipy.signal.convolve(a_box, b_box, method="direct")
    mag = scipy.signal.convolve(np.abs(a_box), np.abs(b_box), method="direct")
    centre = tuple(slice(kmax, 3 * kmax + 1) for _ in range(grid.ndim))
    total = float(np.prod(grid.shape))
    exact = _box_to_half(full[centre] / total, kmax, grid)
    return exact, float(np.max(mag[centre]) / total)


def _product_defect(rule: Rule, shape: tuple[int, ...], kmax: int, seed: int = 3) -> tuple[float, float]:
    g = _grid(shape)
    rng = np.random.default_rng(seed)
    a_box = _hermitian_box(rng, kmax, g.ndim)
    b_box = _hermitian_box(rng, kmax, g.ndim)
    exact, scale = _exact_product(a_box, b_box, kmax, g)
    a = jnp.asarray(_box_to_half(a_box, kmax, g))
    b = jnp.asarray(_box_to_half(b_box, kmax, g))
    got = np.asarray(Dealiasing(rule).product(a, b, g))
    return float(np.max(np.abs(got - exact))), scale


THREE_HALVES_SHAPES = [(8,), (16,), (64,), (256,), (1024,), (8, 8), (16, 16), (32, 32), (8, 8, 8), (16, 16, 16)]
TWO_THIRDS_SHAPES = [(16,), (64,), (256,), (16, 16), (32, 32), (16, 16, 16)]


# ---------------------------------------------------------------------------------------------
# P06-C03 product cases (build step 4)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", THREE_HALVES_SHAPES, ids=str)
def test_three_halves_equals_truncated_convolution(shape):
    """3/2 zero padding (Patterson and Orszag 1971) is the exact Galerkin truncation of the convolution.

    Hermitian integer spectra on |n_d| <= N/2 - 1 (default_rng(3)); the direct convolution is exact;
    scale max_k sum |A_p||B_q| / prod(N), n_ops = d 3 ceil(log2 M) + 2 with M = 3N/2.
    """
    kmax = shape[0] // 2 - 1
    defect, scale = _product_defect("three_halves", shape, kmax)
    m = 3 * shape[0] // 2
    assert_roundoff(
        defect,
        scale=scale,
        n_ops=len(shape) * 3 * _log2(m) + 2,
        dtype="float64",
        label=f"three_halves_{'x'.join(map(str, shape))}",
    )


@pytest.mark.parametrize("shape", TWO_THIRDS_SHAPES, ids=str)
def test_two_thirds_equals_truncated_convolution(shape):
    """2/3 truncation (Orszag 1971): with 3K + 1 <= N aliases of kept-mode products land on discarded modes only.

    Spectra on |n_d| <= K = floor((N - 1)/3) (default_rng(3)), compared on |n_d| <= K;
    n_ops = d 3 ceil(log2 N) + 2.
    """
    kmax = (shape[0] - 1) // 3
    defect, scale = _product_defect("two_thirds", shape, kmax)
    assert_roundoff(
        defect,
        scale=scale,
        n_ops=len(shape) * 3 * _log2(shape[0]) + 2,
        dtype="float64",
        label=f"two_thirds_{'x'.join(map(str, shape))}",
    )


@pytest.mark.parametrize("shape", THREE_HALVES_SHAPES, ids=str)
def test_plain_product_aliases(shape):
    """Negative control: the plain product on N points aliases (Orszag 1971), so it misses the exact convolution."""
    kmax = shape[0] // 2 - 1
    defect, scale = _product_defect("none", shape, kmax)
    m = 3 * shape[0] // 2
    with pytest.raises(ToleranceError):
        assert_roundoff(
            defect,
            scale=scale,
            n_ops=len(shape) * 3 * _log2(m) + 2,
            dtype="float64",
            label=f"plain_aliases_{'x'.join(map(str, shape))}",
        )


# ---------------------------------------------------------------------------------------------
# D4 checklist: hand values, shapes, dtypes, jit/eager, vmap, invalid config, grads, retracing
# ---------------------------------------------------------------------------------------------


def test_cutoff_and_mask_hand_values():
    """Cutoffs: two_thirds K = floor((N - 1)/3) or kmax; none and three_halves N/2 - 1 (Canuto et al. 2006, 3.4)."""
    g = _grid((16, 12))
    assert Dealiasing("two_thirds").cutoff(g) == (5, 3)
    assert Dealiasing("two_thirds", kmax=3).cutoff(g) == (3, 3)
    assert Dealiasing("none").cutoff(g) == (7, 5)
    assert Dealiasing("three_halves").cutoff(g) == (7, 5)
    g1 = _grid((8,))
    assert [bool(v) for v in Dealiasing("two_thirds").mask(g1)] == [True, True, True, False, False]
    assert np.array_equal(np.asarray(Dealiasing("none").mask(g)), np.asarray(nyquist_free_mask(g)))
    assert np.array_equal(np.asarray(Dealiasing("three_halves").mask(g)), np.asarray(nyquist_free_mask(g)))
    m2 = np.asarray(Dealiasing("two_thirds").mask(g))
    assert m2.shape == g.spectral_shape()
    lead = np.abs(np.fft.fftfreq(16, 1 / 16)) <= 5
    last = np.arange(7) <= 3
    assert np.array_equal(m2, np.outer(lead, last))


@pytest.mark.parametrize("rule", ["none", "two_thirds", "three_halves"])
def test_product_hand_value(rule):
    """Products sin x cos x = sin(2x) / 2 and sin x sin x = (1 - cos 2x) / 2 on N = 8, every rule (all modes kept)."""
    g = _grid((8,))
    x = g.coordinates("node")[:, 0]
    a, b = to_spectral(jnp.sin(x), g), to_spectral(jnp.cos(x), g)
    dl = Dealiasing(rule)
    got = to_physical(dl.product(a, b, g), g)
    assert_array_roundoff(got, 0.5 * jnp.sin(2 * x), n_ops=3 * 4 + 2, dtype="float64", label=f"sincos_{rule}")
    got2 = to_physical(dl.product(a, a, g), g)
    assert_array_roundoff(got2, 0.5 * (1 - jnp.cos(2 * x)), n_ops=3 * 4 + 2, dtype="float64", label=f"sin2_{rule}")


def test_two_thirds_drops_products_beyond_cutoff():
    """With K = 2 at N = 8, sin(2x) sin(2x) = (1 - cos 4x)/2 keeps only the mean: mode 4 > K is truncated."""
    g = _grid((8,))
    x = g.coordinates("node")[:, 0]
    a = to_spectral(jnp.sin(2 * x), g)
    got = to_physical(Dealiasing("two_thirds").product(a, a, g), g)
    assert_array_roundoff(got, jnp.full(8, 0.5), n_ops=3 * 3 + 2, dtype="float64", label="two_thirds_trunc")


def test_physical_pair_shapes_and_split_product():
    """to_physical_pair on N (none, two_thirds) or M = 3N/2 (three_halves) points; the two halves compose product."""
    g = _grid((8, 12))
    rng = np.random.default_rng(11)
    a = to_spectral(jnp.asarray(rng.standard_normal((2, 8, 12))), g)
    b = to_spectral(jnp.asarray(rng.standard_normal((2, 8, 12))), g)
    cases: tuple[tuple[Rule, tuple[int, int]], ...] = (
        ("none", (8, 12)),
        ("two_thirds", (8, 12)),
        ("three_halves", (12, 18)),
    )
    for rule, phys in cases:
        dl = Dealiasing(rule)
        pa, pb = dl.to_physical_pair(a, g), dl.to_physical_pair(b, g)
        assert pa.shape == (2, *phys)
        assert pa.dtype == jnp.float64
        split = dl.from_physical_product(pa * pb, g)
        assert split.shape == (2, *g.spectral_shape())
        assert jnp.array_equal(split, dl.product(a, b, g))
        assert not np.any(np.asarray(split)[:, ~np.asarray(dl.mask(g))])


def test_three_halves_pair_interpolates_exactly():
    """The padded inverse transform evaluates the band-limited interpolant on the M points x_j = 2 pi j / M."""
    g = _grid((8,))
    x = g.coordinates("node")[:, 0]
    pa = Dealiasing("three_halves").to_physical_pair(to_spectral(jnp.sin(x) + 0.25, g), g)
    xm = 2 * math.pi * np.arange(12) / 12
    assert_array_roundoff(pa, np.sin(xm) + 0.25, n_ops=3 * 4 + 2, dtype="float64", label="three_halves_interp")


def test_dtypes_preserved_and_jit_matches_eager():
    """complex64 stays complex64 (float32 physical pairs) and complex128 stays complex128; jit equals eager."""
    g = _grid((8, 8))
    u = jnp.asarray(np.random.default_rng(12).standard_normal((8, 8)))
    for rule in ("none", "two_thirds", "three_halves"):
        dl = Dealiasing(rule)
        for real, cplx in ((jnp.float32, jnp.complex64), (jnp.float64, jnp.complex128)):
            s = to_spectral(u.astype(real), g)
            assert dl.product(s, s, g).dtype == cplx
            assert dl.to_physical_pair(s, g).dtype == real
        s = to_spectral(u, g)
        eager = dl.product(s, s, g)
        jitted = jax.jit(lambda v, d=dl: d.product(v, v, g))(s)
        assert_array_roundoff(jitted, eager, n_ops=3 * 3 * 2 + 2, dtype="float64", label=f"dealias_jit_{rule}")


def test_vmap_matches_batch():
    """Batching law: vmap of product over a leading axis equals the batched (leading-axis) evaluation."""
    g = _grid((8, 8))
    rng = np.random.default_rng(13)
    a = to_spectral(jnp.asarray(rng.standard_normal((4, 8, 8))), g)
    b = to_spectral(jnp.asarray(rng.standard_normal((4, 8, 8))), g)
    for rule in ("none", "two_thirds", "three_halves"):
        dl = Dealiasing(rule)
        vm = jax.vmap(lambda p, q, d=dl: d.product(p, q, g))(a, b)
        assert vm.shape == (4, *g.spectral_shape())
        assert_array_roundoff(vm, dl.product(a, b, g), n_ops=3 * 3 * 2 + 2, dtype="float64", label=f"vmap_{rule}")


@pytest.mark.parametrize("rule", ["none", "two_thirds", "three_halves"])
def test_check_grads_bilinear(rule):
    """The dealiased product is bilinear in the physical inputs: check_grads at order 1 (fwd and rev)."""
    g = _grid((8,))
    rng = np.random.default_rng(14)
    u, v = jnp.asarray(rng.standard_normal(8)), jnp.asarray(rng.standard_normal(8))
    dl = Dealiasing(rule)

    def fn(p, q):
        return to_physical(dl.product(to_spectral(p, g), to_spectral(q, g), g), g)

    check_grads(jax.jit(fn), (u, v), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    g = _grid((8, 8))
    dl = Dealiasing("three_halves")

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s):
        return dl.product(s, s, g)

    for seed in range(3):
        run(to_spectral(jnp.asarray(np.random.default_rng(seed).standard_normal((8, 8))), g))


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: Dealiasing("none", kmax=2), "kmax"),
        (lambda: Dealiasing("two_thirds", kmax=0), "kmax"),
        (lambda: Dealiasing("three_halves").mask(_grid((10,))), "three_halves"),
        (lambda: Dealiasing("two_thirds", kmax=3).mask(_grid((8,))), "kmax"),
    ],
    ids=["kmax_with_other_rule", "kmax_lt_1", "three_halves_n_mod_4", "two_thirds_aliasing"],
)
def test_invalid_config_raises(call, match):
    """Dealiasing ValueError rules of section 2.2: kmax only with two_thirds, kmax >= 1, N % 4 == 0, 3 K + 1 <= N."""
    with pytest.raises(ValueError, match=match):
        call()


def test_grid_rules_raised_by_product():
    """The grid-dependent rules are raised by product, to_physical_pair and from_physical_product as well."""
    g = _grid((10,))
    dl = Dealiasing("three_halves")
    s = jnp.zeros(g.spectral_shape(), dtype=complex)
    with pytest.raises(ValueError, match="three_halves"):
        dl.product(s, s, g)
    with pytest.raises(ValueError, match="three_halves"):
        dl.to_physical_pair(s, g)
    with pytest.raises(ValueError, match="three_halves"):
        dl.from_physical_product(jnp.zeros((15,)), g)
    with pytest.raises(ValueError, match="kmax"):
        Dealiasing("two_thirds", kmax=4).cutoff(_grid((12,)))


# ---------------------------------------------------------------------------------------------
# P06-C03 pile-up case (build step 13)
# ---------------------------------------------------------------------------------------------


def _pile_up_index(rule: Rule, nu: float = 0.01, n: int = 64) -> tuple[float, float]:
    """Burgers u0 = sin x, ETDRK4 (16, 1.0), dt = 1e-3, 1500 steps; return (E_top / E_mid, E_top)."""
    g = _grid((n,))
    model = Burgers1D(g, Dealiasing(rule), nu=nu)
    s0 = to_spectral(jnp.sin(g.coordinates("node")[:, 0]), g)
    stepper = ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)
    s, _ = integrate(model, stepper, s0, t0=0.0, dt=1e-3, n_snapshots=1, recorder=SnapshotRecorder((), 1500), params={})
    energy = np.abs(np.asarray(s) / n) ** 2
    mid, top = math.ceil(n / 6), math.ceil(n / 3)
    e_top = float(energy[top : n // 2].sum())
    return e_top / float(energy[mid:top].sum()), e_top


def test_aliased_run_piles_up():
    """Aliasing pile-up (Orszag 1971): the plain product piles energy toward the cutoff, the 3/2 rule does not.

    Burgers1D, N = 64, nu = 0.01, u0 = sin x, T = 1.5. P = E_top / E_mid with E_top over integer rfft
    indices ceil(N/3)..N/2 - 1 (22..31) and E_mid over ceil(N/6)..ceil(N/3) - 1 (11..21). A resolved
    viscous solution has a spectrum that falls toward the cutoff (P < 1); strict inequalities, no
    tolerance: P_none > 1 > P_three_halves (contract measurements 6.69 and 0.734).
    """
    p_none, top_none = _pile_up_index("none")
    p_32, top_32 = _pile_up_index("three_halves")
    assert p_none > 1.0 > p_32, (p_none, p_32)
    assert top_none > top_32 > 0.0, (top_none, top_32)

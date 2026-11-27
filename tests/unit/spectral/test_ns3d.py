"""cfdlab.spectral.ns3d: RotationalNS3D, curl_hat, leray_project, taylor_green_state and observables (section 9).

Hand values on the Taylor-Green and ABC (Beltrami) fields, the round-off rows of section 9 (Leray projection
and Taylor-Green divergence, the mean momentum mode of ``u x omega``), the ETD consistency, shapes and
dtypes, invalid configuration, gradients (registered model through ``require_ad_mode``) and retracing.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab import registry
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.spectral.cases import random_velocity3d
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import FourierGrid, to_physical, to_spectral
from cfdlab.spectral.ns3d import (
    DissipationRate3D,
    Helicity3D,
    KineticEnergy3D,
    RotationalNS3D,
    curl_hat,
    leray_project,
    taylor_green_state,
)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.exponential import check_linear_part

pytestmark = pytest.mark.unit

KEY = "spectral.ins3d.rotational"


def _grid(n: int = 8) -> FourierGrid:
    return FourierGrid(shape=(n, n, n), lower=(0.0,) * 3, upper=(2 * math.pi,) * 3)


def _xyz(g: FourierGrid):
    c = g.coordinates("node")
    return c[..., 0], c[..., 1], c[..., 2]


def _abc(g: FourierGrid) -> jnp.ndarray:
    """ABC flow with A = B = C = 1, a Beltrami field: curl u = u."""
    x, y, z = _xyz(g)
    u = jnp.stack([jnp.sin(z) + jnp.cos(y), jnp.sin(x) + jnp.cos(z), jnp.sin(y) + jnp.cos(x)])
    return to_spectral(u, g)


def _k(g: FourierGrid) -> list[np.ndarray]:
    out = []
    for d, n in enumerate(g.shape):
        f = np.fft.rfftfreq(n, 1.0 / n) if d == 2 else np.fft.fftfreq(n, 1.0 / n)
        shp = [1, 1, 1]
        shp[d] = -1
        out.append(f.reshape(shp))
    return out


def _log2(n: int) -> int:
    return math.ceil(math.log2(n))


def test_curl_and_taylor_green_hand_values():
    """Taylor-Green (Brachet et al. 1983): omega = (-cos x sin y sin z, -sin x cos y sin z, 2 sin x sin y cos z)."""
    g = _grid()
    x, y, z = _xyz(g)
    s = taylor_green_state(g)
    u = to_physical(s, g)
    ref_u = jnp.stack([jnp.sin(x) * jnp.cos(y) * jnp.cos(z), -jnp.cos(x) * jnp.sin(y) * jnp.cos(z), jnp.zeros_like(x)])
    assert_array_roundoff(u, ref_u, n_ops=2 * 3 * 3, dtype="float64", label="tg_state")
    om = to_physical(curl_hat(s, g), g)
    ref = jnp.stack(
        [
            -jnp.cos(x) * jnp.sin(y) * jnp.sin(z),
            -jnp.sin(x) * jnp.cos(y) * jnp.sin(z),
            2 * jnp.sin(x) * jnp.sin(y) * jnp.cos(z),
        ]
    )
    assert_array_roundoff(om, ref, n_ops=2 * 3 * 3 + 2, dtype="float64", label="tg_curl")
    assert_roundoff(
        abs(float(KineticEnergy3D(g)(s, 0.0, {})) - 0.125), scale=0.125, n_ops=2 * 512, dtype="float64", label="tg_e"
    )


def test_beltrami_hand_values():
    """ABC flow: curl u = u, so u x omega = 0 (explicit_rhs is round-off), E = 1.5, H = 3, eps = 3 nu, dt = 1/12."""
    g = _grid()
    s = _abc(g)
    m = RotationalNS3D(g, Dealiasing("two_thirds"), nu=0.1)
    assert_array_roundoff(curl_hat(s, g), s, n_ops=2 * 3 * 3 + 2, dtype="float64", label="abc_curl")
    rhs = float(jnp.max(jnp.abs(m.explicit_rhs(s, 0.0, {}))))
    assert_roundoff(rhs, scale=float(jnp.max(jnp.abs(s))), n_ops=m.ops_per_step(), dtype="float64", label="abc_rhs")
    for obs, value in ((KineticEnergy3D(g), 1.5), (Helicity3D(g), 3.0), (DissipationRate3D(g, nu=0.1), 0.3)):
        got = float(obs(s, 0.0, {}))
        assert_roundoff(abs(got - value), scale=value, n_ops=2 * 512 * 3, dtype="float64", label=obs.name)
    dt = float(m.max_stable_dt(s, {}))  # max|u_d| = 2 on the nodes, kmax_d = 2 (K = 2 at N = 8)
    assert_roundoff(abs(dt - 1.0 / 12.0), scale=1.0 / 12.0, n_ops=3 * 3 + 6, dtype="float64", label="abc_dt")
    assert m.ops_per_step() == 18 * 3 + 40
    names = [(c.name, c.units) for c in (KineticEnergy3D, Helicity3D, DissipationRate3D)]
    assert names == [("kinetic_energy3d", "1"), ("helicity3d", "1"), ("dissipation3d", "1")]


def test_leray_hand_values_and_totals():
    """Leray: gradients project to 0, solenoidal fields are unchanged, k = 0 is the identity; totals are means."""
    g = _grid()
    x, y, _ = _xyz(g)
    grad = to_spectral(jnp.stack([jnp.cos(x) * jnp.sin(y), jnp.sin(x) * jnp.cos(y), jnp.zeros_like(x)]), g)
    scale = float(jnp.max(jnp.abs(grad)))
    assert_roundoff(
        float(jnp.max(jnp.abs(leray_project(grad, g)))), scale=scale, n_ops=8, dtype="float64", label="grad"
    )
    s = _abc(g)
    assert_array_roundoff(leray_project(s, g), s, n_ops=8, dtype="float64", label="leray_solenoidal")
    mean = to_spectral(jnp.ones((3, 8, 8, 8)) * jnp.array([0.3, -0.2, 0.1])[:, None, None, None], g)
    assert_array_roundoff(leray_project(mean, g), mean, n_ops=8, dtype="float64", label="leray_mean")
    m = RotationalNS3D(g, Dealiasing("two_thirds"), nu=0.0)
    totals = m.conserved_totals(s + mean)
    assert totals.shape == (3,)
    assert_array_roundoff(totals, jnp.array([0.3, -0.2, 0.1]), n_ops=4, dtype="float64", label="totals3d")


@pytest.mark.parametrize("n", [8, 16, 32])
def test_projection_divergence_free(n):
    """Leray projection is solenoidal: k . P f = 0 at round-off (scale of the summed terms, n_ops 8)."""
    g = _grid(n)
    rng = np.random.default_rng(9)
    shp = (3, *g.spectral_shape())
    f = rng.standard_normal(shp) + 1j * rng.standard_normal(shp)
    p = np.asarray(leray_project(jnp.asarray(f), g))
    k = _k(g)
    div = np.abs(sum(k[d] * p[d] for d in range(3)))
    k2 = sum(kd**2 for kd in k)
    kf = np.abs(sum(k[d] * f[d] for d in range(3)))
    q = np.divide(kf, k2, out=np.zeros_like(kf), where=k2 > 0)
    scale = np.max(sum(np.abs(k[d]) * (np.abs(f[d]) + np.abs(k[d]) * q) for d in range(3)))
    assert_roundoff(float(np.max(div)), scale=float(scale), n_ops=8, dtype="float64", label=f"leray_div_{n}")


@pytest.mark.parametrize("n", [16, 32])
def test_taylor_green_divergence_free(n):
    """Taylor-Green is solenoidal: max_k |k . u_hat| at round-off, scale max_k sum_d |k_d| |u_hat_d|."""
    g = _grid(n)
    s = np.asarray(taylor_green_state(g))
    k = _k(g)
    div = np.max(np.abs(sum(k[d] * s[d] for d in range(3))))
    scale = np.max(sum(np.abs(k[d]) * np.abs(s[d]) for d in range(3)))
    assert_roundoff(float(div), scale=float(scale), n_ops=3 * _log2(n) + 3, dtype="float64", label=f"tg_div_{n}")


@pytest.mark.parametrize("n", [8, 16])
def test_mean_momentum_mode_roundoff(n):
    """Mechanism of the conservation claim: the k = 0 mode of P(u x omega) is round-off (inviscid, two_thirds)."""
    g = _grid(n)
    m = RotationalNS3D(g, Dealiasing("two_thirds"), nu=0.0)
    kmax = Dealiasing("two_thirds").cutoff(g)[0]
    s = random_velocity3d(g, seed=7, k0=kmax, amp=2.0, mean=(0.3, -0.2, 0.1))
    defect = float(jnp.max(jnp.abs(m.explicit_rhs(s, 0.0, {})[:, 0, 0, 0])))
    u = to_physical(s, g)
    om = to_physical(curl_hat(s, g), g)
    scale = float(jnp.sum(jnp.linalg.norm(u, axis=0) * jnp.linalg.norm(om, axis=0)))
    n_ops = n**3 + 18 * _log2(n) + 40
    assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"mean_mode_{n}")


def test_check_linear_part():
    """ETD consistency (Cox and Matthews 2002): implicit_rhs(s) equals L s (broadcast over components) at round-off."""
    g = _grid()
    m = RotationalNS3D(g, Dealiasing("two_thirds"), nu=0.05)
    s = random_velocity3d(g, seed=1, k0=2, amp=1.0, mean=(0.1, 0.0, 0.0))
    lin = m.linear_part()
    assert lin.eigenvalues.shape == g.spectral_shape()
    defect = float(check_linear_part(m, lin, s, 0.0, {}))
    scale = float(jnp.max(jnp.abs(lin.eigenvalues * s)))
    assert_roundoff(defect, scale=scale, n_ops=1, dtype="float64", label="ns3d_linear_part")


def test_shapes_dtypes_jit_vmap():
    """Shape and dtype contract: complex64 stays complex64; jit equals eager; vmap equals the per-state loop."""
    g = _grid()
    m = RotationalNS3D(g, Dealiasing("two_thirds"), nu=0.05)
    base = random_velocity3d(g, seed=2, k0=2, amp=1.0, mean=(0.0, 0.1, 0.0))
    for real, cplx in ((jnp.float32, jnp.complex64), (jnp.float64, jnp.complex128)):
        s = base.astype(cplx)
        assert m.explicit_rhs(s, 0.0, {}).dtype == cplx
        assert m.implicit_rhs(s, 0.0, {}).dtype == cplx
        assert m.max_stable_dt(s, {}).dtype == real
        assert m.conserved_totals(s).dtype == real
        assert curl_hat(s, g).dtype == cplx
        assert leray_project(s, g).dtype == cplx
        for obs in (KineticEnergy3D(g), Helicity3D(g), DissipationRate3D(g, nu=0.05)):
            assert obs(s, 0.0, {}).dtype == real
        assert taylor_green_state(g, real).dtype == cplx
    eager = m.explicit_rhs(base, 0.0, {})
    jitted = eqx.filter_jit(m.explicit_rhs)(base, 0.0, {})
    assert eager.shape == (3, 8, 8, 5)
    assert_array_roundoff(jitted, eager, n_ops=m.ops_per_step(), dtype="float64", label="ns3d_jit")
    batch = jnp.stack([base, random_velocity3d(g, seed=3, k0=2, amp=1.0, mean=(0.0, 0.0, 0.0))])
    vm = jax.vmap(lambda v: m.explicit_rhs(v, 0.0, {}))(batch)
    assert vm.shape == (2, 3, 8, 8, 5)
    for i in range(2):
        assert_array_roundoff(
            vm[i], m.explicit_rhs(batch[i], 0.0, {}), n_ops=m.ops_per_step(), dtype="float64", label="ns3d_vmap"
        )


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: RotationalNS3D(FourierGrid((8, 8), (0, 0), (1, 1)), Dealiasing("none"), nu=0.1), "ndim"),
        (lambda: RotationalNS3D(_grid(), Dealiasing("none"), nu=-0.1), "nu"),
    ],
    ids=["ndim", "nu_negative"],
)
def test_invalid_config_raises(call, match):
    """Section 2.2 ValueError rules of RotationalNS3D: grid.ndim != 3; nu < 0."""
    with pytest.raises(ValueError, match=match):
        call()


def test_check_grads_registered_model():
    """explicit_rhs of the registered model is differentiable (check_grads order 1); modes via require_ad_mode."""
    entry = registry.get(KEY)
    fwd = require_ad_mode(entry, "jvp").model
    rev = require_ad_mode(entry, "vjp_unrolled").model
    g = fwd.grid
    u = to_physical(random_velocity3d(g, seed=8, k0=3, amp=1.0, mean=(0.1, 0.0, -0.1)), g)

    def make(model):
        return jax.jit(lambda v: to_physical(model.explicit_rhs(to_spectral(v, g), 0.0, {}), g))

    check_grads(make(fwd), (u,), order=1, modes=["fwd"])
    check_grads(make(rev), (u,), order=1, modes=["rev"])


def test_check_grads_operators_and_observables():
    """curl_hat and leray_project are linear, the observables quadratic: check_grads (fwd and rev) in physical space."""
    g = _grid(4)
    u = jnp.asarray(np.random.default_rng(10).standard_normal((3, 4, 4, 4)))
    fns = [
        lambda v: to_physical(curl_hat(to_spectral(v, g), g), g),
        lambda v: to_physical(leray_project(to_spectral(v, g), g), g),
        *[
            (lambda v, o=o: o(to_spectral(v, g), 0.0, {}))
            for o in (KineticEnergy3D(g), Helicity3D(g), DissipationRate3D(g, nu=0.1))
        ],
    ]
    for fn in fns:
        check_grads(jax.jit(fn), (u,), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    g = _grid()
    m = RotationalNS3D(g, Dealiasing("two_thirds"), nu=0.05)

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s):
        return m.explicit_rhs(s, 0.0, {}) + m.implicit_rhs(s, 0.0, {})

    for seed in range(3):
        run(random_velocity3d(g, seed=seed, k0=2, amp=1.0, mean=(0.0, 0.0, 0.0)))

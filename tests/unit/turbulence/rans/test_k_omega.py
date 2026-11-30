"""Unit tests of cfdlab.turbulence.rans.k_omega (contract docs/design/phase-10.md section 3.2, Q1).

The Wilcox (2006) k-omega model (Wilcox 2008, doi:10.2514/1.36541) as printed on the NASA TMR Wilcox2006 page:
``nu_t = k / omega_hat``, ``omega_hat = max(omega, C_lim sqrt(2 S_bar_ij S_bar_ij / beta^*))``, sources
``P - beta^* k omega`` and ``(gamma omega / k) P - beta omega^2``, diffusivities ``nu + sigma k / omega``, cross
diffusion ``(sigma_d / omega) dk/dx_j domega/dx_j``. Hand values below use the TMR constants. ``KOmega2006`` has
no static configuration (no fields), so the ValueError and int-config checklist items have nothing to check.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.turbulence.rans.base import AbstractRANSClosure
from cfdlab.turbulence.rans.k_omega import KOmega2006, KOmega2006Coefficients

pytestmark = pytest.mark.unit

CL = KOmega2006()
NU = jnp.asarray(1e-3)
# k = 1, omega = 1, (dU/dy)^2 = 0.36: C_lim sqrt(0.36 / 0.09) = 7/8 * 2 = 1.75 > omega, so the limiter is active.
G_LIM = 0.36
OMEGA_HAT_LIM = 1.75


def _c(dtype=jnp.float64):
    return jax.tree.map(lambda a: a.astype(dtype), CL.default_coefficients())


def _q(k, w, dtype=jnp.float64):
    return jnp.asarray([k, w], dtype=dtype)


def test_is_final_closure():
    """Section 3.2: KOmega2006 implements AbstractRANSClosure with variables (k, omega) and is concrete."""
    assert issubclass(KOmega2006, AbstractRANSClosure)
    assert KOmega2006.names == ("k", "omega")
    assert not KOmega2006.__abstractmethods__


def test_no_static_configuration():
    """Checklist item 4: KOmega2006 has no static configuration, so no ValueError rule exists."""
    assert [f.name for f in dataclasses.fields(KOmega2006)] == []


def test_default_coefficients_tmr_values():
    """Wilcox2006 constants as printed on the TMR page (sigma_k 0.6, sigma_w 0.5, beta* 0.09, gamma 13/25, ...)."""
    c = CL.default_coefficients()
    assert isinstance(c, KOmega2006Coefficients)
    got = {f.name: float(getattr(c, f.name)) for f in dataclasses.fields(c)}
    want = {
        "sigma_k": 0.6,
        "sigma_w": 0.5,
        "beta_star": 0.09,
        "gamma": 13 / 25,
        "beta_0": 0.0708,
        "C_lim": 7 / 8,
        "sigma_d": 1 / 8,
    }
    assert got == want
    assert all(getattr(c, n).shape == () for n in want)


def test_gamma_reproduces_karman_constant():
    """TMR/Wilcox: gamma = beta_0 / beta* - sigma_w kappa^2 / sqrt(beta*) with kappa = 0.40 (log-law calibration)."""
    c = CL.default_coefficients()
    derived = c.beta_0 / c.beta_star - c.sigma_w * 0.40**2 / jnp.sqrt(c.beta_star)
    scale = float(c.beta_0 / c.beta_star + c.sigma_w * 0.40**2 / jnp.sqrt(c.beta_star))
    assert_roundoff(float(derived - c.gamma), scale=scale, n_ops=8, dtype="float64", label="komega2006:gamma")


def test_eddy_viscosity_hand_values():
    """nu_t = k / omega_hat: unlimited k=2, omega=4 gives 0.5; limited k=1, omega=1, S^2=0.36 gives 1/1.75."""
    c = _c()
    q = jnp.asarray([[2.0, 1.0], [4.0, 1.0]])
    g = jnp.asarray([0.0, G_LIM])
    got = CL.eddy_viscosity(q, g, jnp.ones(2), NU, c)
    assert_array_roundoff(got, np.asarray([0.5, 1.0 / OMEGA_HAT_LIM]), n_ops=8, dtype="float64", label="nu_t")


def test_eddy_viscosity_zero_at_wall():
    """Wall condition k_wall = 0 (TMR): nu_t = 0 exactly, with or without the limiter."""
    q = jnp.asarray([[0.0, 0.0], [5.0, 1.0]])
    got = CL.eddy_viscosity(q, jnp.asarray([0.0, G_LIM]), jnp.zeros(2), NU, _c())
    assert np.array_equal(np.asarray(got), np.zeros(2))


def test_limiter_continuous_at_tie():
    """omega_hat = max(omega, C_lim sqrt(S^2 / beta*)) is continuous: at omega = 1.75 both branches give 1/1.75."""
    c = _c()
    q = jnp.asarray([[1.0], [OMEGA_HAT_LIM]])
    tie = CL.eddy_viscosity(q, jnp.asarray([G_LIM]), jnp.ones(1), NU, c)
    assert_array_roundoff(tie, np.asarray([1.0 / OMEGA_HAT_LIM]), n_ops=8, dtype="float64", label="tie")


def test_sources_hand_values():
    """TMR sources, P = nu_t S^2: (k S^2 / omega_hat - beta* k omega, gamma omega S^2 / omega_hat - beta_0 omega^2)."""
    q = jnp.asarray([[2.0, 1.0], [4.0, 1.0]])
    g = jnp.asarray([0.25, G_LIM])
    got = CL.sources(q, g, jnp.ones(2), NU, _c())
    # Unlimited point: omega_hat = omega = 4 (C_lim sqrt(0.25 / 0.09) = 1.458 < 4); limited point: omega_hat = 1.75.
    want = np.asarray(
        [
            [2.0 * 0.25 / 4.0 - 0.09 * 2.0 * 4.0, 0.36 / 1.75 - 0.09],
            [0.52 * 0.25 - 0.0708 * 16.0, 0.52 * 0.36 / 1.75 - 0.0708],
        ]
    )
    assert_array_roundoff(got, want, n_ops=12, dtype="float64", label="sources")


def test_sources_zero_k_production_and_destruction():
    """Wall value k = 0: the k source vanishes exactly, so k = 0 is a fixed point of the k equation's source."""
    q = jnp.asarray([[0.0, 0.0], [3.0, 0.5]])
    got = CL.sources(q, jnp.asarray([G_LIM, 1.0]), jnp.ones(2), NU, _c())
    assert np.array_equal(np.asarray(got[0]), np.zeros(2))


def test_sources_reduce_to_homogeneous_rates():
    """Section 3.2: with grad u = 0 the sources equal the homogeneous rates (-beta* k omega, -beta_0 omega^2)."""
    c = _c()
    q = _q(2.0, 3.0)
    got = CL.sources(q, jnp.asarray(0.0), jnp.asarray(jnp.inf), NU, c)
    assert_array_roundoff(got, CL.homogeneous_rates(q, c), n_ops=8, dtype="float64", label="sources_homog")


def test_homogeneous_rates_hand_values():
    """Homogeneous decay (f_beta = 1): k=2, omega=3 gives (-0.09 * 6, -0.0708 * 9) = (-0.54, -0.6372)."""
    got = CL.homogeneous_rates(_q(2.0, 3.0), _c())
    assert_array_roundoff(got, np.asarray([-0.54, -0.6372]), n_ops=4, dtype="float64", label="homog")


def test_diffusivities_hand_values():
    """TMR diffusion (mu + sigma rho k / omega), not nu_t / sigma: k=2, omega=4, nu=1e-3 gives (0.301, 0.251)."""
    got = CL.diffusivities(jnp.asarray([[2.0], [4.0]]), jnp.ones(1), NU, _c())
    assert_array_roundoff(got, np.asarray([[0.301], [0.251]]), n_ops=4, dtype="float64", label="diffusivities")


def test_diffusivities_ignore_limiter():
    """The diffusivity uses omega, not omega_hat: it does not depend on the shear (no grad_u_sq argument)."""
    q = jnp.asarray([[1.0], [1.0]])
    diff = CL.diffusivities(q, jnp.ones(1), NU, _c())
    nu_t = CL.eddy_viscosity(q, jnp.asarray([G_LIM]), jnp.ones(1), NU, _c())
    assert_array_roundoff(diff[0], np.asarray([1e-3 + 0.6]), n_ops=4, dtype="float64", label="diff_unlimited")
    assert float(nu_t[0]) < float(diff[0, 0] - 1e-3) / 0.6


def test_cross_terms_hand_values():
    """sigma_d = 1/8 where dk domega > 0, else 0: dk=2, domega=3, omega=4 gives 6/32; reversed sign and 0 give 0."""
    q = jnp.asarray([[1.0, 1.0, 1.0], [4.0, 4.0, 4.0]])
    dq = jnp.asarray([[2.0, -2.0, 0.0], [3.0, 3.0, 3.0]])
    got = CL.cross_terms(q, dq, jnp.ones(3), NU, _c())
    assert np.array_equal(np.asarray(got[0]), np.zeros(3))
    assert_array_roundoff(got[1], np.asarray([6.0 / 32.0, 0.0, 0.0]), n_ops=4, dtype="float64", label="cross")


def _calls(dtype):
    """Each public method as f(q, c) at a (2, 3) point set: one unlimited, one limited, one positive cross term."""
    g = jnp.asarray([0.25, G_LIM, 0.04], dtype=dtype)
    d = jnp.ones(3, dtype=dtype)
    nu = jnp.asarray(1e-3, dtype=dtype)
    dq = jnp.asarray([[2.0, 0.5, -1.0], [3.0, 1.5, 2.0]], dtype=dtype)
    return {
        "eddy_viscosity": lambda q, c: CL.eddy_viscosity(q, g, d, nu, c),
        "sources": lambda q, c: CL.sources(q, g, d, nu, c),
        "diffusivities": lambda q, c: CL.diffusivities(q, d, nu, c),
        "cross_terms": lambda q, c: CL.cross_terms(q, dq, d, nu, c),
        "homogeneous_rates": lambda q, c: CL.homogeneous_rates(q[:, 0], c),
    }


def _qs(dtype):
    return jnp.asarray([[2.0, 1.0, 0.7], [4.0, 1.0, 2.5]], dtype=dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("name", sorted(_calls(jnp.float64)))
def test_jit_matches_eager_and_keeps_dtype(name, dtype):
    """Checklist 3: jit and eager agree; float32 inputs stay float32 (coefficients cast to the state dtype)."""
    f = _calls(dtype)[name]
    q, c = _qs(dtype), CL.default_coefficients()
    eager, jitted = f(q, c), jax.jit(f)(q, c)
    assert eager.dtype == jnp.dtype(dtype)
    assert jitted.dtype == jnp.dtype(dtype)
    assert_array_roundoff(jitted, eager, n_ops=16, dtype=dtype, label=f"jit:{name}")


@pytest.mark.parametrize("name", sorted(_calls(jnp.float64)))
def test_vmap_matches_pointwise(name):
    """Checklist 2: pointwise closures commute with vmap over a batch of point sets; output shapes per contract."""
    f = _calls(jnp.float64)[name]
    c = CL.default_coefficients()
    qb = jnp.stack([_qs(jnp.float64), 1.5 * _qs(jnp.float64)])
    batched = jax.vmap(f, in_axes=(0, None))(qb, c)
    looped = jnp.stack([f(qb[0], c), f(qb[1], c)])
    want_shape = {"eddy_viscosity": (2, 3), "homogeneous_rates": (2, 2)}.get(name, (2, 2, 3))
    assert batched.shape == want_shape
    assert_array_roundoff(batched, looped, n_ops=16, dtype="float64", label=f"vmap:{name}")


@pytest.mark.parametrize("name", sorted(_calls(jnp.float64)))
def test_check_grads_state_and_coefficients(name):
    """Checklist 5: check_grads order 1, fwd and rev, in q and in the coefficient PyTree, away from the switch ties."""
    f = _calls(jnp.float64)[name]

    def g(q, c):  # check_grads perturbs with NumPy arrays; the jaxtyping/beartype hook accepts jax Arrays only
        return f(jnp.asarray(q), jax.tree.map(jnp.asarray, c))

    check_grads(jax.jit(g), (_qs(jnp.float64), CL.default_coefficients()), order=1, modes=["fwd", "rev"])


def test_gradient_finite_at_zero_shear():
    """The limiter square root is on its active branch only: d nu_t / d(S^2, beta*, C_lim) at S^2 = 0 is finite."""
    q = _q(2.0, 3.0)

    def nu_t(g, c):
        return CL.eddy_viscosity(q, g, jnp.asarray(1.0), NU, c)

    dg, dc = jax.grad(nu_t, argnums=(0, 1))(jnp.asarray(0.0), CL.default_coefficients())
    leaves = [dg, *jax.tree.leaves(dc)]
    assert all(bool(jnp.isfinite(x)) for x in leaves)
    assert float(dg) == 0.0


def test_no_retracing():
    """Checklist 6: repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    calls = _calls(jnp.float64)

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def all_terms(q, c):
        return [f(q, c) for f in calls.values()]

    c = CL.default_coefficients()
    for scale in (1.0, 2.0, 3.0):
        all_terms(scale * _qs(jnp.float64), c)

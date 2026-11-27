"""Unit tests for cfdlab.dg.fluxes: the central flux F = (f(u_L) + f(u_R)) / 2 (contract section 3.14).

Hesthaven and Warburton 2008, section 2.2: the central flux is consistent (F(u, u) = f(u)), symmetric and the
theta = 0 member of the family F = {f} - theta |a| [u] / 2 for linear advection (energy conserving). The D4
checklist: hand values, consistency, broadcasting, dtypes, jit, vmap, check_grads and retracing.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.dg.fluxes import CentralFlux
from cfdlab.fv.laws import Burgers, Euler1D, LinearAdvection
from cfdlab.fv.riemann.fluxes import AbstractNumericalFlux, Rusanov
from cfdlab.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit


def _euler_states(n, seed):
    rng = np.random.default_rng(seed)
    rho = 1.0 + 0.2 * rng.random(n)
    v = 0.5 * rng.standard_normal(n)
    p = 1.0 + 0.3 * rng.random(n)
    return Euler1D(1.4).from_primitive(jnp.asarray(np.stack([rho, v, p], axis=-1)))


def test_hand_values():
    """Hand values: Burgers (2, -1) gives (2 + 0.5)/2 = 1.25; linear advection a = 2, (3, 1) gives (6 + 2)/2 = 4."""
    burgers = CentralFlux()(Burgers(), jnp.array([2.0]), jnp.array([-1.0]))
    adv = CentralFlux()(LinearAdvection(2.0), jnp.array([3.0]), jnp.array([1.0]))
    assert float(burgers[0]) == 1.25
    assert float(adv[0]) == 4.0
    assert isinstance(CentralFlux(), AbstractNumericalFlux)


@pytest.mark.parametrize("law", [LinearAdvection(-0.7), Burgers(), Euler1D(1.4)], ids=["advection", "burgers", "euler"])
def test_consistent_and_symmetric(law):
    """Consistency F(u, u) = f(u) and symmetry F(u_L, u_R) = F(u_R, u_L) (exact: one sum and one halving)."""
    if law.ncomp == 3:
        ul, ur = _euler_states(7, 0), _euler_states(7, 1)
    else:
        ul = jax.random.normal(jax.random.key(0), (7, 1))
        ur = jax.random.normal(jax.random.key(1), (7, 1))
    flux = CentralFlux()
    assert bool(jnp.array_equal(flux(law, ul, ul), 0.5 * (law.flux(ul) + law.flux(ul))))
    assert_array_roundoff(flux(law, ul, ul), law.flux(ul), n_ops=2, dtype="float64", label="central.consistent")
    assert bool(jnp.array_equal(flux(law, ul, ur), flux(law, ur, ul)))


def test_theta_zero_member_of_upwind_family():
    """Linear advection: Rusanov minus central is -|a| (u_R - u_L) / 2 (the theta = 1 minus theta = 0 term)."""
    law = LinearAdvection(-1.3)
    ul = jax.random.normal(jax.random.key(2), (9, 1))
    ur = jax.random.normal(jax.random.key(3), (9, 1))
    diff = Rusanov()(law, ul, ur) - CentralFlux()(law, ul, ur)
    assert_array_roundoff(diff, -0.65 * (ur - ul), n_ops=6, dtype="float64", label="central.upwind_family")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract: float32 stays float32 (float64 too); the jitted flux equals the eager one."""
    ul, ur = _euler_states(5, 2).astype(dtype), _euler_states(5, 3).astype(dtype)
    law = Euler1D(1.4)
    eager = CentralFlux()(law, ul, ur)
    jitted = eqx.filter_jit(lambda a, b: CentralFlux()(law, a, b))(ul, ur)
    assert eager.dtype == dtype
    assert eager.shape == (5, 3)
    tag = np.dtype(dtype).name
    assert_array_roundoff(jitted, eager, n_ops=8, dtype=tag, label=f"central.jit.{tag}")


def test_vmap_and_broadcast():
    """Broadcast over leading axes equals vmap over a batch axis."""
    law = Burgers()
    ul = jax.random.normal(jax.random.key(4), (3, 4, 1))
    ur = jax.random.normal(jax.random.key(5), (3, 4, 1))
    out = jax.vmap(lambda a, b: CentralFlux()(law, a, b))(ul, ur)
    assert out.shape == (3, 4, 1)
    assert_array_roundoff(out, CentralFlux()(law, ul, ur), n_ops=4, dtype="float64", label="central.vmap")


def test_check_grads():
    """The central flux of Euler is smooth in admissible states: check_grads (fwd and rev)."""
    law = Euler1D(1.4)
    check_grads(
        jax.jit(lambda a, b: CentralFlux()(law, a, b)),
        (_euler_states(4, 4), _euler_states(4, 5)),
        order=1,
        modes=("fwd", "rev"),
    )


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    law = LinearAdvection(1.0)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(a, b):
        return CentralFlux()(law, a, b)

    first = run(jnp.ones((3, 1)), jnp.zeros((3, 1)))
    second = run(2.0 * jnp.ones((3, 1)), jnp.ones((3, 1)))
    assert first.shape == second.shape == (3, 1)


def test_int_config_accepted():
    """CentralFlux has no static configuration; an int-speed law is accepted and the flux is a float."""
    out = CentralFlux()(LinearAdvection(1), jnp.array([1.0]), jnp.array([3.0]))
    assert float(out[0]) == 2.0
    assert out.dtype == jnp.float64

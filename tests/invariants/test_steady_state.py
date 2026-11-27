"""Exact steady states stay steady under the registered time steppers (CATALOG ``steady_state``).

Shared, append-only file (docs/design/phase-06.md section 8 P06-C05 and section 14): Phase 05 appends
its Boussinesq functions, Phase 06 owns ``test_steady_state_spectral``. Each function selects its rows
with ``registry.select(invariant="steady_state", family=...)`` and runs ``CATALOG["steady_state"]`` on
the row's smoke case.

References
----------
- G. J. Chandler, R. R. Kerswell, J. Fluid Mech. 722, 554-595, 2013, doi:10.1017/jfm.2013.122.
- S. M. Cox, P. C. Matthews, J. Comput. Phys. 176, 430-455, 2002, doi:10.1006/jcph.2002.6995.
"""

from typing import Any

import jax.numpy as jnp
import pytest

from cfdlab import registry
from cfdlab.incompressible.boussinesq import BOUSSINESQ_ROW
from cfdlab.testing.invariants import CATALOG, run_case
from cfdlab.testing.tolerances import assert_roundoff


@pytest.mark.invariants
@pytest.mark.parametrize(
    "entry", registry.select(invariant="steady_state", family="spectral"), ids=lambda e: e.metadata.key
)
def test_steady_state_spectral(entry):
    """Kolmogorov laminar state is a fixed point of forced 2D Navier-Stokes (P06-C05, Chandler and Kerswell 2013).

    ``omega_0 = -(chi / (nu kappa)) cos(kappa y)`` balances the forcing and has zero nonlinear term, so 100
    ETDRK4 steps (Cox and Matthews 2002) move it by round-off only: ``assert_roundoff(max|s(100 dt) -
    s0|, scale = max|s0|, n_ops = n_steps * ops_per_step)`` (contract: 5.55e-11 against 3.98e-8).
    """
    CATALOG["steady_state"](entry, entry.smoke_case())


# Phase 05 (docs/design/phase-05.md section 10, P05-C10, ``-k boussinesq``): appended below, Phase 06 above.


@pytest.mark.invariants
@pytest.mark.parametrize(
    "entry", registry.select(invariant="steady_state", equations="boussinesq2d"), ids=lambda e: e.metadata.key
)
def test_steady_state_boussinesq(entry):
    """Conduction state of the Boussinesq box is an exact steady state (P05-C10; Chandrasekhar 1961, ch. II).

    Reference: Chandrasekhar, S. (1961), Hydrodynamic and Hydromagnetic Stability, Oxford University Press.

    ``u = 0`` and ``T`` linear between the Dirichlet walls: the buoyancy ``Ra Pr T e_g`` depends on the gravity
    coordinate only, so it is a discrete gradient on the ``face_g`` unknowns and the projection removes it, and the
    linear ``T`` is exact for the order-2 Dirichlet closure. 50 RK4 steps at ``dt = 1e-5`` (16 x 16, ``Ra = 1e5``,
    ``Pr = 0.71``) move the state by round-off only: ``assert_roundoff(max|s(50 dt) - s0|, scale = max|s0|,
    n_ops = n_steps ops_per_step)`` (contract: ``max |u| <= 3.6e-15``).
    """
    CATALOG["steady_state"](entry, entry.smoke_case())


@pytest.mark.invariants
def test_stratified_rest_boussinesq():
    """A stratified fluid at rest stays at rest: buoyancy depending on ``y`` only is a pure gradient (P05-C10).

    ``T0(y) = 1 - y + 0.3 sin(pi y)`` (not steady: it diffuses) with ``u = 0`` on the Boussinesq smoke box. The
    buoyancy ``Ra Pr T(y) e_y`` is a discrete gradient on the ``face1`` unknowns and is removed by ``P``, so the
    velocity stays zero up to round-off: ``assert_roundoff(max |u|, scale = dt max |Ra Pr T| n_steps,
    n_ops = n_steps ops_per_step)``; the temperature changes by diffusion (checked nonzero, so the run is not idle).
    """
    case = BOUSSINESQ_ROW.smoke_case()
    model: Any = case.model
    y = model.grid.coordinates("cell")[..., 1]
    temp0 = 1.0 - y + 0.3 * jnp.sin(jnp.pi * y)
    s0 = (jnp.zeros_like(case.state0[0]), jnp.zeros_like(case.state0[1]), temp0.astype(case.state0[2].dtype))
    s1 = run_case(case, state0=s0)
    umax = max(float(jnp.max(jnp.abs(ud))) for ud in s1[:2])
    rapr = case.params["Ra"] * case.params["Pr"]
    assert_roundoff(
        umax,
        scale=case.dt * rapr * float(jnp.max(jnp.abs(temp0))) * case.n_steps,
        n_ops=case.n_steps * model.ops_per_step(),
        dtype="float64",
        label="stratified_rest_boussinesq",
    )
    assert float(jnp.max(jnp.abs(s1[2] - temp0))) > 0.0

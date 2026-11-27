"""Kinetic-energy budget of the registered incompressible rows (criterion P05-C04, ``-k incompressible``).

The semi-discrete MAC model ``du/dt = P(-C(u) + nu L u + f)`` with ``E = <u, u>_W / 2`` satisfies
``dE/dt = -nu mac_enstrophy(u) + <u, f>_W`` exactly on periodic grids, because the projection ``P`` is
W-orthogonal and the skew-symmetric convection form (Morinishi et al. 1998) gives ``<u, C_skew(u)>_W = 0`` for
every ``u``; the Arakawa (1966) vorticity model satisfies ``dE/dt = -nu <omega, omega>`` with
``E = <psi, omega> / 2``. The registry-generated case runs ``CATALOG["energy_budget"]`` (contract
docs/design/phase-05.md section 6.1: identity at round-off and the per-step trapezoid closure at order 2) over
``registry.select(invariant="energy_budget", equations="ins2d")``. Two operator identities are gated here as
scoped exceptions (docs/decisions/invariants.md, "Phase 05 operator properties"): skew-symmetry of the
convection term on non-solenoidal fields, and the inviscid identity ``dE/dt = 0`` on the smoke cases.
No reference-registry key is used.

References
----------
- Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). Fully conservative higher order finite
  difference schemes for incompressible flow. J. Comput. Phys. 143, 90-124. doi:10.1006/jcph.1998.5962
- Arakawa, A. (1966). Computational design for long-term numerical integration of the equations of fluid
  motion: two-dimensional incompressible flow. Part I. J. Comput. Phys. 1, 119-143.
  doi:10.1016/0021-9991(66)90015-5
- Harlow, F. H. and Welch, J. E. (1965). Numerical calculation of time-dependent viscous incompressible flow
  of fluid with free surface. Physics of Fluids 8, 2182-2189. doi:10.1063/1.1761178
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from cfdlab import registry
from cfdlab.incompressible.convection import mac_convection
from cfdlab.incompressible.mac_model import make_mac
from cfdlab.testing.invariants import CATALOG, run_case
from cfdlab.testing.tolerances import assert_roundoff, roundoff_atol

pytestmark = pytest.mark.invariants

ENTRIES = registry.select(invariant="energy_budget", equations="ins2d")
IDS = [e.metadata.key for e in ENTRIES]
SMOKE_KEYS = ("fd2d.ins.mac.projection", "fd2d.ins.vorticity.arakawa")
NEGATIVE_FACTOR = 1000.0  # the divergence form must miss skew-symmetry by this many round-off tolerances


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_energy_budget_incompressible(entry):
    """Semi-discrete energy identity and trapezoid closure of dE/dt (Morinishi et al. 1998; Arakawa 1966).

    ``CATALOG["energy_budget"](entry, entry.smoke_case())``: ``<dE/ds, F(s_k)> - sum(B.terms)`` at round-off on
    the five states ``s_k`` (scale ``B.scale + sum |terms|``, ``n_ops = ops_per_step``) and the per-step defect
    ``max_m |(E_{m+1} - E_m)/dt - (B_m + B_{m+1})/2|`` converging at order 2 in ``dt`` (contract section 9: MAC
    1.596e-4 to 5.791e-7, vorticity 2.368e-6 to 9.345e-9).
    """
    CATALOG["energy_budget"](entry, entry.smoke_case())


def test_energy_budget_rows_selected():
    """The selection holds exactly the MAC and vorticity rows (contract section 9 claims after step 21)."""
    assert set(IDS) == {"fd2d.ins.mac.projection", "fd2d.ins.vorticity.arakawa"}


def _random_faces(model, key):
    """Random normal face velocity on the model grid (not divergence-free)."""
    k0, k1 = jax.random.split(jax.random.key(key))
    shapes = [model.grid.coordinates(f"face{d}").shape[:-1] for d in range(2)]
    return (jax.random.normal(k0, shapes[0], jnp.float64), jax.random.normal(k1, shapes[1], jnp.float64))


@pytest.mark.parametrize(("n", "key"), [(16, 0), (64, 3)], ids=["16x16", "64x64"])
def test_skew_identity_incompressible(n, key):
    """Skew-symmetry of the MAC convection term: ``<u, C_skew(u)>_W = 0`` for every ``u`` (Morinishi et al. 1998).

    Random ``u`` (not solenoidal) on the periodic ``[0, 2 pi]^2`` grid: ``assert_roundoff(<u, C_skew(u)>_W,
    scale = inner_abs(u, C_skew(u)), n_ops = 2 N_faces)`` (contract: 5.1e-17 and 1.1e-15 at scales 36 and 173).
    Negative control: the divergence form on the same ``u`` is not skew-symmetric and exceeds
    ``1000 roundoff_atol`` (contract: 2.77 and 12.4).
    """
    model = make_mac(shape=(n, n))
    u = _random_faces(model, key)
    up = model.bc.pad_velocity(u, model.grid, 0.0, {})
    n_faces = sum(ud.size for ud in u)
    skew = mac_convection(up, model.grid, "skew")
    defect = float(model.projection.inner(u, skew))
    scale = float(model.projection.inner_abs(u, skew))
    assert_roundoff(defect, scale=scale, n_ops=2 * n_faces, dtype="float64", label=f"skew_identity:{n}")
    div = mac_convection(up, model.grid, "divergence")
    bad = abs(float(model.projection.inner(u, div)))
    tol = roundoff_atol(2 * n_faces, float(model.projection.inner_abs(u, div)), "float64")
    assert bad > NEGATIVE_FACTOR * tol, (bad, tol)


@pytest.mark.slow  # measured 10.3 s and 11.4 s on the loaded laptop
@pytest.mark.parametrize("key", SMOKE_KEYS)
def test_inviscid_energy_incompressible(key):
    """Inviscid energy conservation of the semi-discrete models: ``dE/dt = 0`` at ``nu = 0`` (Arakawa 1966).

    The smoke case with ``nu = 0``: every budget term vanishes and ``<dE/ds, F(s_k)>`` is at round-off on the five
    states after ``k n / 4`` steps (the identity of step 2 of the check; scale ``B.scale``,
    ``n_ops = ops_per_step``; contract: 7.9e-16 MAC, 4.3e-18 vorticity). Fully discrete RK4 drift is not asserted
    (contract section 11 item 3: no clean asymptotic order).
    """
    (entry,) = [e for e in ENTRIES if e.metadata.key == key]
    case = dataclasses.replace(entry.smoke_case(), params={"nu": 0.0})
    model, q = case.model, case.n_steps // 4
    s = case.state0
    for k in range(5):
        if k > 0:  # the smoke models are autonomous: q more steps from s_{k-1} reach s_k (one compilation)
            s = run_case(case, state0=s, n_steps=q)
        rate, terms, scale = _inviscid_terms(model, s, jnp.asarray(k * q * case.dt, jnp.float64), case.params)
        assert float(terms) == 0.0, float(terms)
        assert_roundoff(
            float(rate), scale=float(scale), n_ops=model.ops_per_step(), dtype="float64", label=f"{key}:inviscid:{k}"
        )


@eqx.filter_jit
def _inviscid_terms(model, s, t, params):
    """Return ``(<dE/ds, F(s)>, sum |B.terms|, B.scale)`` with ``F = explicit_rhs + implicit_rhs`` (jitted)."""
    f = jax.tree.map(jnp.add, model.explicit_rhs(s, t, params), model.implicit_rhs(s, t, params))
    rate = jax.jvp(model.kinetic_energy, (s,), (f,))[1]
    b = model.energy_budget(s, t, params)
    return rate, sum(jnp.abs(v) for v in b.terms.values()), b.scale

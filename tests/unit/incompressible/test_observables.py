"""Unit tests of cfdlab.incompressible.observables (contract docs/design/phase-05.md sections 2.2, 4.11, 7 and 8).

Kinetic energy ``E = <u, u>_W / 2`` and discrete enstrophy (contract section 2.2, Morinishi et al. 1998,
doi:10.1006/jcph.1998.5962) on uniform and shear flows with closed-form values, the identity with the energy
budget's dissipation term, the scheme-consistent wall Nusselt number (``sum (T_wall - T_0)/(h/2) h``) on the
conduction state and on a closed-form temperature profile (Ouertatani et al. 2008 enclosure,
doi:10.1016/j.crme.2008.02.004), the cavity centerline profile on the exact face line, the import rule of
section 7 (no ibm import) and the D4 checklist (dtype, jit, vmap, retracing, invalid configuration). Observables
are forward-only diagnostics (section 8: AD not claimed), so there is no check_grads case.
"""

import ast
import inspect
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cfdlab.incompressible.observables as obs_module
from cfdlab.incompressible.boussinesq import conduction_state, make_boussinesq
from cfdlab.incompressible.mac_model import make_mac
from cfdlab.incompressible.observables import CenterlineProfile, Enstrophy, KineticEnergy, WallNusselt
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

F64 = jnp.float64
PARAMS = {"nu": 0.1, "Ra": 1.0e4, "Pr": 0.71}


def _periodic(n=8):
    return make_mac(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0))


def _faces(m, d):
    return m.grid.coordinates(("face0", "face1")[d])


def _uniform(m, vel, dtype=F64):
    return tuple(jnp.full(_faces(m, d).shape[:-1], vel[d], dtype) for d in range(2))


def _shear(m, dtype=F64):
    """``u = sin(2 pi y)``, ``v = 0`` (solenoidal, periodic)."""
    y = _faces(m, 0)[..., 1]
    return (jnp.sin(2.0 * math.pi * y).astype(dtype), jnp.zeros(_faces(m, 1).shape[:-1], dtype))


def test_names_and_units():
    """AbstractObservable contract: every observable names itself and its units (nondimensional)."""
    names = {c.name for c in (KineticEnergy, Enstrophy, WallNusselt, CenterlineProfile)}
    assert names == {"kinetic_energy", "enstrophy", "wall_nusselt", "centerline_profile"}
    assert all(c.units == "1" for c in (KineticEnergy, Enstrophy, WallNusselt, CenterlineProfile))


def test_kinetic_energy_uniform_flow():
    """Hand value: a uniform flow ``(U, V)`` on the unit periodic square has ``E = (U^2 + V^2) |Omega| / 2``."""
    m = _periodic()
    vel = (1.5, -0.5)
    e = KineticEnergy(model=m)(_uniform(m, vel), 0.0, {})
    want = 0.5 * (vel[0] ** 2 + vel[1] ** 2)
    assert_roundoff(abs(float(e) - want), scale=want, n_ops=2 * 64, dtype=F64, label="obs_ke_uniform")


def test_kinetic_energy_reads_boussinesq_velocity():
    """Kinetic energy of a Boussinesq state reads only its velocity.

    The observables read the velocity through ``model.velocity``: the Boussinesq state ``(u, v, T)`` works and ``T``
    does not enter ``E``; on a no-slip box only the interior normal faces carry weight.
    """
    m = make_boussinesq(shape=(8, 8))
    s = conduction_state(m, PARAMS)
    u = (jnp.ones_like(s[0]), jnp.zeros_like(s[1]))
    e = KineticEnergy(model=m)((*u, s[2] + 3.0), 0.0, PARAMS)
    want = 0.5 * (7 * 8) / 64.0  # 7 x 8 interior face0 unknowns of weight 1/64
    assert_roundoff(abs(float(e) - want), scale=want, n_ops=2 * 64, dtype=F64, label="obs_ke_boussinesq")


def test_enstrophy_shear_hand_value():
    """Hand value: discrete enstrophy of a shear mode is 2 n^2 sin^2(pi h).

    Hand value: ``u = sin(2 pi y)`` has two-point differences ``2 cos(2 pi (y + h/2)) sin(pi h) / h``, so the
    discrete enstrophy is ``2 n^2 sin^2(pi h)`` (tends to the continuous ``2 pi^2``).
    """
    n = 8
    m = _periodic(n)
    z = Enstrophy(model=m)(_shear(m), 0.0, {})
    want = 2.0 * n**2 * math.sin(math.pi / n) ** 2
    assert_roundoff(abs(float(z) - want), scale=4.0 * want, n_ops=2 * n * n + 4, dtype=F64, label="obs_ens_shear")


def test_enstrophy_matches_energy_budget_dissipation():
    """Section 4.4: the MAC energy budget's dissipation term is ``-nu * enstrophy`` on a periodic grid."""
    m = _periodic()
    key = jax.random.split(jax.random.key(0), 2)
    s = tuple(jax.random.normal(k, _faces(m, d).shape[:-1], F64) for d, k in enumerate(key))
    s = m.projection(s).velocity
    z = Enstrophy(model=m)(s, 0.0, PARAMS)
    diss = m.energy_budget(s, 0.0, PARAMS).terms["dissipation"]
    scale = float(z)
    assert_roundoff(abs(float(z) + float(diss) / 0.1), scale=scale, n_ops=4 * 64, dtype=F64, label="obs_ens_budget")


@pytest.mark.parametrize("n", [8, 16])
def test_wall_nusselt_conduction_state(n):
    """Hand value: the conduction state has Nu = 1 (hot wall) and -1 (cold wall).

    Hand value: the conduction state ``T = 1 - y`` carries the unit flux, ``Nu = 1`` into the fluid at the hot wall
    and ``-1`` at the cold wall (order-2 Dirichlet closure: ``(T_wall - T_0)/(h/2) = -1`` per cell).
    """
    m = make_boussinesq(shape=(n, n))
    s = conduction_state(m, PARAMS)
    low = WallNusselt(model=m, wall="low", axis=1)(s, 0.0, PARAMS)
    high = WallNusselt(model=m, wall="high", axis=1)(s, 0.0, PARAMS)
    assert_roundoff(abs(float(low) - 1.0), scale=2.0 * n, n_ops=n + 4, dtype=F64, label=f"obs_nu_low_{n}")
    assert_roundoff(abs(float(high) + 1.0), scale=2.0 * n, n_ops=n + 4, dtype=F64, label=f"obs_nu_high_{n}")


def test_wall_nusselt_closed_form_profile():
    """Hand value: closed-form wall flux of a sine-perturbed linear profile.

    Hand value: ``T = 1 - y + 0.3 sin(pi y)`` at the cell centres gives ``Nu_low = 1 - 0.6 n sin(pi / (2 n))`` (the
    bottom cell sits at ``y = h/2``); the adiabatic side walls carry zero flux.
    """
    n = 8
    m = make_boussinesq(shape=(n, n))
    y = m.grid.coordinates("cell")[..., 1]
    s = (*conduction_state(m, PARAMS)[:2], 1.0 - y + 0.3 * jnp.sin(math.pi * y))
    got = WallNusselt(model=m, wall="low", axis=1)(s, 0.0, PARAMS)
    want = 1.0 - 0.6 * n * math.sin(math.pi / (2 * n))
    assert_roundoff(abs(float(got) - want), scale=4.0 * n, n_ops=n + 8, dtype=F64, label="obs_nu_profile")
    side = WallNusselt(model=m, wall="low", axis=0)(s, 0.0, PARAMS)
    assert_roundoff(abs(float(side)), scale=4.0 * n, n_ops=n + 8, dtype=F64, label="obs_nu_adiabatic")


@pytest.mark.parametrize("component", [0, 1])
def test_centerline_profile_on_exact_face_line(component):
    """Cavity centerlines lie on exact face lines for even n.

    Cavity centerlines (Ghia et al. 1982 layout): for even ``n`` the line ``x_c = 0.5`` is a face line of the normal
    component, and the profile is that face slice (u along x = 0.5, v along y = 0.5).
    """
    n = 8
    m = make_boussinesq(shape=(n, n))
    key = jax.random.split(jax.random.key(1), 3)
    s = tuple(jax.random.normal(k, a.shape, F64) for k, a in zip(key, conduction_state(m, PARAMS), strict=True))
    p = CenterlineProfile(model=m, component=component, axis=component, index=n // 2)
    got = p(s, 0.0, PARAMS)
    want = s[component][(slice(None),) * component + (n // 2,)]
    assert_array_roundoff(got, want, n_ops=1, dtype=F64, label=f"obs_centerline_{component}")
    pts = p.points()
    assert pts.shape == (n, 2)
    assert float(jnp.max(jnp.abs(pts[:, component] - 0.5))) == 0.0
    assert float(jnp.max(jnp.diff(pts[:, 1 - component]))) > 0.0


BAD = {
    "nusselt_axis_range": (lambda: WallNusselt(model=make_boussinesq(shape=(4, 4)), wall="low", axis=2), "axis"),
    "nusselt_periodic_axis": (
        lambda: WallNusselt(model=make_boussinesq(shape=(4, 4), periodic_x=True), wall="low", axis=0),
        "periodic",
    ),
    "profile_component": (lambda: CenterlineProfile(model=_periodic(), component=2, axis=0, index=4), "component"),
    "profile_axis": (lambda: CenterlineProfile(model=_periodic(), component=0, axis=-1, index=4), "axis"),
    "profile_index": (lambda: CenterlineProfile(model=_periodic(), component=0, axis=0, index=8), "index"),
}


@pytest.mark.parametrize("rule", list(BAD))
def test_invalid_config_raises(rule):
    """Static configuration rules: the wall axis exists and is not periodic; the profile line exists."""
    fn, match = BAD[rule]
    with pytest.raises(ValueError, match=match):
        fn()


def test_module_imports_no_ibm():
    """Contract section 7: ``incompressible.observables`` imports nothing from ``cfdlab.ibm`` (no cycle)."""
    tree = ast.parse(inspect.getsource(obs_module))
    mods = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]
    mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert mods, "the module has imports"
    assert not [m for m in mods if m.startswith("cfdlab.ibm")]


def _observables(m, mb):
    """One instance of each observable: periodic MAC model ``m`` and Boussinesq box ``mb``."""
    return {
        "ke": (KineticEnergy(model=m), m),
        "enstrophy": (Enstrophy(model=m), m),
        "nusselt": (WallNusselt(model=mb, wall="low", axis=1), mb),
        "profile": (CenterlineProfile(model=mb, component=0, axis=0, index=4), mb),
    }


def _state_for(model, seed, dtype=F64):
    shapes = [model.grid.measure(loc).shape for loc in ("face0", "face1")]
    keys = jax.random.split(jax.random.key(seed), 3)
    u = tuple(jax.random.normal(k, sh, dtype) for k, sh in zip(keys[:2], shapes, strict=True))
    if hasattr(model, "temperature_bc"):
        return (*u, (1.0 + 0.1 * jax.random.normal(keys[2], model.grid.shape)).astype(dtype))
    return u


@pytest.mark.parametrize("name", ["ke", "enstrophy", "nusselt", "profile"])
def test_dtype_jit_vmap_and_no_retracing(name):
    """D4 checklist: float32 stays float32, jit equals eager, vmap equals the loop, repeated jit calls trace once."""
    obs, model = _observables(_periodic(), make_boussinesq(shape=(8, 8)))[name]
    s = _state_for(model, 0)
    eager = obs(s, 0.0, PARAMS)
    jitted = eqx.filter_jit(obs)(s, 0.0, PARAMS)
    assert_array_roundoff(jitted, eager, n_ops=4 * 64, dtype=F64, label=f"obs_jit_{name}")
    assert obs(_state_for(model, 0, jnp.float32), 0.0, PARAMS).dtype == jnp.float32
    batch = jax.tree.map(lambda a, b: jnp.stack([a, b]), s, _state_for(model, 1))
    out = jax.vmap(lambda x: obs(x, 0.0, PARAMS))(batch)
    for k in range(2):
        ref = obs(jax.tree.map(lambda a, k=k: a[k], batch), 0.0, PARAMS)
        assert_array_roundoff(out[k], ref, n_ops=4 * 64, dtype=F64, label=f"obs_vmap_{name}")

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def call(x):
        return obs(x, 0.0, PARAMS)

    for seed in range(3):
        call(_state_for(model, seed))
    assert np.all(np.isfinite(np.asarray(call(s))))

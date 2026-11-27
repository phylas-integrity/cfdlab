"""Unit tests of `FiniteVolume1D`, contract docs/design/phase-03.md section 6.1 and amendment 7.

Conservative finite-volume update du_i/dt = -(F_{i+1/2} - F_{i-1/2})/h (LeVeque 2002, chapter 4), with the
primitive-variable reconstruction of Euler (docs/decisions/fv.md (i)).
"""

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import Dirichlet, Extrapolate, GhostBC, Periodic
from cfdlab.bc.weak import PenaltyDirichlet
from cfdlab.fv.laws import Burgers, Euler1D, LinearAdvection
from cfdlab.fv.reconstruction.constant import PiecewiseConstant
from cfdlab.fv.reconstruction.eno import ENO
from cfdlab.fv.reconstruction.limiters import MC, Minmod, Superbee, VanLeer
from cfdlab.fv.reconstruction.linear import UpwindLinear
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.reconstruction.weno import WENO5JS, WENO5Z
from cfdlab.fv.riemann.fluxes import HLLC, Rusanov
from cfdlab.fv.semidiscrete import OPS_PER_FACE, FiniteVolume1D
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

RECONS = {
    "pc": PiecewiseConstant(),
    "muscl_minmod": MUSCL(Minmod()),
    "muscl_vanleer": MUSCL(VanLeer()),
    "muscl_superbee": MUSCL(Superbee()),
    "muscl_mc": MUSCL(MC()),
    "eno2": ENO(2),
    "eno3": ENO(3),
    "linear1": UpwindLinear(1),
    "linear3": UpwindLinear(3),
    "linear5": UpwindLinear(5),
    "weno5js": WENO5JS(1e-6),
    "weno5z": WENO5Z(1e-40, 1),
}
GAMMA = 1.4
PERIODIC = GhostBC(rules=((Periodic(), Periodic()),), order=2)
EXTRAP = GhostBC(rules=((Extrapolate(), Extrapolate()),), order=2)


def _grid(n, halo, length=1.0):
    return UniformGrid(shape=(n,), lower=(0.0,), upper=(length,), halo=halo)


def _scheme(law, recon, flux=None, bc=PERIODIC, n=16, variables: Literal["conservative", "primitive"] = "conservative"):
    return FiniteVolume1D(
        law=law,
        reconstruction=recon,
        flux=Rusanov() if flux is None else flux,
        grid=_grid(n, recon.halo),
        bc=bc,
        variables=variables,
    )


def _euler_state(n, seed, dtype="float64"):
    """Random admissible Euler cell averages (rho, m, E) built from rho, p in [0.5, 1.5], v in [-0.5, 0.5]."""
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.5, 1.5, n)
    v = rng.uniform(-0.5, 0.5, n)
    p = rng.uniform(0.5, 1.5, n)
    e = p / (GAMMA - 1.0) + 0.5 * rho * v**2
    return np.stack([rho, rho * v, e], axis=-1).astype(dtype)


def _np_euler_flux(u):
    rho, m, e = u[:, 0], u[:, 1], u[:, 2]
    v = m / rho
    p = (GAMMA - 1.0) * (e - 0.5 * m * v)
    return np.stack([m, m * v + p, (e + p) * v], axis=-1), np.abs(v) + np.sqrt(GAMMA * p / rho)


def _np_reference(law_name, recon, u, h):
    """NumPy update: periodic pad, primitive map (Euler), reconstruction, Rusanov per face, flux difference."""
    g = recon.halo
    w = np.concatenate([u[-g:], u, u[:g]], axis=0)
    if law_name == "euler":
        rho, m, e = w[:, 0], w[:, 1], w[:, 2]
        v = m / rho
        w = np.stack([rho, v, (GAMMA - 1.0) * (e - 0.5 * rho * v**2)], axis=-1)
    wm, wp = (np.asarray(a) for a in recon(jnp.asarray(w)))
    if law_name == "euler":
        wm, wp = (
            np.stack([a[:, 0], a[:, 0] * a[:, 1], a[:, 2] / (GAMMA - 1.0) + 0.5 * a[:, 0] * a[:, 1] ** 2], axis=-1)
            for a in (wm, wp)
        )
        (fl, sl), (fr, sr) = _np_euler_flux(wm), _np_euler_flux(wp)
    else:
        fl, fr, sl, sr = 0.5 * wm[:, 0] ** 2, 0.5 * wp[:, 0] ** 2, np.abs(wm[:, 0]), np.abs(wp[:, 0])
        fl, fr = fl[:, None], fr[:, None]
    s = np.maximum(sl, sr)[:, None]
    f = 0.5 * (fl + fr) - 0.5 * s * (wp - wm)
    return -(f[1:] - f[:-1]) / h, f


@pytest.mark.parametrize("law_name", ["burgers", "euler"])
@pytest.mark.parametrize("name", list(RECONS))
def test_rhs_matches_numpy_reference(name, law_name):
    """Conservative FV update equals an independent NumPy update (scale 2 max|F|/h, n_ops OPS_PER_FACE)."""
    recon = RECONS[name]
    n = 16
    if law_name == "euler":
        law, variables, u = Euler1D(GAMMA), "primitive", _euler_state(n, seed=3)
    else:
        law, variables = Burgers(), "conservative"
        u = np.random.default_rng(4).normal(size=(n, 1))
    scheme = _scheme(law, recon, n=n, variables=variables)
    h = scheme.grid.spacing[0]
    ref, f = _np_reference(law_name, recon, u, h)
    out = np.asarray(scheme.rhs(jnp.asarray(u), 0.0, None))
    assert out.shape == u.shape
    scale = 2.0 * float(np.max(np.abs(f))) / h
    err = float(np.max(np.abs(out - ref)))
    assert_roundoff(err, scale=scale, n_ops=OPS_PER_FACE, dtype="float64", label=f"fv rhs {law_name} {name}")


def test_upwind_hand_value():
    """First-order upwind for u_t + u_x = 0: Rusanov with a = 1 gives F = u_L, rhs_i = -(u_i - u_{i-1})/h."""
    scheme = _scheme(LinearAdvection(1.0), PiecewiseConstant(), n=4)
    out = scheme.rhs(jnp.array([[1.0], [2.0], [4.0], [8.0]]), 0.0, None)
    assert_array_roundoff(out, np.array([[28.0], [-4.0], [-8.0], [-16.0]]), n_ops=4, dtype="float64", label="upwind")


@pytest.mark.parametrize("name", list(RECONS))
def test_free_stream_preserved_with_extrapolate(name):
    """Consistency F(u, u) = f(u): a uniform Euler state with transmissive ghosts has zero rhs (scale |f|/h)."""
    n = 12
    scheme = _scheme(Euler1D(GAMMA), RECONS[name], flux=HLLC(), bc=EXTRAP, n=n, variables="primitive")
    u = jnp.tile(jnp.array([[1.2, 0.36, 2.554]]), (n, 1))
    out = scheme.rhs(u, 0.0, None)
    scale = 2.0 * float(jnp.max(jnp.abs(Euler1D(GAMMA).flux(u)))) / scheme.grid.spacing[0]
    assert_roundoff(float(jnp.max(jnp.abs(out))), scale=scale, n_ops=OPS_PER_FACE, dtype="float64", label=name)


@pytest.mark.parametrize("bc_name", ["periodic", "extrapolate"])
def test_telescoping_conservation(bc_name):
    """Discrete conservation: h sum_i rhs_i = -(F_{n-1/2} - F_{-1/2}) (zero for periodic); scale 2 max|F|."""
    n = 16
    bc = PERIODIC if bc_name == "periodic" else EXTRAP
    scheme = _scheme(Euler1D(GAMMA), WENO5Z(1e-40, 1), flux=HLLC(), bc=bc, n=n, variables="primitive")
    u = jnp.asarray(_euler_state(n, seed=5))
    f = scheme.face_fluxes(u, 0.0, None)
    assert f.shape == (n + 1, 3)
    total = scheme.grid.spacing[0] * jnp.sum(scheme.rhs(u, 0.0, None), axis=0)
    err = float(jnp.max(jnp.abs(total + (f[-1] - f[0]))))
    if bc_name == "periodic":
        assert_array_roundoff(f[-1], f[0], n_ops=OPS_PER_FACE, dtype="float64", label="periodic wrap flux")
    assert_roundoff(err, scale=2.0 * float(jnp.max(jnp.abs(f))), n_ops=n + 2, dtype="float64", label=bc_name)


def test_pc_primitive_equals_conservative():
    """Piecewise constant commutes with the primitive map: both variable choices give the same rhs (n_ops 100)."""
    n = 16
    u = jnp.asarray(_euler_state(n, seed=6))
    a = _scheme(Euler1D(GAMMA), PiecewiseConstant(), n=n, variables="primitive").rhs(u, 0.0, None)
    b = _scheme(Euler1D(GAMMA), PiecewiseConstant(), n=n, variables="conservative").rhs(u, 0.0, None)
    assert_array_roundoff(a, b, n_ops=OPS_PER_FACE, dtype="float64", label="pc primitive vs conservative")


def test_max_wave_speed_hand_value():
    """Euler spectral radius max_i (|v_i| + c_i), c = sqrt(gamma p/rho): states (1, 0.5, 1), (1, -1, 1)."""
    scheme = _scheme(Euler1D(GAMMA), PiecewiseConstant(), n=2, variables="primitive")
    u = jnp.array([[1.0, 0.5, 2.625], [1.0, -1.0, 3.0]])
    s = scheme.max_wave_speed(u)
    assert s.shape == ()
    expected = 1.0 + float(np.sqrt(GAMMA))
    assert_roundoff(float(s) - expected, scale=expected, n_ops=10, dtype="float64", label="max wave speed")


def test_totals_and_ops_per_step():
    """Totals h sum_i u_i (midpoint quadrature of cell averages); ops 3 (n + 1) ncomp OPS_PER_FACE."""
    scheme = _scheme(LinearAdvection(1.0), PiecewiseConstant(), n=4)
    tot = scheme.totals(jnp.array([[1.0], [2.0], [4.0], [8.0]]))
    assert tot.shape == (1,)
    assert_roundoff(float(tot[0]) - 3.75, scale=3.75, n_ops=4, dtype="float64", label="totals")
    assert scheme.ops_per_step() == 3 * 5 * 1 * OPS_PER_FACE
    euler = _scheme(Euler1D(GAMMA), PiecewiseConstant(), n=64, variables="primitive")
    assert euler.ops_per_step() == 58500


def _weak():
    return PenaltyDirichlet(value=lambda x, t, p: jnp.zeros_like(x), tau=1.0)


INVALID = {
    "grid_ndim": lambda: FiniteVolume1D(
        Burgers(),
        PiecewiseConstant(),
        Rusanov(),
        UniformGrid((4, 4), (0.0, 0.0), (1.0, 1.0), 1),
        PERIODIC,
        "conservative",
    ),
    "halo_mismatch": lambda: FiniteVolume1D(
        Burgers(), PiecewiseConstant(), Rusanov(), _grid(8, 2), PERIODIC, "conservative"
    ),
    "bc_not_ghost": lambda: FiniteVolume1D(
        Burgers(), PiecewiseConstant(), Rusanov(), _grid(8, 1), _weak(), "conservative"
    ),
    "side_rule": lambda: FiniteVolume1D(
        Burgers(),
        PiecewiseConstant(),
        Rusanov(),
        _grid(8, 1),
        GhostBC(rules=((Dirichlet(lambda x, t, p: jnp.zeros_like(x)), Extrapolate()),), order=2),
        "conservative",
    ),
    "primitive_scalar": lambda: FiniteVolume1D(
        Burgers(), PiecewiseConstant(), Rusanov(), _grid(8, 1), PERIODIC, "primitive"
    ),
}


MATCH = {
    "grid_ndim": "1D grid",
    "halo_mismatch": "grid.halo",
    "bc_not_ghost": "GhostBC",
    "side_rule": "Periodic or Extrapolate",
    "primitive_scalar": "system law",
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Static configuration rules of contract section 2.3 for FiniteVolume1D raise ValueError."""
    with pytest.raises(ValueError, match=MATCH[rule]):
        INVALID[rule]()


def test_jit_eager_and_float32():
    """Eager equals jit (n_ops 100); float32 cell averages give a float32 rhs (dtype-generic update)."""
    n = 16
    scheme = _scheme(Euler1D(GAMMA), WENO5Z(1e-40, 1), flux=HLLC(), n=n, variables="primitive")
    for dtype in ("float64", "float32"):
        u = jnp.asarray(_euler_state(n, seed=7, dtype=dtype))
        eager = scheme.rhs(u, 0.0, None)
        jitted = eqx.filter_jit(scheme.rhs)(u, 0.0, None)
        assert eager.dtype == jitted.dtype == u.dtype
        assert scheme.face_fluxes(u, 0.0, None).dtype == u.dtype
        assert scheme.max_wave_speed(u).dtype == u.dtype
        assert scheme.totals(u).dtype == u.dtype
        assert_array_roundoff(jitted, eager, n_ops=OPS_PER_FACE, dtype=dtype, label=f"jit vs eager {dtype}")


def test_vmap_over_batch():
    """Batch contract: vmap of rhs over three states equals the per-state rhs (n_ops 100)."""
    n = 16
    scheme = _scheme(Euler1D(GAMMA), MUSCL(VanLeer()), n=n, variables="primitive")
    batch = jnp.stack([jnp.asarray(_euler_state(n, seed=s)) for s in range(3)])
    out = jax.vmap(lambda u: scheme.rhs(u, 0.0, None))(batch)
    assert out.shape == (3, n, 3)
    for b in range(3):
        assert_array_roundoff(
            out[b], scheme.rhs(batch[b], 0.0, None), n_ops=OPS_PER_FACE, dtype="float64", label="vmap"
        )


def test_check_grads_rhs():
    """Differentiability: jvp and vjp of rhs agree with finite differences (check_grads, order 1, float64)."""
    n = 8
    scheme = _scheme(Euler1D(GAMMA), WENO5JS(1e-6), flux=HLLC(), n=n, variables="primitive")
    u = jnp.asarray(_euler_state(n, seed=8))
    check_grads(lambda v: scheme.rhs(jnp.asarray(v), 0.0, None), (u,), order=1, modes=("fwd", "rev"))


def test_no_retracing():
    """Static configuration: repeated jit calls with the same shapes trace once."""
    n = 16
    scheme = _scheme(Burgers(), WENO5JS(1e-6), n=n)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s, u):
        return s.rhs(u, 0.0, None)

    for seed in range(3):
        run(scheme, jnp.asarray(np.random.default_rng(seed).normal(size=(n, 1))))

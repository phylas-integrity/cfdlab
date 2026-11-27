"""cfdlab.verification.exact.incompressible: exact incompressible Navier-Stokes solutions (contract 6.2).

Each solution is checked against the PDE symbolically in SymPy (momentum and continuity residuals simplify to
zero), then the JAX implementation is compared with the independently written SymPy expression at sample points.
Taylor and Green (1937), doi:10.1098/rspa.1937.0036; Kovasznay (1948), doi:10.1017/S0305004100023999; plane
Poiseuille and Couette flow; Stokes' first problem (Stokes 1851, no DOI).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
import pytest
import sympy as sp
from jax.test_util import check_grads

from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.testing.tolerances import assert_array_roundoff
from cfdlab.verification.exact.incompressible import (
    couette,
    kovasznay,
    on_faces,
    poiseuille,
    stokes_first_problem,
    taylor_green,
)

pytestmark = pytest.mark.unit

X, Y, T = sp.symbols("x y t", real=True)
NU, RE, G, U = sp.symbols("nu Re G U", positive=True)

PARAMS = {
    "taylor_green": {"nu": 0.1},
    "kovasznay": {"Re": 40.0},
    "poiseuille": {"nu": 0.1, "force": (1.0, 0.0)},
    "couette": {"U": 1.0},
    "stokes_first_problem": {"nu": 0.01, "U": 1.0},
}
FNS = {
    "taylor_green": taylor_green,
    "kovasznay": kovasznay,
    "poiseuille": poiseuille,
    "couette": couette,
    "stokes_first_problem": stokes_first_problem,
}
NAMES = list(FNS)
SUBS = {
    "taylor_green": {NU: sp.Rational(1, 10)},
    "kovasznay": {RE: 40},
    "poiseuille": {NU: sp.Rational(1, 10), G: 1},
    "couette": {U: 1},
    "stokes_first_problem": {NU: sp.Rational(1, 100), U: 1},
}
# number of elementary operations in the longest chain of each formula (exp, trig, products): round-off budget
N_OPS = 16


def _sympy_solution(name):
    """Independent SymPy transcription of (u, v, p, nu, force) for each solution."""
    if name == "taylor_green":
        d = sp.exp(-2 * NU * T)
        return (
            sp.sin(X) * sp.cos(Y) * d,
            -sp.cos(X) * sp.sin(Y) * d,
            (sp.cos(2 * X) + sp.cos(2 * Y)) / 4 * d**2,
            NU,
            (0, 0),
        )
    if name == "kovasznay":
        lam = RE / 2 - sp.sqrt(RE**2 / 4 + 4 * sp.pi**2)
        e = sp.exp(lam * X)
        return (
            1 - e * sp.cos(2 * sp.pi * Y),
            lam / (2 * sp.pi) * e * sp.sin(2 * sp.pi * Y),
            (1 - e**2) / 2,
            1 / RE,
            (0, 0),
        )
    if name == "poiseuille":
        return G * Y * (1 - Y) / (2 * NU), sp.Integer(0), sp.Integer(0), NU, (G, 0)
    if name == "couette":
        return U * Y, sp.Integer(0), sp.Integer(0), sp.Integer(1), (0, 0)
    u = U * sp.erfc(Y / (2 * sp.sqrt(NU * T)))
    return u, sp.Integer(0), sp.Integer(0), NU, (0, 0)


def _points(name):
    rng = np.random.default_rng(20261119)
    lo, hi = {"kovasznay": (-0.5, 1.0), "stokes_first_problem": (0.0, 1.0)}.get(name, (0.0, 1.0))
    x = rng.uniform(lo, hi, size=(5, 4))
    y = rng.uniform(0.0, 1.0, size=(5, 4))
    return jnp.asarray(x), jnp.asarray(y)


@pytest.mark.parametrize("name", NAMES)
def test_satisfies_navier_stokes_sympy(name):
    """Exact solution of u_t + (u.grad)u = -grad p + nu Lap u + f with div u = 0 (SymPy simplification to zero)."""
    u, v, p, nu, (fx, fy) = _sympy_solution(name)
    cont = sp.diff(u, X) + sp.diff(v, Y)
    mx = (
        sp.diff(u, T)
        + u * sp.diff(u, X)
        + v * sp.diff(u, Y)
        + sp.diff(p, X)
        - nu * (sp.diff(u, X, 2) + sp.diff(u, Y, 2))
        - fx
    )
    my = (
        sp.diff(v, T)
        + u * sp.diff(v, X)
        + v * sp.diff(v, Y)
        + sp.diff(p, Y)
        - nu * (sp.diff(v, X, 2) + sp.diff(v, Y, 2))
        - fy
    )
    for label, r in (("continuity", cont), ("x-momentum", mx), ("y-momentum", my)):
        assert sp.simplify(r) == 0, f"{name} {label} residual {sp.simplify(r)}"


@pytest.mark.parametrize("name", NAMES)
def test_matches_sympy_expression(name):
    """The JAX formulas equal the independently transcribed SymPy expressions at sample points (round-off)."""
    x, y = _points(name)
    t = 0.7
    got = FNS[name](x, y, t, PARAMS[name])
    exprs = _sympy_solution(name)[:3]
    for comp, (g, e) in enumerate(zip(got, exprs, strict=True)):
        f = sp.lambdify((X, Y, T), e.subs(SUBS[name]), modules=[{"erfc": jsp.erfc}, jnp])
        ref = jnp.broadcast_to(jnp.asarray(f(x, y, t), dtype=jnp.float64), x.shape)
        assert g.shape == x.shape
        assert_array_roundoff(g, ref, n_ops=N_OPS, dtype="float64", label=f"exact:{name}:{comp}")


def test_hand_values():
    """Hand values: TG u(pi/2, 0, 0) = 1; Poiseuille centreline G/(8 nu); Couette U/2; Kovasznay 0 at the origin."""
    one = jnp.array([1.0])
    u, v, p = taylor_green(one * jnp.pi / 2, 0.0 * one, 0.0, {"nu": 0.1})
    assert_array_roundoff(jnp.stack([u, v, p]), jnp.array([[1.0], [0.0], [0.0]]), n_ops=4, dtype="float64", label="tg")
    u = poiseuille(0.0 * one, 0.5 * one, 0.0, {"nu": 0.1, "force": (1.0, 0.0)})[0]
    assert_array_roundoff(u, [1.25], n_ops=4, dtype="float64", label="poiseuille")
    u = couette(0.0 * one, 0.5 * one, 0.0, {"U": 2.0})[0]
    assert_array_roundoff(u, [1.0], n_ops=2, dtype="float64", label="couette")
    uvp = kovasznay(0.0 * one, 0.0 * one, 0.0, {"Re": 40.0})
    assert_array_roundoff(jnp.stack(uvp), jnp.zeros((3, 1)), n_ops=4, dtype="float64", label="kovasznay")
    u = stokes_first_problem(0.0 * one, 0.0 * one, 0.25, {"nu": 0.01, "U": 3.0})[0]
    assert_array_roundoff(u, [3.0], n_ops=4, dtype="float64", label="stokes_wall")


def test_on_faces_samples_mac_points():
    """on_faces evaluates u at face0 and v at face1 (Harlow-Welch MAC layout), with the grid's point shapes."""
    g = StaggeredGrid(shape=(8, 6), lower=(0.0, 0.0), upper=(2 * np.pi, 2 * np.pi), periodic=(True, True), halo=1)
    u, v = on_faces(taylor_green, g, 0.3, {"nu": 0.1})
    assert u.shape == (8, 6)
    assert v.shape == (8, 6)
    x0, x1 = g.coordinates("face0"), g.coordinates("face1")
    eu = taylor_green(x0[..., 0], x0[..., 1], 0.3, {"nu": 0.1})[0]
    ev = taylor_green(x1[..., 0], x1[..., 1], 0.3, {"nu": 0.1})[1]
    assert_array_roundoff(u, eu, n_ops=1, dtype="float64", label="on_faces:u")
    assert_array_roundoff(v, ev, n_ops=1, dtype="float64", label="on_faces:v")
    gw = StaggeredGrid(shape=(4, 3), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, False), halo=1)
    assert [a.shape for a in on_faces(couette, gw, 0.0, {"U": 1.0})] == [(4, 3), (4, 4)]


@pytest.mark.parametrize("ndim", [1, 3])
def test_invalid_config_raises(ndim):
    """on_faces is 2D only: a 1D or 3D grid raises ValueError."""
    g = StaggeredGrid(shape=(4,) * ndim, lower=(0.0,) * ndim, upper=(1.0,) * ndim, periodic=(True,) * ndim, halo=1)
    with pytest.raises(ValueError, match="2D"):
        on_faces(couette, g, 0.0, {"U": 1.0})


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_jit_vmap(name, dtype):
    """float32 stays float32 and float64 stays float64; jit equals eager; vmap over a batch of points."""
    x, y = (a.astype(dtype) for a in _points(name))
    fn, prm = FNS[name], PARAMS[name]
    eager = fn(x, y, 0.7, prm)
    assert all(a.dtype == dtype for a in eager)
    jitted = eqx.filter_jit(fn)(x, y, 0.7, prm)
    for e, j in zip(eager, jitted, strict=True):
        assert_array_roundoff(j, e, n_ops=N_OPS, dtype=dtype, label=f"jit:{name}")
    vm = jax.vmap(lambda a, b: fn(a, b, 0.7, prm))(x, y)
    for e, w in zip(eager, vm, strict=True):
        assert_array_roundoff(w, e, n_ops=N_OPS, dtype=dtype, label=f"vmap:{name}")


@pytest.mark.parametrize("name", NAMES)
def test_check_grads(name):
    """The formulas are smooth: check_grads (fwd and rev, order 2) in the coordinates and in time."""
    x, y = _points(name)
    fn, prm = FNS[name], PARAMS[name]
    check_grads(
        lambda a, b, t: fn(jnp.asarray(a), jnp.asarray(b), jnp.asarray(t), prm),
        (x, y, jnp.asarray(0.7)),
        order=2,
        modes=["fwd", "rev"],
    )


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(a, b):
        return kovasznay(a, b, 0.0, {"Re": 40.0})

    x, y = _points("kovasznay")
    f(x, y)
    f(y, x)

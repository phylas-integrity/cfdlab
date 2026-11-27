"""Unit tests of the Phase 04 problem data (contract docs/design/phase-04.md sections 9.3 and 12).

Laws checked, each derived here with SymPy: the isentropic vortex is a steady solution of the Euler equations in its
co-moving frame (radial balance ``dp/dr = rho v_theta^2/r``) and isentropic (Shu 1998 doi:10.1007/BFb0096355; Yee,
Sandham and Djomehri 1999 doi:10.1006/jcph.1998.6177); the acoustic plane wave satisfies the linearized Euler
equations (Tam and Webb 1993 doi:10.1006/jcph.1993.1142); the Couette temperature solves ``(k T' + mu u u')' = 0``
with the wall values (Schlichting and Gersten 2017 doi:10.1007/978-3-662-52919-5, chapter 3); the normal-shock state
satisfies the three Rankine-Hugoniot relations (Toro 2009 doi:10.1007/b79761, chapter 3), used by the double Mach
reflection (Woodward and Colella 1984 doi:10.1016/0021-9991(84)90142-6). No reference key is used.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from hypothesis import given
from hypothesis import strategies as st

import cfdlab.compressible.problems as P
from cfdlab.compressible.eos import IdealGas, conserved_to_primitive
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_convergence_order,
    assert_roundoff,
)

pytestmark = pytest.mark.unit

GAMMA = 1.4
EOS = IdealGas(GAMMA, 1.0)
VORTEX = {"beta": 5.0, "center": (5.0, 5.0), "velocity": (1.0, 1.0), "period": (10.0, 10.0)}


def _vortex_sympy():
    """SymPy vortex in its co-moving frame: (r, T, rho, p, v_theta) with the contract formulas (section 12)."""
    r, beta, gm1 = sp.symbols("r beta gamma_minus_1", positive=True)
    g = 1 + gm1  # gamma > 1 as an assumption SymPy can use
    temp = 1 - (g - 1) * beta**2 / (8 * g * sp.pi**2) * sp.exp(1 - r**2)
    rho = temp ** (1 / (g - 1))
    p = rho**g
    v_theta = beta / (2 * sp.pi) * sp.exp((1 - r**2) / 2) * r  # |(-dy, dx)| = r
    return r, beta, g, temp, rho, p, v_theta


def test_vortex_sympy_radial_balance_and_isentropic():
    """Vortex sympy radial balance and isentropic.

    Co-moving frame: steady Euler reduces to ``dp/dr = rho v_theta^2/r`` (zero radial velocity, divergence-free
    swirl); ``p/rho^gamma = 1`` (isentropic). Both hold identically in ``r``, ``beta`` and ``gamma``.
    """
    r, _, g, temp, _, _, v_theta = _vortex_sympy()
    # chain rule through a positive symbol for T (SymPy cannot cancel T^(1/(gamma - 1)) on an unsigned base)
    ts = sp.Symbol("T", positive=True)
    rho_t = ts ** (1 / (g - 1))
    p_t = rho_t**g
    residual = sp.diff(p_t, ts) * sp.diff(temp, r) - rho_t * v_theta**2 / r
    assert sp.simplify(sp.powsimp(sp.expand(residual / rho_t), force=True)) == 0
    assert sp.simplify(p_t / rho_t**g - 1) == 0
    assert sp.simplify(sp.powsimp(p_t / rho_t, force=True) - ts) == 0


def test_vortex_matches_sympy_points():
    """``isentropic_vortex`` at t = 0 equals the SymPy formulas at scattered points (round-off, ``n_ops = 30``)."""
    r, beta, g, _, rho, p, v_theta = _vortex_sympy()
    gm1 = g - 1  # the positive symbol gamma - 1
    f_rho = sp.lambdify((r, beta, gm1), rho, "numpy")
    f_p = sp.lambdify((r, beta, gm1), p, "numpy")
    f_vt = sp.lambdify((r, beta, gm1), v_theta, "numpy")
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 10.0, (64, 2))
    w = np.asarray(P.isentropic_vortex(EOS, jnp.asarray(x), 0.0, **VORTEX))
    d = x - 5.0
    rr = np.hypot(d[:, 0], d[:, 1])
    vt = f_vt(rr, 5.0, GAMMA - 1.0)
    u = 1.0 - vt * d[:, 1] / rr
    v = 1.0 + vt * d[:, 0] / rr
    want = np.stack([f_rho(rr, 5.0, GAMMA - 1.0), u, v, f_p(rr, 5.0, GAMMA - 1.0)], -1)
    assert w.shape == (64, 4)
    for c, name in enumerate(("rho", "u", "v", "p")):
        assert_roundoff(
            float(np.max(np.abs(w[:, c] - want[:, c]))),
            scale=float(np.max(np.abs(want[:, c]))) + 1.0,
            n_ops=30,
            dtype="float64",
            label=f"vortex {name}",
        )


def test_vortex_hand_value_centre():
    """Centre at t = 0: ``T = 1 - 0.4 x 25 e/(8 x 1.4 pi^2)``, ``rho = T^2.5``, ``p = T^3.5``, velocity (1, 1)."""
    t0 = 1.0 - 0.4 * 25.0 * math.e / (8.0 * 1.4 * math.pi**2)
    w = np.asarray(P.isentropic_vortex(EOS, jnp.array([5.0, 5.0]), 0.0, **VORTEX))
    want = np.array([t0**2.5, 1.0, 1.0, t0**3.5])
    assert_array_roundoff(w, want, n_ops=30, dtype="float64", label="vortex centre")


def test_vortex_translates_with_minimum_image():
    """Exact translation: ``w(x, t) = w(x - t U, 0)`` with the minimum-image distance on the periodic square."""
    rng = np.random.default_rng(2)
    x = jnp.asarray(rng.uniform(0.0, 10.0, (50, 2)))
    a = P.isentropic_vortex(EOS, x, 2.0, **VORTEX)
    b = P.isentropic_vortex(EOS, jnp.mod(x - 2.0, 10.0), 0.0, **VORTEX)
    c = P.isentropic_vortex(EOS, x + jnp.array([10.0, -10.0]), 2.0, **VORTEX)
    assert_array_roundoff(a, b, n_ops=40, dtype="float64", label="vortex translation")
    assert_array_roundoff(c, a, n_ops=40, dtype="float64", label="vortex periodic image")


def _square(n, halo=2):
    return UniformGrid((n, n), (0.0, 0.0), (10.0, 10.0), halo)


def _centres(grid):
    """Node-midpoint cell centres of a tensor grid, shape ``(*n, ndim)``."""
    nodes = np.asarray(grid.coordinates("node"))
    axes = []
    for d in range(grid.ndim):
        idx = tuple(slice(None) if k == d else 0 for k in range(grid.ndim))
        x = nodes[idx][..., d]
        axes.append(0.5 * (x[1:] + x[:-1]))
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1)


def _cons(w):
    w = np.asarray(w, np.float64)
    rho, v, p = w[..., :1], w[..., 1:-1], w[..., -1:]
    return np.concatenate([rho, rho * v, p / (GAMMA - 1.0) + 0.5 * rho * np.sum(v * v, -1, keepdims=True)], -1)


def test_vortex_cell_averages_midpoint_rule():
    """Vortex cell averages midpoint rule.

    ``n_gauss = 1`` is the midpoint rule: the averages equal the conserved point values at the cell centres
    (uniform and stretched grids).
    """
    grids = [_square(12), StretchedGrid((12, 10), (0.0, 0.0), (10.0, 10.0), ("tanh", "sinh"), (1.5, 1.5), 2)]
    for grid in grids:
        avg = np.asarray(P.vortex_cell_averages(EOS, grid, 0.7, n_gauss=1))
        xc = _centres(grid)
        want = _cons(P.isentropic_vortex(EOS, jnp.asarray(xc), 0.7, **VORTEX))
        assert avg.shape == (*grid.shape, 4)
        assert_array_roundoff(avg, want, n_ops=40, dtype="float64", label=f"midpoint {type(grid).__name__}")


def test_vortex_cell_averages_second_order_against_centre_values():
    """Vortex cell averages second order against centre values.

    Gauss-Legendre cell average minus centre value is ``(h^2/24) Laplacian u + O(h^4)``: order 2 in the max norm
    (levels 16, 32, 64, 128; ``reference_abs = 1``; floor ``1000 gamma(16)``).
    """
    hs, errs = [], []
    for n in (16, 32, 64, 128):
        grid = _square(n)
        avg = np.asarray(P.vortex_cell_averages(EOS, grid, 0.0, n_gauss=4))
        want = _cons(P.isentropic_vortex(EOS, jnp.asarray(_centres(grid)), 0.0, **VORTEX))
        hs.append(10.0 / n)
        errs.append(float(np.max(np.abs(avg[..., 0] - want[..., 0]))))
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0, label="vortex average", n_ops_hint=16)


def test_vortex_cell_averages_3d_uniform_along_x2():
    """Vortex cell averages 3d uniform along x2.

    3D grid ``(N, N, 4)``: the vortex lies in the ``(x_0, x_1)`` plane; averages are uniform along ``x_2``
    bitwise, ``m_3 = 0``, and the in-plane components equal the 2D averages.
    """
    g3 = UniformGrid((8, 8, 4), (0.0, 0.0, 0.0), (10.0, 10.0, 2.5), 2)
    a3 = np.asarray(P.vortex_cell_averages(EOS, g3, 0.3, n_gauss=3))
    a2 = np.asarray(P.vortex_cell_averages(EOS, _square(8), 0.3, n_gauss=3))
    assert a3.shape == (8, 8, 4, 5)
    np.testing.assert_array_equal(a3, np.broadcast_to(a3[:, :, :1], a3.shape))
    np.testing.assert_array_equal(a3[..., 3], 0.0)
    assert_array_roundoff(a3[:, :, 0][..., [0, 1, 2, 4]], a2, n_ops=40, dtype="float64", label="3D vs 2D")


def _acoustic_sympy():
    """SymPy plane wave ``p' = eps sin(2 pi (k . x - |k| c0 t))``, ``rho' = p'/c0^2``, ``v' = p'/(rho0 c0) k/|k|``."""
    x, y, t = sp.symbols("x y t", real=True)
    k1, k2, eps, rho0, c0 = sp.symbols("k1 k2 epsilon rho0 c0", positive=True)
    kn = sp.sqrt(k1**2 + k2**2)
    pp = eps * sp.sin(2 * sp.pi * (k1 * x + k2 * y - kn * c0 * t))
    return (x, y, t), (k1, k2, eps, rho0, c0), pp, pp / c0**2, (pp / (rho0 * c0) * k1 / kn, pp / (rho0 * c0) * k2 / kn)


def test_acoustic_sympy_linearized_euler():
    """Acoustic sympy linearized euler.

    Linearized Euler about ``(rho0, 0, p0 = rho0 c0^2/gamma)``: ``rho'_t + rho0 div v' = 0``,
    ``v'_t + grad p'/rho0 = 0``, ``p'_t + rho0 c0^2 div v' = 0`` hold identically for the right-going wave.
    """
    (x, y, t), (_, _, _, rho0, c0), pp, rp, (u, v) = _acoustic_sympy()
    div = sp.diff(u, x) + sp.diff(v, y)
    assert sp.simplify(sp.diff(rp, t) + rho0 * div) == 0
    assert sp.simplify(sp.diff(u, t) + sp.diff(pp, x) / rho0) == 0
    assert sp.simplify(sp.diff(v, t) + sp.diff(pp, y) / rho0) == 0
    assert sp.simplify(sp.diff(pp, t) + rho0 * c0**2 * div) == 0


@pytest.mark.parametrize("k", [(1.0, 0.0), (1.0, 1.0), (2.0, -1.0)])
def test_acoustic_cell_averages_exact(k):
    """Acoustic cell averages exact.

    Primitive perturbations are the exact cell averages ``eps sin(2 pi k . x_c) prod_d sinc(k_d h_d)``, checked
    against an independent 12-point Gauss-Legendre quadrature of the sinusoid over every cell (round-off level).
    """
    grid = UniformGrid((10, 6), (0.0, 0.0), (1.0, 1.0), 2)
    eps, rho0, c0 = 1e-3, 1.2, 0.9
    u = P.acoustic_plane_wave(EOS, grid, k=k, amplitude=eps, rho0=rho0, c0=c0)
    assert u.shape == (10, 6, 4)
    w = np.asarray(conserved_to_primitive(EOS, u))
    xg, wg = np.polynomial.legendre.leggauss(12)
    xc = _centres(grid)
    h = np.array([0.1, 1.0 / 6.0])
    pts = xc[:, :, None, None, :] + 0.5 * h * np.stack(np.meshgrid(xg, xg, indexing="ij"), -1)
    wts = 0.25 * np.outer(wg, wg)
    avg = np.einsum("ijab,ab->ij", np.sin(2 * np.pi * (pts @ np.asarray(k))), wts)
    kn = float(np.hypot(*k))
    p0 = rho0 * c0**2 / GAMMA
    want = np.stack(
        [
            rho0 + eps * avg / c0**2,
            eps * avg / (rho0 * c0) * k[0] / kn,
            eps * avg / (rho0 * c0) * k[1] / kn,
            p0 + eps * avg,
        ],
        -1,
    )
    # conserved map applied to the averaged primitive values: m = rho v and E carry O(eps^2) products
    scale = rho0 + p0 / (GAMMA - 1.0)
    assert_array_roundoff(w, want, n_ops=60, dtype="float64", label=f"acoustic k={k} scale {scale:.2f}")


COUETTE = {"t_low": 1.0, "t_high": 1.1, "mu": 0.05, "k": 0.05 * 3.5 / 0.72, "u_wall": 1.0, "height": 1.0}


def test_couette_sympy_energy_equation_and_walls():
    """With ``u = U y/H``: ``(k T' + mu u u')' = 0`` identically, ``T(0) = T_0`` and ``T(H) = T_1``."""
    y, t0, t1, mu, k, uw, hh = sp.symbols("y T0 T1 mu k U H", positive=True)
    temp = t0 + (t1 - t0) * y / hh + mu * uw**2 / (2 * k) * (y / hh) * (1 - y / hh)
    u = uw * y / hh
    assert sp.simplify(sp.diff(k * sp.diff(temp, y) + mu * u * sp.diff(u, y), y)) == 0
    assert sp.simplify(temp.subs(y, 0) - t0) == 0
    assert sp.simplify(temp.subs(y, hh) - t1) == 0
    f = sp.lambdify(y, temp.subs({t0: 1.0, t1: 1.1, mu: 0.05, k: COUETTE["k"], uw: 1.0, hh: 1.0}), "numpy")
    ys = np.linspace(0.0, 1.0, 33)
    got = np.asarray(P.couette_temperature(jnp.asarray(ys), **COUETTE))
    assert_array_roundoff(got, f(ys), n_ops=20, dtype="float64", label="couette vs sympy")


def test_couette_hand_value_midplane():
    """Midplane: ``T(H/2) = (T_0 + T_1)/2 + mu U^2/(8 k) = 1.05 + 2.5714e-2`` (the viscous-heating rise)."""
    got = float(P.couette_temperature(jnp.array(0.5), **COUETTE))
    want = 1.05 + 0.05 / (8.0 * COUETTE["k"])
    assert_roundoff(got - want, scale=1.1, n_ops=20, dtype="float64", label="couette midplane")


_SHOCK = jax.jit(lambda m, r, p: P.normal_shock_state(EOS, m, r, p))


def _rh_defects(mach, rho1, p1):
    """Rankine-Hugoniot defects in the shock frame (shock speed ``S = M c1`` into gas at rest) and their scales."""
    rho2, p2, u2 = (float(a) for a in _SHOCK(mach, rho1, p1))
    s = mach * math.sqrt(GAMMA * p1 / rho1)
    w = s - u2  # post-shock speed relative to the shock
    h1, h2 = GAMMA * p1 / ((GAMMA - 1.0) * rho1), GAMMA * p2 / ((GAMMA - 1.0) * rho2)
    return (
        (rho1 * s - rho2 * w, rho1 * s + rho2 * abs(w)),
        (p1 + rho1 * s * s - p2 - rho2 * w * w, p1 + rho1 * s * s + p2 + rho2 * w * w),
        (h1 + 0.5 * s * s - h2 - 0.5 * w * w, h1 + 0.5 * s * s + h2 + 0.5 * w * w),
    )


@given(
    st.floats(1.05, 30.0, allow_nan=False), st.floats(1e-2, 1e2, allow_nan=False), st.floats(1e-2, 1e2, allow_nan=False)
)
def test_normal_shock_rankine_hugoniot(mach, rho1, p1):
    """Normal shock rankine hugoniot.

    Mass, momentum and energy fluxes are continuous across the shock (round-off, summed term scales,
    ``n_ops = 40``).
    """
    for (defect, scale), name in zip(_rh_defects(mach, rho1, p1), ("mass", "momentum", "energy"), strict=True):
        assert_roundoff(defect, scale=scale, n_ops=40, dtype="float64", label=f"RH {name}")


def test_normal_shock_hand_values_double_mach():
    """Normal shock hand values double mach.

    Mach 10 into ``(rho, p) = (1.4, 1)``: ``rho_2 = 1.4 x 2.4 x 100/(0.4 x 100 + 2) = 8``, ``p_2 = (280 - 0.4)/2.4
    = 116.5``, ``u_2 = 10 (1 - 1.4/8) = 8.25``.
    """
    got = np.array([float(a) for a in P.normal_shock_state(EOS, 10.0, 1.4, 1.0)])
    assert_array_roundoff(got, np.array([8.0, 116.5, 8.25]), n_ops=20, dtype="float64", label="mach 10 shock")


def test_double_mach_data():
    """Double mach data.

    Woodward-Colella setup: post-shock ``(8, 7.1447, -4.125, 116.5)`` left of ``x_s(y, t) = 1/6 + (y + 20 t)/
    sqrt(3)``, pre-shock ``(1.4, 0, 0, 1)`` right of it; the left and bottom ghost functions are the post state,
    the top one follows ``x_s`` at time ``t``.
    """
    initial, left, bottom, top = P.double_mach_data(EOS)
    post = np.array([8.0, 8.25 * math.cos(math.pi / 6), -8.25 * math.sin(math.pi / 6), 116.5])
    pre = np.array([1.4, 0.0, 0.0, 1.0])
    y = 0.6
    xs0 = 1.0 / 6.0 + y / math.sqrt(3.0)
    x = jnp.array([[xs0 - 1e-3, y], [xs0 + 1e-3, y]])
    w0 = np.asarray(initial(x))
    assert w0.shape == (2, 4)
    assert_array_roundoff(w0[0], post, n_ops=20, dtype="float64", label="DMR post")
    np.testing.assert_array_equal(w0[1], pre)
    for fn, name in ((left, "left"), (bottom, "bottom")):
        wg = np.asarray(fn(x, 0.13, None))
        assert_array_roundoff(wg, np.stack([post, post]), n_ops=20, dtype="float64", label=f"DMR {name}")
    t = 0.05
    xs = xs0 + 20.0 * t / math.sqrt(3.0)
    wt = np.asarray(top(jnp.array([[xs - 1e-3, y], [xs + 1e-3, y]]), t, None))
    assert_array_roundoff(wt[0], post, n_ops=20, dtype="float64", label="DMR top post")
    np.testing.assert_array_equal(wt[1], pre)
    np.testing.assert_array_equal(np.asarray(top(x, 0.0, None)), w0)


@pytest.mark.parametrize("shape", [(64, 64), (8, 8, 8)])
def test_sedov_state(shape):
    """Sedov state.

    Point blast: ``rho = 1``, ``v = 0``, ambient ``p``; the ``2^D`` centre cells hold ``E = E_0/(2^D vol)``, so
    ``sum vol E = E_0 + (n_cells - 2^D) vol p_amb/(gamma - 1)``.
    """
    d = len(shape)
    grid = UniformGrid(shape, (-1.5,) * d, (1.5,) * d, 2)
    u = np.asarray(P.sedov_state(EOS, grid, energy=1.0, ambient_pressure=1e-10))
    vol = (3.0 / shape[0]) ** d
    assert u.shape == (*shape, d + 2)
    np.testing.assert_array_equal(u[..., 0], 1.0)
    np.testing.assert_array_equal(u[..., 1:-1], 0.0)
    centre = tuple(slice(n // 2 - 1, n // 2 + 1) for n in shape)
    assert_array_roundoff(
        u[centre][..., -1], np.full((2,) * d, 1.0 / (2**d * vol)), n_ops=10, dtype="float64", label="sedov centre E"
    )
    rest = np.ones(shape, bool)
    rest[centre] = False
    np.testing.assert_array_equal(u[..., -1][rest], 1e-10 / (GAMMA - 1.0))
    total = float(np.sum(u[..., -1]) * vol)
    want = 1.0 + (np.prod(shape) - 2**d) * vol * 1e-10 / (GAMMA - 1.0)
    assert_roundoff(total - want, scale=want, n_ops=int(np.prod(shape)), dtype="float64", label="sedov total E")


@pytest.mark.parametrize("axis", [0, 1])
def test_double_rarefaction_state(axis):
    """Double rarefaction state.

    ``v_axis = -5`` left of ``x_axis = 1/2`` and ``+5`` right, transverse 0, ``rho = p = 1``; the no-vacuum
    condition ``2 |v| < 2 (c_L + c_R)/(gamma - 1) = 11.83`` holds (Toro 2009, chapter 4).
    """
    shape = (100, 8) if axis == 0 else (8, 100)
    grid = UniformGrid(shape, (0.0, 0.0), (1.0, 1.0), 2)
    u = P.double_rarefaction_state(EOS, grid, axis=axis, speed=5.0, rho=1.0, p=1.0)
    w = np.asarray(conserved_to_primitive(EOS, u))
    xa = _centres(grid)[..., axis]
    want = np.zeros((*shape, 4))
    want[..., 0], want[..., -1] = 1.0, 1.0
    want[..., 1 + axis] = np.where(xa < 0.5, -5.0, 5.0)
    assert_array_roundoff(w, want, n_ops=20, dtype="float64", label=f"double rarefaction axis {axis}")
    c = math.sqrt(GAMMA)
    no_vacuum = 2.0 * (c + c) / (GAMMA - 1.0)
    assert no_vacuum > 10.0


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_jit_vmap(dtype):
    """Dtype-generic point functions: float32 stays float32; jit equals eager; vmap equals the batched call."""
    dname = jnp.dtype(dtype).name
    x = jnp.asarray(np.random.default_rng(3).uniform(0.0, 10.0, (6, 2)), dtype)
    f = lambda q: P.isentropic_vortex(EOS, q, 0.5, **VORTEX)  # noqa: E731
    eager, jitted, mapped = f(x), jax.jit(f)(x), jax.vmap(f)(x)
    for a, name in ((jitted, "jit"), (mapped, "vmap")):
        assert a.dtype == dtype
        assert_array_roundoff(a, eager, n_ops=40, dtype=dname, label=f"vortex {dname} {name}")
    ys = jnp.linspace(0.0, 1.0, 5, dtype=dtype)
    tc = P.couette_temperature(ys, **COUETTE)
    assert tc.dtype == dtype
    assert_array_roundoff(
        jax.jit(lambda q: P.couette_temperature(q, **COUETTE))(ys),
        tc,
        n_ops=20,
        dtype=dname,
        label=f"couette {dname} jit",
    )
    shock = P.normal_shock_state(EOS, 10.0, jnp.asarray(1.4, dtype), jnp.asarray(1.0, dtype))
    assert all(a.dtype == dtype for a in shock)
    initial = P.double_mach_data(EOS)[0]
    assert initial(x).dtype == dtype


def test_grid_builders_default_dtype_and_jit():
    """Grid builders return the working precision; under ``eqx.filter_jit`` they equal the eager result."""
    grid = UniformGrid((8, 8), (-1.5, -1.5), (1.5, 1.5), 2)
    for name, fn in (
        ("sedov", lambda g: P.sedov_state(EOS, g, energy=1.0, ambient_pressure=1e-10)),
        ("rarefaction", lambda g: P.double_rarefaction_state(EOS, g, axis=1, speed=3.0, rho=1.0, p=1.0)),
        ("acoustic", lambda g: P.acoustic_plane_wave(EOS, g, k=(1.0, 1.0), amplitude=1e-6, rho0=1.0, c0=1.0)),
        ("vortex", lambda g: P.vortex_cell_averages(EOS, g, 0.0, n_gauss=2)),
    ):
        a, b = fn(grid), eqx.filter_jit(fn)(grid)
        assert a.dtype == jnp.result_type(float)
        assert_array_roundoff(b, a, n_ops=60, dtype="float64", label=f"{name} jit")


def test_no_retracing():
    """Static configuration: repeated calls with equal shapes trace once."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(x, t):
        return P.isentropic_vortex(EOS, x, t, **VORTEX)

    fj = jax.jit(f)
    for k in range(3):
        fj(jnp.full((4, 2), 1.0 + k), 0.1 * k)


@pytest.mark.parametrize(
    ("rule", "build"),
    [
        (
            "grid_shorter_than_2g",
            lambda: P.sedov_state(EOS, UniformGrid((3, 8), (0, 0), (1, 1), 2), energy=1.0, ambient_pressure=1e-10),
        ),
        (
            "sedov_odd_shape",
            lambda: P.sedov_state(EOS, UniformGrid((9, 8), (0, 0), (1, 1), 2), energy=1.0, ambient_pressure=1e-10),
        ),
        ("sedov_energy", lambda: P.sedov_state(EOS, _square(8), energy=0.0, ambient_pressure=1e-10)),
        ("rarefaction_axis", lambda: P.double_rarefaction_state(EOS, _square(8), axis=2, speed=5.0, rho=1.0, p=1.0)),
        ("rarefaction_state", lambda: P.double_rarefaction_state(EOS, _square(8), axis=0, speed=5.0, rho=1.0, p=-1.0)),
        ("vortex_ndim", lambda: P.vortex_cell_averages(EOS, UniformGrid((8,), (0,), (10,), 2), 0.0, n_gauss=2)),
        ("vortex_n_gauss", lambda: P.vortex_cell_averages(EOS, _square(8), 0.0, n_gauss=0)),
        (
            "acoustic_k_zero",
            lambda: P.acoustic_plane_wave(EOS, _square(8), k=(0.0, 0.0), amplitude=1e-6, rho0=1.0, c0=1.0),
        ),
        (
            "acoustic_k_length",
            lambda: P.acoustic_plane_wave(EOS, _square(8), k=(1.0,), amplitude=1e-6, rho0=1.0, c0=1.0),
        ),
        ("shock_mach", lambda: P.normal_shock_state(EOS, 1.0, 1.4, 1.0)),
        ("couette_height", lambda: P.couette_temperature(jnp.array(0.5), **{**COUETTE, "height": 0.0})),
    ],
)
def test_invalid_config_raises(rule, build):
    """Section 2.3 (problem builders): ``n_d < 2 g`` and the value-range rules of each builder raise ValueError."""
    with pytest.raises(ValueError, match=r"problems\."):
        build()

"""Unit tests of cfdlab.fsi.closed_forms (contract docs/design/phase-7F.md revision 2, section 3.12).

Every reference value is derived here (gates.md rule 1): the piston mode and frequency equation of linear acoustics
in a tube closed by a spring-mounted piston (Piperno, Farhat and Larrouturou 1995, doi:10.1016/0045-7825(95)92707-9),
the potential-flow added mass of a cylinder in a concentric annulus (Lamb, Hydrodynamics, cylinder potentials), and
the channel added-mass modes (Causin, Gerbeau and Nobile 2005, doi:10.1016/j.cma.2004.12.005), each repeated in SymPy;
roots are refined independently with mpmath at 40 digits.
"""

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads

from cfdlab.fsi.closed_forms import annulus_added_mass, channel_mode_added_mass, piston_frequencies, piston_mode
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff

pytestmark = pytest.mark.unit

F64 = np.float64
POS = st.floats(0.1, 10.0)

# ---------------------------------------------------------------- SymPy derivations (rule 1)

_t, _x, _w, _P, _rho, _c, _L, _m, _k = sp.symbols("t x omega P rho c L m k", positive=True)


def _piston_sympy():
    """Return the SymPy mode (p, u, d) of section 3.12 and the frequency function G(omega)."""
    kap = _w / _c
    p = _P * sp.cos(kap * _x) * sp.cos(_w * _t)
    u = _P / (_rho * _c) * sp.sin(kap * _x) * sp.sin(_w * _t)
    d = -_P * sp.sin(kap * _L) / (_rho * _c * _w) * sp.cos(_w * _t)
    g = (_m * _w**2 - _k) * sp.sin(_w * _L / _c) - _rho * _c * _w * sp.cos(_w * _L / _c)
    return p, u, d, g


@functools.cache
def _freq_lambdas():
    """Lambdify G and its magnitude sum S over (omega, m, k, rho, c, L) once, for mpmath."""
    _, _, _, g = _piston_sympy()
    terms = [(_m * _w**2) * sp.sin(_w * _L / _c), _k * sp.sin(_w * _L / _c), _rho * _c * _w * sp.cos(_w * _L / _c)]
    args = (_w, _m, _k, _rho, _c, _L)
    mag = sum(sp.Abs(term) for term in terms)
    return tuple(sp.lambdify(args, e, "mpmath") for e in (g, sp.diff(g, _w), mag))


def _freq_mp(mass, stiffness, rho, c, length):
    """Return G(omega), G'(omega) and the magnitude sum S(omega) at mpmath precision."""
    g_all, dg_all, s_all = _freq_lambdas()
    pars = tuple(mp.mpf(v) for v in (mass, stiffness, rho, c, length))
    return (lambda w: g_all(w, *pars)), (lambda w: dg_all(w, *pars)), (lambda w: s_all(w, *pars))


def test_frequency_equation_derivation():
    """Piston mode solves linear acoustics, the wall, kinematic and dynamic conditions iff G(omega) = 0 (SymPy)."""
    p, u, d, g = _piston_sympy()
    assert sp.simplify(sp.diff(p, _t) + _rho * _c**2 * sp.diff(u, _x)) == 0
    assert sp.simplify(_rho * sp.diff(u, _t) + sp.diff(p, _x)) == 0
    assert sp.simplify(u.subs(_x, 0)) == 0
    assert sp.simplify(sp.diff(d, _t) - u.subs(_x, _L)) == 0
    dynamic = _m * sp.diff(d, _t, 2) + _k * d - p.subs(_x, _L)
    factor = _P * sp.cos(_w * _t) / (_rho * _c * _w)
    assert sp.simplify(dynamic - factor * g) == 0
    assert factor != 0


# ---------------------------------------------------------------- piston_frequencies


def _assert_roots_match_mpmath(roots, mass, stiffness, rho, c, length, label):
    """Each float64 root agrees with its 40-digit mpmath refinement within brentq plus evaluation round-off.

    Bound: brentq stops at ``4 eps |omega|``; the float64 evaluation of ``G`` errs by ``(1 + theta) u S`` with ``S``
    the summed term magnitudes and ``theta = omega L / c`` (argument rounding), moving the root by that over
    ``|G'|``. So ``scale = |omega| + (1 + theta) S / |G'|`` with ``n_ops = 16``.
    """
    gf, dgf, sf = _freq_mp(mass, stiffness, rho, c, length)
    with mp.workdps(40):
        for j, w in enumerate(roots):
            w_mp = mp.findroot(gf, mp.mpf(w), df=dgf, solver="newton")
            theta = float(w_mp) * length / c
            gprime = abs(float(dgf(w_mp)))
            scale = abs(float(w_mp)) + (1.0 + theta) * float(sf(w_mp)) / gprime
            assert_roundoff(float(w) - float(w_mp), scale=scale, n_ops=16, dtype=F64, label=f"{label}[{j}]")


def test_piston_frequencies_hand_case():
    """With k = m w*^2 - rho c w* (G(w*) = 0 solved for k in SymPy), w* = pi c / (4 L) is the first root."""
    _, _, _, g = _piston_sympy()
    w_star = sp.pi / 4
    vals = {_m: 2, _rho: 1, _c: 1, _L: 1}
    k_star = sp.solve(g.subs(vals).subs(_w, w_star), _k)[0]
    assert sp.simplify(k_star - (2 * w_star**2 - w_star)) == 0
    assert_positive([float(k_star)], scale=1.0, label="hand_k_positive")
    roots = piston_frequencies(2.0, float(k_star), 1.0, 1.0, 1.0, 1)
    _assert_roots_match_mpmath(roots, 2.0, float(k_star), 1.0, 1.0, 1.0, "hand_root_mp")
    _, dgf, sf = _freq_mp(2.0, float(k_star), 1.0, 1.0, 1.0)
    gprime = abs(float(dgf(mp.pi / 4)))
    scale = float(mp.pi / 4) + 2.0 * float(sf(mp.pi / 4)) / gprime
    assert_roundoff(roots[0] - float(w_star), scale=scale, n_ops=16, dtype=F64, label="hand_root")


@pytest.mark.parametrize(
    ("mass", "stiffness", "rho", "c", "length", "n_roots"),
    [(1.0, 10.0, 1.0, 1.0, 1.0, 3), (1.0, 10.0, 1.0, 1.0, 1.0, 8), (0.2, 50.0, 2.0, 0.5, 3.0, 5)],
)
def test_piston_frequencies_complete_and_exact(mass, stiffness, rho, c, length, n_roots):
    """Roots are the first n positive zeros of G: mpmath-exact, and a dense sign scan of G finds no others."""
    roots = piston_frequencies(mass, stiffness, rho, c, length, n_roots)
    assert isinstance(roots, np.ndarray)
    assert roots.shape == (n_roots,)
    assert roots.dtype == np.float64
    _assert_roots_match_mpmath(roots, mass, stiffness, rho, c, length, "piston_root_mp")
    w_next = piston_frequencies(mass, stiffness, rho, c, length, n_roots + 1)[-1]
    _assert_roots_match_mpmath([w_next], mass, stiffness, rho, c, length, "piston_next_root_mp")
    w_end = 0.5 * (roots[-1] + w_next)
    grid = np.linspace(0.0, w_end, 200_001)[1:]
    gvals = (mass * grid**2 - stiffness) * np.sin(grid * length / c) - rho * c * grid * np.cos(grid * length / c)
    changes = int(np.count_nonzero(np.signbit(gvals[1:]) != np.signbit(gvals[:-1])))
    assert changes == n_roots


@pytest.mark.slow  # measured 8.1 s / 23.4 s / 40.1 s on the loaded laptop (idle re-time at step 23)
@given(mass=POS, stiffness=POS, rho=POS, c=POS, length=POS, n_roots=st.integers(1, 6))
def test_piston_frequencies_property(mass, stiffness, rho, c, length, n_roots):
    """For any positive parameters the roots are positive, strictly increasing and zeros of G (mpmath)."""
    roots = piston_frequencies(mass, stiffness, rho, c, length, n_roots)
    assert roots.shape == (n_roots,)
    assert_positive(np.diff(np.concatenate([[0.0], roots])), scale=float(roots[-1]), label="piston_roots_increasing")
    _assert_roots_match_mpmath(roots, mass, stiffness, rho, c, length, "piston_root_property")


# ---------------------------------------------------------------- piston_mode

MODE = {"omega": 2.0, "amplitude": 3.0, "rho": 1.5, "c": 2.0, "length": 1.0}


def test_piston_mode_hand_values():
    """Hand values of the piston mode with kappa = omega / c = 1 and P / (rho c) = 1.

    At t = 0: p = 3 cos x, u = v = 0, d = -sin(1) / 2; at omega t = pi / 2: p = 0, u = sin x, d = 0, v = sin(1).
    """
    x = jnp.linspace(0.0, 1.0, 7, dtype=jnp.float64)
    p, u, d, v = piston_mode(jnp.asarray(0.0), x, **MODE)
    xs = np.linspace(0.0, 1.0, 7)
    assert_array_roundoff(p, 3.0 * np.cos(xs), n_ops=4, dtype=F64, label="mode_p_t0")
    assert_array_roundoff(u, np.zeros(7), n_ops=4, dtype=F64, label="mode_u_t0")
    assert_roundoff(float(d) + np.sin(1.0) / 2.0, scale=np.sin(1.0) / 2.0, n_ops=6, dtype=F64, label="mode_d_t0")
    assert_roundoff(float(v), scale=np.sin(1.0), n_ops=6, dtype=F64, label="mode_v_t0")
    p, u, d, v = piston_mode(jnp.asarray(np.pi / 4.0), x, **MODE)
    assert_roundoff(float(jnp.max(jnp.abs(p))), scale=3.0, n_ops=6, dtype=F64, label="mode_p_quarter")
    assert_array_roundoff(u, np.sin(xs), n_ops=6, dtype=F64, label="mode_u_quarter")
    assert_roundoff(float(d), scale=np.sin(1.0) / 2.0, n_ops=6, dtype=F64, label="mode_d_quarter")
    assert_roundoff(float(v) - np.sin(1.0), scale=np.sin(1.0), n_ops=6, dtype=F64, label="mode_v_quarter")


@pytest.mark.slow  # j = 0 measured 4.7 s / 12.7 s / 36.8 s on the loaded laptop (jit warm-up)
@pytest.mark.parametrize("j", [0, 1, 2])
def test_piston_mode_solves_coupled_problem(j):
    """At a root of the frequency equation the implemented mode solves the coupled piston problem.

    Checked at round-off with derivatives by jax.jacfwd: p_t + rho c^2 u_x = 0, rho u_t + p_x = 0, u(0) = 0,
    d_t = v = u(L_0) and m d_tt + k d = p(L_0).
    """
    mass, stiffness, rho, c, length = 1.0, 10.0, 1.0, 1.0, 1.0
    omega = float(piston_frequencies(mass, stiffness, rho, c, length, 3)[j])
    cfg = {"omega": omega, "amplitude": 0.7, "rho": rho, "c": c, "length": length}

    def fields(t, x):
        return piston_mode(t, x, **cfg)

    t0 = jnp.asarray(0.37)
    xs = jnp.linspace(0.0, length, 9)
    for xi in xs:
        x1 = jnp.reshape(xi, (1,))
        p_t, u_t = (jax.jacfwd(lambda t, x1=x1, i=i: fields(t, x1)[i][0])(t0) for i in (0, 1))
        p_x, u_x = (jax.jacfwd(lambda x, i=i: fields(t0, x)[i][0])(x1)[0] for i in (0, 1))
        r1 = (p_t, rho * c**2 * u_x)
        r2 = (rho * u_t, p_x)
        for name, (a, b) in (("mass", r1), ("momentum", r2)):
            assert_roundoff(float(a + b), scale=float(abs(a) + abs(b)), n_ops=16, dtype=F64, label=f"mode_{name}")
    p_end, u_end, d, v = fields(t0, jnp.asarray([0.0, length]))
    assert_roundoff(float(u_end[0]), scale=0.7 / (rho * c), n_ops=8, dtype=F64, label="mode_wall")
    d_t = jax.jacfwd(lambda t: fields(t, xs)[2])(t0)
    d_tt = jax.jacfwd(jax.jacfwd(lambda t: fields(t, xs)[2]))(t0)
    for name, a, b in (("v_is_dt", v, d_t), ("kinematic", v, u_end[1])):
        assert_roundoff(float(a - b), scale=float(abs(a) + abs(b)), n_ops=16, dtype=F64, label=f"mode_{name}")
    terms = (mass * d_tt, stiffness * d, -p_end[1])
    dyn = float(sum(terms))
    scale = float(sum(abs(term) for term in terms))
    assert_roundoff(dyn, scale=scale, n_ops=32, dtype=F64, label="mode_dynamic")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_piston_mode_shape_dtype_vmap(dtype):
    """Shape and dtype contract: p, u have the shape of x, d, v are scalars, all in the input dtype; vmap over t."""
    x = jnp.linspace(0.0, 1.0, 5, dtype=dtype)
    t = jnp.asarray(0.25, dtype=dtype)
    out = piston_mode(t, x, **MODE)
    assert [o.shape for o in out] == [(5,), (5,), (), ()]
    assert all(o.dtype == dtype for o in out)
    ts = jnp.linspace(0.0, 1.0, 3, dtype=dtype)
    batched = jax.vmap(lambda s: piston_mode(s, x, **MODE))(ts)
    assert [o.shape for o in batched] == [(3, 5), (3, 5), (3,), (3,)]
    for k, s in enumerate(ts):
        for o_b, o in zip(batched, piston_mode(s, x, **MODE), strict=True):
            assert_array_roundoff(o_b[k], o, n_ops=8, dtype=dtype, label="mode_vmap")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_piston_mode_jit_matches_eager_no_retrace(dtype):
    """eqx.filter_jit equals eager evaluation, keeps the dtype, and traces once for equal shapes."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def jitted(t, x):
        return piston_mode(t, x, **MODE)

    x = jnp.linspace(0.0, 1.0, 6, dtype=dtype)
    for tv in (0.1, 0.2, 0.3):
        t = jnp.asarray(tv, dtype=dtype)
        for o_j, o_e in zip(jitted(t, x), piston_mode(t, x, **MODE), strict=True):
            assert o_j.dtype == dtype
            assert_array_roundoff(o_j, o_e, n_ops=8, dtype=dtype, label="mode_jit")


@pytest.mark.slow  # measured 18.5 s / 69.5 s on the loaded laptop
def test_piston_mode_check_grads():
    """Forward and reverse derivatives of the mode in (t, x) agree with finite differences (order 2, float64)."""
    x = jnp.linspace(0.1, 0.9, 4)
    t = jnp.asarray(0.3)

    def stacked(t, x):
        p, u, d, v = piston_mode(jnp.asarray(t), jnp.asarray(x), **MODE)
        return jnp.concatenate([p, u, d[None], v[None]])

    check_grads(stacked, (t, x), order=2, modes=("fwd", "rev"))


# ---------------------------------------------------------------- annulus_added_mass

_r, _th, _U, _R, _Ro, _A, _B = sp.symbols("r theta U R R_o A B", real=True)


def _annulus_sympy():
    """Derive the annulus added mass m_a in SymPy (Lamb).

    phi = U cos(theta) (A r + B / r), phi_r = U cos(theta) at R, 0 at R_o; p = -rho phi_t; the force on the
    cylinder is -int p n_x R dtheta with n the cylinder normal into the fluid.
    """
    phi = _U * sp.cos(_th) * (_A * _r + _B / _r)
    laplace = sp.diff(_r * sp.diff(phi, _r), _r) / _r + sp.diff(phi, _th, 2) / _r**2
    assert sp.simplify(laplace) == 0
    coeff = sp.solve([sp.diff(phi, _r).subs(_r, _R) - _U * sp.cos(_th), sp.diff(phi, _r).subs(_r, _Ro)], [_A, _B])
    phi = phi.subs(coeff)
    a_sym = sp.Symbol("a")  # dU/dt; p = -rho a dphi/dU
    pressure = -_rho * a_sym * sp.diff(phi, _U)
    force = -sp.integrate(pressure.subs(_r, _R) * sp.cos(_th) * _R, (_th, 0, 2 * sp.pi))
    return sp.simplify(-force / a_sym)


def test_annulus_added_mass_derivation():
    """SymPy potential flow gives m_a = rho pi R^2 (R_o^2 + R^2) / (R_o^2 - R^2), tending to rho pi R^2 as R_o -> oo."""
    m_a = _annulus_sympy()
    expected = _rho * sp.pi * _R**2 * (_Ro**2 + _R**2) / (_Ro**2 - _R**2)
    assert sp.simplify(m_a - expected) == 0
    assert sp.simplify(sp.limit(m_a, _Ro, sp.oo) - _rho * sp.pi * _R**2) == 0


def test_annulus_added_mass_hand_value():
    """R = 1, R_o = 2, rho = 3: m_a = 3 pi 5 / 3 = 5 pi; R_o = 2 R gives (5/3) rho pi R^2 (section 8 C03)."""
    value = annulus_added_mass(1.0, 2.0, 3.0)
    assert isinstance(value, float)
    assert_roundoff(value - 5.0 * np.pi, scale=5.0 * np.pi, n_ops=8, dtype=F64, label="annulus_hand")
    half = annulus_added_mass(0.5, 1.0, 1.0)
    assert_roundoff(half - 5.0 / 3.0 * np.pi * 0.25, scale=np.pi * 0.25, n_ops=8, dtype=F64, label="annulus_c03")


@functools.cache
def _annulus_fn():
    return sp.lambdify((_R, _Ro, _rho), _annulus_sympy(), "mpmath")


@given(radius=POS, gap=st.floats(0.05, 10.0), rho=POS)
def test_annulus_added_mass_property(radius, gap, rho):
    """The function equals the SymPy-derived m_a (mpmath, 40 digits) at conditioned round-off.

    The scale m_a (1 + 2 R_o^2 / (R_o^2 - R^2)) carries the conditioning of the difference R_o^2 - R^2.
    """
    outer = radius + gap
    value = annulus_added_mass(radius, outer, rho)
    with mp.workdps(40):
        ref = float(_annulus_fn()(mp.mpf(radius), mp.mpf(outer), mp.mpf(rho)))
    cond = 1.0 + 2.0 * outer**2 / (outer**2 - radius**2)
    assert_roundoff(value - ref, scale=ref * cond, n_ops=8, dtype=F64, label="annulus_property")


# ---------------------------------------------------------------- channel_mode_added_mass

_y, _mm, _H, _a_amp = sp.symbols("y m H a", positive=True)
_Cc = sp.Symbol("C", real=True)


def _channel_sympy():
    """Derive the channel mode eigenvalue in SymPy.

    p = C cosh(m pi y / L) sin(m pi x / L) is harmonic, p_y(x, 0) = 0 (rigid bottom), p_y(x, H) = -rho a
    sin(m pi x / L) (wall acceleration, rho u_t = -grad p); lambda = -p(x, H) / (rho a sin(m pi x / L)).
    """
    s = sp.sin(_mm * sp.pi * _x / _L)
    p = _Cc * sp.cosh(_mm * sp.pi * _y / _L) * s
    assert sp.simplify(sp.diff(p, _x, 2) + sp.diff(p, _y, 2)) == 0
    assert sp.simplify(sp.diff(p, _y).subs(_y, 0)) == 0
    c_val = sp.solve(sp.diff(p, _y).subs(_y, _H) + _rho * _a_amp * s, _Cc)[0]
    return sp.simplify(-p.subs({_Cc: c_val, _y: _H}) / (_rho * _a_amp * s))


def test_channel_mode_added_mass_derivation():
    """SymPy: lambda_m = (L / (m pi)) coth(m pi H / L), with the deep-channel limit L / (m pi)."""
    lam = _channel_sympy()
    expected = _L / (_mm * sp.pi) * sp.coth(_mm * sp.pi * _H / _L)
    assert sp.simplify((lam - expected).rewrite(sp.exp)) == 0
    assert sp.simplify(sp.limit(lam, _H, sp.oo) - _L / (_mm * sp.pi)) == 0


def test_channel_mode_added_mass_hand_value():
    """L = 1, m = 1, H = ln(3) / (2 pi): coth(ln(3) / 2) = 2, so lambda_1 = 2 / pi."""
    value = channel_mode_added_mass(1.0, np.log(3.0) / (2.0 * np.pi), 1)
    assert isinstance(value, float)
    assert_roundoff(value - 2.0 / np.pi, scale=2.0 / np.pi, n_ops=12, dtype=F64, label="channel_hand")


@functools.cache
def _channel_fn():
    return sp.lambdify((_L, _H, _mm), _channel_sympy(), "mpmath")


@pytest.mark.slow  # measured 3.2 s / 12.2 s / 18.3 s on the loaded laptop
@given(length=POS, height=POS, mode=st.integers(1, 40))
def test_channel_mode_added_mass_property(length, height, mode):
    """The function equals the SymPy-derived lambda_m and decreases strictly in m.

    The comparison is against mpmath at scale 2 lambda_m; the decrease makes mode 1 the largest eigenvalue of the
    continuous operator (the Gauss-Seidel threshold mode).
    """
    value = channel_mode_added_mass(length, height, mode)
    with mp.workdps(40):
        ref = float(_channel_fn()(mp.mpf(length), mp.mpf(height), mp.mpf(mode)))
    cond = 2.0  # the relative condition number of coth(q) in q is 2 q / sinh(2 q) <= 1, plus 1 for the prefactor
    assert_roundoff(value - ref, scale=ref * cond, n_ops=12, dtype=F64, label="channel_property")
    nxt = channel_mode_added_mass(length, height, mode + 1)
    assert_positive([(value - nxt) / value], scale=1.0, label="channel_decreasing")


# ---------------------------------------------------------------- configuration

_PF = {"mass": 1.0, "stiffness": 10.0, "rho": 1.0, "c": 1.0, "length": 1.0, "n_roots": 2}
_PM = {"omega": 2.0, "amplitude": 1.0, "rho": 1.0, "c": 1.0, "length": 1.0}
_AN = {"radius": 0.5, "outer_radius": 1.0, "rho": 1.0}
_CH = {"length": 1.0, "height": 0.25, "mode": 1}

_RULES = {
    "piston_mass": (piston_frequencies, _PF, {"mass": 0.0}, "mass"),
    "piston_stiffness": (piston_frequencies, _PF, {"stiffness": -1.0}, "stiffness"),
    "piston_rho": (piston_frequencies, _PF, {"rho": 0.0}, "rho"),
    "piston_c": (piston_frequencies, _PF, {"c": -2.0}, "c"),
    "piston_length": (piston_frequencies, _PF, {"length": 0.0}, "length"),
    "piston_n_roots": (piston_frequencies, _PF, {"n_roots": 0}, "n_roots"),
    "mode_omega": (piston_mode, _PM, {"omega": 0.0}, "omega"),
    "mode_rho": (piston_mode, _PM, {"rho": -1.0}, "rho"),
    "mode_c": (piston_mode, _PM, {"c": 0.0}, "c"),
    "mode_length": (piston_mode, _PM, {"length": -1.0}, "length"),
    "annulus_radius": (annulus_added_mass, _AN, {"radius": 0.0}, "radius"),
    "annulus_outer": (annulus_added_mass, _AN, {"outer_radius": 0.5}, "outer_radius"),
    "annulus_rho": (annulus_added_mass, _AN, {"rho": 0.0}, "rho"),
    "channel_length": (channel_mode_added_mass, _CH, {"length": 0.0}, "length"),
    "channel_height": (channel_mode_added_mass, _CH, {"height": -1.0}, "height"),
    "channel_mode": (channel_mode_added_mass, _CH, {"mode": 0}, "mode"),
}


def _call(fn, kwargs):
    if fn is piston_mode:
        return fn(jnp.asarray(0.0), jnp.zeros(2), **kwargs)
    return fn(**kwargs)


@pytest.mark.parametrize("rule", list(_RULES))
def test_invalid_config_raises(rule):
    """Value-range rules: every physical parameter positive, R < R_o, at least one root, mode >= 1 (ValueError)."""
    fn, base, bad, name = _RULES[rule]
    with pytest.raises(ValueError, match=name):
        _call(fn, {**base, **bad})


def test_int_config_accepted():
    """Integer static configuration is coerced with float() and gives the float results (section 2.1)."""
    ints = {"mass": 1, "stiffness": 10, "rho": 1, "c": 1, "length": 1, "n_roots": 2}
    np.testing.assert_array_equal(piston_frequencies(**ints), piston_frequencies(**_PF))
    xs = jnp.linspace(0.0, 1.0, 3)
    pm_int = {"omega": 2, "amplitude": 1, "rho": 1, "c": 1, "length": 1}
    for a, b in zip(piston_mode(jnp.asarray(0.2), xs, **pm_int), piston_mode(jnp.asarray(0.2), xs, **_PM), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert annulus_added_mass(1, 2, 3) == annulus_added_mass(1.0, 2.0, 3.0)
    assert channel_mode_added_mass(1, 1, 2) == channel_mode_added_mass(1.0, 1.0, 2)

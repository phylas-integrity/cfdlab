"""Unit tests for cfdlab.verification.exact.stokes (derived SolCx and SolKz variable-viscosity Stokes solutions).

Reference key zhong1996_solcx (leaves solcx, solkz): the problem definitions of Duretz et al. 2011, section 4.1,
eqs. 36 to 40 (doi:10.1029/2011GC003567) and Zhong 1996, eq. 25 (doi:10.1111/j.1365-246X.1996.tb06349.x); every
expected value here is derived, none is read from the registry.
"""

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest

from cfdlab.testing.tolerances import C_ROUNDOFF, assert_array_roundoff, assert_positive, assert_roundoff
from cfdlab.verification.exact.stokes import StokesExact, solcx_solution, solkz_solution

pytestmark = pytest.mark.unit

POINTS = [(0.2, 0.3), (0.7, 0.6), (0.45, 0.85)]
U_MP = mp.mpf("1e-40")  # unit round-off of the 40-digit computation
N_MP = 100
PROBLEMS = {"solcx": functools.cache(solcx_solution), "solkz": functools.cache(solkz_solution)}  # derive once


def _mp_tol(scale):
    """C_ROUNDOFF gamma_n |F| with the 40-digit unit round-off (the formula of cfdlab.testing.tolerances)."""
    return C_ROUNDOFF * (N_MP * U_MP / (1 - N_MP * U_MP)) * scale


def _forcing_mp(problem, x, y):
    """F of the definitions: SolCx (0, -sin(pi y) cos(pi x)); SolKz (0, -sin(2 y) cos(3 pi x))."""
    if problem == "solcx":
        return mp.mpf(0), -mp.sin(mp.pi * y) * mp.cos(mp.pi * x)
    return mp.mpf(0), -mp.sin(2 * y) * mp.cos(3 * mp.pi * x)


def _residual_mp(sol, problem, x, y):
    """Residual of -div(2 eta eps(u)) + grad p = F and div u at one point, by nested mpmath.diff."""
    d = sol.derivation

    def comp(i, xx, yy):
        return d.fields_mp(xx, yy)[i]

    def du(i, j, xx, yy):  # d u_i / d x_j
        return mp.diff(lambda s: comp(i, s, yy), xx) if j == 0 else mp.diff(lambda s: comp(i, xx, s), yy)

    def tau(i, j, xx, yy):
        return d.viscosity_mp(xx, yy) * (du(i, j, xx, yy) + du(j, i, xx, yy))

    f = _forcing_mp(problem, x, y)
    r = []
    for i in range(2):
        div_tau = mp.diff(lambda s, i=i: tau(i, 0, s, y), x) + mp.diff(lambda s, i=i: tau(i, 1, x, s), y)
        dp = mp.diff(lambda s: comp(2, s, y), x) if i == 0 else mp.diff(lambda s: comp(2, x, s), y)
        r.append(-div_tau + dp - f[i])
    return max(abs(r[0]), abs(r[1])), abs(du(0, 0, x, y) + du(1, 1, x, y)), abs(f[1])


@pytest.mark.parametrize("problem", ["solcx", "solkz"])
def test_momentum_residual(problem):
    """The derived fields satisfy momentum and continuity at 40 digits: residual <= 1e-37 |F| (mp round-off bound)."""
    sol = PROBLEMS[problem]()
    with mp.workdps(40):
        for x, y in POINTS:
            r, div, f = _residual_mp(sol, problem, mp.mpf(x), mp.mpf(y))
            tol = _mp_tol(f)
            label = f"exact_stokes.momentum:{problem}:({x},{y})"
            assert_positive([float((tol - r) / f), float((tol - div) / f)], scale=float(f), label=label)


@pytest.mark.parametrize("problem", ["solcx", "solkz"])
def test_free_slip_walls(problem):
    """Free slip on every wall at 40 digits: normal velocity and shear traction eta (du_t/dn + du_n/dt) vanish."""
    sol = PROBLEMS[problem]()
    d = sol.derivation
    with mp.workdps(40):
        worst, scale = mp.mpf(0), mp.mpf(0)
        for s in (mp.mpf("0.13"), mp.mpf("0.37"), mp.mpf("0.81")):
            for wall in range(4):
                axis, side = wall // 2, mp.mpf(wall % 2)
                x, y = (side, s) if axis == 0 else (s, side)
                ux, uy, _ = d.fields_mp(x, y)
                normal = ux if axis == 0 else uy
                # shear rate du_x/dy + du_y/dx (symmetric, the same on x and y walls)
                shear = mp.diff(lambda t, x=x: d.fields_mp(x, t)[0], y) + mp.diff(
                    lambda t, y=y: d.fields_mp(t, y)[1], x
                )
                worst = max(worst, abs(normal), abs(d.viscosity_mp(x, y) * shear))
                scale = max(scale, abs(ux), abs(uy))
        assert_positive(
            [float((_mp_tol(scale) - worst) / scale)], scale=float(scale), label=f"exact_stokes.walls:{problem}"
        )


def test_solkz_ode_matches_closed_form():
    """The SymPy-derived SolKz ODE (y-momentum over eta) equals the closed form of contract section 3.11.

    V''''/k^2 + (4B/k^2) V''' + (4B^2/k^2 - 2) V'' - 4B V' + (4B^2 + k^2) V = -sin(2y) e^{-2By}, k = 3 pi.
    """
    sol = solkz_solution(1e6)
    with mp.workdps(40):
        b, k = mp.log(mp.mpf(10) ** 6) / 2, 3 * mp.pi
        want = [1 / k**2, 4 * b / k**2, 4 * b**2 / k**2 - 2, -4 * b, 4 * b**2 + k**2]
        got = sol.derivation.ode
        assert len(got) == 5
        for g, w in zip(got, want, strict=True):
            assert_positive([float(_mp_tol(abs(w)) - abs(g - w))], scale=float(abs(w)), label="exact_stokes.ode")


def _grid(dtype=jnp.float64):
    s = jnp.linspace(0.05, 0.95, 7, dtype=dtype)
    return jnp.stack(jnp.meshgrid(s, s, indexing="ij"), axis=-1)  # (7, 7, 2)


@pytest.mark.parametrize("problem", ["solcx", "solkz"])
def test_float64_fields_match_mp(problem):
    """The jnp fields (float64 coefficients) equal the 40-digit fields to round-off of their summed term magnitudes."""
    sol = PROBLEMS[problem]()
    # points off the zeros of the trigonometric factors (cos(pi/2) rounds to 6e-17, not 0, in float64)
    s = np.linspace(0.07, 0.93, 6)
    x = np.stack(np.meshgrid(s, s, indexing="ij"), axis=-1).reshape(-1, 2)
    u, p, _ = sol(jnp.asarray(x))
    with mp.workdps(40):
        ref = np.array([[float(v) for v in sol.derivation.fields_mp(mp.mpf(a), mp.mpf(b))] for a, b in x])
        scale = np.array([[float(v) for v in sol.derivation.term_magnitudes_mp(mp.mpf(a), mp.mpf(b))] for a, b in x])
    got = np.concatenate([np.asarray(u), np.asarray(p)[:, None]], axis=1)
    for j, name in enumerate(("u_x", "u_y", "p")):
        defect = np.abs(got[:, j] - ref[:, j]) / scale[:, j]
        k = int(np.argmax(defect))
        assert_roundoff(
            float(got[k, j] - ref[k, j]),
            scale=float(scale[k, j]),
            n_ops=16,
            dtype="float64",
            label=f"exact_stokes.float64:{problem}:{name}",
        )


@pytest.mark.parametrize("problem", ["solcx", "solkz"])
def test_grad_matches_autodiff(problem):
    """The returned grad u (grad[..., i, j] = d u_i / d x_j) equals jax.jacfwd of the velocity, away from x_jump."""
    sol = PROBLEMS[problem]()
    x = _grid().reshape(-1, 2)
    _, _, g = sol(x)
    auto = jax.vmap(jax.jacfwd(lambda z: sol(z)[0]))(x)
    assert_array_roundoff(g, auto, n_ops=32, dtype="float64", label=f"exact_stokes.grad:{problem}")


@pytest.mark.parametrize("problem", ["solcx", "solkz"])
def test_pressure_zero_mean_by_symmetry(problem):
    """Zero-mean pressure: p is odd under y -> 1 - y (SolCx, cos(pi y)) or x -> 1 - x (SolKz, cos(3 pi x))."""
    sol = PROBLEMS[problem]()
    x = _grid()
    mirror = x.at[..., 1].set(1.0 - x[..., 1]) if problem == "solcx" else x.at[..., 0].set(1.0 - x[..., 0])
    p, pm = sol(x)[1], sol(mirror)[1]
    assert_roundoff(
        float(jnp.max(jnp.abs(p + pm))),
        scale=float(jnp.max(jnp.abs(p))),
        n_ops=32,
        dtype="float64",
        label=f"exact_stokes.mean:{problem}",
    )


def test_viscosity_and_forcing_values():
    """Hand values: SolCx eta = 1 | 1e6 split at x = 1/2 (eta = 1 on the jump); SolKz eta(y = 1) = contrast."""
    cx, kz = solcx_solution(), solkz_solution(1e6)
    pts = jnp.asarray([[0.25, 0.5], [0.5, 0.5], [0.75, 0.5]])
    assert np.array_equal(np.asarray(cx.viscosity(pts)), [1.0, 1.0, 1e6])
    assert_array_roundoff(
        cx.forcing(pts),
        np.array([[0, -np.cos(np.pi / 4)], [0, -np.cos(np.pi / 2)], [0, np.cos(np.pi / 4)]]),
        n_ops=4,
        dtype="float64",
        label="exact_stokes.forcing:solcx",
    )
    ends = kz.viscosity(jnp.asarray([[0.3, 0.0], [0.3, 1.0]]))
    assert_array_roundoff(ends, np.array([1.0, 1e6]), n_ops=8, dtype="float64", label="exact_stokes.eta:solkz")
    f = kz.forcing(jnp.asarray([[0.0, 0.25]]))
    assert_array_roundoff(
        f, np.array([[0.0, -np.sin(0.5)]]), n_ops=4, dtype="float64", label="exact_stokes.forcing:solkz"
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("problem", ["solcx", "solkz"])
def test_shapes_dtype_jit_vmap(problem, dtype):
    """Batch shapes (*pts, 2) -> (*pts, 2), (*pts), (*pts, 2, 2); dtype kept; jit and vmap equal eager."""
    sol = PROBLEMS[problem]()
    x = _grid(dtype)
    u, p, g = sol(x)
    assert u.shape == (7, 7, 2)
    assert p.shape == (7, 7)
    assert g.shape == (7, 7, 2, 2)
    assert sol.viscosity(x).shape == (7, 7)
    assert sol.forcing(x).shape == (7, 7, 2)
    for a in (u, p, g, sol.viscosity(x), sol.forcing(x)):
        assert a.dtype == dtype
    uj, pj, gj = eqx.filter_jit(lambda s, z: s(z))(sol, x)
    uv = jax.vmap(lambda z: sol(z)[0])(x.reshape(-1, 2))
    for a, b in ((uj, u), (pj, p), (gj, g), (uv, u.reshape(-1, 2))):
        assert_array_roundoff(a, b, n_ops=32, dtype=dtype, label=f"exact_stokes.jit:{problem}:{dtype.__name__}")


def test_no_retrace():
    """Repeated jitted evaluations with the same shapes trace once (eqx.debug.assert_max_traces)."""
    sol = solkz_solution()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(z):
        return sol(z)[1]

    run(_grid())
    run(_grid() * 0.5)


def test_int_config_accepted():
    """Integer eta_ratio and contrast are accepted and stored as float (beartype rejects int for float)."""
    a, b = solcx_solution(eta_ratio=1000000, x_jump=0.5), solcx_solution(eta_ratio=1e6)
    assert isinstance(a, StokesExact)
    assert isinstance(a.eta_ratio, float)
    assert_array_roundoff(a(_grid())[0], b(_grid())[0], n_ops=1, dtype="float64", label="exact_stokes.int:solcx")
    k = solkz_solution(contrast=100)
    assert isinstance(k.contrast, float)


def test_isoviscous_solcx_closed_form():
    """eta_ratio = 1: U = sin(pi x)/(4 pi^2) solves the ODE with U = U'' = 0 at both walls, so u_x = U cos(pi y)."""
    sol = solcx_solution(eta_ratio=1)
    x = _grid().reshape(-1, 2)
    want = jnp.sin(jnp.pi * x[:, 0]) * jnp.cos(jnp.pi * x[:, 1]) / (4 * jnp.pi**2)
    assert_array_roundoff(sol(x)[0][:, 0], want, n_ops=32, dtype="float64", label="exact_stokes.isoviscous")


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: solcx_solution(eta_ratio=0.0), "eta_ratio"),
        (lambda: solcx_solution(eta_ratio=-1.0), "eta_ratio"),
        (lambda: solcx_solution(x_jump=0.0), "x_jump"),
        (lambda: solcx_solution(x_jump=1.0), "x_jump"),
        (lambda: solkz_solution(contrast=0.0), "contrast"),
    ],
    ids=["eta_ratio0", "eta_ratio_neg", "x_jump0", "x_jump1", "contrast0"],
)
def test_invalid_config_raises(make, match):
    """eta_ratio <= 0, contrast <= 0 and x_jump outside (0, 1) raise ValueError naming the field."""
    with pytest.raises(ValueError, match=match):
        make()

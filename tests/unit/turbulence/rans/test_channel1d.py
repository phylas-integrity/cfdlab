"""Unit tests of cfdlab.turbulence.rans.channel1d (contract docs/design/phase-10.md sections 2.2, 3.4, 4, 7.1).

Laws checked: the conservative three-point operators are exact for quadratics on any grid (Taylor expansion with
vanishing third derivative), so the discrete Poiseuille profile ``U = Re_tau y (2 - y) / 2`` is an exact discrete
steady state of the laminar channel; flux telescoping with the unit forcing gives the total-stress line
``F_{i+1/2} = 1 - y_{i+1/2}`` at a steady state; the Spalart-Allmaras limit ``nu~ = 0`` makes every turbulence
term exactly zero (Spalart and Allmaras 1992, doi:10.2514/6.1992-439); Taylor's theorem for the implicit
gradient of the steady solve (Kelley and Keyes 1998, doi:10.1137/S0036142996304796). No reference-registry key.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab import registry
from cfdlab.adjoint.steady_ift import model_residual
from cfdlab.adjoint.taylor import select_h0, step_sequence, taylor_remainders
from cfdlab.core.interfaces import AbstractModel
from cfdlab.testing.invariants import LimitModel, PositivityModel
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_positive,
    assert_roundoff,
    assert_taylor_slopes,
    gamma,
)
from cfdlab.turbulence.rans.channel1d import (
    CHANNEL_ROWS,
    N_NEWTON,
    PSEUDO_DTS,
    AbstractChannel1D,
    ChannelGrid,
    ChannelState,
    LaminarChannel1D,
    SAChannel1D,
    channel_params,
    default_guess,
    make_channel,
    newton_atol,
    solve_channel,
)
from cfdlab.turbulence.rans.spalart_allmaras import SpalartAllmaras

pytestmark = pytest.mark.unit

N, BETA, RE = 33, 3.0, 180.0
KEYS = {"rans1d.channel.laminar.be", "rans1d.channel.sa.be"}


def _grid(n=N, beta=BETA):
    return ChannelGrid.make(n, beta)


def _quadratic(y, a=-1.3, b=2.1, e=0.7):
    return a * y * y + b * y + e


def _sa_state(model, params, dtype=jnp.float64):
    """Return a smooth positive SA state: the default guess plus a nu~ bump (not a steady state)."""
    s = default_guess(model, params)
    y = model.grid.y[1:-1]
    q = s.q * (1.0 + 4.0 * y * (2.0 - y))
    return ChannelState(U=s.U.astype(dtype), q=q.astype(dtype))


def _np_ops(y, mu, f):
    """Independent NumPy transcription of D(mu, f) and the three-point d/dy of contract section 2.2."""
    y, mu, f = (np.asarray(a, float) for a in (y, mu, f))
    fl = 0.5 * (mu[1:] + mu[:-1]) * (f[1:] - f[:-1]) / (y[1:] - y[:-1])
    ym = 0.5 * (y[1:] + y[:-1])
    div = (fl[1:] - fl[:-1]) / (ym[1:] - ym[:-1])
    hm, hp = y[1:-1] - y[:-2], y[2:] - y[1:-1]
    ddy = (hm**2 * f[2:] - hp**2 * f[:-2] + (hp**2 - hm**2) * f[1:-1]) / (hm * hp * (hm + hp))
    return fl, div, ddy


def _mags(y, mu, f):
    """Return the summed magnitudes of the cancelling terms of D(mu, f) and d/dy f (round-off scales)."""
    y, mu, f = (np.abs(np.asarray(a, float)) for a in (y, mu, f))
    h = np.diff(y)
    sf = 0.5 * (mu[1:] + mu[:-1]) * (f[1:] + f[:-1]) / h
    dym = np.diff(0.5 * (y[1:] + y[:-1]))
    hm, hp = h[:-1], h[1:]
    sd = (hm**2 * f[2:] + hp**2 * f[:-2] + (hp**2 + hm**2) * f[1:-1]) / (hm * hp * (hm + hp))
    return float(np.max((sf[1:] + sf[:-1]) / dym)), float(np.max(sd))


def _rhs_scale(model, s, p):
    """Return the round-off scale of the SA residual: summed term magnitudes of both equations (float64)."""
    y = np.asarray(model.grid.y, float)
    nu = float(p["nu"])
    uf, qf = np.pad(np.asarray(s.U, float), 1), np.pad(np.asarray(s.q[0], float), 1)
    nut = np.asarray(model.eddy_viscosity(s, p), float)
    gam = (nu + qf) / float(p["coeffs"].sigma)
    _, _, dq = _np_ops(y, gam, qf)
    du = np.asarray(model.grid.ddy(jnp.pad(s.U, 1)), float)
    d = np.minimum(y, 2 - y)[1:-1]
    src = np.asarray(
        SpalartAllmaras().sources(s.q, jnp.asarray(du**2, s.U.dtype), jnp.asarray(d, s.U.dtype), p["nu"], p["coeffs"]),
        float,
    )
    cross = float(p["coeffs"].c_b2) / float(p["coeffs"].sigma) * dq**2
    return max(_mags(y, nu + nut, uf)[0] + 1.0, _mags(y, gam, qf)[0] + float(np.max(np.abs(src) + np.abs(cross))))


def _np_terms(model, s, p):
    """Max |terms| of the residual (flux quotients, forcing 1, |P - D|, |C|), assembled in NumPy."""
    y = np.asarray(model.grid.y)
    nu = float(p["nu"])
    uf = np.pad(np.asarray(s.U), 1)
    nut = np.asarray(model.eddy_viscosity(s, p))
    fl_u, _, du = _np_ops(y, nu + nut, uf)
    dym = np.diff(0.5 * (y[1:] + y[:-1]))
    out = max(float(np.max((np.abs(fl_u[1:]) + np.abs(fl_u[:-1])) / dym)), 1.0)
    if model.nvar:
        c, cl = p["coeffs"], SpalartAllmaras()
        qf = np.pad(np.asarray(s.q[0]), 1)
        d = np.minimum(y, 2 - y)
        fl_q, _, dq = _np_ops(y, (nu + qf) / float(c.sigma), qf)
        src = np.asarray(cl.sources(s.q, jnp.asarray(du**2), jnp.asarray(d[1:-1]), p["nu"], c))
        cross = float(c.c_b2) / float(c.sigma) * dq**2
        div = (np.abs(fl_q[1:]) + np.abs(fl_q[:-1])) / dym
        out = max(out, float(np.max(div)), float(np.max(np.abs(src))), float(np.max(np.abs(cross))))
    return out


# ---------------------------------------------------------------- ChannelGrid


def test_grid_geometry():
    """Section 2.2: n + 1 tanh nodes on [0, 2], symmetric about y = 1, no node on y = 1 (n odd), d = min(y, 2 - y)."""
    g = _grid()
    y = np.asarray(g.y)
    assert y.shape == (N + 1,)
    assert y[0] == 0.0
    assert_roundoff(y[-1] - 2.0, scale=2.0, n_ops=8, dtype="float64", label="grid_upper")
    assert np.all(np.diff(y) > 0)
    assert_array_roundoff(y + y[::-1], np.full_like(y, 2.0), n_ops=8, dtype="float64", label="grid_symmetry")
    assert np.min(np.abs(y - 1.0)) > 0.0
    ym = np.asarray(g.y_mid)
    assert ym.shape == (N,)
    assert_roundoff(ym[(N - 1) // 2] - 1.0, scale=2.0, n_ops=8, dtype="float64", label="grid_mid_on_centreline")
    d = np.asarray(g.wall_distance)
    assert d[0] == 0.0
    assert d[-1] == 0.0
    np.testing.assert_array_equal(d, np.minimum(y, 2.0 - y))
    stretched = np.asarray(g.stretched.coordinates("node")[:, 0])
    np.testing.assert_array_equal(stretched, y)


def test_grid_clusters_at_walls():
    """Tanh map (Vinokur 1983): the first cell is the smallest and the centre cells the largest."""
    dy = np.diff(np.asarray(_grid().y))
    assert dy[0] == np.min(dy)
    assert dy[N // 2] == np.max(dy)


@pytest.mark.parametrize("beta", [1.0, 3.0, 4.5])
def test_operators_exact_for_quadratics(beta):
    """Section 2.2: D(c, f) = 2 a c and d/dy f = 2 a y + b for f = a y^2 + b y + e on any stretched grid."""
    g = _grid(65, beta)
    y = g.y
    f = _quadratic(y)
    c = 0.37
    mu = jnp.full_like(y, c)
    div = g.div_flux(mu, f)
    ddy = g.ddy(f)
    scale, fy_scale = _mags(y, mu, f)
    assert_roundoff(
        float(jnp.max(jnp.abs(div - 2 * -1.3 * c))), scale=scale, n_ops=16, dtype="float64", label="div_quadratic"
    )
    assert_roundoff(
        float(jnp.max(jnp.abs(ddy - (2 * -1.3 * y[1:-1] + 2.1)))),
        scale=fy_scale,
        n_ops=16,
        dtype="float64",
        label="ddy_quadratic",
    )


def test_operators_match_numpy():
    """Section 2.2 formulas with variable mu against an independent NumPy transcription (round-off)."""
    g = _grid()
    y = g.y
    mu = 1.0 + jnp.sin(3.0 * y) ** 2
    f = jnp.cos(2.0 * y) + y**3
    fl, div, ddy = _np_ops(y, mu, f)
    assert_array_roundoff(np.asarray(g.flux(mu, f)), fl, n_ops=8, dtype="float64", label="flux_numpy")
    scale, dscale = _mags(y, mu, f)
    assert_roundoff(
        float(np.max(np.abs(np.asarray(g.div_flux(mu, f)) - div))),
        scale=scale,
        n_ops=16,
        dtype="float64",
        label="div_numpy",
    )
    assert_roundoff(
        float(np.max(np.abs(np.asarray(g.ddy(f)) - ddy))), scale=dscale, n_ops=16, dtype="float64", label="ddy_numpy"
    )


def test_operator_shapes_dtypes_jit_vmap():
    """Shape and dtype contract: (n + 1,) in, (n,) flux, (n - 1,) out; float32 stays float32; jit == eager; vmap."""
    g = _grid()
    for name in ("float32", "float64"):
        dtype = jnp.dtype(name)
        y = g.y.astype(dtype)
        f, mu = _quadratic(y), jnp.ones_like(y)
        sd, sy = _mags(y, mu, f)
        sf = float(jnp.max(jnp.abs(f))) / float(jnp.min(jnp.diff(g.y)))
        for fn, shape, scale in ((g.div_flux, (N - 1,), sd), (g.flux, (N,), sf), (None, (N - 1,), sy)):
            out = g.ddy(f) if fn is None else fn(mu, f)
            jit_out = jax.jit(g.ddy)(f) if fn is None else jax.jit(fn)(mu, f)
            assert out.shape == shape
            assert out.dtype == dtype
            defect = float(jnp.max(jnp.abs(jit_out - out)))
            assert_roundoff(defect, scale=scale, n_ops=16, dtype=name, label=f"op_jit_{name}")
    fs = jnp.stack([_quadratic(g.y, a=a) for a in (1.0, 2.0, 3.0)])
    vm = jax.vmap(g.div_flux, in_axes=(None, 0))(jnp.ones_like(g.y), fs)
    assert vm.shape == (3, N - 1)
    one = g.div_flux(jnp.ones_like(g.y), fs[1])
    vd = float(jnp.max(jnp.abs(vm[1] - one)))
    assert_roundoff(vd, scale=_mags(g.y, jnp.ones_like(g.y), fs[1])[0], n_ops=16, dtype="float64", label="op_vmap")


def test_operators_check_grads():
    """div_flux and ddy are smooth (bilinear and linear) in (mu, f): check_grads order 1, fwd and rev."""
    g = _grid(5, 2.0)
    mu, f = 1.0 + 0.1 * g.y, jnp.sin(g.y)
    check_grads(lambda a, b: g.div_flux(jnp.asarray(a), jnp.asarray(b)), (mu, f), order=1, modes=("fwd", "rev"))
    check_grads(lambda b: g.ddy(jnp.asarray(b)), (f,), order=1, modes=("fwd", "rev"))


@pytest.mark.parametrize(
    ("rule", "kw"),
    [
        ("n_even", {"n": 32, "beta": 3.0}),
        ("n_small", {"n": 1, "beta": 3.0}),
        ("beta", {"n": 33, "beta": 0.0}),
        ("beta_large", {"n": 33, "beta": 11.0}),
    ],
)
def test_invalid_config_raises(rule, kw):
    """ValueError policy (section 2.1): n odd and >= 3, 0 < beta <= 10."""
    field = "n" if rule.startswith("n") else "beta"
    with pytest.raises(ValueError, match=field):
        ChannelGrid.make(**kw)


def test_int_config_accepted():
    """Static float configuration accepts int and coerces with float() (section 2.1)."""
    g = ChannelGrid.make(33, 3)
    assert isinstance(g.beta, float)
    assert g.beta == 3.0
    assert g == ChannelGrid.make(33, 3.0)


# ---------------------------------------------------------------- models


def test_final_classes():
    """Section 3.4: final models implement AbstractChannel1D with the contracted closures and metadata keys."""
    lam, sa = make_channel("laminar", N, BETA), make_channel("sa", N, BETA)
    assert isinstance(lam, LaminarChannel1D)
    assert isinstance(sa, SAChannel1D)
    for m in (lam, sa):
        assert isinstance(m, AbstractChannel1D)
        assert isinstance(m, AbstractModel)
        assert isinstance(m, PositivityModel)
        assert isinstance(m, LimitModel)
        assert not type(m).__abstractmethods__
    assert lam.closure is None
    assert lam.nvar == 0
    assert isinstance(sa.closure, SpalartAllmaras)
    assert sa.nvar == 1
    assert {LaminarChannel1D.metadata.key, SAChannel1D.metadata.key} == KEYS


def _bad_ladder(dts):
    return solve_channel(make_channel("laminar", 5, 2.0), {"nu": jnp.asarray(0.1)}, pseudo_dts=dts)


@pytest.mark.parametrize(
    ("rule", "build"),
    [
        ("kind", lambda: make_channel("kepsilon", N, BETA)),
        ("closure", lambda: LaminarChannel1D(grid=_grid(), closure=SpalartAllmaras())),
        ("closure", lambda: SAChannel1D(grid=_grid(), closure=None)),
        ("re_tau", lambda: channel_params(make_channel("sa", N, BETA), 0.0)),
        ("pseudo_dts", lambda: _bad_ladder(())),
        ("pseudo_dts", lambda: _bad_ladder((1.0, -1.0))),
    ],
    ids=["kind", "laminar_closure", "sa_closure", "re_tau", "ladder_empty", "ladder_negative"],
)
def test_invalid_model_config_raises(rule, build):
    """ValueError policy: unknown kind, wrong closure for the final class, Re_tau <= 0, empty or non-positive ladder."""
    with pytest.raises(ValueError, match=rule):
        build()


def test_params_and_guess():
    """Section 3.4: nu = 1 / Re_tau, default coefficients, guess U = 0.1 Re_tau y (2 - y) / 2 and nu~ = 3 nu."""
    sa = make_channel("sa", N, BETA)
    p = channel_params(sa, RE)
    assert float(p["nu"]) == 1.0 / RE
    assert p["coeffs"] == SpalartAllmaras().default_coefficients()
    assert "coeffs" not in channel_params(make_channel("laminar", N, BETA), RE)
    s = default_guess(sa, p)
    y = np.asarray(sa.grid.y[1:-1])
    assert s.U.shape == (N - 1,)
    assert s.q.shape == (1, N - 1)
    assert_array_roundoff(np.asarray(s.U), 0.1 * RE * y * (2 - y) / 2, n_ops=8, dtype="float64", label="guess_U")
    assert_array_roundoff(np.asarray(s.q[0]), np.full(N - 1, 3.0 / RE), n_ops=4, dtype="float64", label="guess_nut")
    assert default_guess(make_channel("laminar", N, BETA), p).q is None


def test_laminar_poiseuille_is_discrete_steady_state():
    """Exactness for quadratics: nu D(1, U) + 1 = 0 for U = Re_tau y (2 - y) / 2 (scale = summed term magnitudes)."""
    lam = make_channel("laminar", N, BETA)
    p = channel_params(lam, RE)
    y = lam.grid.y[1:-1]
    s = ChannelState(U=RE * y * (2 - y) / 2, q=None)
    r = lam.implicit_rhs(s, 0.0, p)
    assert r.q is None
    np.testing.assert_array_equal(np.asarray(lam.explicit_rhs(s, 0.0, p).U), np.zeros(N - 1))
    scale = _mags(lam.grid.y, np.full(N + 1, 1.0 / RE), np.pad(np.asarray(s.U), 1))[0] + 1.0
    assert_roundoff(float(jnp.max(jnp.abs(r.U))), scale=scale, n_ops=16, dtype="float64", label="poiseuille_rhs")


def test_sa_rhs_matches_numpy_assembly():
    """SA residual = independent NumPy assembly of D, d/dy and the closure's pointwise terms (round-off)."""
    sa = make_channel("sa", N, BETA)
    p = channel_params(sa, RE)
    s = _sa_state(sa, p)
    c, cl, nu = p["coeffs"], SpalartAllmaras(), p["nu"]
    y = np.asarray(sa.grid.y)
    uf, qf = np.pad(np.asarray(s.U), 1), np.pad(np.asarray(s.q[0]), 1)
    _, _, du = _np_ops(y, np.ones_like(y), uf)
    d = np.minimum(y, 2 - y)
    gus, dint = jnp.asarray(du**2), jnp.asarray(d[1:-1])
    nut = np.pad(np.asarray(cl.eddy_viscosity(s.q, gus, dint, nu, c)), 1)
    _, div_u, _ = _np_ops(y, float(nu) + nut, uf)
    gam = (float(nu) + qf) / float(c.sigma)
    _, div_q, dq = _np_ops(y, gam, qf)
    src = np.asarray(cl.sources(s.q, gus, dint, nu, c))[0]
    cross = float(c.c_b2) / float(c.sigma) * dq**2
    r = sa.implicit_rhs(s, 0.0, p)
    su = _mags(y, float(nu) + nut, uf)[0] + 1.0
    err_u = float(np.max(np.abs(np.asarray(r.U) - (div_u + 1))))
    assert_roundoff(err_u, scale=su, n_ops=64, dtype="float64", label="sa_rhs_U")
    sq = _mags(y, gam, qf)[0] + float(np.max(np.abs(src) + np.abs(cross)))
    err_q = float(np.max(np.abs(np.asarray(r.q[0]) - (div_q + src + cross))))
    assert_roundoff(err_q, scale=sq, n_ops=200, dtype="float64", label="sa_rhs_q")


def test_eddy_viscosity_walls_and_positive_parts():
    """nu_t = 0 exactly at both walls (Dirichlet nu~ = 0), interior nu~ f_v1; positive_parts = q^T; laminar nu_t = 0."""
    sa = make_channel("sa", N, BETA)
    p = channel_params(sa, RE)
    s = _sa_state(sa, p)
    nut = sa.eddy_viscosity(s, p)
    assert nut.shape == (N + 1,)
    assert float(nut[0]) == 0.0
    assert float(nut[-1]) == 0.0
    assert_positive(np.asarray(nut[1:-1]), scale=float(jnp.max(nut)), label="sa_nut_interior")
    np.testing.assert_array_equal(np.asarray(sa.positive_parts(s)), np.asarray(s.q.T))
    lam = make_channel("laminar", N, BETA)
    np.testing.assert_array_equal(np.asarray(lam.eddy_viscosity(default_guess(lam, p), p)), np.zeros(N + 1))
    assert lam.positive_parts(default_guess(lam, p)).shape == (N - 1, 0)


def test_coefficients_from_params():
    """params["coeffs"] overrides the defaults: c_b1 -> 0 removes production (sources change)."""
    sa = make_channel("sa", N, BETA)
    p = channel_params(sa, RE)
    s = _sa_state(sa, p)
    q_default = sa.implicit_rhs(s, 0.0, {"nu": p["nu"]}).q
    np.testing.assert_array_equal(np.asarray(q_default), np.asarray(sa.implicit_rhs(s, 0.0, p).q))
    p0 = {**p, "coeffs": eqx.tree_at(lambda c: c.c_b1, p["coeffs"], jnp.asarray(0.0))}
    assert float(jnp.max(jnp.abs(sa.implicit_rhs(s, 0.0, p0).q - q_default))) > 0.0


def test_sa_limit_terms_vanish_exactly():
    """Section 7.1 limit: nu~ = 0 gives a zero nu~ tendency and nu_t = 0 bitwise, and U obeys the laminar residual."""
    sa, lam = make_channel("sa", N, BETA), make_channel("laminar", N, BETA)
    p = channel_params(sa, RE)
    s = default_guess(sa, p)
    s0 = ChannelState(U=s.U, q=jnp.zeros_like(s.q))
    r = sa.implicit_rhs(s0, 0.0, p)
    np.testing.assert_array_equal(np.asarray(r.q), np.zeros((1, N - 1)))
    np.testing.assert_array_equal(np.asarray(sa.eddy_viscosity(s0, p)), np.zeros(N + 1))
    r_lam = lam.implicit_rhs(ChannelState(U=s.U, q=None), 0.0, {"nu": p["nu"]})
    np.testing.assert_array_equal(np.asarray(r.U), np.asarray(r_lam.U))


def test_limits_specs():
    """LimitModel (section 7.1): SA has one nu~ -> 0 spec reducing to LaminarChannel1D; laminar has none."""
    sa = make_channel("sa", N, BETA)
    (spec,) = sa.limits()
    assert isinstance(spec.reduced.model, LaminarChannel1D)
    assert spec.reduced.model.grid == sa.grid
    np.testing.assert_array_equal(np.asarray(spec.state0.q), np.zeros((1, N - 1)))
    proj = spec.project(spec.state0)
    assert proj.q is None
    np.testing.assert_array_equal(np.asarray(proj.U), np.asarray(spec.state0.U))
    m = 2 * (N - 1)
    assert spec.n_ops == N_NEWTON * (sa.residual_ops() + m**3) == sa.ops_per_step()
    assert make_channel("laminar", N, BETA).limits() == ()


def test_model_bookkeeping():
    """conserved_totals empty, ops_per_step = 8 (100 M + M^3), max_stable_dt the explicit diffusion limit."""
    for kind, nvar in (("laminar", 0), ("sa", 1)):
        m = make_channel(kind, N, BETA)
        p = channel_params(m, RE)
        s = default_guess(m, p)
        assert m.conserved_totals(s).shape == (0,)
        big_m = (1 + nvar) * (N - 1)
        assert m.n_unknowns == big_m
        assert m.ops_per_step() == N_NEWTON * (100 * big_m + big_m**3)
        dy = np.diff(np.asarray(m.grid.y))
        gmax = 1.0 / RE if nvar == 0 else (1.0 / RE + 3.0 / RE) / float(p["coeffs"].sigma)
        want = float(np.min(dy**2)) / (2 * gmax)
        assert_roundoff(float(m.max_stable_dt(s, p)) - want, scale=want, n_ops=8, dtype="float64", label="dt_D")


def test_rhs_dtype_jit_vmap_no_retrace():
    """float32 stays float32; jit == eager; vmap over states; one trace for repeated calls (eqx.debug)."""
    sa = make_channel("sa", N, BETA)
    p = channel_params(sa, RE)
    for name in ("float32", "float64"):
        dtype = jnp.dtype(name)
        s = _sa_state(sa, p, dtype)
        pd = jax.tree.map(lambda a, dt=dtype: a.astype(dt), p)
        r = sa.implicit_rhs(s, 0.0, pd)
        assert r.U.dtype == dtype
        assert r.q.dtype == dtype
        rj = jax.jit(sa.implicit_rhs)(s, 0.0, pd)
        scale = _rhs_scale(sa, s, pd)
        for a, b in ((rj.U, r.U), (rj.q, r.q)):
            defect = float(jnp.max(jnp.abs(a - b)))
            assert_roundoff(defect, scale=scale, n_ops=200, dtype=name, label=f"rhs_jit_{name}")
    s = _sa_state(sa, p)
    batch = jax.tree.map(lambda a: jnp.stack([a, 1.1 * a]), s)
    vb = jax.vmap(lambda x: sa.implicit_rhs(x, 0.0, p))(batch)
    assert vb.U.shape == (2, N - 1)
    assert vb.q.shape == (2, 1, N - 1)
    one = sa.implicit_rhs(s, 0.0, p)
    assert_array_roundoff(np.asarray(vb.q[0]), np.asarray(one.q), n_ops=200, dtype="float64", label="vmap_rhs")

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(x):
        return sa.implicit_rhs(x, 0.0, p)

    f(s)
    f(ChannelState(U=1.01 * s.U, q=1.01 * s.q))


def test_rhs_check_grads():
    """The SA residual is smooth at a positive state away from the switches: check_grads order 1, fwd and rev."""
    sa = make_channel("sa", 5, 2.0)
    p = channel_params(sa, RE)
    s = _sa_state(sa, p)

    def rhs(u, q):
        return sa.implicit_rhs(ChannelState(jnp.asarray(u), jnp.asarray(q)), 0.0, p)

    check_grads(rhs, (s.U, s.q), order=1, modes=("fwd", "rev"))


# ---------------------------------------------------------------- atol, solve


def test_newton_atol_formula():
    """Atol = 2^floor(log2(10 gamma(100 M) max |terms|)) at the guess (section 3.4), terms assembled in NumPy."""
    sa = make_channel("sa", N, BETA)
    p = channel_params(sa, RE)
    s = default_guess(sa, p)
    terms = _np_terms(sa, s, p)
    raw = 10.0 * gamma(sa.residual_ops(), "float64") * terms
    assert newton_atol(sa, s, p) == 2.0 ** np.floor(np.log2(raw))
    lam = make_channel("laminar", N, BETA)
    raw_lam = 10.0 * gamma(lam.residual_ops(), "float64") * _np_terms(lam, default_guess(lam, p), p)
    assert newton_atol(lam, default_guess(lam, p), {"nu": p["nu"]}) == 2.0 ** np.floor(np.log2(raw_lam))


def _stress_defect(model, s, p):
    """Max |F_{i+1/2} - (1 - y_{i+1/2})| on y < 1 and its scale max (|F| + |1 - y_m|) (total-stress line)."""
    fl = model.grid.flux(p["nu"] + model.eddy_viscosity(s, p), jnp.pad(s.U, 1))
    line = 1.0 - model.grid.y_mid
    half = model.grid.n // 2
    return float(jnp.max(jnp.abs(fl - line)[:half])), float(jnp.max(jnp.abs(fl) + jnp.abs(line)))


def test_solve_channel_laminar_is_poiseuille():
    """Laminar steady solve from the default guess equals U = Re_tau y (2 - y) / 2 at round-off (exact discretely)."""
    lam = make_channel("laminar", N, BETA)
    p = channel_params(lam, RE)
    s = solve_channel(lam, p)
    y = np.asarray(lam.grid.y[1:-1])
    assert s.q is None
    assert_array_roundoff(
        np.asarray(s.U), RE * y * (2 - y) / 2, n_ops=8 * (N - 1), dtype="float64", label="laminar_poiseuille"
    )


def test_solve_channel_sa_converges():
    """SA steady solve at Re_tau = 180: residual below atol, nu~ > 0, total-stress line at round-off, F = 0 at y = 1."""
    sa = make_channel("sa", N, BETA)
    p = channel_params(sa, RE)
    s = solve_channel(sa, p)
    r = model_residual(sa)(s, p)
    res = max(float(jnp.max(jnp.abs(r.U))), float(jnp.max(jnp.abs(r.q))))
    atol = newton_atol(sa, default_guess(sa, p), p)
    print(
        f"sa n={N}: residual {res:.3e} atol {atol:.3e} U_c {float(s.U[(N - 1) // 2]):.6f} min nu~ "
        f"{float(jnp.min(s.q)):.3e}"
    )
    assert_positive([atol - res], scale=atol, label="sa_residual_below_atol")
    assert_positive(np.asarray(s.q), scale=float(jnp.max(s.q)), label="sa_steady_nu_tilde")
    defect, scale = _stress_defect(sa, s, p)
    print(f"total-stress defect {defect:.3e} scale {scale:.3g}")
    assert_roundoff(defect, scale=scale, n_ops=8 * (N - 1), dtype="float64", label="sa_total_stress")
    fl = sa.grid.flux(p["nu"] + sa.eddy_viscosity(s, p), jnp.pad(s.U, 1))
    assert_roundoff(float(fl[N // 2]), scale=scale, n_ops=8 * (N - 1), dtype="float64", label="sa_mid_flux")


def test_solve_channel_taylor_ift():
    """Taylor's theorem for the IFT gradient of J(c_b1) = mean U of the steady SA channel (select_h0 start rule)."""
    sa = make_channel("sa", N, BETA)
    p = channel_params(sa, RE)
    c0 = p["coeffs"]

    def j(x):
        c = eqx.tree_at(lambda k: k.c_b1, c0, x[0])
        return jnp.mean(solve_channel(sa, {**p, "coeffs": c}).U)

    x0 = jnp.asarray([float(c0.c_b1)])
    d = jnp.asarray([float(c0.c_b1)])  # relative direction (P10-C05 rule d_i = c_i z_i with z = 1)
    dj = float(jnp.vdot(jax.grad(j)(x0), d))
    _, fwd = jax.jvp(j, (x0,), (d,))
    assert_roundoff(
        float(fwd) - dj, scale=abs(dj), n_ops=4 * (2 * (N - 1)) ** 2, dtype="float64", label="sa_jvp_vs_vjp"
    )
    h0 = select_h0(j, x0, d, dj)
    rec = taylor_remainders(j, x0, d, dj, step_sequence(h0))
    print(f"IFT Taylor: J0 {rec.j0:.6f} dJ {dj:.5g} h0 {h0:g} ratio {rec.start_ratio:.3g} r1 {rec.r1}")
    assert_positive([rec.start_ratio - 10.0], scale=10.0, label="sa_ift_start_ratio")
    assert_taylor_slopes(rec.hs, rec.r0, rec.r1, scale=abs(rec.j0), label="sa_ift_taylor")


# ---------------------------------------------------------------- registry rows


def test_channel_rows_are_the_expected_set():
    """Section 4: the family-rans channel rows (key prefix rans1d.channel.) are exactly the step-7 keys, once each."""
    keys = [e.metadata.key for e in registry.select(family="rans") if e.metadata.key.startswith("rans1d.channel.")]
    assert sorted(keys) == sorted(KEYS)
    assert sorted(e.metadata.key for e in CHANNEL_ROWS) == sorted(KEYS)
    assert sum(1 for e in registry.ALL if e.metadata.key in KEYS) == 2


@pytest.mark.parametrize("entry", CHANNEL_ROWS, ids=lambda e: e.metadata.key)
def test_channel_row_metadata_and_smoke(entry):
    """Section 4 row table: tags, orders, AD modes, invariants, DOIs; smoke case of the contracted size runs finite."""
    md = entry.metadata
    assert md.family == "rans"
    assert md.equations == "rans1d_channel"
    modes = {"rans1d.channel.laminar.be": {"jvp", "vjp_implicit"}, "rans1d.channel.sa.be": {"jvp"}}  # amendment 13
    assert md.ad_modes == frozenset(modes[md.key])
    assert md.space_order == 2
    assert md.time_order == 1
    assert md.dtypes_verified == frozenset({"float64"})
    want = {"rans1d.channel.laminar.be": {"steady_state"}, "rans1d.channel.sa.be": {"positivity", "limits"}}
    assert md.invariants == frozenset(want[md.key])
    assert "10.1137/S0036142996304796" in md.references
    assert isinstance(entry.factory(), AbstractChannel1D)
    case = entry.smoke_case()
    assert case.model.grid == ChannelGrid.make(33, 3.0)
    assert case.dt == 1e-2
    assert case.n_steps == (4 if md.key.endswith("laminar.be") else 8)
    assert float(case.params["nu"]) == 1.0 / 180.0
    assert np.isfinite(float(case.objective(case.state0)))
    assert_roundoff(
        float(case.objective(case.state0)) - float(jnp.mean(case.state0.U)),
        scale=1.0,
        n_ops=1,
        dtype="float64",
        label="objective_mean_U",
    )


def test_pseudo_ladder_preregistered():
    """Section 3.4: PSEUDO_DTS = geomspace(1e-3, 1e3, 40), N_NEWTON = 8."""
    np.testing.assert_array_equal(np.asarray(PSEUDO_DTS), np.geomspace(1e-3, 1e3, 40))
    assert N_NEWTON == 8

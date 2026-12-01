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
from cfdlab.testing.invariants import LimitModel, PositivityModel, run_case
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
    SST_PSEUDO_DTS,
    AbstractChannel1D,
    ChannelGrid,
    ChannelState,
    LaminarChannel1D,
    SAChannel1D,
    SSTChannel1D,
    channel_params,
    default_guess,
    make_channel,
    newton_atol,
    solve_channel,
)
from cfdlab.turbulence.rans.k_omega_sst import _CD_FLOOR, KOmegaSST
from cfdlab.turbulence.rans.spalart_allmaras import SpalartAllmaras

pytestmark = pytest.mark.unit

N, BETA, RE = 33, 3.0, 180.0
KEYS = {"rans1d.channel.laminar.be", "rans1d.channel.sa.be", "rans1d.channel.sst.be"}
SST_N, SST_RE, SST_DT = 65, 178.12, 1e-5  # amendment 14 smoke case (the spike's converged case)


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
    assert {LaminarChannel1D.metadata.key, SAChannel1D.metadata.key, SSTChannel1D.metadata.key} == KEYS


def _bad_ladder(dts):
    return solve_channel(make_channel("laminar", 5, 2.0), {"nu": jnp.asarray(0.1)}, pseudo_dts=dts)


@pytest.mark.parametrize(
    ("rule", "build"),
    [
        ("kind", lambda: make_channel("kepsilon", N, BETA)),
        ("closure", lambda: LaminarChannel1D(grid=_grid(), closure=SpalartAllmaras())),
        ("closure", lambda: SAChannel1D(grid=_grid(), closure=None)),
        ("closure", lambda: SSTChannel1D(grid=_grid(), closure=KOmegaSST("outer"))),
        ("closure", lambda: SSTChannel1D(grid=_grid(), closure=SpalartAllmaras())),
        ("re_tau", lambda: channel_params(make_channel("sa", N, BETA), 0.0)),
        ("pseudo_dts", lambda: _bad_ladder(())),
        ("pseudo_dts", lambda: _bad_ladder((1.0, -1.0))),
    ],
    ids=[
        "kind",
        "laminar_closure",
        "sa_closure",
        "sst_blend",
        "sst_closure",
        "re_tau",
        "ladder_empty",
        "ladder_negative",
    ],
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
    """Section 4: the family-rans channel rows (key prefix rans1d.channel.) are exactly the step 7 and 8 keys, once."""
    keys = [e.metadata.key for e in registry.select(family="rans") if e.metadata.key.startswith("rans1d.channel.")]
    assert sorted(keys) == sorted(KEYS)
    assert sorted(e.metadata.key for e in CHANNEL_ROWS) == sorted(KEYS)
    assert sum(1 for e in registry.ALL if e.metadata.key in KEYS) == 3


_ROW_PARAMS = [
    pytest.param(e, id=e.metadata.key, marks=(pytest.mark.slow,) if e.metadata.key.endswith("sst.be") else ())
    for e in CHANNEL_ROWS
]  # the SST row case measured 23.3 s loaded (compile of the n = 65 smoke solve)


@pytest.mark.parametrize("entry", _ROW_PARAMS)
def test_channel_row_metadata_and_smoke(entry):
    """Section 4 row table: tags, orders, AD modes, invariants, DOIs; smoke case of the contracted size runs finite."""
    md = entry.metadata
    assert md.family == "rans"
    assert md.equations == "rans1d_channel"
    modes = {
        "rans1d.channel.laminar.be": {"jvp", "vjp_implicit"},
        "rans1d.channel.sa.be": {"jvp"},  # amendment 13
        "rans1d.channel.sst.be": {"jvp"},  # amendment 16
    }
    assert md.ad_modes == frozenset(modes[md.key])
    assert md.space_order == 2
    assert md.time_order == 1
    assert md.dtypes_verified == frozenset({"float64"})
    want = {
        "rans1d.channel.laminar.be": {"steady_state"},
        "rans1d.channel.sa.be": {"positivity", "limits"},
        "rans1d.channel.sst.be": {"positivity"},  # amendment 16
    }
    assert md.invariants == frozenset(want[md.key])
    assert "10.1137/S0036142996304796" in md.references
    assert isinstance(entry.factory(), AbstractChannel1D)
    case = entry.smoke_case()
    sst = md.key.endswith("sst.be")
    assert case.model.grid == ChannelGrid.make(SST_N if sst else 33, 3.0)
    assert case.dt == (SST_DT if sst else 1e-2)  # amendment 14: the SST ladder starts at 1e-5
    assert case.n_steps == (4 if md.key.endswith("laminar.be") else 8)
    assert float(case.params["nu"]) == 1.0 / (SST_RE if sst else 180.0)
    assert np.isfinite(float(case.objective(case.state0)))
    assert_roundoff(
        float(case.objective(case.state0)) - float(jnp.mean(case.state0.U)),
        scale=1.0,
        n_ops=1,
        dtype="float64",
        label="objective_mean_U",
    )


def test_pseudo_ladder_preregistered():
    """Section 3.4: PSEUDO_DTS = geomspace(1e-3, 1e3, 40), N_NEWTON = 8; amendment 14: SST ladder from 1e-5."""
    np.testing.assert_array_equal(np.asarray(PSEUDO_DTS), np.geomspace(1e-3, 1e3, 40))
    np.testing.assert_array_equal(np.asarray(SST_PSEUDO_DTS), np.geomspace(1e-5, 1e3, 40))
    assert LaminarChannel1D.pseudo_dts == PSEUDO_DTS
    assert SAChannel1D.pseudo_dts == PSEUDO_DTS
    assert SSTChannel1D.pseudo_dts == SST_PSEUDO_DTS
    assert N_NEWTON == 8


# ---------------------------------------------------------------- SST channel (step 8, amendments 2, 3, 14)


def _sst(n=N, beta=BETA):
    return make_channel("sst", n, beta)


def _sst_state(model, params, dtype=jnp.float64):
    """Return a smooth positive SST state: the default guess with k and omega bumps (not a steady state)."""
    s = default_guess(model, params)
    y = model.grid.y[1:-1]
    bump = 1.0 + 4.0 * y * (2.0 - y)
    q = jnp.stack([s.q[0] * bump, s.q[1] * (2.0 + jnp.cos(3.0 * y))])
    return ChannelState(U=s.U.astype(dtype), q=q.astype(dtype))


def _sst_np(model, s, p):
    """Independent assembly of the SST residual: NumPy stencils, the closure's pointwise terms (section 2.2).

    Walls: ``k = 0``, ``omega = 60 nu / (beta_1 d_1^2)`` and ``Gamma = nu`` (``nu_t = 0`` at ``k = 0``). Returns the
    momentum and closure residuals and their round-off scales (summed term magnitudes).
    """
    c, cl, nu = p["coeffs"], KOmegaSST("wall"), float(p["nu"])
    y = np.asarray(model.grid.y, float)
    ow = 60.0 * nu / (float(c.beta_1) * y[1] ** 2)
    uf = np.pad(np.asarray(s.U, float), 1)
    kf = np.pad(np.asarray(s.q[0], float), 1)
    wf = np.pad(np.asarray(s.q[1], float), 1, constant_values=ow)
    _, _, du = _np_ops(y, np.ones_like(y), uf)
    _, _, dk = _np_ops(y, np.ones_like(y), kf)
    _, _, dw = _np_ops(y, np.ones_like(y), wf)
    d = np.minimum(y, 2 - y)[1:-1]
    gus, dq, dd = jnp.asarray(du**2), jnp.asarray(np.stack([dk, dw])), jnp.asarray(d)
    nut = np.pad(np.asarray(cl.eddy_viscosity(s.q, gus, dd, p["nu"], c), float), 1)
    gam_in = np.asarray(cl.diffusivities(s.q, dd, p["nu"], c, dq=dq, grad_u_sq=gus), float)
    gam = np.concatenate([np.full((2, 1), nu), gam_in, np.full((2, 1), nu)], axis=1)
    src = np.asarray(cl.sources(s.q, gus, dd, p["nu"], c, dq=dq), float)
    cross = np.asarray(cl.cross_terms(s.q, dq, dd, p["nu"], c), float)
    _, div_u, _ = _np_ops(y, nu + nut, uf)
    rq, sq = [], []
    for i, f in enumerate((kf, wf)):
        _, div, _ = _np_ops(y, gam[i], f)
        rq.append(div + src[i] + cross[i])
        sq.append(_mags(y, gam[i], f)[0] + float(np.max(np.abs(src[i]) + np.abs(cross[i]))))
    return div_u + 1.0, np.stack(rq), _mags(y, nu + nut, uf)[0] + 1.0, max(sq)


def test_sst_final_class():
    """Section 3.4: SSTChannel1D implements AbstractChannel1D with KOmegaSST("wall"), two variables, both protocols."""
    m = _sst()
    assert isinstance(m, SSTChannel1D)
    assert isinstance(m, AbstractChannel1D)
    assert isinstance(m, PositivityModel)
    assert isinstance(m, LimitModel)
    assert not type(m).__abstractmethods__
    assert isinstance(m.closure, KOmegaSST)
    assert m.closure.blend == "wall"
    assert m.nvar == 2
    assert m.n_unknowns == 3 * (N - 1)
    assert SSTChannel1D.metadata.key == "rans1d.channel.sst.be"


def test_sst_params_guess_and_wall_value():
    """Section 3.4 guess k = 1e-2, omega = k / nu; section 2.2 wall omega = 10 * 6 nu / (beta_1 d_1^2) (TMR SST)."""
    m = _sst()
    p = channel_params(m, RE)
    assert p["coeffs"] == KOmegaSST("wall").default_coefficients()
    s = default_guess(m, p)
    y = np.asarray(m.grid.y)
    assert s.q.shape == (2, N - 1)
    assert_array_roundoff(
        np.asarray(s.U), 0.1 * RE * y[1:-1] * (2 - y[1:-1]) / 2, n_ops=8, dtype="float64", label="g_U"
    )
    np.testing.assert_array_equal(np.asarray(s.q[0]), np.full(N - 1, 1e-2))
    assert_array_roundoff(np.asarray(s.q[1]), np.full(N - 1, 1e-2 * RE), n_ops=2, dtype="float64", label="g_omega")
    want = 60.0 / RE / (0.075 * y[1] ** 2)
    got = float(m.omega_wall(p["nu"], p["coeffs"]))
    assert_roundoff(got - want, scale=want, n_ops=8, dtype="float64", label="omega_wall")


def test_sst_rhs_matches_numpy_assembly():
    """SST residual = independent NumPy assembly of D, d/dy, the wall values and the closure's pointwise terms."""
    m = _sst()
    p = channel_params(m, RE)
    s = _sst_state(m, p)
    ru, rq, su, sq = _sst_np(m, s, p)
    r = m.implicit_rhs(s, 0.0, p)
    assert r.q.shape == (2, N - 1)
    assert_roundoff(float(np.max(np.abs(np.asarray(r.U) - ru))), scale=su, n_ops=64, dtype="float64", label="sst_U")
    assert_roundoff(float(np.max(np.abs(np.asarray(r.q) - rq))), scale=sq, n_ops=400, dtype="float64", label="sst_q")


def test_sst_eddy_viscosity_walls_and_positive_parts():
    """P10-C03 SST part: k_wall = 0 gives nu_t = 0 at both walls exactly; interior nu_t > 0; positive_parts = q^T."""
    m = _sst()
    p = channel_params(m, RE)
    s = _sst_state(m, p)
    nut = m.eddy_viscosity(s, p)
    assert nut.shape == (N + 1,)
    assert float(nut[0]) == 0.0
    assert float(nut[-1]) == 0.0
    assert_positive(np.asarray(nut[1:-1]), scale=float(jnp.max(nut)), label="sst_nut_interior")
    np.testing.assert_array_equal(np.asarray(m.positive_parts(s)), np.asarray(s.q.T))


@pytest.mark.slow  # measured 15.9 to 60.8 s on the loaded laptop
def test_sst_limit_terms_vanish_exactly():
    """Section 7.1 SST limit: k = 0 gives nu_t = 0 and a zero k tendency bitwise; U obeys the laminar residual.

    ``nu_t = a_1 k / max(a_1 omega, S F2)`` and the k source ``P_k - beta_star k omega`` carry the factor ``k``; the
    Newton Jacobian at ``k = 0`` is finite (the backward Euler steps of the limit check solve with it).
    """
    m, lam = _sst(), make_channel("laminar", N, BETA)
    p = channel_params(m, RE)
    s = default_guess(m, p)
    s0 = ChannelState(U=s.U, q=s.q.at[0].set(0.0))
    r = m.implicit_rhs(s0, 0.0, p)
    np.testing.assert_array_equal(np.asarray(r.q[0]), np.zeros(N - 1))
    np.testing.assert_array_equal(np.asarray(m.eddy_viscosity(s0, p)), np.zeros(N + 1))
    r_lam = lam.implicit_rhs(ChannelState(U=s.U, q=None), 0.0, {"nu": p["nu"]})
    np.testing.assert_array_equal(np.asarray(r.U), np.asarray(r_lam.U))
    jac = jax.jacfwd(lambda x: m.implicit_rhs(x, 0.0, p))(s0)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(jac))


def test_sst_limits_spec():
    """Amendment 16: the SST row drops its limits claim, so limits() is empty (still a LimitModel)."""
    m = make_channel("sst", SST_N, BETA)
    assert m.limits() == ()
    assert "limits" not in SSTChannel1D.metadata.invariants


def _sst_gamma_in(m, s, p):
    """Interior SST diffusivities from the closure with NumPy-assembled dq (wall omega) and (dU/dy)^2."""
    c, nu = p["coeffs"], float(p["nu"])
    y = np.asarray(m.grid.y)
    ow = 60.0 * nu / (float(c.beta_1) * y[1] ** 2)
    kf, wf = np.pad(np.asarray(s.q[0]), 1), np.pad(np.asarray(s.q[1]), 1, constant_values=ow)
    dq = jnp.asarray(np.stack([_np_ops(y, np.ones_like(y), f)[2] for f in (kf, wf)]))
    du = _np_ops(y, np.ones_like(y), np.pad(np.asarray(s.U), 1))[2]
    gus, dd = jnp.asarray(du**2), jnp.asarray(np.minimum(y, 2 - y)[1:-1])
    return np.asarray(KOmegaSST("wall").diffusivities(s.q, dd, p["nu"], c, dq=dq, grad_u_sq=gus)), dq, gus, dd


def test_sst_bookkeeping():
    """conserved_totals empty; ops_per_step = 8 (100 M + M^3), M = 3 m; max_stable_dt = min dy^2 / (2 max Gamma)."""
    m = _sst()
    p = channel_params(m, RE)
    s = _sst_state(m, p)
    assert m.conserved_totals(s).shape == (0,)
    big_m = 3 * (N - 1)
    assert m.ops_per_step() == N_NEWTON * (100 * big_m + big_m**3)
    nu = float(p["nu"])
    gmax = max(float(np.max(nu + np.asarray(m.eddy_viscosity(s, p)))), float(np.max(_sst_gamma_in(m, s, p)[0])), nu)
    dy = np.diff(np.asarray(m.grid.y))
    want = float(np.min(dy**2)) / (2 * gmax)
    assert_roundoff(float(m.max_stable_dt(s, p)) - want, scale=want, n_ops=8, dtype="float64", label="sst_dt_D")


@pytest.mark.slow  # measured 15.9 to 60.8 s on the loaded laptop
def test_sst_rhs_dtype_jit_vmap_no_retrace():
    """float32 stays float32; jit == eager; vmap over states; one trace for repeated calls (eqx.debug)."""
    m = _sst()
    p = channel_params(m, RE)
    for name in ("float32", "float64"):
        dtype = jnp.dtype(name)
        s = _sst_state(m, p, dtype)
        pd = jax.tree.map(lambda a, dt=dtype: a.astype(dt), p)
        r = m.implicit_rhs(s, 0.0, pd)
        assert r.U.dtype == dtype
        assert r.q.dtype == dtype
        rj = jax.jit(m.implicit_rhs)(s, 0.0, pd)
        _, _, su, sq = _sst_np(m, s, pd)
        for a, b, scale in ((rj.U, r.U, su), (rj.q, r.q, sq)):
            defect = float(jnp.max(jnp.abs(a - b)))
            assert_roundoff(defect, scale=scale, n_ops=400, dtype=name, label=f"sst_rhs_jit_{name}")
    s = _sst_state(m, p)
    batch = jax.tree.map(lambda a: jnp.stack([a, 1.1 * a]), s)
    vb = jax.vmap(lambda x: m.implicit_rhs(x, 0.0, p))(batch)
    assert vb.q.shape == (2, 2, N - 1)
    one = m.implicit_rhs(s, 0.0, p)
    _, _, _, sq = _sst_np(m, s, p)
    assert_roundoff(float(jnp.max(jnp.abs(vb.q[0] - one.q))), scale=sq, n_ops=400, dtype="float64", label="sst_vmap")

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(x):
        return m.implicit_rhs(x, 0.0, p)

    f(s)
    f(ChannelState(U=1.01 * s.U, q=1.01 * s.q))


@pytest.mark.slow  # measured 15.9 to 60.8 s on the loaded laptop
def test_sst_rhs_check_grads():
    """The SST residual is smooth at a positive state away from its switches: check_grads order 1, fwd and rev."""
    m = _sst(5, 2.0)
    p = channel_params(m, RE)
    s = _sst_state(m, p)

    def rhs(u, q):
        return m.implicit_rhs(ChannelState(jnp.asarray(u), jnp.asarray(q)), 0.0, p)

    check_grads(rhs, (s.U, s.q), order=1, modes=("fwd", "rev"))


def test_sst_newton_atol_formula():
    """Atol = 2^floor(log2(10 gamma(100 M) max |terms|)) with the SST terms (wall omega, Gamma = nu at the walls)."""
    m = _sst()
    p = channel_params(m, RE)
    s = default_guess(m, p)
    c, cl, nu = p["coeffs"], KOmegaSST("wall"), float(p["nu"])
    y = np.asarray(m.grid.y)
    dym = np.diff(0.5 * (y[1:] + y[:-1]))
    uf = np.pad(np.asarray(s.U), 1)
    nut = np.asarray(m.eddy_viscosity(s, p))
    fl_u, _, _ = _np_ops(y, nu + nut, uf)
    terms = [max(float(np.max((np.abs(fl_u[1:]) + np.abs(fl_u[:-1])) / dym)), 1.0)]
    ow = 60.0 * nu / (float(c.beta_1) * y[1] ** 2)
    kf, wf = np.pad(np.asarray(s.q[0]), 1), np.pad(np.asarray(s.q[1]), 1, constant_values=ow)
    gam_in, dq, gus, dd = _sst_gamma_in(m, s, p)
    for i, f in enumerate((kf, wf)):
        fl, _, _ = _np_ops(y, np.concatenate([[nu], gam_in[i], [nu]]), f)
        terms.append(float(np.max((np.abs(fl[1:]) + np.abs(fl[:-1])) / dym)))
    terms.append(float(np.max(np.abs(np.asarray(cl.sources(s.q, gus, dd, p["nu"], c, dq=dq))))))
    terms.append(float(np.max(np.abs(np.asarray(cl.cross_terms(s.q, dq, dd, p["nu"], c))))))
    raw = 10.0 * gamma(m.residual_ops(), "float64") * max(terms)
    assert newton_atol(m, s, p) == 2.0 ** np.floor(np.log2(raw))


def _rel_gap(a, b):
    """Relative distance ``|a - b| / (|a| + |b|)`` of the two arguments of a min or max (0 at a tie)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.abs(a - b) / (np.abs(a) + np.abs(b))


@pytest.mark.slow  # measured 16.5 s loaded
def test_sst_switch_margins_on_smoke_run():
    """Section 6: no SST min/max sits on a tie over the smoke run (F1, F2 arguments, CD_kw floor, stress limiter).

    Measured at the smoke state and after every backward Euler step of the registry smoke case; each relative
    margin ``|a - b| / (|a| + |b|)`` must be strictly positive (a tie needs equality in float64).
    """
    case = registry.get("rans1d.channel.sst.be").smoke_case()
    m, p = case.model, case.params
    c, nu = p["coeffs"], float(p["nu"])
    y = np.asarray(m.grid.y)
    d = np.minimum(y, 2 - y)[1:-1]
    s, gaps = case.state0, {"arg2": [], "arg1_inner": [], "arg1_outer": [], "cd_floor": [], "limiter": []}
    for step in range(case.n_steps + 1):
        if step:
            s = run_case(case, state0=s, n_steps=1)
        k, w = np.asarray(s.q[0]), np.asarray(s.q[1])
        _, dq, gus, _ = _sst_gamma_in(m, s, p)
        dk, dw = np.asarray(dq)
        bs, sw2 = float(c.beta_star), float(c.sigma_w2)
        a2, b2 = 2 * np.sqrt(k) / (bs * w * d), 500 * nu / (d**2 * w)
        cd_raw = 2 * sw2 * dk * dw / w
        cd = np.maximum(cd_raw, _CD_FLOOR)  # Menter 1994 model constant (CD_kw floor)
        inner = np.maximum(a2 / 2, b2)
        f2 = np.tanh(np.maximum(a2, b2) ** 2)
        gaps["arg2"].append(_rel_gap(a2, b2))
        gaps["arg1_inner"].append(_rel_gap(a2 / 2, b2))
        gaps["arg1_outer"].append(_rel_gap(inner, 4 * sw2 * k / (cd * d**2)))
        gaps["cd_floor"].append(_rel_gap(cd_raw, _CD_FLOOR))
        gaps["limiter"].append(_rel_gap(float(c.a_1) * w, np.sqrt(np.asarray(gus)) * f2))
    for name, g in gaps.items():
        print(f"sst {name}: min relative margin {float(np.min(g)):.3e}")
        assert_positive(np.concatenate(g), scale=1.0, label=f"sst_switch_{name}")


@pytest.mark.slow
def test_solve_channel_sst_converges():
    """SST steady solve, Re_tau 178.12, n 65 (amendment 14): residual below atol, k, omega > 0, total-stress line."""
    m = make_channel("sst", SST_N, BETA)
    p = channel_params(m, SST_RE)
    s = solve_channel(m, p)
    r = model_residual(m)(s, p)
    res = max(float(jnp.max(jnp.abs(r.U))), float(jnp.max(jnp.abs(r.q))))
    atol = newton_atol(m, default_guess(m, p), p)
    uc = float(s.U[(SST_N - 1) // 2])
    print(f"sst n={SST_N}: residual {res:.3e} atol {atol:.3e} U_c {uc:.6f} min k {float(jnp.min(s.q[0])):.3e}")
    assert_positive([atol - res], scale=atol, label="sst_residual_below_atol")
    assert_positive(np.asarray(s.q), scale=float(jnp.max(s.q)), label="sst_steady_k_omega")
    defect, scale = _stress_defect(m, s, p)
    print(f"total-stress defect {defect:.3e} scale {scale:.3g}")
    assert_roundoff(defect, scale=scale, n_ops=8 * (SST_N - 1), dtype="float64", label="sst_total_stress")
    fl = m.grid.flux(p["nu"] + m.eddy_viscosity(s, p), jnp.pad(s.U, 1))
    assert_roundoff(float(fl[SST_N // 2]), scale=scale, n_ops=8 * (SST_N - 1), dtype="float64", label="sst_mid_flux")

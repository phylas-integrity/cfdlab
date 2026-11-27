"""Unit tests of cfdlab.incompressible.simple (contract docs/design/phase-05.md sections 4.8, 8 and 10).

SIMPLE (Patankar and Spalding 1972, doi:10.1016/0017-9310(72)90054-3) and SIMPLEC (van Doormaal and Raithby
1984, doi:10.1080/01495728408961817) on the collocated Rhie-Chow model: hand fixed point (uniform flow), the
discrete steady equations at convergence on the forced Taylor-Green case (Taylor and Green 1937,
doi:10.1098/rspa.1937.0036), the Krylov solver path, the declared absence of AD modes, and the D4 checklist
(dtype, jit, vmap, retracing, invalid configuration). The forced case builds its own right-hand side
(amendment 9): ``params["force"] = 2 nu (sin x cos y, -cos x sin y)`` at the cell centres.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.incompressible.collocated import make_collocated
from cfdlab.incompressible.simple import SIMPLE, SteadyResult
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.krylov import CG, GMRES
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

TWO_PI = 2.0 * math.pi
F64 = jnp.float64
NU = 0.2  # amendment 11: stable forced Taylor-Green fixed point
TOL = 1.0e-10  # requested SIMPLE iteration tolerance (solver configuration, not an assertion tolerance)
GMRES_ATOL = 1.0e-13  # requested Krylov tolerances (solver configuration)
CG_RTOL = 1.0e-12
KRYLOV_ZERO = 0.0


def _simple(variant="simple", relax=(0.7, 0.3), tol=TOL, max_iter=400, krylov=False):
    if krylov:
        mom = GMRES(rtol=KRYLOV_ZERO, atol=GMRES_ATOL, max_steps=400)
        pres = CG(rtol=CG_RTOL, atol=KRYLOV_ZERO, max_steps=2000)
    else:
        mom, pres = DenseLU(throw=False), DenseLU(throw=False)
    return SIMPLE(
        variant=variant,
        relax_u=relax[0],
        relax_p=relax[1],
        momentum_solver=mom,
        pressure_solver=pres,
        tol=tol,
        max_iter=max_iter,
    )


def _forced_tg(n=16, dtype=F64):
    """Model, start state (Taylor-Green cells, exact face fluxes, zero pressure) and forced params."""
    m = make_collocated(shape=(n, n))
    c = m.grid.coordinates("cell").astype(dtype)
    x, y = c[..., 0], c[..., 1]
    h = m.grid.spacing[0]
    u, v = jnp.sin(x) * jnp.cos(y), -jnp.cos(x) * jnp.sin(y)
    fe = jnp.sin(x + h / 2) * jnp.cos(y)
    fn = -jnp.cos(x) * jnp.sin(y + h / 2)
    params = {"nu": NU, "force": (2 * NU * u, 2 * NU * v)}
    return m, (u, v, jnp.zeros_like(u), fe, fn), params


def _residuals(m, s, params):
    """Unrelaxed steady momentum residuals and the face-flux divergence of a state."""
    u, v, p, fe, fn = s
    op, _ = m.momentum_operator((fe, fn), params)
    gx, gy = m.central_gradient(p)
    fx, fy = params["force"]
    h = m.grid.spacing
    div = (fe - jnp.roll(fe, 1, 0)) / h[0] + (fn - jnp.roll(fn, 1, 1)) / h[1]
    return op.mv(u) + gx - fx, op.mv(v) + gy - fy, div


def test_uniform_flow_is_a_fixed_point():
    """Hand case: uniform (U, V), constant p, F = (U, V), no force solve the discrete steady equations exactly."""
    m = make_collocated(shape=(8, 8))
    one = jnp.ones(m.grid.shape)
    s0 = (0.6 * one, -0.3 * one, 2.0 * one, 0.6 * one, -0.3 * one)
    params = {"nu": NU}
    res = _simple(max_iter=1).solve(m, s0, params)
    assert isinstance(res, SteadyResult)
    assert int(res.iterations) == 1
    h = m.grid.spacing[0]
    # scale: a_P |u| + |grad p| terms, a_P = 4 nu / h^2
    scale = 4 * NU / h**2 + 2.0 / h
    assert_roundoff(float(res.residual), scale=scale, n_ops=40, dtype=F64, label="uniform_residual")
    assert bool(res.converged)
    for a, b in zip(res.state, s0, strict=True):
        assert_array_roundoff(a, b, n_ops=40, dtype=F64, label="uniform_state")


@pytest.mark.parametrize("variant", ["simple", "simplec"])
def test_forced_taylor_green_converges_to_discrete_steady_state(variant):
    """At convergence the state solves A(F) u + grad_c p = f, div F = 0, F = RC(u, p, 1/a_P) (fixed point)."""
    m, s0, params = _forced_tg()
    res = _simple(variant).solve(m, s0, params)
    assert bool(res.converged)
    assert float(res.residual) <= TOL
    ru, rv, div = _residuals(m, res.state, params)
    recomputed = max(float(jnp.max(jnp.abs(a))) for a in (ru, rv, div))
    h = m.grid.spacing[0]
    scale = 4 * NU / h**2 + 4.0 / h  # summed magnitudes of a_P u, the convective and the gradient terms
    assert_roundoff(abs(recomputed - float(res.residual)), scale=scale, n_ops=40, dtype=F64, label="residual_report")
    assert int(res.iterations) < 400


def test_krylov_path_converges():
    """GMRES momentum and CG pressure solves reach the same discrete steady equations (residual below tol)."""
    m, s0, params = _forced_tg()
    res = _simple(krylov=True).solve(m, s0, params)
    assert bool(res.converged)
    ru, rv, div = _residuals(m, res.state, params)
    assert max(float(jnp.max(jnp.abs(a))) for a in (ru, rv, div)) <= TOL


def test_simple_raises_under_ad():
    """SIMPLE declares ad_modes = {'none'}: jax.jvp and jax.grad raise ValueError naming ad_modes (section 8)."""
    m, s0, params = _forced_tg(8)
    solver = _simple(max_iter=3)

    def objective(nu):
        return jnp.sum(solver.solve(m, s0, {**params, "nu": nu}).state[0] ** 2)

    with pytest.raises(ValueError, match="ad_modes"):
        jax.jvp(objective, (jnp.asarray(NU),), (jnp.asarray(1.0),))
    with pytest.raises(ValueError, match="ad_modes"):
        jax.grad(objective)(jnp.asarray(NU))
    with pytest.raises(ValueError, match="ad_modes"):
        jax.grad(lambda u: jnp.sum(solver.solve(m, (u, *s0[1:]), params).state[0]))(s0[0])


BAD = {
    "relax_u_zero": ({"relax_u": 0.0}, "relax_u"),
    "relax_u_above_one": ({"relax_u": 1.5}, "relax_u"),
    "relax_p_zero": ({"relax_p": 0.0}, "relax_p"),
    "relax_p_above_one": ({"relax_p": 1.01}, "relax_p"),
    "tol_nonpositive": ({"tol": 0.0}, "tol"),
    "max_iter_zero": ({"max_iter": 0}, "max_iter"),
}


@pytest.mark.parametrize("rule", list(BAD))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules of SIMPLE.__check_init__: relaxations in (0, 1], tol > 0, max_iter >= 1."""
    kwargs = {
        "variant": "simple",
        "relax_u": 0.7,
        "relax_p": 0.3,
        "momentum_solver": DenseLU(throw=False),
        "pressure_solver": DenseLU(throw=False),
        "tol": TOL,
        "max_iter": 10,
    }
    change, match = BAD[rule]
    kwargs.update(change)
    with pytest.raises(ValueError, match=match):
        SIMPLE(**kwargs)


def test_state_shape_raises():
    """A start state whose arrays are not of shape grid.shape raises ValueError (model shape rule)."""
    m, _, _ = _forced_tg(8)
    params = {"nu": NU}
    bad = tuple(jnp.zeros((8, 7)) for _ in range(5))
    with pytest.raises(ValueError, match="must have shape"):
        _simple(max_iter=2).solve(m, bad, params)


def test_float32_preserved_and_jit_matches_eager():
    """Dtype contract: a float32 start state gives a float32 result; jit and eager agree to round-off."""
    m, s32, params = _forced_tg(8, jnp.float32)
    res32 = _simple(max_iter=5).solve(m, s32, params)
    assert all(a.dtype == jnp.float32 for a in res32.state)
    assert res32.residual.dtype == jnp.float32
    m, s0, params = _forced_tg(8)
    solver = _simple(max_iter=20)
    eager = solver.solve(m, s0, params)
    jitted = eqx.filter_jit(solver.solve)(m, s0, params)
    assert int(eager.iterations) == int(jitted.iterations) == 20
    for a, b in zip(jitted.state, eager.state, strict=True):
        assert_array_roundoff(a, b, n_ops=20 * 400, dtype=F64, label="simple_jit_eager")


def test_vmap_matches_loop():
    """Batching over forcing amplitudes with jax.vmap equals the per-case loop (shape contract under vmap)."""
    m, s0, params = _forced_tg(8)
    solver = _simple(max_iter=15)
    amps = jnp.asarray([0.5, 1.0])

    def run(a):
        fx, fy = params["force"]
        return solver.solve(m, s0, {"nu": NU, "force": (a * fx, a * fy)}).state

    out = jax.vmap(run)(amps)
    assert all(o.shape == (2, 8, 8) for o in out)
    for k in range(2):
        ref = run(amps[k])
        for c in range(5):
            assert_array_roundoff(out[c][k], ref[c], n_ops=15 * 400, dtype=F64, label="simple_vmap")


def test_no_retracing():
    """Repeated jitted solves with the same shapes and dtypes trace once."""
    m, s0, params = _forced_tg(8)
    solver = _simple(max_iter=3)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(state, nu):
        return solver.solve(m, state, {**params, "nu": nu}).residual

    for k in range(3):
        run(s0, jnp.asarray(NU + 0.01 * k))
    assert np.isfinite(float(run(s0, jnp.asarray(NU))))

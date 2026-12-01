"""Limits of the RANS channel closures: ``nu_t -> 0`` recovers the laminar channel (criterion P10-C03).

A RANS closure must reduce to the laminar equations when its turbulence variable vanishes: every Spalart-Allmaras
term carries a factor ``nu~`` (``nu_t = nu~ f_v1``, production ``c_b1 S~ nu~``, destruction ``c_w1 f_w (nu~ / d)^2``,
cross term ``c_b2 / sigma (dnu~/dy)^2``), so ``nu~ = 0`` is an exact invariant set on which the SA channel is the
laminar channel. The laminar channel's steady state is plane Poiseuille flow, which the three-point conservative
scheme reproduces exactly (both operators are exact for quadratics, contract section 2.2). Near a wall
``nu~ -> kappa u_tau y`` and ``f_v1 ~ chi^3 / c_v1^3``, so ``nu_t ~ y^4``.

The contract is docs/design/phase-10.md section 8 P10-C03 with the Phase 10 amendments: the SA and SST rows are
``jvp`` only (amendments 13 and 16; no derivative is used here) and the SST row claims positivity only, its
``limits`` claim dropped (amendment 16), so this file covers SA and laminar. The SST ``nu_t`` wall test of the
contract is not included (amendment 16 scope; reported at the step). Derived references only (rule 1, no key).

References
----------
- Spalart, P. R. and Allmaras, S. R. (1992). A one-equation turbulence model for aerodynamic flows. AIAA paper
  92-0439. doi:10.2514/6.1992-439
- Pope, S. B. (2000). Turbulent Flows, section 7.1 (laminar channel limit). doi:10.1017/CBO9780511840531
- Kelley, C. T. and Keyes, D. E. (1998). Convergence analysis of pseudo-transient continuation. SIAM Journal on
  Numerical Analysis 35(2), 508-523. doi:10.1137/S0036142996304796
"""

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.adjoint.steady_ift import model_residual
from cfdlab.core.interfaces import SolverEntry
from cfdlab.testing.invariants import CATALOG, LimitModel, run_case
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_positive
from cfdlab.turbulence.rans.channel1d import (
    ChannelState,
    LaminarChannel1D,
    SAChannel1D,
    channel_params,
    default_guess,
    make_channel,
    newton_atol,
    solve_channel,
)
from cfdlab.verification.exact.incompressible import poiseuille

pytestmark = pytest.mark.unit

SA_KEY = "rans1d.channel.sa.be"
SST_KEY = "rans1d.channel.sst.be"
LIMIT_KEYS = (SA_KEY,)
LIMIT_ENTRIES = tuple(registry.get(k) for k in LIMIT_KEYS)
RE_TAU = 180.0
N_LAM = 33
N_WALL = 129
BETA = 3.0
N_NEAR_WALL = 4


def _poiseuille_nodes(y: np.ndarray, nu: float) -> np.ndarray:
    """Return ``U(y) = y (2 - y) / (2 nu)`` from ``verification.exact.incompressible.poiseuille``.

    That function is plane Poiseuille flow between walls ``y' = 0`` and ``y' = 1`` with viscosity ``nu'`` and body
    force ``G``: ``u = G y' (1 - y') / (2 nu')``. The channel spans ``y in [0, 2]`` (half height 1) with unit
    forcing, ``nu U'' + 1 = 0``; with ``y' = y / 2`` the equation reads ``(nu / 4) U_{y'y'} + 1 = 0``, so
    ``nu' = nu / 4`` and ``G = 1`` give ``u = 2 y' (1 - y') / nu = y (2 - y) / (2 nu) = Re_tau y (2 - y) / 2``.
    """
    yy = jnp.asarray(y)
    u, _, _ = poiseuille(jnp.zeros_like(yy), yy / 2.0, 0.0, {"nu": jnp.asarray(nu / 4.0), "force": (1.0, 0.0)})
    return np.asarray(u, float)


def test_limits_rows_are_the_expected_set() -> None:
    """Registry claim set: only the SA channel row claims ``limits`` among the ``rans`` rows (amendment 16).

    The SST row claims positivity only (its ``k = 0`` limit is a measured limitation); the laminar row is the
    reduced model. The parametrization of ``test_limits_catalog`` is the same key set.
    """
    claimed = {e.metadata.key for e in registry.select(family="rans", invariant="limits")}
    assert claimed == set(LIMIT_KEYS)
    assert "limits" not in registry.get(SST_KEY).metadata.invariants
    assert {e.metadata.key for e in LIMIT_ENTRIES} == {SA_KEY}


@pytest.mark.slow  # measured 27.7 s on the loaded laptop
@pytest.mark.parametrize("entry", LIMIT_ENTRIES, ids=list(LIMIT_KEYS))
def test_limits_catalog(entry: SolverEntry) -> None:
    """Laminar limit ``nu~ = 0`` (Spalart and Allmaras 1992): the full model equals the laminar model at round-off.

    ``CATALOG["limits"](entry, entry.smoke_case())``: per spec, ``assert_array_roundoff(project(full), reduced,
    n_ops = n_steps * spec.n_ops)``. The defect is also measured here for the record (expected 0 to round-off:
    every turbulence term is multiplied by an exact zero).
    """
    case = entry.smoke_case()
    CATALOG["limits"](entry, case)
    model = case.model
    assert isinstance(model, LimitModel)
    for spec in model.limits():
        a = spec.project(run_case(case, state0=spec.state0))
        b = run_case(spec.reduced, state0=spec.project(spec.state0), dt=case.dt, n_steps=case.n_steps)
        defect = float(np.max(np.abs(np.asarray(a.U) - np.asarray(b.U))))
        scale = float(jnp.max(jnp.abs(b.U)))
        print(
            f"{entry.metadata.key} limit {spec.name}: max |defect| {defect:.3e}, scale {scale:.4g}"
            f", n_ops {case.n_steps * spec.n_ops}"
        )


def test_laminar_limit_reproduces_poiseuille() -> None:
    """Laminar channel steady state is plane Poiseuille flow (Pope 2000, section 7.1), exact on any grid.

    ``solve_channel(LaminarChannel1D, Re_tau = 180, n = 33, beta = 3)`` against
    ``verification.exact.incompressible.poiseuille`` at the interior nodes (mapping in ``_poiseuille_nodes``:
    ``y' = y / 2``, ``nu' = nu / 4``, ``G = 1``). Both operators are exact for quadratics, so
    ``assert_array_roundoff(U, U_exact, n_ops = 8 m)`` with the helper's scale ``max |U_exact|`` (``Re_tau / 2``).
    """
    lam = make_channel("laminar", N_LAM, BETA)
    assert isinstance(lam, LaminarChannel1D)
    p = channel_params(lam, RE_TAU)
    s = solve_channel(lam, p)
    assert s.q is None
    y = np.asarray(lam.grid.y, float)[1:-1]
    exact = _poiseuille_nodes(y, float(p["nu"]))
    m = N_LAM - 1
    print(
        f"laminar n={N_LAM}: max |U - U_exact| {float(np.max(np.abs(np.asarray(s.U) - exact))):.3e}, scale "
        f"{float(np.max(np.abs(exact))):.4g}"
    )
    assert_array_roundoff(np.asarray(s.U), exact, n_ops=8 * m, dtype="float64", label="laminar_poiseuille_limit")


@pytest.mark.slow  # measured 31.3 s on the loaded laptop
def test_sa_limit_steady_is_poiseuille() -> None:
    """SA channel from the ``nu~ = 0`` limit state solved to steady state is Poiseuille flow (Spalart-Allmaras 1992).

    ``nu~ = 0`` is invariant (every SA term carries ``nu~``), so the steady solve from ``(U_guess, nu~ = 0)`` at
    ``Re_tau = 180``, ``n = 33`` keeps ``nu~ = 0`` exactly and its ``U`` equals the Poiseuille profile at round-off
    (``assert_array_roundoff``, ``n_ops = 8 m``): the limit holds for the steady solve, not only for the smoke steps.
    """
    sa = make_channel("sa", N_LAM, BETA)
    assert isinstance(sa, SAChannel1D)
    p = channel_params(sa, RE_TAU)
    g = default_guess(sa, p)
    assert g.q is not None
    s = solve_channel(sa, p, guess=ChannelState(U=g.U, q=jnp.zeros_like(g.q)))
    assert s.q is not None
    y = np.asarray(sa.grid.y, float)[1:-1]
    exact = _poiseuille_nodes(y, float(p["nu"]))
    print(
        f"sa limit n={N_LAM}: max |nu~| {float(jnp.max(jnp.abs(s.q))):.3e}, max |U - U_exact| "
        f"{float(np.max(np.abs(np.asarray(s.U) - exact))):.3e}"
    )
    np.testing.assert_array_equal(np.asarray(s.q), np.zeros_like(np.asarray(s.q)))
    assert_array_roundoff(np.asarray(s.U), exact, n_ops=8 * (N_LAM - 1), dtype="float64", label="sa_limit_steady")


@pytest.mark.slow  # measured 74.4 s on the loaded laptop
def test_sa_nu_t_vanishes_at_wall() -> None:
    """Near-wall behaviour of SA: ``nu_t = 0`` at the walls and ``nu_t ~ y^4`` (Spalart and Allmaras 1992).

    Converged SA channel at ``Re_tau = 180``, ``n = 129``, ``beta = 3`` (residual below the Newton ``atol``):
    ``eddy_viscosity`` at both wall nodes equals 0 exactly; over the first 4 interior nodes of each wall (wall
    distance ``d_j``), ``assert_convergence_order(d_j, nu_t_j, expected = 4, reference_abs = max nu_t,
    n_ops_hint = 16)``. Derived: ``nu~ -> kappa u_tau y`` and ``f_v1 ~ chi^3 / c_v1^3`` give ``nu_t ~ y^4``.
    """
    sa = make_channel("sa", N_WALL, BETA)
    p = channel_params(sa, RE_TAU)
    s = solve_channel(sa, p)
    r = model_residual(sa)(s, p)
    assert r.q is not None
    res = max(float(jnp.max(jnp.abs(r.U))), float(jnp.max(jnp.abs(r.q))))
    atol = newton_atol(sa, default_guess(sa, p), p)
    assert_positive([atol - res], scale=atol, label="sa_wall_residual_below_atol")
    nut = np.asarray(sa.eddy_viscosity(s, p), float)
    assert nut[0] == 0.0
    assert nut[-1] == 0.0
    d = np.asarray(sa.grid.wall_distance, float)
    ref = float(np.max(nut))
    sides = {"lower": slice(1, 1 + N_NEAR_WALL), "upper": slice(-1 - N_NEAR_WALL, -1)}
    for side, sl in sides.items():
        dj, nj = d[sl], nut[sl]
        slopes = np.diff(np.log(nj)) / np.diff(np.log(dj))
        print(
            f"sa n={N_WALL} {side}: residual {res:.3e} atol {atol:.3e}, d {dj.tolist()}, nu_t {nj.tolist()}, "
            f"local slopes {np.round(slopes, 4).tolist()}, max nu_t {ref:.4e}"
        )
        assert_convergence_order(
            dj, nj, expected=4.0, reference_abs=ref, n_ops_hint=16, dtype="float64", label=f"sa_nu_t_y4_{side}"
        )

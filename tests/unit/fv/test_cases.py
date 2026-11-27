"""Unit tests of `cfdlab.fv.cases`, contract docs/design/phase-03.md sections 6.3 and 8.

Case builders of the registered finite-volume rows: CFL step dt = cfl h / max |lambda| (Courant, Friedrichs and
Lewy), SSPRK3 (Shu and Osher 1988), the weighted quadratic QoI J(u0) = (1/n) sum_i w_i u_i(T)[0]^2.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab import registry
from cfdlab.bc.ghost import Extrapolate, Periodic
from cfdlab.core.interfaces import Case
from cfdlab.fv import cases as C
from cfdlab.fv import models as M
from cfdlab.fv.laws import Euler1D
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.fixtures import RK4, Identity
from cfdlab.testing.invariants import run_case
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.unit

LAW = {"advection1d": {"a": 1.0}, "burgers1d": {}, "euler1d": {"gamma": 1.4}}
EXPECTED_RECON = {
    "AdvectionRusanovWENO5Z": {"eps": 1e-40, "q": 1},
    "BurgersHLLWENO5JS": {"eps": 1e-6},
    "EulerHLLCWENO5Z": {"eps": 1e-40, "q": 1},
}


@pytest.mark.parametrize("cls", M.FV1D_MODELS, ids=lambda c: c.__name__)
def test_make_model_builds_row(cls):
    """make_model wires the row's components: grid halo = reconstruction halo, GhostBC order 2, fixed params."""
    m = C.make_model(cls, n=12, boundary="periodic", lower=-1.0, upper=2.0, **LAW[cls.metadata.equations])
    assert type(m) is cls
    g = m.scheme.grid
    assert (g.shape, g.lower, g.upper, g.halo) == ((12,), (-1.0,), (2.0,), m.scheme.reconstruction.halo)
    assert m.scheme.bc.order == 2
    assert all(isinstance(r, Periodic) for pair in m.scheme.bc.rules for r in pair)
    for k, v in EXPECTED_RECON.get(cls.__name__, {}).items():
        assert getattr(m.scheme.reconstruction, k) == v
    if cls.components.entropy_fix == "harten":
        assert m.scheme.flux.delta == C.HARTEN_DELTA == 0.5


def test_make_model_extrapolate_sides():
    """boundary='extrapolate' puts the transmissive Extrapolate rule on both sides (Toro 2009, chapter 6)."""
    m = C.make_model(M.EulerRusanovPC, n=8, boundary="extrapolate", gamma=1.4)
    assert all(isinstance(r, Extrapolate) for pair in m.scheme.bc.rules for r in pair)
    assert m.scheme.law.gamma == 1.4


INVALID = {
    "missing_law_param": lambda: C.make_model(M.AdvectionRusanovPC, n=8, boundary="periodic"),
    "extra_law_param": lambda: C.make_model(M.BurgersRusanovPC, n=8, boundary="periodic", a=1.0),
    "law_value": lambda: C.make_model(M.EulerRusanovPC, n=8, boundary="periodic", gamma=1.0),
    "riemann_n": lambda: C.riemann_case(M.BurgersRusanovPC, *_burgers_lr(), n=7, x0=0.5, t_end=0.1, cfl=0.5),
    "riemann_t_end": lambda: C.riemann_case(M.BurgersRusanovPC, *_burgers_lr(), n=8, x0=0.5, t_end=0.0, cfl=0.5),
    "riemann_cfl_zero": lambda: C.riemann_case(M.BurgersRusanovPC, *_burgers_lr(), n=8, x0=0.5, t_end=0.1, cfl=0.0),
    "riemann_cfl_above_one": lambda: C.riemann_case(
        M.BurgersRusanovPC, *_burgers_lr(), n=8, x0=0.5, t_end=0.1, cfl=1.5
    ),
    "riemann_state_shape": lambda: C.riemann_case(
        M.EulerRusanovPC, jnp.ones(2), jnp.ones(2), n=8, x0=0.5, t_end=0.1, cfl=0.5, gamma=1.4
    ),
    "objective_n_steps": lambda: C.fv_objective(_adv(), SSPRK3(), 0.01, 0, {}, checkpoint_inner=False),
    "objective_dt": lambda: C.fv_objective(_adv(), SSPRK3(), 0.0, 4, {}, checkpoint_inner=False),
    "unrolled_not_fv": lambda: C.unrolled_objective(Case(Identity(), RK4(), jnp.ones(3), {}, 0.1, 4, jnp.sum)),
}


def _burgers_lr():
    return jnp.array([1.0]), jnp.array([0.0])


def _adv(n=8):
    return C.make_model(M.AdvectionRusanovPC, n=n, boundary="periodic", a=1.0)


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Contract section 2.3 ValueError rules of make_model, riemann_case, fv_objective and unrolled_objective."""
    with pytest.raises(ValueError, match=r"\S"):
        INVALID[rule]()


def _centers(n):
    return (np.arange(n) + 0.5) / n


def test_smoke_case_advection_hand_values():
    """Smoke case: 64 periodic cells, dt = 0.5 h / |a| = 1/128 (CFL 0.5), 16 SSPRK3 steps, amended advection data."""
    case = C.smoke_case(M.AdvectionRusanovPC)
    assert (case.n_steps, case.params, type(case.stepper)) == (16, {}, SSPRK3)
    assert isinstance(case.dt, float)
    assert case.dt == 1.0 / 128
    x = _centers(64)
    u = 1.0 + np.sin(2 * np.pi * x + 0.3) + 0.25 * np.cos(6 * np.pi * x + 1.1)
    assert case.state0.shape == (64, 1)
    assert_array_roundoff(case.state0[:, 0], u, n_ops=10, dtype="float64", label="advection smoke data")


def test_smoke_case_euler_dt_and_data():
    """Euler smoke data (rho, v, p) of section 6.3 and dt = 0.5 h / max_i (|v_i| + c_i), c = sqrt(gamma p/rho)."""
    case = C.smoke_case(M.EulerHLLCMUSCLSuperbee)
    x = _centers(64)
    rho = 1 + 0.2 * np.sin(2 * np.pi * x + 0.3) + 0.05 * np.cos(6 * np.pi * x + 1.1)
    v = 0.5 + 0.1 * np.sin(4 * np.pi * x + 0.7)
    p = 1 + 0.1 * np.cos(2 * np.pi * x + 2.0)
    w = Euler1D(1.4).to_primitive(case.state0)
    assert_array_roundoff(w, np.stack([rho, v, p], -1), n_ops=20, dtype="float64", label="euler smoke data")
    dt = 0.5 / 64 / float(np.max(np.abs(v) + np.sqrt(1.4 * p / rho)))
    assert_roundoff(case.dt - dt, scale=dt, n_ops=20, dtype="float64", label="euler smoke dt")


def test_burgers_smoke_data():
    """Burgers smoke data 0.5 + 0.16 sin(2 pi x + 0.3) + 0.04 cos(6 pi x + 1.1); dt = 0.5 h / max |u|."""
    case = C.smoke_case(M.BurgersHLLWENO5JS)
    x = _centers(64)
    u = 0.5 + 0.16 * np.sin(2 * np.pi * x + 0.3) + 0.04 * np.cos(6 * np.pi * x + 1.1)
    assert_array_roundoff(case.state0[:, 0], u, n_ops=10, dtype="float64", label="burgers smoke data")
    dt = 0.5 / 64 / float(np.max(np.abs(u)))
    assert_roundoff(case.dt - dt, scale=dt, n_ops=10, dtype="float64", label="burgers smoke dt")


def test_objective_free_stream_hand_value():
    """Free stream: a constant state c is exact for every consistent flux, so J = c^2 (1/n) sum_i (1 + i/n)."""
    model = _adv(8)
    for checkpoint in (False, True):
        J = C.fv_objective(model, SSPRK3(), 0.01, 4, {}, checkpoint_inner=checkpoint)
        val = J(jnp.full((8, 1), 2.0))
        assert val.shape == ()
        assert_roundoff(float(val) - 5.75, scale=5.75, n_ops=4 * model.ops_per_step(), dtype="float64", label="J")


def test_objective_matches_direct_rollout():
    """case.objective equals the QoI of a direct 16-step integrate rollout; unrolled equals checkpointed."""
    case = C.smoke_case(M.EulerHLLCWENO5Z)
    s = run_case(case)
    w = 1.0 + jnp.arange(64) / 64
    direct = float(jnp.sum(w * s[:, 0] ** 2) / 64)
    n_ops = case.n_steps * case.model.ops_per_step()
    ck, un = float(case.objective(case.state0)), float(C.unrolled_objective(case)(case.state0))
    assert_roundoff(ck - direct, scale=direct, n_ops=n_ops, dtype="float64", label="checkpointed vs direct")
    assert_roundoff(un - direct, scale=direct, n_ops=n_ops, dtype="float64", label="unrolled vs direct")


def test_objective_step_count_not_multiple_of_four():
    """n_steps = 6 uses gcd(6, 4) = 2 snapshots of 3 steps: same value as a direct 6-step rollout."""
    case = C.smoke_case(M.BurgersRusanovPC)
    J = C.fv_objective(case.model, case.stepper, case.dt, 6, case.params, checkpoint_inner=True)
    s = run_case(case, n_steps=6)
    w = 1.0 + jnp.arange(64) / 64
    direct = float(jnp.sum(w * s[:, 0] ** 2) / 64)
    n_ops = 6 * case.model.ops_per_step()
    assert_roundoff(float(J(case.state0)) - direct, scale=direct, n_ops=n_ops, dtype="float64", label="n_steps 6")


def test_checkpointed_and_unrolled_gradients_agree():
    """Reverse mode through integrate: checkpointed and unrolled gradients agree at round-off (PC advection)."""
    case = require_ad_mode(registry.get(M.AdvectionRusanovPC.metadata.key), "vjp_checkpointed")
    g_ck = jax.grad(case.objective)(case.state0)
    g_un = jax.grad(C.unrolled_objective(case))(case.state0)
    assert g_ck.shape == case.state0.shape
    n_ops = case.n_steps * case.model.ops_per_step()
    assert_array_roundoff(g_un, g_ck, n_ops=n_ops, dtype="float64", label="grad unrolled vs checkpointed")


def test_check_grads_objective():
    """Finite-difference check of jvp and vjp of the smoke objective (linear advection, Rusanov PC: smooth in u0)."""
    case = require_ad_mode(registry.get(M.AdvectionRusanovPC.metadata.key), "vjp_checkpointed")
    check_grads(lambda u: case.objective(jnp.asarray(u)), (case.state0,), order=1, modes=["fwd", "rev"])


def test_riemann_case_burgers_hand_values():
    """Burgers step u_L = 1, u_R = 0 at x0 = 0.5, n = 8: dt0 = 0.5 h / 1 = 1/16, n_steps = ceil(0.2 * 16) = 4."""
    case = C.riemann_case(M.BurgersRusanovPC, *_burgers_lr(), n=8, x0=0.5, t_end=0.2, cfl=0.5)
    assert case.state0[:, 0].tolist() == [1.0] * 4 + [0.0] * 4
    assert case.n_steps == 4
    assert_roundoff(case.dt - 0.05, scale=0.05, n_ops=4, dtype="float64", label="riemann dt")
    assert_roundoff(case.dt * case.n_steps - 0.2, scale=0.2, n_ops=4, dtype="float64", label="t_end")
    assert all(isinstance(r, Extrapolate) for pair in case.model.scheme.bc.rules for r in pair)
    assert np.isfinite(float(case.objective(case.state0)))


def test_riemann_case_exact_cell_average():
    """x0 inside cell 4 (a quarter of its width from the left face): average 0.25 u_L + 0.75 u_R = 0.25."""
    case = C.riemann_case(M.BurgersRusanovPC, *_burgers_lr(), n=8, x0=0.5 + 0.25 / 8, t_end=0.1, cfl=0.5)
    got = np.asarray(case.state0[:, 0])
    want = np.array([1, 1, 1, 1, 0.25, 0, 0, 0])
    assert_array_roundoff(got, want, n_ops=4, dtype="float64", label="cell average")


def test_riemann_case_euler_primitive_input():
    """Euler left/right are primitive (rho, v, p): Sod left (1, 0, 1) has E = p/(gamma - 1) = 2.5; n_steps ceil."""
    left, right = jnp.array([1.0, 0.0, 1.0]), jnp.array([0.125, 0.0, 0.1])
    case = C.riemann_case(M.EulerHLLCMUSCLSuperbee, left, right, n=16, x0=0.5, t_end=0.2, cfl=0.9, gamma=1.4)
    assert_array_roundoff(case.state0[0], np.array([1.0, 0.0, 2.5]), n_ops=4, dtype="float64", label="left")
    assert_array_roundoff(case.state0[-1], np.array([0.125, 0.0, 0.25]), n_ops=4, dtype="float64", label="right")
    dt0 = 0.9 / 16 / math.sqrt(1.4)
    assert case.n_steps == math.ceil(0.2 / dt0)
    assert case.dt <= dt0


def test_jit_eager_and_float32():
    """Jit equals eager for the objective (n_ops 4 ops_per_step); float32 input stays float32."""
    model = _adv(8)
    J = C.fv_objective(model, SSPRK3(), 0.02, 4, {}, checkpoint_inner=True)
    for dtype in ("float64", "float32"):
        u0 = jnp.asarray(np.random.default_rng(4).uniform(-1, 1, (8, 1)).astype(dtype))
        eager, jitted = J(u0), jax.jit(J)(u0)
        assert eager.dtype == jitted.dtype == jnp.dtype(dtype)
        n_ops = 4 * model.ops_per_step()
        assert_roundoff(float(jitted - eager), scale=float(eager), n_ops=n_ops, dtype=dtype, label=f"jit {dtype}")


def test_vmap_objective():
    """Batch contract: vmap of the objective over three initial states equals the per-state values."""
    J = C.fv_objective(_adv(8), SSPRK3(), 0.02, 4, {}, checkpoint_inner=False)
    batch = jnp.asarray(np.random.default_rng(5).uniform(-1, 1, (3, 8, 1)))
    out = jax.vmap(J)(batch)
    assert out.shape == (3,)
    ref = jnp.stack([J(b) for b in batch])
    assert_array_roundoff(out, ref, n_ops=4 * _adv(8).ops_per_step(), dtype="float64", label="vmap objective")


def test_no_retracing():
    """Repeated jitted objective calls with the same shapes trace once (eqx.debug.assert_max_traces)."""
    J = C.fv_objective(_adv(8), SSPRK3(), 0.02, 4, {}, checkpoint_inner=True)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(u):
        return J(u)

    for k in range(3):
        f(jnp.full((8, 1), 1.0 + k))

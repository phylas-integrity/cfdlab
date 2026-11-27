"""cfdlab.lbm.cases: factory, smoke states and cases, objective and the problem builders (fast-tier unit tests).

Sections: ``make_model`` and ``ROW_CLASSES``, the smoke state and smoke case, ``lbm_objective`` (unit checklist:
jit, vmap, float32, check_grads, retracing), then the problem builders (shear wave, Poiseuille, Kolmogorov, double
shear layer, cavity) with their exact profiles, the ValueError rules of the builders and the integer config. The
builders' grids use extent 2 on the uniform periodic axes (amendment 6 pattern; contract docs/design/phase-08.md
sections 3.8 and 9).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.lbm import models as M
from cfdlab.lbm.analysis import steady_state
from cfdlab.lbm.boundaries import HalfwayBounceBack
from cfdlab.lbm.cases import (
    ROW_CLASSES,
    cavity_setup,
    double_shear_layer_state,
    kolmogorov_setup,
    lbm_objective,
    make_model,
    poiseuille_setup,
    shear_wave_state,
    smoke_case,
    smoke_state,
)
from cfdlab.lbm.collision import BGK, KBC, MRT, TRT
from cfdlab.lbm.lattices import d2q9, d3q19, d3q27, equilibrium, lattice, macroscopic
from cfdlab.lbm.models import LatticeBoltzmannStep
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

ORDER = [
    (M.LBMD2Q9BGK, "d2q9", BGK),
    (M.LBMD2Q9TRT, "d2q9", TRT),
    (M.LBMD2Q9MRT, "d2q9", MRT),
    (M.LBMD2Q9KBC, "d2q9", KBC),
    (M.LBMD3Q19BGK, "d3q19", BGK),
    (M.LBMD3Q19TRT, "d3q19", TRT),
    (M.LBMD3Q27BGK, "d3q27", BGK),
    (M.LBMD3Q27TRT, "d3q27", TRT),
    (M.LBMD3Q27KBC, "d3q27", KBC),
]
TP = 2.0 * np.pi


def _np_eq(lat, rho, u):
    """NumPy transcription of the second-order Hermite equilibrium (contract section 2.2)."""
    c = np.asarray(lat.velocities, dtype=np.float64)
    w = np.asarray([float(x) for x in lat.weights_exact])
    cu = u @ c.T
    usq = np.sum(u * u, axis=-1)[..., None]
    return w * rho[..., None] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)


def _np_smoke(lat, shape):
    """NumPy transcription of the smoke state formula of contract section 3.8."""
    x = np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij")
    rho = 1.0 + 0.05 * np.sin(TP * x[0]) * np.cos(TP * x[1])
    u = [0.05 + 0.02 * np.sin(TP * x[1]), 0.03 + 0.02 * np.sin(TP * x[0] + 0.3)]
    if lat.d == 3:
        rho = rho + 0.02 * np.sin(TP * x[2])
        u.append(-0.02 + 0.01 * np.cos(TP * x[2]))
    e = _np_eq(lat, rho, np.stack(u, axis=-1))
    return e * (1.0 + 0.01 * np.cos(TP * (x[0] + 2.0 * x[1])[..., None] + np.arange(lat.q)))


# --------------------------------------------------------------------------------------------
# make_model and ROW_CLASSES
# --------------------------------------------------------------------------------------------


def test_row_classes_registry_order():
    """Section 4: ROW_CLASSES lists the nine row classes in registry order, each with its lattice and collision."""
    assert tuple(cls for cls, _, _ in ORDER) == ROW_CLASSES
    assert [(c.row_lattice, c.row_collision) for c in ROW_CLASSES] == [(n, k) for _, n, k in ORDER]


@pytest.mark.parametrize(("cls", "name", "kind"), ORDER, ids=[c.__name__ for c, _, _ in ORDER])
def test_make_model_builds_row(cls, name, kind):
    """make_model builds the row class with its lattice, collision(tau) and shape; TRT keeps magic = 3/16."""
    d = lattice(name).d
    m = make_model(cls, shape=(4,) * d, tau=0.7)
    assert type(m) is cls
    assert m.lattice == lattice(name)
    assert type(m.collision) is kind
    assert m.collision.tau == 0.7
    assert m.shape == (4,) * d
    assert m.boundaries == ()
    if kind is TRT:
        assert m.collision.magic == 3 / 16


def test_make_model_passes_options():
    """Collision options and boundaries are passed through (TRT magic, MRT rates, bounce-back walls)."""
    walls = (HalfwayBounceBack(1, 0), HalfwayBounceBack(1, 1))
    trt = make_model(M.LBMD2Q9TRT, shape=(4, 6), tau=0.9, boundaries=walls, magic=0.25)
    assert trt.collision.magic == 0.25
    assert trt.boundaries == walls
    mrt = make_model(M.LBMD2Q9MRT, shape=(4, 4), s_e=1.1, s_eps=1.3, s_q=1.5)
    assert (mrt.collision.s_e, mrt.collision.s_eps, mrt.collision.s_q) == (1.1, 1.3, 1.5)
    assert mrt.collision.tau == 0.8


# --------------------------------------------------------------------------------------------
# smoke state and smoke case
# --------------------------------------------------------------------------------------------

SMOKE = [(d2q9(), (16, 16), 256.0), (d3q19(), (6, 6, 6), 216.0), (d3q27(), (6, 6, 6), 216.0)]


@pytest.mark.parametrize(("lat", "shape", "mass"), SMOKE, ids=["d2q9", "d3q19", "d3q27"])
def test_smoke_state_formula_and_totals(lat, shape, mass):
    """Section 3.8 smoke state: equals its NumPy transcription at round-off; mass near n_cells, momenta nonzero.

    The equilibrium part has mass n_cells exactly (sin cos sums vanish over a period, the zeroth moment of the
    equilibrium is rho); the population factor 1 + 0.01 cos(...) moves it by at most 0.01 sum |f|.
    """
    f = smoke_state(lat, shape)
    assert f.shape == (*shape, lat.q)
    assert f.dtype == jnp.float64
    assert bool(jnp.all(jnp.isfinite(f)))
    want = _np_smoke(lat, shape)
    assert_array_roundoff(f, want, n_ops=8 * lat.q, dtype="float64", label=f"smoke_state_{lat.name}")
    m = float(jnp.sum(f))
    assert_positive([0.01 * m - abs(m - mass)], scale=mass, label=f"smoke_mass_{lat.name}")
    p = np.asarray(jnp.einsum("...q,qd->d", f, lat.c(f.dtype)))
    assert_positive(np.abs(p) - 0.01 * mass, scale=mass, label=f"smoke_momenta_{lat.name}")
    coll = BGK(lat, 0.8)
    assert_positive([float(jnp.max(jnp.abs(coll(f) - f)))], scale=float(jnp.max(f)), label="smoke_noneq")


@pytest.mark.parametrize("cls", ROW_CLASSES, ids=lambda c: c.__name__)
def test_smoke_case(cls):
    """Section 3.8 smoke case: row model on 16 x 16 or 6^3, tau = 0.8, LatticeBoltzmannStep, dt 1, 8 steps."""
    case = smoke_case(cls)
    d = case.model.lattice.d
    assert type(case.model) is cls
    assert case.model.shape == ((16, 16) if d == 2 else (6, 6, 6))
    assert case.model.collision.tau == 0.8
    assert case.model.boundaries == ()
    assert isinstance(case.stepper, LatticeBoltzmannStep)
    assert (case.dt, case.n_steps, case.params) == (1.0, 8, {})
    assert np.array_equal(np.asarray(case.state0), np.asarray(smoke_state(case.model.lattice, case.model.shape)))


def _objective_by_hand(model, f0, n_steps):
    """mean(f(n)^2) with n plain lattice steps (the definition of lbm_objective)."""
    f = f0
    for _ in range(n_steps):
        f = model.lattice_step(f, 0.0, {})
    return jnp.mean(f**2)


@pytest.mark.parametrize("checkpoint", [True, False])
def test_lbm_objective_value(checkpoint):
    """lbm_objective = mean(f(8)^2) through integrate (4 snapshots of 2 steps) equals 8 plain steps at round-off."""
    case = smoke_case(M.LBMD2Q9TRT)
    obj = lbm_objective(case.model, case.stepper, {}, 8, checkpoint_inner=checkpoint)
    got = obj(case.state0)
    want = _objective_by_hand(case.model, case.state0, 8)
    assert got.shape == ()
    n_ops = 8 * case.model.ops_per_step()
    assert_roundoff(abs(float(got - want)), scale=float(want), n_ops=n_ops, dtype="float64", label="objective")
    assert_roundoff(
        abs(float(case.objective(case.state0) - want)), scale=float(want), n_ops=n_ops, dtype="float64", label="case"
    )


def test_lbm_objective_rollout_is_integrate():
    """The objective's final state is integrate(n_snapshots = 4, SnapshotRecorder((), 2)) of the smoke case."""
    case = smoke_case(M.LBMD2Q9BGK)
    s, _ = integrate(
        case.model,
        case.stepper,
        case.state0,
        t0=0.0,
        dt=1.0,
        n_snapshots=4,
        recorder=SnapshotRecorder((), 2),
        params={},
        checkpoint_inner=True,
    )
    n_ops = 8 * case.model.ops_per_step()
    want = jnp.mean(s**2)
    got = case.objective(case.state0)
    assert_roundoff(abs(float(got - want)), scale=float(want), n_ops=n_ops, dtype="float64", label="rollout")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lbm_objective_jit_vmap_dtype(dtype):
    """Jit and vmap over a batch of states agree with eager at round-off; float32 stays float32."""
    case = smoke_case(M.LBMD2Q9BGK)
    tag = np.dtype(dtype).name
    f0 = case.state0.astype(dtype)
    eager = case.objective(f0)
    assert eager.dtype == dtype
    n_ops = 8 * case.model.ops_per_step()
    jitted = jax.jit(case.objective)(f0)
    assert jitted.dtype == dtype
    assert_roundoff(abs(float(jitted - eager)), scale=float(eager), n_ops=n_ops, dtype=tag, label=f"jit_{tag}")
    batch = jnp.stack([f0, 1.01 * f0])
    vm = jax.vmap(case.objective)(batch)
    assert vm.shape == (2,)
    assert vm.dtype == dtype
    assert_roundoff(abs(float(vm[0] - eager)), scale=float(eager), n_ops=n_ops, dtype=tag, label=f"vmap_{tag}")


def test_lbm_objective_check_grads():
    """The objective is smooth in f0 (BGK, 2 steps on 4 x 4): fwd and rev check_grads, order 1."""
    model = make_model(M.LBMD2Q9BGK, shape=(4, 4))
    f0 = smoke_state(model.lattice, model.shape)
    obj = lbm_objective(model, LatticeBoltzmannStep(), {}, 2)
    check_grads(jax.jit(obj), (f0,), order=1, modes=("fwd", "rev"))


def test_lbm_objective_no_retrace():
    """Repeated jitted objective calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    case = smoke_case(M.LBMD2Q9MRT)
    run = jax.jit(eqx.debug.assert_max_traces(case.objective, max_traces=1))
    run(case.state0)
    run(1.01 * case.state0)


# --------------------------------------------------------------------------------------------
# problem builders
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["d2q9", "d3q19", "d3q27"])
@pytest.mark.parametrize("boost", [None, "boost"])
def test_shear_wave_state(name, boost):
    """Shear wave: rho = 1, u_1 = A sin(2 pi i_0 / n) plus the uniform boost, equilibrium populations (round-off).

    Grid (n, 2[, 2]): extent 2 on the uniform periodic axes (amendment 6 pattern, the base rejects extent 1).
    """
    lat = lattice(name)
    n, amp = 8, 1e-3
    b = None if boost is None else (0.02,) + (0.01,) * (lat.d - 1)
    f = shear_wave_state(lat, n, amp, b)
    assert f.shape == (n, *(2,) * (lat.d - 1), lat.q)
    rho, u = macroscopic(lat, f)
    i0 = np.arange(n).reshape((n,) + (1,) * (lat.d - 1))
    want = np.zeros((n, *(2,) * (lat.d - 1), lat.d))
    want = want + (np.zeros(lat.d) if b is None else np.asarray(b))
    want[..., 1] += amp * np.sin(TP * i0 / n)
    assert_array_roundoff(rho, np.ones(rho.shape), n_ops=lat.q, dtype="float64", label=f"shear_rho_{name}")
    flux = float(jnp.max(jnp.sum(jnp.abs(f), axis=-1)))  # scale of sum_i f_i c_i (the cancelling magnitudes)
    err = float(jnp.max(jnp.abs(u - want)))
    assert_roundoff(err, scale=flux, n_ops=2 * lat.q, dtype="float64", label=f"shear_u_{name}")
    assert_array_roundoff(f, _np_eq(lat, np.ones(rho.shape), want), n_ops=lat.q, dtype="float64", label="shear_f")


@pytest.mark.parametrize("cls", [M.LBMD2Q9TRT, M.LBMD3Q19BGK], ids=["d2q9", "d3q19"])
def test_poiseuille_setup(cls):
    """Poiseuille: grid (2, H[, 2]), bounce-back on axis 1, g = 8 nu u_max / H^2, exact profile (hand values, H = 4).

    u(y) = (g / (2 nu)) (y + 1/2)(H - 1/2 - y) = 4 u_max (y + 1/2)(H - 1/2 - y) / H^2: 0.004375, 0.009375 (y = 0, 1).
    """
    model, params, u_exact = poiseuille_setup(cls, height=4, tau=0.8, u_max=0.01)
    d = model.lattice.d
    assert type(model) is cls
    assert model.shape == ((2, 4) if d == 2 else (2, 4, 2))
    assert model.boundaries == (HalfwayBounceBack(1, 0), HalfwayBounceBack(1, 1))
    nu = 0.1
    g = 8.0 * nu * 0.01 / 16.0
    force = np.asarray(params["force"])
    assert force.shape == (d,)
    assert_array_roundoff(force, np.asarray([g] + [0.0] * (d - 1)), n_ops=8, dtype="float64", label="pois_force")
    want = np.asarray([0.004375, 0.009375, 0.009375, 0.004375])
    assert isinstance(u_exact, np.ndarray)
    assert_array_roundoff(u_exact, want, n_ops=8, dtype="float64", label="pois_profile")


def test_poiseuille_setup_trt_magic_steady_state():
    """Ginzburg et al. 2008b: TRT with Lambda = 3/16 and halfway bounce-back reproduces the parabola at round-off.

    Newton steady state of the H = 4 setup (lbm.analysis.steady_state); scale q s_fwd, n_ops = 2 max_row_nnz.
    """
    model, params, u_exact = poiseuille_setup(M.LBMD2Q9TRT, height=4, tau=0.8)
    lat = model.lattice
    f0 = equilibrium(lat, jnp.ones(model.shape), jnp.zeros((*model.shape, lat.d)))
    ss = steady_state(model, f0, params)
    u = np.asarray(model.velocity(ss.f, params))[..., 0]
    err = float(np.max(np.abs(u - u_exact[None, :])))
    assert_roundoff(err, scale=lat.q * ss.forward_scale, n_ops=2 * ss.max_row_nnz, dtype="float64", label="pois_ss")


def test_kolmogorov_setup():
    """Kolmogorov: periodic grid (n, 2), F_1(i_0) = u_max nu k^2 sin(k i_0), exact u_1 = u_max sin(k i_0)."""
    n, tau, u_max = 8, 0.8, 0.01
    model, params, u_exact = kolmogorov_setup(M.LBMD2Q9BGK, n=n, tau=tau, u_max=u_max)
    assert type(model) is M.LBMD2Q9BGK
    assert model.shape == (n, 2)
    assert model.boundaries == ()
    k = TP / n
    i0 = np.arange(n, dtype=np.float64)
    force = np.asarray(params["force"])
    assert force.shape == (n, 2, 2)
    want = np.zeros((n, 2, 2))
    want[..., 1] = (u_max * 0.1 * k**2 * np.sin(k * i0))[:, None]
    assert_array_roundoff(force, want, n_ops=8, dtype="float64", label="kolm_force")
    assert isinstance(u_exact, np.ndarray)
    assert_array_roundoff(u_exact, u_max * np.sin(k * i0), n_ops=4, dtype="float64", label="kolm_profile")


def test_double_shear_layer_state():
    """Minion and Brown 1997 double shear layer at node centres x = (i + 1/2)/n: rho = 1 and u at round-off."""
    lat, n, u0, kappa, delta = d2q9(), 8, 0.04, 80.0, 0.05
    f = double_shear_layer_state(lat, n)
    assert f.shape == (n, n, 9)
    rho, u = macroscopic(lat, f)
    x0, x1 = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n, indexing="ij")
    ux = np.where(x1 <= 0.5, u0 * np.tanh(kappa * (x1 - 0.25)), u0 * np.tanh(kappa * (0.75 - x1)))
    uy = delta * u0 * np.sin(TP * (x0 + 0.25))
    assert_array_roundoff(rho, np.ones((n, n)), n_ops=9, dtype="float64", label="dsl_rho")
    flux = float(jnp.max(jnp.sum(jnp.abs(f), axis=-1)))  # scale of sum_i f_i c_i (the cancelling magnitudes)
    err = float(jnp.max(jnp.abs(u - np.stack([ux, uy], -1))))
    assert_roundoff(err, scale=flux, n_ops=18, dtype="float64", label="dsl_u")


def test_cavity_setup():
    """Cavity: grid (n, n), four bounce-back walls, lid (axis 1, side 1) at (u_lid, 0), tau = 3 u_lid n / Re + 1/2.

    n = 16, Re = 100, u_lid = 0.1: tau = 0.548 (hand value); rest equilibrium initial state.
    """
    model, f0 = cavity_setup(M.LBMD2Q9TRT, n=16, reynolds=100, u_lid=0.1)
    assert type(model) is M.LBMD2Q9TRT
    assert model.shape == (16, 16)
    assert_roundoff(abs(model.collision.tau - 0.548), scale=0.548, n_ops=4, dtype="float64", label="cavity_tau")
    walls = {(b.axis, b.side): b for b in model.boundaries}
    assert len(model.boundaries) == 4
    assert set(walls) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert all(isinstance(b, HalfwayBounceBack) for b in model.boundaries)
    assert walls[(1, 1)].wall_velocity == (0.1, 0.0)
    assert all(walls[k].wall_velocity in ((), (0.0, 0.0)) for k in ((0, 0), (0, 1), (1, 0)))
    want = _np_eq(model.lattice, np.ones((16, 16)), np.zeros((16, 16, 2)))
    assert_array_roundoff(f0, want, n_ops=9, dtype="float64", label="cavity_f0")


def test_cavity_setup_runs():
    """Fast P08-C08 companion: BGK cavity n = 16, Re = 100, 2000 steps: finite, mass kept, lid drags u_x > 0 on top.

    Halfway bounce-back with a tangential wall velocity conserves mass exactly (Ladd 1994): drift at round-off with
    scale = 256 and n_ops = 2000 ops_per_step.
    """
    model, f0 = cavity_setup(M.LBMD2Q9BGK, n=16, reynolds=100)
    n_steps = 2000
    f, _ = integrate(
        model,
        LatticeBoltzmannStep(),
        f0,
        t0=0.0,
        dt=1.0,
        n_snapshots=1,
        recorder=SnapshotRecorder((), n_steps),
        params={},
        checkpoint_inner=False,
    )
    assert bool(jnp.all(jnp.isfinite(f)))
    m0, m1 = float(jnp.sum(f0)), float(jnp.sum(f))
    assert_roundoff(abs(m1 - m0), scale=m0, n_ops=n_steps * model.ops_per_step(), dtype="float64", label="cav_mass")
    ux_top = np.asarray(model.velocity(f, {}))[:, -1, 0]
    assert_positive(ux_top, scale=0.1, label="cavity_lid_sign")


INVALID = {
    "smoke_shape": ("shape", lambda: smoke_state(d2q9(), (16,))),
    "make_model_shape": ("shape", lambda: make_model(M.LBMD2Q9BGK, shape=(4, 4, 4))),
    "make_model_tau": ("tau", lambda: make_model(M.LBMD2Q9BGK, shape=(4, 4), tau=0.5)),
    "objective_n_steps": (
        "n_steps",
        lambda: lbm_objective(make_model(M.LBMD2Q9BGK, shape=(4, 4)), LatticeBoltzmannStep(), {}, 0),
    ),
    "shear_n": ("n", lambda: shear_wave_state(d2q9(), 3, 1e-3)),
    "shear_boost": ("boost", lambda: shear_wave_state(d2q9(), 8, 1e-3, (0.01, 0.0, 0.0))),
    "poiseuille_height": ("height", lambda: poiseuille_setup(M.LBMD2Q9TRT, height=3, tau=0.8)),
    "poiseuille_u_max_low": ("u_max", lambda: poiseuille_setup(M.LBMD2Q9TRT, height=4, tau=0.8, u_max=0.0)),
    "poiseuille_u_max_high": ("u_max", lambda: poiseuille_setup(M.LBMD2Q9TRT, height=4, tau=0.8, u_max=0.31)),
    "kolmogorov_n": ("n", lambda: kolmogorov_setup(M.LBMD2Q9BGK, n=3, tau=0.8)),
    "kolmogorov_u_max": ("u_max", lambda: kolmogorov_setup(M.LBMD2Q9BGK, n=8, tau=0.8, u_max=-0.01)),
    "dsl_n": ("n", lambda: double_shear_layer_state(d2q9(), 3)),
    "dsl_lattice": ("lattice", lambda: double_shear_layer_state(d3q27(), 8)),
    "cavity_n": ("n", lambda: cavity_setup(M.LBMD2Q9BGK, n=3, reynolds=100)),
    "cavity_reynolds": ("reynolds", lambda: cavity_setup(M.LBMD2Q9BGK, n=16, reynolds=0)),
    "cavity_u_lid_low": ("u_lid", lambda: cavity_setup(M.LBMD2Q9BGK, n=16, reynolds=100, u_lid=0.0)),
    "cavity_u_lid_high": ("u_lid", lambda: cavity_setup(M.LBMD2Q9BGK, n=16, reynolds=100, u_lid=0.35)),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Invalid builder configuration raises ValueError naming the field (contract section 2.2 case-builder rules).

    n < 4, Re <= 0 and u outside (0, 0.3] (Mach guard |u| / c_s <= 0.52) are the contract rules; the smoke shape,
    objective n_steps, boost length and the D2Q9-only double shear layer are stricter checks; make_model forwards
    the model's and the collision's own rules.
    """
    field, build = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        build()


def test_int_config_accepted():
    """Integer tau, height, n and Re are coerced; results equal the float configuration."""
    a = make_model(M.LBMD2Q9BGK, shape=(4, 4), tau=1)
    assert a.collision.tau == 1.0
    assert a == make_model(M.LBMD2Q9BGK, shape=(4, 4), tau=1.0)
    _, pa, ua = poiseuille_setup(M.LBMD2Q9TRT, height=4, tau=1)
    _, pb, ub = poiseuille_setup(M.LBMD2Q9TRT, height=4, tau=1.0)
    assert np.array_equal(np.asarray(pa["force"]), np.asarray(pb["force"]))
    assert np.array_equal(ua, ub)
    ca, _ = cavity_setup(M.LBMD2Q9BGK, n=16, reynolds=100)
    cb, _ = cavity_setup(M.LBMD2Q9BGK, n=16, reynolds=100.0)
    assert ca.collision.tau == cb.collision.tau
    fa = shear_wave_state(d2q9(), 8, 1)
    fb = shear_wave_state(d2q9(), 8, 1.0)
    assert np.array_equal(np.asarray(fa), np.asarray(fb))

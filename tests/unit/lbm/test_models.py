"""cfdlab.lbm.models: the abstract lattice Boltzmann model and ``LatticeBoltzmannStep`` (fast-tier unit tests).

Base-class part (step 6): every check runs on test-local final subclasses from the ``lb_model`` fixture
(tests/unit/lbm/conftest.py), one per (lattice, collision) pair of the nine rows. Sections: the step and its parts
(composition, forward Euler with ``dt = 1``, uniform equilibrium fixed point, velocity, ``max_stable_dt``,
``ops_per_step``), conserved totals, symmetry actions, the stepper, ValueError rules, then the unit checklist (int
config, shape/dtype/jit/vmap, check_grads, retracing). The row part (registered classes, CATALOG checks) is appended
by step 8. Contract: docs/design/phase-08.md sections 2.2, 3.6 and 9.
"""

import math
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab import registry
from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.lbm import models as M
from cfdlab.lbm.boundaries import HalfwayBounceBack, ZouHePressure, ZouHeVelocity
from cfdlab.lbm.collision import BGK, KBC, MRT, TRT
from cfdlab.lbm.lattices import d2q9, d3q19, d3q27, equilibrium, lattice, macroscopic
from cfdlab.lbm.models import LatticeBoltzmannStep
from cfdlab.lbm.streaming import stream
from cfdlab.testing.fixtures import LinearDecay
from cfdlab.testing.invariants import CATALOG
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.explicit import ForwardEuler
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

Name = Literal["d2q9", "d3q19", "d3q27"]
TAU = 0.8
COLLISIONS = {"bgk": BGK, "trt": TRT, "mrt": MRT, "kbc": KBC}
ROWS: list[tuple[Name, str]] = [
    ("d2q9", "bgk"),
    ("d2q9", "trt"),
    ("d2q9", "mrt"),
    ("d2q9", "kbc"),
    ("d3q19", "bgk"),
    ("d3q19", "trt"),
    ("d3q27", "bgk"),
    ("d3q27", "trt"),
    ("d3q27", "kbc"),
]
CONFIGS = ["periodic", "walled", "zouhe"]


def _shape(d, cubic=True):
    if d == 2:
        return (4, 4) if cubic else (5, 4)
    return (3, 3, 3) if cubic else (4, 3, 3)


def _boundaries(d, config):
    """Periodic box, bounce-back walls on the last axis (moving lid), or a Zou-He channel along axis 0."""
    if config == "periodic":
        return ()
    if config == "walled":
        lid = (0.05,) + (0.0,) * (d - 1)
        return (HalfwayBounceBack(d - 1, 0), HalfwayBounceBack(d - 1, 1, wall_velocity=lid))
    inflow = (0.02,) + (0.0,) * (d - 1)
    return (HalfwayBounceBack(1, 0), HalfwayBounceBack(1, 1), ZouHeVelocity(0, 0, inflow), ZouHePressure(0, 1, 1.0))


def _state(lat, shape, seed=0, dtype=jnp.float64, amp=0.05):
    """Positive non-equilibrium populations: equilibrium(rho, u) times (1 + amp N(0, 1)) per population."""
    rng = np.random.default_rng(seed)
    rho = 1.0 + 0.1 * rng.standard_normal(shape)
    u = 0.05 * rng.standard_normal((*shape, lat.d))
    e = np.asarray(equilibrium(lat, jnp.asarray(rho), jnp.asarray(u)))
    return jnp.asarray(e * (1.0 + amp * rng.standard_normal(e.shape)), dtype=dtype)


def _model(lb_model, name, kind, config="periodic", cubic=True, tau=TAU):
    lat = lattice(name)
    return lb_model(lat, COLLISIONS[kind](lat, tau), _shape(lat.d, cubic), _boundaries(lat.d, config))


def _force(lat, shape, seed=1, dtype=jnp.float64):
    rng = np.random.default_rng(seed)
    return jnp.asarray(1e-3 * rng.standard_normal((*shape, lat.d)), dtype=dtype)


def _params(kind, lat, shape):
    """Unforced params for KBC (forced KBC raises), a random force field otherwise."""
    return {} if kind == "kbc" else {"force": _force(lat, shape)}


# --------------------------------------------------------------------------------------------
# the step and its parts
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize(("name", "kind"), ROWS)
def test_lattice_step_composition(lb_model, name, kind, config):
    """lattice_step is collide, stream, then the boundaries in tuple order (contract section 3.6), bitwise eager."""
    m = _model(lb_model, name, kind, config)
    lat = m.lattice
    f = _state(lat, m.shape)
    params = _params(kind, lat, m.shape)
    f_post = m.collision(f, params.get("force"))
    g = stream(lat, f_post)
    for b in m.boundaries:
        g = b.apply(lat, f_post, g, 0.0, params)
    assert np.array_equal(np.asarray(m.lattice_step(f, 0.0, params)), np.asarray(g))


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize(("name", "kind"), ROWS)
def test_forward_euler_reproduces_lattice_step(lb_model, name, kind, config):
    """Forward Euler with dt = 1 on explicit_rhs = lattice_step(s) - s is the lattice step: s + (G(s) - s) = G(s).

    Two roundings per entry (the subtraction and the addition), so n_ops = 2 with scale max |G(s)|.
    """
    m = _model(lb_model, name, kind, config)
    f = _state(m.lattice, m.shape, seed=2)
    params = _params(kind, m.lattice, m.shape)
    fe, _ = ForwardEuler().step(m, f, None, 0.0, 1.0, params)
    assert_array_roundoff(fe, m.lattice_step(f, 0.0, params), n_ops=2, dtype="float64", label=f"{name}_{kind}_fe")
    imp = m.implicit_rhs(f, 0.0, params)
    assert imp.shape == f.shape
    assert not np.any(np.asarray(imp))


@pytest.mark.parametrize(("name", "kind"), ROWS)
def test_uniform_equilibrium_is_fixed_point(lb_model, name, kind):
    """A uniform equilibrium is a fixed point of collide-and-stream (f = e is kept by every collision).

    A uniform field is kept by periodic streaming, and at rest also by resting bounce-back walls (f_i = f*_opp(i) =
    w_i). Round-off with scale max |f| and n_ops = ops_per_step.
    """
    lat = lattice(name)
    shape = _shape(lat.d)
    for u0, walls in (((0.05,) + (0.02,) * (lat.d - 1), ()), ((0.0,) * lat.d, "rest")):
        bnds = () if walls == () else (HalfwayBounceBack(lat.d - 1, 0), HalfwayBounceBack(lat.d - 1, 1))
        m = lb_model(lat, COLLISIONS[kind](lat, TAU), shape, bnds)
        f = equilibrium(lat, jnp.ones(shape), jnp.broadcast_to(jnp.asarray(u0), (*shape, lat.d)))
        assert_array_roundoff(
            m.lattice_step(f, 0.0, {}), f, n_ops=m.ops_per_step(), dtype="float64", label=f"{name}_{kind}_eq_fixed"
        )


@pytest.mark.parametrize("forced", [False, True])
def test_velocity(lb_model, forced):
    """The velocity is macroscopic(lat, f, F)[1] (Guo half-force shift rho u = sum f c + F/2).

    At equilibrium(rho, u) and without force it returns u (exact first moment of the equilibrium, P08-C01).
    """
    m = _model(lb_model, "d2q9", "bgk")
    lat = m.lattice
    rng = np.random.default_rng(3)
    rho = jnp.asarray(1.0 + 0.1 * rng.standard_normal(m.shape))
    u = jnp.asarray(0.05 * rng.standard_normal((*m.shape, 2)))
    f = equilibrium(lat, rho, u)
    if not forced:
        assert_array_roundoff(m.velocity(f, {}), u, n_ops=4 * lat.q, dtype="float64", label="velocity_eq")
        return
    force = _force(lat, m.shape)
    v = m.velocity(f, {"force": force})
    assert np.array_equal(np.asarray(v), np.asarray(macroscopic(lat, f, force)[1]))
    hand = u + 0.5 * force / rho[..., None]
    assert_array_roundoff(v, hand, n_ops=4 * lat.q, dtype="float64", label="velocity_forced")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_max_stable_dt(lb_model, dtype):
    """The lattice time step is 1 in lattice units: max_stable_dt == 1 in the state dtype."""
    m = _model(lb_model, "d2q9", "trt")
    dt = m.max_stable_dt(_state(m.lattice, m.shape, dtype=dtype), {})
    assert dt.shape == ()
    assert dt.dtype == dtype
    assert float(dt) == 1.0


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize(("name", "kind"), ROWS)
def test_ops_per_step(lb_model, name, kind, config):
    """ops_per_step = prod(shape) ops_per_node + 8 q (boundary-layer nodes), layer nodes prod(shape) / n_axis."""
    m = _model(lb_model, name, kind, config)
    n = math.prod(m.shape)
    layer = sum(n // m.shape[b.axis] for b in m.boundaries)
    assert m.ops_per_step() == n * m.collision.ops_per_node() + 8 * m.lattice.q * layer


# --------------------------------------------------------------------------------------------
# conserved totals
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("config", "n_cons"), [("periodic", "d + 1"), ("walled", "1"), ("zouhe", "0")])
@pytest.mark.parametrize("name", ["d2q9", "d3q19", "d3q27"])
def test_conserved_totals_lengths(lb_model, name, config, n_cons):
    """conserved_totals has d + 1 entries periodic (mass, momentum), 1 with only bounce-back walls, 0 with Zou-He."""
    m = _model(lb_model, name, "bgk", config)
    tot = m.conserved_totals(_state(m.lattice, m.shape))
    assert tot.shape == ({"d + 1": m.lattice.d + 1, "1": 1, "0": 0}[n_cons],)
    assert tot.dtype == jnp.float64


@pytest.mark.parametrize("name", ["d2q9", "d3q19", "d3q27"])
def test_conserved_totals_hand_value(lb_model, name):
    """Uniform equilibrium(1, u0) on N nodes has totals (N, N u0) (exact zeroth and first equilibrium moments)."""
    m = _model(lb_model, name, "bgk")
    lat = m.lattice
    u0 = np.asarray((0.1,) + (-0.05,) * (lat.d - 1))
    f = equilibrium(lat, jnp.ones(m.shape), jnp.broadcast_to(jnp.asarray(u0), (*m.shape, lat.d)))
    n = math.prod(m.shape)
    hand = np.concatenate([[float(n)], n * u0])
    assert_array_roundoff(m.conserved_totals(f), hand, n_ops=2 * n * lat.q, dtype="float64", label=f"{name}_totals")


@pytest.mark.parametrize("config", ["periodic", "walled"])
@pytest.mark.parametrize(("name", "kind"), ROWS)
def test_conserved_totals_kept_by_step(lb_model, name, kind, config):
    """Unforced steps keep the claimed totals (node conservation of collisions, streaming is a permutation).

    Bounce-back at rest and with a tangential lid conserves mass. Scale sum |f| |c|, n_ops = ops_per_step.
    """
    m = _model(lb_model, name, kind, config)
    f = _state(m.lattice, m.shape, seed=4)
    before, after = m.conserved_totals(f), m.conserved_totals(m.lattice_step(f, 0.0, {}))
    scale = float(jnp.sum(jnp.abs(f)))
    for k in range(before.shape[0]):
        assert_roundoff(
            float(after[k] - before[k]),
            scale=scale,
            n_ops=m.ops_per_step(),
            dtype="float64",
            label=f"{name}_{kind}_{config}_total{k}",
        )


# --------------------------------------------------------------------------------------------
# symmetry actions
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "kind"), ROWS)
def test_symmetry_action_names(lb_model, name, kind):
    """Periodic cubic grids offer the axis transpositions and reflect0; walled or non-cubic grids offer none."""
    m = _model(lb_model, name, kind)
    names_3d = ("transpose102", "transpose021", "transpose120", "reflect0")
    expected = ("transpose01", "reflect0") if m.lattice.d == 2 else names_3d
    assert tuple(n for n, _ in m.symmetry_actions()) == expected
    assert _model(lb_model, name, kind, "walled").symmetry_actions() == ()
    assert _model(lb_model, name, kind, cubic=False).symmetry_actions() == ()


@pytest.mark.parametrize(("name", "kind"), ROWS)
def test_symmetry_actions_equivariant(lb_model, name, kind):
    """Equivariance G(g f) = g G(f) of the lattice step under every symmetry action g (lattice isotropy).

    Each g is a grid-axis permutation or reflection with the matching velocity map; the state is off equilibrium and
    g moves it.
    """
    m = _model(lb_model, name, kind)
    f = _state(m.lattice, m.shape, seed=5)
    gf = m.lattice_step(f, 0.0, {})
    for act_name, act in m.symmetry_actions():
        moved = act(f)
        assert moved.shape == f.shape
        assert moved.dtype == f.dtype
        assert float(jnp.max(jnp.abs(moved - f))) > 0.0
        assert_array_roundoff(
            m.lattice_step(moved, 0.0, {}),
            act(gf),
            n_ops=m.ops_per_step(),
            dtype="float64",
            label=f"{name}_{kind}_{act_name}",
        )


@pytest.mark.parametrize("name", ["d2q9", "d3q27"])
def test_symmetry_actions_are_permutations(lb_model, name):
    """Actions are index permutations (sorted values equal bitwise) obeying the group relations.

    Transpositions and reflect0 are involutions, transpose120 has order 3 (signed permutation matrices).
    """
    m = _model(lb_model, name, "bgk")
    f = _state(m.lattice, m.shape, seed=6)
    for act_name, act in m.symmetry_actions():
        g = act(f)
        assert np.array_equal(np.sort(np.asarray(g).ravel()), np.sort(np.asarray(f).ravel()))
        order = 3 if act_name == "transpose120" else 2
        h = f
        for _ in range(order):
            h = act(h)
        assert np.array_equal(np.asarray(h), np.asarray(f)), act_name


# --------------------------------------------------------------------------------------------
# LatticeBoltzmannStep
# --------------------------------------------------------------------------------------------


def test_stepper_step_is_lattice_step(lb_model):
    """LatticeBoltzmannStep: order 2 (second-order LB scheme), init returns None, step = (lattice_step, None)."""
    m = _model(lb_model, "d2q9", "trt", "walled")
    f = _state(m.lattice, m.shape, seed=7)
    params = {"force": _force(m.lattice, m.shape)}
    st = LatticeBoltzmannStep()
    assert LatticeBoltzmannStep.order == 2
    assert st.init(m, f, 0.0, 1.0, params) is None
    out, ss = st.step(m, f, None, 0.0, 1, params)
    assert ss is None
    assert np.array_equal(np.asarray(out), np.asarray(m.lattice_step(f, 0.0, params)))


def test_stepper_under_integrate(lb_model):
    """Running integrate with dt = 1 for 3 steps equals three lattice steps, round-off n_ops = 3 ops_per_step."""
    m = _model(lb_model, "d3q19", "bgk", "zouhe")
    f = _state(m.lattice, m.shape, seed=8)
    out, _ = integrate(
        m, LatticeBoltzmannStep(), f, t0=0.0, dt=1.0, n_snapshots=3, recorder=SnapshotRecorder((), 1), params={}
    )
    ref = f
    for k in range(3):
        ref = m.lattice_step(ref, float(k), {})
    assert_array_roundoff(out, ref, n_ops=3 * m.ops_per_step(), dtype="float64", label="d3q19_integrate")


def test_stepper_traced_dt_not_checked(lb_model):
    """A traced dt cannot be inspected and is not checked (documented): the jitted step runs and equals the step."""
    m = _model(lb_model, "d2q9", "bgk")
    f = _state(m.lattice, m.shape, seed=9)
    out, _ = jax.jit(lambda dt: LatticeBoltzmannStep().step(m, f, None, 0.0, dt, {}))(jnp.asarray(1.0))
    assert_array_roundoff(out, m.lattice_step(f, 0.0, {}), n_ops=m.ops_per_step(), dtype="float64", label="traced_dt")


# --------------------------------------------------------------------------------------------
# ValueError rules (contract section 2.2 table)
# --------------------------------------------------------------------------------------------


def _build(lb_model, shape=(4, 4), boundaries=(), collision=None, lat=None, row=None):
    lat = d2q9() if lat is None else lat
    coll = BGK(lat, TAU) if collision is None else collision
    return lb_model(lat, coll, shape, boundaries, row=row)


def _step_with(lb_model, where, dt):
    m = _build(lb_model)
    f = _state(m.lattice, m.shape)
    if where == "init":
        return LatticeBoltzmannStep().init(m, f, 0.0, dt, {})
    return LatticeBoltzmannStep().step(m, f, None, 0.0, dt, {})


INVALID = {
    "shape_length": ("shape", lambda mk: _build(mk, shape=(4, 4, 4))),
    "shape_entry": ("shape", lambda mk: _build(mk, shape=(4, 1))),
    "collision_lattice": ("lattice", lambda mk: _build(mk, collision=BGK(d3q19(), TAU))),
    "boundary_duplicate": ("boundaries", lambda mk: _build(mk, boundaries=(HalfwayBounceBack(1, 0),) * 2)),
    "boundary_single_wall": ("boundaries", lambda mk: _build(mk, boundaries=(HalfwayBounceBack(1, 1),))),
    "boundary_axis": ("axis", lambda mk: _build(mk, boundaries=(HalfwayBounceBack(2, 0), HalfwayBounceBack(2, 1)))),
    "boundary_vector": (
        "velocity",
        lambda mk: _build(mk, boundaries=(ZouHeVelocity(0, 0, (0.01, 0.0, 0.0)),)),
    ),
    "row_lattice": ("lattice", lambda mk: _build(mk, row=("d3q27", BGK))),
    "row_collision": ("collision", lambda mk: _build(mk, row=("d2q9", TRT))),
    "dt_init": ("dt", lambda mk: _step_with(mk, "init", 0.5)),
    "dt_step": ("dt", lambda mk: _step_with(mk, "step", np.float64(0.5))),
    "stepper_model": (
        "AbstractLatticeBoltzmannModel",
        lambda mk: LatticeBoltzmannStep().init(LinearDecay(), jnp.ones(3), 0.0, 1.0, {"k": 1.0}),
    ),
    "kbc_force": (
        "force",
        lambda mk: _build(mk, collision=KBC(d2q9(), TAU)).lattice_step(
            _state(d2q9(), (4, 4)), 0.0, {"force": jnp.asarray([1e-3, 0.0])}
        ),
    ),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(lb_model, rule):
    """Invalid static configuration raises ValueError naming the field (contract section 2.2 ValueError table)."""
    field, build = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        build(lb_model)


def test_open_zou_he_face_allowed(lb_model):
    """A Zou-He face with nothing on the opposite side is an open channel and is accepted; its totals are empty."""
    m = _build(lb_model, boundaries=(ZouHeVelocity(0, 0, (0.01, 0.0)),))
    assert m.conserved_totals(_state(m.lattice, m.shape)).shape == (0,)


# --------------------------------------------------------------------------------------------
# unit checklist: int config, shape/dtype/jit/vmap, AD, retracing
# --------------------------------------------------------------------------------------------


def test_int_config_accepted(lb_model):
    """Integer configuration (tau, rho_wall, wall velocity, dt) is coerced; results equal the float configuration."""
    lat = d2q9()
    f = _state(lat, (4, 4))
    a = lb_model(lat, BGK(lat, 1), (4, 4), (HalfwayBounceBack(1, 0, rho_wall=1), HalfwayBounceBack(1, 1, (0, 0))))
    b = lb_model(lat, BGK(lat, 1.0), (4, 4), (HalfwayBounceBack(1, 0, rho_wall=1.0), HalfwayBounceBack(1, 1)))
    assert np.array_equal(np.asarray(a.lattice_step(f, 0, {})), np.asarray(b.lattice_step(f, 0.0, {})))
    out, _ = LatticeBoltzmannStep().step(a, f, None, 0, 1, {})
    assert np.array_equal(np.asarray(out), np.asarray(b.lattice_step(f, 0.0, {})))


# Cases measured above 10 s on the loaded laptop (step 6: d3q19-bgk 14.6 / 16.8 s float32, 8.8 / 14.1 s float64;
# check_grads bgk 10.0, trt 11.1 / 10.8, mrt 11.3 s) are marked slow by measurement.
SHAPE_CASES = [
    pytest.param(name, kind, marks=pytest.mark.slow) if (name, kind) == ("d3q19", "bgk") else (name, kind)
    for name, kind in ROWS
]
GRAD_KINDS = [pytest.param(k, marks=pytest.mark.slow) for k in ("bgk", "trt", "mrt")] + ["kbc"]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(("name", "kind"), SHAPE_CASES)
def test_shape_dtype_jit_vmap(lb_model, name, kind, dtype):
    """Shape and dtype contract of lattice_step, explicit_rhs and conserved_totals; float32 stays float32.

    The (*grid, q) shape is kept; jit, vmap over a batch axis and eager agree at round-off (n_ops = ops_per_step).
    """
    m = _model(lb_model, name, kind, "walled")
    tag = np.dtype(dtype).name
    f = _state(m.lattice, m.shape, seed=10, dtype=dtype)
    out = m.lattice_step(f, 0.0, {})
    assert out.shape == f.shape
    assert out.dtype == dtype
    assert m.explicit_rhs(f, 0.0, {}).dtype == dtype
    assert m.conserved_totals(f).dtype == dtype
    assert m.velocity(f, {}).shape == (*m.shape, m.lattice.d)
    oj = eqx.filter_jit(lambda mm, g: mm.lattice_step(g, 0.0, {}))(m, f)
    assert oj.dtype == dtype
    assert_array_roundoff(oj, out, n_ops=m.ops_per_step(), dtype=tag, label=f"{name}_{kind}_jit_{tag}")
    batch = jnp.stack([f, _state(m.lattice, m.shape, seed=11, dtype=dtype)])
    ov = jax.vmap(lambda g: m.lattice_step(g, 0.0, {}))(batch)
    assert ov.dtype == dtype
    assert_array_roundoff(ov[0], out, n_ops=m.ops_per_step(), dtype=tag, label=f"{name}_{kind}_vmap_{tag}")


@pytest.mark.parametrize("kind", GRAD_KINDS)
def test_check_grads(lb_model, kind):
    """lattice_step is smooth in (f, F) off <dh|dh> = 0: fwd and rev check_grads, order 1, D2Q9 walled channel.

    KBC uses the finite-difference step 1e-6 (amendment 4: gamma's curvature) and is unforced.
    """
    m = _model(lb_model, "d2q9", kind, "walled")
    f = _state(m.lattice, m.shape, seed=12, amp=0.1)
    eps = 1e-6 if kind == "kbc" else None
    check_grads(jax.jit(lambda g: m.lattice_step(g, 0.0, {})), (f,), order=1, modes=("fwd", "rev"), eps=eps)
    if kind != "kbc":
        force = _force(m.lattice, m.shape)
        check_grads(
            jax.jit(lambda g, F: m.lattice_step(g, 0.0, {"force": F})), (f, force), order=1, modes=("fwd", "rev")
        )


def test_no_retrace(lb_model):
    """Repeated jitted steps with equal shapes trace once (eqx.debug.assert_max_traces)."""
    m = _model(lb_model, "d2q9", "trt", "zouhe")

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(g):
        return LatticeBoltzmannStep().step(m, g, None, 0.0, 1.0, {})[0]

    jr = jax.jit(run)
    jr(_state(m.lattice, m.shape, seed=13))
    jr(_state(m.lattice, m.shape, seed=14))


# --------------------------------------------------------------------------------------------
# row part (step 8): the registered row classes and the CATALOG checks on their smoke cases
# --------------------------------------------------------------------------------------------

ROW_CLASS = {
    "lbm.d2q9.bgk": (M.LBMD2Q9BGK, "d2q9", BGK),
    "lbm.d2q9.trt": (M.LBMD2Q9TRT, "d2q9", TRT),
    "lbm.d2q9.mrt": (M.LBMD2Q9MRT, "d2q9", MRT),
    "lbm.d2q9.kbc": (M.LBMD2Q9KBC, "d2q9", KBC),
    "lbm.d3q19.bgk": (M.LBMD3Q19BGK, "d3q19", BGK),
    "lbm.d3q19.trt": (M.LBMD3Q19TRT, "d3q19", TRT),
    "lbm.d3q27.bgk": (M.LBMD3Q27BGK, "d3q27", BGK),
    "lbm.d3q27.trt": (M.LBMD3Q27TRT, "d3q27", TRT),
    "lbm.d3q27.kbc": (M.LBMD3Q27KBC, "d3q27", KBC),
}
LBM_ENTRIES = {e.metadata.key: e for e in registry.select(family="lbm")}


@pytest.mark.parametrize("key", list(ROW_CLASS))
def test_row_class_fixes_lattice_and_collision(key):
    """Each row class carries its metadata, row_lattice and row_collision and builds with them (section 3.6)."""
    cls, name, kind = ROW_CLASS[key]
    assert cls.metadata.key == key
    assert (cls.row_lattice, cls.row_collision) == (name, kind)
    lat = lattice(name)
    m = cls(lat, kind(lat, TAU), (4,) * lat.d)
    assert m.boundaries == ()
    assert m.symmetry_actions() != ()


ROW_INVALID = {
    "row_lattice": ("lattice", lambda: M.LBMD3Q19BGK(d3q27(), BGK(d3q27(), TAU), (4, 4, 4))),
    "row_collision": ("collision", lambda: M.LBMD2Q9BGK(d2q9(), TRT(d2q9(), TAU), (4, 4))),
    "row_kbc_lattice": ("lattice", lambda: M.LBMD3Q27KBC(d2q9(), KBC(d2q9(), TAU), (4, 4))),
}


@pytest.mark.parametrize("rule", list(ROW_INVALID))
def test_row_invalid_config_raises(rule):
    """Row classes reject a lattice or collision class that is not the row's (section 2.2, Phase 03 rule (iii))."""
    field, build = ROW_INVALID[rule]
    with pytest.raises(ValueError, match=field):
        build()


@pytest.mark.parametrize("inv", ["translation", "rotation_reflection"])
@pytest.mark.parametrize("key", list(ROW_CLASS))
def test_row_catalog_symmetry_checks(key, inv):
    """CATALOG translation and rotation_reflection on every row's smoke case, selected by key.

    Periodic shifts and the grid symmetry group commute with the lattice step (velocity-set isotropy, Qian et al.
    1992); section 4.1 makes this file the holder of these checks for all nine rows whatever step B decides.
    """
    entry = LBM_ENTRIES[key]
    assert type(entry.smoke_case().model) is ROW_CLASS[key][0]
    CATALOG[inv](entry, entry.smoke_case())

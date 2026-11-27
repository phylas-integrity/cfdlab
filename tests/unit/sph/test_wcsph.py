"""cfdlab.sph.wcsph, delta_sph and cases: WCSPH and delta-WCSPH models and builders (contract sections 3.6, 3.8).

Sections: the right-hand side against a dense NumPy evaluation of the section 3.4 pair formulas (no cell list), the
dummy-wall tank (wall slots get zero tendencies, wall mass rho_w V_w0), linear momentum under PredictorKDK, hand values
of the totals and of max_stable_dt, the sticky-flag merge (revision 5), the case builders, then the unit checklist
(invalid config, int config, shape/dtype/jit/vmap, check_grads, retracing).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.particles.cell_list import CellListSpec, neighbour_list
from cfdlab.particles.container import ParticleContainer
from cfdlab.particles.kdk import PredictorKDK
from cfdlab.sph.cases import (
    dam_break_state,
    droplet_state,
    front_position,
    hydrostatic_tank_state,
    periodic_box_state,
    perturbed_lattice,
    sph_objective,
    taylor_green_state,
)
from cfdlab.sph.delta_sph import DeltaWCSPH
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.kernels import CubicSpline, WendlandC2
from cfdlab.sph.operators import pair_geometry
from cfdlab.sph.walls import SPHState
from cfdlab.sph.wcsph import WCSPH, AbstractSPHModel
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

C_PAIR = 120  # flops of one pair interaction of the full WCSPH right-hand side (row ops_pair)
TAU = 2.0 * math.pi


def _state(x, v, rho, vol, is_wall=None, active=None, dtype=jnp.float64):
    x = jnp.asarray(x, dtype)
    cap, d = x.shape
    c = ParticleContainer(
        positions=x,
        velocities=jnp.asarray(v, dtype),
        volumes=jnp.asarray(vol, dtype),
        active=jnp.ones(cap, bool) if active is None else jnp.asarray(active, bool),
        overflow=jnp.zeros((), bool),
        ndim=d,
    )
    wall = jnp.zeros(cap, bool) if is_wall is None else jnp.asarray(is_wall, bool)
    return SPHState(particles=c, rho=jnp.asarray(rho, dtype), is_wall=wall, nl_overflow=jnp.zeros((), bool))


def _open_spec(h, lower=(-2.0, -2.0), upper=(3.0, 3.0), max_neighbours=16):
    return CellListSpec(
        lower=lower,
        upper=upper,
        periodic=(False, False),
        cutoff=2.0 * h,
        max_per_cell=16,
        max_neighbours=max_neighbours,
        ndim=2,
    )


def _model(cls, spec, h, cap, *, alpha=0.0, nu=0.0, eta=0.01, delta=0.1, wall=None, c0=10.0):
    kw = {
        "kernel": WendlandC2(ndim=2),
        "eos": TaitEOS(rho0=1.0, c0=c0),
        "spec": spec,
        "h": h,
        "alpha": alpha,
        "nu": nu,
        "eta": eta,
        "wall": wall,
        "ops_pair": C_PAIR,
        "cap": cap,
    }
    return DeltaWCSPH(delta=delta, **kw) if cls is DeltaWCSPH else WCSPH(**kw)


def _wendland_dwdr(r, h):
    """dW/dr of the 2D Wendland C2 kernel by hand: W = 7/(4 pi h^2) (1 - q/2)^4 (2q + 1), dw/dq = -5 q (1 - q/2)^3."""
    q = r / h
    return np.where(q < 2.0, 7.0 / (4.0 * np.pi * h**3) * (-5.0 * q * (1.0 - q / 2.0) ** 3), 0.0)


def _dense_rhs(x, v, rho, p, m, live, h, c0, alpha, nu, eta, delta, g):
    """All-pairs NumPy evaluation of the section 3.4 pair formulas (non-periodic), the test oracle."""
    n = x.shape[0]
    a = np.zeros_like(x)
    drho = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if i == j or not (live[i] and live[j]):
                continue
            xij, vij = x[i] - x[j], v[i] - v[j]
            r = math.sqrt(xij @ xij)
            if not r < 2.0 * h:
                continue
            gw = _wendland_dwdr(r, h) * xij / r
            a[i] -= m[j] * (p[i] / rho[i] ** 2 + p[j] / rho[j] ** 2) * gw
            vx = vij @ xij
            if vx < 0:
                pi_ij = -alpha * c0 * h * vx / (0.5 * (rho[i] + rho[j]) * (r * r + 0.01 * h * h))
                a[i] -= m[j] * pi_ij * gw
            coef = nu * (rho[i] + rho[j]) / (rho[i] * rho[j]) * (xij @ gw) / (r * r + eta * eta * h * h)
            a[i] += m[j] * coef * vij
            drho[i] += m[j] * vij @ gw
            psi = 2.0 * (rho[j] - rho[i]) * (-xij) / (r * r + 0.01 * h * h)
            drho[i] += delta * h * c0 * (m[j] / rho[j]) * psi @ gw
        a[i] += g
    return a, drho


def _hand_state():
    """Five slots: four fluid particles in one kernel support, the last slot inactive."""
    x = [[0.0, 0.0], [0.6, 0.2], [0.1, 0.7], [-0.4, 0.3], [9.0, 9.0]]
    v = [[0.1, 0.0], [-0.2, 0.3], [0.05, -0.1], [0.3, 0.2], [1.0, 1.0]]
    rho = [1.02, 0.99, 1.01, 0.97, 1.0]
    vol = [0.25, 0.25, 0.2, 0.3, 0.25]
    return _state(x, v, rho, vol, active=[True, True, True, True, False])


# --------------------------------------------------------------------------------------------
# right-hand side
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls",
    [pytest.param(WCSPH, marks=pytest.mark.slow), DeltaWCSPH],  # wcsph: measured 12.2 s loaded (amendment 1)
    ids=["wcsph", "delta"],
)
def test_rhs_matches_dense_pair_formulas(cls):
    """Section 3.6: a = pressure + artificial + Morris viscosity + g, drho = continuity (+ delta-SPH), hand formulas."""
    s = _hand_state()
    h, g = 0.5, np.array([0.0, -1.0])
    delta = 0.1 if cls is DeltaWCSPH else 0.0
    model = _model(cls, _open_spec(h), h, 5, alpha=0.1, nu=0.01, eta=0.01, delta=0.1)
    tend = model.explicit_rhs(s, 0.0, {"g": jnp.asarray(g)})
    x, v, rho = (np.asarray(t) for t in (s.particles.positions, s.particles.velocities, s.rho))
    p = np.asarray(model.eos.pressure(s.rho))
    m = np.asarray(s.particles.volumes) * 1.0
    live = np.asarray(s.particles.active)
    a, drho = _dense_rhs(x, v, rho, p, m, live, h, 10.0, 0.1, 0.01, 0.01, delta, g)
    a[~live], drho[~live] = 0.0, 0.0
    assert_array_roundoff(tend.particles.velocities, a, n_ops=C_PAIR * 4, dtype="float64", label="wcsph_rhs_a")
    assert_array_roundoff(tend.rho, drho, n_ops=C_PAIR * 4, dtype="float64", label="wcsph_rhs_drho")
    v_expect = np.where(live[:, None], v, 0.0)
    assert jnp.array_equal(tend.particles.positions, jnp.asarray(v_expect))
    assert jnp.array_equal(tend.particles.volumes, jnp.zeros(5))
    assert not bool(tend.nl_overflow)
    zero = model.implicit_rhs(s, 0.0, {})
    assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(zero) if leaf.dtype != jnp.bool_)


@pytest.mark.slow  # measured 13.4 s on the loaded laptop (amendment 1 ruling applies)
def test_dummy_wall_tank_rhs():
    """Section 3.5/3.6: wall slots get zero tendencies; fluid sums use the Adami values and wall mass rho_w V_w0."""
    s, cfg = hydrostatic_tank_state(4)
    h, spec, wall = cfg["h"], cfg["spec"], cfg["wall"]
    cap = s.rho.shape[0]
    model = _model(DeltaWCSPH, spec, h, cap, alpha=0.1, delta=0.1, wall=wall, c0=cfg["c0"])
    g = cfg["g"]
    tend = model.explicit_rhs(s, 0.0, {"g": g})
    isw = np.asarray(s.is_wall)
    assert isw.any()
    assert (~isw).any()
    assert not np.any(np.asarray(tend.particles.velocities)[isw])
    assert not np.any(np.asarray(tend.rho)[isw])
    assert not np.any(np.asarray(tend.particles.positions)[isw])
    nl = neighbour_list(s.particles, spec)
    pg = pair_geometry(s.particles.positions, s.particles.active, nl, spec, model.kernel, h)
    p, rho, v = (np.asarray(t) for t in wall.wall_values(s, pg, model.eos, g))
    vol = np.asarray(s.particles.volumes)
    m = np.where(isw, rho * vol, 1.0 * vol)
    x = np.asarray(s.particles.positions)
    a, drho = _dense_rhs(x, v, rho, p, m, np.ones(cap, bool), h, cfg["c0"], 0.1, 0.0, 0.01, 0.1, np.asarray(g))
    fl = ~isw
    n_ops = C_PAIR * spec.max_neighbours
    assert_array_roundoff(np.asarray(tend.particles.velocities)[fl], a[fl], n_ops=n_ops, dtype="float64", label="a")
    assert_array_roundoff(np.asarray(tend.rho)[fl], drho[fl], n_ops=n_ops, dtype="float64", label="drho")


def test_tank_state_counts_and_density():
    """hydrostatic_tank_state: 50 fluid + 90 wall particles at nx = 10, density eos.density(rho0 g (H - y))."""
    s, cfg = hydrostatic_tank_state(10)
    isw = np.asarray(s.is_wall)
    assert (int((~isw).sum()), int(isw.sum())) == (50, 90)
    y = s.particles.positions[:, 1]
    expect = cfg["eos"].density(1.0 * 1.0 * (cfg["H"] - y))
    assert_array_roundoff(s.rho[~isw], expect[~isw], n_ops=10, dtype="float64", label="tank_rho")
    assert cfg["H"] == 0.5
    assert cfg["dx"] == 0.1
    assert_roundoff(abs(cfg["h"] - 0.13), scale=0.13, n_ops=2, dtype="float64", label="tank_h")
    assert_roundoff(abs(cfg["c0"] - 10.0 * math.sqrt(0.5)), scale=cfg["c0"], n_ops=4, dtype="float64", label="c0")
    assert jnp.array_equal(cfg["g"], jnp.asarray([0.0, -1.0]))


# --------------------------------------------------------------------------------------------
# conservation, totals, time step, flags
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls",
    [pytest.param(WCSPH, marks=pytest.mark.slow), DeltaWCSPH],  # wcsph: measured 17.6 s loaded (amendment 1)
    ids=["wcsph", "delta"],
)
def test_linear_momentum_kdk_periodic(cls):
    """Antisymmetric pair forces conserve sum m v under PredictorKDK (Monaghan 1992), round-off over 20 steps."""
    s0 = periodic_box_state(8, h_ratio=1.3, key=jax.random.key(0), mean_flow=(0.5, 0.2))
    h = 1.3 / 8
    spec = CellListSpec(
        lower=(0.0, 0.0),
        upper=(1.0, 1.0),
        periodic=(True, True),
        cutoff=2 * h,
        max_per_cell=16,
        max_neighbours=32,
        ndim=2,
    )
    model = _model(cls, spec, h, 64, alpha=0.1, nu=0.01, eta=0.01, delta=0.1)
    n = 20
    s1, _ = integrate(
        model, PredictorKDK(), s0, t0=0.0, dt=0.25 * h / 13, n_snapshots=1, recorder=SnapshotRecorder((), n), params={}
    )
    p0, p1 = model.total_momentum(s0), model.total_momentum(s1)
    assert float(jnp.min(jnp.abs(p0))) > 0.1  # non-vacuous total, P(0) near the mean flow (0.5, 0.2)
    m = s0.particles.volumes
    scale = max(float(jnp.max(jnp.sum(m[:, None] * jnp.abs(t.particles.velocities), axis=0))) for t in (s0, s1))
    assert_roundoff(
        float(jnp.max(jnp.abs(p1 - p0))),
        scale=scale,
        n_ops=n * model.ops_per_step(),
        dtype="float64",
        label=f"{cls.__name__}:momentum",
    )
    assert jnp.array_equal(model.conserved_totals(s1), p1)
    assert not bool(s1.nl_overflow)


def test_totals_hand_values():
    """total_momentum, angular_momentum (2D, z component), kinetic_energy and sph_objective over fluid slots only."""
    x = [[1.0, 2.0], [0.5, -1.0], [3.0, 3.0], [7.0, 7.0]]
    v = [[1.0, 0.0], [0.0, 2.0], [5.0, 5.0], [9.0, 9.0]]
    s = _state(
        x, v, [1.0] * 4, [2.0, 0.5, 1.0, 1.0], is_wall=[False, False, True, False], active=[True, True, True, False]
    )
    model = _model(WCSPH, _open_spec(0.5, upper=(8.0, 8.0)), 0.5, 4)
    # masses rho0 V = (2, 0.5); P = (2, 1); L = 2 (1*0 - 2*1) + 0.5 (0.5*2 - (-1)*0) = -3.5; E = (2*1 + 0.5*4) / 2 = 2
    assert jnp.array_equal(model.total_momentum(s), jnp.asarray([2.0, 1.0]))
    assert float(model.angular_momentum(s)) == -3.5
    assert float(model.kinetic_energy(s)) == 2.0
    assert float(sph_objective(s)) == 2.5  # (1 + 4) / 2


def test_max_stable_dt_hand_values():
    """Morris, Fox and Zhu 1997: min(0.25 h / (c0 + max|v|), 0.125 h^2 / nu, 0.25 sqrt(h / |g|)); zero terms drop."""
    s = _state([[0.0, 0.0], [0.3, 0.0]], [[3.0, 4.0], [0.0, 1.0]], [1.0, 1.0], [0.1, 0.1])
    h = 0.5
    spec = _open_spec(h)
    acoustic = 0.25 * 0.5 / (10.0 + 5.0)
    got = float(_model(WCSPH, spec, h, 2).max_stable_dt(s, {}))
    assert_roundoff(abs(got - acoustic), scale=acoustic, n_ops=4, dtype="float64", label="dt_acoustic")
    visc = float(_model(DeltaWCSPH, spec, h, 2, nu=10.0).max_stable_dt(s, {}))
    assert_roundoff(abs(visc - 0.125 * 0.25 / 10.0), scale=visc, n_ops=4, dtype="float64", label="dt_viscous")
    grav = float(_model(WCSPH, spec, h, 2).max_stable_dt(s, {"g": jnp.asarray([0.0, -2000.0])}))
    expect = 0.25 * math.sqrt(0.5 / 2000.0)
    assert_roundoff(abs(grav - expect), scale=expect, n_ops=6, dtype="float64", label="dt_gravity")
    assert expect < acoustic


def test_split_merge_and_sticky_flags():
    """Revision 5 sticky-flag rule: the tendency carries the list overflow and merge_flags ORs it into the state."""
    s = _hand_state()
    model = _model(WCSPH, _open_spec(0.5, max_neighbours=1), 0.5, 5)
    assert isinstance(model, AbstractSPHModel)
    x, v, aux = model.split_state(s)
    assert x is s.particles.positions
    assert v is s.particles.velocities
    assert aux is s.rho
    back = model.merge_state(2.0 * x, -v, aux + 1.0, s)
    assert jnp.array_equal(back.particles.positions, 2.0 * x)
    assert jnp.array_equal(back.rho, s.rho + 1.0)
    assert jnp.array_equal(back.is_wall, s.is_wall)
    assert back.nl_overflow is s.nl_overflow
    tend = model.explicit_rhs(s, 0.0, {})
    assert bool(tend.nl_overflow)
    merged = model.merge_flags(s, tend)
    assert bool(merged.nl_overflow)
    assert not bool(merged.particles.overflow)
    assert merged.rho is s.rho
    flagged = eqx.tree_at(lambda t: t.particles.overflow, tend, jnp.ones((), bool))
    assert bool(model.merge_flags(s, flagged).particles.overflow)
    ok = _model(WCSPH, _open_spec(0.5), 0.5, 5).explicit_rhs(s, 0.0, {})
    assert not bool(model.merge_flags(s, ok).nl_overflow)


# --------------------------------------------------------------------------------------------
# case builders (section 3.8)
# --------------------------------------------------------------------------------------------


def test_perturbed_lattice_hand_values():
    """perturbed_lattice: cell-centred lattice (k + 1/2) / n plus amplitude times N(0, 1) of the key."""
    x0 = perturbed_lattice(2, 2, amplitude=0.0, key=jax.random.key(3))
    assert jnp.array_equal(x0, jnp.asarray([[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]]))
    key = jax.random.key(5)
    x = perturbed_lattice(3, 3, amplitude=0.01, key=key)
    assert x.shape == (27, 3)
    lat = perturbed_lattice(3, 3, amplitude=0.0, key=key)
    assert_array_roundoff(x - lat, 0.01 * jax.random.normal(key, (27, 3)), n_ops=2, dtype="float64", label="noise")


def test_periodic_box_state_row_values():
    """Row state (section 4): key split in two (positions, densities), v = (sin 2 pi y, 0.3 cos 2 pi x) + mean flow."""
    key = jax.random.key(0)
    s = periodic_box_state(4, h_ratio=1.3, key=key, mean_flow=(0.5, 0.2))
    k1, k2 = jax.random.split(key)
    x = perturbed_lattice(4, 2, amplitude=0.1 / 4, key=k1)
    assert jnp.array_equal(s.particles.positions, x)
    assert jnp.array_equal(s.rho, 1.0 + 0.01 * jax.random.normal(k2, (16,)))
    v = jnp.stack([jnp.sin(TAU * x[:, 1]) + 0.5, 0.3 * jnp.cos(TAU * x[:, 0]) + 0.2], axis=-1)
    assert_array_roundoff(s.particles.velocities, v, n_ops=8, dtype="float64", label="box_v")
    assert jnp.array_equal(s.particles.volumes, jnp.full(16, 1.0 / 16))
    assert not bool(jnp.any(s.is_wall))
    assert bool(jnp.all(s.particles.active))
    assert not bool(s.nl_overflow)


def test_droplet_state_rigid_rotation():
    """droplet_state: unit square patch, v = omega (-(y - 1/2), x - 1/2) + (0.3, 0.1) + 0.2 N(0, 1), rho = 1."""
    key = jax.random.key(0)
    s = droplet_state(4, omega=2.0, key=key)
    x = s.particles.positions
    assert jnp.array_equal(x, perturbed_lattice(4, 2, amplitude=0.0, key=key))
    rigid = 2.0 * jnp.stack([-(x[:, 1] - 0.5), x[:, 0] - 0.5], axis=-1) + jnp.asarray([0.3, 0.1])
    noise = s.particles.velocities - rigid
    assert_array_roundoff(noise, 0.2 * jax.random.normal(key, (16, 2)), n_ops=8, dtype="float64", label="noise")
    assert jnp.array_equal(s.rho, jnp.ones(16))


def test_dam_break_state_geometry():
    """dam_break_state: a x 2a column (2 na^2 particles) in the corner of a 4a x 2.5a tank, walls outside the tank."""
    s, cfg = dam_break_state(4)
    isw = np.asarray(s.is_wall)
    x = np.asarray(s.particles.positions)
    assert int((~isw).sum()) == 32
    fl = x[~isw]
    assert fl[:, 0].min() == 0.125
    assert fl[:, 0].max() == 0.875
    assert fl[:, 1].max() == 1.875
    w = x[isw]
    outside = (w[:, 0] < 0) | (w[:, 0] > 4.0) | (w[:, 1] < 0)
    assert outside.all()
    assert isw.sum() > 0
    assert cfg["a"] == 1.0
    assert cfg["dx"] == 0.25
    assert_roundoff(abs(cfg["c0"] - 10.0 * math.sqrt(2.0)), scale=cfg["c0"], n_ops=4, dtype="float64", label="c0")
    expect = cfg["eos"].density(1.0 * (2.0 - s.particles.positions[:, 1]))
    assert_array_roundoff(s.rho[~isw], expect[~isw], n_ops=10, dtype="float64", label="dam_rho")


def test_taylor_green_state_and_front_position():
    """Taylor-Green field u = -cos 2 pi x sin 2 pi y, v = sin 2 pi x cos 2 pi y on the lattice; front hand value."""
    s, x = taylor_green_state(4, h_ratio=3.0)
    assert jnp.array_equal(x, s.particles.positions)
    u = jnp.stack(
        [-jnp.cos(TAU * x[:, 0]) * jnp.sin(TAU * x[:, 1]), jnp.sin(TAU * x[:, 0]) * jnp.cos(TAU * x[:, 1])], -1
    )
    assert_array_roundoff(s.particles.velocities, u, n_ops=8, dtype="float64", label="tg")
    assert jnp.array_equal(s.particles.volumes, jnp.full(16, 1.0 / 16))
    pts = _state(
        [[0.3, 0.05], [0.9, 0.15], [2.0, 0.3], [5.0, 0.0]],
        jnp.zeros((4, 2)),
        [1.0] * 4,
        [1.0] * 4,
        is_wall=[False, False, False, True],
    )
    # fluid with y < 0 + 2 (0.1): x in {0.3, 0.9}; the wall at x = 5 is excluded; plus dx / 2
    assert_roundoff(
        abs(float(front_position(pts, floor_y=0.0, dx=0.1)) - 0.95), scale=0.95, n_ops=2, dtype="float64", label="front"
    )


# --------------------------------------------------------------------------------------------
# unit checklist
# --------------------------------------------------------------------------------------------

_SPEC = _open_spec(0.5)
_INVALID = {
    "h": (lambda: _model(WCSPH, _SPEC, 0.0, 4), "h"),
    "alpha": (lambda: _model(WCSPH, _SPEC, 0.5, 4, alpha=-0.1), "alpha"),
    "nu": (lambda: _model(DeltaWCSPH, _SPEC, 0.5, 4, nu=-1.0), "nu"),
    "eta": (lambda: _model(WCSPH, _SPEC, 0.5, 4, eta=-0.01), "eta"),
    "delta": (lambda: _model(DeltaWCSPH, _SPEC, 0.5, 4, delta=-0.1), "delta"),
    "cap": (lambda: _model(WCSPH, _SPEC, 0.5, 0), "cap"),
    "ops_pair": (
        lambda: WCSPH(kernel=WendlandC2(ndim=2), eos=TaitEOS(rho0=1.0, c0=10.0), spec=_SPEC, h=0.5, ops_pair=0, cap=4),
        "ops_pair",
    ),
    "cutoff": (lambda: _model(WCSPH, _open_spec(0.4), 0.5, 4), "cutoff"),
    "kernel_ndim": (
        lambda: WCSPH(kernel=WendlandC2(ndim=3), eos=TaitEOS(rho0=1.0, c0=10.0), spec=_SPEC, h=0.5, ops_pair=1, cap=4),
        "ndim",
    ),
    "lattice_n": (lambda: perturbed_lattice(0, 2, amplitude=0.0, key=jax.random.key(0)), "n"),
    "lattice_ndim": (lambda: perturbed_lattice(4, 4, amplitude=0.0, key=jax.random.key(0)), "ndim"),
    "box_h_ratio": (lambda: periodic_box_state(4, h_ratio=0.0, key=jax.random.key(0), mean_flow=(0.0, 0.0)), "h_ratio"),
    "box_mean_flow": (lambda: periodic_box_state(4, h_ratio=1.3, key=jax.random.key(0), mean_flow=(0.0,)), "mean_flow"),
    "tank_nx": (lambda: hydrostatic_tank_state(1), "nx"),
    "front_dx": (lambda: front_position(_hand_state(), floor_y=0.0, dx=0.0), "dx"),
}


@pytest.mark.parametrize("rule", list(_INVALID))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules (h <= 0; alpha, delta, nu, eta < 0) plus stricter checks of the builders."""
    make, field = _INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()


def test_int_config_accepted():
    """Integer configuration equals its float values (static floats coerced by converter=float)."""
    a = DeltaWCSPH(
        kernel=WendlandC2(ndim=2),
        eos=TaitEOS(rho0=1, c0=10),
        spec=_open_spec(1.0),
        h=1,
        alpha=0,
        nu=0,
        eta=0,
        delta=1,
        ops_pair=120,
        cap=4,
    )
    b = DeltaWCSPH(
        kernel=WendlandC2(ndim=2),
        eos=TaitEOS(rho0=1.0, c0=10.0),
        spec=_open_spec(1.0),
        h=1.0,
        alpha=0.0,
        nu=0.0,
        eta=0.0,
        delta=1.0,
        ops_pair=120,
        cap=4,
    )
    assert a == b
    assert all(isinstance(getattr(a, f), float) for f in ("h", "alpha", "nu", "eta", "delta"))
    assert (
        WCSPH(
            kernel=CubicSpline(ndim=2), eos=TaitEOS(rho0=1.0, c0=10.0), spec=_open_spec(1.0), h=1, ops_pair=1, cap=1
        ).h
        == 1.0
    )


@pytest.mark.parametrize(
    "dtype",
    [pytest.param(jnp.float32, marks=pytest.mark.slow), jnp.float64],  # float32: measured 21.5 s loaded (amendment 1)
    ids=["float32", "float64"],
)
def test_shape_dtype_jit_vmap(dtype):
    """explicit_rhs keeps the state structure and dtype (float32 stays float32); jit, vmap and eager agree."""
    tag = str(np.dtype(dtype))
    s = jax.tree.map(lambda t: t.astype(dtype) if jnp.issubdtype(t.dtype, jnp.floating) else t, _hand_state())
    model = _model(DeltaWCSPH, _SPEC, 0.5, 5, alpha=0.1, nu=0.01)
    params = {"g": jnp.asarray([0.0, -1.0], dtype)}
    out = model.explicit_rhs(s, 0.0, params)
    jit_out = eqx.filter_jit(model.explicit_rhs)(s, 0.0, params)
    vs = jnp.stack([s.particles.velocities, 0.5 * s.particles.velocities])
    vm = jax.vmap(lambda v_: model.explicit_rhs(eqx.tree_at(lambda t: t.particles.velocities, s, v_), 0.0, params))(vs)
    for a, b, c in zip(jax.tree.leaves(out), jax.tree.leaves(jit_out), jax.tree.leaves(vm), strict=True):
        assert a.dtype == b.dtype == c.dtype
        assert c.shape == (2, *a.shape)
        if jnp.issubdtype(a.dtype, jnp.floating):
            assert a.dtype == dtype
            assert_array_roundoff(b, a, n_ops=C_PAIR * 4, dtype=tag, label=f"jit_{tag}")
            assert_array_roundoff(c[0], a, n_ops=C_PAIR * 4, dtype=tag, label=f"vmap_{tag}")
    for f in (model.total_momentum, model.angular_momentum, model.kinetic_energy, sph_objective):
        assert f(s).dtype == dtype
    assert model.max_stable_dt(s, params).dtype == dtype


@pytest.mark.slow  # measured 14.9 s on the loaded laptop (amendment 1 ruling applies)
def test_check_grads():
    """The alpha = 0 delta-WCSPH right-hand side is smooth in x, v and rho away from q = 2 (section 6): fwd, rev."""
    s = _hand_state()
    model = _model(DeltaWCSPH, _SPEC, 0.5, 5, nu=0.01, delta=0.1)

    def f(x, v, rho):
        x, v, rho = jnp.asarray(x), jnp.asarray(v), jnp.asarray(rho)
        st = eqx.tree_at(lambda t: (t.particles.positions, t.particles.velocities, t.rho), s, (x, v, rho))
        tend = model.explicit_rhs(st, 0.0, {})
        return tend.particles.velocities, tend.rho

    check_grads(f, (s.particles.positions, s.particles.velocities, s.rho), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted right-hand sides with equal shapes trace once (eqx.debug.assert_max_traces)."""
    s = _hand_state()
    model = _model(WCSPH, _SPEC, 0.5, 5, alpha=0.1)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(v):
        return model.explicit_rhs(eqx.tree_at(lambda t: t.particles.velocities, s, v), 0.0, {}).particles.velocities

    jr = jax.jit(run)
    jr(s.particles.velocities)
    jr(2.0 * s.particles.velocities)

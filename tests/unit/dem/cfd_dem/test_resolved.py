"""cfdlab.dem.cfd_dem.resolved: resolved CFD-DEM exchange operators (contract 3.14, P09-C10 operators only).

Sections: equal-area sphere markers (counts, owners, radius, Archimedes bands, weights), rigid marker velocity
(hand value, exact interpolation of a rigid motion through ``J``), particle load (hand value, exact force and torque
balance against ``spread`` per face set), inactive slots, ValueError rules, int config, shape, dtype, jit, vmap, AD
and retracing.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.field import make_field
from cfdlab.dem.cfd_dem.resolved import particle_load, rigid_marker_velocity, sphere_marker_owner, sphere_markers
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.kernels import Peskin4, Roma3
from cfdlab.ibm.transfer import LagrangianBody, interpolate, spread
from cfdlab.particles.container import ParticleContainer
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

F64 = "float64"
H = 1.0 / 16
KERNELS = {"peskin4": Peskin4(), "roma3": Roma3()}
# jitted for speed (static grid, location and kernel); the transfer operators are tested in tests/unit/ibm
_interp = eqx.filter_jit(interpolate)
_spread = eqx.filter_jit(spread)


def _particles(x, active=None, dtype=jnp.float64):
    x = np.asarray(x, float)
    cap = x.shape[0]
    active = np.ones(cap, bool) if active is None else np.asarray(active, bool)
    return ParticleContainer(
        positions=jnp.asarray(x, dtype),
        velocities=jnp.zeros((cap, 3), dtype),
        volumes=jnp.ones((cap,), dtype),
        active=jnp.asarray(active),
        overflow=jnp.asarray(False),
        ndim=3,
    )


def _grid(n=16):
    return StaggeredGrid(shape=(n, n, n), lower=(0.0,) * 3, upper=(1.0,) * 3, periodic=(True,) * 3, halo=1)


# two spheres well inside the unit cube (no stencil wraps), plus an inactive slot holding garbage
X2 = np.asarray([[0.37, 0.41, 0.52], [0.66, 0.58, 0.44], [9.0, 9.0, 9.0]])
R2 = np.asarray([0.1, 0.05, 0.0])
ACT2 = np.asarray([True, True, False])
N2 = (33, 9)  # ceil(4 pi r^2 / h^2): 32.17 -> 33, 8.04 -> 9
CAP_M = 48


def _two(dtype=jnp.float64):
    pc = _particles(X2, ACT2, dtype)
    return pc, sphere_markers(pc, jnp.asarray(R2, dtype), H, CAP_M), sphere_marker_owner(pc, jnp.asarray(R2), H, CAP_M)


# --------------------------------------------------------------------------------------------
# sphere markers
# --------------------------------------------------------------------------------------------


def test_sphere_markers_layout():
    """n_p = ceil(4 pi r_p^2 / h^2) markers per active sphere, contiguous in slot order; inactive slots get none."""
    _, body, owner = _two()
    n = sum(N2)
    assert body.markers.positions.shape == (CAP_M, 3)
    assert int(body.markers.active.sum()) == n
    assert bool(jnp.all(body.markers.active[:n]))
    assert not bool(jnp.any(body.markers.active[n:]))
    expect = np.concatenate([np.zeros(N2[0], int), np.ones(N2[1], int), np.zeros(CAP_M - n, int)])
    assert np.array_equal(np.asarray(owner), expect)
    assert owner.dtype == jnp.int32
    for p, n_p in enumerate(N2):
        assert n_p == math.ceil(4.0 * math.pi * R2[p] ** 2 / H**2)


def test_sphere_markers_on_sphere_with_equal_area():
    """Fibonacci lattice (Gonzalez 2010): markers on the sphere, equal-area Archimedes bands, equal weights.

    |X_k - x_p| = r_p, z_k = r_p (1 - (2k + 1) / n_p), Delta V_k = 4 pi r_p^2 h / n_p summing to 4 pi r_p^2 h.
    """
    _, body, _ = _two()
    x = np.asarray(body.markers.positions)
    w = np.asarray(body.weights)
    start = 0
    for p, n_p in enumerate(N2):
        sl = slice(start, start + n_p)
        rel = x[sl] - X2[p]
        dist = np.linalg.norm(rel, axis=1)
        assert_array_roundoff(dist, np.full(n_p, R2[p]), n_ops=10, dtype=F64, label=f"marker_radius_{p}")
        z = R2[p] * (1.0 - (2.0 * np.arange(n_p) + 1.0) / n_p)
        assert_array_roundoff(rel[:, 2], z, n_ops=10, dtype=F64, label=f"marker_bands_{p}")
        area = 4.0 * math.pi * R2[p] ** 2
        assert_array_roundoff(w[sl], np.full(n_p, area * H / n_p), n_ops=6, dtype=F64, label=f"marker_weight_{p}")
        assert_roundoff(w[sl].sum() - area * H, scale=area * H, n_ops=n_p + 6, dtype=F64, label=f"weight_sum_{p}")
        start += n_p
    assert np.all(w[start:] == 0.0)
    assert np.array_equal(np.asarray(body.markers.volumes), w)
    assert np.all(np.asarray(body.velocity) == 0.0)


def test_sphere_markers_scalar_radius():
    """A scalar radius applies to every active slot (same markers as the broadcast array)."""
    pc = _particles(X2[:2])
    a = sphere_markers(pc, 0.05, H, 32)
    b = sphere_markers(pc, jnp.full((2,), 0.05), H, 32)
    assert int(a.markers.active.sum()) == 18
    assert np.array_equal(np.asarray(a.markers.positions), np.asarray(b.markers.positions))
    assert np.array_equal(np.asarray(a.weights), np.asarray(b.weights))


# --------------------------------------------------------------------------------------------
# rigid marker velocity
# --------------------------------------------------------------------------------------------


def test_rigid_marker_velocity_hand():
    """U_k = v_p + omega_p x (X_k - x_p) for the owner p; hand value at one marker, zero on inactive slots."""
    pc = _particles([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    markers = ParticleContainer(
        positions=jnp.asarray([[1.0, 2.0, 4.0], [0.5, 0.0, 0.0], [7.0, 7.0, 7.0]]),
        velocities=jnp.zeros((3, 3)),
        volumes=jnp.ones(3),
        active=jnp.asarray([True, True, False]),
        overflow=jnp.asarray(False),
        ndim=3,
    )
    body = LagrangianBody(markers=markers, weights=jnp.ones(3), velocity=jnp.zeros((3, 3)))
    owner = jnp.asarray([1, 0, 0], jnp.int32)
    v = jnp.asarray([[0.0, 0.0, 1.0], [1.0, -1.0, 0.5]])
    om = jnp.asarray([[0.0, 0.0, 2.0], [3.0, 0.0, 0.0]])
    u = rigid_marker_velocity(body, owner, v, om, pc.positions)
    # marker 0: r = (0, 0, 1), omega x r = (3, 0, 0) x (0, 0, 1) = (0, -3, 0); marker 1: (0, 0, 2) x (0.5, 0, 0)
    expect = np.asarray([[1.0, -4.0, 0.5], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    assert_array_roundoff(u, expect, n_ops=8, dtype=F64, label="rigid_velocity_hand")


@pytest.mark.parametrize("kernel", list(KERNELS))
def test_rigid_motion_interpolated_exactly(kernel):
    """Definition check: J is exact on linear fields (zero first kernel moment, Peskin 2002).

    A rigid motion U(x) = V + Omega x (x - x_0) on the faces interpolates to rigid_marker_velocity on every marker.
    """
    pc, body, owner = _two()
    g = _grid()
    big_v, big_om, x0 = np.asarray([0.3, -0.2, 0.1]), np.asarray([0.7, -1.1, 0.4]), np.asarray([0.5, 0.5, 0.5])
    v = big_v + np.cross(big_om, X2 - x0)
    om = np.tile(big_om, (3, 1))
    u_k = rigid_marker_velocity(body, owner, jnp.asarray(v), jnp.asarray(om), pc.positions)
    scale = float(np.max(np.abs(np.asarray(u_k))))
    for d in range(3):
        loc = f"face{d}"
        xf = np.asarray(g.coordinates(loc))
        field = big_v[d] + np.cross(big_om, xf - x0)[..., d]
        got = _interp(make_field(jnp.asarray(field)[..., None], g, loc, ("u",)), body, KERNELS[kernel])
        err = float(np.max(np.abs(np.asarray(got - u_k[:, d]))))
        assert_roundoff(err, scale=scale, n_ops=64 * 4, dtype=F64, label=f"rigid_interp_{kernel}_{d}")


# --------------------------------------------------------------------------------------------
# particle load and the exact exchange balance
# --------------------------------------------------------------------------------------------


def test_particle_load_hand():
    """F_p = -sum_k F_k dV_k and T_p = -sum_k (X_k - x_p) x F_k dV_k over the markers owned by p (hand values)."""
    markers = ParticleContainer(
        positions=jnp.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 2.0, 3.0], [5.0, 5.0, 5.0]]),
        velocities=jnp.zeros((4, 3)),
        volumes=jnp.ones(4),
        active=jnp.asarray([True, True, True, False]),
        overflow=jnp.asarray(False),
        ndim=3,
    )
    body = LagrangianBody(markers=markers, weights=jnp.asarray([2.0, 0.5, 1.0, 9.0]), velocity=jnp.zeros((4, 3)))
    owner = jnp.asarray([0, 0, 1, 1], jnp.int32)
    x = jnp.asarray([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])
    f = jnp.asarray([[0.0, 1.0, 0.0], [4.0, 0.0, 0.0], [1.0, 0.0, 0.0], [100.0, 100.0, 100.0]])
    force, torque = particle_load(f, body, owner, x, 2)
    # p0: -(2 (0, 1, 0) + 0.5 (4, 0, 0)) = (-2, -2, 0); torque -(2 e_x x e_y + 0.5 e_y x 4 e_x) = -(2 - 2) e_z = 0
    # p1: -(1, 0, 0); torque -(e_z x e_x) = -e_y
    assert_array_roundoff(force, np.asarray([[-2.0, -2.0, 0.0], [-1.0, 0.0, 0.0]]), n_ops=4, dtype=F64, label="f_hand")
    assert_array_roundoff(torque, np.asarray([[0.0, 0.0, 0.0], [0.0, -1.0, 0.0]]), n_ops=8, dtype=F64, label="t_hand")


def _spread_force(f, body, kernel, g):
    """Face force densities S F_d per axis on their own face sets, with the face coordinates."""
    return [
        (np.asarray(_spread(f[:, d], body, kernel, g, f"face{d}").data[..., 0]), np.asarray(g.coordinates(f"face{d}")))
        for d in range(3)
    ]


def _mask_body(body, keep):
    keep = jnp.asarray(keep)
    return eqx.tree_at(
        lambda b: (b.markers.active, b.weights), body, (body.markers.active & keep, jnp.where(keep, body.weights, 0.0))
    )


@pytest.mark.parametrize("kernel", list(KERNELS))
def test_exchange_balance(kernel):
    """Action-reaction (Uhlmann 2005): spread force plus particle load is zero per axis, torques likewise.

    sum_faces S F h^3 + sum_p F_p = 0, and the torque of each sphere's spread force about its centre cancels the
    particle torque, by the kernel partition of unity and zero first moment (Peskin 2002).
    """
    pc, body, owner = _two()
    g = _grid()
    k = KERNELS[kernel]
    m_act = np.asarray(body.markers.active)
    f = jnp.asarray(np.random.default_rng(0).normal(size=(CAP_M, 3)))
    force, torque = particle_load(f, body, owner, pc.positions, 3)
    assert np.all(np.asarray(force[2]) == 0.0)
    assert np.all(np.asarray(torque[2]) == 0.0)
    fdv = np.abs(np.asarray(f)) * np.asarray(body.weights)[:, None]
    scale = float(fdv[m_act].sum())
    h3 = H**3
    for d, (sf, _) in enumerate(_spread_force(f, body, k, g)):
        defect = sf.sum() * h3 + float(force[:, d].sum())
        assert_roundoff(defect, scale=scale, n_ops=64 * CAP_M, dtype=F64, label=f"exchange_force_{kernel}_{d}")
    own = np.asarray(owner)
    for p in range(2):
        parts = _spread_force(f, _mask_body(body, (own == p) & m_act), k, g)
        lever = float(np.max(np.linalg.norm(np.asarray(body.markers.positions)[own == p] - X2[p], axis=1))) + 2 * H
        fluid = np.zeros(3)
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            fluid[a] = ((parts[c][1][..., b] - X2[p, b]) * parts[c][0]).sum() * h3
            fluid[a] -= ((parts[b][1][..., c] - X2[p, c]) * parts[b][0]).sum() * h3
        t_scale = lever * float(fdv[(own == p) & m_act].sum())
        for a in range(3):
            assert_roundoff(
                fluid[a] + float(torque[p, a]),
                scale=t_scale,
                n_ops=64 * CAP_M,
                dtype=F64,
                label=f"exchange_torque_{kernel}_{p}_{a}",
            )


def test_inactive_markers_ignored():
    """Forces, velocities and owners in inactive marker slots never reach the particle load or marker velocity."""
    pc, body, owner = _two()
    n = sum(N2)
    rng = np.random.default_rng(1)
    f = jnp.asarray(rng.normal(size=(CAP_M, 3)))
    garbage = f.at[n:].set(1e30)
    bad_owner = owner.at[n:].set(2)
    a = particle_load(f, body, owner, pc.positions, 3)
    b = particle_load(garbage, body, bad_owner, pc.positions, 3)
    for u, w in zip(a, b, strict=True):
        assert np.array_equal(np.asarray(u), np.asarray(w))
    v = jnp.asarray(rng.normal(size=(3, 3)))
    u = rigid_marker_velocity(body, bad_owner, v, v, pc.positions)
    assert np.all(np.asarray(u[n:]) == 0.0)


# --------------------------------------------------------------------------------------------
# ValueError rules, int config
# --------------------------------------------------------------------------------------------


def _pc2d():
    return ParticleContainer(
        positions=jnp.zeros((1, 2)),
        velocities=jnp.zeros((1, 2)),
        volumes=jnp.ones(1),
        active=jnp.ones(1, bool),
        overflow=jnp.asarray(False),
        ndim=2,
    )


def _load_mismatch():
    pc, body, owner = _two()
    particle_load(jnp.zeros((CAP_M, 3)), body, owner, pc.positions, 2)


INVALID = {
    "markers_ndim": (lambda: sphere_markers(_pc2d(), 0.1, H, 64), "ndim"),
    "markers_h": (lambda: sphere_markers(_particles(X2[:2]), 0.1, 0.0, 64), "h"),
    "markers_radius": (lambda: sphere_markers(_particles(X2[:2]), jnp.asarray([0.1, 0.0]), H, 64), "radius"),
    "markers_radius_shape": (lambda: sphere_markers(_particles(X2[:2]), jnp.ones(3), H, 64), "radius"),
    "markers_capacity": (lambda: sphere_markers(_particles(X2[:2]), 0.1, H, 65), "capacity"),
    "owner_h": (lambda: sphere_marker_owner(_particles(X2[:2]), 0.1, -1.0, 64), "h"),
    "load_n_particles": (_load_mismatch, "n_particles"),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Each value-range rule of the resolved exchange setup raises ValueError naming the field."""
    fn, match = INVALID[rule]
    with pytest.raises(ValueError, match=match):
        fn()


def test_int_config_accepted():
    """Integer radius and spacing are accepted: r = h = 1 gives ceil(4 pi) = 13 markers of weight 4 pi / 13."""
    pc = _particles([[0.0, 0.0, 0.0]])
    body = sphere_markers(pc, 1, 1, 16)
    assert int(body.markers.active.sum()) == 13
    assert int(sphere_marker_owner(pc, 1, 1, 16).sum()) == 0
    assert_roundoff(float(body.weights[0]) - 4.0 * math.pi / 13, scale=1.0, n_ops=4, dtype=F64, label="int_weight")


# --------------------------------------------------------------------------------------------
# shape, dtype, jit, vmap, AD, retracing
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_shape_dtype_jit_vmap(dtype):
    """Shapes (m, 3) and (cap, 3); float32 stays float32; jit and vmap agree with eager; owners are int32."""
    pc, body, owner = _two(dtype)
    tag = str(np.dtype(dtype))
    assert body.markers.positions.dtype == dtype
    assert body.weights.dtype == dtype
    assert body.velocity.dtype == dtype
    rng = np.random.default_rng(2)
    v = jnp.asarray(rng.normal(size=(3, 3)), dtype)
    om = jnp.asarray(rng.normal(size=(3, 3)), dtype)
    fs = jnp.asarray(rng.normal(size=(4, CAP_M, 3)), dtype)

    def vel(vv):
        return rigid_marker_velocity(body, owner, vv, om, pc.positions)

    def load(f):
        return particle_load(f, body, owner, pc.positions, 3)

    u = vel(v)
    assert u.shape == (CAP_M, 3)
    assert u.dtype == dtype
    assert_array_roundoff(jax.jit(vel)(v), u, n_ops=8, dtype=tag, label=f"vel_jit_{tag}")
    vb = jax.vmap(vel)(jnp.stack([v, 2 * v]))
    assert vb.shape == (2, CAP_M, 3)
    assert_array_roundoff(vb[0], u, n_ops=8, dtype=tag, label=f"vel_vmap_{tag}")
    force, torque = load(fs[0])
    for a in (force, torque):
        assert a.shape == (3, 3)
        assert a.dtype == dtype
    jf, jt = jax.jit(load)(fs[0])
    bf, bt = jax.vmap(load)(fs)
    assert bf.shape == (4, 3, 3)
    n_ops = 8 * CAP_M
    assert_array_roundoff(jf, force, n_ops=n_ops, dtype=tag, label=f"load_force_jit_{tag}")
    assert_array_roundoff(jt, torque, n_ops=n_ops, dtype=tag, label=f"load_torque_jit_{tag}")
    assert_array_roundoff(bf[0], force, n_ops=n_ops, dtype=tag, label=f"load_force_vmap_{tag}")
    assert_array_roundoff(bt[0], torque, n_ops=n_ops, dtype=tag, label=f"load_torque_vmap_{tag}")


def test_check_grads():
    """The operators are polynomial (bilinear) in v, omega, x and F: forward and reverse derivatives pass."""
    pc, body, owner = _two()
    rng = np.random.default_rng(3)
    v, om = jnp.asarray(rng.normal(size=(3, 3))), jnp.asarray(rng.normal(size=(3, 3)))
    f = jnp.asarray(rng.normal(size=(CAP_M, 3)))
    j = jnp.asarray
    check_grads(
        lambda a, b, c: rigid_marker_velocity(body, owner, j(a), j(b), j(c)),
        (v, om, pc.positions),
        order=1,
        modes=["fwd", "rev"],
    )
    check_grads(
        lambda a, c: jnp.concatenate([t.ravel() for t in particle_load(j(a), body, owner, j(c), 3)]),
        (f, pc.positions),
        order=1,
        modes=["fwd", "rev"],
    )


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    pc, body, owner = _two()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(f, v):
        u = rigid_marker_velocity(body, owner, v, v, pc.positions)
        return particle_load(f + u, body, owner, pc.positions, 3)[0]

    rng = np.random.default_rng(4)
    for _ in range(3):
        out = run(jnp.asarray(rng.normal(size=(CAP_M, 3))), jnp.asarray(rng.normal(size=(3, 3))))
        assert bool(jnp.all(jnp.isfinite(out)))

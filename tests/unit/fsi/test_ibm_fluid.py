"""Unit tests of cfdlab.fsi.ibm_fluid (contract docs/design/phase-7F.md revision 2, sections 3.8, 8 C03, 16 R1).

``IBMFluid`` wraps the Phase 05 option b stepper (``DirectForcingSSPRK3`` with the exact CG forcing solve, Taira and
Colonius 2007, doi:10.1016/j.jcp.2007.03.005; Couette-calibrated retraction ``r_d / h = 0.42``, Phase 05
amendments 26 to 29) as a moving-marker fluid partition. The load on the structure is the moving-body force of
Uhlmann (2005, doi:10.1016/j.jcp.2005.03.017): the marker forces plus the inner-fluid inertia term. Checked: hand
values of ``ring_body``, ``join_bodies`` and both kinematics; reduction to the Phase 05 step for a body at rest;
``moving_body_load`` equals the load of ``solve``; the interface work identity; the R1 mitigation of section 16 (a
prescribed translation inside a closed ring gives the derived annulus load ``-m_a a`` at ``D / h = 16, 32``, first
order and interface-limited, and dropping the inner-fluid term misses that bound); and the D4 checklist (shape and
dtype incl. vmap, jit equals eager, ValueError rules, int config, check_grads, no retracing).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from jax.test_util import check_grads

from cfdlab.bc.ghost import NoSlip
from cfdlab.bc.staggered import StaggeredVelocityBC
from cfdlab.core.interfaces import Field
from cfdlab.fsi.base import AbstractFluidPartition
from cfdlab.fsi.ibm_fluid import (
    RETRACTION_OVER_H,
    AbstractBodyKinematics,
    IBMFluid,
    RigidKinematics,
    SurfaceKinematics,
    join_bodies,
    moving_body_load,
    ring_body,
)
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.direct_forcing import DirectForcingSSPRK3, assemble_forcing_matrix
from cfdlab.ibm.kernels import Peskin4
from cfdlab.ibm.transfer import LagrangianBody, circle_body, interpolate
from cfdlab.incompressible.mac_model import MACNavierStokes, make_mac
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.krylov import CG
from cfdlab.particles.container import ParticleContainer
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff, assert_within_band

pytestmark = pytest.mark.unit

F64 = jnp.float64
CG_RTOL = 0.0  # forcing-solve configuration (solver setting, not an assertion tolerance; Phase 05 unit tests)
CG_ATOL = 1.0e-10
CG_MAX_STEPS = 2000
NU = 0.05
PARAMS = {"nu": NU}
DT = 0.01
_FACES = ("face0", "face1")


def _cg():
    return CG(rtol=CG_RTOL, atol=CG_ATOL, max_steps=CG_MAX_STEPS)


def _small(dtype=F64):
    """Periodic 16 x 16 box on [0, 1]^2 with one retracted circle (radius 0.2), the whole body rigid."""
    n = 16
    h = 1.0 / n
    model = make_mac(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0))
    cap = math.ceil(2.0 * math.pi * 0.2 / h) + 2
    body = circle_body((0.5, 0.5), 0.2, h, cap, dtype, retraction=RETRACTION_OVER_H * h)
    stepper = DirectForcingSSPRK3(body=body, kernel=Peskin4(), n_forcing_iterations=1, force_solver=_cg())
    kin = RigidKinematics(body=body, moving=body.markers.active, inner_volume=math.pi * 0.2**2)
    return model, stepper, kin


def _fluid(rho_f=1.3, dtype=F64):
    model, stepper, kin = _small(dtype)
    return IBMFluid(model=model, stepper=stepper, body=stepper.body, kinematics=kin, rho_f=rho_f)


def _state(model, dtype=F64):
    """Projected smooth periodic velocity (solenoidal)."""
    x0 = model.grid.coordinates("face0")
    x1 = model.grid.coordinates("face1")
    u = 0.3 * jnp.sin(2.0 * math.pi * x0[..., 1]) + 0.1
    v = 0.2 * jnp.sin(2.0 * math.pi * x1[..., 0]) - 0.05
    return tuple(p.astype(dtype) for p in model.projection((u, v)).velocity)


def _tiny_body(dtype=F64):
    """Three markers by hand: positions (1, 0), (0, 1), (-1, 0); weights 0.5, 0.25, 0.125; one spare slot."""
    pos = jnp.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, 0.0]], dtype)
    active = jnp.asarray([True, True, True, False])
    w = jnp.asarray([0.5, 0.25, 0.125, 0.0], dtype)
    markers = ParticleContainer(
        positions=pos,
        velocities=jnp.zeros_like(pos),
        volumes=w,
        active=active,
        overflow=jnp.asarray(False),
        ndim=2,
    )
    return LagrangianBody(markers=markers, weights=w, velocity=jnp.zeros_like(pos))


def _maxabs(t):
    return max(float(jnp.max(jnp.abs(x))) for x in jax.tree.leaves(t))


def test_is_final_partition_and_kinematics():
    """Abstract/final rule: IBMFluid implements AbstractFluidPartition; both kinematics implement the abstract class."""
    assert issubclass(IBMFluid, AbstractFluidPartition)
    assert not getattr(IBMFluid, "__abstractmethods__", frozenset())
    for cls in (RigidKinematics, SurfaceKinematics):
        assert issubclass(cls, AbstractBodyKinematics)
        assert not getattr(cls, "__abstractmethods__", frozenset())
    assert getattr(AbstractBodyKinematics, "__abstractmethods__", frozenset())


def test_ring_body_hand_value():
    """Section 8 C03: ring_body(R_o, r_d) places n = ceil(2 pi (R_o + r_d) / h) markers on radius R_o + r_d.

    Hand case ``R_o = 1``, ``h = 1/4``, ``r_d = 1/8``: marker radius ``9/8``, ``n = ceil(28.27) = 29``, weights
    ``2 pi (9/8) h / 29`` (circle_body on ``R_o + 2 r_d`` retracted inward by ``r_d``, no Phase 05 edit).
    """
    body = ring_body((0.0, 0.0), 1.0, 0.25, 32, F64, retraction=0.125)
    act = np.asarray(body.markers.active)
    assert int(act.sum()) == 29
    radii = jnp.linalg.norm(body.markers.positions[:29], axis=-1)
    assert_array_roundoff(radii, jnp.full((29,), 1.125, F64), n_ops=8, dtype=F64, label="ring.radius")
    want = 2.0 * math.pi * 1.125 / 29 * 0.25
    assert_array_roundoff(body.weights[:29], jnp.full((29,), want, F64), n_ops=8, dtype=F64, label="ring.weights")
    assert float(jnp.max(jnp.abs(body.weights[29:]))) == 0.0


def test_join_bodies_hand_value():
    """join_bodies concatenates slots: capacity, positions, weights, velocities and active masks in order."""
    a = _tiny_body()
    b = eqx.tree_at(lambda x: x.markers.positions, a, a.markers.positions + 2.0)
    c = join_bodies(a, b)
    assert c.markers.positions.shape == (8, 2)
    np.testing.assert_array_equal(np.asarray(c.markers.positions[:4]), np.asarray(a.markers.positions))
    np.testing.assert_array_equal(np.asarray(c.markers.positions[4:]), np.asarray(b.markers.positions))
    np.testing.assert_array_equal(np.asarray(c.weights), np.concatenate([np.asarray(a.weights)] * 2))
    np.testing.assert_array_equal(np.asarray(c.markers.active), np.asarray([True, True, True, False] * 2))
    assert c.velocity.shape == (8, 2)


def test_rigid_kinematics_hand_value():
    """Section 3.8 RigidKinematics: moving markers at X_ref + (x0 + x1)/2 with velocity (x1 - x0)/dt.

    Hand case ``x0 = 0``, ``x1 = (1/2, 1/4)``, ``dt = 1/2``: shift ``(1/4, 1/8)``, velocity ``(1, 1/2)`` on the
    moving slots 0 and 2; slots 1 (fixed) and 3 (inactive) are unchanged with zero velocity. Exact binary fractions.
    """
    body = _tiny_body()
    kin = RigidKinematics(body=body, moving=jnp.asarray([True, False, True, False]), inner_volume=0.75)
    out = kin.markers(jnp.zeros(2, F64), jnp.asarray([0.5, 0.25], F64), 0.5)
    want_pos = np.asarray([[1.25, 0.125], [0.0, 1.0], [-0.75, 0.125], [0.0, 0.0]])
    want_vel = np.asarray([[1.0, 0.5], [0.0, 0.0], [1.0, 0.5], [0.0, 0.0]])
    np.testing.assert_array_equal(np.asarray(out.markers.positions), want_pos)
    np.testing.assert_array_equal(np.asarray(out.velocity), want_vel)
    np.testing.assert_array_equal(np.asarray(out.weights), np.asarray(body.weights))
    np.testing.assert_array_equal(np.asarray(kin.inner_volumes()), np.asarray([0.375, 0.0, 0.375, 0.0]))
    ell = jnp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], F64)
    np.testing.assert_array_equal(np.asarray(kin.interface_load(ell)), np.asarray([6.0, 8.0]))


def test_surface_kinematics_hand_value():
    """Section 3.8 SurfaceKinematics: marker displacement and velocity are ``W`` times the nodal values.

    Hand case, two nodes, ``W = [[1, 0], [1/2, 1/2], [0, 0], [0, 0]]``, ``x0 = 0``, ``x1 = ((1/2, 0), (0, 1))``,
    ``dt = 1/2``: marker 0 moves by ``(1/4, 0)`` at velocity ``(1, 0)``, marker 1 by ``(1/8, 1/4)`` at ``(1/2, 1)``,
    marker 2 is fixed. The nodal load is ``W^T ell``: ``((5/2, 4), (3/2, 2))`` for ``ell = ((1, 2), (3, 4), ...)``.
    """
    body = _tiny_body()
    w = jnp.asarray([[1.0, 0.0], [0.5, 0.5], [0.0, 0.0], [0.0, 0.0]], F64)
    vin = jnp.asarray([0.1, 0.2, 0.0, 0.0], F64)
    kin = SurfaceKinematics(body=body, interp=w, inner_volume=vin)
    out = kin.markers(jnp.zeros(4, F64), jnp.asarray([0.5, 0.0, 0.0, 1.0], F64), 0.5)
    want_pos = np.asarray([[1.25, 0.0], [0.125, 1.25], [-1.0, 0.0], [0.0, 0.0]])
    want_vel = np.asarray([[1.0, 0.0], [0.5, 1.0], [0.0, 0.0], [0.0, 0.0]])
    np.testing.assert_array_equal(np.asarray(out.markers.positions), want_pos)
    np.testing.assert_array_equal(np.asarray(out.velocity), want_vel)
    np.testing.assert_array_equal(np.asarray(kin.inner_volumes()), np.asarray(vin))
    ell = jnp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], F64)
    np.testing.assert_array_equal(np.asarray(kin.interface_load(ell)), np.asarray([2.5, 4.0, 1.5, 2.0]))


def _momentum(model, s):
    """Fluid momentum per component, ``sum_faces u_d prod(h)`` (periodic box: every face is a control volume)."""
    vol = math.prod(model.grid.spacing)
    return jnp.stack([jnp.sum(ud) * vol for ud in model.velocity(s)])


def _interp(model, u, body):
    """``J u`` per component at the markers, shape (cap, 2) (Phase 05 transfer operator, Peskin4)."""
    cols = [interpolate(Field(ud[..., None], model.grid, _FACES[d], ("u",)), body, Peskin4()) for d, ud in enumerate(u)]
    return jnp.stack(cols, axis=-1)


X0 = jnp.asarray([0.01, -0.02], F64)
X1 = jnp.asarray([0.015, -0.01], F64)


def test_static_body_reduces_to_phase05_step():
    """No Phase 05 edit (section 3.8): with ``x0 = x1 = 0`` the fluid state is the option b step on the reference.

    Reference body, ``DirectForcingSSPRK3.step`` under jit.
    """
    fluid = _fluid()
    s = _state(fluid.model)
    fs1, load = fluid.solve(s, jnp.zeros(2, F64), jnp.zeros(2, F64), DT, PARAMS)
    want, _ = jax.jit(lambda s: fluid.stepper.step(fluid.model, s, None, 0.0, DT, PARAMS))(s)
    for got, ref in zip(fs1, want, strict=True):
        assert_array_roundoff(got, ref, n_ops=fluid.ops_per_solve(), dtype=F64, label="ibm.static.state")
    assert load.shape == (2,)
    assert load.dtype == F64


def test_load_is_marker_force_plus_inner_inertia():
    """Uhlmann (2005) moving-body force: ``L = rho_f (-sum_k F_k dV_k + sum_k V_k (J u^{n+1} - J u^n)_k / dt)``.

    The independent evaluation uses Phase 05 ``marker_force`` on the moved markers and the transfer operator ``J``;
    ``moving_body_load`` must agree with it and with the load returned by ``solve``. Round-off scale: the summed
    magnitudes of the two terms; ``n_ops`` the step count of ``solve``.
    """
    fluid = _fluid()
    s = _state(fluid.model)
    fs1, load = fluid.solve(s, X0, X1, DT, PARAMS)
    moved = fluid.kinematics.markers(X0, X1, DT)
    st = eqx.tree_at(lambda x: x.body, fluid.stepper, moved)
    force = jax.jit(lambda s: st.marker_force(fluid.model, s, 0.0, DT, PARAMS))(s)
    vin = fluid.kinematics.inner_volumes()[:, None]
    ju0, ju1 = _interp(fluid.model, s, moved), _interp(fluid.model, fs1, moved)
    term_f = -fluid.rho_f * jnp.sum(moved.weights[:, None] * force, axis=0)
    term_i = fluid.rho_f * jnp.sum(vin * (ju1 - ju0), axis=0) / DT
    scale = _maxabs(term_f) + _maxabs(term_i)
    n_ops = fluid.ops_per_solve()
    for k in range(2):
        assert_roundoff(float(abs(load[k] - term_f[k] - term_i[k])), scale=scale, n_ops=n_ops, dtype=F64, label="L")
    mb = moving_body_load(st, fluid.model, s, fs1, moved, DT, fluid.rho_f, vin[:, 0], params=PARAMS)
    for k in range(2):
        assert_roundoff(float(abs(mb[k] - load[k])), scale=scale, n_ops=n_ops, dtype=F64, label="moving_body_load")
    assert scale > 0.0


def test_load_is_fluid_momentum_balance():
    """Momentum conservation (Phase 05 invariant, periodic box): ``-rho_f sum F dV = -rho_f (P^{n+1} - P^n) / dt``.

    So the load minus the inner-fluid term equals the fluid momentum loss rate, from fluid states only. Scale: the
    summed magnitudes of the momenta and the load times ``dt``.
    """
    fluid = _fluid()
    s = _state(fluid.model)
    fs1, load = fluid.solve(s, X0, X1, DT, PARAMS)
    moved = fluid.kinematics.markers(X0, X1, DT)
    vin = fluid.kinematics.inner_volumes()[:, None]
    term_i = fluid.rho_f * jnp.sum(vin * (_interp(fluid.model, fs1, moved) - _interp(fluid.model, s, moved)), 0) / DT
    p0, p1 = _momentum(fluid.model, s), _momentum(fluid.model, fs1)
    want = -fluid.rho_f * (p1 - p0) / DT
    scale = fluid.rho_f * (_maxabs(p0) + _maxabs(p1)) / DT + _maxabs(load)
    for k in range(2):
        defect = float(abs(load[k] - term_i[k] - want[k]))
        assert_roundoff(defect, scale=scale, n_ops=fluid.ops_per_solve(), dtype=F64, label="ibm.momentum")
    assert float(jnp.max(jnp.abs(p1 - p0))) > 0.0  # nontrivial: the moving body exchanges momentum


def test_interface_work_is_load_dot_displacement():
    """Section 3.1 / 2.2: ``interface_work = L^{n+1/2} . (x1 - x0)`` from fluid quantities only."""
    fluid = _fluid()
    s = _state(fluid.model)
    fs1, load = fluid.solve(s, X0, X1, DT, PARAMS)
    w = fluid.interface_work(s, fs1, X0, X1, DT, PARAMS)
    want = jnp.vdot(load, X1 - X0)
    scale = float(jnp.sum(jnp.abs(load * (X1 - X0))))
    assert_roundoff(float(abs(w - want)), scale=scale, n_ops=fluid.ops_per_solve(), dtype=F64, label="ibm.work")
    assert w.shape == ()


# R1 mitigation (section 16): prescribed translation inside a closed ring, MAC box [-1.25, 1.25]^2 with walls.
RING_R, RING_RO, RING_HALF = 0.5, 1.0, 1.25
RING_OMEGA = 2.0 * math.pi
RING_AMP = 0.01 * RING_R  # amplitude A = 0.01 R (the C03 initial displacement)
# Stokes numbers omega R^2 / nu of C03 (amendment 14). beta = 1000 misses the bound at D/h = 16 (0.4846 vs 0.4459):
# a recorded shortfall by human ruling 2026-12-02 (C03 accepted at beta = 250); it stays in the suite, marked.
RING_BETAS = (250.0, pytest.param(1000.0, marks=pytest.mark.known_shortfall))
RING_STEPS_PER_DH = 4  # N = 4 D / h steps per period, so omega dt is proportional to h
RING_CG_RTOL = 1.0e-10  # forcing-solve configuration (solver setting, not an assertion tolerance)
RING_CG_ATOL = 1.0e-12


def _ring_case(dh):
    """Build the walled box, cylinder ``R`` (inward retraction) and fixed ring ``R_o = 2 R`` (outward)."""
    h = 2.0 * RING_R / dh
    n = round(2.0 * RING_HALF / h)
    grid = StaggeredGrid(
        shape=(n, n), lower=(-RING_HALF, -RING_HALF), upper=(RING_HALF, RING_HALF), periodic=(False, False), halo=1
    )
    wall = NoSlip((0.0, 0.0))
    bc = StaggeredVelocityBC(rules=((wall, wall), (wall, wall)), order=2)
    pb = poisson_problem_for(grid)
    proj = MACProjection(grid=grid, problem=pb, solver=FFTPoissonSolver(pb))
    model = MACNavierStokes(grid=grid, bc=bc, projection=proj, forcing=(), form="skew")
    rd = RETRACTION_OVER_H * h
    nc = math.ceil(2.0 * math.pi * (RING_R - rd) / h)
    nr = math.ceil(2.0 * math.pi * (RING_RO + rd) / h)
    cyl = circle_body((0.0, 0.0), RING_R, h, nc, F64, retraction=rd)
    ring = ring_body((0.0, 0.0), RING_RO, h, nr, F64, retraction=rd)
    body = join_bodies(cyl, ring)
    moving = jnp.concatenate([jnp.ones(nc, bool), jnp.zeros(nr, bool)])
    kin = RigidKinematics(body=body, moving=moving, inner_volume=math.pi * RING_R**2)
    solver = CG(rtol=RING_CG_RTOL, atol=RING_CG_ATOL, max_steps=CG_MAX_STEPS)
    stepper = DirectForcingSSPRK3(body=body, kernel=Peskin4(), n_forcing_iterations=1, force_solver=solver)
    return IBMFluid(model=model, stepper=stepper, body=body, kinematics=kin, rho_f=1.0), h


def _ring_run(dh, beta):
    """One period of ``X(t) = A (1 - cos omega t)``: loads ``L_x`` and inner-fluid terms per step, and ``dt``."""
    fluid, _ = _ring_case(dh)
    n_steps = RING_STEPS_PER_DH * dh
    dt = 2.0 * math.pi / RING_OMEGA / n_steps
    params = {"nu": RING_OMEGA * RING_R**2 / beta}
    g = fluid.model.grid
    s0 = (jnp.zeros((g.shape[0] + 1, g.shape[1]), F64), jnp.zeros((g.shape[0], g.shape[1] + 1), F64))

    def xpos(k):
        return jnp.stack([RING_AMP * (1.0 - jnp.cos(RING_OMEGA * k * dt)), jnp.zeros((), F64)])

    @jax.jit
    def run(s0):
        def body(s, k):
            x0, x1 = xpos(k), xpos(k + 1)
            s1, load = fluid.solve(s, x0, x1, dt, params)
            moved = fluid.kinematics.markers(x0, x1, dt)
            vin = fluid.kinematics.inner_volumes()[:, None]
            dju = _interp(fluid.model, s1, moved) - _interp(fluid.model, s, moved)
            return s1, (load[0], fluid.rho_f * jnp.sum(vin[:, 0] * dju[:, 0]) / dt)

        return jax.lax.scan(body, s0, jnp.arange(n_steps, dtype=F64))[1]

    loads, inner = run(s0)
    return np.asarray(loads), np.asarray(inner), dt


def _ring_bound(h, dt, beta):
    """Return ``m_a`` and the derived bound on ``max_n |L_n + m_a a(t^{n+1/2})| / (m_a A omega^2)`` (no literal band).

    - geometry (section 8 C03, ``c = 1/2``): each effective wall within ``h / 2`` of its radius,
      ``(h / 2)(|dm_a/dR| + |dm_a/dR_o|) / m_a``;
    - time: the IBM load is centered at ``t^n`` (the fluid at ``t^n`` carries ``v^{n-1/2}``), so against
      ``a(t^{n+1/2})`` it lags by ``dt / 2``: ``omega dt / 2 + (omega dt)^2 / 12``;
    - viscous (Stokes 1851): a Stokes layer ``delta = R sqrt(2 / beta)`` on each wall displaces it by at most
      ``delta``: ``delta (|dm_a/dR| + |dm_a/dR_o|) / m_a``;
    - convection: ratio of ``U^2 / R`` to ``omega U`` is ``A / R``.

    ``m_a`` and its derivatives by SymPy from ``m_a = rho pi R^2 (R_o^2 + R^2) / (R_o^2 - R^2)`` (Lamb).
    """
    rr, ro = sp.symbols("R R_o", positive=True)
    ma = sp.pi * rr**2 * (ro**2 + rr**2) / (ro**2 - rr**2)
    at = {rr: sp.Rational(1, 2), ro: sp.Integer(1)}
    m = float(ma.subs(at))
    sens = abs(float(sp.diff(ma, rr).subs(at))) + abs(float(sp.diff(ma, ro).subs(at)))
    wdt = RING_OMEGA * dt
    delta = RING_R * math.sqrt(2.0 / beta)
    return m, 0.5 * h * sens / m + 0.5 * wdt + wdt * wdt / 12.0 + delta * sens / m + RING_AMP / RING_R


@pytest.mark.slow
@pytest.mark.parametrize("beta", RING_BETAS)
def test_ring_added_mass_load(beta):
    """Section 16 R1: prescribed translation in a closed ring gives the annulus load ``-m_a a``, first order.

    ``X(t) = A (1 - cos omega t)`` (fluid at rest at ``t = 0``); steps ``n >= 1`` (step 0 starts from ``v(0)``,
    not ``v^{-1/2}``) at ``D / h = 16, 32`` and Stokes number ``beta = 250, 1000`` (the C03 values, amendment
    14). Asserted at each level: the relative error is within the derived bound of ``_ring_bound`` (proposed
    band, computed here); the error decreases from ``D / h = 16`` to ``32`` (interface-limited convergence); and
    the load without the inner-fluid term misses the bound (the R1 failure mode, ``rho_f pi R^2 / m_a = 0.6`` of
    the load).
    """
    errs = []
    for dh in (16, 32):
        h = 2.0 * RING_R / dh
        loads, inner, dt = _ring_run(dh, beta)
        m, bound = _ring_bound(h, dt, beta)
        t_mid = (np.arange(loads.size) + 0.5) * dt
        ref = -m * RING_AMP * RING_OMEGA**2 * np.cos(RING_OMEGA * t_mid)
        scale = m * RING_AMP * RING_OMEGA**2
        err = float(np.max(np.abs(loads[1:] - ref[1:]))) / scale
        err_no_inner = float(np.max(np.abs(loads[1:] - inner[1:] - ref[1:]))) / scale
        print(f"ring beta={beta:g} D/h={dh}: err {err:.4e} bound {bound:.4e} no-inner err {err_no_inner:.4e}")
        assert_within_band(err, ref=0.0, band=bound, label=f"ibm.ring.b{beta:g}.dh{dh}", band_kind="proposed")
        assert_positive([err_no_inner - bound], scale=bound, label=f"ibm.ring.no_inner.b{beta:g}.dh{dh}")
        errs.append(err)
    assert_positive([errs[0] - errs[1]], scale=errs[0], label=f"ibm.ring.decreasing.b{beta:g}")


def _kinematics(kind, dtype=F64):
    body = _tiny_body(dtype)
    if kind == "rigid":
        return RigidKinematics(body=body, moving=jnp.asarray([True, False, True, False]), inner_volume=0.75), 2
    w = jnp.asarray([[1.0, 0.0], [0.5, 0.5], [0.0, 0.0], [0.0, 0.0]], dtype)
    return SurfaceKinematics(body=body, interp=w, inner_volume=jnp.asarray([0.1, 0.2, 0.0, 0.0], dtype)), 4


@pytest.mark.parametrize("kind", ["rigid", "surface"])
def test_kinematics_check_grads(kind):
    """D4 checklist: marker positions and velocities are smooth (affine) in ``(x0, x1)``; forward and reverse."""
    kin, n_if = _kinematics(kind)
    x0 = jax.random.normal(jax.random.key(1), (n_if,), F64)
    x1 = jax.random.normal(jax.random.key(2), (n_if,), F64)

    def f(a, b):
        out = kin.markers(jnp.asarray(a), jnp.asarray(b), 0.3)  # check_grads passes NumPy arrays (beartype hook)
        return out.markers.positions, out.velocity

    check_grads(f, (x0, x1), order=2, modes=("fwd", "rev"))


@pytest.mark.parametrize("kind", ["rigid", "surface"])
def test_kinematics_vmap(kind):
    """D4 checklist: vmap over a batch of interface pairs equals the per-sample markers, shape ``(batch, cap, 2)``."""
    kin, n_if = _kinematics(kind)
    x0 = jax.random.normal(jax.random.key(3), (5, n_if), F64)
    x1 = jax.random.normal(jax.random.key(4), (5, n_if), F64)
    pos, vel = jax.vmap(lambda a, b: (kin.markers(a, b, 0.3).markers.positions, kin.markers(a, b, 0.3).velocity))(
        x0, x1
    )
    assert pos.shape == (5, 4, 2)
    assert vel.shape == (5, 4, 2)
    for i in range(5):
        one = kin.markers(x0[i], x1[i], 0.3)
        assert_array_roundoff(pos[i], one.markers.positions, n_ops=8, dtype=F64, label="kin.vmap.pos")
        assert_array_roundoff(vel[i], one.velocity, n_ops=8, dtype=F64, label="kin.vmap.vel")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("kind", ["rigid", "surface"])
def test_kinematics_jit_eager_dtype(kind, dtype):
    """D4 checklist: jit equals eager for markers and interface_load, and float32 stays float32."""
    kin, n_if = _kinematics(kind, dtype)
    x0 = jax.random.normal(jax.random.key(5), (n_if,), dtype)
    x1 = jax.random.normal(jax.random.key(6), (n_if,), dtype)
    ell = jax.random.normal(jax.random.key(7), (4, 2), dtype)
    eager = kin.markers(x0, x1, 0.25)
    jitted = eqx.filter_jit(kin.markers)(x0, x1, 0.25)
    load_e = kin.interface_load(ell)
    load_j = eqx.filter_jit(kin.interface_load)(ell)
    for a, b in ((eager.markers.positions, jitted.markers.positions), (eager.velocity, jitted.velocity)):
        assert a.dtype == dtype
        assert_array_roundoff(a, b, n_ops=8, dtype=dtype, label="kin.jit")
    assert load_e.dtype == dtype
    assert load_e.shape == (n_if,)
    assert_array_roundoff(load_e, load_j, n_ops=8, dtype=dtype, label="kin.jit.load")


def test_solve_jit_and_float64():
    """D4 checklist: ``solve`` under an outer jit equals the direct call; state and load keep float64."""
    fluid = _fluid()
    s = _state(fluid.model)
    fs1, load = fluid.solve(s, X0, X1, DT, PARAMS)
    fs1j, loadj = jax.jit(lambda s, a, b: fluid.solve(s, a, b, DT, PARAMS))(s, X0, X1)
    for a, b in zip(fs1, fs1j, strict=True):
        assert a.dtype == F64
        assert_array_roundoff(a, b, n_ops=fluid.ops_per_solve(), dtype=F64, label="ibm.jit.state")
    assert_array_roundoff(load, loadj, n_ops=fluid.ops_per_solve(), dtype=F64, label="ibm.jit.load")


def test_no_retrace():
    """D4 checklist: repeated solves with equal shapes trace once."""
    fluid = _fluid()
    s = _state(fluid.model)

    @eqx.debug.assert_max_traces(max_traces=1)
    def go(s, a, b):
        return fluid.solve(s, a, b, DT, PARAMS)

    f = eqx.filter_jit(go)
    f(s, X0, X1)
    f(s, X1, X0)


def test_ops_per_solve():
    """Section 3.1: ``ops_per_solve`` is a positive int (the ``n_ops`` of round-off bounds)."""
    n = _fluid().ops_per_solve()
    assert isinstance(n, int)
    assert n > 0


def _bad_rho():
    _fluid(rho_f=0.0)


def _bad_no_solver():
    model, stepper, kin = _small()
    st = DirectForcingSSPRK3(body=stepper.body, kernel=Peskin4(), n_forcing_iterations=1)
    IBMFluid(model=model, stepper=st, body=st.body, kinematics=kin, rho_f=1.0)


def _bad_forcing_matrix():
    model, stepper, kin = _small()
    mat = assemble_forcing_matrix(stepper, model)
    st = DirectForcingSSPRK3(
        body=stepper.body, kernel=Peskin4(), n_forcing_iterations=1, force_solver=_cg(), forcing_matrix=mat
    )
    IBMFluid(model=model, stepper=st, body=st.body, kinematics=kin, rho_f=1.0)


def _bad_capacity():
    model, stepper, _ = _small()
    kin = RigidKinematics(body=_tiny_body(), moving=jnp.ones(4, bool), inner_volume=1.0)
    IBMFluid(model=model, stepper=stepper, body=stepper.body, kinematics=kin, rho_f=1.0)


def _bad_moving_shape():
    RigidKinematics(body=_tiny_body(), moving=jnp.ones(3, bool), inner_volume=1.0)


def _bad_inner_volume():
    RigidKinematics(body=_tiny_body(), moving=jnp.ones(4, bool), inner_volume=-1.0)


def _bad_ring_retraction():
    ring_body((0.0, 0.0), 1.0, 0.25, 40, F64, retraction=-0.1)


def _bad_join_empty():
    join_bodies()


BAD = {
    "rho_f": (_bad_rho, "rho_f"),
    "force_solver": (_bad_no_solver, "force_solver"),
    "forcing_matrix": (_bad_forcing_matrix, "forcing_matrix"),
    "capacity": (_bad_capacity, "capacity"),
    "moving_shape": (_bad_moving_shape, "moving"),
    "inner_volume": (_bad_inner_volume, "inner_volume"),
    "ring_retraction": (_bad_ring_retraction, "retraction"),
    "join_empty": (_bad_join_empty, "at least one"),
}


@pytest.mark.parametrize("rule", list(BAD))
def test_invalid_config_raises(rule):
    """Section 2.1 ValueError policy: one case per value-range rule (option b only, capacities, ranges).

    SurfaceKinematics row and volume shape mismatches are rejected by the jaxtyping hook (``cap`` binds across
    fields), as in Phase 7F amendment 7; no separate ValueError case.
    """
    fn, match = BAD[rule]
    with pytest.raises(ValueError, match=match):
        fn()


def test_int_config_accepted():
    """Section 2.1: static float configuration given as int is coerced with float()."""
    fluid = _fluid(rho_f=1)
    assert fluid.rho_f == 1.0
    assert isinstance(fluid.rho_f, float)
    kin = RigidKinematics(body=_tiny_body(), moving=jnp.ones(4, bool), inner_volume=3)
    assert isinstance(kin.inner_volume, float)

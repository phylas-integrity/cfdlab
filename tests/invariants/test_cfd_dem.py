"""P09-C10 CFD-DEM invariants: exact exchange, void-fraction bounds, volume consistency and coupled continuity.

Scoped exception to the ``registry.select(...)`` parametrize rule (docs/decisions/invariants.md, 2026-11-24 Phase 09
particle claims): the operator identities ``test_volume_consistency``, ``test_void_fraction_bounds``,
``test_void_underflow_flag``, ``test_drag_action_reaction``, ``test_pressure_exchange_adjoint`` and
``test_resolved_exchange`` test configurations, not rows; ``test_coupled_momentum[entry]`` and
``test_continuity_residual[entry]`` parametrize over ``registry.select(family="cfd_dem")`` (keys starting
``cfd_dem.``). Configuration ``C``: 8^3 periodic ``StaggeredGrid`` on the unit cube, 40 spheres ``d = 0.08`` at
uniform random positions (``default_rng(0)``), capacity 48, kernels ``Peskin4`` and ``Roma3``.

Laws checked: the partition of unity and nonnegativity of the Phase 05 kernels (Peskin 2002), so
``sum (1 - eps) h^3 = sum V_p`` and ``eps <= 1``; the adjointness of ``J`` and ``S`` (``sum S F h^3 = sum F`` and
``<J q, V> = <q, S V>``), which makes the model A exchange equal and opposite (Anderson and Jackson 1967); the
one-step momentum budget of the coupled step; the projection identity ``D(eps^{n+1} u^{n+1}) + (eps^{n+1} - eps^n)
/ dt = -(dt / rho_f) (A phi - b)`` (contract section 3.13 step 4; the module docstring writes ``A phi - b`` as the
deflated residual plus its deflation term ``c mean(phi)``); and the resolved force and torque balance (Uhlmann
2005). The momentum of 10 steps with ``g = f_mean = 0`` is the generated ``conservation`` case of the row
(tests/invariants/test_generated_invariants.py), not repeated here. Contract: docs/design/phase-09.md section 8
(P09-C10).

References
----------
- Peskin, C. S. (2002). The immersed boundary method. Acta Numerica 11, 479-517. doi:10.1017/S0962492902000077
- Anderson, T. B. and Jackson, R. (1967). A fluid mechanical description of fluidized beds. Ind. Eng. Chem.
  Fundam. 6, 527-539. doi:10.1021/i160024a007
- Uhlmann, M. (2005). An immersed boundary method with direct forcing for the simulation of particulate flows.
  J. Comput. Phys. 209, 448-476. doi:10.1016/j.jcp.2005.03.017
"""

import math
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.core.field import make_field
from cfdlab.dem.cases import sphere_state
from cfdlab.dem.cfd_dem.resolved import particle_load, rigid_marker_velocity, sphere_marker_owner, sphere_markers
from cfdlab.dem.cfd_dem.unresolved import UnresolvedCFDDEM, coupled_step
from cfdlab.dem.cfd_dem.voidage import VoidFraction, check_void_fraction
from cfdlab.fd.mac import mac_divergence, mac_gradient
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.kernels import Peskin4, Roma3
from cfdlab.ibm.transfer import LagrangianBody, interpolate, spread
from cfdlab.particles.container import ParticleContainer
from cfdlab.testing.tolerances import assert_positive, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.invariants

F64 = "float64"
N_GRID = 8
H = 1.0 / N_GRID
H3 = H**3
N_SPHERES = 40
D_SPHERE = 0.08
CAP = 48
EPS_MIN = 0.05
KERNELS = {"peskin4": Peskin4(), "roma3": Roma3()}
FACES = ("face0", "face1", "face2")
CFD_DEM = tuple(e for e in registry.select(family="cfd_dem") if e.metadata.key.startswith("cfd_dem."))
G_BUDGET = (0.0, 0.0, -1.0)  # contract P09-C10: gravity added to the row's smoke case
F_BUDGET = (0.3, 0.0, 0.0)  # contract P09-C10: driving force added to the row's smoke case
GRID = StaggeredGrid(shape=(N_GRID,) * 3, lower=(0.0,) * 3, upper=(1.0,) * 3, periodic=(True,) * 3, halo=1)
# jitted for speed (static grid, location and kernel); the operators themselves are tested in tests/unit
_spread = eqx.filter_jit(spread)
_interp = eqx.filter_jit(interpolate)
_step = eqx.filter_jit(coupled_step)


def _config_c() -> Any:
    """Return configuration C: 40 spheres d = 0.08 at default_rng(0) uniform positions in the unit cube, capacity 48."""
    x = np.random.default_rng(0).uniform(0.0, 1.0, (N_SPHERES, 3))
    v_p = math.pi * D_SPHERE**3 / 6.0
    return sphere_state(x, radius=D_SPHERE / 2.0, mass=2.0 * v_p, cap=CAP)


def _unit_body(pc: ParticleContainer) -> LagrangianBody:
    """Particle slots as markers with unit weights on active slots (the VoidFraction and model convention)."""
    w = jnp.where(pc.active, 1.0, 0.0).astype(pc.positions.dtype)
    return LagrangianBody(markers=pc, weights=w, velocity=pc.velocities)


def _active_volumes(pc: ParticleContainer) -> np.ndarray:
    return np.where(np.asarray(pc.active), np.asarray(pc.volumes), 0.0)


# --------------------------------------------------------------------------------------------
# void fraction: volume consistency, bounds, underflow
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kernel",
    [pytest.param("peskin4", marks=pytest.mark.slow), "roma3"],  # peskin4 20.6 s loaded (first compile in the file)
)
def test_volume_consistency(kernel, record_property):
    """Partition of unity of the deposit (Peskin 2002): sum (1 - eps) h^3 = sum V_p at cells and on each face set."""
    pc = _config_c().particles
    vf = VoidFraction(kernel=KERNELS[kernel], eps_min=EPS_MIN)
    total = float(_active_volumes(pc).sum())
    for loc, eps in (("cell", vf.cells(pc, GRID)), *zip(FACES, vf.faces(pc, GRID), strict=True)):
        defect = abs(float(jnp.sum(1.0 - eps)) * H3 - total)
        record_property(f"volume_{loc}", defect)
        assert_roundoff(defect, scale=total, n_ops=64 * CAP, dtype=F64, label=f"volume_{kernel}_{loc}")


@pytest.mark.parametrize("kernel", list(KERNELS))
def test_void_fraction_bounds(kernel, record_property):
    """Nonnegative kernels give eps <= 1 exactly; on configuration C the deposit keeps eps > 0 (assert_positive)."""
    pc = _config_c().particles
    vf = VoidFraction(kernel=KERNELS[kernel], eps_min=EPS_MIN)
    for loc, eps in (("cell", vf.cells(pc, GRID)), *zip(FACES, vf.faces(pc, GRID), strict=True)):
        assert bool(jnp.all(eps <= 1.0))
        assert_positive(np.asarray(eps), scale=1.0, label=f"eps_positive_{kernel}_{loc}")
        record_property(f"eps_range_{loc}", (float(jnp.min(eps)), float(jnp.max(eps))))
    assert not bool(vf.underflow(vf.cells(pc, GRID)))


@pytest.mark.slow  # 15.1 s loaded
def test_void_underflow_flag():
    """Underflow detection: 30 spheres d = 0.3 stacked in one cell drive eps below eps_min = 0.05.

    The ``underflow`` flag is set and ``check_void_fraction`` raises RuntimeError (contract section 3.12).
    """
    x = np.full((30, 3), 0.5 * H + 3 * H) + 1e-3 * H * np.arange(30)[:, None]
    pc = sphere_state(x, radius=0.15, mass=1.0, cap=32).particles
    vf = VoidFraction(kernel=Peskin4(), eps_min=EPS_MIN)
    eps = vf.cells(pc, GRID)
    assert float(jnp.min(eps)) < EPS_MIN
    assert bool(vf.underflow(eps))
    with pytest.raises(RuntimeError):
        check_void_fraction(eps, EPS_MIN)
    check_void_fraction(vf.cells(_config_c().particles, GRID), EPS_MIN)


# --------------------------------------------------------------------------------------------
# unresolved exchange operators: drag action-reaction, pressure-exchange adjoint
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", list(KERNELS))
def test_drag_action_reaction(kernel, record_property):
    """Newton's third law of the drag exchange: sum_faces S F h^3 = sum_p F_p per axis (partition of unity).

    Random particle forces (default_rng(0) normals) are spread with unit marker weights on each face set.
    """
    pc = _config_c().particles
    body = _unit_body(pc)
    act = np.asarray(pc.active)
    f = np.where(act[:, None], np.random.default_rng(0).standard_normal((CAP, 3)), 0.0)
    scale = float(np.abs(f).sum())
    for d, loc in enumerate(FACES):
        sf = _spread(jnp.asarray(f[:, d]), body, KERNELS[kernel], GRID, loc).data[..., 0]
        defect = abs(float(jnp.sum(sf)) * H3 - float(f[:, d].sum()))
        record_property(f"drag_defect_{d}", defect)
        assert_roundoff(defect, scale=scale, n_ops=64 * CAP, dtype=F64, label=f"drag_exchange_{kernel}_{d}")


@pytest.mark.parametrize("kernel", list(KERNELS))
def test_pressure_exchange_adjoint(kernel, record_property):
    """Adjointness of J and S (Peskin 2002): <J q, V>_particles = <q, S V>_cells for a random cell field q.

    This is the identity that makes the particles' buoyancy impulse cancel the fluid's ``(1 - eps) G phi``.
    """
    pc = _config_c().particles
    body = _unit_body(pc)
    k = KERNELS[kernel]
    vol = _active_volumes(pc)
    q = np.random.default_rng(0).standard_normal(GRID.shape)
    jq = np.asarray(_interp(make_field(jnp.asarray(q)[..., None], GRID, "cell", ("q",)), body, k))
    sv = np.asarray(_spread(jnp.asarray(vol), body, k, GRID, "cell").data[..., 0])
    lhs = float(np.sum(vol * jq))
    rhs = float(np.sum(q * sv)) * H3
    scale = float(np.sum(vol * np.abs(jq))) + float(np.sum(np.abs(q) * np.abs(sv))) * H3
    record_property("adjoint_defect", abs(lhs - rhs))
    record_property("adjoint_product", lhs)
    assert_roundoff(abs(lhs - rhs), scale=scale, n_ops=64 * CAP, dtype=F64, label=f"pressure_adjoint_{kernel}")


# --------------------------------------------------------------------------------------------
# the coupled step of the row: momentum budget and continuity residual
# --------------------------------------------------------------------------------------------


def _row_step(entry: Any, params: dict[str, Any]) -> tuple[UnresolvedCFDDEM, Any, Any, Any, float]:
    """One ``coupled_step`` of the row's smoke model and state at the smoke ``dt``."""
    case = entry.smoke_case()
    m = case.model
    assert isinstance(m, UnresolvedCFDDEM)
    s0 = case.state0
    s1, diag = _step(m, s0, case.dt, params)
    assert bool(diag.converged)
    assert not bool(jnp.any(s1.flags))
    return m, s0, s1, diag, float(case.dt)


def _budget_scale(m: UnresolvedCFDDEM, s0: Any, s1: Any, diag: Any, dt: float) -> float:
    """Return the summed magnitudes of every term of the momentum difference per axis, maximised over the axes.

    The two total momenta (fluid and particle parts), both sides of the drag, both sides of the pressure impulse,
    the contact forces, gravity and the driving force.
    """
    h3 = math.prod(m.grid.spacing)
    sp = s0.spheres
    act = np.asarray(sp.particles.active)
    mass = np.where(act, np.asarray(sp.mass), 0.0)
    vol = _active_volumes(sp.particles)
    contact = np.asarray(m.dem.forces(sp, sp.particles.velocities, sp.omega, dt, {}).force)
    contact = np.where(act[:, None], contact, 0.0)
    out = []
    for d in range(3):
        mom = sum(
            m.rho_f * float(np.sum(np.abs(np.asarray(q.eps_faces[d]) * np.asarray(q.u[d])))) * h3
            + float(np.sum(mass * np.abs(np.asarray(q.spheres.particles.velocities)[:, d])))
            for q in (s0, s1)
        )
        drag = 2.0 * dt * float(np.sum(np.abs(np.asarray(diag.drag)[:, d])))
        press = dt * (
            float(np.sum(np.abs(np.asarray(s1.eps_faces[d]) * np.asarray(diag.grad_phi[d])))) * h3
            + float(np.sum(np.abs(np.asarray(diag.particle_pressure)[:, d])))
        )
        eps_sum = float(np.sum(np.asarray(s0.eps_faces[d]))) * h3
        body = dt * (abs(G_BUDGET[d]) * (m.rho_f * eps_sum + mass.sum()) + abs(F_BUDGET[d]) * (eps_sum + vol.sum()))
        out.append(mom + drag + press + dt * float(np.abs(contact[:, d]).sum()) + body)
    return max(out)


@pytest.mark.slow  # 83.1 s loaded
@pytest.mark.parametrize("entry", CFD_DEM, ids=lambda e: e.metadata.key)
def test_coupled_momentum(entry, record_property):
    """Model A momentum budget (Anderson and Jackson 1967): one step changes the total momentum only by the body forces.

    With gravity g = (0, 0, -1) and driving force f_mean = (0.3, 0, 0) added to the row's smoke case,
    ``dP = dt (g (rho_f sum eps_f h^3 + sum m_p) + f_mean (sum eps_f h^3 + sum V_p))`` to round-off: drag,
    pressure impulse, viscosity and contacts are equal and opposite pairs.
    """
    params = {"g": jnp.asarray(G_BUDGET), "f_mean": jnp.asarray(F_BUDGET)}
    m, s0, s1, diag, dt = _row_step(entry, params)
    h3 = math.prod(m.grid.spacing)
    sp = s0.spheres
    mass = float(np.where(np.asarray(sp.particles.active), np.asarray(sp.mass), 0.0).sum())
    vol = float(_active_volumes(sp.particles).sum())
    eps_sum = np.asarray([float(jnp.sum(e)) * h3 for e in s0.eps_faces])
    expect = dt * (np.asarray(G_BUDGET) * (m.rho_f * eps_sum + mass) + np.asarray(F_BUDGET) * (eps_sum + vol))
    dp = np.asarray(m.momentum(s1)) - np.asarray(m.momentum(s0))
    assert float(np.max(np.abs(np.asarray(diag.drag)))) > 0.0
    assert float(np.max(np.abs(np.asarray(diag.particle_pressure)))) > 0.0
    defect = float(np.max(np.abs(dp - expect)))
    scale = _budget_scale(m, s0, s1, diag, dt)
    record_property("budget_defect", defect)
    record_property("budget_scale", scale)
    assert_roundoff(defect, scale=scale, n_ops=m.ops_per_step(), dtype=F64, label="cfd_dem_coupled_momentum")


def _div(grid: StaggeredGrid, u: Any) -> np.ndarray:
    fields = tuple(make_field(jnp.asarray(c)[..., None], grid, loc, ("u",)) for c, loc in zip(u, FACES, strict=True))
    return np.asarray(mac_divergence(fields).data[..., 0])


def _abs_div(grid: StaggeredGrid, u: Any) -> np.ndarray:
    """``sum_d (|u_d|_i + |u_d|_{i-1}) / h_d``: the summed magnitudes of the terms of the MAC divergence."""
    return np.asarray(
        sum(
            (np.abs(np.asarray(c)) + np.roll(np.abs(np.asarray(c)), 1, axis=d)) / grid.spacing[d]
            for d, c in enumerate(u)
        )
    )


def _assert_divergence_matches_residual(
    dv: np.ndarray, r: np.ndarray, vol: float, dt: float, s_d: float, n_ops: int, label: str
) -> None:
    """Assert the projection identity ``D v = -dt r / V`` at round-off and the bound ``max|D v| <= dt max|r| / min V``.

    Same helper as P09-C04 (test modules cannot import each other); the bound's only slack is ``roundoff_atol``.
    Here ``V`` is ``rho_f`` per cell (contract section 8, P09-C10).
    """
    assert_roundoff(float(np.max(np.abs(dv + dt * r / vol))), scale=s_d, n_ops=n_ops, dtype=F64, label=label)
    margin = dt * float(np.max(np.abs(r))) / vol + roundoff_atol(n_ops, s_d, F64) - float(np.max(np.abs(dv)))
    assert_positive([margin], scale=s_d, label=f"{label}_bound")


@pytest.mark.slow  # 34.4 s loaded
@pytest.mark.parametrize("entry", CFD_DEM, ids=lambda e: e.metadata.key)
def test_continuity_residual(entry, record_property):
    """Discrete continuity of the projection (contract section 3.13 step 4), recomputed in the test.

    ``c = D(eps^{n+1} u^{n+1}) + (eps^{n+1}_c - eps^n_c) / dt`` equals ``-(dt / rho_f) r`` with ``r = A phi - b``,
    ``A = D eps^{n+1} G`` (the residual of the deflated system plus its deflation term ``c mean(phi)``), and
    ``sum_c (eps^{n+1}_c - eps^n_c) = 0`` (partition of unity: the singular system is consistent).
    """
    m, s0, s1, diag, dt = _row_step(entry, {})
    grid = m.grid
    rho = m.rho_f
    h3 = math.prod(grid.spacing)
    phi = jnp.asarray(diag.phi)
    gphi = [f.data[..., 0] for f in mac_gradient(make_field(phi[..., None], grid, "cell", ("p",)))]
    flux = [np.asarray(e) * np.asarray(g) for e, g in zip(s1.eps_faces, gphi, strict=True)]
    b = np.asarray(diag.rhs)
    r = _div(grid, flux) - b
    deps = np.asarray(s1.eps_cells) - np.asarray(s0.eps_cells)
    eu = [np.asarray(e) * np.asarray(u) for e, u in zip(s1.eps_faces, s1.u, strict=True)]
    c = _div(grid, eu) + deps / dt
    w = [q + (dt / rho) * f for q, f in zip(eu, flux, strict=True)]
    s_d = float(np.max(_abs_div(grid, eu) + _abs_div(grid, w) + (dt / rho) * (_abs_div(grid, flux) + np.abs(b))))
    s_d += float(np.max(np.abs(deps))) / dt
    n_ops = m.ops_per_step()
    record_property("max_continuity", float(np.max(np.abs(c))))
    record_property("max_identity_defect", float(np.max(np.abs(c + dt * r / rho))))
    record_property("max_residual", float(np.max(np.abs(r))))
    record_property("deflation_term", float(diag.deflation) * float(jnp.mean(phi)))
    record_property("s_d", s_d)
    _assert_divergence_matches_residual(c, r, rho, dt, s_d, n_ops, "cfd_dem_continuity")
    vol = float(_active_volumes(s0.spheres.particles).sum())
    sol_scale = float(np.abs(deps).sum()) + vol / h3
    record_property("solvability_defect", abs(float(deps.sum())))
    assert float(np.max(np.abs(deps))) > 0.0
    assert_roundoff(abs(float(deps.sum())), scale=sol_scale, n_ops=n_ops, dtype=F64, label="cfd_dem_solvability")


# --------------------------------------------------------------------------------------------
# resolved exchange operators
# --------------------------------------------------------------------------------------------

X_RES = np.asarray([[0.37, 0.41, 0.52], [0.66, 0.58, 0.44]])
R_RES = np.asarray([0.1, 0.05])  # n_p = ceil(4 pi r^2 / h^2) = 33 and 9 markers at h = 1/16
H_RES = 1.0 / 16  # 16^3 grid: no kernel stencil of these markers wraps, so the rigid (linear) field is exact
GRID_RES = StaggeredGrid(shape=(16,) * 3, lower=(0.0,) * 3, upper=(1.0,) * 3, periodic=(True,) * 3, halo=1)
CAP_M = 48


def _resolved_body() -> tuple[ParticleContainer, LagrangianBody, Any]:
    pc = sphere_state(X_RES, radius=R_RES, mass=1.0).particles
    return (
        pc,
        sphere_markers(pc, jnp.asarray(R_RES), H_RES, CAP_M),
        sphere_marker_owner(pc, jnp.asarray(R_RES), H_RES, CAP_M),
    )


def _face_force(f: Any, body: LagrangianBody, kernel: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(S F_d, face coordinates)`` on each face set ``d``."""
    return [
        (np.asarray(_spread(f[:, d], body, kernel, GRID_RES, loc).data[..., 0]), np.asarray(GRID_RES.coordinates(loc)))
        for d, loc in enumerate(FACES)
    ]


@pytest.mark.slow  # 36.4 s (peskin4) and 12.3 s (roma3) loaded
@pytest.mark.parametrize("kernel", list(KERNELS))
def test_resolved_exchange(kernel, record_property):
    """Resolved action-reaction (Uhlmann 2005): spread marker force plus particle load is zero, torques likewise.

    ``sum_faces S F h^3 + sum_p F_p = 0`` per axis and, per sphere, the torque of its spread markers about its centre
    plus ``T_p`` is zero (partition of unity and zero first moment, Peskin 2002); a rigid motion sampled on the faces
    interpolates to ``rigid_marker_velocity`` on every marker (definition check: ``J`` is exact on linear fields).
    """
    pc, body, owner = _resolved_body()
    k = KERNELS[kernel]
    m_act = np.asarray(body.markers.active)
    own = np.asarray(owner)
    f = jnp.asarray(np.random.default_rng(0).standard_normal((CAP_M, 3)))
    force, torque = particle_load(f, body, owner, pc.positions, 2)
    fdv = np.abs(np.asarray(f)) * np.asarray(body.weights)[:, None]
    scale = float(fdv[m_act].sum())
    for d, (sf, _) in enumerate(_face_force(f, body, k)):
        defect = float(sf.sum()) * H_RES**3 + float(force[:, d].sum())
        record_property(f"force_defect_{d}", abs(defect))
        assert_roundoff(defect, scale=scale, n_ops=64 * CAP_M, dtype=F64, label=f"resolved_force_{kernel}_{d}")
    for p in range(2):
        keep = jnp.asarray((own == p) & m_act)
        body_p = eqx.tree_at(
            lambda b: (b.markers.active, b.weights),
            body,
            (body.markers.active & keep, jnp.where(keep, body.weights, 0.0)),
        )
        parts = _face_force(f, body_p, k)
        lever = (
            float(np.max(np.linalg.norm(np.asarray(body.markers.positions)[own == p] - X_RES[p], axis=1))) + 2 * H_RES
        )
        t_scale = lever * float(fdv[(own == p) & m_act].sum())
        for a in range(3):
            b_, c_ = (a + 1) % 3, (a + 2) % 3
            fluid = ((parts[c_][1][..., b_] - X_RES[p, b_]) * parts[c_][0]).sum() * H_RES**3
            fluid -= ((parts[b_][1][..., c_] - X_RES[p, c_]) * parts[b_][0]).sum() * H_RES**3
            defect = float(fluid) + float(torque[p, a])
            record_property(f"torque_defect_{p}_{a}", abs(defect))
            assert_roundoff(defect, scale=t_scale, n_ops=64 * CAP_M, dtype=F64, label=f"resolved_torque_{kernel}_{p}")
    big_v, big_om, x0 = np.asarray([0.3, -0.2, 0.1]), np.asarray([0.7, -1.1, 0.4]), np.asarray([0.5, 0.5, 0.5])
    v = big_v + np.cross(big_om, X_RES - x0)
    u_k = rigid_marker_velocity(body, owner, jnp.asarray(v), jnp.asarray(np.tile(big_om, (2, 1))), pc.positions)
    u_scale = float(np.max(np.abs(np.asarray(u_k))))
    for d, loc in enumerate(FACES):
        xf = np.asarray(GRID_RES.coordinates(loc))
        field = big_v[d] + np.cross(big_om, xf - x0)[..., d]
        got = _interp(make_field(jnp.asarray(field)[..., None], GRID_RES, loc, ("u",)), body, k)
        err = float(np.max(np.abs(np.asarray(got - u_k[:, d])[m_act])))
        record_property(f"rigid_defect_{d}", err)
        assert_roundoff(err, scale=u_scale, n_ops=64 * 4, dtype=F64, label=f"resolved_rigid_{kernel}_{d}")

"""cfdlab.dem.cfd_dem.unresolved: unresolved CFD-DEM, volume-averaged Stokes flow coupled to DEM (contract 3.13).

Sections: hand values (momentum of a uniform stream, Stokes drag in a uniform stream and its exact spread to the
faces), the fluid-only limit (no active particle: the exact discrete viscous decay of a divergence-free Fourier mode),
the one-step momentum budget of the coupled step (drag, pressure impulse, gravity, driving force), one-way and frozen
modes, the sticky flags and ``check_cfd_dem``, the step-size bound, ``explicit_rhs`` and ``implicit_rhs``,
ValueError rules, shape, dtype, jit, vmap, AD of the drag exchange and retracing.
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.dem.cases import sphere_state
from cfdlab.dem.cfd_dem.drag import StokesDrag
from cfdlab.dem.cfd_dem.unresolved import (
    CFDDEMState,
    CFDDEMStepper,
    UnresolvedCFDDEM,
    check_cfd_dem,
    coupled_step,
    make_cfd_dem_state,
)
from cfdlab.dem.cfd_dem.voidage import VoidFraction
from cfdlab.dem.contact import ContactModel, LinearSpringDashpot
from cfdlab.dem.models import LinearDEM, accelerations
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.kernels import Peskin4
from cfdlab.linalg.krylov import CG
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

F64 = "float64"
N = 4
H = 1.0 / N
GRID = StaggeredGrid(shape=(N, N, N), lower=(0.0, 0.0, 0.0), upper=(1.0, 1.0, 1.0), periodic=(True,) * 3, halo=1)
MU = 0.05
RHO_P = 2.0
D = 0.1
CG_TOL = 1.0e-12  # pressure-solve rtol and atol (solver configuration, not an assertion tolerance)
CG_TIGHT = 1.0e-14  # unreachable in one CG step (solver configuration, not an assertion tolerance)
CG_OTHER = 1.0e-10  # the valid partner of a rejected rtol or atol (solver configuration)
CG_REJECTED = 0.0  # the value the rtol and atol rules reject (solver configuration, not an assertion tolerance)
SOLVER = CG(rtol=CG_TOL, atol=CG_TOL, max_steps=500, throw=False)


def _dem(cap: int) -> LinearDEM:
    cm = ContactModel(
        normal=LinearSpringDashpot(k_n=1.0, e=0.5), mu=0.5, gamma_t=0.0, mu_r=0.0, k_t_linear=0.5, walls=()
    )
    return LinearDEM(contact=cm, cap=cap)


def _model(cap: int = 2, *, two_way: bool = True, frozen: bool = False, solver: Any = SOLVER, **kw: Any) -> Any:
    fields: dict[str, Any] = {
        "grid": GRID,
        "dem": _dem(cap),
        "drag": StokesDrag(mu=MU),
        "voidage": VoidFraction(kernel=Peskin4(), eps_min=0.05),
        "rho_f": 1.0,
        "mu": MU,
        "solver": solver,
        "frozen_particles": frozen,
        "two_way": two_way,
    }
    fields.update(kw)
    return UnresolvedCFDDEM(**fields)


def _mass(d: float = D) -> float:
    return RHO_P * math.pi * d**3 / 6.0


def _pair(v: Any = None, dtype: Any = jnp.float64) -> Any:
    """Two spheres d = 0.1 overlapping by 0.01 along x (one contact), velocities ``v``."""
    x = [[0.45, 0.5, 0.5], [0.54, 0.52, 0.49]]
    v = [[0.1, -0.05, 0.02], [-0.03, 0.04, 0.01]] if v is None else v
    return sphere_state(x, v=v, omega=[[0.0, 0.0, 1.0], [0.5, 0.0, 0.0]], radius=D / 2, mass=_mass(), dtype=dtype)


def _random_u(seed: int = 0, amp: float = 0.1, dtype: Any = jnp.float64) -> tuple[Any, ...]:
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(amp * rng.standard_normal((N, N, N)), dtype) for _ in range(3))


def _uniform_u(ux: float, dtype: Any = jnp.float64) -> tuple[Any, ...]:
    return (jnp.full((N, N, N), ux, dtype), jnp.zeros((N, N, N), dtype), jnp.zeros((N, N, N), dtype))


def _empty(dtype: Any = jnp.float64) -> Any:
    """One inactive slot: the fluid-only limit."""
    return sphere_state(np.zeros((0, 3)), radius=0.05, mass=1.0, cap=1, dtype=dtype)


def _leaves_close(a: Any, b: Any, n_ops: int, label: str) -> None:
    for i, (x, y) in enumerate(zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)):
        assert x.shape == y.shape
        if x.size == 0:
            continue
        if jnp.issubdtype(x.dtype, jnp.inexact):
            assert_array_roundoff(x, y, n_ops=n_ops, dtype=str(x.dtype), label=f"{label}[{i}]")
        else:
            assert (np.asarray(x) == np.asarray(y)).all()


# --------------------------------------------------------------------------------------------
# state, hand values
# --------------------------------------------------------------------------------------------


@pytest.mark.slow  # 11.6 s loaded (6.97 s in another chunk); Phase 09 amendment 1 ruling
def test_make_state_void_fraction_and_flags():
    """make_cfd_dem_state: eps at cells and faces is VoidFraction of the positions; flags start False."""
    m = _model()
    sp = _pair()
    s = make_cfd_dem_state(m, sp, _random_u())
    assert isinstance(s, CFDDEMState)
    assert (np.asarray(s.eps_cells) == np.asarray(m.voidage.cells(sp.particles, GRID))).all()
    for a, b in zip(s.eps_faces, m.voidage.faces(sp.particles, GRID), strict=True):
        assert (np.asarray(a) == np.asarray(b)).all()
    assert s.flags.shape == (3,)
    assert s.flags.dtype == jnp.bool_
    assert not bool(jnp.any(s.flags))
    with pytest.raises(ValueError, match="shape"):
        make_cfd_dem_state(m, sp, (jnp.zeros((N, N, N)), jnp.zeros((N, N, N))))


def test_momentum_uniform_stream():
    """Momentum is rho_f sum eps_f u h^3 + sum m v.

    For uniform u_x = U, sum eps h^3 = 1 - sum V_p (partition of unity).
    """
    m = _model(rho_f=1.5)
    sp = _pair()
    U = 0.7
    s = make_cfd_dem_state(m, sp, _uniform_u(U))
    p = np.asarray(m.momentum(s))
    v = np.asarray(sp.particles.velocities)
    vol = 2 * math.pi * D**3 / 6
    expect = np.array([1.5 * U * (1.0 - vol), 0.0, 0.0]) + _mass() * v.sum(axis=0)
    assert_array_roundoff(p, expect, n_ops=64 * 2 * N**3, dtype=F64, label="momentum_uniform")
    assert (np.asarray(m.conserved_totals(s)) == p).all()


def test_coupling_forces_stokes_uniform_stream():
    """Stokes drag F_p = 3 pi mu d (U - v_p) (J u = U exactly by partition of unity); sum_faces (-S F) h^3 = -sum F."""
    m = _model()
    sp = _pair()
    U = 0.4
    s = make_cfd_dem_state(m, sp, _uniform_u(U))
    f_p, f_faces = m.coupling_forces(s, {})
    v = np.asarray(sp.particles.velocities)
    expect = 3 * math.pi * MU * D * (np.array([U, 0.0, 0.0])[None, :] - v)
    assert_array_roundoff(f_p, expect, n_ops=64 * 4, dtype=F64, label="stokes_uniform")
    for d in range(3):
        total = float(jnp.sum(f_faces[d])) * H**3
        scale = float(jnp.sum(jnp.abs(f_p[:, d])))
        assert_roundoff(total + float(jnp.sum(f_p[:, d])), scale=scale, n_ops=64 * 2, dtype=F64, label=f"spread{d}")


# --------------------------------------------------------------------------------------------
# the coupled step
# --------------------------------------------------------------------------------------------


@pytest.mark.slow  # n = 1: 24.8 s, n = 3: 9.5 to 28.8 s loaded; Phase 09 amendment 1 ruling
@pytest.mark.parametrize("n_steps", [1, 3])
def test_fluid_only_viscous_decay_exact(n_steps):
    """Fluid-only limit: exact discrete viscous decay of a Fourier mode.

    No active particle (eps = 1): u_x = sin(2 pi y) is discretely divergence-free and an eigenvector of the MAC
    Laplacian, lambda = -4 sin^2(pi h) / h^2, so explicit Euler gives u^n = (1 + dt mu lambda / rho_f)^n u^0.
    """
    m = _model(cap=1)
    y = GRID.coordinates("face0")[..., 1]
    u0 = (jnp.sin(2 * jnp.pi * y), jnp.zeros((N, N, N)), jnp.zeros((N, N, N)))
    s = make_cfd_dem_state(m, _empty(), u0)
    dt = 0.05
    s, diag = coupled_step(m, s, dt, {})
    for _ in range(n_steps - 1):
        s, diag = coupled_step(m, s, dt, {})
    lam = -4.0 * math.sin(math.pi * H) ** 2 / H**2
    expect = (1.0 + dt * MU * lam) ** n_steps * np.asarray(u0[0])
    assert_array_roundoff(s.u[0], expect, n_ops=40 * n_steps, dtype=F64, label="viscous_decay")
    assert float(jnp.max(jnp.abs(s.u[1]))) == 0.0
    assert float(jnp.max(jnp.abs(s.u[2]))) == 0.0
    assert (np.asarray(s.eps_cells) == 1.0).all()
    assert not bool(jnp.any(s.flags))
    assert bool(diag.converged)


def _budget_scale(m: Any, s0: Any, s1: Any, diag: Any, dt: float, g: Any, f: Any) -> float:
    """Return the summed magnitude of every exchanged term per axis (fluid and particle sides), maximised over axes."""
    h3 = H**3
    act = np.asarray(s0.spheres.particles.active)
    mass = np.where(act, np.asarray(s0.spheres.mass), 0.0)
    vol = np.where(act, np.asarray(s0.spheres.particles.volumes), 0.0)
    out = []
    for d in range(3):
        mom = sum(
            m.rho_f * float(np.sum(np.abs(np.asarray(q.eps_faces[d]) * np.asarray(q.u[d])))) * h3
            + float(np.sum(mass * np.abs(np.asarray(q.spheres.particles.velocities)[:, d])))
            for q in (s0, s1)
        )
        drag = 2 * dt * float(np.sum(np.abs(np.asarray(diag.drag)[:, d])))
        press = dt * (
            float(np.sum(np.abs(np.asarray(s1.eps_faces[d]) * np.asarray(diag.grad_phi[d])))) * h3
            + float(np.sum(np.abs(np.asarray(diag.particle_pressure)[:, d])))
        )
        eps_sum = float(np.sum(np.asarray(s0.eps_faces[d]))) * h3
        body = dt * (abs(g[d]) * (m.rho_f * eps_sum + mass.sum()) + abs(f[d]) * (eps_sum + vol.sum()))
        out.append(mom + drag + press + body)
    return max(out)


@pytest.mark.slow  # 29.8 s loaded; Phase 09 amendment 1 ruling
def test_step_momentum_budget():
    """One coupled step changes the momentum only by gravity and the driving force.

    Model A exchange is pairwise equal and opposite (drag via sum S F h^3 = sum F, pressure via adjointness of J and
    S at the new positions, contacts antisymmetric), so one step changes the momentum by
    dt (g (rho_f sum eps_f h^3 + sum m) + f_mean (sum eps_f h^3 + sum V_p)) to round-off.
    """
    m = _model()
    s0 = make_cfd_dem_state(m, _pair(), _random_u())
    g, f = (0.0, 0.0, -1.0), (0.3, 0.0, 0.0)
    params = {"g": jnp.asarray(g), "f_mean": jnp.asarray(f)}
    dt = float(m.max_stable_dt(s0, params))
    s1, diag = coupled_step(m, s0, dt, params)
    assert bool(diag.converged)
    act = np.asarray(s0.spheres.particles.active)
    mass = float(np.sum(np.where(act, np.asarray(s0.spheres.mass), 0.0)))
    vol = float(np.sum(np.where(act, np.asarray(s0.spheres.particles.volumes), 0.0)))
    dp = np.asarray(m.momentum(s1)) - np.asarray(m.momentum(s0))
    eps_sum = np.array([float(jnp.sum(e)) * H**3 for e in s0.eps_faces])
    expect = dt * (np.asarray(g) * (m.rho_f * eps_sum + mass) + np.asarray(f) * (eps_sum + vol))
    scale = _budget_scale(m, s0, s1, diag, dt, g, f)
    assert float(np.max(np.abs(np.asarray(diag.drag)))) > 0.0
    assert float(np.max(np.abs(np.asarray(diag.particle_pressure)))) > 0.0
    assert_roundoff(
        float(np.max(np.abs(dp - expect))), scale=scale, n_ops=m.ops_per_step(), dtype=F64, label="cfd_dem_budget"
    )


@pytest.mark.slow  # 15.6 s loaded (7.8 s in another chunk); Phase 09 amendment 1 ruling
def test_stepper_matches_coupled_step():
    """CFDDEMStepper (order 1, no stepper state) is coupled_step without the diagnostics."""
    m = _model()
    st = CFDDEMStepper()
    assert CFDDEMStepper.order == 1
    s0 = make_cfd_dem_state(m, _pair(), _random_u())
    assert st.init(m, s0, 0.0, 1e-3, {}) is None
    s1, ss = st.step(m, s0, None, 0.0, 1e-3, {})
    assert ss is None
    s2, _ = coupled_step(m, s0, 1e-3, {})
    _leaves_close(s1, s2, 1, "stepper_vs_coupled")


def test_one_way_particle_update():
    """One-way particle update has no pressure impulse.

    v^{n+1} = v^n + dt (F_p + F_contact + m g + V_p f_mean) / m and x^{n+1} = x^n + dt v*.
    """
    m = _model(two_way=False)
    s0 = make_cfd_dem_state(m, _pair(), _random_u())
    params = {"g": jnp.asarray([0.0, 0.0, -1.0]), "f_mean": jnp.asarray([0.3, 0.0, 0.0])}
    dt = 1e-3
    s1, diag = coupled_step(m, s0, dt, params)
    sp = s0.spheres
    f_p, _ = m.coupling_forces(s0, params)
    a, _ = accelerations(sp, m.dem.forces(sp, sp.particles.velocities, sp.omega, dt, params))
    vol = sp.particles.volumes[:, None]
    v_star = sp.particles.velocities + dt * (a + (f_p + vol * params["f_mean"]) / sp.mass[:, None])
    assert_array_roundoff(s1.spheres.particles.velocities, v_star, n_ops=200, dtype=F64, label="one_way_v")
    x1 = sp.particles.positions + dt * v_star
    assert_array_roundoff(s1.spheres.particles.positions, x1, n_ops=200, dtype=F64, label="one_way_x")
    assert float(jnp.max(jnp.abs(diag.particle_pressure))) == 0.0


def test_frozen_particles_fixed():
    """frozen_particles: positions, velocities, spins and eps are bitwise unchanged; the fluid still feels the drag."""
    m = _model(frozen=True)
    s0 = make_cfd_dem_state(m, _pair(), _random_u())
    s1, diag = coupled_step(m, s0, 1e-3, {})
    for a, b in [
        (s1.spheres.particles.positions, s0.spheres.particles.positions),
        (s1.spheres.particles.velocities, s0.spheres.particles.velocities),
        (s1.spheres.omega, s0.spheres.omega),
        (s1.eps_cells, s0.eps_cells),
        *zip(s1.eps_faces, s0.eps_faces, strict=True),
    ]:
        assert (np.asarray(a) == np.asarray(b)).all()
    assert float(jnp.max(jnp.abs(diag.drag))) > 0.0
    assert not bool(jnp.any(s1.flags))


# --------------------------------------------------------------------------------------------
# flags, step-size bound, tendencies
# --------------------------------------------------------------------------------------------


@pytest.mark.slow  # 19.3 s loaded; Phase 09 amendment 1 ruling
def test_void_underflow_flag_and_check():
    """Void underflow sets the sticky flag.

    Eight spheres d = 0.5 stacked at one point drive eps below eps_min: the sticky flag is set after a step and
    check_cfd_dem raises RuntimeError; a healthy state passes.
    """
    m = _model(cap=8)
    sp = sphere_state(np.full((8, 3), 0.5) + 1e-3 * np.arange(8)[:, None], radius=0.25, mass=1.0)
    s0 = make_cfd_dem_state(m, sp, _uniform_u(0.0))
    s1, _ = coupled_step(m, s0, 1e-4, {})
    assert bool(s1.flags[1])
    with pytest.raises(RuntimeError, match="void"):
        check_cfd_dem(s1)
    check_cfd_dem(make_cfd_dem_state(_model(), _pair(), _uniform_u(0.0)))


def test_solver_failure_flag_and_check():
    """A pressure CG capped at one iteration does not converge: the solver flag is set and check_cfd_dem raises."""
    m = _model(solver=CG(rtol=CG_TIGHT, atol=CG_TIGHT, max_steps=1, throw=False))
    s0 = make_cfd_dem_state(m, _pair(), _random_u())
    s1, diag = coupled_step(m, s0, 1e-3, {})
    assert not bool(diag.converged)
    assert bool(s1.flags[2])
    assert not bool(s1.flags[0])
    with pytest.raises(RuntimeError, match="solver"):
        check_cfd_dem(s1)
    s2, _ = coupled_step(_model(), s1, 1e-3, {})
    assert bool(s2.flags[2])  # sticky


@pytest.mark.parametrize("case", ["fluid_only", "dem_bound", "drag_bound"])
def test_max_stable_dt(case):
    """max_stable_dt = min(0.25 h^2 rho_f / mu, 0.5 m_p / beta_p, DEM limit 0.1 pi sqrt(m* / k_n))."""
    mu = 5.0 if case == "drag_bound" else MU
    m = _model(cap=1 if case == "fluid_only" else 2, mu=mu, drag=StokesDrag(mu=mu))
    sp = _empty() if case == "fluid_only" else _pair()
    s = make_cfd_dem_state(m, sp, _random_u())
    visc = 0.25 * H**2 / mu
    drag = 0.5 * _mass() / (3 * math.pi * mu * D)
    dem = 0.1 * math.pi * math.sqrt(_mass() / 2 / 1.0)
    expect = {"fluid_only": visc, "dem_bound": min(visc, drag, dem), "drag_bound": min(visc, drag, dem)}[case]
    assert expect == {"fluid_only": visc, "dem_bound": dem, "drag_bound": drag}[case]
    assert_roundoff(float(m.max_stable_dt(s, {})) - expect, scale=expect, n_ops=20, dtype=F64, label=f"dt_{case}")


@pytest.mark.slow  # 30.3 s loaded (7.6 s in another chunk); Phase 09 amendment 1 ruling
def test_explicit_and_implicit_rhs():
    """Tendencies of explicit_rhs and implicit_rhs.

    explicit_rhs: fluid tendency mu L u / (rho_f eps) before projection (fluid-only: mu lambda u), particle
    tendencies (v, (F_p + F_c + m g + V_p f) / m); implicit_rhs is zero; bool leaves are copied.
    """
    m = _model(cap=1)
    y = GRID.coordinates("face0")[..., 1]
    u0 = (jnp.sin(2 * jnp.pi * y), jnp.zeros((N, N, N)), jnp.zeros((N, N, N)))
    s = make_cfd_dem_state(m, _empty(), u0)
    r = m.explicit_rhs(s, 0.0, {})
    lam = -4.0 * math.sin(math.pi * H) ** 2 / H**2
    assert_array_roundoff(r.u[0], MU * lam * np.asarray(u0[0]), n_ops=20, dtype=F64, label="rhs_fluid")
    assert float(jnp.max(jnp.abs(r.eps_cells))) == 0.0
    m2 = _model()
    s2 = make_cfd_dem_state(m2, _pair(), _random_u())
    params = {"g": jnp.asarray([0.0, 0.0, -1.0]), "f_mean": jnp.asarray([0.3, 0.0, 0.0])}
    r2 = m2.explicit_rhs(s2, 0.0, params)
    sp = s2.spheres
    f_p, _ = m2.coupling_forces(s2, params)
    a, _ = accelerations(sp, m2.dem.forces(sp, sp.particles.velocities, sp.omega, 0.0, params))
    expect = a + (f_p + sp.particles.volumes[:, None] * params["f_mean"]) / sp.mass[:, None]
    assert_array_roundoff(r2.spheres.particles.velocities, expect, n_ops=200, dtype=F64, label="rhs_particles")
    assert (np.asarray(r2.spheres.particles.positions) == np.asarray(sp.particles.velocities)).all()
    z = m2.implicit_rhs(s2, 0.0, params)
    assert all(
        float(jnp.max(jnp.abs(x))) == 0.0 for x in jax.tree.leaves(z) if x.size and jnp.issubdtype(x.dtype, jnp.inexact)
    )
    assert (np.asarray(z.flags) == np.asarray(s2.flags)).all()


def test_ops_per_step():
    """Flop count of one step.

    ops_per_step = 120 n_cells + 56 support^3 cap + dem.ops_per_step() (CG iterations excluded: the exchange
    identities hold for any pressure).
    """
    m = _model()
    assert m.ops_per_step() == 120 * N**3 + 56 * 4**3 * 2 + m.dem.ops_per_step()


# --------------------------------------------------------------------------------------------
# configuration rules
# --------------------------------------------------------------------------------------------

GRID2D = StaggeredGrid(shape=(4, 4), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, True), halo=1)
GRID_WALL = StaggeredGrid(shape=(4, 4, 4), lower=(0.0,) * 3, upper=(1.0,) * 3, periodic=(True, True, False), halo=1)
INVALID = {
    "grid_3d": ({"grid": GRID2D}, "grid"),
    "grid_periodic": ({"grid": GRID_WALL}, "grid"),
    "mu": ({"mu": 0.0}, "mu"),
    "rho_f": ({"rho_f": -1.0}, "rho_f"),
    "rtol": ({"solver": CG(rtol=CG_REJECTED, atol=CG_OTHER)}, "rtol"),
    "atol": ({"solver": CG(rtol=CG_OTHER, atol=CG_REJECTED)}, "atol"),
    "frozen_one_way": ({"frozen": True, "two_way": False}, "frozen_particles"),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Contract section 2.2 ValueError rules of UnresolvedCFDDEM, one case per rule."""
    kw, match = INVALID[rule]
    with pytest.raises(ValueError, match=match):
        _model(**kw)


def test_int_config_accepted():
    """Integer mu and rho_f are coerced to float (static float fields)."""
    m = _model(mu=1, rho_f=2)
    assert isinstance(m.mu, float)
    assert isinstance(m.rho_f, float)
    assert (m.mu, m.rho_f) == (1.0, 2.0)


def test_metadata():
    """Row metadata: cfd_dem / vans3d, time order 1, no AD mode, conservation."""
    md = UnresolvedCFDDEM.metadata
    assert (md.key, md.family, md.equations, md.time_order, md.space_order) == (
        "cfd_dem.unresolved.stokes.peskin4",
        "cfd_dem",
        "vans3d",
        1,
        None,
    )
    assert md.ad_modes == frozenset({"none"})
    assert md.invariants == frozenset({"conservation"})


# --------------------------------------------------------------------------------------------
# shape, dtype, jit, vmap, AD, retracing
# --------------------------------------------------------------------------------------------


@eqx.filter_jit
def _jit_step(m: Any, s: Any, dt: Any) -> Any:
    return coupled_step(m, s, dt, {})[0]


@pytest.mark.slow  # float32 46.8 s, float64 27.4 s loaded; Phase 09 amendment 1 ruling
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_shape_dtype_jit(dtype):
    """Jit equals eager; float32 states stay float32 and float64 stay float64; shapes are preserved."""
    m = _model()
    s0 = make_cfd_dem_state(m, _pair(dtype=dtype), _random_u(dtype=dtype))
    s_eager, _ = coupled_step(m, s0, 1e-3, {})
    s_jit = _jit_step(m, s0, 1e-3)
    for a, b in zip(jax.tree.leaves(s_jit), jax.tree.leaves(s0), strict=True):
        assert a.shape == b.shape
        assert a.dtype == b.dtype
    _leaves_close(s_jit, s_eager, m.ops_per_step(), f"jit_eager_{jnp.dtype(dtype).name}")


@pytest.mark.slow  # 54.3 s loaded; Phase 09 amendment 1 ruling
def test_vmap_step():
    """Vmap over a batch of two states equals the per-state steps."""
    m = _model()
    states = [make_cfd_dem_state(m, _pair(), _random_u(seed=k)) for k in (0, 1)]
    batch = jax.tree.map(lambda *x: jnp.stack(x), *states)
    out = eqx.filter_vmap(lambda s: coupled_step(m, s, 1e-3, {})[0])(batch)
    for k, s in enumerate(states):
        one = jax.tree.map(lambda x, k=k: x[k], out)
        _leaves_close(one, coupled_step(m, s, 1e-3, {})[0], m.ops_per_step(), f"vmap{k}")


def test_coupling_forces_check_grads():
    """The drag exchange is linear in u and smooth in v (Stokes): forward and reverse derivatives (check_grads)."""
    m = _model()
    s0 = make_cfd_dem_state(m, _pair(), _random_u())

    def fn(u0: Any, v: Any) -> Any:
        u0, v = jnp.asarray(u0), jnp.asarray(v)
        s = eqx.tree_at(lambda q: (q.u[0], q.spheres.particles.velocities), s0, (u0, v))
        f_p, faces = m.coupling_forces(s, {})
        return jnp.sum(f_p**2) + jnp.sum(faces[0] * u0)

    check_grads(fn, (s0.u[0], s0.spheres.particles.velocities), order=1, modes=["fwd", "rev"])


@pytest.mark.slow  # 11.4 s loaded; Phase 09 amendment 1 ruling
def test_no_retrace():
    """Repeated steps with equal shapes compile once."""
    m = _model()

    @eqx.debug.assert_max_traces(max_traces=1)
    def go(s: Any) -> Any:
        return coupled_step(m, s, 1e-3, {})[0]

    f = eqx.filter_jit(go)
    for seed in (0, 1, 2):
        f(make_cfd_dem_state(m, _pair(), _random_u(seed=seed)))

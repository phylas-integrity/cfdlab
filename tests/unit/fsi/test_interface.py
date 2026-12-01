"""P7F-C01: interface conditions of the strongly coupled partitioned step (contract phase-7F.md rev. 2, section 8).

A Dirichlet-Neumann step solves the interface fixed point ``x* = F(x*)`` to ``B = atol + rtol ||x*||_2``. Checked
on (a) the piston (``ALEAcoustics1D`` plus ``SpringMountedRigidBody``, ``n = 32``, ``eps = 1e-6``, one period of
the first mode in 159 steps) and (b) the channel (``PotentialChannel`` Q1 ``32 x 8`` on ``[0, 1] x [0, 0.25]``
plus a clamped-clamped ``EulerBernoulliBeam`` of 32 elements, ``h_s = 0.1``, ``EI = 1``, ``dt = 1e-3``, ``rho_s /
rho_f in {10, 1, 0.1}``, one step from rest under a random wall pressure ``normal(key(0))``):

- the kinematic condition (the fluid boundary velocity equals the structure ``v^{n+1/2}`` up to ``B / dt``);
- the dynamic condition (the structure uses the load the fluid returns at ``x*``; the structure momentum balance
  of the implicit midpoint rule holds with that load, Newton's second law);
- the partitioned step equals the dense monolithic implicit midpoint step within ``kappa B`` (Degroote, Bathe and
  Vierendeels 2009, doi:10.1016/j.compstruc.2008.11.013);
- the accelerators: Gauss-Seidel substitution, the Kuttler-Wall Aitken factor (doi:10.1007/s00466-008-0255-5) and
  the IQN-ILS ``n + 1`` bound on affine maps.

Case (c) of the contract (cylinder plus spring in a MAC box) needs ``fsi.ibm_fluid`` (build step 14, after the
Phase 05 gate) and is added there.

Gap fills (reported with the step): the beam load is ``f = B L`` with ``B = load_matrix()`` (amendment 3); the
channel's random load is an external wall pressure ``f`` added to the fluid load by a test-local fluid wrapper;
the channel monolithic system is written on the beam's free dofs, ``(M + dt^2 K / 4 + rho_f B M_A P) dv = dt (B f
- K (u^n + dt v^n / 2))`` (``P`` picks the deflections), which is the contract's ``(S + rho_f M_A) a = g`` before
the rotations are eliminated; the piston monolithic system is linear in its ``2n + 2`` unknowns once the mesh
position is fixed, so the joint linear solve is repeated with the mesh updated from the last ``X^{n+1}`` until
``X^{n+1}`` is stationary (the mesh dependence is ``O(eps)``).
"""

import functools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.fem.space import FunctionSpace
from cfdlab.fsi.ale1d import ALEAcoustics1D, linear_nodes
from cfdlab.fsi.base import AbstractFluidPartition, FSIState
from cfdlab.fsi.beam import EulerBernoulliBeam
from cfdlab.fsi.closed_forms import piston_frequencies, piston_mode
from cfdlab.fsi.coupling import (
    COUPLING_ATOL,
    COUPLING_MAX_ITER,
    COUPLING_RTOL,
    IQNILS,
    Aitken,
    ConstantRelaxation,
    solve_interface,
)
from cfdlab.fsi.potential import PotentialChannel
from cfdlab.fsi.rigid import SpringMountedRigidBody
from cfdlab.fsi.stepping import PartitionedFSIModel, PartitionedMidpoint
from cfdlab.linalg.dense import DenseLU
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.unit

PARAMS = None
DTYPE = "float64"

# (a) piston: rho = c = L_0 = m = 1, k = 10 (section 3.12), first mode of amplitude eps L_0
PISTON = {"length0": 1.0, "rho": 1.0, "c": 1.0, "mass": 1.0, "stiffness": 10.0}
EPS = 1e-6
N_PISTON = 32
N_STEPS_PISTON = 159  # one period 2 pi / omega_1 at dt close to 0.5 h / c

# (b) channel [0, L] x [0, H] with a clamped-clamped beam on y = H
CH_LENGTH, CH_HEIGHT = 1.0, 0.25
CH_NX, CH_NY = 32, 8
BEAM_THICKNESS, BEAM_EI = 0.1, 1.0
RHO_F = 1.0
CH_DT = 1e-3
RATIOS = (10.0, 1.0, 0.1)
CH_HISTORY = 32  # IQN-ILS columns, at least n_if = 31 (section 8 C05)


def _omega1():
    p = PISTON
    return float(piston_frequencies(p["mass"], p["stiffness"], p["rho"], p["c"], p["length0"], 1)[0])


def _piston_dt():
    return 2.0 * math.pi / _omega1() / N_STEPS_PISTON


def _piston_model():
    p = PISTON
    fluid = ALEAcoustics1D(n_cells=N_PISTON, length0=p["length0"], rho=p["rho"], c=p["c"])
    structure = SpringMountedRigidBody(mass=p["mass"], stiffness=p["stiffness"], damping=0.0, ndim=1)
    return PartitionedFSIModel(fluid=fluid, structure=structure)


def _piston_state():
    """First piston mode at ``t = 0`` (``d = eps L_0``) sampled at the cell centres."""
    p = PISTON
    omega = _omega1()
    amplitude = -EPS * p["length0"] * p["rho"] * p["c"] * omega / math.sin(omega * p["length0"] / p["c"])
    nodes = linear_nodes(jnp.asarray(p["length0"] * (1.0 + EPS)), N_PISTON)
    centres = 0.5 * (nodes[1:] + nodes[:-1])
    pr, u, d, v = piston_mode(
        0.0, centres, omega=omega, amplitude=amplitude, rho=p["rho"], c=p["c"], length=p["length0"]
    )
    return FSIState(fluid=jnp.stack([pr, u], axis=1), structure=(d[None], v[None]))


def _stepper(accelerator, scale):
    return PartitionedMidpoint(
        accelerator=accelerator,
        adjoint_solver=DenseLU(throw=False),
        rtol=COUPLING_RTOL,
        atol=COUPLING_ATOL * scale,
        max_iter=COUPLING_MAX_ITER,
    )


@eqx.filter_jit
def _trajectory(model, stepper, s0, dt, n_steps):
    """Run ``n_steps`` coupled steps and keep the start state, end state, coupling solution and record of each."""

    def body(s, _):
        s1, sol, rec = stepper.step_with_coupling(model, s, 0.0, dt, PARAMS)
        return s1, (s, s1, sol, rec)

    _, out = jax.lax.scan(body, s0, None, length=n_steps)
    return out


class _LoadedChannel(AbstractFluidPartition):
    """Test stand-in: the channel fluid plus an external wall pressure ``f`` (the random load of case (b))."""

    channel: PotentialChannel
    f: jax.Array

    def solve(self, fs, x0, x1, dt, params):
        v1, load = self.channel.solve(fs, x0, x1, dt, params)
        return v1, load + self.f

    def interface_work(self, fs, fs1, x0, x1, dt, params):
        return self.channel.interface_work(fs, fs1, x0, x1, dt, params) + jnp.vdot(self.f, x1 - x0)

    def ops_per_solve(self):
        return self.channel.ops_per_solve() + 2 * int(self.f.shape[0])


def _beam(ratio):
    return EulerBernoulliBeam(
        n_elements=CH_NX,
        length=CH_LENGTH,
        rho_s_h=ratio * RHO_F * BEAM_THICKNESS,
        ei=BEAM_EI,
        supports="clamped-clamped",
    )


def _channel_fluid():
    mesh = structured_quad_mesh((CH_NX, CH_NY), (0.0, 0.0), (CH_LENGTH, CH_HEIGHT))
    return PotentialChannel(space=FunctionSpace(mesh, 1), rho_f=RHO_F, solver=DenseLU(throw=False))


def _random_load(n_if):
    return jax.random.normal(jax.random.key(0), (n_if,), jnp.float64)


@functools.cache
def _channel_added_mass():
    return np.asarray(_channel_fluid().added_mass_operator())


def _channel_monolithic(ratio):
    """Dense monolithic midpoint step of case (b) on the beam's free dofs (float64 NumPy).

    From rest: ``(M + h^2 K + rho_f B M_A P) dv = dt B f`` with ``h = dt / 2``; ``x^{n+1} = h P dv``.
    Returns ``(x_mono, kappa, N)``.
    """
    beam = _beam(ratio)
    m, k, b = beam.mass_matrix(), beam.stiffness_matrix(), beam.load_matrix()
    n_dof, n_if = b.shape
    pick = np.zeros((n_if, n_dof))
    pick[np.arange(n_if), np.arange(0, n_dof, 2)] = 1.0
    h = CH_DT / 2
    a = m + h * h * k + RHO_F * b @ _channel_added_mass() @ pick
    f = np.asarray(_random_load(n_if))
    dv = np.linalg.solve(a, CH_DT * (b @ f))
    return h * (pick @ dv), float(np.linalg.cond(a)), n_dof


@functools.cache
def _channel_case(ratio):
    beam = _beam(ratio)
    n_if = beam.n_interface
    fluid = _LoadedChannel(channel=_channel_fluid(), f=_random_load(n_if))
    model = PartitionedFSIModel(fluid=fluid, structure=beam)
    x_mono, _, _ = _channel_monolithic(ratio)
    scale = float(np.max(np.abs(x_mono)))  # interface scale of the case (section 2.2)
    stepper = _stepper(IQNILS(omega0=0.5, history=CH_HISTORY), scale)
    zero = jnp.zeros((beam.n_dof,), jnp.float64)
    s0 = FSIState(fluid=jnp.zeros((n_if,), jnp.float64), structure=(zero, zero))
    return model, stepper, CH_DT, _trajectory(model, stepper, s0, CH_DT, 1)


@functools.cache
def _piston_case():
    model = _piston_model()
    stepper = _stepper(IQNILS(omega0=0.5, history=4), EPS * PISTON["length0"])
    dt = _piston_dt()
    return model, stepper, dt, _trajectory(model, stepper, _piston_state(), dt, N_STEPS_PISTON)


def _case(name):
    if name == "piston":
        return _piston_case()
    return _channel_case(float(name.split("_")[1]))


CASES = ["piston"] + [f"channel_{r:g}" for r in RATIOS]


def _steps(out):
    n = int(out[3].kinematic_defect.shape[0])
    return [jax.tree.map(lambda a, k=k: a[k], out) for k in range(n)]


def _wet(model, vec):
    """Interface components of a structure dof vector (deflections of the beam, all dofs of the rigid body)."""
    return vec[0::2] if isinstance(model.structure, EulerBernoulliBeam) else vec


def _bound(stepper, x):
    """Coupling exit bound ``B = atol + rtol ||x||_2`` (section 2.2)."""
    return stepper.atol + stepper.rtol * float(jnp.linalg.norm(x))


def _piston_residual(z, q0, x0, v0, d_mesh, dt):
    """Residual of the monolithic midpoint step of the piston, affine in ``z = (q^{n+1}, X^{n+1}, V^{n+1})``.

    Section 3.4 and 3.9: ``|K|^{n+1} q^{n+1} - |K|^n q^n + dt (G_R - G_L)(q^{n+1/2}) = 0`` with ``G = (A - w I)
    q_f``, wall face ``(p_1, 0)``, piston face ``(p_N, w_b)``, ``w_b = (X^{n+1} - X^n) / dt``; ``m (V^{n+1} - V^n)
    = dt (-k X^{n+1/2} + p_b^{n+1/2})``; ``X^{n+1} - X^n = dt V^{n+1/2}``. The mesh (``|K|^{n+1}`` and the node
    velocities ``w``) is that of the piston position ``d_mesh``.
    """
    p = PISTON
    n, rc2, rho = N_PISTON, p["rho"] * p["c"] ** 2, p["rho"]
    q1, x1, v1 = z[: 2 * n].reshape(n, 2), z[2 * n], z[2 * n + 1]
    frac = np.arange(n + 1) / n
    w = (d_mesh - x0) * frac / dt
    k0, k1 = (p["length0"] + x0) / n, (p["length0"] + d_mesh) / n
    qm = 0.5 * (q0 + q1)
    w_b = (x1 - x0) / dt
    pf = np.concatenate([qm[:1, 0], 0.5 * (qm[:-1, 0] + qm[1:, 0]), qm[-1:, 0]])
    uf = np.concatenate([[0.0], 0.5 * (qm[:-1, 1] + qm[1:, 1]), [w_b]])
    g = np.stack([rc2 * uf - w * pf, pf / rho - w * uf], axis=1)
    fluid = k1 * q1 - k0 * q0 + dt * (g[1:] - g[:-1])
    load = 0.5 * (q0[-1, 0] + q1[-1, 0])
    momentum = p["mass"] * (v1 - v0) - dt * (-p["stiffness"] * 0.5 * (x0 + x1) + load)
    kinematic = x1 - x0 - 0.5 * dt * (v0 + v1)
    return np.concatenate([fluid.ravel(), [momentum, kinematic]])


def _piston_monolithic(s0, dt, n_mesh_updates=6):
    """Dense monolithic step of the piston (float64 NumPy): one joint ``(2n + 2)`` linear solve per mesh update.

    Returns ``(x_mono, kappa, N, last_mesh_change)``.
    """
    q0 = np.asarray(s0.fluid)
    x0, v0 = float(s0.structure[0][0]), float(s0.structure[1][0])
    n_unk = 2 * N_PISTON + 2
    d_mesh, change, kappa = x0 + dt * v0, math.inf, math.inf
    for _ in range(n_mesh_updates):
        r0 = _piston_residual(np.zeros(n_unk), q0, x0, v0, d_mesh, dt)
        a = np.stack([_piston_residual(e, q0, x0, v0, d_mesh, dt) - r0 for e in np.eye(n_unk)], axis=1)
        z = np.linalg.solve(a, -r0)
        change, d_mesh = abs(z[2 * N_PISTON] - d_mesh), float(z[2 * N_PISTON])
        kappa = float(np.linalg.cond(a))
    return np.array([d_mesh]), kappa, n_unk, change


@pytest.mark.parametrize("name", CASES)
def test_kinematic_condition(name):
    """Kinematic interface condition: the fluid moves the interface with the structure's midpoint velocity.

    Every step's ``kinematic_defect = ||F(x*) - x*||_2`` is the exit bound ``B = atol + rtol ||x*||_2`` (plus the
    round-off of the extra fluid and structure solve), and the fluid boundary velocity ``w_b = (x* - x^n) / dt``
    equals the structure ``v^{n+1/2}`` to ``c_map B / dt`` (``c_map = 1``, since ``v^{n+1/2} = (x^{n+1} - x^n) /
    dt`` for the implicit midpoint rule) plus round-off.
    """
    model, stepper, dt, out = _case(name)
    worst_kin, worst_vel = 0.0, 0.0
    for k, (s, s1, sol, rec) in enumerate(_steps(out)):
        assert bool(sol.converged), f"{name} step {k}: coupling did not converge"
        b = _bound(stepper, sol.x)
        x_norm = float(jnp.linalg.norm(sol.x))
        defect = float(rec.kinematic_defect)
        assert_roundoff(
            max(0.0, defect - b), scale=x_norm, n_ops=model.ops_per_step(), dtype=DTYPE, label=f"C01.kin.{name}"
        )
        xn = model.structure.interface_displacement(s.structure)
        w_b = (sol.x - xn) / dt
        v_mid = _wet(model, 0.5 * (s.structure[1] + s1.structure[1]))
        gap = float(jnp.linalg.norm(w_b - v_mid))
        assert_roundoff(
            max(0.0, gap - b / dt),
            scale=float(jnp.linalg.norm(v_mid)),
            n_ops=4,
            dtype=DTYPE,
            label=f"C01.wb.{name}",
        )
        worst_kin, worst_vel = max(worst_kin, defect / b), max(worst_vel, gap * dt / b)
    print(f"C01.kin.{name}: max defect / B = {worst_kin:.3e}; max |w_b - v| dt / B = {worst_vel:.3e}")


def _check_steps(n):
    return sorted({0, n // 2, n - 1})


def _momentum(model, ss0, ss1, load, dt):
    """Return ``(defect, scale)`` of the structure momentum balance of the implicit midpoint step.

    Rigid: ``m (V^{n+1} - V^n) - dt (L - k X^{n+1/2} - c V^{n+1/2})``; beam: ``M (v^{n+1} - v^n) - dt (B L - K
    u^{n+1/2})`` (amendment 3). Scale ``|m V^{n+1}| + |m V^n| + dt |L|`` (section 8), in 2-norms.
    """
    st = model.structure
    (u0, v0), (u1, v1) = (tuple(np.asarray(a) for a in ss) for ss in (ss0, ss1))
    load = np.asarray(load)
    if isinstance(st, EulerBernoulliBeam):
        m, k, b = st.mass_matrix(), st.stiffness_matrix(), st.load_matrix()
        force = b @ load
        defect = m @ (v1 - v0) - dt * (force - k @ (0.5 * (u0 + u1)))
        mv0, mv1 = m @ v0, m @ v1
    else:
        force = load
        internal = st.stiffness * 0.5 * (u0 + u1) + st.damping * 0.5 * (v0 + v1)
        defect = st.mass * (v1 - v0) - dt * (force - internal)
        mv0, mv1 = st.mass * v0, st.mass * v1
    scale = float(np.linalg.norm(mv1) + np.linalg.norm(mv0) + dt * np.linalg.norm(force))
    return float(np.linalg.norm(defect)), scale


@eqx.filter_jit
def _fluid_then_structure(model, s, xn, x_star, dt):
    """Fluid load at ``x*`` and the structure step driven by it, compiled like the coupled step."""
    _, load = model.fluid.solve(s.fluid, xn, x_star, dt, PARAMS)
    return load, model.structure.solve(s.structure, load, dt, PARAMS)


_DYNAMIC_SLOW = {  # measured on the loaded laptop, 2026-11-30 (idle re-time at step 23)
    "piston": "15.5 s",
    "channel_10": "11.7 s",
}


@pytest.mark.parametrize("name", [pytest.param(c, marks=pytest.mark.slow) if c in _DYNAMIC_SLOW else c for c in CASES])
def test_dynamic_condition(name):
    """Dynamic interface condition: the structure is driven by the load the fluid returns at ``x*``.

    Recomputing the fluid load ``L^{n+1/2}`` at the converged ``x*`` and the structure step with it reproduces the
    stepped structure state (the same array is passed: ``assert_array_roundoff(n_ops = 1)``), and the structure
    momentum balance of the implicit midpoint rule (Newton's second law) holds with that load to round-off
    (scale ``|m V^{n+1}| + |m V^n| + dt |L|``, ``n_ops = 6``). Checked at the first, middle and last step.
    """
    model, _, dt, out = _case(name)
    steps = _steps(out)
    worst = 0.0
    for k in _check_steps(len(steps)):
        s, s1, sol, _ = steps[k]
        xn = model.structure.interface_displacement(s.structure)
        load, ss1 = _fluid_then_structure(model, s, xn, sol.x, dt)
        for got, ref, part in zip(ss1, s1.structure, ("x", "v"), strict=True):
            assert_array_roundoff(got, ref, n_ops=1, dtype=DTYPE, label=f"C01.load.{name}.{part}")
        defect, scale = _momentum(model, s.structure, s1.structure, load, dt)
        assert_roundoff(defect, scale=scale, n_ops=6, dtype=DTYPE, label=f"C01.momentum.{name}")
        worst = max(worst, defect / scale)
    print(f"C01.momentum.{name}: max defect / scale = {worst:.3e}")


@pytest.mark.parametrize("name", CASES)
def test_partitioned_equals_monolithic(name):
    """The converged partitioned step equals the dense monolithic implicit midpoint step.

    ``|x - x_mono| <= kappa B + roundoff_atol(N^3, ||x_mono||)``, ``kappa`` the 2-norm condition number of the
    monolithic matrix (float64 NumPy): the partitioned step solves the monolithic equations exactly except for the
    kinematic residual ``||F(x*) - x*|| <= B`` (Degroote, Bathe and Vierendeels 2009). Piston: first step,
    ``(2n + 2)`` unknowns; channel: one step from rest on the beam's free dofs.
    """
    model, stepper, dt, out = _case(name)
    s, s1, sol, _ = _steps(out)[0]
    if name == "piston":
        x_mono, kappa, n_unk, change = _piston_monolithic(s, dt)
        assert_roundoff(change, scale=float(np.abs(x_mono[0])), n_ops=n_unk**3, dtype=DTYPE, label="C01.mono.mesh")
    else:
        x_mono, kappa, n_unk = _channel_monolithic(float(name.split("_")[1]))
    x = np.asarray(model.structure.interface_displacement(s1.structure))
    err = float(np.linalg.norm(x - x_mono))
    b = _bound(stepper, sol.x)
    x_scale = float(np.linalg.norm(x_mono))
    assert_roundoff(max(0.0, err - kappa * b), scale=x_scale, n_ops=n_unk**3, dtype=DTYPE, label=f"C01.mono.{name}")
    floor = roundoff_atol(n_unk**3, x_scale, DTYPE)
    print(
        f"C01.mono.{name}: |x - x_mono| = {err:.3e}, |x_mono| = {x_scale:.3e}, kappa = {kappa:.3e}, "
        f"B = {b:.3e}, kappa B = {kappa * b:.3e}, roundoff = {floor:.3e}, n_iter = {int(sol.n_iter)}"
    )


# ---------------------------------------------------------------------------------------------------------------
# accelerators (section 8 C01, last item)


def _affine_map(n, seed, radius):
    """``F(x) = A x + b`` with ``||A||_2 = radius`` (float64)."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    a *= radius / np.linalg.norm(a, 2)
    return jnp.asarray(a), jnp.asarray(rng.standard_normal(n))


def _apply_affine(x, params):
    a, b = params
    return a @ x + b


def _solve_affine(acc, n, seed, radius, max_iter=COUPLING_MAX_ITER):
    params = _affine_map(n, seed, radius)
    sol = solve_interface(
        _apply_affine,
        jnp.zeros(n),
        params,
        acc,
        rtol=COUPLING_RTOL,
        atol=COUPLING_ATOL,
        max_iter=max_iter,
        adjoint_solver=DenseLU(throw=False),
    )
    return sol, params


def test_gauss_seidel_is_plain_substitution():
    """``ConstantRelaxation(1.0)``: ``x_{k+1} = F(x_k)`` bitwise (Gauss-Seidel substitution)."""
    acc = ConstantRelaxation(1.0)
    x, fx = jnp.array([0.3, -1.0, 2.0]), jnp.array([1.0 / 7.0, 5.0, -0.25])
    new, _ = acc.update(x, fx, acc.init(x, fx))
    assert bool(jnp.array_equal(new, fx))


def test_aitken_hand_value_diagonal_map():
    """Kuttler-Wall factor on ``F(x) = diag(1/2, 1/4) x`` from ``x_0 = (1, 1)``, ``omega_0 = 1/2``.

    ``r_0 = (-1/2, -3/4)``, ``x_1 = (3/4, 5/8)``, ``r_1 = (-3/8, -15/32)``; ``omega_1 = -omega_0 r_0 . (r_1 - r_0)
    / |r_1 - r_0|^2 = (35/256) / (97/1024) = 140/97`` (below ``omega_max = 2``), ``x_2 = x_1 + omega_1 r_1 = (81,
    -20) / 388``.
    """
    acc = Aitken(omega0=0.5, omega_max=2.0)
    a = jnp.diag(jnp.array([0.5, 0.25]))
    x0 = jnp.array([1.0, 1.0])
    st = acc.init(x0, a @ x0)
    x1, st = acc.update(x0, a @ x0, st)
    x2, _ = acc.update(x1, a @ x1, st)
    assert_array_roundoff(x1, np.array([0.75, 0.625]), n_ops=2, dtype=DTYPE, label="C01.aitken.x1")
    assert_array_roundoff(x2, np.array([81.0, -20.0]) / 388.0, n_ops=14, dtype=DTYPE, label="C01.aitken.x2")


@pytest.mark.parametrize("n", [3, 6])
def test_iqnils_affine_within_n_plus_one(n):
    """IQN-ILS on an affine map of dimension ``n`` converges in at most ``n + 1`` updates.

    Degroote, Bathe and Vierendeels 2009, section 3.3: the least-squares update spans the Krylov space of the
    residual. Map with ``||A||_2 = 2`` (Gauss-Seidel may diverge); the fixed point matches ``(I - A)^{-1} b`` to
    ``||(I - A)^{-1}||_2 B`` plus round-off. The budget is ``n + 2`` updates so that convergence after ``n + 1``
    is confirmed by the exit test.
    """
    sol, (a, b) = _solve_affine(IQNILS(omega0=0.5, history=n), n, 100 + n, 2.0, max_iter=n + 2)
    assert bool(sol.converged)
    assert int(sol.n_iter) <= n + 1
    m = np.eye(n) - np.asarray(a)
    x_star = np.linalg.solve(m, np.asarray(b))
    c_map = float(np.linalg.norm(np.linalg.inv(m), 2))
    bound = COUPLING_ATOL + COUPLING_RTOL * float(np.linalg.norm(np.asarray(sol.x)))
    err = float(np.linalg.norm(np.asarray(sol.x) - x_star))
    assert_roundoff(
        max(0.0, err - c_map * bound),
        scale=float(np.linalg.norm(x_star)),
        n_ops=n**3,
        dtype=DTYPE,
        label=f"C01.iqnils.n{n}",
    )


@pytest.mark.parametrize("name", ["relax", "aitken", "iqnils"])
def test_accelerator_jit_equals_eager(name):
    """One accelerator update under ``eqx.filter_jit`` equals the eager update (same operations)."""
    acc = {"relax": ConstantRelaxation(0.5), "aitken": Aitken(0.5, 2.0), "iqnils": IQNILS(0.5, 3)}[name]
    a, b = _affine_map(4, 7, 0.8)
    x0 = jnp.zeros(4)

    def two(x):
        st = acc.init(x, a @ x + b)
        x1, st = acc.update(x, a @ x + b, st)
        return acc.update(x1, a @ x1 + b, st)[0]

    assert_array_roundoff(eqx.filter_jit(two)(x0), two(x0), n_ops=4 * 4 * 4, dtype=DTYPE, label=f"C01.jit.{name}")


def test_coupled_step_no_retracing():
    """Repeated coupled steps of equal shapes trace the step once (``eqx.debug.assert_max_traces``)."""
    model = _piston_model()
    stepper = _stepper(IQNILS(omega0=0.5, history=4), EPS)
    dt = _piston_dt()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def step(s):
        return stepper.step_with_coupling(model, s, 0.0, dt, PARAMS)[0]

    s = _piston_state()
    for _ in range(3):
        s = step(s)
    jax.block_until_ready(s)


def _bad_stepper(rtol, atol, max_iter):
    return PartitionedMidpoint(ConstantRelaxation(1.0), DenseLU(throw=False), rtol, atol, max_iter)


_INVALID = {
    "relax_omega": lambda: ConstantRelaxation(0.0),
    "aitken_omega0": lambda: Aitken(omega0=1.5, omega_max=1.0),
    "aitken_omega_max": lambda: Aitken(omega0=0.5, omega_max=0.0),
    "iqnils_history": lambda: IQNILS(omega0=0.5, history=0),
    "stepper_rtol": lambda: _bad_stepper(-COUPLING_RTOL, 1.0, 1),
    "stepper_atol": lambda: _bad_stepper(COUPLING_RTOL, 0.0, 1),
    "stepper_max_iter": lambda: _bad_stepper(COUPLING_RTOL, 1.0, 0),
}


@pytest.mark.parametrize("rule", sorted(_INVALID))
def test_invalid_config_raises(rule):
    """Out-of-range static configuration of the accelerators and the coupled stepper raises ValueError."""
    with pytest.raises(ValueError, match="must"):
        _INVALID[rule]()


def test_int_config_accepted():
    """Integer relaxation factors are coerced to float: ``ConstantRelaxation(1)`` equals ``ConstantRelaxation(1.0)``."""
    acc = ConstantRelaxation(1)
    assert isinstance(acc.omega, float)
    x, fx = jnp.array([1.0, 2.0]), jnp.array([0.5, -0.5])
    new, _ = acc.update(x, fx, acc.init(x, fx))
    assert bool(jnp.array_equal(new, ConstantRelaxation(1.0).update(x, fx, None)[0]))

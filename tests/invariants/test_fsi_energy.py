"""P7F-C02: interface energy balance and the discrete energy identities of the FSI partitions.

Contract docs/design/phase-7F.md revision 2, section 8 P7F-C02, with amendment 3 of
docs/decisions/phase7F-contract-amendments.md (beam load ``f = B L``). Checked laws:

- Structure energy identity of the implicit midpoint rule (Hairer, Lubich and Wanner 2006,
  doi:10.1007/3-540-30666-8): ``E_s^{n+1} - E_s^n = dt (L - c V)^{n+1/2} . V^{n+1/2}`` for the rigid body and
  ``E_s^{n+1} - E_s^n = dt (B L^{n+1/2}) . v^{n+1/2}`` for the beam, per step to round-off.
- Interface energy balance of the strongly coupled Dirichlet-Neumann step (Piperno, Farhat and Larrouturou 1995,
  doi:10.1016/0045-7825(95)92707-9): the fluid work ``p_b^{n+1/2} (x* - x^n)`` and the structure work
  ``L^{n+1/2} . (x^{n+1} - x^n)`` differ by ``L^{n+1/2} . (x* - x^{n+1})``, so ``|W_f - W_s| <= |L| B`` with the
  coupling exit bound ``B = atol + rtol ||x*||_2`` (section 2.2, ``c_map = |L|``), plus round-off.
- Fixed-mesh fluid energy identity of the central ALE scheme with midpoint time stepping: ``E_f^{n+1} - E_f^n +
  dt p_b^{n+1/2} w_b = 0`` (``H A`` symmetric, telescoping central fluxes).
- Negative control: loose coupling (``max_iter = 1``) breaks the interface balance.

Problem: the piston of section 3.12 (``rho = c = L_0 = m = 1``, ``k = 10``, no damping), ``n = 32`` cells,
``eps = 1e-6``, first coupled mode, ``dt = 0.5 h / c``, one period (159 steps), ``IQNILS(0.5, 4)``.
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.fsi.ale1d import ALEAcoustics1D, linear_nodes
from cfdlab.fsi.base import FSIState
from cfdlab.fsi.beam import EulerBernoulliBeam
from cfdlab.fsi.closed_forms import piston_frequencies, piston_mode
from cfdlab.fsi.coupling import COUPLING_ATOL, COUPLING_MAX_ITER, COUPLING_RTOL, IQNILS
from cfdlab.fsi.rigid import SpringMountedRigidBody
from cfdlab.fsi.stepping import PartitionedFSIModel, PartitionedMidpoint
from cfdlab.linalg.dense import DenseLU
from cfdlab.testing.tolerances import ToleranceError, assert_roundoff

pytestmark = pytest.mark.invariants

PARAMS = None
DTYPE = "float64"
L0, RHO, C, MASS, STIFF = 1.0, 1.0, 1.0, 1.0, 10.0  # section 3.12 piston
N_CELLS = 32
EPS = 1e-6  # piston amplitude relative to L_0
DT = 0.5 * (L0 / N_CELLS) / C  # acoustic CFL 0.5
OMEGA = float(piston_frequencies(MASS, STIFF, RHO, C, L0, 1)[0])
N_STEPS = round(2.0 * math.pi / OMEGA / DT)  # one period: 159 steps
ATOL = COUPLING_ATOL * EPS * L0  # coupling solver setting in interface units (section 2.2)
LOOSE_MAX_ITER = 1  # negative control: no coupling iteration
N_STRUCT_STEPS = 50  # structure-only identity runs
BALANCE_N_OPS = 8  # section 8 P7F-C02


def _piston_model() -> PartitionedFSIModel:
    fluid = ALEAcoustics1D(n_cells=N_CELLS, length0=L0, rho=RHO, c=C)
    structure = SpringMountedRigidBody(mass=MASS, stiffness=STIFF, damping=0.0, ndim=1)
    return PartitionedFSIModel(fluid=fluid, structure=structure)


def _amplitude() -> float:
    """Pressure amplitude ``P`` of the first mode with piston displacement ``d(0) = eps L_0``."""
    return -EPS * L0 * RHO * C * OMEGA / math.sin(OMEGA * L0 / C)


def _piston_state() -> FSIState:
    """First coupled mode at ``t = 0`` sampled at the cell centres of ``linear_nodes(L_0 + d(0))``."""
    nodes = linear_nodes(jnp.asarray(L0 * (1.0 + EPS), dtype=jnp.float64), N_CELLS)
    centres = 0.5 * (nodes[1:] + nodes[:-1])
    p, u, d, v = piston_mode(0.0, centres, omega=OMEGA, amplitude=_amplitude(), rho=RHO, c=C, length=L0)
    return FSIState(fluid=jnp.stack([p, u], axis=1), structure=(d[None], v[None]))


def _stepper(max_iter: int) -> PartitionedMidpoint:
    return PartitionedMidpoint(
        accelerator=IQNILS(omega0=0.5, history=4),
        adjoint_solver=DenseLU(throw=False),
        rtol=COUPLING_RTOL,
        atol=ATOL,
        max_iter=max_iter,
    )


@eqx.filter_jit
def _run(model: PartitionedFSIModel, stepper: PartitionedMidpoint, s0: FSIState) -> Any:
    """``N_STEPS`` coupled steps, returning every state ``s^0 .. s^{N-1}``, record and coupling solution."""

    def body(s: FSIState, k: jax.Array) -> tuple[FSIState, Any]:
        s1, sol, rec = stepper.step_with_coupling(model, s, k * DT, DT, PARAMS)
        return s1, (s, rec, sol)

    return jax.lax.scan(body, s0, jnp.arange(N_STEPS))


def _piston_run(max_iter: int) -> dict[str, np.ndarray]:
    """Run the piston and return per-step float64 NumPy diagnostics."""
    model = _piston_model()
    final, (states, rec, sol) = _run(model, _stepper(max_iter), _piston_state())
    q = np.concatenate([np.asarray(states.fluid), np.asarray(final.fluid)[None]])
    d = np.concatenate([np.asarray(states.structure[0])[:, 0], np.asarray(final.structure[0])])
    load = 0.5 * (q[:-1, -1, 0] + q[1:, -1, 0])  # L^{n+1/2} = p_b^{n+1/2} (fluid side, section 3.4)
    return {
        "w_fluid": np.asarray(rec.work_fluid),
        "w_structure": np.asarray(rec.work_structure),
        "kinematic": np.asarray(rec.kinematic_defect),
        "x_star": np.asarray(sol.x)[:, 0],
        "n_iter": np.asarray(sol.n_iter),
        "converged": np.asarray(sol.converged),
        "load": load,
        "d": d,
    }


@pytest.fixture(scope="module")
def tight() -> dict[str, np.ndarray]:
    """Strongly coupled piston run (coupling budget ``COUPLING_MAX_ITER``)."""
    return _piston_run(COUPLING_MAX_ITER)


def _rigid() -> SpringMountedRigidBody:
    return SpringMountedRigidBody(mass=1.5, stiffness=3.0, damping=0.4, ndim=2)


def _beam() -> EulerBernoulliBeam:
    """Section 8 P7F-C01 (b) beam: 32 elements clamped-clamped, ``L = 1``, ``rho_s h_s = 1``, ``EI = 1``."""
    return EulerBernoulliBeam(n_elements=32, length=1.0, rho_s_h=1.0, ei=1.0, supports="clamped-clamped")


STRUCTURES = {"rigid": (_rigid, 0.05), "beam": (_beam, 1e-3)}  # factory and dt


@eqx.filter_jit
def _drive(structure: Any, ss0: Any, loads: jax.Array, dt: float) -> Any:
    """Advance ``structure`` under the load sequence; return every state ``ss^0 .. ss^N``."""

    def body(ss: Any, load: jax.Array) -> tuple[Any, Any]:
        ss1 = structure.solve(ss, load, dt, PARAMS)
        return ss1, ss1

    _, traj = jax.lax.scan(body, ss0, loads)
    return jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), ss0, traj)


@pytest.mark.parametrize("kind", ["rigid", "beam"])
def test_structure_energy_identity(kind):
    """Implicit midpoint energy identity per step (Hairer, Lubich and Wanner 2006; amendment 3 for the beam).

    ``E_s^{n+1} - E_s^n - dt (L - c V)^{n+1/2} . V^{n+1/2} = 0`` (rigid, ``c = 0.4``) and ``E_s^{n+1} - E_s^n -
    dt (B L^{n+1/2}) . v^{n+1/2} = 0`` (beam, ``B = load_matrix()``), random state and loads; ``assert_roundoff``
    with the scale the sum of the magnitudes of the four terms and ``n_ops = 10 n_dof``.
    """
    factory, dt = STRUCTURES[kind]
    structure = factory()
    if isinstance(structure, EulerBernoulliBeam):
        n_dof, n_if = structure.n_dof, structure.n_interface
        bmat, damping = structure.load_matrix(), 0.0
    else:
        n_dof = n_if = structure.ndim
        bmat, damping = np.eye(n_dof), structure.damping
    k_x, k_v, k_l = jax.random.split(jax.random.key(0), 3)
    ss0 = (jax.random.normal(k_x, (n_dof,), jnp.float64), jax.random.normal(k_v, (n_dof,), jnp.float64))
    loads = jax.random.normal(k_l, (N_STRUCT_STEPS, n_if), jnp.float64)
    traj = _drive(structure, ss0, loads, dt)
    v = np.asarray(traj[1])
    energy = np.asarray(jax.vmap(lambda u, w: structure.energy((u, w), PARAMS))(traj[0], traj[1]))
    worst = 0.0
    for n in range(N_STRUCT_STEPS):
        vh = 0.5 * (v[n] + v[n + 1])
        w_load = dt * float(np.dot(bmat @ np.asarray(loads[n]), vh))
        w_damp = dt * damping * float(np.dot(vh, vh))
        defect = energy[n + 1] - energy[n] - w_load + w_damp
        scale = abs(energy[n + 1]) + abs(energy[n]) + abs(w_load) + abs(w_damp)
        worst = max(worst, abs(defect) / scale)
        assert_roundoff(defect, scale=scale, n_ops=10 * n_dof, dtype=DTYPE, label=f"fsi.energy.{kind}[{n}]")
    print(f"{kind}: max relative energy defect {worst:.3e}")


def _balance(run: dict[str, np.ndarray], label: str) -> float:
    """Assert ``max(0, |W_f - W_s| - |L| B)`` at round-off for every step; return the max relative imbalance."""
    worst = 0.0
    for n in range(N_STEPS):
        w_f, w_s = float(run["w_fluid"][n]), float(run["w_structure"][n])
        bound = abs(float(run["load"][n])) * (ATOL + COUPLING_RTOL * abs(float(run["x_star"][n])))
        scale = abs(w_f) + abs(w_s)
        worst = max(worst, abs(w_f - w_s) / scale)
        assert_roundoff(
            max(0.0, abs(w_f - w_s) - bound), scale=scale, n_ops=BALANCE_N_OPS, dtype=DTYPE, label=f"{label}[{n}]"
        )
    return worst


def _summary(run: dict[str, np.ndarray]) -> str:
    """Max relative imbalance, max kinematic defect and max displacement error relative to ``eps L_0``."""
    t = jnp.arange(N_STEPS + 1, dtype=jnp.float64) * DT
    x = jnp.zeros((1,), jnp.float64)
    d_exact = jax.vmap(lambda s: piston_mode(s, x, omega=OMEGA, amplitude=_amplitude(), rho=RHO, c=C, length=L0)[2])
    err = float(np.max(np.abs(run["d"] - np.asarray(d_exact(t))))) / (EPS * L0)
    rel = np.abs(run["w_fluid"] - run["w_structure"]) / (np.abs(run["w_fluid"]) + np.abs(run["w_structure"]))
    return (
        f"max relative imbalance {float(np.max(rel)):.3e}, max kinematic defect {float(np.max(run['kinematic'])):.3e}, "
        f"displacement error / (eps L0) {err:.3e}, "
        f"iterations {int(np.min(run['n_iter']))}..{int(np.max(run['n_iter']))}"
    )


def test_interface_energy_balance_per_step(tight):
    """Interface energy balance of the strongly coupled step (Piperno, Farhat and Larrouturou 1995).

    ``|W_fluid - W_structure| <= |L^{n+1/2}| B``, ``B = atol + rtol ||x*||_2`` (``c_map = |L|``), plus round-off
    with scale ``|W_fluid| + |W_structure|`` and ``n_ops = 8``, asserted at every one of the 159 steps.
    """
    assert bool(np.all(tight["converged"]))
    _balance(tight, "fsi.balance")
    print(f"tight: {_summary(tight)}")


def test_loose_coupling_breaks_balance(tight):
    """Negative control: without coupling iterations (``max_iter = 1``) the balance check raises.

    The loosely coupled step leaves the interface residual at the first accelerator update, so the energy the
    fluid transfers is not the energy the structure receives (Piperno, Farhat and Larrouturou 1995).
    """
    loose = _piston_run(LOOSE_MAX_ITER)
    print(f"loose: {_summary(loose)}")
    print(f"tight: {_summary(tight)}")
    with pytest.raises(ToleranceError):
        _balance(loose, "fsi.balance.loose")


def _fluid_energy(q: np.ndarray, nodes: np.ndarray) -> float:
    """``E_f = sum |K_i| (p_i^2 / (2 rho c^2) + rho u_i^2 / 2)`` (section 3.4)."""
    vol = nodes[1:] - nodes[:-1]
    return float(np.sum(vol * (q[:, 0] ** 2 / (2.0 * RHO * C**2) + RHO * q[:, 1] ** 2 / 2.0)))


@eqx.filter_jit
def _frozen_run(fluid: ALEAcoustics1D, q0: jax.Array, nodes: jax.Array, w_b: jax.Array) -> Any:
    """Midpoint steps on the frozen node set (``w = 0``) with the piston-face velocity ``w_b`` per step."""

    def body(q: jax.Array, wb: jax.Array) -> tuple[jax.Array, Any]:
        q1, pb = fluid.solve_nodes(q, nodes, nodes, wb, DT, PARAMS)
        return q1, (q1, pb)

    return jax.lax.scan(body, q0, w_b)[1]


def test_fixed_mesh_fluid_energy_identity():
    """Fixed-mesh energy identity of the central midpoint acoustics scheme (section 3.4).

    With the mesh frozen (``w = 0``) at ``linear_nodes(L_0 + d(0))`` and the piston-face velocity ``w_b`` set to
    the first-mode piston velocity at ``t^{n+1/2}``, ``E_f^{n+1} - E_f^n + dt p_b^{n+1/2} w_b = 0`` per step
    (``H A`` symmetric, telescoping central fluxes): ``assert_roundoff`` with scale ``E_f^n + E_f^{n+1} + dt |p_b
    w_b|`` and ``n_ops = 12 n``, over one period.
    """
    fluid = _piston_model().fluid
    assert isinstance(fluid, ALEAcoustics1D)
    nodes = linear_nodes(jnp.asarray(L0 * (1.0 + EPS), dtype=jnp.float64), N_CELLS)
    t_mid = (jnp.arange(N_STEPS, dtype=jnp.float64) + 0.5) * DT
    x = jnp.zeros((1,), jnp.float64)
    w_b = jax.vmap(lambda s: piston_mode(s, x, omega=OMEGA, amplitude=_amplitude(), rho=RHO, c=C, length=L0)[3])(t_mid)
    q0 = _piston_state().fluid
    qs, pbs = _frozen_run(fluid, q0, nodes, w_b)
    q = np.concatenate([np.asarray(q0)[None], np.asarray(qs)])
    nd, pb, wb = np.asarray(nodes), np.asarray(pbs), np.asarray(w_b)
    worst = 0.0
    for n in range(N_STEPS):
        e0, e1 = _fluid_energy(q[n], nd), _fluid_energy(q[n + 1], nd)
        flux = DT * float(pb[n] * wb[n])
        scale = e0 + e1 + abs(flux)
        worst = max(worst, abs(e1 - e0 + flux) / scale)
        assert_roundoff(e1 - e0 + flux, scale=scale, n_ops=12 * N_CELLS, dtype=DTYPE, label=f"fsi.fluid_energy[{n}]")
    ratio = float(np.max(np.abs(DT * pb * wb))) / _fluid_energy(q[0], nd)
    print(f"fixed mesh: max relative energy defect {worst:.3e}, max |dt p_b w_b| / E_f {ratio:.3e}")

"""Strongly coupled partitioned implicit-midpoint stepping and the final FSI model (Phase 7F, section 3.3).

Discretization: one Dirichlet-Neumann step from ``t^n`` to ``t^{n+1}``. With ``x^n`` the interface displacement
of the structure state, the interface map is ``F(x) = S(L(x))``: the fluid partition moves the interface from
``x^n`` to the iterate ``x`` and returns the midpoint load ``L^{n+1/2}``; the structure partition takes that load
and returns the new structure state, whose interface displacement is ``F(x)``. The fixed point ``x* = F(x*)`` is
solved by ``cfdlab.fsi.coupling.solve_interface`` from the structure predictor ``x^n + dt v^n``; one more fluid and
structure solve at ``x*`` gives ``s^{n+1}`` and the per-step ``StepRecord`` (so the kinematic defect is
``||F(x*) - x*||_2``, bounded by the coupling exit bound ``atol + rtol ||x*||_2``). Every partition of this phase
is an implicit midpoint discretization, so the coupled step is the implicit midpoint rule of the monolithic
system up to the coupling tolerance.

Design order: 2 in time (implicit midpoint of each partition, the interface solved to tolerance); the spatial
order is that of the partitions.

AD modes: forward mode (``jax.jvp``) and reverse mode by implicit differentiation of the interface fixed point
(``optimistix.ImplicitAdjoint`` inside ``solve_interface``, one linear solve with ``(I - F_x)^T``), declared as
``{"jvp", "vjp_implicit"}`` on the registry row; the coupling loop is never unrolled. The partitions, the
partition states and the parameters reach ``F`` only through its ``params`` argument, so derivatives with respect
to all of them flow through the implicit adjoint. Steps of ``run_partitioned`` and ``cfdlab.time.integrate``
compose by the chain rule.

Invariants: the stepper state is ``None``; a converged step has ``kinematic_defect <= atol + rtol ||x*||_2``;
``StepRecord.work_structure = L^{n+1/2} . (x^{n+1} - x^n)`` from the structure side and ``work_fluid`` from the
fluid side, which agree to the coupling tolerance (P7F-C02); dtypes are kept (float32 stays float32). The model has
no semi-discrete form: ``explicit_rhs`` and ``implicit_rhs`` raise ``TypeError``; ``max_stable_dt`` is ``+inf``
(implicit midpoint, accuracy sets ``dt``); ``conserved_totals`` is empty. The only CATALOG check claimed by the
registry row is ``dt_independence``.

Limitations: one coupling solve per step with a fresh accelerator state (no reuse of IQN-ILS columns across steps,
``# PHASE2:``); a step whose coupling solve does not converge is not flagged in the state (read
``CouplingSolution.converged`` from ``step_with_coupling`` or ``run_partitioned``); the partitions are not checked
for a consistent interface layout. The registry row is the piston (``ALEAcoustics1D`` plus
``SpringMountedRigidBody``); every other partition pair is driven with ``run_partitioned``.

References
----------
- Degroote, J., Bathe, K.-J. and Vierendeels, J. (2009). Performance of a new partitioned procedure versus a
  monolithic procedure in fluid-structure interaction. Comput. Struct. 87. doi:10.1016/j.compstruc.2008.11.013
- Piperno, S., Farhat, C. and Larrouturou, B. (1995). Partitioned procedures for the transient solution of coupled
  aeroelastic problems Part I. Comput. Methods Appl. Mech. Engrg. 124. doi:10.1016/0045-7825(95)92707-9
- Farhat, C., Geuzaine, P. and Grandmont, C. (2001). The discrete geometric conservation law and the nonlinear
  stability of ALE schemes for the solution of flow problems on moving grids. J. Comput. Phys. 174.
  doi:10.1006/jcph.2001.6932
"""

import math
from typing import Any, ClassVar, NoReturn

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import (
    AbstractLinearSolver,
    AbstractModel,
    AbstractTimeStepper,
    Case,
    Params,
    PyTree,
    SolverEntry,
    SolverMetadata,
)
from cfdlab.fsi.ale1d import ALEAcoustics1D, linear_nodes
from cfdlab.fsi.base import (
    AbstractFluidPartition,
    AbstractStructurePartition,
    CouplingSolution,
    FSIState,
    InterfaceVector,
)
from cfdlab.fsi.closed_forms import piston_frequencies, piston_mode
from cfdlab.fsi.coupling import (
    COUPLING_ATOL,
    COUPLING_MAX_ITER,
    COUPLING_RTOL,
    IQNILS,
    AbstractCouplingAccelerator,
    solve_interface,
)
from cfdlab.fsi.rigid import SpringMountedRigidBody
from cfdlab.linalg.dense import DenseLU

__all__ = ["FSI_ROWS", "PartitionedFSIModel", "PartitionedMidpoint", "StepRecord", "run_partitioned"]

_METADATA = SolverMetadata(
    key="fsi1d.acoustics.ale.piston.iqnils",
    family="fsi",
    equations="acoustics1d_piston",
    ad_modes=frozenset({"jvp", "vjp_implicit"}),
    space_order=2,
    time_order=2,
    invariants=frozenset({"dt_independence"}),
    dtypes_verified=frozenset({"float64"}),
    references=(
        "10.1016/j.compstruc.2008.11.013",
        "10.1016/0045-7825(95)92707-9",
        "10.1006/jcph.2001.6932",
    ),
)


class StepRecord(eqx.Module):
    """Final. Per-step interface diagnostics of a coupled step (section 8, P7F-C01 and C02).

    Parameters
    ----------
    kinematic_defect : Array of shape ()
        ``||x* - x^{n+1}||_2``: the interface position used by the fluid against the one produced by the
        structure (``||F(x*) - x*||_2``).
    work_fluid : Array of shape ()
        ``fluid.interface_work`` over the step (fluid side).
    work_structure : Array of shape ()
        ``L^{n+1/2} . (x^{n+1} - x^n)`` (structure side).
    energy_change : Array of shape ()
        ``structure.energy(ss^{n+1}) - structure.energy(ss^n)``.
    """

    kinematic_defect: Scalar
    work_fluid: Scalar
    work_structure: Scalar
    energy_change: Scalar


class PartitionedFSIModel(AbstractModel[FSIState]):
    """Final. A fluid and a structure partition coupled at an interface, advanced by ``PartitionedMidpoint``.

    The state is ``FSIState(fluid, structure)``. The registry row (``metadata``) is the piston,
    ``fsi1d.acoustics.ale.piston.iqnils`` (section 4); the class is generic over the injected partitions.

    Parameters
    ----------
    fluid : AbstractFluidPartition
        Dirichlet partition (interface motion in, interface load out).
    structure : AbstractStructurePartition
        Neumann partition (interface load in, interface displacement out).
    """

    metadata: ClassVar[SolverMetadata] = _METADATA
    fluid: AbstractFluidPartition
    structure: AbstractStructurePartition

    def explicit_rhs(self, s: FSIState, t: ScalarLike, params: Params) -> NoReturn:
        """Raise: a partitioned model has no semi-discrete form.

        Parameters
        ----------
        s : FSIState
            Coupled state.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Raises
        ------
        TypeError
            Always (``"partitioned model: advance with PartitionedMidpoint"``).
        """
        raise TypeError("partitioned model: advance with PartitionedMidpoint")

    def implicit_rhs(self, s: FSIState, t: ScalarLike, params: Params) -> NoReturn:
        """Raise: a partitioned model has no semi-discrete form.

        Parameters
        ----------
        s : FSIState
            Coupled state.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Raises
        ------
        TypeError
            Always (``"partitioned model: advance with PartitionedMidpoint"``).
        """
        raise TypeError("partitioned model: advance with PartitionedMidpoint")

    def max_stable_dt(self, s: FSIState, params: Params) -> Scalar:
        """Return ``+inf``: every partition is implicit midpoint, so accuracy, not stability, sets ``dt``.

        Parameters
        ----------
        s : FSIState
            Coupled state (sets the dtype).
        params : PyTree
            Physical parameters (unused).

        Returns
        -------
        Scalar
            ``+inf`` in the state dtype.
        """
        return jnp.asarray(jnp.inf, dtype=_dtype(s))

    def conserved_totals(self, s: FSIState) -> Float[Array, " n_cons"]:
        """Return no conserved totals (the moving interface exchanges mass, momentum and energy).

        Parameters
        ----------
        s : FSIState
            Coupled state (sets the dtype).

        Returns
        -------
        Array of shape (0,)
            Empty.
        """
        return jnp.zeros((0,), dtype=_dtype(s))

    def ops_per_step(self) -> int:
        """Return the operation-count bound of one coupled step, the ``n_ops`` of round-off bounds.

        Returns
        -------
        int
            ``(fluid.ops_per_solve() + structure.ops_per_solve()) COUPLING_MAX_ITER`` (upper bound, section 3.3).
        """
        return (self.fluid.ops_per_solve() + self.structure.ops_per_solve()) * COUPLING_MAX_ITER


def _dtype(s: PyTree) -> Any:
    return jnp.result_type(*jax.tree.leaves(s))


def _interface_map(x1: InterfaceVector, args: PyTree) -> InterfaceVector:
    """``F(x1) = S(L(x1))``: fluid solve with the interface moving ``x^n -> x1``, then structure solve."""
    model, fs, ss, dt, params = args
    xn = model.structure.interface_displacement(ss)
    _, load = model.fluid.solve(fs, xn, x1, dt, params)
    return model.structure.interface_displacement(model.structure.solve(ss, load, dt, params))


class PartitionedMidpoint(AbstractTimeStepper[FSIState, None]):
    """Final. Strongly coupled Dirichlet-Neumann implicit midpoint step of a ``PartitionedFSIModel``.

    Parameters
    ----------
    accelerator : AbstractCouplingAccelerator
        Interface fixed-point update rule (``ConstantRelaxation``, ``Aitken``, ``IQNILS``).
    adjoint_solver : lineax.AbstractLinearSolver or cfdlab AbstractLinearSolver
        Solver of the implicit-differentiation system ``(I - F_x)^T lambda = g`` (amendment 1).
    rtol : float
        Relative coupling tolerance, ``>= 0`` (static).
    atol : float
        Absolute coupling tolerance, ``> 0`` (static), in interface units (``COUPLING_ATOL`` times the scale).
    max_iter : int
        Coupling iteration budget, ``>= 1`` (static).

    Raises
    ------
    ValueError
        If ``rtol < 0``, ``atol <= 0`` or ``max_iter < 1``.

    Notes
    -----
    With ``x^n = structure.interface_displacement(ss)`` and ``F(x) = S(L(x))``, the step solves ``x* = F(x*)`` from
    ``structure.predict(ss, dt)`` and returns ``fs^{n+1}, L^{n+1/2} = fluid.solve(fs, x^n, x*, dt)``,
    ``ss^{n+1} = structure.solve(ss, L^{n+1/2}, dt)``. The exit test is ``||F(x) - x||_2 <= atol + rtol ||x||_2``.
    """

    order: ClassVar[int] = 2
    accelerator: AbstractCouplingAccelerator
    adjoint_solver: lx.AbstractLinearSolver | AbstractLinearSolver
    rtol: float = eqx.field(static=True, converter=float)
    atol: float = eqx.field(static=True, converter=float)
    max_iter: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Raise ValueError on out-of-range configuration."""
        if not self.rtol >= 0.0:
            raise ValueError(f"PartitionedMidpoint.rtol must be >= 0, got {self.rtol}")
        if not self.atol > 0.0:
            raise ValueError(f"PartitionedMidpoint.atol must be > 0, got {self.atol}")
        if self.max_iter < 1:
            raise ValueError(f"PartitionedMidpoint.max_iter must be >= 1, got {self.max_iter}")

    def init(self, model: AbstractModel[FSIState], s: FSIState, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return the stepper state: none (a one-step method).

        Parameters
        ----------
        model : PartitionedFSIModel
            Model being integrated.
        s : FSIState
            Initial state.
        t0 : Scalar
            Initial time.
        dt : Scalar
            Time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        None
            No stepper state.
        """
        return None

    def step(
        self, model: AbstractModel[FSIState], s: FSIState, ss: None, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[FSIState, None]:
        """Advance one coupled step from ``t`` to ``t + dt`` (the ``AbstractTimeStepper`` argument order).

        Parameters
        ----------
        model : PartitionedFSIModel
            Model being integrated.
        s : FSIState
            State at ``t``.
        ss : None
            Stepper state (none).
        t : Scalar
            Current time.
        dt : Scalar
            Time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (FSIState, None)
            State at ``t + dt`` and the (empty) stepper state.

        Raises
        ------
        TypeError
            If ``model`` is not a ``PartitionedFSIModel``.
        """
        s1, _, _ = self.step_with_coupling(model, s, t, dt, params)
        return s1, None

    def step_with_coupling(
        self, model: AbstractModel[FSIState], s: FSIState, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[FSIState, CouplingSolution, StepRecord]:
        """Advance one coupled step and return the coupling solution and the interface diagnostics.

        Parameters
        ----------
        model : PartitionedFSIModel
            Model being integrated.
        s : FSIState
            State at ``t``.
        t : Scalar
            Current time (the partitions are autonomous; unused).
        dt : Scalar
            Time step.
        params : PyTree
            Physical parameters, passed to both partitions.

        Returns
        -------
        tuple of (FSIState, CouplingSolution, StepRecord)
            State at ``t + dt``, the interface solve and the step record.

        Raises
        ------
        TypeError
            If ``model`` is not a ``PartitionedFSIModel``.
        """
        if not isinstance(model, PartitionedFSIModel):
            raise TypeError(f"PartitionedMidpoint advances a PartitionedFSIModel, got {type(model).__name__}")
        return _coupled_step(self, model, s, dt, params)


@eqx.filter_jit
def _coupled_step(
    stepper: PartitionedMidpoint, model: PartitionedFSIModel, s: FSIState, dt: ScalarLike, params: Params
) -> tuple[FSIState, CouplingSolution, StepRecord]:
    """One coupled step (the jit boundary of ``step_with_coupling``, as for the partitions' solves)."""
    fluid, structure = model.fluid, model.structure
    xn = structure.interface_displacement(s.structure)
    dt = jnp.asarray(dt, dtype=xn.dtype)
    args = (model, s.fluid, s.structure, dt, params)
    sol = solve_interface(
        _interface_map,
        structure.predict(s.structure, dt),
        args,
        stepper.accelerator,
        rtol=stepper.rtol,
        atol=stepper.atol,
        max_iter=stepper.max_iter,
        adjoint_solver=stepper.adjoint_solver,
    )
    fs1, load = fluid.solve(s.fluid, xn, sol.x, dt, params)
    ss1 = structure.solve(s.structure, load, dt, params)
    x1 = structure.interface_displacement(ss1)
    record = StepRecord(
        kinematic_defect=jnp.linalg.norm(sol.x - x1),
        work_fluid=fluid.interface_work(s.fluid, fs1, xn, sol.x, dt, params),
        work_structure=jnp.vdot(load, x1 - xn),
        energy_change=structure.energy(ss1, params) - structure.energy(s.structure, params),
    )
    return FSIState(fluid=fs1, structure=ss1), sol, record


@eqx.filter_jit
def _run(
    model: PartitionedFSIModel, stepper: PartitionedMidpoint, s0: FSIState, dt: float, n_steps: int, params: Params
) -> tuple[FSIState, StepRecord, CouplingSolution]:
    def body(s: FSIState, k: Array) -> tuple[FSIState, tuple[StepRecord, CouplingSolution]]:
        s1, sol, rec = stepper.step_with_coupling(model, s, k * dt, dt, params)
        return s1, (rec, sol)

    final, (records, solutions) = jax.lax.scan(body, s0, jnp.arange(n_steps))
    return final, records, solutions


def run_partitioned(
    model: PartitionedFSIModel, stepper: PartitionedMidpoint, s0: FSIState, dt: float, n_steps: int, params: Params
) -> tuple[FSIState, StepRecord, CouplingSolution]:
    """Advance ``n_steps`` coupled steps (one ``lax.scan``) and return the stacked diagnostics.

    Parameters
    ----------
    model : PartitionedFSIModel
        Coupled model.
    stepper : PartitionedMidpoint
        Coupled step.
    s0 : FSIState
        Initial state at ``t = 0``.
    dt : float
        Time step (static).
    n_steps : int
        Number of steps, ``>= 1`` (static).
    params : PyTree
        Physical parameters.

    Returns
    -------
    tuple of (FSIState, StepRecord, CouplingSolution)
        Final state; the records and coupling solutions of every step, each leaf stacked along a leading axis of
        length ``n_steps``.

    Raises
    ------
    ValueError
        If ``n_steps < 1``.

    Notes
    -----
    Step ``k`` runs from ``t_k = k dt``; the result equals ``n_steps`` calls of
    ``PartitionedMidpoint.step_with_coupling`` and the final state equals ``cfdlab.time.integrate`` with the same
    stepper.
    """
    n_steps = int(n_steps)
    if n_steps < 1:
        raise ValueError(f"run_partitioned: n_steps must be >= 1, got {n_steps}")
    return _run(model, stepper, s0, float(dt), n_steps, params)


# ---------------------------------------------------------------------------------------------------------------
# registry row (section 4): the piston


_PISTON = {"length0": 1.0, "rho": 1.0, "c": 1.0, "mass": 1.0, "stiffness": 10.0}
_EPS = 1e-6  # piston amplitude relative to L_0 (section 4 smoke case)


def _make_piston(n_cells: int = 16, linear_solver: lx.AbstractLinearSolver | None = None) -> PartitionedFSIModel:
    """Piston model of section 3.12: ``rho = c = L_0 = m = 1``, ``k = 10``, no damping, ``n_cells`` ALE cells."""
    p = _PISTON
    fluid = ALEAcoustics1D(
        n_cells=n_cells,
        length0=p["length0"],
        rho=p["rho"],
        c=p["c"],
        linear_solver=lx.LU() if linear_solver is None else linear_solver,
    )
    structure = SpringMountedRigidBody(mass=p["mass"], stiffness=p["stiffness"], damping=0.0, ndim=1)
    return PartitionedFSIModel(fluid=fluid, structure=structure)


def _piston_state(n_cells: int) -> FSIState:
    """First piston mode at ``t = 0`` with ``d = eps L_0``, sampled at the cell centres of ``linear_nodes``."""
    p = _PISTON
    omega = float(piston_frequencies(p["mass"], p["stiffness"], p["rho"], p["c"], p["length0"], 1)[0])
    amplitude = -_EPS * p["length0"] * p["rho"] * p["c"] * omega / math.sin(omega * p["length0"] / p["c"])
    nodes = linear_nodes(jnp.asarray(p["length0"] * (1.0 + _EPS), dtype=jnp.float64), n_cells)
    centres = 0.5 * (nodes[1:] + nodes[:-1])
    pr, u, d, v = piston_mode(
        0.0, centres, omega=omega, amplitude=amplitude, rho=p["rho"], c=p["c"], length=p["length0"]
    )
    return FSIState(fluid=jnp.stack([pr, u], axis=1), structure=(d[None], v[None]))


def _piston_objective(s: FSIState) -> Scalar:
    """Objective ``sum(q^2) + |X|^2 + |V|^2`` of a coupled piston state (used by AD tests)."""
    x, v = s.structure
    return jnp.sum(s.fluid**2) + jnp.vdot(x, x) + jnp.vdot(v, v)


def _smoke_case() -> Case:
    """Section 4 as reduced by amendment 7: ``n = 8``, ``eps = 1e-6``, ``dt = 0.5 h / c``, 4 steps, ``IQNILS(0.5, 4)``.

    The reduction keeps ``T = 0.25`` and the acoustic CFL ``c dt / h = 0.5``; the adjoint solver is dense LU.
    """
    n_cells = 8
    model = _make_piston(n_cells)
    stepper = PartitionedMidpoint(
        accelerator=IQNILS(omega0=0.5, history=4),
        adjoint_solver=DenseLU(throw=False),
        rtol=COUPLING_RTOL,
        atol=COUPLING_ATOL * _EPS * _PISTON["length0"],
        max_iter=COUPLING_MAX_ITER,
    )
    dt = 0.5 * (_PISTON["length0"] / n_cells) / _PISTON["c"]
    return Case(model, stepper, _piston_state(n_cells), None, dt, 4, _piston_objective)


FSI_ROWS: tuple[SolverEntry, ...] = (
    SolverEntry(metadata=PartitionedFSIModel.metadata, factory=_make_piston, smoke_case=_smoke_case),
)
"""Registry rows of Phase 7F: ``fsi1d.acoustics.ale.piston.iqnils`` (section 4)."""

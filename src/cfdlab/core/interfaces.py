# why: third-party typing gap, see docs/decisions/tooling.md
# pyright: reportMissingTypeStubs=false
"""Abstract interfaces for cfdlab.

Rule: every class is either abstract (has abstract methods/attributes) or final (never
subclassed). Concrete methods are never overridden. Share code by composition.

The rule is enforced by ``tests/unit/core/test_class_hierarchy.py``; Equinox 0.13.8
accepts ``strict=True`` only as a legacy no-op (see docs/decisions/deps.md).
"""

import abc
import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeAlias, TypeVar

import equinox as eqx
import lineax as lx
from equinox import AbstractVar
from jaxtyping import Array, Bool, Float, Int, Scalar, ScalarLike

# No `from __future__ import annotations` in this module: Equinox detects AbstractVar and
# AbstractClassVar from evaluated annotations only, and silently turns the stringified
# forms into ordinary dataclass fields (measured in Phase 0; docs/decisions/interfaces.md).
if TYPE_CHECKING:
    # pyright cannot see through eqx.AbstractClassVar (pyright#4965); Equinox documents this
    # import pattern. jaxtyping.PyTree is deliberately opaque to static checkers.
    from typing import ClassVar as AbstractClassVar

    PyTree: TypeAlias = Any
else:
    from equinox import AbstractClassVar
    from jaxtyping import PyTree

Location = Literal["cell", "node", "face0", "face1", "face2", "particle", "dof"]
ADMode = Literal["none", "jvp", "vjp_unrolled", "vjp_checkpointed", "vjp_implicit"]
Env = Literal["cpu", "gpu", "openfoam"]
State = TypeVar("State")
SState = TypeVar("SState")
Params = PyTree

__all__ = [
    "ADMode",
    "AbstractBoundaryCondition",
    "AbstractDomain",
    "AbstractEnergyBudget",
    "AbstractGalilean",
    "AbstractGrid",
    "AbstractLinearSolver",
    "AbstractMesh",
    "AbstractModel",
    "AbstractNonlinearSolver",
    "AbstractObservable",
    "AbstractOperator",
    "AbstractParticles",
    "AbstractTimeStepper",
    "Case",
    "EnergyBudget",
    "Env",
    "Field",
    "LinearSolution",
    "Location",
    "ParameterSpec",
    "Params",
    "PyTree",
    "SState",
    "SnapshotRecorder",
    "SolverEntry",
    "SolverMetadata",
    "State",
]


@dataclasses.dataclass(frozen=True, slots=True)
class SolverMetadata:
    """Final. Static description of a registered solver.

    Parameters
    ----------
    key : str
        Unique registry key, e.g. ``"fv1d.euler.hllc.weno5.ssprk3"``.
    family : str
        Method family: fd, fv, fem, dg, spectral, sem, lbm, sph, vortex, dem, ...
    equations : str
        Governing equations, e.g. ``"euler1d"``, ``"ins2d"``, ``"boussinesq2d"``.
    ad_modes : frozenset of ADMode
        Differentiation modes the solver supports; tests exercise exactly these and
        assert that the others raise.
    space_order, time_order : int or None
        Design orders of accuracy; ``None`` for spectral or not applicable.
    invariants : frozenset of str
        Names from ``cfdlab.testing.invariants.CATALOG``.
    dtypes_verified : frozenset of str
        Dtypes the verification tier covers, e.g. ``{"float64"}``.
    references : tuple of str
        DOIs of the algorithm sources.
    gpl_oracles : tuple of str, optional
        External GPL codes used only as subprocess oracles, never as code sources.
    """

    key: str  # unique, e.g. "fv1d.euler.hllc.weno5.ssprk3"
    family: str  # fd, fv, fem, dg, spectral, sem, lbm, sph, vortex, dem, ...
    equations: str  # e.g. "euler1d", "ins2d", "boussinesq2d"
    ad_modes: frozenset[ADMode]
    space_order: int | None  # design order; None for spectral or not applicable
    time_order: int | None
    invariants: frozenset[str]  # names from cfdlab.testing.invariants.CATALOG
    dtypes_verified: frozenset[str]  # e.g. {"float64"} or {"float64", "float32"}
    references: tuple[str, ...]  # DOIs of algorithm sources
    gpl_oracles: tuple[str, ...] = ()  # external GPL codes used only as subprocess oracles


@dataclasses.dataclass(frozen=True, slots=True)
class SolverEntry:
    """Final. One registry row: metadata, a model factory and a CPU smoke case.

    Parameters
    ----------
    metadata : SolverMetadata
        Static solver description.
    factory : callable
        Builds the model from keyword configuration.
    smoke_case : callable
        Returns a small CPU float64 ``Case`` that runs in under 10 s.
    refine : callable or None, optional
        ``refine(k)`` returns level ``k`` of a refinement family: grid spacing ``h_0 / 2^k``, the same
        physical problem and final time, and a time step stable under the check's boost. ``None``
        (default) when the row claims no check that needs several resolutions.
    """

    metadata: SolverMetadata
    factory: Callable[..., "AbstractModel[Any]"]
    smoke_case: Callable[[], "Case"]  # small, CPU, float64, < 10 s
    refine: Callable[[int], "Case"] | None = None  # trailing, defaulted; refine(k) = level k of a family


class AbstractDomain(eqx.Module):
    """A discretized region: grid, mesh or particle set."""

    ndim: AbstractVar[int]

    @abc.abstractmethod
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return the coordinates of the points at a staggering location.

        Parameters
        ----------
        location : Location
            Where the points live (cell centers, nodes, faces, particles or dofs).

        Returns
        -------
        Array of shape ``(*pts, ndim)``
            Point coordinates.
        """

    @abc.abstractmethod
    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Cell volumes, face areas, node weights or particle volumes.

        Parameters
        ----------
        location : Location
            Where the measure is attached.

        Returns
        -------
        Array of shape ``(*pts,)``
            Non-negative measures that sum to the domain volume for ``"cell"``.
        """


class AbstractGrid(AbstractDomain):
    """Structured logically rectangular grid with a fixed halo width."""

    shape: AbstractVar[tuple[int, ...]]
    halo: AbstractVar[int]


class AbstractMesh(AbstractDomain):
    """Unstructured mesh with static connectivity."""

    nodes: AbstractVar[Float[Array, "n_nodes ndim"]]
    cells: AbstractVar[Int[Array, "n_cells n_vert"]]


class AbstractParticles(AbstractDomain):
    """Fixed-capacity particle set; inactive slots are masked out."""

    positions: AbstractVar[Float[Array, "cap ndim"]]
    active: AbstractVar[Bool[Array, " cap"]]


class Field(eqx.Module):
    """Final. Data plus the domain and staggering location it lives on.

    Parameters
    ----------
    data : Array of shape ``(*pts, ncomp)``
        Field values, one row per point.
    domain : AbstractDomain
        The domain the points belong to.
    location : Location
        Staggering location of the points (static).
    names : tuple of str
        Component names, one per trailing axis entry (static).
    """

    data: Float[Array, "*pts ncomp"]
    domain: AbstractDomain
    location: Location = eqx.field(static=True)
    names: tuple[str, ...] = eqx.field(static=True)


class AbstractBoundaryCondition(eqx.Module):
    """Boundary condition; the family is declared by `kind`.

    Ghost-cell families implement pad (residual raises NotImplementedError by design);
    weak families implement residual (pad raises).
    """

    kind: AbstractClassVar[Literal["ghost", "weak", "particle"]]

    @abc.abstractmethod
    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]:
        """Return the field data extended by ghost layers.

        Parameters
        ----------
        f : Field
            Interior field.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        Array
            Padded data, halo width set by the grid.
        """

    @abc.abstractmethod
    def residual(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, " ndof"]:
        """Return the weak-form boundary residual.

        Parameters
        ----------
        f : Field
            Field on the boundary dofs.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        Array of shape (ndof,)
            Boundary residual contribution.
        """


class AbstractOperator(eqx.Module):
    """A spatial operator acting on fields, with a declared order and stencil width.

    ``order`` and ``stencil_width`` are declared design order and explicit stencil width. Implement
    each as a static field of type ``int | None`` (with ``init=False`` and a default when the
    order is fixed by the class). They are instance attributes, not class variables, because the
    order of an operator that wraps an injected stencil is a property of that stencil.
    """

    order: AbstractVar[int | None]
    stencil_width: AbstractVar[int | None]

    @abc.abstractmethod
    def __call__(self, u: Field, t: ScalarLike, params: Params) -> Field:
        """Apply the operator.

        Parameters
        ----------
        u : Field
            Input field.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        Field
            Operator output.
        """

    def linearize(self, u: Field, t: ScalarLike, params: Params) -> lx.AbstractLinearOperator:
        """Return the Jacobian of the operator at ``u`` as a matrix-free linear operator.

        Parameters
        ----------
        u : Field
            Linearization point.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        lineax.AbstractLinearOperator
            ``lineax.JacobianLinearOperator`` of ``v -> self(v, t, params)`` at ``u``.
        """

        def fn(v: Field, a: Params) -> Field:
            return self(v, t, a)

        return lx.JacobianLinearOperator(fn, u, params)


class AbstractModel(eqx.Module, Generic[State]):
    """Semi-discrete model ``ds/dt = explicit_rhs(s) + implicit_rhs(s)``."""

    metadata: AbstractClassVar[SolverMetadata]

    @abc.abstractmethod
    def explicit_rhs(self, s: State, t: ScalarLike, params: Params) -> State:
        """Non-stiff right-hand side, advanced explicitly.

        Parameters
        ----------
        s : State
            Model state.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        State
            Tendency with the same structure as ``s``.
        """

    @abc.abstractmethod
    def implicit_rhs(self, s: State, t: ScalarLike, params: Params) -> State:
        """Stiff part for IMEX/implicit steppers; return zeros-like for fully explicit models.

        Parameters
        ----------
        s : State
            Model state.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        State
            Tendency with the same structure as ``s``.
        """

    @abc.abstractmethod
    def max_stable_dt(self, s: State, params: Params) -> Scalar:
        """Largest stable explicit time step at state ``s`` (CFL and diffusion limits).

        Parameters
        ----------
        s : State
            Model state.
        params : PyTree
            Physical parameters.

        Returns
        -------
        Scalar
            Time-step bound.
        """

    @abc.abstractmethod
    def conserved_totals(self, s: State) -> Float[Array, " n_cons"]:
        """Domain integrals of the conserved quantities.

        Parameters
        ----------
        s : State
            Model state.

        Returns
        -------
        Array of shape (n_cons,)
            One total per conserved quantity (empty if none).
        """

    @abc.abstractmethod
    def ops_per_step(self) -> int:
        """Order-of-magnitude flop count per step, used for round-off tolerance bounds.

        Returns
        -------
        int
            Approximate floating-point operations per time step.
        """


class EnergyBudget(eqx.Module):
    """Final. Signed contributions to the kinetic-energy rate ``dE/dt`` at one state.

    Parameters
    ----------
    terms : dict of str to Scalar
        Signed contributions to ``dE/dt``; the names are documented by the model.
    scale : Scalar
        Summed term magnitudes of ``<dE/ds, F>``, the round-off scale of the identity.
    """

    terms: dict[str, Scalar]
    scale: Scalar


class AbstractEnergyBudget(eqx.Module):
    """Mixin for models with a kinetic energy and a term-by-term energy budget."""

    @abc.abstractmethod
    def kinetic_energy(self, s: PyTree) -> Scalar:
        """Return the discrete kinetic energy of a state.

        Parameters
        ----------
        s : PyTree
            Model state.

        Returns
        -------
        Scalar
            Kinetic energy ``E(s)``.
        """

    @abc.abstractmethod
    def energy_budget(self, s: PyTree, t: ScalarLike, params: Params) -> EnergyBudget:
        """Return the signed contributions to ``dE/dt = <dE/ds, explicit_rhs(s)>``.

        Parameters
        ----------
        s : PyTree
            Model state.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        EnergyBudget
            Named terms and their round-off scale.
        """


class AbstractGalilean(eqx.Module):
    """Mixin for models that can be observed from a uniformly translating frame."""

    @abc.abstractmethod
    def boost(self, s: PyTree, velocity: tuple[float, ...]) -> PyTree:
        """Return the state seen from a frame moving with ``-velocity`` (uniform velocity added).

        Parameters
        ----------
        s : PyTree
            Model state.
        velocity : tuple of float
            Boost velocity, one component per axis.

        Returns
        -------
        PyTree
            Boosted state.
        """

    @abc.abstractmethod
    def galilean_lengths(self) -> tuple[float | None, ...]:
        """Return the period of each axis, ``None`` where the axis is not periodic.

        Returns
        -------
        tuple of float or None
            One entry per axis.
        """


class LinearSolution(eqx.Module):
    """Final. Result of a linear solve.

    Parameters
    ----------
    value : PyTree
        Solution.
    num_steps : Array of shape ()
        Iterations taken.
    residual_norm : Array of shape ()
        Final residual norm.
    converged : Array of shape ()
        Whether the requested tolerance was met.
    """

    value: PyTree
    num_steps: Int[Array, ""]
    residual_norm: Float[Array, ""]
    converged: Bool[Array, ""]


class AbstractLinearSolver(eqx.Module):
    """Differentiable only via lineax.linear_solve or jax.lax.custom_linear_solve."""

    @abc.abstractmethod
    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution:
        """Solve ``op x = b``.

        Parameters
        ----------
        op : lineax.AbstractLinearOperator
            Matrix-free operator.
        b : PyTree
            Right-hand side.
        x0 : PyTree, optional
            Initial guess.

        Returns
        -------
        LinearSolution
            Solution and convergence statistics.
        """


class AbstractNonlinearSolver(eqx.Module):
    """Newton, JFNK, fixed point. Built on optimistix with ImplicitAdjoint."""

    @abc.abstractmethod
    def root(self, fn: Callable[[PyTree, Params], PyTree], y0: PyTree, params: Params) -> PyTree:
        """Find ``y`` with ``fn(y, params) = 0``.

        Parameters
        ----------
        fn : callable
            Residual function.
        y0 : PyTree
            Initial guess.
        params : PyTree
            Parameters; gradients with respect to them use implicit differentiation.

        Returns
        -------
        PyTree
            Root with the structure of ``y0``.
        """


class AbstractTimeStepper(eqx.Module, Generic[State, SState]):
    """One-step or multistep time integrator with an explicit stepper state."""

    order: AbstractClassVar[int]

    @abc.abstractmethod
    def init(self, model: AbstractModel[State], s: State, t0: ScalarLike, dt: ScalarLike, params: Params) -> SState:
        """Build the stepper state (history, stage buffers) before the first step.

        Parameters
        ----------
        model : AbstractModel
            Model being integrated.
        s : State
            Initial state.
        t0 : Scalar
            Initial time.
        dt : Scalar
            Time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        SState
            Initial stepper state.
        """

    @abc.abstractmethod
    def step(
        self, model: AbstractModel[State], s: State, ss: SState, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[State, SState]:
        """Advance one step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            Model being integrated.
        s : State
            State at ``t``.
        ss : SState
            Stepper state at ``t``.
        t : Scalar
            Current time.
        dt : Scalar
            Time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (State, SState)
            State and stepper state at ``t + dt``.
        """


class AbstractObservable(eqx.Module):
    """A named diagnostic of the state with physical units."""

    name: AbstractClassVar[str]
    units: AbstractClassVar[str]

    @abc.abstractmethod
    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, "..."]:
        """Evaluate the observable.

        Parameters
        ----------
        s : PyTree
            Model state.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        Array
            Observable value.
        """


class ParameterSpec(eqx.Module):
    """Final. Bijection between named physical parameters and an unconstrained vector (for UQ and inverse problems).

    Parameters
    ----------
    names : tuple of str
        Parameter names (static).
    transforms : tuple of {"identity", "log", "logit"}
        Per-parameter bijection to the real line (static).
    lower, upper : Array of shape (n,)
        Bounds used by the ``logit`` transform.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    transforms: tuple[Literal["identity", "log", "logit"], ...] = eqx.field(static=True)
    lower: Float[Array, " n"]
    upper: Float[Array, " n"]


class SnapshotRecorder(eqx.Module):
    """Final. Observables recorded every ``every`` steps by ``cfdlab.time.integrate``.

    Parameters
    ----------
    observables : tuple of AbstractObservable
        Diagnostics evaluated at each snapshot.
    every : int
        Steps between snapshots (static).
    """

    observables: tuple[AbstractObservable, ...]
    every: int = eqx.field(static=True)


@dataclasses.dataclass(frozen=True, slots=True)
class Case:
    """Final. A runnable configuration: model, stepper, initial state and objective.

    Parameters
    ----------
    model : AbstractModel
        Semi-discrete model.
    stepper : AbstractTimeStepper
        Time integrator.
    state0 : PyTree
        Initial state.
    params : PyTree
        Physical parameters.
    dt : float
        Time step.
    n_steps : int
        Number of steps.
    objective : callable
        Scalar quantity of interest of the initial state, used by AD tests.
    """

    model: AbstractModel[Any]
    stepper: AbstractTimeStepper[Any, Any]
    state0: PyTree
    params: Params
    dt: float
    n_steps: int
    objective: Callable[[PyTree], Scalar]  # scalar QoI of the initial state, used by AD tests

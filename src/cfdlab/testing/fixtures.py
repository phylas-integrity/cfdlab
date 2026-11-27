# why: third-party typing gap, see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Toy models and steppers that exercise the core interfaces in harness tests.

These are test fixtures, not solvers: they are not in ``cfdlab.registry`` and the class
hierarchy test exempts ``cfdlab.testing`` from the "registered exactly once" rule.

The model is linear decay ``du/dt = -k u`` on a vector state, with exact solution
``u(t) = u0 exp(-k t)``. The stepper is classical RK4 (Kutta 1901; Hairer, Norsett and
Wanner, Solving ODEs I, 2nd ed., Springer 1993, doi:10.1007/978-3-540-78862-1, Table 1.2).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.bc.ghost import GhostBC, Periodic
from cfdlab.core.field import make_field
from cfdlab.core.interfaces import (
    AbstractEnergyBudget,
    AbstractGalilean,
    AbstractModel,
    AbstractObservable,
    AbstractTimeStepper,
    Case,
    EnergyBudget,
    Field,
    Params,
    SolverEntry,
    SolverMetadata,
)
from cfdlab.fd.central import CentralDifference
from cfdlab.fd.derivative import Derivative
from cfdlab.grids.stretched import StretchedGrid

__all__ = [
    "HARNESS_ENTRIES",
    "RK4",
    "CubicDecay",
    "Identity",
    "InconsistentMetricAdvection",
    "LeakyEnergy",
    "LinearDecay",
    "NonUniformSource",
    "RotatingHarmonic",
    "StretchedAdvection",
    "TotalMass",
    "TraceEcho",
    "ViscousBurgers1D",
]

_TOY_META = SolverMetadata(
    key="toy.linear_decay",
    family="toy",
    equations="linear_decay",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=("10.1007/978-3-540-78862-1",),
)

_CUBIC_META = SolverMetadata(
    key="toy.cubic_decay",
    family="toy",
    equations="cubic_decay",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=("10.1007/978-3-540-78862-1",),
)

_IDENTITY_META = SolverMetadata(
    key="toy.identity",
    family="toy",
    equations="du/dt=0",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=None,
    time_order=None,
    invariants=frozenset({"conservation", "steady_state", "translation"}),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)

_STRETCHED_META = SolverMetadata(
    key="toy.stretched_advection",
    family="toy",
    equations="advection2d",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=4,
    time_order=4,
    invariants=frozenset({"free_stream"}),
    dtypes_verified=frozenset({"float64"}),
    references=("10.1007/978-3-540-78862-1", "10.1090/S0025-5718-1988-0935077-0", "10.1016/0021-9991(83)90065-7"),
)

_INCONSISTENT_META = SolverMetadata(
    key="toy.inconsistent_metric_advection",
    family="toy",
    equations="u_t=-d(Ju)/dxi/J",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=2,
    time_order=4,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=("10.2514/3.61273",),
)

_NONUNIFORM_META = SolverMetadata(
    key="toy.nonuniform_source",
    family="toy",
    equations="u_t=(x-mean x)u",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)


def _stretched_grid() -> StretchedGrid:
    """Return the 16 x 12 grid of ``StretchedAdvection``: tanh in x, sinh in y, beta 1.5."""
    return StretchedGrid(
        shape=(16, 12),
        lower=(0.0, 0.0),
        upper=(2.0 * math.pi, 2.0 * math.pi),
        maps=("tanh", "sinh"),
        betas=(1.5, 1.5),
        halo=2,
    )


class LinearDecay(AbstractModel[Float[Array, " n"]]):
    """Final. ``du/dt = -k u`` with ``k = params["k"]`` (a scalar or an array of shape (n,)).

    Parameters
    ----------
    label : str
        A non-array leaf, used to check that checkpointing tolerates non-array model leaves.
    """

    metadata: ClassVar[SolverMetadata] = _TOY_META
    label: str = "decay"

    def explicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return ``-k s``."""
        return -params["k"] * s

    def implicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return zeros (fully explicit model)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Float[Array, " n"], params: Params) -> Scalar:
        """Return the RK4 real-axis stability bound ``2.78 / max k`` (Hairer and Wanner)."""
        return 2.78 / jnp.max(jnp.abs(jnp.asarray(params["k"])))

    def conserved_totals(self, s: Float[Array, " n"]) -> Float[Array, " n_cons"]:
        """Return an empty array: decay conserves nothing."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return 16 (four stages of one multiply and one add per entry, rounded up)."""
        return 16


class CubicDecay(AbstractModel[Float[Array, " n"]]):
    """Final. ``du/dt = -k u^3``: nonlinear, so reverse mode must store residuals.

    Exact solution ``u(t) = u0 / sqrt(1 + 2 k u0^2 t)``.
    """

    metadata: ClassVar[SolverMetadata] = _CUBIC_META

    def explicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return ``-k s^3``."""
        return -params["k"] * s**3

    def implicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return zeros (fully explicit model)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Float[Array, " n"], params: Params) -> Scalar:
        """Return the RK4 real-axis bound ``2.78 / max(3 k u^2)`` for the linearization."""
        return 2.78 / jnp.max(3.0 * jnp.abs(jnp.asarray(params["k"])) * s**2)

    def conserved_totals(self, s: Float[Array, " n"]) -> Float[Array, " n_cons"]:
        """Return an empty array: cubic decay conserves nothing."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return 32 (four stages of a cube, a multiply and an add per entry, rounded up)."""
        return 32


class Identity(AbstractModel[Float[Array, " n"]]):
    """Final. ``du/dt = 0``: every state is steady and the total is conserved exactly."""

    metadata: ClassVar[SolverMetadata] = _IDENTITY_META

    def explicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return zeros."""
        return jnp.zeros_like(s)

    def implicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return zeros."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Float[Array, " n"], params: Params) -> Scalar:
        """Return infinity: no stability limit."""
        return jnp.asarray(jnp.inf, s.dtype)

    def conserved_totals(self, s: Float[Array, " n"]) -> Float[Array, " n_cons"]:
        """Return the sum of the state."""
        return jnp.sum(s, keepdims=True)

    def ops_per_step(self) -> int:
        """Return 16."""
        return 16


class StretchedAdvection(AbstractModel[Float[Array, "16 12 1"]]):
    """Final. 2D linear advection ``u_t + a . grad u = 0`` on a stretched grid (free-stream fixture).

    The state is an array of shape (16, 12, 1) of cell-center values on a ``StretchedGrid`` with a
    tanh map in x and a sinh map in y (``beta = 1.5``). Derivatives use ``Derivative`` with
    ``CentralDifference(4)`` and a periodic ``GhostBC(order=4)``; the wind is ``a = (1.0, 0.5)``.
    A uniform state is an exact steady solution of the continuous problem, and the discrete
    operator preserves it to round-off. Note: the paired-antisymmetric stencil gives
    ``D(const) = 0`` bitwise for any Jacobian, so this fixture checks uniform-state preservation
    only; ``InconsistentMetricAdvection`` is the metric-dependent negative control.
    """

    metadata: ClassVar[SolverMetadata] = _STRETCHED_META
    grid: StretchedGrid = eqx.field(default_factory=_stretched_grid)
    wind: tuple[float, float] = eqx.field(static=True, default=(1.0, 0.5))

    def _field(self, s: Float[Array, "16 12 1"]) -> Field:
        return make_field(s, self.grid, "cell", ("u",))

    def explicit_rhs(self, s: Float[Array, "16 12 1"], t: ScalarLike, params: Params) -> Float[Array, "16 12 1"]:
        """Return ``-(a_0 du/dx + a_1 du/dy)``."""
        bc = GhostBC(rules=((Periodic(), Periodic()), (Periodic(), Periodic())), order=4)
        f = self._field(s)
        out = jnp.zeros_like(s)
        for axis, a in enumerate(self.wind):
            d = Derivative(CentralDifference(order=4, axis=axis), bc)
            out = out - a * d(f, t, params).data
        return out

    def implicit_rhs(self, s: Float[Array, "16 12 1"], t: ScalarLike, params: Params) -> Float[Array, "16 12 1"]:
        """Return zeros (fully explicit model)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Float[Array, "16 12 1"], params: Params) -> Scalar:
        """Return a conservative RK4 bound ``2.0 / sum_d |a_d| / min dx_d`` (CFL below 2.0)."""
        total = jnp.asarray(0.0, s.dtype)
        for axis, a in enumerate(self.wind):
            x = self.grid.map(jnp.arange(self.grid.shape[axis] + 1, dtype=s.dtype) / self.grid.shape[axis], axis)
            total = total + abs(a) / jnp.min(jnp.diff(x))
        return 2.0 / total

    def conserved_totals(self, s: Float[Array, "16 12 1"]) -> Float[Array, " n_cons"]:
        """Return an empty array: no conservation is claimed."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return 64: 4 RK4 stages x (2 axes x (4 + 1 + 1) + 2) = 56, plus 8 for the RK4 combination."""
        return 64


class NonUniformSource(AbstractModel[Float[Array, " n"]]):
    """Final. ``u_t = (x - mean x) u`` with ``x = linspace(0, 1, n)``: violates free stream."""

    metadata: ClassVar[SolverMetadata] = _NONUNIFORM_META

    def explicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return ``(x - mean x) s``."""
        x = jnp.linspace(0.0, 1.0, s.shape[0], dtype=s.dtype)
        return (x - jnp.mean(x)) * s

    def implicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return zeros (fully explicit model)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Float[Array, " n"], params: Params) -> Scalar:
        """Return the RK4 bound ``2.78 / max |x - mean x|``."""
        return jnp.asarray(2.78 / 0.5, s.dtype)

    def conserved_totals(self, s: Float[Array, " n"]) -> Float[Array, " n_cons"]:
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return 16 (as ``LinearDecay``)."""
        return 16


class InconsistentMetricAdvection(AbstractModel[Float[Array, " n"]]):
    """Final. Conservative-form ``u_t = -(1/J) d(J u)/dxi`` with a deliberately inconsistent ``J``.

    Periodic second-order central difference in ``xi`` on ``n`` cells (unit cell width) and
    ``J = 1 + 0.3 sin(2 pi i / n)``. For a uniform state the term equals ``-u D(J) / J``, which is
    nonzero because the discrete metric is not the one that makes ``D(J) = 0`` consistent with the
    mapping: a metric-dependent negative control for ``free_stream`` (not in ``HARNESS_ENTRIES``).
    """

    metadata: ClassVar[SolverMetadata] = _INCONSISTENT_META

    def explicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return ``-D(J s) / J`` with ``D`` the periodic central difference."""
        n = s.shape[0]
        jac = 1.0 + 0.3 * jnp.sin(2.0 * math.pi * jnp.arange(n, dtype=s.dtype) / n)
        flux = jac * s
        return -(jnp.roll(flux, -1) - jnp.roll(flux, 1)) / (2.0 * jac)

    def implicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return zeros (fully explicit model)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Float[Array, " n"], params: Params) -> Scalar:
        """Return a conservative RK4 bound (``|a|`` below 1.3 / 0.7 per unit width)."""
        return jnp.asarray(1.0, s.dtype)

    def conserved_totals(self, s: Float[Array, " n"]) -> Float[Array, " n_cons"]:
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return 16 (as ``LinearDecay``)."""
        return 16


class RK4(AbstractTimeStepper[Float[Array, "*shape"], None]):
    """Final. Classical four-stage, fourth-order Runge-Kutta on ``explicit_rhs``."""

    order: ClassVar[int] = 4

    def init(
        self,
        model: AbstractModel[Float[Array, "*shape"]],
        s: Float[Array, "*shape"],
        t0: ScalarLike,
        dt: ScalarLike,
        params: Params,
    ) -> None:
        """Return ``None``: RK4 keeps no history."""
        return None

    def step(
        self,
        model: AbstractModel[Float[Array, "*shape"]],
        s: Float[Array, "*shape"],
        ss: None,
        t: ScalarLike,
        dt: ScalarLike,
        params: Params,
    ) -> tuple[Float[Array, "*shape"], None]:
        """Advance one RK4 step."""
        f: Callable[[Float[Array, "*shape"], ScalarLike], Float[Array, "*shape"]] = lambda u, tt: model.explicit_rhs(  # noqa: E731
            u, tt, params
        )
        k1 = f(s, t)
        k2 = f(s + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = f(s + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = f(s + dt * k3, t + dt)
        return s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), None


class TotalMass(AbstractObservable):
    """Final. Sum of the state vector."""

    name: ClassVar[str] = "total_mass"
    units: ClassVar[str] = "1"

    def __call__(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, ""]:
        """Return ``sum(s)``."""
        return jnp.sum(s)


class TraceEcho(AbstractObservable):
    """Final. The snapshot time ``t``, used to check time bookkeeping in ``integrate``."""

    name: ClassVar[str] = "time"
    units: ClassVar[str] = "s"

    def __call__(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, ""]:
        """Return ``t``."""
        return jnp.asarray(t)


def _identity_smoke_case() -> Case:
    """Return 20 RK4 steps of du/dt = 0 from a non-uniform state (CPU, float64, well under 1 s)."""
    u0 = jnp.linspace(0.5, 1.5, 16)
    return Case(Identity(), RK4(), u0, {"k": 0.0}, 0.05, 20, lambda u: jnp.sum(u**2))


def _stretched_state0() -> Float[Array, "16 12 1"]:
    """Return ``1 + 0.5 sin(x) cos(y)`` at the cell centers of the ``StretchedAdvection`` grid."""
    xy = _stretched_grid().coordinates("cell")
    return (1.0 + 0.5 * jnp.sin(xy[..., 0]) * jnp.cos(xy[..., 1]))[..., None]


def _stretched_smoke_case() -> Case:
    """Return 20 RK4 steps (dt = 0.01) of stretched advection from ``_stretched_state0``."""
    return Case(StretchedAdvection(), RK4(), _stretched_state0(), {}, 0.01, 20, lambda u: jnp.sum(u**2))


HARNESS_ENTRIES: tuple[SolverEntry, ...] = (
    SolverEntry(metadata=Identity.metadata, factory=Identity, smoke_case=_identity_smoke_case),
    SolverEntry(metadata=StretchedAdvection.metadata, factory=StretchedAdvection, smoke_case=_stretched_smoke_case),
)
"""Entries appended to ``cfdlab.registry.ALL`` by the generated invariant tests.

They keep the generator non-empty (an empty parametrize would skip, which is forbidden) and
exercise every implemented check end to end. They are not part of the solver registry.
"""


# Phase 05 step 19: fixtures of the energy_budget and galilean checks (contract phase-05.md section 6.1).


def _p05_meta(key: str, equations: str, space_order: int | None, invariants: frozenset[str]) -> SolverMetadata:
    return SolverMetadata(
        key=key,
        family="toy",
        equations=equations,
        ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
        space_order=space_order,
        time_order=None,
        invariants=invariants,
        dtypes_verified=frozenset({"float64"}),
        references=(),
    )


class _AbstractHarmonic(AbstractModel[Float[Array, " 2"]], AbstractEnergyBudget):
    """Damped rotation ``s' = A s``, ``A = [[-gamma, omega], [-omega, -gamma]]``, energy ``E = |s|^2 / 2``.

    The exact rate is ``dE/dt = <s, A s> = -gamma |s|^2`` (the rotation part is skew). Subclasses supply
    ``energy_budget``.
    """

    omega: float = eqx.field(static=True, default=1.0)
    gamma: float = eqx.field(static=True, default=0.1)

    def explicit_rhs(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, " 2"]:
        """Return ``A s``."""
        return jnp.stack([-self.gamma * s[0] + self.omega * s[1], -self.omega * s[0] - self.gamma * s[1]])

    def implicit_rhs(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, " 2"]:
        """Return zeros (fully explicit model)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Float[Array, " 2"], params: Params) -> Scalar:
        """Return ``2.5 / |lambda|``, ``|lambda| = sqrt(omega^2 + gamma^2)`` (inside the RK4 stability region)."""
        return jnp.asarray(2.5 / math.hypot(self.omega, self.gamma), s.dtype)

    def conserved_totals(self, s: Float[Array, " 2"]) -> Float[Array, " n_cons"]:
        """Return an empty array: the damped rotation conserves nothing."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return 40 (four stages of six right-hand-side operations and two update operations, plus 8)."""
        return 40

    def kinetic_energy(self, s: Float[Array, " 2"]) -> Scalar:
        """Return ``E = (s_0^2 + s_1^2) / 2``."""
        return 0.5 * jnp.sum(s * s)

    def _scale(self, s: Float[Array, " 2"]) -> Scalar:
        """Return ``sum_i |s_i (A s)_i|``, the summed term magnitudes of ``<dE/ds, A s>``."""
        return jnp.sum(jnp.abs(s * self.explicit_rhs(s, 0.0, {})))


class RotatingHarmonic(_AbstractHarmonic):
    """Final. Damped rotation with the exact budget ``{"damping": -gamma |s|^2}`` (passes ``energy_budget``).

    Parameters
    ----------
    omega, gamma : float
        Rotation rate and damping rate (static).
    """

    metadata: ClassVar[SolverMetadata] = _p05_meta(
        "toy.rotating_harmonic", "s'=A s", None, frozenset({"energy_budget"})
    )

    def energy_budget(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> EnergyBudget:
        """Return ``terms = {"damping": -gamma |s|^2}`` and ``scale = sum_i |s_i (A s)_i|``."""
        return EnergyBudget(terms={"damping": -self.gamma * jnp.sum(s * s)}, scale=self._scale(s))


class LeakyEnergy(_AbstractHarmonic):
    """Final. Damped rotation whose budget omits the damping term (negative control: fails ``energy_budget``).

    Parameters
    ----------
    omega, gamma : float
        Rotation rate and damping rate (static).
    """

    metadata: ClassVar[SolverMetadata] = _p05_meta("toy.leaky_energy", "s'=A s", None, frozenset())

    def energy_budget(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> EnergyBudget:
        """Return only the rotation term ``omega (s_0 s_1 - s_1 s_0) = 0``; the damping term is missing."""
        rotation = self.omega * (s[0] * s[1] - s[1] * s[0])
        return EnergyBudget(terms={"rotation": rotation}, scale=self._scale(s))


class ViscousBurgers1D(AbstractModel[Float[Array, " n"]], AbstractGalilean):
    """Final. Periodic viscous Burgers ``u_t + u u_x = nu u_xx`` with first-order upwind convection.

    ``du_i/dt = -(max(u_i, 0) (u_i - u_{i-1}) + min(u_i, 0) (u_{i+1} - u_i)) / h
    + nu (u_{i+1} - 2 u_i + u_{i-1}) / h^2`` on ``n`` points ``x_i = i h``, ``h = length / n``,
    ``nu = params["nu"]``. The continuum equation is Galilean invariant (``u -> u + U``, ``x -> x - U t``);
    the upwind switch breaks the discrete symmetry at ``O(h)``, so ``space_order = 1``.

    Parameters
    ----------
    n : int
        Number of points (static).
    length : float
        Period (static), default ``2 pi``.
    """

    metadata: ClassVar[SolverMetadata] = _p05_meta(
        "toy.viscous_burgers1d", "u_t+u u_x=nu u_xx", 1, frozenset({"galilean"})
    )
    n: int = eqx.field(static=True)
    length: float = eqx.field(static=True, default=2.0 * math.pi)

    def explicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return the upwind convection plus central diffusion tendency."""
        h = self.length / self.n
        left, right = jnp.roll(s, 1), jnp.roll(s, -1)
        conv = jnp.maximum(s, 0.0) * (s - left) + jnp.minimum(s, 0.0) * (right - s)
        return -conv / h + params["nu"] * (right - 2.0 * s + left) / (h * h)

    def implicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return zeros (fully explicit model)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Float[Array, " n"], params: Params) -> Scalar:
        """Return ``min(h / max |u|, 0.25 h^2 / nu)`` (convective CFL 1, diffusive number 0.25)."""
        h = self.length / self.n
        return jnp.minimum(h / jnp.max(jnp.abs(s)), 0.25 * h * h / params["nu"])

    def conserved_totals(self, s: Float[Array, " n"]) -> Float[Array, " n_cons"]:
        """Return an empty array (the non-conservative upwind form does not conserve ``sum u``)."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return 72 (four stages of 14 right-hand-side and two update operations, plus 8)."""
        return 72

    def boost(self, s: Float[Array, " n"], velocity: tuple[float, ...]) -> Float[Array, " n"]:
        """Return ``s + velocity[0]``.

        Raises
        ------
        ValueError
            If ``len(velocity) != 1``.
        """
        if len(velocity) != 1:
            raise ValueError(f"boost velocity must have 1 entry, got {velocity}")
        return s + jnp.asarray(velocity[0], s.dtype)

    def galilean_lengths(self) -> tuple[float | None, ...]:
        """Return ``(length,)``: the single axis is periodic."""
        return (self.length,)

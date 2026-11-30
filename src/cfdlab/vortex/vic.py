r"""Periodic two-dimensional vortex-in-cell (VIC): the M4' kernel, the VIC model, remeshing and its stepper.

Discretization: particles carry circulations ``Gamma_p`` on a 2D periodic ``StaggeredGrid`` with spacing ``h``.
Particle to mesh (P2M): ``omega = S(Gamma)`` on the cell centres with the ``M4Prime`` kernel through Phase 05
``cfdlab.ibm.transfer.spread`` (unit marker weights, so ``omega(x) = sum_p Gamma_p delta_h(x - x_p)``). Stream
function: ``-Lap_h psi = omega - mean(omega)`` by Phase 02 ``fft_poisson_solve`` (periodic, singular: the mean is
removed). Velocity on the cells: ``u = (psi_y, -psi_x)`` by second-order central differences. Mesh to particle
(M2P): ``interpolate`` with the same kernel (Christiansen 1973). ``remesh`` replaces the particles by one particle
per cell centre with ``Gamma = omega h^2`` (Koumoutsakos and Leonard 1995; Cottet and Koumoutsakos 2000);
``VICRemeshStepper`` applies it after every ``remesh_every`` ``FloatRK4`` steps. ``M4Prime`` is Monaghan's (1985)
interpolating kernel ``1 - 5/2 r^2 + 3/2 |r|^3`` (``|r| < 1``), ``(2 - |r|)^2 (1 - |r|) / 2`` (``1 <= |r| < 2``),
support 4, which reproduces polynomials of degree 2 (``sum_j (r - j)^k phi(r - j) = delta_k0`` for ``k <= 2``) and
interpolates (``phi(0) = 1``, ``phi(+-1) = phi(+-2) = 0``).

Design order: no accuracy order is claimed in Phase 09 (open question 6; ``space_order = None``); time by
``FloatRK4`` (order 4) between remeshes.

AD modes: none declared. The transfer stencil indices change as particles cross cells (the kernel is ``C^1`` but the
VIC map is not prototyped for AD); ``M4Prime.phi`` itself is ``C^1`` and differentiable.

Invariants: ``dGamma / dt = 0``, so ``sum Gamma`` is constant between remeshes, and the M4' partition of unity makes
remeshing conserve it, together with the linear impulse and the second moments (first and second moment
conditions), to round-off (``conserved_totals = (sum Gamma,)``). Background vorticity: the periodic Poisson solve
removes ``mean(omega) = sum Gamma / |Omega|``, so the particles move in the velocity of their vorticity plus a
uniform background vorticity ``-sum Gamma / |Omega|``, the field a periodic Biot-Savart sum implies; the particles'
total ``sum Gamma`` itself is unchanged by it.

Limitations: 2D, fully periodic, uniform grid; ``remesh`` writes one particle per cell, so the state capacity must be
at least the number of cells (slots beyond stay inactive); remeshed cores keep the state's ``sigma2`` (unused by VIC).

References
----------
- Christiansen, J. P. (1973). Numerical simulation of hydrodynamics by the method of point vortices. J. Comput.
  Phys. 13, 363-379. doi:10.1016/0021-9991(73)90042-9
- Monaghan, J. J. (1985). Extrapolating B splines for interpolation. J. Comput. Phys. 60, 253-262.
  doi:10.1016/0021-9991(85)90006-3
- Koumoutsakos, P. and Leonard, A. (1995). doi:10.1017/S0022112095002059
- Cottet, G.-H. and Koumoutsakos, P. D. (2000). doi:10.1017/CBO9780511526442
"""

import math
from typing import Any, ClassVar, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, Scalar, ScalarLike

from cfdlab.core.field import make_field
from cfdlab.core.interfaces import AbstractGrid, AbstractModel, AbstractTimeStepper, Params, SolverMetadata
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.ibm.kernels import AbstractDeltaKernel
from cfdlab.ibm.transfer import LagrangianBody, interpolate, spread
from cfdlab.linalg.fft_poisson import fft_poisson_solve
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.particles.container import ParticleContainer
from cfdlab.vortex.blobs import BlobState, blob_tendency, total_circulation, vortex_metadata, zero_tendency
from cfdlab.vortex.stepping import FloatRK4

__all__ = ["M4Prime", "VICRemeshState", "VICRemeshStepper", "VortexInCell", "remesh"]

_REFERENCES = (
    "10.1016/0021-9991(73)90042-9",
    "10.1016/0021-9991(85)90006-3",
    "10.1017/S0022112095002059",
    "10.1017/CBO9780511526442",
)


class M4Prime(AbstractDeltaKernel):
    r"""Final. Monaghan's M4' interpolating kernel (Monaghan 1985), support 4.

    Notes
    -----
    .. math::

        \phi(r) = \begin{cases}
        1 - \tfrac52 r^2 + \tfrac32 |r|^3, & |r| < 1 \\
        \tfrac12 (2 - |r|)^2 (1 - |r|), & 1 \le |r| < 2 \\
        0, & |r| \ge 2
        \end{cases}

    ``C^1``; moments 0 to 2 over integer shifts are ``1, 0, 0``. It is negative on ``1 < |r| < 2``.

    References
    ----------
    - Monaghan (1985), doi:10.1016/0021-9991(85)90006-3

    Examples
    --------
    >>> float(M4Prime().phi(jnp.asarray(0.5)))
    0.5625
    """

    support: ClassVar[int] = 4

    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Evaluate the kernel; see the class Notes for the formula.

        Parameters
        ----------
        r : Array of shape ``(*pts,)``
            Offsets in units of the grid spacing.

        Returns
        -------
        Array of shape ``(*pts,)``
            ``phi(r)``, same dtype as ``r``.
        """
        a = jnp.abs(r)
        inner = 1.0 - 2.5 * a * a + 1.5 * a * a * a
        outer = 0.5 * (2.0 - a) ** 2 * (1.0 - a)
        return jnp.where(a < 1.0, inner, jnp.where(a < 2.0, outer, jnp.zeros_like(r)))


def _body(p: ParticleContainer) -> LagrangianBody:
    """Unit-weight markers at the particles (``S`` then deposits ``Gamma_p delta_h``)."""
    w = jnp.where(p.active, jnp.ones_like(p.volumes), jnp.zeros_like(p.volumes))
    return LagrangianBody(markers=p, weights=w, velocity=jnp.zeros_like(p.positions))


def _n_cells(grid: StaggeredGrid) -> int:
    return math.prod(grid.shape)


def remesh(s: BlobState, grid: StaggeredGrid, kernel: AbstractDeltaKernel) -> BlobState:
    """Replace the particles by one particle per cell centre with ``Gamma = omega h^2`` (M4' P2M).

    Parameters
    ----------
    s : BlobState
        State with ``cap >= grid cells`` slots.
    grid : StaggeredGrid
        Periodic 2D grid.
    kernel : AbstractDeltaKernel
        Transfer kernel (``M4Prime`` in the rows).

    Returns
    -------
    BlobState
        Slots ``0 .. n_cells - 1`` at the cell centres (C order over ``grid.shape``), active, volumes ``h_x h_y``;
        slots beyond inactive with zero position, circulation and volume; ``sigma2`` and the overflow flag unchanged.

    Raises
    ------
    ValueError
        If ``cap`` is below the number of grid cells.

    Notes
    -----
    ``Gamma_c = h_x h_y sum_p Gamma_p delta_h(x_c - x_p) = sum_p Gamma_p phi((x_c - x_p) / h_x) phi((y_c - y_p) /
    h_y)``; the moment conditions of the kernel conserve ``sum Gamma``, ``sum Gamma x`` and ``sum Gamma x x^T``
    (positions not wrapped across the periodic boundary).

    References
    ----------
    - Koumoutsakos and Leonard (1995), doi:10.1017/S0022112095002059
    """
    cap = s.gamma.shape[0]
    n = _n_cells(grid)
    if cap < n:
        raise ValueError(f"cap={cap} is below the number of grid cells {n} (remesh writes one particle per cell)")
    dtype = s.gamma.dtype
    hx, hy = grid.spacing
    omega = spread(s.gamma, _body(s.particles), kernel, grid, "cell").data[..., 0]
    xc = jnp.asarray(grid.coordinates("cell"), dtype).reshape(n, 2)
    pad = cap - n
    zeros2 = jnp.zeros((pad, 2), dtype)
    x = jnp.concatenate([xc, zeros2])
    p = ParticleContainer(
        positions=x,
        velocities=jnp.zeros_like(x),
        volumes=jnp.concatenate([jnp.full((n,), hx * hy, dtype), jnp.zeros((pad,), dtype)]),
        active=jnp.arange(cap) < n,
        overflow=s.particles.overflow,
        ndim=2,
    )
    gamma = jnp.concatenate([omega.reshape(n) * (hx * hy), jnp.zeros((pad,), dtype)])
    return BlobState(particles=p, gamma=gamma, sigma2=s.sigma2)


class VortexInCell(AbstractModel[BlobState]):
    r"""Final. Periodic 2D vortex-in-cell: M4' P2M and M2P, FFT Poisson, central-difference velocity.

    Parameters
    ----------
    grid : StaggeredGrid
        2D, fully periodic grid (typed ``AbstractGrid`` so that a wrong grid raises ValueError, not a type error).
    kernel : AbstractDeltaKernel
        Transfer kernel (``M4Prime`` in the row).
    remesh_every : int
        Steps between remeshes in ``VICRemeshStepper`` (``0``: never).
    cap : int
        Particle slots of the states the model is used with; at least the number of grid cells.

    Raises
    ------
    ValueError
        If the grid is not a 2D periodic ``StaggeredGrid``, ``remesh_every < 0`` or ``cap`` is below the number of
        grid cells (section 2.2).

    Notes
    -----
    .. math:: \omega = S\Gamma, \qquad -\Delta_h \psi = \omega - \bar\omega, \qquad
        u = (D_y \psi, -D_x \psi), \qquad \frac{dx_p}{dt} = (J u)(x_p), \qquad \frac{d\Gamma_p}{dt} = 0

    ``max_stable_dt = 0.5 h / max|u|``; ``ops_per_step = 4 (3 cap 16 4 + 40 n_cells) + 64 cap`` (four stages of
    three transfers of ``support^2`` stencils and the FFT solve, plus one remesh spread).

    References
    ----------
    - Christiansen (1973), doi:10.1016/0021-9991(73)90042-9
    """

    metadata: ClassVar[SolverMetadata] = vortex_metadata(
        "vortex.vic.m4.rk4", "euler2d_vorticity", frozenset({"none"}), _REFERENCES
    )

    grid: AbstractGrid
    kernel: AbstractDeltaKernel
    remesh_every: int = eqx.field(static=True)
    cap: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the section 2.2 rules."""
        g = self.grid
        if not isinstance(g, StaggeredGrid):
            raise ValueError(f"grid must be a StaggeredGrid, got {type(g).__name__}")
        if g.ndim != 2:
            raise ValueError(f"grid must be 2D, got ndim={g.ndim}")
        if not all(g.periodic):
            raise ValueError(f"grid must be periodic on both axes, got periodic={g.periodic}")
        if self.remesh_every < 0:
            raise ValueError(f"remesh_every must be >= 0, got {self.remesh_every}")
        n = _n_cells(g)
        if self.cap < n:
            raise ValueError(f"cap={self.cap} is below the number of grid cells {n}")

    @property
    def staggered(self) -> StaggeredGrid:
        """The grid as a ``StaggeredGrid`` (validated at construction)."""
        return cast(StaggeredGrid, self.grid)

    def vorticity(self, s: BlobState) -> Float[Array, "nx ny"]:
        """Cell-centre vorticity ``omega = S Gamma`` (M4' deposition).

        Parameters
        ----------
        s : BlobState
            State.

        Returns
        -------
        Array of shape ``grid.shape``
            ``omega`` on the cell centres.
        """
        return spread(s.gamma, _body(s.particles), self.kernel, self.staggered, "cell").data[..., 0]

    def velocity(self, s: BlobState) -> Float[Array, "cap 2"]:
        """Particle velocities ``J (psi_y, -psi_x)`` with ``-Lap_h psi = omega - mean(omega)``.

        Parameters
        ----------
        s : BlobState
            State.

        Returns
        -------
        Array of shape ``(cap, 2)``
            Velocity at every slot (zero on inactive slots).
        """
        g = self.staggered
        omega = self.vorticity(s)
        ug = UniformGrid(g.shape, g.lower, g.upper, halo=1)
        problem = PoissonProblem(grid=ug, kinds=(("periodic", "periodic"), ("periodic", "periodic")), sigma=0.0)
        psi, _ = fft_poisson_solve(problem, omega)
        hx, hy = g.spacing
        ux = (jnp.roll(psi, -1, axis=1) - jnp.roll(psi, 1, axis=1)) / (2.0 * hy)
        uy = -(jnp.roll(psi, -1, axis=0) - jnp.roll(psi, 1, axis=0)) / (2.0 * hx)
        body = _body(s.particles)
        comps = [interpolate(make_field(c[..., None], g, "cell", ("u",)), body, self.kernel) for c in (ux, uy)]
        return jnp.stack(comps, axis=-1)

    def explicit_rhs(self, s: BlobState, t: ScalarLike, params: Params) -> BlobState:
        """Tendency ``(J u, 0, 0)`` on active slots, zero elsewhere.

        Parameters
        ----------
        s : BlobState
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        BlobState
            Tendency (positions carry the velocity; bool leaves copied).
        """
        zero = jnp.zeros_like(s.gamma)
        return blob_tendency(s, self.velocity(s), zero, zero)

    def implicit_rhs(self, s: BlobState, t: ScalarLike, params: Params) -> BlobState:
        """Zero tendency (fully explicit model).

        Parameters
        ----------
        s : BlobState
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        BlobState
            Zeros on every inexact leaf; bool leaves copied.
        """
        return zero_tendency(s)

    def max_stable_dt(self, s: BlobState, params: Params) -> Scalar:
        """``0.5 h / max|u|`` over active slots (``inf`` when nothing moves).

        Parameters
        ----------
        s : BlobState
            State.
        params : PyTree
            Parameters (unused).

        Returns
        -------
        Scalar
            Time-step bound.
        """
        u = self.velocity(s)
        u2 = jnp.max(jnp.where(s.particles.active, jnp.sum(u * u, axis=-1), jnp.zeros_like(s.gamma)))
        moving = u2 > 0
        h = self.staggered.spacing[0]
        return jnp.where(moving, 0.5 * h / jnp.sqrt(jnp.where(moving, u2, jnp.ones_like(u2))), jnp.inf)

    def conserved_totals(self, s: BlobState) -> Float[Array, " n_cons"]:
        """``(sum Gamma,)``.

        Parameters
        ----------
        s : BlobState
            State.

        Returns
        -------
        Array of shape ``(1,)``
            Total circulation of the particles.
        """
        return total_circulation(s)[None]

    def ops_per_step(self) -> int:
        """Flop count per step, ``4 (3 cap 16 4 + 40 n_cells) + 64 cap``.

        Returns
        -------
        int
            The count.
        """
        n = _n_cells(self.staggered)
        return 4 * (3 * self.cap * 16 * 4 + 40 * n) + self.cap * 16 * 4


class VICRemeshState(eqx.Module):
    """Final. Stepper state of ``VICRemeshStepper``.

    Parameters
    ----------
    count : Array of shape ``()``
        Steps taken since the last remesh (int32).
    """

    count: Int[Array, ""]


def _require_vic(model: AbstractModel[Any]) -> VortexInCell:
    if not isinstance(model, VortexInCell):
        raise TypeError(f"VICRemeshStepper needs a VortexInCell model, got {type(model).__name__}")
    return model


class VICRemeshStepper(AbstractTimeStepper[BlobState, VICRemeshState]):
    """Final. ``FloatRK4`` steps with a remesh after every ``model.remesh_every`` steps (order 4 between remeshes).

    Parameters
    ----------
    inner : FloatRK4
        The Runge-Kutta step (composition, not inheritance).

    Raises
    ------
    TypeError
        From ``init`` and ``step`` if the model is not a ``VortexInCell``.

    Notes
    -----
    ``step``: ``s' = inner.step(s)``, ``c = count + 1``; if ``c == remesh_every`` (under ``lax.cond``) ``s' =
    remesh(s', grid, kernel)`` and ``count = 0``, else ``count = c``. ``remesh_every = 0`` never remeshes.

    References
    ----------
    - Koumoutsakos and Leonard (1995), doi:10.1017/S0022112095002059
    """

    inner: FloatRK4
    order: ClassVar[int] = 4

    def init(
        self, model: AbstractModel[BlobState], s: BlobState, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> VICRemeshState:
        """Return ``count = 0``.

        Parameters
        ----------
        model : AbstractModel
            A ``VortexInCell``.
        s : BlobState
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        VICRemeshState
            Zero step count.

        Raises
        ------
        TypeError
            If the model is not a ``VortexInCell``.
        """
        _require_vic(model)
        return VICRemeshState(count=jnp.zeros((), jnp.int32))

    def step(
        self,
        model: AbstractModel[BlobState],
        s: BlobState,
        ss: VICRemeshState,
        t: ScalarLike,
        dt: ScalarLike,
        params: Params,
    ) -> tuple[BlobState, VICRemeshState]:
        """Advance one ``FloatRK4`` step and remesh when the count reaches ``remesh_every``.

        Parameters
        ----------
        model : AbstractModel
            A ``VortexInCell``.
        s : BlobState
            State at ``t``.
        ss : VICRemeshState
            Steps since the last remesh.
        t, dt : ScalarLike
            Current time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (BlobState, VICRemeshState)
            State and count at ``t + dt``.

        Raises
        ------
        TypeError
            If the model is not a ``VortexInCell``.
        """
        vic = _require_vic(model)
        s1, _ = self.inner.step(vic, s, None, t, dt, params)
        c = ss.count + 1
        do = c == vic.remesh_every
        grid, kernel = vic.staggered, vic.kernel
        s2 = jax.lax.cond(do, lambda q: remesh(q, grid, kernel), lambda q: q, s1)
        return s2, VICRemeshState(count=jnp.where(do, jnp.zeros_like(c), c))

"""Vorticity-streamfunction incompressible Navier-Stokes on a doubly periodic 2D grid (Arakawa Jacobian).

Discretization: the vorticity ``omega`` lives at the ``"node"`` points of a doubly periodic 2D
``StaggeredGrid``. The streamfunction solves ``-L psi = omega - mean(omega)`` with zero mean, where ``L``
is the 5-point Laplacian; on a periodic grid the nodes form a shifted copy of the cell lattice, so ``-L``
is exactly ``PoissonProblem.apply`` on the periodic ``UniformGrid`` twin and the pressure solver of the
MAC projection is reused (injected). The velocity is the MAC curl ``u = d psi / dy``, ``v = -d psi / dx``
(``cfdlab.fd.mac.mac_curl_potential``), discretely divergence free. The tendency is

``d omega / dt = J(psi, omega) + nu L omega``,

with ``J(a, b) = a_x b_y - a_y b_x`` discretized by the Arakawa (1966) average ``(J++ + J+x + Jx+) / 3``
of the three second-order 9-point Jacobians. With ``u = psi_y`` and ``v = -psi_x`` the advection term
``-u . grad omega`` equals ``+J(psi, omega)`` (contract section 4.6 writes ``-J(psi, omega)``; see Notes of
``VorticityStreamfunction``).

Design order: 2 in space (central Jacobians, 5-point Laplacian, order-2 Poisson inverse); time order from
the injected stepper (``time_order = None``).

AD modes: polynomial in ``omega`` composed with the linear streamfunction solve; forward and reverse mode
are exact through the injected solver. The registry row declares ``ad_modes = {"jvp", "vjp_unrolled",
"vjp_checkpointed"}`` (step 29b, measured in tests/ad/test_incompressible_ad.py).

Invariants: the Arakawa Jacobian satisfies ``sum psi J(psi, omega) = 0`` and ``sum omega J(psi, omega) =
0`` exactly in exact arithmetic, so the inviscid model conserves the energy ``E = <psi, omega> / 2``
(node weight ``h_x h_y``) and the enstrophy; with viscosity ``dE/dt = -nu <omega, omega>`` for zero-mean
``omega`` exactly. The circulation ``sum omega h_x h_y`` is conserved. Periodic shift equivariance
(registry claim ``translation``).

Limitations: doubly periodic only (wall vorticity closures are not needed by any criterion); uniform
spacing.

References
----------
- Arakawa, A. (1966). Computational design for long-term numerical integration of the equations of
  fluid motion: two-dimensional incompressible flow. Part I. J. Comput. Phys. 1, 119-143.
  doi:10.1016/0021-9991(66)90015-5 (reprint J. Comput. Phys. 135 (1997) 103-114, doi:10.1006/jcph.1997.5697)
- Harlow, F. H. and Welch, J. E. (1965). doi:10.1063/1.1761178
"""

import math
from typing import ClassVar, cast

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.core.field import make_field
from cfdlab.core.interfaces import (
    AbstractEnergyBudget,
    AbstractLinearSolver,
    AbstractModel,
    Case,
    EnergyBudget,
    Params,
    SolverEntry,
    SolverMetadata,
)
from cfdlab.fd.mac import mac_curl_potential
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.incompressible.projection import MACState
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.time.cfl import advective_dt, diffusive_dt
from cfdlab.time.explicit import RK4

__all__ = ["VORTICITY_ROW", "VorticityStreamfunction", "arakawa_jacobian", "make_vorticity"]

NodeArray = Float[Array, "nx ny"]

_OPS_PER_RHS = 40  # dependent chain of one tendency besides the solve: shifts, differences, products, sums
_OPS_SOLVE = 8  # contract section 2.2: a transform-based solve counts 4 ceil(log2 N_cells) + 8


def _neighbours(a: NodeArray) -> dict[tuple[int, int], NodeArray]:
    """Return ``{(i, j): a[i0 + i, j0 + j]}`` for the 3 x 3 periodic neighbourhood (one roll per offset)."""
    return {(i, j): jnp.roll(a, (-i, -j), axis=(0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)}


def _arakawa(psi: NodeArray, omega: NodeArray, hxhy: float) -> NodeArray:
    """Arakawa average ``(J++ + J+x + Jx+) / 3`` of ``J(p, w) = p_x w_y - p_y w_x`` with spacing product ``hxhy``."""
    p, w = _neighbours(psi), _neighbours(omega)
    jpp = (p[1, 0] - p[-1, 0]) * (w[0, 1] - w[0, -1]) - (p[0, 1] - p[0, -1]) * (w[1, 0] - w[-1, 0])
    jpx = (
        p[1, 0] * (w[1, 1] - w[1, -1])
        - p[-1, 0] * (w[-1, 1] - w[-1, -1])
        - p[0, 1] * (w[1, 1] - w[-1, 1])
        + p[0, -1] * (w[1, -1] - w[-1, -1])
    )
    jxp = (
        w[0, 1] * (p[1, 1] - p[-1, 1])
        - w[0, -1] * (p[1, -1] - p[-1, -1])
        - w[1, 0] * (p[1, 1] - p[1, -1])
        + w[-1, 0] * (p[-1, 1] - p[-1, -1])
    )
    return (jpp + jpx + jxp) / (12.0 * hxhy)


def arakawa_jacobian(psi: NodeArray, omega: NodeArray, h: float) -> NodeArray:
    r"""Return the Arakawa (1966) energy- and enstrophy-conserving Jacobian ``J(psi, omega)`` (periodic).

    Parameters
    ----------
    psi, omega : Array of shape ``(nx, ny)``
        Node fields on a doubly periodic grid of square cells.
    h : float
        Grid spacing (``h_x = h_y = h``).

    Returns
    -------
    Array of shape ``(nx, ny)``
        ``J(psi, omega) = psi_x omega_y - psi_y omega_x`` to second order, dtype of ``psi``.

    Raises
    ------
    ValueError
        If ``h <= 0`` (rank and matching shapes are enforced by the jaxtyping annotations).

    Notes
    -----
    With central differences of span ``2 h`` and ``a_{i+k, j+l}`` written ``a_{k l}``,

    .. math::

        J^{++} &= [(\psi_{10} - \psi_{-10})(\omega_{01} - \omega_{0-1})
                 - (\psi_{01} - \psi_{0-1})(\omega_{10} - \omega_{-10})] / (4 h^2), \\
        J^{+\times} &= [\psi_{10}(\omega_{11} - \omega_{1-1}) - \psi_{-10}(\omega_{-11} - \omega_{-1-1})
                 - \psi_{01}(\omega_{11} - \omega_{-11}) + \psi_{0-1}(\omega_{1-1} - \omega_{-1-1})] / (4 h^2), \\
        J^{\times+} &= [\omega_{01}(\psi_{11} - \psi_{-11}) - \omega_{0-1}(\psi_{1-1} - \psi_{-1-1})
                 - \omega_{10}(\psi_{11} - \psi_{1-1}) + \omega_{-10}(\psi_{-11} - \psi_{-1-1})] / (4 h^2),

    and ``J = (J^{++} + J^{+x} + J^{x+}) / 3``. On a periodic grid ``sum psi J = sum omega J = sum J = 0``.

    References
    ----------
    - Arakawa, A. (1966). doi:10.1016/0021-9991(66)90015-5

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> x = jnp.arange(8.0)
    >>> psi = jnp.broadcast_to(jnp.sin(x)[:, None], (8, 8))
    >>> float(jnp.max(jnp.abs(arakawa_jacobian(psi, psi, 1.0))))
    0.0
    """
    if not h > 0.0:
        raise ValueError(f"arakawa_jacobian needs h > 0, got {h}")
    return _arakawa(psi, omega, h * h)


_METADATA = SolverMetadata(
    key="fd2d.ins.vorticity.arakawa",
    family="fd",
    equations="ins2d",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=2,
    time_order=None,
    invariants=frozenset({"translation", "energy_budget"}),
    dtypes_verified=frozenset({"float64"}),
    references=("10.1016/0021-9991(66)90015-5", "10.1006/jcph.1997.5697", "10.1063/1.1761178"),
)


class VorticityStreamfunction(AbstractModel[NodeArray], AbstractEnergyBudget):
    r"""Final. Doubly periodic 2D vorticity-streamfunction model with the Arakawa Jacobian.

    Parameters
    ----------
    grid : StaggeredGrid
        2D grid with both axes periodic; ``omega`` lives at ``"node"`` (shape ``grid.shape``).
    problem : PoissonProblem
        Periodic twin ``-L`` with the shape and bounds of ``grid`` (``poisson_problem_for(grid)``).
    solver : AbstractLinearSolver
        Injected solver for ``-L psi = omega - mean(omega)``, for example ``FFTPoissonSolver(problem)``.

    Raises
    ------
    ValueError
        At construction if ``grid.ndim != 2``, an axis is not periodic, or ``problem`` is not the periodic
        twin of ``grid`` (kinds, shape, bounds, ``sigma = 0``). From the methods if ``omega`` is not of
        shape ``grid.shape``.

    Notes
    -----
    .. math::

        \frac{d\omega}{dt} = J(\psi, \omega) + \nu L \omega, \qquad -L \psi = \omega - \bar\omega,
        \quad \textstyle\sum \psi = 0,

    ``nu = params["nu"]``. Sign: ``u = psi_y``, ``v = -psi_x`` (``mac_curl_potential``) give
    ``-u . grad omega = psi_x omega_y - psi_y omega_x = +J(psi, omega)``. Contract section 4.6 writes
    ``-J(psi, omega)``, which with these conventions advects backwards; the vorticity of the MAC tendency
    (``mac_curl`` of ``MACNavierStokes.explicit_rhs``) agrees with ``+J`` to ``O(h^2)`` and differs from
    ``-J`` by ``O(1)`` (tested). Energy ``E = h_x h_y sum psi omega / 2`` and, for zero-mean ``omega``,
    ``dE/dt = -nu h_x h_y sum omega^2`` (budget term ``"dissipation"``).

    References
    ----------
    - Arakawa, A. (1966). doi:10.1016/0021-9991(66)90015-5

    Examples
    --------
    >>> m = make_vorticity(shape=(8, 8))
    >>> m.metadata.key
    'fd2d.ins.vorticity.arakawa'
    """

    metadata: ClassVar[SolverMetadata] = _METADATA
    grid: StaggeredGrid
    problem: PoissonProblem
    solver: AbstractLinearSolver

    def __check_init__(self) -> None:
        """Validate the static configuration (section 2.2)."""
        g = self.grid
        if g.ndim != 2:
            raise ValueError(f"the vorticity model is 2D only, got a grid with ndim={g.ndim}")
        if not all(g.periodic):
            raise ValueError(f"the vorticity model needs periodic axes only, got periodic={g.periodic}")
        pb = self.problem
        same = (
            pb.kinds == (("periodic", "periodic"), ("periodic", "periodic"))
            and pb.grid.shape == g.shape
            and pb.grid.lower == g.lower
            and pb.grid.upper == g.upper
            and pb.sigma == 0.0
        )
        if not same:
            raise ValueError("problem must be the periodic Poisson twin of grid (kinds, shape, bounds, sigma 0)")

    def _check(self, omega: NodeArray) -> None:
        if tuple(omega.shape) != self.grid.shape:
            raise ValueError(f"omega must have shape grid.shape={self.grid.shape}, got {tuple(omega.shape)}")

    def _hxhy(self) -> float:
        return math.prod(self.grid.spacing)

    def _laplacian(self, a: NodeArray) -> NodeArray:
        """5-point periodic Laplacian ``L a``, the operator ``-problem.apply`` written with periodic rolls."""
        hx, hy = self.grid.spacing
        lx = (jnp.roll(a, -1, axis=0) - 2.0 * a + jnp.roll(a, 1, axis=0)) / (hx * hx)
        return lx + (jnp.roll(a, -1, axis=1) - 2.0 * a + jnp.roll(a, 1, axis=1)) / (hy * hy)

    def streamfunction(self, omega: NodeArray) -> NodeArray:
        """Return the zero-mean ``psi`` with ``-L psi = omega - mean(omega)``.

        Parameters
        ----------
        omega : Array of shape ``grid.shape``
            Node vorticity.

        Returns
        -------
        Array of shape ``grid.shape``
            Streamfunction, dtype of ``omega``.

        Raises
        ------
        ValueError
            If ``omega`` is not of shape ``grid.shape``.
        """
        self._check(omega)
        rhs = omega - jnp.mean(omega)
        psi = cast(NodeArray, self.solver.solve(self.problem.operator(omega.dtype), rhs).value)
        return psi - jnp.mean(psi)

    def velocity(self, omega: NodeArray) -> MACState:
        """Return the MAC velocity ``(psi_y, -psi_x)`` of ``omega`` (``mac_curl_potential``).

        Parameters
        ----------
        omega : Array of shape ``grid.shape``
            Node vorticity.

        Returns
        -------
        tuple of Array
            ``u`` at ``"face0"`` and ``v`` at ``"face1"``, discretely divergence free.

        Raises
        ------
        ValueError
            If ``omega`` is not of shape ``grid.shape``.
        """
        psi = self.streamfunction(omega)
        u, v = mac_curl_potential(make_field(psi[..., None], self.grid, "node", ("psi",)))
        return (u.data[..., 0], v.data[..., 0])

    def explicit_rhs(self, s: NodeArray, t: ScalarLike, params: Params) -> NodeArray:
        """Return ``J(psi, omega) + nu L omega`` (Arakawa Jacobian, 5-point Laplacian).

        Parameters
        ----------
        s : Array of shape ``grid.shape``
            Node vorticity.
        t : ScalarLike
            Time (unused: the model is autonomous).
        params : PyTree
            ``params["nu"]``.

        Returns
        -------
        Array of shape ``grid.shape``
            Tendency, dtype of ``s``.

        Raises
        ------
        ValueError
            If ``s`` is not of shape ``grid.shape``.
        """
        psi = self.streamfunction(s)
        nu = jnp.asarray(params["nu"]).astype(s.dtype)
        return _arakawa(psi, s, self._hxhy()) + nu * self._laplacian(s)

    def implicit_rhs(self, s: NodeArray, t: ScalarLike, params: Params) -> NodeArray:
        """Return zeros: the model is explicit.

        Parameters
        ----------
        s : Array of shape ``grid.shape``
            Node vorticity.
        t : ScalarLike
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        Array of shape ``grid.shape``
            Zeros.
        """
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: NodeArray, params: Params) -> Scalar:
        """Return ``min(advective_dt(cfl=1), diffusive_dt(nu, number=1))`` with ``max |u_d|`` per component.

        Parameters
        ----------
        s : Array of shape ``grid.shape``
            Node vorticity.
        params : PyTree
            ``params["nu"]``.

        Returns
        -------
        Scalar
            Time-step bound in the dtype of ``s``.
        """
        u = self.velocity(s)
        speed = jnp.stack([jnp.max(jnp.abs(ud)) for ud in u])[None, :]
        adv = advective_dt(speed, self.grid.spacing, cfl=1.0)
        nu = jnp.asarray(params["nu"]).astype(s.dtype)
        return jnp.minimum(adv, diffusive_dt(jnp.full(self.grid.shape, nu), self.grid.spacing, number=1.0))

    def conserved_totals(self, s: NodeArray) -> Float[Array, " n_cons"]:
        """Return the circulation ``sum omega h_x h_y``.

        Parameters
        ----------
        s : Array of shape ``grid.shape``
            Node vorticity.

        Returns
        -------
        Array of shape (1,)
            Circulation in the dtype of ``s``.
        """
        return (self._hxhy() * jnp.sum(s))[None]

    def ops_per_step(self) -> int:
        """Return ``4 x (40 + 4 ceil(log2 N_cells) + 8)``: a four-stage step of the dependent chain.

        Returns
        -------
        int
            Operation count used for round-off tolerances.
        """
        return 4 * (_OPS_PER_RHS + 4 * math.ceil(math.log2(math.prod(self.grid.shape))) + _OPS_SOLVE)

    def kinetic_energy(self, s: NodeArray) -> Scalar:
        """Return ``E = h_x h_y sum psi omega / 2``.

        Parameters
        ----------
        s : Array of shape ``grid.shape``
            Node vorticity.

        Returns
        -------
        Scalar
            Discrete kinetic energy (equal to ``<u, u>_W / 2`` of the MAC velocity).
        """
        return 0.5 * self._hxhy() * jnp.sum(self.streamfunction(s) * s)

    def energy_budget(self, s: NodeArray, t: ScalarLike, params: Params) -> EnergyBudget:
        """Return ``"dissipation" = -nu h_x h_y sum (omega - mean omega)^2``, the only term of ``dE/dt``.

        Parameters
        ----------
        s : Array of shape ``grid.shape``
            Node vorticity.
        t : ScalarLike
            Time.
        params : PyTree
            ``params["nu"]``.

        Returns
        -------
        EnergyBudget
            The term and ``scale = h_x h_y sum |psi explicit_rhs(s)|``.

        Raises
        ------
        ValueError
            If ``s`` is not of shape ``grid.shape``.
        """
        nu = jnp.asarray(params["nu"]).astype(s.dtype)
        w = s - jnp.mean(s)
        psi = self.streamfunction(s)
        scale = self._hxhy() * jnp.sum(jnp.abs(psi * self.explicit_rhs(s, t, params)))
        return EnergyBudget(terms={"dissipation": -nu * self._hxhy() * jnp.sum(w * w)}, scale=scale)


def make_vorticity(
    *,
    shape: tuple[int, int] = (32, 32),
    lower: tuple[float, float] = (0.0, 0.0),
    upper: tuple[float, float] = (2.0 * math.pi, 2.0 * math.pi),
) -> VorticityStreamfunction:
    """Return the doubly periodic vorticity model with an FFT streamfunction solve (registry factory).

    Parameters
    ----------
    shape : tuple of int, optional
        Nodes (cells) per axis (default 32 x 32).
    lower, upper : tuple of float, optional
        Domain bounds (default ``[0, 2 pi]^2``).

    Returns
    -------
    VorticityStreamfunction
        Model on a halo-1 periodic ``StaggeredGrid`` with ``FFTPoissonSolver``.

    Examples
    --------
    >>> make_vorticity(shape=(4, 6)).grid.shape
    (4, 6)
    """
    grid = StaggeredGrid(shape=shape, lower=lower, upper=upper, periodic=(True, True), halo=1)
    twin = UniformGrid(shape=shape, lower=lower, upper=upper, halo=1)
    problem = PoissonProblem(grid=twin, kinds=(("periodic", "periodic"), ("periodic", "periodic")), sigma=0.0)
    return VorticityStreamfunction(grid=grid, problem=problem, solver=FFTPoissonSolver(problem))


def _enstrophy_objective(s: NodeArray) -> Scalar:
    """Objective ``sum omega^2`` of a state (used by AD tests)."""
    return jnp.sum(s * s)


def _smoke_state(model: VorticityStreamfunction) -> NodeArray:
    """Random normal (key 3), filtered by ``exp(-|k|^2/16)``, zero mean, ``max |omega0| = 1``."""
    nx, ny = model.grid.shape
    raw = jax.random.normal(jax.random.key(3), (nx, ny), jnp.float64)
    kx = jnp.fft.fftfreq(nx, d=(model.grid.upper[0] - model.grid.lower[0]) / (2.0 * math.pi * nx))
    ky = jnp.fft.fftfreq(ny, d=(model.grid.upper[1] - model.grid.lower[1]) / (2.0 * math.pi * ny))
    k2 = kx[:, None] ** 2 + ky[None, :] ** 2
    w = jnp.real(jnp.fft.ifft2(jnp.fft.fft2(raw) * jnp.exp(-k2 / 16.0)))
    w = w - jnp.mean(w)
    return w / jnp.max(jnp.abs(w))


def _smoke_case() -> Case:
    """Periodic 32 x 32, RK4, ``nu = 0.05``, ``dt = 0.01``, 8 steps (contract section 9)."""
    model = make_vorticity()
    return Case(model, RK4(), _smoke_state(model), {"nu": 0.05}, 0.01, 8, _enstrophy_objective)


VORTICITY_ROW = SolverEntry(metadata=VorticityStreamfunction.metadata, factory=make_vorticity, smoke_case=_smoke_case)
"""Registry row ``fd2d.ins.vorticity.arakawa`` (metadata is the class ``ClassVar`` itself, section 9)."""

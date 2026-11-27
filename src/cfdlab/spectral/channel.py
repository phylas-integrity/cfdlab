"""Mixed Fourier-Chebyshev channel grid and plane Poiseuille flow.

Discretization
    ``FourierChebyshevGrid``: ``x`` periodic on ``[0, L_x)`` with ``n_x`` equispaced points
    ``x_i = i L_x / n_x``; ``y`` on ``[-1, 1]`` with the ``n_y + 1`` ascending Chebyshev Gauss-Lobatto
    nodes of ``ChebyshevGrid((n_y,), (-1,), (1,))`` (Trefethen 2000, ch. 6). Node measures are the
    tensor product of the periodic trapezoid weight ``L_x / n_x`` and the Clenshaw-Curtis weights.
    ``PoiseuilleChannel``: ``nu u'' = dpdx`` with ``u(+-1) = 0``, ``u`` independent of ``x``, solved by
    Chebyshev collocation through ``ChebyshevDirichletProblem`` (``sigma = 0``) on the wall grid.
Design order
    None (spectral): the measure integrates trigonometric polynomials of degree below ``n_x`` in ``x``
    and polynomials of degree ``n_y`` in ``y`` exactly; the Poiseuille solution is a quadratic and is
    exact at round-off for every ``n_y >= 2``.
AD modes
    The grid has no array leaves. ``PoiseuilleChannel.solve`` is linear in ``dpdx``; ``jvp`` and
    ``vjp_implicit`` w.r.t. the forcing go through the injected ``AbstractLinearSolver``.
Invariants
    Measures positive and summing to ``2 L_x``; ``u(+-1) = 0`` exactly; every ``x`` row of the
    Poiseuille field is identical.
Limitations
    Only ``"node"`` points; ``y`` fixed to ``[-1, 1]``; ``x`` starts at 0. The Fourier-Chebyshev
    differentiation of a channel flow solver is out of scope (Orr-Sommerfeld lives in its own module).

References
----------
- L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.interfaces import AbstractGrid, AbstractLinearSolver, Location
from cfdlab.grids.chebyshev import ChebyshevGrid
from cfdlab.spectral.chebyshev import ChebyshevDirichletProblem

__all__ = ["FourierChebyshevGrid", "PoiseuilleChannel"]


class FourierChebyshevGrid(AbstractGrid):
    """Final. Periodic Fourier ``x`` (``nx`` points) by Chebyshev Gauss-Lobatto ``y`` (``ny + 1`` nodes).

    Parameters
    ----------
    nx : int
        Even number of periodic points in ``x``, at least 4.
    ny : int
        Number of Chebyshev intervals in ``y`` (``ny + 1`` nodes), at least 2.
    length_x : float
        Positive period in ``x``.

    Raises
    ------
    ValueError
        If ``nx`` is odd or below 4, ``ny < 2`` or ``length_x <= 0``.

    Notes
    -----
    ``x_i = i L_x / n_x``, ``y_j = sin(pi (2 j - n_y) / (2 n_y))``; measure
    ``w_ij = (L_x / n_x) w^CC_j`` with the Clenshaw-Curtis weights ``w^CC`` of ``ChebyshevGrid``.

    References
    ----------
    - L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.

    Examples
    --------
    >>> g = FourierChebyshevGrid(4, 2, 2.0)
    >>> g.coordinates("node").shape
    (4, 3, 2)
    >>> float(g.measure("node").sum())
    4.0
    """

    shape: tuple[int, ...] = eqx.field(static=True)
    length_x: float = eqx.field(static=True)
    halo: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)

    def __init__(self, nx: int, ny: int, length_x: float | int) -> None:
        self.shape = (int(nx), int(ny))
        self.length_x = float(length_x)
        self.halo = 0
        self.ndim = 2

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        nx, ny = self.shape
        if nx % 2 != 0 or nx < 4:
            raise ValueError(f"nx must be even and >= 4, got nx={nx}")
        if ny < 2:
            raise ValueError(f"ny must be >= 2, got ny={ny}")
        if not self.length_x > 0.0:
            raise ValueError(f"length_x must be > 0, got length_x={self.length_x}")

    @staticmethod
    def _check_node(location: Location) -> None:
        if location != "node":
            raise ValueError(f"FourierChebyshevGrid holds 'node' points only, got location {location!r}")

    def wall_grid(self) -> ChebyshevGrid:
        """Return the one-dimensional Chebyshev factor ``ChebyshevGrid((ny,), (-1,), (1,))``.

        Returns
        -------
        ChebyshevGrid
            The wall-normal grid.
        """
        return ChebyshevGrid(shape=(self.shape[1],), lower=(-1.0,), upper=(1.0,))

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return the node coordinates.

        Parameters
        ----------
        location : Location
            Must be ``"node"``.

        Returns
        -------
        Array of shape ``(nx, ny + 1, 2)``
            ``(x_i, y_j)`` with ``x`` along axis 0 and ``y`` along axis 1.

        Raises
        ------
        ValueError
            If ``location != "node"``.
        """
        self._check_node(location)
        nx, ny = self.shape
        y = self.wall_grid().coordinates("node")[:, 0]
        x = jnp.arange(nx, dtype=y.dtype) * (self.length_x / nx)
        xx = jnp.broadcast_to(x[:, None], (nx, ny + 1))
        yy = jnp.broadcast_to(y[None, :], (nx, ny + 1))
        return jnp.stack([xx, yy], axis=-1)

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Return the node measures ``(L_x / n_x)`` times the Clenshaw-Curtis weights.

        Parameters
        ----------
        location : Location
            Must be ``"node"``.

        Returns
        -------
        Array of shape ``(nx, ny + 1)``
            Positive weights summing to ``2 L_x``.

        Raises
        ------
        ValueError
            If ``location != "node"``.
        """
        self._check_node(location)
        nx, ny = self.shape
        w = (self.length_x / nx) * self.wall_grid().measure("node")
        return jnp.broadcast_to(w[None, :], (nx, ny + 1))


class PoiseuilleChannel(eqx.Module):
    """Final, plain. Plane Poiseuille flow ``nu u'' = dpdx``, ``u(+-1) = 0``, ``u`` independent of ``x``.

    Parameters
    ----------
    grid : FourierChebyshevGrid
        Channel grid.
    nu : float
        Positive kinematic viscosity (static).

    Raises
    ------
    ValueError
        If ``nu <= 0``.

    Notes
    -----
    Collocation of ``u'' = dpdx / nu`` on the interior wall nodes with homogeneous Dirichlet ends
    (``ChebyshevDirichletProblem``, ``sigma = 0``); the exact solution
    ``u = dpdx (y^2 - 1) / (2 nu)`` is a quadratic, so the collocation solution equals it up to
    round-off of the solve. The profile is broadcast over the ``nx`` periodic points.

    References
    ----------
    - L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.
    - D. Gottlieb, S. A. Orszag, Numerical Analysis of Spectral Methods, SIAM, 1977,
      doi:10.1137/1.9781611970425.

    Examples
    --------
    >>> from cfdlab.linalg.dense import DenseLU
    >>> ch = PoiseuilleChannel(FourierChebyshevGrid(4, 2, 1.0), 0.5)
    >>> [round(float(v), 12) for v in ch.solve(-1.0, DenseLU(throw=True))[0]]
    [0.0, 1.0, 0.0]
    """

    grid: FourierChebyshevGrid
    nu: float = eqx.field(static=True)

    def __init__(self, grid: FourierChebyshevGrid, nu: float | int) -> None:
        self.grid = grid
        self.nu = float(nu)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not self.nu > 0.0:
            raise ValueError(f"nu must be > 0, got nu={self.nu}")

    def solve(self, dpdx: ScalarLike, solver: AbstractLinearSolver) -> Float[Array, "nx ny1"]:
        """Return the Poiseuille velocity at every node.

        Parameters
        ----------
        dpdx : float or scalar array
            Mean pressure gradient (forcing); a traced scalar is differentiable.
        solver : AbstractLinearSolver
            Injected linear solver (for example ``DenseLU``).

        Returns
        -------
        Array of shape ``(nx, ny + 1)``
            ``u(x_i, y_j)`` in the floating dtype of ``dpdx`` (the default float for Python numbers).
        """
        nx, ny = self.grid.shape
        rhs = jnp.asarray(dpdx) / self.nu
        rhs = rhs.astype(jnp.result_type(rhs, float))
        f = jnp.full((ny + 1,), rhs, dtype=rhs.dtype)
        u = ChebyshevDirichletProblem(self.grid.wall_grid(), 0.0).solve(f, solver)
        return jnp.broadcast_to(u[None, :], (nx, ny + 1))

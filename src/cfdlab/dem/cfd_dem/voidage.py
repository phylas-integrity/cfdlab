r"""Void fraction of unresolved CFD-DEM by kernel deposition: ``eps = 1 - S(V_p)`` at cells and faces.

Discretization: each particle slot is a marker of a Phase 05 ``LagrangianBody`` wrapping the particle container,
with unit marker weights (the weights are ``active``), and its volume ``V_p`` (``ParticleContainer.volumes``) is
spread with ``cfdlab.ibm.transfer.spread`` and a Phase 05 delta kernel:

.. math::

    \varepsilon(x) = 1 - \sum_p V_p \, \delta_h(x - x_p), \qquad
    \delta_h(x) = \prod_d \frac{1}{h_d} \phi\Big(\frac{x_d}{h_d}\Big),

on the cell centres and on each MAC face set of a ``StaggeredGrid``. The same kernel then serves the drag
interpolation ``J`` and spreading ``S`` of ``cfdlab.dem.cfd_dem.unresolved``, so the void fraction and the momentum
exchange are exactly consistent (contract decision 8).

Design order: not applicable (a deposition operator; the kernel moments make it second order for smooth particle
densities, Peskin 2002).

AD modes: linear in ``V_p``; differentiable in the particle positions because the kernels are ``C^1`` (the stencil
indices are piecewise constant). Forward and reverse mode, ``jit`` and ``vmap`` are supported; no AD mode is
declared for CFD-DEM rows.

Invariants: ``sum_x (1 - eps) prod(h) = sum_p V_p`` over every point set on a periodic grid (partition of unity of
the kernel, to round-off) and ``eps <= 1`` exactly (nonnegative kernels). ``eps > 0`` is not guaranteed:
``VoidFraction.underflow`` reports ``eps < eps_min`` as a scalar flag that callers OR into a sticky state flag,
checked outside ``jit`` by ``check_void_fraction``.

Limitations: the grid and particle dimensions must agree; on a wall axis a stencil that leaves the grid is a
runtime error of ``spread``; no smoothing beyond the kernel width, so particles larger than a cell give strongly
peaked (possibly negative) ``eps``.

References
----------
- Peskin, C. S. (2002). The immersed boundary method. Acta Numerica 11, 479-517. doi:10.1017/S0962492902000077
- Anderson, T. B. and Jackson, R. (1967). A fluid mechanical description of fluidized beds. Ind. Eng. Chem.
  Fundam. 6, 527-539. doi:10.1021/i160024a007
- Zhou, Z. Y., Kuang, S. B., Chu, K. W. and Yu, A. B. (2010). Discrete particle simulation of particle-fluid flow:
  model formulations and their applicability. J. Fluid Mech. 661, 482-510. doi:10.1017/S002211201000306X
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

from cfdlab.core.interfaces import Location
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.kernels import AbstractDeltaKernel
from cfdlab.ibm.transfer import LagrangianBody, spread
from cfdlab.particles.container import ParticleContainer

__all__ = ["VoidFraction", "check_void_fraction"]


def _body(particles: ParticleContainer) -> LagrangianBody:
    """Wrap the particle slots as markers with unit weights on active slots."""
    weights = jnp.where(particles.active, 1.0, 0.0).astype(particles.positions.dtype)
    return LagrangianBody(markers=particles, weights=weights, velocity=particles.velocities)


class VoidFraction(eqx.Module):
    r"""Final. Void fraction ``eps = 1 - S(V_p)`` by kernel deposition of the particle volumes.

    Parameters
    ----------
    kernel : AbstractDeltaKernel
        Phase 05 one-dimensional delta kernel ``phi`` (for example ``Peskin4`` or ``Roma3``).
    eps_min : float
        Underflow threshold in ``(0, 1)``.

    Raises
    ------
    ValueError
        If ``eps_min`` is outside ``(0, 1)``.

    Notes
    -----
    .. math::

        \varepsilon(x) = 1 - \sum_p V_p \prod_d \frac{1}{h_d} \phi\Big(\frac{x_d - x_{p,d}}{h_d}\Big),
        \qquad \sum_x (1 - \varepsilon(x)) \prod_d h_d = \sum_p V_p.

    Inactive slots contribute nothing.

    References
    ----------
    - Peskin, C. S. (2002). doi:10.1017/S0962492902000077

    Examples
    --------
    >>> from cfdlab.ibm.kernels import Peskin4
    >>> from cfdlab.particles.container import add_particles, empty_container
    >>> g = StaggeredGrid(shape=(4, 4, 4), lower=(0.0,) * 3, upper=(1.0,) * 3, periodic=(True,) * 3, halo=1)
    >>> x = jnp.full((1, 3), 0.375)
    >>> p = add_particles(empty_container(2, 3, jnp.float64), x, 0 * x, jnp.full(1, 1.0 / 64), jnp.ones(1, bool))
    >>> float(VoidFraction(kernel=Peskin4(), eps_min=0.05).cells(p, g)[1, 1, 1])
    0.875
    """

    kernel: AbstractDeltaKernel
    eps_min: float = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate the underflow threshold."""
        if not 0.0 < self.eps_min < 1.0:
            raise ValueError(f"eps_min must be in (0, 1), got {self.eps_min}")

    def _field(self, particles: ParticleContainer, grid: StaggeredGrid, location: Location) -> Float[Array, "..."]:
        values = jnp.where(particles.active, particles.volumes, jnp.zeros_like(particles.volumes))
        deposit = spread(values, _body(particles), self.kernel, grid, location).data[..., 0]
        return 1.0 - deposit

    def cells(self, particles: ParticleContainer, grid: StaggeredGrid) -> Float[Array, "nx ny nz"]:
        """Return ``eps`` at the cell centres.

        Parameters
        ----------
        particles : ParticleContainer
            Particle positions, volumes ``V_p`` and active mask.
        grid : StaggeredGrid
            Target grid of the same dimension as the particles.

        Returns
        -------
        Array of the cell shape of ``grid``
            ``1 - S(V_p)``, dtype of ``particles.volumes``.
        """
        return self._field(particles, grid, "cell")

    def faces(self, particles: ParticleContainer, grid: StaggeredGrid) -> tuple[Float[Array, "..."], ...]:
        """Return ``eps`` on each MAC face set ``face0``, ``face1``, ... of ``grid``.

        Parameters
        ----------
        particles : ParticleContainer
            Particle positions, volumes ``V_p`` and active mask.
        grid : StaggeredGrid
            Target grid of the same dimension as the particles.

        Returns
        -------
        tuple of Arrays
            One array per axis ``d`` with the shape of the ``face{d}`` point set.
        """
        locs: tuple[Location, ...] = ("face0", "face1", "face2")
        return tuple(self._field(particles, grid, loc) for loc in locs[: grid.ndim])

    def underflow(self, eps_cells: Float[Array, "..."]) -> Bool[Array, ""]:
        """Return the scalar flag ``any(eps < eps_min)``.

        Parameters
        ----------
        eps_cells : Array
            Void fraction at the cell centres.

        Returns
        -------
        Bool array of shape ``()``
            True if any cell is below ``eps_min``.
        """
        return jnp.any(eps_cells < self.eps_min)


def check_void_fraction(eps_cells: Float[Array, "..."], eps_min: float) -> None:
    """Raise RuntimeError naming the cell of smallest ``eps`` if any ``eps < eps_min`` (outside ``jit``).

    Parameters
    ----------
    eps_cells : Array
        Concrete void fraction at the cell centres.
    eps_min : float
        Underflow threshold (``VoidFraction.eps_min``).

    Raises
    ------
    RuntimeError
        If some cell has ``eps < eps_min``; the message names the cell index and its value.

    Examples
    --------
    >>> check_void_fraction(jnp.ones((2, 2, 2)), 0.05)
    """
    eps = np.asarray(eps_cells)
    if bool(np.any(eps < eps_min)):
        cell = tuple(int(i) for i in np.unravel_index(int(np.argmin(eps)), eps.shape))
        raise RuntimeError(
            f"void fraction underflow: eps = {float(eps[cell]):.6g} < eps_min = {eps_min} at cell {cell}; "
            "particles are too large or too densely packed for the grid"
        )

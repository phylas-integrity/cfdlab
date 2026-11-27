"""Diagnostics of MAC and Boussinesq states: kinetic energy, enstrophy, wall Nusselt number, centerline profiles.

Discretization: every observable holds its model (dependency injection: ``AbstractObservable.__call__`` receives
only the state) and reads the velocity through ``model.velocity``, so MAC states ``(u_0, u_1)`` and Boussinesq
states ``(u_0, u_1, T)`` both work.

- ``KineticEnergy``: ``E = <u, u>_W / 2`` with the face inner product of contract section 2.2 (weight ``prod h``
  on unknown faces, zero on boundary-data faces).
- ``Enstrophy``: ``sum_d sum_k prod(h) |delta_k u_d|^2`` with the two-point differences of the viscous operator
  on the BC-padded velocity (``cfdlab.incompressible.convection.mac_enstrophy``); on periodic axes
  ``<u, L u>_W = -enstrophy``.
- ``WallNusselt``: the scheme-consistent conductive flux into the fluid through one wall,
  ``Nu = sum_j (T_ghost - T_0)/h_n prod(h_t)`` over the wall cells, the face flux of the cell Laplacian (the flux
  the finite-volume energy equation uses); with the order-2 Dirichlet closure ``T_ghost = 2 T_wall - T_0`` this
  is ``sum (T_wall - T_0)/(h_n/2) h_t``. For unit temperature difference and unit wall length it is the mean
  Nusselt number of the wall (positive at a hot wall, negative at a cold wall).
- ``CenterlineProfile``: the face slice ``u_c[..., index along axis, ...]`` of one velocity component; for even
  ``n`` the cavity centerlines ``x = 0.5`` (``u``) and ``y = 0.5`` (``v``) are exact face lines of the normal
  component (Ghia, Ghia and Shin 1982 layout).

Design order: second order (the operators of the model); the Nusselt flux is first order at the wall for a
general profile and exact for the conduction state.

AD modes: not claimed (forward-only diagnostics, contract section 8); the bodies are plain ``jax.numpy`` and
differentiate, but no AD test is registered.

Invariants: ``E`` and the enstrophy are non-negative and invariant under periodic shifts; the conduction state
has ``Nu = 1`` at the hot wall and ``-1`` at the cold wall; adiabatic walls carry zero flux.

Limitations: 2D models of this package; uniform spacing; ``WallNusselt`` needs a ``BoussinesqMAC`` and a wall
(non-periodic) axis; the observables import no ``cfdlab.ibm`` module (contract section 7; the immersed-body force
is ``cfdlab.ibm.direct_forcing.ImmersedForce``).

References
----------
- Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). Fully conservative higher order finite
  difference schemes for incompressible flow. J. Comput. Phys. 143, 90-124. doi:10.1006/jcph.1998.5962
- Ghia, U., Ghia, K. N. and Shin, C. T. (1982). High-Re solutions for incompressible flow using the
  Navier-Stokes equations and a multigrid method. J. Comput. Phys. 48, 387-411. doi:10.1016/0021-9991(82)90058-4
- Ouertatani, N., Ben Cheikh, N., Ben Beya, B. and Lili, T. (2008). Numerical simulation of two-dimensional
  Rayleigh-Benard convection in an enclosure. C. R. Mecanique 336, 464-470. doi:10.1016/j.crme.2008.02.004
"""

import math
from typing import Any, ClassVar, Literal

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, PyTree, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractObservable, Field, Params
from cfdlab.incompressible.base import AbstractProjectionModel
from cfdlab.incompressible.boussinesq import BoussinesqMAC
from cfdlab.incompressible.convection import mac_enstrophy
from cfdlab.incompressible.mac_model import MACNavierStokes

__all__ = ["CenterlineProfile", "Enstrophy", "KineticEnergy", "WallNusselt"]

_FACES = ("face0", "face1", "face2")


class KineticEnergy(AbstractObservable):
    """Final. Kinetic energy ``E = <u, u>_W / 2`` of the velocity of a MAC or Boussinesq state.

    Parameters
    ----------
    model : AbstractProjectionModel
        Model supplying ``velocity`` and the projection's face inner product.

    Notes
    -----
    ``<a, b>_W = sum_d sum_{unknown faces} (prod_k h_k) a_d b_d`` (contract section 2.2).

    References
    ----------
    - Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). doi:10.1006/jcph.1998.5962

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.incompressible.mac_model import make_mac
    >>> m = make_mac(shape=(4, 4), upper=(1.0, 1.0))
    >>> float(KineticEnergy(model=m)((jnp.ones((4, 4)), jnp.zeros((4, 4))), 0.0, {}))
    0.5
    """

    name: ClassVar[str] = "kinetic_energy"
    units: ClassVar[str] = "1"
    model: AbstractProjectionModel[Any]

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Scalar:
        """Return ``E`` of the state.

        Parameters
        ----------
        s : PyTree
            Model state.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Physical parameters (unused).

        Returns
        -------
        Array of shape ()
            Kinetic energy in the velocity dtype.
        """
        u = self.model.velocity(s)
        return 0.5 * self.model.projection.inner(u, u)


class Enstrophy(AbstractObservable):
    """Final. Discrete enstrophy ``sum_d sum_k prod(h) |delta_k u_d|^2`` of the BC-padded velocity.

    Parameters
    ----------
    model : MACNavierStokes or BoussinesqMAC
        Model supplying ``velocity``, the grid and the velocity boundary condition ``bc``.

    Notes
    -----
    The differences are those of the viscous operator (``mac_enstrophy``); on periodic axes
    ``<u, L u>_W = -enstrophy``, so the MAC energy budget's dissipation is ``-nu`` times this value.

    References
    ----------
    - Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). doi:10.1006/jcph.1998.5962

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.incompressible.mac_model import make_mac
    >>> m = make_mac(shape=(4, 4), upper=(1.0, 1.0))
    >>> float(Enstrophy(model=m)((jnp.ones((4, 4)), jnp.zeros((4, 4))), 0.0, {}))
    0.0
    """

    name: ClassVar[str] = "enstrophy"
    units: ClassVar[str] = "1"
    model: MACNavierStokes | BoussinesqMAC

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Scalar:
        """Return the enstrophy of the state.

        Parameters
        ----------
        s : PyTree
            Model state.
        t : ScalarLike
            Time of the boundary data.
        params : PyTree
            Boundary-data parameters.

        Returns
        -------
        Array of shape ()
            Non-negative enstrophy in the velocity dtype.
        """
        m = self.model
        return mac_enstrophy(m.bc.pad_velocity(m.velocity(s), m.grid, t, params), m.grid)


class WallNusselt(AbstractObservable):
    r"""Final. Scheme-consistent conductive heat flux into the fluid through one wall of a Boussinesq state.

    Parameters
    ----------
    model : BoussinesqMAC
        Model supplying the grid and the temperature boundary condition.
    wall : {"low", "high"}
        Static. Wall side on ``axis``.
    axis : int
        Static. Wall-normal axis, a non-periodic axis of the grid.

    Raises
    ------
    ValueError
        At construction if ``axis`` is not an axis of the grid or is periodic.

    Notes
    -----
    .. math::

        Nu = \sum_{j \in \text{wall cells}} \frac{T_{\text{ghost}, j} - T_{0, j}}{h_n} \prod_{t \ne n} h_t
           = \sum_j \frac{T_{\text{wall}, j} - T_{0, j}}{h_n / 2} \prod_{t \ne n} h_t \quad (\text{order-2 closure}),

    the face flux of the cell Laplacian at the wall (the flux the finite-volume energy equation uses).

    References
    ----------
    - Ouertatani, N., Ben Cheikh, N., Ben Beya, B. and Lili, T. (2008). doi:10.1016/j.crme.2008.02.004

    Examples
    --------
    >>> from cfdlab.incompressible.boussinesq import conduction_state, make_boussinesq
    >>> m = make_boussinesq(shape=(8, 8))
    >>> s = conduction_state(m, {})
    >>> round(float(WallNusselt(model=m, wall="low", axis=1)(s, 0.0, {})), 6)
    1.0
    """

    name: ClassVar[str] = "wall_nusselt"
    units: ClassVar[str] = "1"
    model: BoussinesqMAC
    wall: Literal["low", "high"] = eqx.field(static=True)
    axis: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the wall axis."""
        grid = self.model.grid
        if not 0 <= self.axis < grid.ndim:
            raise ValueError(f"axis must be in [0, {grid.ndim}), got {self.axis}")
        if grid.periodic[self.axis]:
            raise ValueError(f"axis {self.axis} is periodic and has no wall")

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Scalar:
        """Return the wall heat flux ``Nu`` of the state.

        Parameters
        ----------
        s : tuple of Array
            Boussinesq state ``(u_0, u_1, T)``.
        t : ScalarLike
            Time of the temperature boundary data.
        params : PyTree
            Boundary-data parameters.

        Returns
        -------
        Array of shape ()
            Flux into the fluid, dtype of ``T``.
        """
        grid, n, halo = self.model.grid, self.axis, self.model.grid.halo
        temp = s[-1]
        tp = self.model.temperature_bc.pad(Field(temp[..., None], grid, "cell", ("T",)), t, params)[..., 0]
        inner = [slice(halo, -halo)] * grid.ndim
        ghost_i, first_i = (halo - 1, halo) if self.wall == "low" else (-halo, -halo - 1)
        ghost = tp[tuple(ghost_i if k == n else inner[k] for k in range(grid.ndim))]
        first = tp[tuple(first_i if k == n else inner[k] for k in range(grid.ndim))]
        h_t = math.prod(h for k, h in enumerate(grid.spacing) if k != n)
        return jnp.sum((ghost - first) / grid.spacing[n]) * h_t


class CenterlineProfile(AbstractObservable):
    """Final. One velocity component on a face line: ``u_c`` at ``index`` along ``axis`` (cavity centerlines).

    Parameters
    ----------
    model : MACNavierStokes or BoussinesqMAC
        Model supplying ``velocity`` and the grid.
    component : int
        Static. Velocity component ``c``.
    axis : int
        Static. Axis along which the face set of ``c`` is sliced.
    index : int
        Static. Point index along ``axis`` of the face set ``face{c}`` (``n // 2`` with ``axis == c`` and even
        ``n`` is the exact centerline of a box).

    Raises
    ------
    ValueError
        At construction if ``component`` or ``axis`` is not an axis of the grid, or ``index`` is out of range.

    Notes
    -----
    The profile runs over the remaining axis (2D); ``points`` returns its coordinates.

    References
    ----------
    - Ghia, U., Ghia, K. N. and Shin, C. T. (1982). doi:10.1016/0021-9991(82)90058-4

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.incompressible.boussinesq import make_boussinesq
    >>> m = make_boussinesq(shape=(4, 4))
    >>> p = CenterlineProfile(model=m, component=0, axis=0, index=2)
    >>> p.points()[:, 0].tolist()
    [0.5, 0.5, 0.5, 0.5]
    """

    name: ClassVar[str] = "centerline_profile"
    units: ClassVar[str] = "1"
    model: MACNavierStokes | BoussinesqMAC
    component: int = eqx.field(static=True)
    axis: int = eqx.field(static=True)
    index: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the component, axis and index."""
        ndim = self.model.grid.ndim
        if not 0 <= self.component < ndim:
            raise ValueError(f"component must be in [0, {ndim}), got {self.component}")
        if not 0 <= self.axis < ndim:
            raise ValueError(f"axis must be in [0, {ndim}), got {self.axis}")
        count = self.model.grid.coordinates(_FACES[self.component]).shape[self.axis]
        if not 0 <= self.index < count:
            raise ValueError(f"index must be in [0, {count}) for face{self.component} along axis {self.axis}")

    def _slice(self) -> tuple[slice | int, ...]:
        return (slice(None),) * self.axis + (self.index,)

    def points(self) -> Float[Array, "n ndim"]:
        """Return the coordinates of the profile points.

        Returns
        -------
        Array of shape ``(n, ndim)``
            Face coordinates of ``face{component}`` on the line, in the grid's float dtype.
        """
        return self.model.grid.coordinates(_FACES[self.component])[self._slice()]

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return the profile values.

        Parameters
        ----------
        s : PyTree
            Model state.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Physical parameters (unused).

        Returns
        -------
        Array of shape ``(n,)``
            ``u_c`` on the line, dtype of the velocity.
        """
        return self.model.velocity(s)[self.component][self._slice()]

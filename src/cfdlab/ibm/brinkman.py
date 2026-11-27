"""Brinkman volume penalization of a solid region on MAC face velocities.

Discretization: pointwise on the faces. With the face mask ``chi_d`` (1 in the solid, 0 in the fluid) and the
solid velocity ``u_s`` the body force on component ``d`` is

``f_d = -chi_d (u_d - u_{s,d}) / eta``,  ``eta = params["eta"]`` (the permeability, Angot, Bruneau and Fabrie 1999),

split as ``f = linear_part(u) + affine_part(t)`` with ``linear_part = -chi u / eta`` and
``affine_part = chi u_s / eta``. The term is linear in ``u`` and stiff for small ``eta``, so
``implicit = True``: MAC models put it into ``implicit_linear`` and ``implicit_affine``. The face mask of a
level set ``phi`` is ``chi = 1`` where ``phi(x_face) < 0`` (solid) and 0 elsewhere (``phi = 0`` is fluid).

Design order: not applicable (pointwise term). Angot et al. (1999) show that the penalized solution converges
to the no-slip solution as ``O(eta^(1/2))`` in the fluid (boundary layer of width ``sqrt(nu eta)``; P05-C14).

AD modes: linear in ``u`` and ``u_s``, smooth in ``eta > 0``; forward and reverse mode exact. The mask is a
step function of the level set and is not differentiated (static geometry stored as array leaves).

Invariants: the force vanishes identically on fluid faces; with ``u = u_s`` in the solid it vanishes everywhere.

Limitations: the mask is the sharp indicator on face points (no smoothing); the class holds no grid, so face
shapes are checked against the mask (construction: solid velocity; call: velocity).

References
----------
- Angot, P., Bruneau, C.-H. and Fabrie, P. (1999). A penalization method to take into account obstacles in
  incompressible viscous flows. Numerische Mathematik 81, 497-520. doi:10.1007/s002110050401
"""

from collections.abc import Callable

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.interfaces import Location, Params
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.base import AbstractForcing, MACState

__all__ = ["BrinkmanPenalization", "mask_from_level_set"]

_FACES: tuple[Location, ...] = ("face0", "face1", "face2")


def _check_faces(name: str, faces: MACState, mask: MACState) -> None:
    """Raise ValueError unless ``faces`` has the components and shapes of ``mask``."""
    if len(faces) != len(mask):
        raise ValueError(f"{name} has {len(faces)} components but the mask has {len(mask)} components")
    for d, (a, m) in enumerate(zip(faces, mask, strict=True)):
        if tuple(a.shape) != tuple(m.shape):
            raise ValueError(f"{name}[{d}] has shape {tuple(a.shape)} but the mask face{d} has shape {tuple(m.shape)}")


def _eta(params: Params, like: Array) -> Float[Array, ""]:
    """``params["eta"]`` as a 0-d array in the dtype of ``like``."""
    return jnp.asarray(params["eta"]).astype(like.dtype)


class BrinkmanPenalization(AbstractForcing):
    r"""Final. Brinkman penalization ``f = -chi (u - u_s) / eta`` (Angot, Bruneau and Fabrie 1999).

    Parameters
    ----------
    mask : tuple of Array
        ``chi`` on every face of each component (1 solid, 0 fluid), e.g. from ``mask_from_level_set``.
    solid_velocity : tuple of Array
        ``u_s`` on the same faces.

    Raises
    ------
    ValueError
        At construction if ``solid_velocity`` does not have the components and face shapes of ``mask``; in
        ``__call__`` and ``linear_part`` if the velocity does not.

    Notes
    -----
    .. math::

        f_d(u) = -\frac{\chi_d (u_d - u_{s,d})}{\eta}, \qquad
        \text{linear part } -\frac{\chi_d u_d}{\eta}, \qquad \text{affine part } \frac{\chi_d u_{s,d}}{\eta}.

    ``implicit`` is ``True`` (the term is linear in ``u`` and stiff as ``eta -> 0``).

    References
    ----------
    - Angot, P., Bruneau, C.-H. and Fabrie, P. (1999). doi:10.1007/s002110050401

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> b = BrinkmanPenalization(mask=(jnp.array([1.0, 0.0]),), solid_velocity=(jnp.array([0.5, 0.0]),))
    >>> [float(x) + 0.0 for x in b((jnp.array([1.0, 1.0]),), 0.0, {"eta": 0.5})[0]]  # + 0.0 drops the sign of -0.0
    [-1.0, 0.0]
    """

    implicit: bool = eqx.field(static=True, init=False, default=True)
    mask: MACState
    solid_velocity: MACState

    def __check_init__(self) -> None:
        """Validate that the solid velocity lives on the mask's faces (ValueError)."""
        _check_faces("solid_velocity", self.solid_velocity, self.mask)

    def __call__(self, u: MACState, t: ScalarLike, params: Params) -> MACState:
        """Return ``-chi (u - u_s) / eta`` per component.

        Parameters
        ----------
        u : tuple of Array
            Face velocity, shapes of ``mask``.
        t : ScalarLike
            Time (unused: the solid is fixed).
        params : PyTree
            ``params["eta"] > 0``, the penalization parameter.

        Returns
        -------
        tuple of Array
            Force per component, dtype of ``u``.

        Raises
        ------
        ValueError
            If ``u`` does not have the components and face shapes of ``mask``.
        """
        _check_faces("u", u, self.mask)
        eta = _eta(params, u[0])
        return tuple(-m * (a - s) / eta for a, m, s in zip(u, self.mask, self.solid_velocity, strict=True))

    def linear_part(self, u: MACState, params: Params) -> MACState:
        """Return the homogeneous linear part ``-chi u / eta``.

        Parameters
        ----------
        u : tuple of Array
            Face velocity, shapes of ``mask``.
        params : PyTree
            ``params["eta"]``.

        Returns
        -------
        tuple of Array
            ``-chi_d u_d / eta`` per component.

        Raises
        ------
        ValueError
            If ``u`` does not have the components and face shapes of ``mask``.
        """
        _check_faces("u", u, self.mask)
        eta = _eta(params, u[0])
        return tuple(-m * a / eta for a, m in zip(u, self.mask, strict=True))

    def affine_part(self, t: ScalarLike, params: Params) -> MACState:
        """Return ``f(0, t) = chi u_s / eta``.

        Parameters
        ----------
        t : ScalarLike
            Time (unused).
        params : PyTree
            ``params["eta"]``.

        Returns
        -------
        tuple of Array
            ``chi_d u_{s,d} / eta`` per component, dtype of ``solid_velocity``.
        """
        eta = _eta(params, self.solid_velocity[0])
        return tuple(m * s / eta for m, s in zip(self.mask, self.solid_velocity, strict=True))


def mask_from_level_set(
    grid: StaggeredGrid, level_set: Callable[[Float[Array, "*pts ndim"]], Float[Array, "*pts"]]
) -> MACState:
    """Return the face mask ``chi_d = 1`` where ``level_set(x_face) < 0`` (solid), else 0.

    Parameters
    ----------
    grid : StaggeredGrid
        MAC grid; component ``d`` lives on ``grid.coordinates(f"face{d}")``.
    level_set : callable
        Maps points of shape ``(*pts, ndim)`` to values of shape ``pts``; negative in the solid.

    Returns
    -------
    tuple of Array
        One mask per component, shape ``point_shape(grid, f"face{d}")``, dtype of the grid coordinates.

    Examples
    --------
    >>> g = StaggeredGrid(shape=(2, 4), lower=(0.0, -1.0), upper=(1.0, 1.0), periodic=(True, False), halo=1)
    >>> chi_u, chi_v = mask_from_level_set(g, lambda x: 0.5 - abs(x[..., 1]))
    >>> [float(c) for c in chi_u[0]], [float(c) for c in chi_v[0]]
    ([1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0, 1.0])
    """
    masks: list[Float[Array, ...]] = []
    for d in range(grid.ndim):
        x = grid.coordinates(_FACES[d])
        masks.append((level_set(x) < 0).astype(x.dtype))
    return tuple(masks)

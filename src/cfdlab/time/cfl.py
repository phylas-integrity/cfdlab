# why: partially Unknown jax.numpy signatures, see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""CFL controller: explicit time-step bounds from the advective CFL and diffusion-number limits.

Discretization: on a uniform grid with spacing ``h_d`` the advective bound is
``dt_a = cfl / max_pts sum_d |a_d| / h_d``, the forward-Euler stability limit of unsplit first-order
upwind at ``cfl = 1`` (Courant, Friedrichs and Lewy 1928), and the diffusive bound is
``dt_nu = number / (2 max_pts nu sum_d 1 / h_d^2)``, the forward-Euler limit of the 3-point second
difference at ``number = 1`` (von Neumann factor ``1 - 4 r sin^2(theta/2)`` with
``r = nu dt / h^2 = 1/2`` in 1D). ``CFLController`` returns ``min(dt_a, dt_nu)``; ``controlled_dt``
returns ``safety * model.max_stable_dt(s, params)``.

Design order: not applicable (closed-form bounds). ``dt_a = O(h)`` and ``dt_nu = O(h^2)``; the
controller switches from the advective to the diffusive regime at ``h* = 2 nu cfl / (number a)``
in 1D.

AD modes: forward and reverse; the bounds are pure ``jax.numpy`` (``abs``, ``sum``, ``max``,
division), differentiable away from ties of the maximum and of the minimum.

Invariants: the output is a scalar in the dtype of the input field (``cfl``, ``number``,
``safety`` and the spacings enter as weakly typed Python floats, so float32 stays float32). The
static configuration is checked at trace time: ``ValueError`` for ``cfl <= 0``, ``number <= 0``,
``len(spacing) != speed.shape[-1]`` (advective) or ``!= diffusivity.ndim`` (diffusive), and
``safety`` outside ``(0, 1]``.

Limitations: uniform spacing per axis (a plain tuple of positive values, a documented
precondition that is not checked); the bounds are forward-Euler style limits,
not method-specific stability regions (scale them with ``cfl`` or ``number``). A zero speed or
diffusivity field gives an infinite bound for that term. ``cfdlab.time.integrate`` keeps one fixed
``dt``: the controller is evaluated before ``integrate``; adaptive steps inside the scan are out of
scope.

References
----------
- Courant, R., Friedrichs, K. and Lewy, H., 1928, Ueber die partiellen Differenzengleichungen der
  mathematischen Physik, Math. Ann. 100, 32-74, doi:10.1007/BF01448839.
- Courant, R., Friedrichs, K. and Lewy, H., 1967, On the partial difference equations of
  mathematical physics, IBM J. Res. Dev. 11, 215-234, doi:10.1147/rd.112.0215 (English
  translation).
"""

from typing import TYPE_CHECKING, Any, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar

from cfdlab.core.interfaces import AbstractModel, Params

if TYPE_CHECKING:
    # jaxtyping.PyTree is deliberately opaque to static checkers (same pattern as core.interfaces).
    PyTree: TypeAlias = Any
else:
    from jaxtyping import PyTree

__all__ = ["CFLController", "advective_dt", "controlled_dt", "diffusive_dt"]


def _check_positive(value: float, name: str) -> None:
    """Raise ``ValueError`` unless ``value > 0`` (NaN fails)."""
    if not value > 0.0:
        raise ValueError(f"{name} must be > 0, got {value}")


def _check_spacing(spacing: tuple[float | int, ...], ndim: int, what: str) -> None:
    """Raise ``ValueError`` unless ``len(spacing) == ndim``."""
    if len(spacing) != ndim:
        raise ValueError(f"len(spacing) = {len(spacing)} must equal {what} = {ndim}")


def advective_dt(speed: Float[Array, "*pts ndim"], spacing: tuple[float | int, ...], cfl: float) -> Scalar:
    """Return the advective CFL bound ``cfl / max_pts sum_d |a_d| / h_d``.

    Parameters
    ----------
    speed : Array of shape ``(*pts, ndim)``
        Advection velocity (characteristic speeds) at each point.
    spacing : tuple of float
        Grid spacing ``h_d`` per axis, ``len(spacing) == speed.shape[-1]`` (static).
    cfl : float
        Courant number, ``> 0`` (static).

    Returns
    -------
    Scalar
        Time-step bound in the dtype of ``speed`` (``inf`` for a zero speed field).

    Raises
    ------
    ValueError
        If ``cfl <= 0`` or ``len(spacing) != speed.shape[-1]``.

    Notes
    -----
    ``dt = cfl / max_pts sum_d |a_d| / h_d``. At ``cfl = 1`` this is the forward-Euler stability limit
    of unsplit first-order upwind: in 1D the amplification factor ``1 - nu (1 - e^{-i theta})`` with
    ``nu = |a| dt / h`` satisfies ``|G| <= 1`` exactly for ``nu <= 1`` (Courant, Friedrichs and Lewy
    1928). The bound scales as ``h``.
    """
    _check_positive(cfl, "cfl")
    _check_spacing(spacing, speed.shape[-1], "speed.shape[-1]")
    h = jnp.asarray(spacing, speed.dtype)
    rate = jnp.sum(jnp.abs(speed) / h, axis=-1)
    return cfl / jnp.max(rate)


def diffusive_dt(diffusivity: Float[Array, "*pts"], spacing: tuple[float | int, ...], number: float) -> Scalar:
    """Return the diffusive bound ``number / (2 max_pts nu sum_d 1 / h_d^2)``.

    Parameters
    ----------
    diffusivity : Array of shape ``(*pts)``
        Diffusivity ``nu >= 0`` at each point; ``diffusivity.ndim == len(spacing)``.
    spacing : tuple of float
        Grid spacing ``h_d`` per axis (static).
    number : float
        Diffusion number, ``> 0`` (static).

    Returns
    -------
    Scalar
        Time-step bound in the dtype of ``diffusivity`` (``inf`` for a zero field).

    Raises
    ------
    ValueError
        If ``number <= 0`` or ``len(spacing) != diffusivity.ndim``.

    Notes
    -----
    ``dt = number / (2 max nu sum_d 1 / h_d^2)``. At ``number = 1`` forward Euler with the 3-point
    second difference in each direction is stable: the amplification factor
    ``1 - 4 sum_d r_d sin^2(theta_d / 2)``, ``r_d = nu dt / h_d^2``, lies in ``[-1, 1]``. In 2D with
    ``h_1 = h_2 = h`` the bound is ``h^2 / (4 nu)``; it scales as ``h^2``.
    """
    _check_positive(number, "number")
    _check_spacing(spacing, diffusivity.ndim, "diffusivity.ndim")
    inv_h2 = sum(1.0 / (float(h) * float(h)) for h in spacing)
    return number / (2.0 * inv_h2 * jnp.max(diffusivity))


class CFLController(eqx.Module):
    """Final. Explicit time step ``min(advective_dt, diffusive_dt)`` for advection-diffusion.

    Parameters
    ----------
    cfl : float
        Courant number of the advective bound, ``> 0`` (static).
    diffusion_number : float
        Diffusion number of the diffusive bound, ``> 0`` (static).

    Raises
    ------
    ValueError
        If ``cfl <= 0`` or ``diffusion_number <= 0`` (construction), or if the spacing length does
        not match the fields (call).

    Notes
    -----
    ``dt = min(cfl / max sum_d |a_d|/h_d, diffusion_number / (2 max nu sum_d 1/h_d^2))``. In 1D with
    constant ``a`` and ``nu`` the advective term is active for ``h > h* = 2 nu cfl /
    (diffusion_number a)`` (``dt = O(h)``) and the diffusive term below it (``dt = O(h^2)``).
    """

    cfl: float = eqx.field(static=True)
    diffusion_number: float = eqx.field(static=True)

    def __init__(self, cfl: float | int, diffusion_number: float | int) -> None:
        self.cfl = float(cfl)
        self.diffusion_number = float(diffusion_number)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        _check_positive(self.cfl, "cfl")
        _check_positive(self.diffusion_number, "diffusion_number")

    def __call__(
        self, speed: Float[Array, "*pts ndim"], diffusivity: Float[Array, "*pts"], spacing: tuple[float | int, ...]
    ) -> Scalar:
        """Return ``min(advective_dt(speed, spacing, cfl), diffusive_dt(diffusivity, spacing, number))``.

        Parameters
        ----------
        speed : Array of shape ``(*pts, ndim)``
            Advection velocity at each point.
        diffusivity : Array of shape ``(*pts)``
            Diffusivity at each point.
        spacing : tuple of float
            Grid spacing per axis, length ``ndim`` (static).

        Returns
        -------
        Scalar
            The smaller of the two bounds, in the promoted dtype of ``speed`` and ``diffusivity``.

        Raises
        ------
        ValueError
            If ``len(spacing) != speed.shape[-1]`` or ``len(spacing) != diffusivity.ndim``.
        """
        dt_a = advective_dt(speed, spacing, self.cfl)
        dt_nu = diffusive_dt(diffusivity, spacing, self.diffusion_number)
        return jnp.minimum(dt_a, dt_nu)


def controlled_dt(model: AbstractModel[Any], s: PyTree, params: Params, safety: float) -> Scalar:
    """Return ``safety * model.max_stable_dt(s, params)``.

    Parameters
    ----------
    model : AbstractModel
        Model whose ``max_stable_dt`` gives the stability bound at ``s``.
    s : PyTree
        Model state.
    params : PyTree
        Physical parameters.
    safety : float
        Safety factor in ``(0, 1]`` (static).

    Returns
    -------
    Scalar
        Time step, in the dtype returned by ``model.max_stable_dt``.

    Raises
    ------
    ValueError
        If ``safety`` is not in ``(0, 1]``.

    Notes
    -----
    ``dt = safety * max_stable_dt``; the model owns the bound (CFL and diffusion limits of its own
    discretization, the ``AbstractModel.max_stable_dt`` contract).
    """
    if not 0.0 < safety <= 1.0:
        raise ValueError(f"safety must be in (0, 1], got {safety}")
    return safety * jnp.asarray(model.max_stable_dt(s, params))

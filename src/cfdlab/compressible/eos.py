"""Equation of state of an ideal gas and the conservative/primitive maps in one to three space dimensions.

Discretization
    None: pointwise thermodynamics. ``IdealGas`` gives ``p = (gamma - 1) rho e``, ``e = p/((gamma - 1) rho)``,
    ``c^2 = gamma p/rho`` and ``T = p/(rho R)``. ``conserved_to_primitive`` maps ``(rho, m_1..m_D, E)`` to
    ``(rho, v_1..v_D, p)`` with ``v = m/rho``, ``e = (E - sum_d m_d v_d / 2)/rho``, ``p = eos.pressure(rho, e)``;
    ``primitive_to_conserved`` maps back with ``m = rho v`` and ``E = rho eos.internal_energy(rho, p) +
    rho sum_d v_d^2 / 2``. Both act on a trailing axis of length ``D + 2``, ``D`` in 1..3.

Design order
    Not applicable (pointwise algebra); every quantity is exact up to round-off.

AD modes
    ``jvp`` and ``vjp``: pure ``jax.numpy`` arithmetic, smooth on admissible states (``rho > 0``, ``p > 0``).

Invariants
    The two maps are inverse bijections on admissible states; ``cp - cv = R``; the sound speed satisfies
    ``c^2 = (dp/drho)_e + (p/rho^2)(dp/de)_rho`` (Gibbs relation at constant entropy).

Limitations
    Constant ``gamma`` and ``R`` (calorically perfect gas); no vacuum states.

References
----------
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., chapters 1 and 3.
  doi:10.1007/b79761
"""

import abc

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

__all__ = ["AbstractEOS", "IdealGas", "conserved_to_primitive", "primitive_to_conserved"]

_NCOMP = (3, 4, 5)


class AbstractEOS(eqx.Module):
    """Abstract. A thermodynamic equation of state in terms of density, specific internal energy and pressure."""

    @abc.abstractmethod
    def pressure(self, rho: Float[Array, "*pts"], e: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return the pressure ``p(rho, e)`` (``e`` the specific internal energy)."""

    @abc.abstractmethod
    def internal_energy(self, rho: Float[Array, "*pts"], p: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return the specific internal energy ``e(rho, p)``."""

    @abc.abstractmethod
    def sound_speed_sq(self, rho: Float[Array, "*pts"], p: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return the squared sound speed ``c^2 = (dp/drho)_s``."""

    @abc.abstractmethod
    def temperature(self, rho: Float[Array, "*pts"], p: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return the temperature ``T(rho, p)``."""


class IdealGas(AbstractEOS):
    """Final. Calorically perfect ideal gas.

    Parameters
    ----------
    gamma : float
        Ratio of specific heats, ``> 1``.
    gas_constant : float
        Specific gas constant ``R > 0``.

    Raises
    ------
    ValueError
        If ``gamma <= 1`` or ``gas_constant <= 0``.

    Notes
    -----
    ``p = (gamma - 1) rho e``, ``e = p/((gamma - 1) rho)``, ``c^2 = gamma p/rho``, ``T = p/(rho R)``,
    ``cv = R/(gamma - 1)``, ``cp = gamma R/(gamma - 1)`` (Toro 2009, chapter 1).

    References
    ----------
    - Toro (2009), chapter 1. doi:10.1007/b79761

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> float(IdealGas(1.4, 1.0).temperature(jnp.array(2.0), jnp.array(3.0)))
    1.5
    """

    gamma: float = eqx.field(static=True)
    gas_constant: float = eqx.field(static=True)

    def __init__(self, gamma: float | int, gas_constant: float | int) -> None:
        self.gamma = float(gamma)
        self.gas_constant = float(gas_constant)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not self.gamma > 1.0:
            raise ValueError(f"IdealGas gamma must be > 1, got {self.gamma}")
        if not self.gas_constant > 0.0:
            raise ValueError(f"IdealGas gas_constant must be > 0, got {self.gas_constant}")

    @property
    def cv(self) -> float:
        """Return the specific heat at constant volume ``R/(gamma - 1)``."""
        return self.gas_constant / (self.gamma - 1.0)

    @property
    def cp(self) -> float:
        """Return the specific heat at constant pressure ``gamma R/(gamma - 1)``."""
        return self.gamma * self.gas_constant / (self.gamma - 1.0)

    def pressure(self, rho: Float[Array, "*pts"], e: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``p = (gamma - 1) rho e``."""
        return (self.gamma - 1.0) * rho * e

    def internal_energy(self, rho: Float[Array, "*pts"], p: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``e = p/((gamma - 1) rho)``."""
        return p / ((self.gamma - 1.0) * rho)

    def sound_speed_sq(self, rho: Float[Array, "*pts"], p: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``c^2 = gamma p/rho``."""
        return self.gamma * p / rho

    def temperature(self, rho: Float[Array, "*pts"], p: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``T = p/(rho R)``."""
        return p / (rho * self.gas_constant)


def _check_ncomp(name: str, n: int) -> None:
    if n not in _NCOMP:
        raise ValueError(f"{name}: trailing axis length must be D + 2 in {_NCOMP} (D = 1, 2, 3), got {n}")


def conserved_to_primitive(eos: AbstractEOS, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
    """Map conserved ``(rho, m_1..m_D, E)`` to primitive ``(rho, v_1..v_D, p)``.

    Parameters
    ----------
    eos : AbstractEOS
        Equation of state.
    u : array of shape ``(*pts, D + 2)``
        Conserved variables, ``D`` in 1..3.

    Returns
    -------
    array of shape ``(*pts, D + 2)``
        Primitive variables.

    Raises
    ------
    ValueError
        If the trailing axis length is not in ``(3, 4, 5)``.

    Notes
    -----
    ``v = m/rho``, ``e = (E - sum_d m_d v_d / 2)/rho``, ``p = eos.pressure(rho, e)`` (Toro 2009, chapter 3).

    References
    ----------
    - Toro (2009), chapter 3. doi:10.1007/b79761
    """
    _check_ncomp("conserved_to_primitive", u.shape[-1])
    rho = u[..., :1]
    v = u[..., 1:-1] / rho
    e = (u[..., -1] - 0.5 * jnp.sum(u[..., 1:-1] * v, axis=-1)) / u[..., 0]
    p = eos.pressure(u[..., 0], e)
    return jnp.concatenate([rho, v, p[..., None]], axis=-1)


def primitive_to_conserved(eos: AbstractEOS, w: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
    """Map primitive ``(rho, v_1..v_D, p)`` to conserved ``(rho, m_1..m_D, E)``.

    Parameters
    ----------
    eos : AbstractEOS
        Equation of state.
    w : array of shape ``(*pts, D + 2)``
        Primitive variables, ``D`` in 1..3.

    Returns
    -------
    array of shape ``(*pts, D + 2)``
        Conserved variables.

    Raises
    ------
    ValueError
        If the trailing axis length is not in ``(3, 4, 5)``.

    Notes
    -----
    ``m = rho v``, ``E = rho eos.internal_energy(rho, p) + rho sum_d v_d^2 / 2`` (Toro 2009, chapter 3).

    References
    ----------
    - Toro (2009), chapter 3. doi:10.1007/b79761
    """
    _check_ncomp("primitive_to_conserved", w.shape[-1])
    rho = w[..., :1]
    v = w[..., 1:-1]
    r = w[..., 0]
    e_tot = r * eos.internal_energy(r, w[..., -1]) + 0.5 * r * jnp.sum(v * v, axis=-1)
    return jnp.concatenate([rho, rho * v, e_tot[..., None]], axis=-1)

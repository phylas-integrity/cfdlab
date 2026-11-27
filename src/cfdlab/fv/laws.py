"""Hyperbolic conservation laws in one space dimension: linear advection, Burgers, ideal-gas Euler.

Discretization
    None: a law supplies the pointwise physical flux ``f(u)`` of ``u_t + f(u)_x = 0``, its
    characteristic speeds, the Roe linearization (averaged eigenvalues, wave strengths and right
    eigenvectors with ``u_R - u_L = sum_k alpha_k r_k``), the primitive-variable map, the parts that
    must stay positive and a convex entropy. Every method acts on arrays of shape ``(*pts, ncomp)``
    and broadcasts over the leading axes.

Design order
    Not applicable (pointwise algebra); every quantity is exact up to round-off.

AD modes
    ``jvp`` and ``vjp``: pure ``jax.numpy`` arithmetic, smooth on admissible states (``rho > 0`` and
    ``p > 0`` for Euler). The Burgers Roe speed is the closed form ``(u_L + u_R)/2`` with no division,
    so derivatives stay finite at ``u_L = u_R``.

Invariants
    Roe property ``A~ (u_R - u_L) = f(u_R) - f(u_L)`` with ``A~ = R diag(lam~) R^{-1}``; eigenvalues
    ascending; the primitive map is a bijection on admissible states; ``entropy`` is convex.

Limitations
    Ideal gas only (constant ``gamma``); no vacuum states; the Euler entropy needs ``rho, p > 0``.

References
----------
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed.
  doi:10.1007/b79761
- LeVeque, R. J. (2002). Finite Volume Methods for Hyperbolic Problems. doi:10.1017/CBO9780511791253
- Roe, P. L. (1981). Approximate Riemann solvers, parameter vectors, and difference schemes.
  doi:10.1016/0021-9991(81)90128-5
- Tadmor, E. (1987). The numerical viscosity of entropy stable schemes for systems of conservation
  laws. doi:10.1090/S0025-5718-1987-0890255-3
"""

import abc
from typing import TYPE_CHECKING, ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

# No `from __future__ import annotations`: Equinox reads AbstractClassVar from evaluated
# annotations only (docs/decisions/interfaces.md).
if TYPE_CHECKING:
    from typing import ClassVar as AbstractClassVar
else:
    from equinox import AbstractClassVar

__all__ = [
    "AbstractConservationLaw",
    "AbstractGasDynamicsLaw",
    "Burgers",
    "Euler1D",
    "LinearAdvection",
    "RoeEigensystem",
]


class RoeEigensystem(eqx.Module):
    """Final. Roe linearization of a law between two states (plain data).

    Parameters
    ----------
    lam : array of shape ``(*pts, ncomp)``
        Roe-averaged eigenvalues, ascending.
    alpha : array of shape ``(*pts, ncomp)``
        Wave strengths: ``u_R - u_L = sum_k alpha_k r_k``.
    r : array of shape ``(*pts, ncomp, ncomp)``
        Right eigenvectors, ``r[..., k, :]`` belongs to ``lam[..., k]``.
    """

    lam: Float[Array, "*pts ncomp"]
    alpha: Float[Array, "*pts ncomp"]
    r: Float[Array, "*pts ncomp ncomp"]


class AbstractConservationLaw(eqx.Module):
    """Abstract. A hyperbolic conservation law ``u_t + f(u)_x = 0`` with ``ncomp`` components.

    Class attributes ``ncomp``, ``names`` and ``genuinely_nonlinear`` (one flag per characteristic
    field, in ascending eigenvalue order) are fixed by each final law.
    """

    ncomp: AbstractClassVar[int]
    names: AbstractClassVar[tuple[str, ...]]
    genuinely_nonlinear: AbstractClassVar[tuple[bool, ...]]

    @abc.abstractmethod
    def flux(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return the physical flux ``f(u)``."""

    @abc.abstractmethod
    def eigenvalues(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return the eigenvalues of the flux Jacobian ``df/du``, ascending."""

    @abc.abstractmethod
    def roe(self, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]) -> RoeEigensystem:
        """Return the Roe linearization between ``u_l`` and ``u_r``."""

    @abc.abstractmethod
    def to_primitive(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Map conservative to primitive variables."""

    @abc.abstractmethod
    def from_primitive(self, w: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Map primitive to conservative variables."""

    @abc.abstractmethod
    def positive_parts(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts npos"]:
        """Return the quantities that must stay positive (shape ``(*pts, 0)`` if there are none)."""

    @abc.abstractmethod
    def entropy(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]:
        """Return the convex entropy ``eta(u)``."""


class AbstractGasDynamicsLaw(AbstractConservationLaw):
    """Abstract. A gas-dynamics law with state ``(rho, m_n, m_t..., E)``.

    Density, normal momentum, zero or more transverse momenta (passively advected) and total energy, in that
    order; the transverse slice ``u[..., 2:-1]`` is empty for ``Euler1D``. ``HLLC`` accepts any such law
    (Toro 2009, chapter 10, HLLC in multiple dimensions; docs/design/phase-04.md section 4.1).

    References
    ----------
    - Toro (2009), chapters 3 and 10. doi:10.1007/b79761
    """

    @abc.abstractmethod
    def pressure(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]:
        """Return the pressure ``p(u)``."""


class LinearAdvection(AbstractConservationLaw):
    """Final. Linear advection ``u_t + a u_x = 0``.

    Parameters
    ----------
    a : float
        Advection speed; nonzero (its sign selects the upwind side).

    Raises
    ------
    ValueError
        If ``a == 0``.

    Notes
    -----
    ``f = a u``, ``lam = a``; Roe: ``lam~ = a``, ``alpha = u_R - u_L``, ``r = 1``. The field is
    linearly degenerate. Primitive equals conservative; no positive parts; ``eta = u^2/2``.

    References
    ----------
    - LeVeque (2002), chapter 2. doi:10.1017/CBO9780511791253

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> float(LinearAdvection(2.0).flux(jnp.array([3.0]))[0])
    6.0
    """

    ncomp: ClassVar[int] = 1
    names: ClassVar[tuple[str, ...]] = ("u",)
    genuinely_nonlinear: ClassVar[tuple[bool, ...]] = (False,)
    a: float = eqx.field(static=True)

    def __init__(self, a: float | int) -> None:
        self.a = float(a)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.a == 0.0:
            raise ValueError("LinearAdvection speed a must be nonzero (a == 0 has no upwind direction)")

    def flux(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``f(u) = a u``."""
        return self.a * u

    def eigenvalues(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``lam = a``."""
        return jnp.full_like(u, self.a)

    def roe(self, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]) -> RoeEigensystem:
        """Return ``lam~ = a``, ``alpha = u_R - u_L``, ``r = 1``."""
        return RoeEigensystem(lam=jnp.full_like(u_l, self.a), alpha=u_r - u_l, r=jnp.ones_like(u_l)[..., None])

    def to_primitive(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``u`` (primitive equals conservative)."""
        return u

    def from_primitive(self, w: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``w`` (primitive equals conservative)."""
        return w

    def positive_parts(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts npos"]:
        """Return an empty array of shape ``(*pts, 0)``."""
        return u[..., :0]

    def entropy(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]:
        """Return ``eta = u^2/2``."""
        return 0.5 * u[..., 0] ** 2


class Burgers(AbstractConservationLaw):
    """Final. Inviscid Burgers equation ``u_t + (u^2/2)_x = 0``.

    Notes
    -----
    ``f = u^2/2``, ``lam = u``; Roe (Murman) speed ``lam~ = (u_L + u_R)/2``, which satisfies
    ``lam~ (u_R - u_L) = f(u_R) - f(u_L)`` exactly; ``r = 1``. The field is genuinely nonlinear.
    Primitive equals conservative; no positive parts; ``eta = u^2/2``.

    References
    ----------
    - LeVeque (2002), chapter 11. doi:10.1017/CBO9780511791253

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> float(Burgers().flux(jnp.array([3.0]))[0])
    4.5
    """

    ncomp: ClassVar[int] = 1
    names: ClassVar[tuple[str, ...]] = ("u",)
    genuinely_nonlinear: ClassVar[tuple[bool, ...]] = (True,)

    def flux(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``f(u) = u^2/2``."""
        return 0.5 * u * u

    def eigenvalues(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``lam = u``."""
        return u

    def roe(self, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]) -> RoeEigensystem:
        """Return ``lam~ = (u_L + u_R)/2``, ``alpha = u_R - u_L``, ``r = 1``."""
        return RoeEigensystem(lam=0.5 * (u_l + u_r), alpha=u_r - u_l, r=jnp.ones_like(u_l)[..., None])

    def to_primitive(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``u`` (primitive equals conservative)."""
        return u

    def from_primitive(self, w: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``w`` (primitive equals conservative)."""
        return w

    def positive_parts(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts npos"]:
        """Return an empty array of shape ``(*pts, 0)``."""
        return u[..., :0]

    def entropy(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]:
        """Return ``eta = u^2/2``."""
        return 0.5 * u[..., 0] ** 2


class Euler1D(AbstractGasDynamicsLaw):
    """Final. One-dimensional Euler equations of an ideal gas.

    Parameters
    ----------
    gamma : float
        Ratio of specific heats, ``> 1``.

    Raises
    ------
    ValueError
        If ``gamma <= 1``.

    Notes
    -----
    Conservative ``u = (rho, m, E)``, primitive ``w = (rho, v, p)`` with ``v = m/rho`` and
    ``p = (gamma - 1)(E - m^2/(2 rho))``; ``f = (m, m^2/rho + p, (E + p) m/rho)``; eigenvalues
    ``v - c, v, v + c`` with ``c = sqrt(gamma p/rho)``; ``genuinely_nonlinear = (True, False, True)``
    (Toro 2009, chapters 2 and 3).

    Roe averages (Roe 1981; Toro 2009, chapter 11) with ``s_K = sqrt(rho_K)``:
    ``v~ = (s_L v_L + s_R v_R)/(s_L + s_R)``, ``H~`` likewise from ``H = (E + p)/rho``,
    ``c~ = sqrt((gamma - 1)(H~ - v~^2/2))``; eigenvectors ``r_1 = (1, v~ - c~, H~ - v~ c~)``,
    ``r_2 = (1, v~, v~^2/2)``, ``r_3 = (1, v~ + c~, H~ + v~ c~)``; wave strengths, with
    ``d = u_R - u_L``:

    ``alpha_2 = (gamma - 1)/c~^2 (d_1 (H~ - v~^2) + v~ d_2 - d_3)``,
    ``alpha_1 = (d_1 (v~ + c~) - d_2 - c~ alpha_2)/(2 c~)``, ``alpha_3 = d_1 - alpha_1 - alpha_2``.

    Positive parts ``(rho, p)``. Entropy ``eta = -rho s/(gamma - 1)`` with ``s = log(p rho^-gamma)``
    (Tadmor 1987), convex on admissible states.

    References
    ----------
    - Toro (2009), chapters 3 and 11. doi:10.1007/b79761
    - Roe (1981). doi:10.1016/0021-9991(81)90128-5
    - Tadmor (1987). doi:10.1090/S0025-5718-1987-0890255-3

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> law = Euler1D(1.4)
    >>> float(law.pressure(jnp.array([1.0, 0.0, 2.5])))
    1.0
    """

    ncomp: ClassVar[int] = 3
    names: ClassVar[tuple[str, ...]] = ("rho", "m", "E")
    genuinely_nonlinear: ClassVar[tuple[bool, ...]] = (True, False, True)
    gamma: float = eqx.field(static=True)

    def __init__(self, gamma: float | int) -> None:
        self.gamma = float(gamma)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not self.gamma > 1.0:
            raise ValueError(f"Euler1D gamma must be > 1, got {self.gamma}")

    def pressure(self, u: Float[Array, "*pts 3"]) -> Float[Array, "*pts"]:
        """Return ``p = (gamma - 1)(E - m^2/(2 rho))``."""
        rho, m, e = u[..., 0], u[..., 1], u[..., 2]
        return (self.gamma - 1.0) * (e - 0.5 * m * m / rho)

    def sound_speed(self, u: Float[Array, "*pts 3"]) -> Float[Array, "*pts"]:
        """Return ``c = sqrt(gamma p/rho)``."""
        return jnp.sqrt(self.gamma * self.pressure(u) / u[..., 0])

    def flux(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``f = (m, m^2/rho + p, (E + p) m/rho)``."""
        rho, m, e = u[..., 0], u[..., 1], u[..., 2]
        p = self.pressure(u)
        v = m / rho
        return jnp.stack([m, m * v + p, (e + p) * v], axis=-1)

    def eigenvalues(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``(v - c, v, v + c)``."""
        v = u[..., 1] / u[..., 0]
        c = self.sound_speed(u)
        return jnp.stack([v - c, v, v + c], axis=-1)

    def roe(self, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]) -> RoeEigensystem:
        """Return the Roe eigensystem of Roe (1981) and Toro (2009), chapter 11."""
        g1 = self.gamma - 1.0
        sl, sr = jnp.sqrt(u_l[..., 0]), jnp.sqrt(u_r[..., 0])
        hl = (u_l[..., 2] + self.pressure(u_l)) / u_l[..., 0]
        hr = (u_r[..., 2] + self.pressure(u_r)) / u_r[..., 0]
        vl, vr = u_l[..., 1] / u_l[..., 0], u_r[..., 1] / u_r[..., 0]
        v = (sl * vl + sr * vr) / (sl + sr)
        h = (sl * hl + sr * hr) / (sl + sr)
        c = jnp.sqrt(g1 * (h - 0.5 * v * v))
        d = u_r - u_l
        d1, d2, d3 = d[..., 0], d[..., 1], d[..., 2]
        a2 = g1 / (c * c) * (d1 * (h - v * v) + v * d2 - d3)
        a1 = (d1 * (v + c) - d2 - c * a2) / (2.0 * c)
        a3 = d1 - a1 - a2
        one = jnp.ones_like(v)
        r1 = jnp.stack([one, v - c, h - v * c], axis=-1)
        r2 = jnp.stack([one, v, 0.5 * v * v], axis=-1)
        r3 = jnp.stack([one, v + c, h + v * c], axis=-1)
        return RoeEigensystem(
            lam=jnp.stack([v - c, v, v + c], axis=-1),
            alpha=jnp.stack([a1, a2, a3], axis=-1),
            r=jnp.stack([r1, r2, r3], axis=-2),
        )

    def to_primitive(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``(rho, v, p)``."""
        return jnp.stack([u[..., 0], u[..., 1] / u[..., 0], self.pressure(u)], axis=-1)

    def from_primitive(self, w: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``(rho, rho v, p/(gamma - 1) + rho v^2/2)``."""
        rho, v, p = w[..., 0], w[..., 1], w[..., 2]
        return jnp.stack([rho, rho * v, p / (self.gamma - 1.0) + 0.5 * rho * v * v], axis=-1)

    def positive_parts(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts npos"]:
        """Return ``(rho, p)``."""
        return jnp.stack([u[..., 0], self.pressure(u)], axis=-1)

    def entropy(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]:
        """Return ``eta = -rho s/(gamma - 1)``, ``s = log p - gamma log rho``."""
        rho = u[..., 0]
        s = jnp.log(self.pressure(u)) - self.gamma * jnp.log(rho)
        return -rho * s / (self.gamma - 1.0)

"""Slope limiters for MUSCL reconstruction: minmod, van Leer, superbee, monotonized central (MC).

Discretization
    Each limiter has two equivalent forms. The Sweby form ``phi(r)`` of the ratio of consecutive
    differences ``r = b/a`` (Sweby 1984), and the division-free slope form used by MUSCL,
    ``slope(a, b)`` with ``a = u_i - u_{i-1}`` and ``b = u_{i+1} - u_i``, which is zero unless
    ``a b > 0`` and satisfies ``slope(a, b) = phi(b/a) a`` for ``a != 0``:

    - minmod: ``phi = max(0, min(1, r))``, ``slope = sign(a) min(|a|, |b|)``;
    - van Leer: ``phi = (r + |r|)/(1 + |r|)``, ``slope = 2 a b/(a + b)``;
    - superbee: ``phi = max(0, min(2r, 1), min(r, 2))``,
      ``slope = sign(a) max(min(2|a|, |b|), min(|a|, 2|b|))``;
    - MC: ``phi = max(0, min(2r, (1 + r)/2, 2))``, ``slope = sign(a) min(2|a|, |a + b|/2, 2|b|)``.

Design order
    ``phi(1) = 1`` for every limiter, so MUSCL with any of them is second order on smooth monotone
    data; the limiters clip to first order at extrema.

AD modes
    ``jvp`` and ``vjp``, piecewise: ``min``, ``max``, ``abs`` and the sign switch are kinks (the
    functions are continuous and piecewise smooth). The van Leer quotient uses the double-``where``
    pattern (a safe denominator in the untaken branch), so reverse-mode cotangents stay finite at
    ``a b = 0``. The test ``a b > 0`` is evaluated from the signs of ``a`` and ``b``, so it cannot
    underflow for tiny differences (a product of two differences near ``1e-158`` is zero in float64).

Invariants
    Every ``phi`` lies in the second-order TVD region of Sweby (1984): ``phi(r) = 0`` for ``r <= 0``,
    ``max(0, min(r, 1)) <= phi(r) <= max(0, min(2r, 1), min(r, 2))`` and ``phi <= min(2r, 2)``. The
    slopes are symmetric, ``slope(a, b) = slope(b, a)``.

Limitations
    Scalar, component-wise limiting only (no characteristic limiting); no TVB modification. XLA on
    CPU flushes subnormal floats to zero, so differences below the smallest normal float act as 0.

References
----------
- van Leer, B. (1974). Towards the ultimate conservative difference scheme. II. Monotonicity and
  conservation combined in a second-order scheme. doi:10.1016/0021-9991(74)90019-9
- van Leer, B. (1977). Towards the ultimate conservative difference scheme. IV. A new approach to
  numerical convection. doi:10.1016/0021-9991(77)90095-X
- Roe, P. L. (1986). Characteristic-based schemes for the Euler equations.
  doi:10.1146/annurev.fl.18.010186.002005
- Sweby, P. K. (1984). High resolution schemes using flux limiters for hyperbolic conservation laws.
  doi:10.1137/0721062
"""

import abc

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

__all__ = ["MC", "AbstractLimiter", "Minmod", "Superbee", "VanLeer"]


def _same_sign(a: Float[Array, "*pts"], b: Float[Array, "*pts"]) -> Bool[Array, "*pts"]:
    """Return the mask ``a b > 0`` from the signs, so that tiny differences cannot underflow the product."""
    return jnp.sign(a) * jnp.sign(b) > 0.0


class AbstractLimiter(eqx.Module):
    """Abstract. A slope limiter in Sweby form ``phi(r)`` and division-free slope form ``slope(a, b)``."""

    @abc.abstractmethod
    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return the Sweby limiter function ``phi(r)``."""

    @abc.abstractmethod
    def slope(self, a: Float[Array, "*pts"], b: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return the limited slope of backward difference ``a`` and forward difference ``b``."""


class Minmod(AbstractLimiter):
    """Final. Minmod limiter (Roe 1986).

    Notes
    -----
    ``phi(r) = max(0, min(1, r))``; ``slope(a, b) = sign(a) min(|a|, |b|)`` if ``a b > 0``, else 0.

    References
    ----------
    - Roe (1986). doi:10.1146/annurev.fl.18.010186.002005

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> float(Minmod().slope(jnp.array(1.0), jnp.array(2.0)))
    1.0
    """

    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``max(0, min(1, r))``."""
        return jnp.maximum(0.0, jnp.minimum(1.0, r))

    def slope(self, a: Float[Array, "*pts"], b: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``sign(a) min(|a|, |b|)`` where ``a b > 0``, else 0."""
        s = jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b))
        return jnp.where(_same_sign(a, b), s, jnp.zeros_like(s))


class VanLeer(AbstractLimiter):
    """Final. Van Leer's smooth (harmonic) limiter (van Leer 1974).

    Notes
    -----
    ``phi(r) = (r + |r|)/(1 + |r|)``; ``slope(a, b) = 2 a b/(a + b)`` if ``a b > 0``, else 0. The
    denominator ``a + b`` is replaced by 1 in the untaken branch (double ``where``), so reverse mode
    never sees ``0/0``.

    References
    ----------
    - van Leer (1974). doi:10.1016/0021-9991(74)90019-9

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> float(VanLeer().slope(jnp.array(1.0), jnp.array(3.0)))
    1.5
    """

    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``(r + |r|)/(1 + |r|)``."""
        return (r + jnp.abs(r)) / (1.0 + jnp.abs(r))

    def slope(self, a: Float[Array, "*pts"], b: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``2 a b/(a + b)`` where ``a b > 0``, else 0."""
        pos = _same_sign(a, b)
        den = jnp.where(pos, a + b, jnp.ones_like(a))
        q = jnp.where(pos, b, jnp.zeros_like(b)) / den  # in (0, 1) where taken: no underflow of a b
        return jnp.where(pos, 2.0 * a * q, jnp.zeros_like(q))


class Superbee(AbstractLimiter):
    """Final. Roe's superbee limiter, the upper boundary of the Sweby region (Roe 1986).

    Notes
    -----
    ``phi(r) = max(0, min(2r, 1), min(r, 2))``;
    ``slope(a, b) = sign(a) max(min(2|a|, |b|), min(|a|, 2|b|))`` if ``a b > 0``, else 0.

    References
    ----------
    - Roe (1986). doi:10.1146/annurev.fl.18.010186.002005

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> float(Superbee().slope(jnp.array(1.0), jnp.array(2.0)))
    2.0
    """

    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``max(0, min(2r, 1), min(r, 2))``."""
        return jnp.maximum(0.0, jnp.maximum(jnp.minimum(2.0 * r, 1.0), jnp.minimum(r, 2.0)))

    def slope(self, a: Float[Array, "*pts"], b: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``sign(a) max(min(2|a|, |b|), min(|a|, 2|b|))`` where ``a b > 0``, else 0."""
        aa, bb = jnp.abs(a), jnp.abs(b)
        s = jnp.sign(a) * jnp.maximum(jnp.minimum(2.0 * aa, bb), jnp.minimum(aa, 2.0 * bb))
        return jnp.where(_same_sign(a, b), s, jnp.zeros_like(s))


class MC(AbstractLimiter):
    """Final. Monotonized central limiter (van Leer 1977).

    Notes
    -----
    ``phi(r) = max(0, min(2r, (1 + r)/2, 2))``;
    ``slope(a, b) = sign(a) min(2|a|, |a + b|/2, 2|b|)`` if ``a b > 0``, else 0.

    References
    ----------
    - van Leer (1977). doi:10.1016/0021-9991(77)90095-X

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> float(MC().slope(jnp.array(1.0), jnp.array(2.0)))
    1.5
    """

    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``max(0, min(2r, (1 + r)/2, 2))``."""
        return jnp.maximum(0.0, jnp.minimum(jnp.minimum(2.0 * r, 0.5 * (1.0 + r)), 2.0))

    def slope(self, a: Float[Array, "*pts"], b: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``sign(a) min(2|a|, |a + b|/2, 2|b|)`` where ``a b > 0``, else 0."""
        aa, bb = jnp.abs(a), jnp.abs(b)
        s = jnp.sign(a) * jnp.minimum(jnp.minimum(2.0 * aa, 0.5 * jnp.abs(a + b)), 2.0 * bb)
        return jnp.where(_same_sign(a, b), s, jnp.zeros_like(s))

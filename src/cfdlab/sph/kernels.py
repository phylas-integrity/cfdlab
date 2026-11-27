"""Radial SPH smoothing kernels: cubic spline (M4) in 1 to 3 dimensions and Wendland C2 in 2 and 3.

Discretization: a radial kernel ``W(r, h) = sigma_d w(q) / h^d`` of the pair distance ``r`` with ``q = r / h`` and
compact support ``q < 2`` (support radius ``2h``). The dimensionless shapes are the cubic spline (Monaghan 1992)
``w = 1 - 3/2 q^2 + 3/4 q^3`` on ``q < 1``, ``(2 - q)^3 / 4`` on ``1 <= q < 2``, and the Wendland C2 function
(Wendland 1995; Dehnen and Aly 2012) ``w = (1 - q/2)^4 (2q + 1)`` on ``q < 2``; both vanish for ``q >= 2``. The
normalizations ``sigma_d`` make ``int_{R^d} W = 1``: cubic ``2/3``, ``10/(7 pi)``, ``1/pi`` (d = 1, 2, 3), Wendland
``7/(4 pi)``, ``21/(16 pi)`` (d = 2, 3). The pair gradient is ``grad_i W_ij = W'(r_ij) x_ij / r_ij`` with value 0 at
``r_ij = 0``. ``lattice_moments`` evaluates the discrete moments of a kernel on a regular lattice, the consistency
diagnostic of SPH sums.

Design order: not applicable to a kernel. On a lattice of spacing ``dx`` the zeroth moment of the Wendland C2
kernel tends to 1 as ``O((dx/h)^(d+3))`` (Poisson summation with the Fourier decay of Wendland 1998); the 1D cubic
spline is the cubic B-spline of knot spacing ``h`` and sums exactly to 1 for integer ``h / dx``.

AD modes: ``W``, ``dWdr`` and ``grad`` are pure ``jnp`` and differentiable in forward and reverse mode. In ``r`` the
Wendland kernel is ``C^2`` and the cubic spline ``C^1`` with a piecewise-continuous second derivative (breakpoint
``q = 1``). Branches are selected with ``jnp.where`` on ``q``; ``grad`` evaluates the square root on a guarded
argument and divides by ``jnp.where(r > 0, r, 1)``, so no NaN reaches a gradient at ``r = 0``. ``lattice_moments``
is a setup diagnostic with no AD claim.

Invariants: ``W >= 0`` with ``W > 0`` exactly on ``q < 2`` and ``W = 0`` exactly on ``q >= 2``; ``W(x) = W(-x)`` and
``grad(-x) = -grad(x)`` bitwise; normalization ``int W = 1``.

Limitations: radial kernels only, fixed support ``2h``; Wendland C2 is defined in 2 and 3 dimensions only (the 1D
Wendland function of the same smoothness is a different polynomial); no kernel gradient correction.

References
----------
- Monaghan, J. J. (1992). Smoothed particle hydrodynamics. Annu. Rev. Astron. Astrophys. 30, 543-574.
  doi:10.1146/annurev.aa.30.090192.002551
- Monaghan, J. J. (2005). Smoothed particle hydrodynamics. Rep. Prog. Phys. 68, 1703-1759.
  doi:10.1088/0034-4885/68/8/R01
- Wendland, H. (1995). Piecewise polynomial, positive definite and compactly supported radial functions of minimal
  degree. Adv. Comput. Math. 4, 389-396. doi:10.1007/BF02123482
- Wendland, H. (1998). Error estimates for interpolation by compactly supported radial basis functions of minimal
  degree. J. Approx. Theory 93, 258-272. doi:10.1006/jath.1997.3137
- Dehnen, W. and Aly, H. (2012). Improving convergence in smoothed particle hydrodynamics simulations without
  pairing instability. Mon. Not. R. Astron. Soc. 425, 1068-1082. doi:10.1111/j.1365-2966.2012.21439.x
"""

import abc
import math
from typing import TYPE_CHECKING, ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, ScalarLike

# No `from __future__ import annotations`: Equinox detects AbstractVar/AbstractClassVar from evaluated annotations.
if TYPE_CHECKING:
    # pyright cannot see through eqx.AbstractVar / AbstractClassVar (pyright#4965); same pattern as cfdlab.ibm.kernels
    from typing import ClassVar as AbstractClassVar

    from equinox import AbstractVar
else:
    from equinox import AbstractClassVar, AbstractVar

__all__ = ["AbstractSPHKernel", "CubicSpline", "WendlandC2", "lattice_moments"]


class AbstractSPHKernel(eqx.Module):
    """Radial SPH kernel ``W(r, h) = sigma_d w(r / h) / h^d`` with support radius ``support * h``.

    Subclasses provide the dimensionless shape ``w``, its derivative ``dw`` and the normalization ``sigma``; the
    dimensional evaluations ``W``, ``dWdr`` and ``grad`` are concrete here and never overridden.
    """

    ndim: AbstractVar[int]
    support: AbstractClassVar[float]

    @abc.abstractmethod
    def w(self, q: Float[Array, "*p"]) -> Float[Array, "*p"]:
        """Dimensionless shape ``w(q)`` for ``q = r / h >= 0``.

        Parameters
        ----------
        q : Array of shape ``(*p,)``
            Normalized distances (nonnegative).

        Returns
        -------
        Array of shape ``(*p,)``
            ``w(q)``, same dtype as ``q``; exactly 0 for ``q >= 2``.
        """

    @abc.abstractmethod
    def dw(self, q: Float[Array, "*p"]) -> Float[Array, "*p"]:
        """Return the derivative ``dw/dq`` of the shape.

        Parameters
        ----------
        q : Array of shape ``(*p,)``
            Normalized distances (nonnegative).

        Returns
        -------
        Array of shape ``(*p,)``
            ``w'(q)``, same dtype as ``q``; exactly 0 for ``q >= 2``.
        """

    @abc.abstractmethod
    def sigma(self) -> float:
        """Return the normalization ``sigma_d`` with ``int_{R^d} sigma_d w(|x|) dx = 1``.

        Returns
        -------
        float
            The closed-form normalization for ``ndim``.
        """

    def W(self, r: Float[Array, "*p"], h: ScalarLike) -> Float[Array, "*p"]:
        r"""Kernel value ``W(r, h) = sigma_d w(r / h) / h^d``.

        Parameters
        ----------
        r : Array of shape ``(*p,)``
            Pair distances (nonnegative).
        h : scalar
            Smoothing length (positive).

        Returns
        -------
        Array of shape ``(*p,)``
            ``W``, same dtype as ``r``.

        Notes
        -----
        .. math:: W(r, h) = \frac{\sigma_d}{h^d} w\left(\frac{r}{h}\right)
        """
        return jnp.multiply(self.sigma() / h**self.ndim, self.w(r / h))

    def dWdr(self, r: Float[Array, "*p"], h: ScalarLike) -> Float[Array, "*p"]:
        r"""Radial derivative ``dW/dr = sigma_d w'(r / h) / h^(d+1)``.

        Parameters
        ----------
        r : Array of shape ``(*p,)``
            Pair distances (nonnegative).
        h : scalar
            Smoothing length (positive).

        Returns
        -------
        Array of shape ``(*p,)``
            ``dW/dr``, same dtype as ``r``.

        Notes
        -----
        .. math:: \frac{\partial W}{\partial r} = \frac{\sigma_d}{h^{d+1}} w'\left(\frac{r}{h}\right)
        """
        return jnp.multiply(self.sigma() / h ** (self.ndim + 1), self.dw(r / h))

    def grad(self, xij: Float[Array, "*p ndim"], h: ScalarLike) -> Float[Array, "*p ndim"]:
        r"""Pair gradient ``grad_i W_ij = W'(r_ij) x_ij / r_ij``, 0 at ``r_ij = 0``.

        Parameters
        ----------
        xij : Array of shape ``(*p, ndim)``
            Pair separations ``x_i - x_j``.
        h : scalar
            Smoothing length (positive).

        Returns
        -------
        Array of shape ``(*p, ndim)``
            The gradient with respect to ``x_i``, same dtype as ``xij``; ``grad(-x) = -grad(x)`` bitwise.

        Notes
        -----
        .. math:: \nabla_i W_{ij} = \frac{\partial W}{\partial r}(r_{ij}) \frac{x_{ij}}{r_{ij}}

        The square root is taken of ``jnp.where(r^2 > 0, r^2, 1)`` so that no NaN enters a derivative at ``r = 0``.
        """
        r2 = jnp.sum(xij * xij, axis=-1)
        pos = r2 > 0
        r = jnp.sqrt(jnp.where(pos, r2, jnp.ones_like(r2)))
        fac = jnp.where(pos, self.dWdr(r, h) / r, jnp.zeros_like(r2))
        return fac[..., None] * xij


class CubicSpline(AbstractSPHKernel):
    r"""Final. Cubic-spline (M4) kernel of Monaghan (1992) in 1 to 3 dimensions.

    Parameters
    ----------
    ndim : int
        Spatial dimension, 1 to 3.

    Raises
    ------
    ValueError
        If ``ndim`` is outside 1..3.

    Notes
    -----
    .. math::

        w(q) = \begin{cases}
        1 - \tfrac32 q^2 + \tfrac34 q^3, & 0 \le q < 1 \\
        \tfrac14 (2 - q)^3, & 1 \le q < 2 \\
        0, & q \ge 2
        \end{cases}, \qquad \sigma_d = \tfrac23, \tfrac{10}{7\pi}, \tfrac1\pi \ (d = 1, 2, 3)

    ``C^1`` in ``r`` with a jump of the second derivative at ``q = 1``.

    References
    ----------
    - Monaghan, J. J. (1992). doi:10.1146/annurev.aa.30.090192.002551

    Examples
    --------
    >>> float(CubicSpline(ndim=1).w(jnp.asarray(1.0)))
    0.25
    """

    ndim: int = eqx.field(static=True)
    support: ClassVar[float] = 2.0

    def __check_init__(self) -> None:
        """Validate ``ndim``."""
        if self.ndim not in (1, 2, 3):
            raise ValueError(f"ndim must be 1, 2 or 3 for CubicSpline, got {self.ndim}")

    def w(self, q: Float[Array, "*p"]) -> Float[Array, "*p"]:
        """Cubic-spline shape; see the class Notes.

        Parameters
        ----------
        q : Array of shape ``(*p,)``
            Normalized distances (nonnegative).

        Returns
        -------
        Array of shape ``(*p,)``
            ``w(q)``, same dtype as ``q``.
        """
        inner = 1.0 - 1.5 * q * q + 0.75 * q * q * q
        t = 2.0 - q
        outer = 0.25 * t * t * t
        return jnp.where(q < 1.0, inner, jnp.where(q < 2.0, outer, jnp.zeros_like(q)))

    def dw(self, q: Float[Array, "*p"]) -> Float[Array, "*p"]:
        """Return ``w'(q)``: ``-3q + 9/4 q^2`` (q < 1), ``-3/4 (2 - q)^2`` (1 <= q < 2).

        Parameters
        ----------
        q : Array of shape ``(*p,)``
            Normalized distances (nonnegative).

        Returns
        -------
        Array of shape ``(*p,)``
            ``w'(q)``, same dtype as ``q``.
        """
        inner = -3.0 * q + 2.25 * q * q
        t = 2.0 - q
        outer = -0.75 * t * t
        return jnp.where(q < 1.0, inner, jnp.where(q < 2.0, outer, jnp.zeros_like(q)))

    def sigma(self) -> float:
        """Return the normalization ``2/3``, ``10/(7 pi)``, ``1/pi`` for ``ndim`` 1, 2, 3.

        Returns
        -------
        float
            ``sigma_d``.
        """
        return {1: 2.0 / 3.0, 2: 10.0 / (7.0 * math.pi), 3: 1.0 / math.pi}[self.ndim]


class WendlandC2(AbstractSPHKernel):
    r"""Final. Wendland C2 kernel (Wendland 1995; Dehnen and Aly 2012) in 2 and 3 dimensions.

    Parameters
    ----------
    ndim : int
        Spatial dimension, 2 or 3.

    Raises
    ------
    ValueError
        If ``ndim`` is outside 2..3 (the 1D C2 Wendland function is a different polynomial).

    Notes
    -----
    .. math::

        w(q) = \left(1 - \tfrac q2\right)^4 (2q + 1) \ (0 \le q < 2), \quad 0 \ (q \ge 2), \qquad
        w'(q) = -5 q \left(1 - \tfrac q2\right)^3, \qquad \sigma_d = \tfrac{7}{4\pi}, \tfrac{21}{16\pi} \ (d = 2, 3)

    ``C^2`` in ``r`` (the shape is ``C^2`` at ``q = 2`` and even about ``q = 0``).

    References
    ----------
    - Wendland, H. (1995). doi:10.1007/BF02123482
    - Dehnen, W. and Aly, H. (2012). doi:10.1111/j.1365-2966.2012.21439.x

    Examples
    --------
    >>> float(WendlandC2(ndim=2).w(jnp.asarray(1.0)))
    0.1875
    """

    ndim: int = eqx.field(static=True)
    support: ClassVar[float] = 2.0

    def __check_init__(self) -> None:
        """Validate ``ndim``."""
        if self.ndim not in (2, 3):
            raise ValueError(f"ndim must be 2 or 3 for WendlandC2, got {self.ndim}")

    def w(self, q: Float[Array, "*p"]) -> Float[Array, "*p"]:
        """Wendland C2 shape; see the class Notes.

        Parameters
        ----------
        q : Array of shape ``(*p,)``
            Normalized distances (nonnegative).

        Returns
        -------
        Array of shape ``(*p,)``
            ``w(q)``, same dtype as ``q``.
        """
        t = 1.0 - 0.5 * q
        t2 = t * t
        return jnp.where(q < 2.0, t2 * t2 * (2.0 * q + 1.0), jnp.zeros_like(q))

    def dw(self, q: Float[Array, "*p"]) -> Float[Array, "*p"]:
        """Return ``w'(q) = -5 q (1 - q/2)^3`` on ``q < 2``.

        Parameters
        ----------
        q : Array of shape ``(*p,)``
            Normalized distances (nonnegative).

        Returns
        -------
        Array of shape ``(*p,)``
            ``w'(q)``, same dtype as ``q``.
        """
        t = 1.0 - 0.5 * q
        return jnp.where(q < 2.0, -5.0 * q * t * t * t, jnp.zeros_like(q))

    def sigma(self) -> float:
        """Return the normalization ``7/(4 pi)``, ``21/(16 pi)`` for ``ndim`` 2, 3.

        Returns
        -------
        float
            ``sigma_d``.
        """
        return {2: 7.0 / (4.0 * math.pi), 3: 21.0 / (16.0 * math.pi)}[self.ndim]


def lattice_moments(kernel: AbstractSPHKernel, dx: float, h: float, offset: Float[Array, " ndim"]) -> dict[str, Array]:
    r"""Discrete kernel moments on the regular lattice ``x_j = offset + dx k``, ``k`` in ``{-K..K}^d``.

    Parameters
    ----------
    kernel : AbstractSPHKernel
        Kernel to sum.
    dx : float
        Lattice spacing (positive).
    h : float
        Smoothing length (positive).
    offset : Array of shape ``(ndim,)``
        Position of the lattice point ``k = 0`` relative to the evaluation point at the origin.

    Returns
    -------
    dict of str to Array
        ``"m0"`` (scalar), ``"m1"`` (``(ndim,)``), ``"mg"`` (``(ndim, ndim)``), their summed-magnitude scales
        ``"m0_scale"``, ``"m1_scale"``, ``"mg_scale"`` (scalars, same dtype as ``offset``) and ``"n_support"`` (int32
        scalar, the number of lattice points with ``|x_j| < 2h``).

    Notes
    -----
    With ``K = ceil(2h / dx)`` the ``(2K + 1)^d`` lattice points cover the support:

    .. math::

        m_0 = \sum_j dx^d W(|x_j|, h), \qquad m_1 = \sum_j dx^d x_j W(|x_j|, h), \qquad
        m_g = \sum_j dx^d (x_j - 0) \otimes \nabla_0 W(0 - x_j, h),

    with scales ``sum dx^d |W|``, ``sum dx^d |x_j| |W|`` and ``sum dx^d |x_j| |grad W|``. Consistency of SPH sums
    means ``m0 -> 1``, ``m1 -> 0`` and ``mg -> I`` (Monaghan 2005). Setup diagnostic: the lattice is built with NumPy
    and no AD mode is claimed.
    """
    d = kernel.ndim
    kmax = math.ceil(2.0 * h / dx)
    axes = [np.arange(-kmax, kmax + 1)] * d
    idx = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, d)
    return _lattice_sums(kernel, offset + dx * jnp.asarray(idx, dtype=offset.dtype), h, dx**d)


@eqx.filter_jit
def _lattice_sums(kernel: AbstractSPHKernel, x: Float[Array, "n ndim"], h: float, vol: float) -> dict[str, Array]:
    """Fused moment sums over the lattice points ``x`` (one compilation per lattice shape)."""
    r = jnp.sqrt(jnp.sum(x * x, axis=-1))
    w = kernel.W(r, h)
    g = kernel.grad(-x, h)
    return {
        "m0": vol * jnp.sum(w),
        "m1": vol * jnp.sum(x * w[:, None], axis=0),
        "mg": vol * jnp.einsum("ja,jb->ab", x, g),
        "m0_scale": vol * jnp.sum(jnp.abs(w)),
        "m1_scale": vol * jnp.sum(r * jnp.abs(w)),
        "mg_scale": vol * jnp.sum(r * jnp.sqrt(jnp.sum(g * g, axis=-1))),
        "n_support": jnp.sum(r < 2.0 * h).astype(jnp.int32),
    }

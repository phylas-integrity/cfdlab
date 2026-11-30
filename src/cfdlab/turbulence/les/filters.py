"""Homogeneous LES filters on the periodic Fourier grid: box (top hat), Gaussian and sharp spectral cutoff.

Discretization
    Every filter is a Fourier multiplier: the half spectrum ``s = rfftn(u)`` on a ``FourierGrid`` is
    multiplied entrywise by the real transfer function ``G(k)`` evaluated at the grid wavenumbers
    ``k_d = 2 pi n_d / L_d``. ``BoxFilter``: ``G = prod_d sinc(k_d Delta / 2)`` (tensor-product top
    hat, ``sinc`` evaluated as ``jnp.sinc(x / pi)`` so ``k = 0`` has no 0/0). ``GaussianFilter``:
    ``G = exp(-|k|^2 Delta^2 / 24)``. ``SpectralCutoff``: ``G = 1`` where ``max_d |k_d| <= pi / Delta``,
    else 0.
Design order
    None (spectral): the filtered field is the exact filter of the trigonometric interpolant, up to
    one rounding per coefficient.
AD modes
    The map ``s -> G s`` is linear with a fixed symbol, so ``jvp``, reverse mode and ``vmap`` are
    exact. ``symbol`` is smooth in ``k`` for box and Gaussian (``jax.grad`` twice at ``k = 0`` gives
    the second moment); the cutoff symbol is piecewise constant and no derivative in ``k`` is claimed.
Invariants
    ``G(0) = 1`` (mean preserved); linearity and commutation with ``fourier_derivative`` hold by
    construction; ``SpectralCutoff`` is idempotent (``G^2 = G``), box and Gaussian are not;
    ``G''(0) = -Delta^2 / 12`` along each axis for box and Gaussian (equal second moments, the
    matching of Pope 2000 table 13.2).
Limitations
    Periodic boxes only (``FourierGrid``, 1 to 3 axes); the filters are isotropic in ``Delta`` (one
    width for all axes) and are applied to spectra, not to physical arrays.

References
----------
- S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
- P. Sagaut, Large Eddy Simulation for Incompressible Flows, 3rd ed., Springer, 2006,
  doi:10.1007/b137536.
"""

import abc
import functools
import math
import operator

import equinox as eqx
import jax.numpy as jnp
from equinox import AbstractVar
from jaxtyping import Array, Complex, Float

from cfdlab.spectral.fourier import FourierGrid, wavenumbers

__all__ = ["AbstractFilter", "BoxFilter", "GaussianFilter", "SpectralCutoff"]


def _check_width(width: float) -> None:
    if not (math.isfinite(width) and width > 0.0):
        raise ValueError(f"width (Delta) must be finite and > 0, got width={width}")


class AbstractFilter(eqx.Module):
    """Abstract homogeneous filter of width ``Delta``, applied as a Fourier multiplier ``G(k)``.

    Attributes
    ----------
    width : float
        Filter width ``Delta`` (static, finite and ``> 0``).

    Notes
    -----
    ``bar u_hat(k) = G(k) u_hat(k)`` (Pope 2000, eq. 13.10; Sagaut 2006, section 2.1). Final subclasses
    implement ``symbol``; ``transfer`` and ``__call__`` evaluate it at the grid wavenumbers.

    References
    ----------
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    - P. Sagaut, Large Eddy Simulation for Incompressible Flows, Springer, 2006, doi:10.1007/b137536.
    """

    width: AbstractVar[float]

    def __check_init__(self) -> None:
        """Validate that ``width`` is finite and ``> 0``."""
        _check_width(self.width)

    @abc.abstractmethod
    def symbol(self, k: tuple[Float[Array, "..."], ...]) -> Float[Array, "..."]:
        """Return the transfer function ``G(k)`` at broadcastable wavenumbers.

        Parameters
        ----------
        k : tuple of Array
            Wavenumber components ``k_d`` (mutually broadcastable, any real dtype).

        Returns
        -------
        Array
            ``G`` of the broadcast shape of ``k``, in its dtype.
        """

    def transfer(self, grid: FourierGrid) -> Float[Array, "*spec"]:
        """Return ``G`` on the half spectrum of ``grid``.

        Parameters
        ----------
        grid : FourierGrid
            The periodic grid.

        Returns
        -------
        Array of shape ``grid.spectral_shape()``
            Real transfer function in the default float dtype.
        """
        return jnp.broadcast_to(self.symbol(wavenumbers(grid)), grid.spectral_shape())

    def __call__(self, s: Complex[Array, "*spec"], grid: FourierGrid) -> Complex[Array, "*spec"]:
        """Return the filtered spectrum ``G s``.

        Parameters
        ----------
        s : Complex array of shape ``(*lead, *grid.spectral_shape())``
            Half spectrum (leading axes, e.g. velocity components, are broadcast).
        grid : FourierGrid
            The periodic grid.

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Filtered spectrum.

        Raises
        ------
        ValueError
            If the trailing shape of ``s`` is not ``grid.spectral_shape()``.
        """
        spec = grid.spectral_shape()
        if len(s.shape) < len(spec) or tuple(s.shape[len(s.shape) - len(spec) :]) != spec:
            raise ValueError(f"s must end with shape {spec}, got {tuple(s.shape)}")
        g = self.symbol(wavenumbers(grid, jnp.finfo(s.dtype).dtype))
        return s * g.astype(s.dtype)


class BoxFilter(AbstractFilter):
    """Final. Tensor-product box (top-hat) filter, ``G = prod_d sinc(k_d Delta / 2)``.

    Parameters
    ----------
    width : float
        Filter width ``Delta`` (finite, ``> 0``; int accepted).

    Raises
    ------
    ValueError
        If ``width`` is not finite or not ``> 0``.

    Notes
    -----
    Physical kernel ``prod_d H(Delta / 2 - |r_d|) / Delta`` (Sagaut 2006, eq. 2.29); its Fourier
    transform is ``prod_d sin(k_d Delta / 2) / (k_d Delta / 2)``, evaluated as ``jnp.sinc(x / pi)``.
    Expanding ``sinc x = 1 - x^2 / 6 + O(x^4)`` gives ``G''(0) = -Delta^2 / 12`` per axis.

    References
    ----------
    - P. Sagaut, Large Eddy Simulation for Incompressible Flows, Springer, 2006, doi:10.1007/b137536.
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """

    width: float = eqx.field(static=True, converter=float)

    def symbol(self, k: tuple[Float[Array, "..."], ...]) -> Float[Array, "..."]:
        """Return ``prod_d sinc(k_d Delta / 2)`` (see ``AbstractFilter.symbol``)."""
        c = self.width / (2.0 * math.pi)
        return functools.reduce(operator.mul, [jnp.sinc(kd * c) for kd in k])


class GaussianFilter(AbstractFilter):
    """Final. Gaussian filter, ``G = exp(-|k|^2 Delta^2 / 24)``.

    Parameters
    ----------
    width : float
        Filter width ``Delta`` (finite, ``> 0``; int accepted).

    Raises
    ------
    ValueError
        If ``width`` is not finite or not ``> 0``.

    Notes
    -----
    Kernel ``(6 / (pi Delta^2))^(3/2) exp(-6 |r|^2 / Delta^2)`` (Pope 2000, table 13.2), whose
    second moment matches the box filter: ``G''(0) = -Delta^2 / 12`` per axis.

    References
    ----------
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    - P. Sagaut, Large Eddy Simulation for Incompressible Flows, Springer, 2006, doi:10.1007/b137536.
    """

    width: float = eqx.field(static=True, converter=float)

    def symbol(self, k: tuple[Float[Array, "..."], ...]) -> Float[Array, "..."]:
        """Return ``exp(-|k|^2 Delta^2 / 24)`` (see ``AbstractFilter.symbol``)."""
        k2 = functools.reduce(operator.add, [kd * kd for kd in k])
        return jnp.exp(k2 * (-(self.width**2) / 24.0))


class SpectralCutoff(AbstractFilter):
    """Final. Sharp spectral cutoff, ``G = 1`` where ``max_d |k_d| <= pi / Delta``, else 0.

    Parameters
    ----------
    width : float
        Filter width ``Delta`` (finite, ``> 0``; int accepted); the cutoff wavenumber is ``pi / Delta``.

    Raises
    ------
    ValueError
        If ``width`` is not finite or not ``> 0``.

    Notes
    -----
    Tensor-product (cube) cutoff of Sagaut (2006), section 2.1. ``G`` takes only the values 0 and 1,
    so ``G^2 = G`` exactly: the filter is a projector. It is piecewise constant in ``k`` and no
    derivative in ``k`` is claimed.

    References
    ----------
    - P. Sagaut, Large Eddy Simulation for Incompressible Flows, Springer, 2006, doi:10.1007/b137536.
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """

    width: float = eqx.field(static=True, converter=float)

    def symbol(self, k: tuple[Float[Array, "..."], ...]) -> Float[Array, "..."]:
        """Return the 0/1 cube mask ``max_d |k_d| <= pi / Delta`` (see ``AbstractFilter.symbol``)."""
        kc = math.pi / self.width
        keep = functools.reduce(operator.and_, [jnp.abs(kd) <= kc for kd in k])
        one = jnp.ones_like(functools.reduce(operator.add, [jnp.abs(kd) for kd in k]))
        return jnp.where(keep, one, jnp.zeros_like(one))

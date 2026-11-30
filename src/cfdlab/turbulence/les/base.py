"""Velocity gradient, strain rate and the abstract eddy-viscosity closure of the spectral LES models.

Discretization
    The velocity is the unnormalized half spectrum ``s = rfftn(u)`` of shape
    ``(3, N_x, N_y, N_z / 2 + 1)`` on a 3D ``FourierGrid``. The gradient tensor
    ``g_ij = du_i / dx_j`` is formed by three spectral first derivatives (``fourier_derivative``,
    Nyquist entry of the differentiated axis zeroed) and nine inverse transforms, giving a physical
    array of shape ``(3, 3, N_x, N_y, N_z)``. The strain rate ``S = (g + g^T) / 2`` is pointwise.
Design order
    None (spectral): ``g`` is exact for trigonometric polynomials of degree at most ``N_d / 2 - 1``
    per axis; ``strain_rate`` is exact arithmetic up to one rounding per entry.
AD modes
    Both functions are linear maps built from pure ``jnp`` FFTs and fixed symbols, so ``jvp``,
    reverse mode and ``vmap`` are exact. Eddy viscosities are differentiable where their
    subclasses say so.
Invariants
    ``S`` is symmetric bitwise (``a + b == b + a`` in IEEE arithmetic); ``S(W) = 0`` bitwise for
    antisymmetric ``W`` (solid rotation, used by P10-C06); ``trace g = div u``.
Limitations
    Periodic 3D boxes only. ``AbstractEddyViscosity`` returns a pointwise ``nu_t`` from the local
    gradient; closures that need the whole field (dynamic procedure) are separate helpers.

References
----------
- S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
- J. Smagorinsky, Mon. Weather Rev. 91, 99-164, 1963,
  doi:10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2.
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
"""

import abc

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float

from cfdlab.spectral.fourier import FourierGrid, fourier_derivative, to_physical

__all__ = ["AbstractEddyViscosity", "strain_rate", "velocity_gradient"]

_E = ((1, 0, 0), (0, 1, 0), (0, 0, 1))  # derivative orders d/dx, d/dy, d/dz


# why: the jaxtyping shape string "3 *spec" parses as a Python product, so ruff reads it as a forward reference
def velocity_gradient(s: Complex[Array, "3 *spec"], grid: FourierGrid) -> Float[Array, "3 3 *phys"]:  # noqa: F821
    """Return the physical velocity gradient ``g_ij = du_i / dx_j`` of a velocity spectrum.

    Parameters
    ----------
    s : Complex array of shape ``(3, *grid.spectral_shape())``
        Half spectrum of the velocity ``(u, v, w)``.
    grid : FourierGrid
        The 3D periodic grid.

    Returns
    -------
    Array of shape ``(3, 3, *grid.shape)``
        ``g[i, j]`` is ``du_i / dx_j`` at the nodes (complex64 maps to float32).

    Raises
    ------
    ValueError
        If ``grid.ndim != 3`` or the trailing shape of ``s`` is not ``grid.spectral_shape()``.

    Notes
    -----
    ``g_hat[i, j] = i k_j u_hat_i`` with the Nyquist entry of axis ``j`` zeroed (odd derivative,
    Trefethen 2000 ch. 3), then ``g = irfftn(g_hat)``. Index convention of Pope (2000) eq. 2.5:
    the first index is the velocity component, the second the differentiation direction.

    References
    ----------
    - C. Canuto et al., Spectral Methods: Fundamentals in Single Domains, Springer, 2006,
      doi:10.1007/978-3-540-30726-6.
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """
    if grid.ndim != 3:
        raise ValueError(f"grid.ndim must be 3, got grid.ndim={grid.ndim}")
    expected = (3, *grid.spectral_shape())
    if tuple(s.shape) != expected:
        raise ValueError(f"s must have shape {expected}, got {tuple(s.shape)}")
    g_hat = jnp.stack([fourier_derivative(s, grid, e) for e in _E], axis=1)
    return to_physical(g_hat, grid)


def strain_rate(g: Float[Array, "3 3 *pts"]) -> Float[Array, "3 3 *pts"]:
    """Return the strain-rate tensor ``S_ij = (g_ij + g_ji) / 2``.

    Parameters
    ----------
    g : Array of shape ``(3, 3, *pts)``
        Velocity gradient ``g_ij = du_i / dx_j``.

    Returns
    -------
    Array of the shape and dtype of ``g``
        The symmetric part of ``g``.

    Notes
    -----
    Cauchy-Stokes split ``g = S + W`` with ``W = (g - g^T) / 2`` the rotation tensor (Pope 2000,
    section 2.3). The sum is formed before the halving, so ``S`` is symmetric bitwise and
    vanishes bitwise for antisymmetric ``g``.

    References
    ----------
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """
    return (g + jnp.swapaxes(g, 0, 1)) / 2


class AbstractEddyViscosity(eqx.Module):
    """Abstract pointwise eddy-viscosity closure ``nu_t = nu_t(g, Delta; c)``.

    Final subclasses (``Smagorinsky``, ``WALE``) implement ``__call__``; the coefficient set ``c``
    is an ``eqx.Module`` of scalar float arrays, so gradients with respect to the model constants
    flow through ``jax.grad`` / ``jax.jvp``.

    Notes
    -----
    The SGS stress of an eddy-viscosity model is ``tau_ij - tau_kk delta_ij / 3 = -2 nu_t S_ij``
    (Smagorinsky 1963; Pope 2000, section 13.4).

    References
    ----------
    - J. Smagorinsky, Mon. Weather Rev. 91, 99-164, 1963,
      doi:10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2.
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """

    @abc.abstractmethod
    def __call__(self, g: Float[Array, "3 3 *pts"], delta: float | int, c: eqx.Module) -> Float[Array, "*pts"]:
        """Return the eddy viscosity at every point.

        Parameters
        ----------
        g : Array of shape ``(3, 3, *pts)``
            Velocity gradient ``g_ij = du_i / dx_j``.
        delta : float
            Filter width ``Delta`` (static, ``> 0``).
        c : eqx.Module
            Coefficient set of the closure (scalar float arrays).

        Returns
        -------
        Array of shape ``pts``
            ``nu_t >= 0`` in the dtype of ``g``.
        """

"""Spectral turbulence diagnostics: shell energy spectrum, kinetic energy, dissipation forms and the energy budget.

Discretization
    The velocity is the unnormalized half spectrum ``s = rfftn(u)`` of shape ``(3, N_x, N_y, N_z / 2 + 1)`` on a 3D
    ``FourierGrid``. Mode sums use the half-spectrum Parseval weights ``w`` (``half_spectrum_weights``):
    ``<f g> = sum_k w_k Re(conj(f_hat_k) g_hat_k) / prod(N)^2``. The shell spectrum bins every mode by
    ``n = floor(|k| + 1/2)`` (shells ``[n - 1/2, n + 1/2)`` of unit width in the physical wavenumber ``|k|``),
    the bin indices formed once in float64 NumPy. ``dissipation_strain`` and ``dissipation_vorticity`` are grid
    means in physical space (nine and three inverse transforms of the spectral derivatives, Nyquist entry of each
    differentiated axis zeroed); ``dissipation_from_modes`` is the mode sum with the full ``|k|^2``.
Design order
    None (spectral). Every quantity is exact (Parseval) for trigonometric polynomials on the grid.
AD modes
    All functions are pure ``jnp`` quadratic forms of ``s`` (``energy_rate`` is the quadratic or cubic form of the
    model's tendency), so ``jvp``, reverse mode and ``vmap`` are exact; the static bin indices carry no derivative.
Invariants
    ``sum_n E_n = 0.5 <|u|^2>``; ``2 nu <S:S> = nu <|omega|^2> = 2 nu sum_k w_k |k|^2 E_k`` for solenoidal,
    Nyquist-free fields; in general ``2 <S:S> - <|omega|^2> = 2 <(div u)^2>`` (periodic integration by parts);
    ``energy_rate`` of ``RotationalNS3D`` equals ``-nu <|omega|^2>`` because ``u . (u x omega) = 0`` pointwise
    (Galerkin energy property).
Limitations
    Periodic 3D boxes only. The shell width is one in physical wavenumber units, so shells are the integer shells of
    Pope (2000) only on a ``2 pi`` box. The identities between the dissipation forms need a field without Nyquist
    content (odd derivatives zero the Nyquist entry, ``|k|^2`` does not). ``energy_rate`` evaluates the tendency at
    ``t = 0`` (autonomous models) and finds the grid as ``model.grid`` or ``model.base.grid``.

References
----------
- S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Evolution to Complex Geometries and
  Applications to Fluid Dynamics, Springer, 2007, doi:10.1007/978-3-540-30728-0.
- M. E. Brachet, D. I. Meiron, S. A. Orszag, B. G. Nickel, R. H. Morf, U. Frisch, J. Fluid Mech. 130, 411-452, 1983,
  doi:10.1017/S0022112083001159.
"""

import math
from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float, PyTree

from cfdlab.core.interfaces import AbstractModel, Params
from cfdlab.spectral.fourier import FourierGrid, half_spectrum_weights, parseval_mean_square, to_physical
from cfdlab.spectral.ns3d import curl_hat
from cfdlab.turbulence.les.base import strain_rate, velocity_gradient

__all__ = [
    "dissipation_from_modes",
    "dissipation_strain",
    "dissipation_vorticity",
    "energy_rate",
    "energy_spectrum",
    "kinetic_energy",
]


def _check(s: Array, grid: FourierGrid) -> None:
    if grid.ndim != 3:
        raise ValueError(f"grid.ndim must be 3, got grid.ndim={grid.ndim}")
    expected = (3, *grid.spectral_shape())
    if tuple(s.shape) != expected:
        raise ValueError(f"s must have shape {expected}, got {tuple(s.shape)}")


def _check_nu(nu: float | int) -> float:
    nu = float(nu)
    if not nu >= 0.0:
        raise ValueError(f"nu must be >= 0, got nu={nu}")
    return nu


def _real(dtype: Any) -> Any:
    return jnp.finfo(dtype).dtype


def _k2_np(grid: FourierGrid) -> np.ndarray:
    """Return ``|k|^2`` of the rfftn layout in float64 NumPy (setup time)."""
    k2 = np.zeros(grid.spectral_shape())
    for d, (n, length) in enumerate(zip(grid.shape, grid.lengths(), strict=True)):
        freq = np.fft.rfftfreq(n, 1.0 / n) if d == 2 else np.fft.fftfreq(n, 1.0 / n)
        shp = [1, 1, 1]
        shp[d] = -1
        k2 = k2 + (2.0 * np.pi * freq / length).reshape(shp) ** 2
    return k2


def _shells_np(grid: FourierGrid) -> tuple[np.ndarray, int]:
    """Return the flat shell index ``floor(|k| + 1/2)`` of every mode and the shell count."""
    idx = np.floor(np.sqrt(_k2_np(grid)) + 0.5).astype(np.int64)
    return idx.ravel(), int(idx.max()) + 1


def _abs2(s: Array) -> Array:
    return jnp.real(s) ** 2 + jnp.imag(s) ** 2


# why: the jaxtyping shape string "3 *spec" parses as a Python product, so ruff reads it as a forward reference
def energy_spectrum(
    s: Complex[Array, "3 *spec"],  # noqa: F821
    grid: FourierGrid,
) -> tuple[Float[Array, " nk"], Float[Array, " nk"]]:
    """Shell sums E_n over |k| in [n - 1/2, n + 1/2), half-spectrum weights included; returns (k_n, E_n).

    Parameters
    ----------
    s : Complex array of shape ``(3, *grid.spectral_shape())``
        Half spectrum of the velocity.
    grid : FourierGrid
        The 3D periodic grid.

    Returns
    -------
    k_n : Array of shape ``(nk,)``
        Shell centres ``0, 1, ..., nk - 1`` (real dtype of ``s``), ``nk = floor(max |k| + 1/2) + 1``.
    E_n : Array of shape ``(nk,)``
        Energy of each shell, ``E_n >= 0``.

    Raises
    ------
    ValueError
        If ``grid.ndim != 3`` or the shape of ``s`` is not ``(3, *grid.spectral_shape())``.

    Notes
    -----
    ``E_n = sum_{k : floor(|k| + 1/2) = n} w_k |u_hat_k|^2 / (2 prod(N)^2)``, so ``sum_n E_n = 0.5 <|u|^2>``
    exactly in exact arithmetic (Parseval; the discrete form of ``E = int E(k) dk``, Pope 2000, section 6.5).

    References
    ----------
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """
    _check(s, grid)
    rd = _real(s.dtype)
    idx, nk = _shells_np(grid)
    w = half_spectrum_weights(grid, rd)
    per_mode = 0.5 * w * jnp.sum(_abs2(s), axis=0) / float(math.prod(grid.shape)) ** 2
    e_n = jnp.zeros(nk, dtype=rd).at[jnp.asarray(idx)].add(per_mode.ravel())
    return jnp.arange(nk, dtype=rd), e_n


# why: the jaxtyping shape string "3 *spec" parses as a Python product, so ruff reads it as a forward reference
def kinetic_energy(s: Complex[Array, "3 *spec"], grid: FourierGrid) -> Float[Array, ""]:  # noqa: F821
    """Return the kinetic energy ``E = 0.5 <|u|^2>`` by Parseval.

    Parameters
    ----------
    s : Complex array of shape ``(3, *grid.spectral_shape())``
        Half spectrum of the velocity.
    grid : FourierGrid
        The 3D periodic grid.

    Returns
    -------
    Scalar array
        Domain-averaged kinetic energy in the real dtype of ``s``.

    Raises
    ------
    ValueError
        If ``grid.ndim != 3`` or the shape of ``s`` is not ``(3, *grid.spectral_shape())``.

    Notes
    -----
    ``E = 0.5 sum_k w_k |u_hat_k|^2 / prod(N)^2`` (``parseval_mean_square``); the observable
    ``KineticEnergy3D`` is the same quantity.

    References
    ----------
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """
    _check(s, grid)
    return 0.5 * parseval_mean_square(s, grid)


# why: the jaxtyping shape string "3 *spec" parses as a Python product, so ruff reads it as a forward reference
def dissipation_strain(s: Complex[Array, "3 *spec"], grid: FourierGrid, nu: float | int) -> Float[Array, ""]:  # noqa: F821
    """Return ``eps_S = 2 nu <S_ij S_ij>`` from the physical strain rate.

    Parameters
    ----------
    s : Complex array of shape ``(3, *grid.spectral_shape())``
        Half spectrum of the velocity.
    grid : FourierGrid
        The 3D periodic grid.
    nu : float
        Viscosity ``>= 0`` (static).

    Returns
    -------
    Scalar array
        Dissipation rate in the real dtype of ``s``.

    Raises
    ------
    ValueError
        If ``grid.ndim != 3``, the shape of ``s`` is wrong or ``nu < 0``.

    Notes
    -----
    ``S = (g + g^T) / 2``, ``g_ij = du_i / dx_j`` (``velocity_gradient``), mean over the grid nodes. The
    viscous dissipation of incompressible flow is ``2 nu <S:S>`` (Pope 2000, eq. 5.136).

    References
    ----------
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """
    _check(s, grid)
    nu = _check_nu(nu)
    st = strain_rate(velocity_gradient(s, grid))
    return 2.0 * nu * jnp.mean(jnp.sum(st * st, axis=(0, 1)))


# why: the jaxtyping shape string "3 *spec" parses as a Python product, so ruff reads it as a forward reference
def dissipation_vorticity(s: Complex[Array, "3 *spec"], grid: FourierGrid, nu: float | int) -> Float[Array, ""]:  # noqa: F821
    """Return ``eps_omega = nu <|omega|^2>`` from the physical vorticity.

    Parameters
    ----------
    s : Complex array of shape ``(3, *grid.spectral_shape())``
        Half spectrum of the velocity.
    grid : FourierGrid
        The 3D periodic grid.
    nu : float
        Viscosity ``>= 0`` (static).

    Returns
    -------
    Scalar array
        Dissipation rate in the real dtype of ``s``.

    Raises
    ------
    ValueError
        If ``grid.ndim != 3``, the shape of ``s`` is wrong or ``nu < 0``.

    Notes
    -----
    ``omega = irfftn(i k x u_hat)`` (``curl_hat``), mean over the grid nodes. For solenoidal fields
    ``<|omega|^2> = 2 <S:S>`` (Pope 2000, eq. 6.191 and exercise 5.40); the observable ``DissipationRate3D``
    is the mode-sum form of the same quantity.

    References
    ----------
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """
    _check(s, grid)
    nu = _check_nu(nu)
    om = to_physical(curl_hat(s, grid), grid)
    return nu * jnp.mean(jnp.sum(om * om, axis=0))


# why: the jaxtyping shape string "3 *spec" parses as a Python product, so ruff reads it as a forward reference
def dissipation_from_modes(s: Complex[Array, "3 *spec"], grid: FourierGrid, nu: float | int) -> Float[Array, ""]:  # noqa: F821
    """Return ``eps_k = 2 nu sum_k w_k |k|^2 E_k`` (mode sum of the spectral dissipation).

    Parameters
    ----------
    s : Complex array of shape ``(3, *grid.spectral_shape())``
        Half spectrum of the velocity.
    grid : FourierGrid
        The 3D periodic grid.
    nu : float
        Viscosity ``>= 0`` (static).

    Returns
    -------
    Scalar array
        Dissipation rate in the real dtype of ``s``.

    Raises
    ------
    ValueError
        If ``grid.ndim != 3``, the shape of ``s`` is wrong or ``nu < 0``.

    Notes
    -----
    ``E_k = |u_hat_k|^2 / (2 prod(N)^2)`` per mode, so ``eps_k = nu sum_k w_k |k|^2 |u_hat_k|^2 / prod(N)^2``,
    the discrete ``eps = int 2 nu k^2 E(k) dk`` (Pope 2000, eq. 6.191). ``|k|^2`` keeps the Nyquist entries.

    References
    ----------
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """
    _check(s, grid)
    nu = _check_nu(nu)
    rd = _real(s.dtype)
    k2 = jnp.asarray(_k2_np(grid), dtype=rd)
    return nu * parseval_mean_square(jnp.sqrt(k2) * s, grid)


def _model_grid(model: AbstractModel[Any]) -> FourierGrid:
    grid = getattr(model, "grid", None)
    if not isinstance(grid, FourierGrid):
        grid = getattr(getattr(model, "base", None), "grid", None)
    if not isinstance(grid, FourierGrid):
        raise ValueError(f"model must carry a FourierGrid as model.grid or model.base.grid, got {type(model).__name__}")
    return grid


# why: the jaxtyping shape string "3 *spec" parses as a Python product, so ruff reads it as a forward reference
def energy_rate(model: AbstractModel[Any], s: Complex[Array, "3 *spec"], params: Params) -> Float[Array, ""]:  # noqa: F821
    """Return the semi-discrete energy rate ``dE/dt = <u, F(u)>`` of a spectral velocity model.

    Parameters
    ----------
    model : AbstractModel
        Spectral model whose state is the velocity half spectrum, with its grid as ``model.grid`` (for example
        ``RotationalNS3D``) or ``model.base.grid`` (the LES wrappers).
    s : Complex array of shape ``(3, *grid.spectral_shape())``
        Half spectrum of the velocity.
    params : PyTree
        Parameters passed to the model's tendencies.

    Returns
    -------
    Scalar array
        ``dE/dt`` in the real dtype of ``s``.

    Raises
    ------
    ValueError
        If the model carries no 3D ``FourierGrid`` or the shape of ``s`` is wrong.

    Notes
    -----
    ``F = explicit_rhs(s, 0, params) + implicit_rhs(s, 0, params)`` and ``E = 0.5 sum_k w_k |s_k|^2 / prod(N)^2``,
    so ``dE/dt = sum_k w_k Re(conj(s_k) F_k) / prod(N)^2``. For ``RotationalNS3D`` the advective part vanishes
    (``u . (u x omega) = 0`` pointwise, Galerkin truncation) and the rate is ``-nu <|omega|^2>``.

    References
    ----------
    - C. Canuto et al., Spectral Methods: Evolution to Complex Geometries and Applications to Fluid Dynamics,
      Springer, 2007, doi:10.1007/978-3-540-30728-0.
    """
    grid = _model_grid(model)
    _check(s, grid)
    f: PyTree = model.explicit_rhs(s, 0.0, params) + model.implicit_rhs(s, 0.0, params)
    rd = _real(s.dtype)
    w = half_spectrum_weights(grid, rd)
    dot = jnp.sum(jnp.real(s) * jnp.real(f) + jnp.imag(s) * jnp.imag(f), axis=0)
    return jnp.sum(w * dot) / float(math.prod(grid.shape)) ** 2

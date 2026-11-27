"""Fourier pseudo-spectral 3D incompressible Navier-Stokes in rotational form; energy, helicity, dissipation.

Discretization
    The state is the unnormalized half spectrum ``s = rfftn(u)`` of the velocity, shape
    ``(3, N_x, N_y, N_z / 2 + 1)`` on a 3D ``FourierGrid``. Rotational form
    ``u_t = P_L(u x omega) + nu Lap u``: ``omega_hat = i k x s``
    (``curl_hat``), ``u`` and ``omega`` by six inverse transforms of masked spectra
    (``Dealiasing.to_physical_pair``), the cross product pointwise, three forward transforms masked
    again, then the Leray projection ``P_L = I - k k^T / |k|^2`` (identity at ``k = 0``,
    ``leray_project``). The viscous term ``-nu |k|^2`` is the diagonal linear part, broadcast over the
    component axis; ``implicit_rhs(s) = L s``.
Design order
    None (spectral).
AD modes
    ``jvp``, ``vjp_unrolled`` and ``vjp_checkpointed`` through ``cfdlab.time.integrate`` (pure ``jnp``
    FFTs, static masks and symbols); the observables are smooth quadratic forms.
Invariants
    ``u . (u x omega) = omega . (u x omega) = 0`` pointwise on the product grid, so the semi-discrete
    inviscid model conserves energy and helicity for every rule, aliased or not. The ``k = 0`` mode
    of ``u x omega`` is the grid sum of a curl-type product (round-off), so the mean momentum
    (``conserved_totals``) is conserved to round-off.
Limitations
    Periodic boxes only; no forcing; ``max_stable_dt`` is the advective bound only.

References
----------
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Evolution to Complex
  Geometries and Applications to Fluid Dynamics, Springer, 2007, doi:10.1007/978-3-540-30728-0.
- M. E. Brachet, D. I. Meiron, S. A. Orszag, B. G. Nickel, R. H. Morf, U. Frisch, J. Fluid Mech. 130,
  411-452, 1983, doi:10.1017/S0022112083001159.
- G. S. Patterson, S. A. Orszag, Phys. Fluids 14, 2538-2541, 1971, doi:10.1063/1.1693365.
"""

import math
from typing import Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float, PyTree, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractObservable, ADMode, Params, SolverMetadata
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import FourierGrid, fourier_derivative, half_spectrum_weights, to_spectral
from cfdlab.time.exponential import DiagonalLinearOperator

__all__ = [
    "DissipationRate3D",
    "Helicity3D",
    "KineticEnergy3D",
    "RotationalNS3D",
    "curl_hat",
    "leray_project",
    "taylor_green_state",
]

_AD_MODES: frozenset[ADMode] = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
_CANUTO2007 = "10.1007/978-3-540-30728-0"
_BRACHET = "10.1017/S0022112083001159"
_PATTERSON = "10.1063/1.1693365"
_KASSAM = "10.1137/S1064827502410633"
_D = ((0, 0, 1), (0, 1, 0), (1, 0, 0))  # derivative orders along z, y, x (index by 2 - axis)


def _k_np(grid: FourierGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the broadcastable float64 wavenumbers ``(k_x, k_y, k_z)`` of the rfftn layout."""
    out: list[np.ndarray] = []
    for d, (n, length) in enumerate(zip(grid.shape, grid.lengths(), strict=True)):
        freq = np.fft.rfftfreq(n, 1.0 / n) if d == 2 else np.fft.fftfreq(n, 1.0 / n)
        shp = [1, 1, 1]
        shp[d] = -1
        out.append((2.0 * np.pi * freq / length).reshape(shp))
    return out[0], out[1], out[2]


def _k2_np(grid: FourierGrid) -> np.ndarray:
    kx, ky, kz = _k_np(grid)
    return kx**2 + ky**2 + kz**2


def _inv_k2_np(grid: FourierGrid) -> np.ndarray:
    k2 = _k2_np(grid)
    out = np.zeros_like(k2)
    np.divide(1.0, k2, out=out, where=k2 > 0)
    return out


def _real(dtype: Any) -> Any:
    return jnp.finfo(dtype).dtype


def _check_3d(grid: FourierGrid) -> None:
    if grid.ndim != 3:
        raise ValueError(f"grid.ndim must be 3, got grid.ndim={grid.ndim}")


def _d(s: Array, grid: FourierGrid, axis: int) -> Array:
    """Spectral derivative along ``axis`` (0 = x, 1 = y, 2 = z)."""
    return fourier_derivative(s, grid, _D[2 - axis])


def curl_hat(s: Complex[Array, "3 nx ny mz"], grid: FourierGrid) -> Complex[Array, "3 nx ny mz"]:
    """Return the spectrum of the vorticity ``omega = curl u``.

    Parameters
    ----------
    s : Complex array of shape ``(3, *grid.spectral_shape())``
        Velocity spectrum.
    grid : FourierGrid
        The 3D periodic grid.

    Returns
    -------
    Complex array of the shape and dtype of ``s``
        ``(d_y w - d_z v, d_z u - d_x w, d_x v - d_y u)`` with Nyquist entries of the odd derivatives zeroed.

    Raises
    ------
    ValueError
        If ``grid.ndim != 3``.

    Notes
    -----
    ``omega_hat = i k x u_hat``.

    References
    ----------
    - C. Canuto et al., Spectral Methods: Evolution to Complex Geometries and Applications to Fluid
      Dynamics, Springer, 2007, doi:10.1007/978-3-540-30728-0.
    """
    _check_3d(grid)
    u, v, w = s[0], s[1], s[2]
    return jnp.stack(
        [
            _d(w, grid, 1) - _d(v, grid, 2),
            _d(u, grid, 2) - _d(w, grid, 0),
            _d(v, grid, 0) - _d(u, grid, 1),
        ]
    )


def leray_project(f: Complex[Array, "3 nx ny mz"], grid: FourierGrid) -> Complex[Array, "3 nx ny mz"]:
    """Return the divergence-free part ``(I - k k^T / |k|^2) f`` (identity at ``k = 0``).

    Parameters
    ----------
    f : Complex array of shape ``(3, *grid.spectral_shape())``
        Vector spectrum.
    grid : FourierGrid
        The 3D periodic grid.

    Returns
    -------
    Complex array of the shape and dtype of ``f``
        Projected spectrum with ``k . P f = 0`` up to round-off at every ``k``.

    Raises
    ------
    ValueError
        If ``grid.ndim != 3``.

    Notes
    -----
    Helmholtz-Leray projection, diagonal per wavevector; the full wavenumbers (Nyquist included)
    are used, so the result is solenoidal for any input.

    References
    ----------
    - C. Canuto et al., Spectral Methods: Evolution to Complex Geometries and Applications to Fluid
      Dynamics, Springer, 2007, doi:10.1007/978-3-540-30728-0.
    """
    _check_3d(grid)
    rd = _real(f.dtype)
    ks = tuple(jnp.asarray(k, dtype=rd) for k in _k_np(grid))
    kdotf = ks[0] * f[0] + ks[1] * f[1] + ks[2] * f[2]
    q = jnp.asarray(_inv_k2_np(grid), dtype=rd) * kdotf
    return jnp.stack([f[d] - ks[d] * q for d in range(3)])


def taylor_green_state(grid: FourierGrid, dtype: Any = None) -> Complex[Array, "3 nx ny mz"]:
    """Return the spectrum of the Taylor-Green field ``(sin x cos y cos z, -cos x sin y cos z, 0)``.

    Parameters
    ----------
    grid : FourierGrid
        The 3D periodic grid (usually ``[0, 2 pi)^3``).
    dtype : dtype, optional
        Real or complex precision of the result (default float of JAX).

    Returns
    -------
    Complex array of shape ``(3, *grid.spectral_shape())``
        ``rfftn`` of the field at the nodes (setup-time float64 NumPy values, cast, then transformed).

    Raises
    ------
    ValueError
        If ``grid.ndim != 3``.

    Notes
    -----
    Divergence-free initial field of Brachet et al. (1983), eq. (1.1) with ``V_0 = 1``.

    References
    ----------
    - M. E. Brachet et al., J. Fluid Mech. 130, 411-452, 1983, doi:10.1017/S0022112083001159.
    """
    _check_3d(grid)
    axes = [
        lo + np.arange(n) * (length / n) for lo, n, length in zip(grid.lower, grid.shape, grid.lengths(), strict=True)
    ]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    u = np.stack([np.sin(x) * np.cos(y) * np.cos(z), -np.cos(x) * np.sin(y) * np.cos(z), np.zeros_like(x)])
    rd = jnp.result_type(float) if dtype is None else _real(dtype)
    return to_spectral(jnp.asarray(u, dtype=rd), grid)


class RotationalNS3D(AbstractModel[Complex[Array, "3 nx ny mz"]]):
    """Final. 3D incompressible Navier-Stokes ``u_t = P_L(u x omega) + nu Lap u`` in Fourier coefficients.

    Parameters
    ----------
    grid : FourierGrid
        3D periodic grid.
    dealias : Dealiasing
        Product rule of the cross product.
    nu : float
        Viscosity ``>= 0``.

    Raises
    ------
    ValueError
        If ``grid.ndim != 3``, ``nu < 0`` or the rule is not admissible on ``grid``.

    Notes
    -----
    ``explicit_rhs(s) = P_L M rfftn(u x omega)``, ``M`` the dealiasing mask; ``implicit_rhs(s) = -nu |k|^2 s``.

    References
    ----------
    - C. Canuto et al., Spectral Methods: Evolution to Complex Geometries and Applications to Fluid
      Dynamics, Springer, 2007, doi:10.1007/978-3-540-30728-0.

    Examples
    --------
    >>> import math
    >>> g = FourierGrid(shape=(4, 4, 4), lower=(0.0,) * 3, upper=(2 * math.pi,) * 3)
    >>> RotationalNS3D(g, Dealiasing("none"), nu=0.1).linear_part().eigenvalues.shape
    (4, 4, 3)
    """

    metadata: ClassVar[SolverMetadata] = SolverMetadata(
        key="spectral.ins3d.rotational",
        family="spectral",
        equations="ins3d",
        ad_modes=_AD_MODES,
        space_order=None,
        time_order=None,
        invariants=frozenset({"conservation"}),
        dtypes_verified=frozenset({"float64"}),
        references=(_CANUTO2007, _PATTERSON, _BRACHET, _KASSAM),
    )
    grid: FourierGrid
    dealias: Dealiasing
    nu: float = eqx.field(static=True)

    def __init__(self, grid: FourierGrid, dealias: Dealiasing, nu: float | int) -> None:
        self.grid = grid
        self.dealias = dealias
        self.nu = float(nu)

    def __check_init__(self) -> None:
        """Validate ``grid.ndim == 3``, ``nu >= 0`` and the rule on the grid."""
        _check_3d(self.grid)
        if not self.nu >= 0.0:
            raise ValueError(f"nu must be >= 0, got nu={self.nu}")
        self.dealias.cutoff(self.grid)

    def linear_part(self) -> DiagonalLinearOperator:
        """Return ``L = -nu |k|^2`` of shape ``grid.spectral_shape()`` (broadcast over components).

        Returns
        -------
        DiagonalLinearOperator
            Complex eigenvalues, default precision.
        """
        return DiagonalLinearOperator(jnp.asarray(-self.nu * _k2_np(self.grid), dtype=jnp.result_type(complex)))

    def explicit_rhs(
        self, s: Complex[Array, "3 nx ny mz"], t: ScalarLike, params: Params
    ) -> Complex[Array, "3 nx ny mz"]:
        """Return ``P_L M rfftn(u x omega)`` with the dealiased factors.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Nonlinear tendency (solenoidal).
        """
        dl, g = self.dealias, self.grid
        u = dl.to_physical_pair(s, g)
        om = dl.to_physical_pair(curl_hat(s, g), g)
        cross = jnp.stack(
            [
                u[1] * om[2] - u[2] * om[1],
                u[2] * om[0] - u[0] * om[2],
                u[0] * om[1] - u[1] * om[0],
            ]
        )
        return leray_project(dl.from_physical_product(cross, g), g)

    def implicit_rhs(
        self, s: Complex[Array, "3 nx ny mz"], t: ScalarLike, params: Params
    ) -> Complex[Array, "3 nx ny mz"]:
        """Return ``L s = -nu |k|^2 s`` in the dtype of ``s``.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Viscous tendency.
        """
        return jnp.asarray(-self.nu * _k2_np(self.grid), dtype=_real(s.dtype)) * s

    def max_stable_dt(self, s: Complex[Array, "3 nx ny mz"], params: Params) -> Scalar:
        """Return the advective bound ``1 / sum_d max|u_d| kmax_d`` of the kept modes.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.
        params : PyTree
            Unused.

        Returns
        -------
        Scalar
            Time-step bound (``inf`` at rest).
        """
        u = jnp.fft.irfftn(s, s=self.grid.shape, axes=(-3, -2, -1))
        kmax = [
            2.0 * np.pi * k / length
            for k, length in zip(self.dealias.cutoff(self.grid), self.grid.lengths(), strict=True)
        ]
        rates = jnp.stack([jnp.max(jnp.abs(u[d])) * kmax[d] for d in range(3)])
        return 1.0 / jnp.sum(rates)

    def conserved_totals(self, s: Complex[Array, "3 nx ny mz"]) -> Float[Array, " 3"]:
        """Return the mean momentum ``[mean u_x, mean u_y, mean u_z] = Re s[:, 0, 0, 0] / prod(N)``.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.

        Returns
        -------
        Array of shape (3,)
            Domain means of the velocity components.
        """
        return jnp.real(s[:, 0, 0, 0]) / float(math.prod(self.grid.shape))

    def ops_per_step(self) -> int:
        """Return ``18 ceil(log2 N) + 40``, ``N = max N_d`` (dependent chain of one tendency).

        Returns
        -------
        int
            Operation count for round-off tolerances.
        """
        return 18 * math.ceil(math.log2(max(self.grid.shape))) + 40


def _weighted(q: Float[Array, "*spec"], grid: FourierGrid) -> Float[Array, ""]:
    w = half_spectrum_weights(grid, q.dtype)
    return jnp.sum(w * q) / float(math.prod(grid.shape)) ** 2


def _abs2(s: Array) -> Array:
    return jnp.real(s) ** 2 + jnp.imag(s) ** 2


class KineticEnergy3D(AbstractObservable):
    """Final. Kinetic energy ``E = 0.5 mean(|u|^2) = 0.5 sum(w |u_hat|^2) / prod(N)^2``.

    Parameters
    ----------
    grid : FourierGrid
        3D periodic grid of the velocity spectrum.
    """

    name: ClassVar[str] = "kinetic_energy3d"
    units: ClassVar[str] = "1"
    grid: FourierGrid

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, ""]:
        """Return ``E`` of the velocity spectrum ``s``.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Scalar array
            Domain-averaged kinetic energy, real dtype of ``s``.
        """
        return 0.5 * _weighted(jnp.sum(_abs2(s), axis=0), self.grid)


class Helicity3D(AbstractObservable):
    """Final. Helicity ``H = mean(u . omega) = sum(w Re(u_hat . conj(omega_hat))) / prod(N)^2``.

    Parameters
    ----------
    grid : FourierGrid
        3D periodic grid of the velocity spectrum.
    """

    name: ClassVar[str] = "helicity3d"
    units: ClassVar[str] = "1"
    grid: FourierGrid

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, ""]:
        """Return ``H`` of the velocity spectrum ``s``.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Scalar array
            Domain-averaged helicity, real dtype of ``s``.
        """
        om = curl_hat(s, self.grid)
        dot = jnp.sum(jnp.real(s) * jnp.real(om) + jnp.imag(s) * jnp.imag(om), axis=0)
        return _weighted(dot, self.grid)


class DissipationRate3D(AbstractObservable):
    """Final. Dissipation rate ``eps = nu mean(|omega|^2) = nu sum(w |k|^2 |u_hat|^2) / prod(N)^2``.

    Parameters
    ----------
    grid : FourierGrid
        3D periodic grid of the velocity spectrum.
    nu : float
        Viscosity (static).

    Notes
    -----
    For a solenoidal field ``mean(|omega|^2) = mean(|grad u|^2)``, so ``eps = -dE/dt`` of the viscous term.
    """

    name: ClassVar[str] = "dissipation3d"
    units: ClassVar[str] = "1"
    grid: FourierGrid
    nu: float = eqx.field(static=True)

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, ""]:
        """Return ``eps`` of the velocity spectrum ``s``.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Scalar array
            Domain-averaged dissipation rate, real dtype of ``s``.
        """
        rd = _real(s.dtype)
        k2 = jnp.asarray(_k2_np(self.grid), dtype=rd)
        return float(self.nu) * _weighted(k2 * jnp.sum(_abs2(s), axis=0), self.grid)

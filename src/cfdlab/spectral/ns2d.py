"""Fourier pseudo-spectral 2D incompressible Navier-Stokes in vorticity form, Kolmogorov flow, energy and enstrophy.

Discretization
    The state is the unnormalized half spectrum ``s = rfft2(omega)`` of the vorticity on an
    ``(N_x, N_y)`` ``FourierGrid`` (axis 0 is ``x`` with the full FFT, axis 1 is ``y`` with the rFFT).
    Streamfunction ``psi_hat = omega_hat / |k|^2`` (``psi_hat_0 = 0``), velocity ``u = psi_y``,
    ``v = -psi_x``. The advection ``u . grad omega`` is formed in the advective form with the injected
    dealiasing: ``u, v, omega_x, omega_y`` by four inverse transforms of masked spectra, one forward
    transform of ``u omega_x + v omega_y``, masked again (``vorticity_advection``). The viscous term
    ``-nu |k|^2`` is the diagonal linear part; ``implicit_rhs(s) = L s``.
Design order
    None (spectral).
AD modes
    ``jvp``, ``vjp_unrolled`` and ``vjp_checkpointed`` through ``cfdlab.time.integrate`` (pure ``jnp``
    FFTs, static masks and symbols); the observables are smooth quadratic forms.
Invariants
    With a dealiased rule (2/3 or 3/2) the semi-discrete advection conserves energy and enstrophy
    (Galerkin truncation); the aliased plain product does not. At the Kolmogorov laminar state the
    nonlinear term is exactly zero (only ``k_x = 0`` modes, so ``omega_x = v = 0``) and
    ``explicit_rhs + implicit_rhs`` is round-off: a steady state.
Limitations
    Periodic boxes only; the mean vorticity mode is not forced and stays at its initial value;
    ``max_stable_dt`` is the advective bound only. Domain-averaged observables have units ``"1"``.

References
----------
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
- S. A. Orszag, J. Atmos. Sci. 28, 1074, 1971, doi:10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2.
- G. J. Chandler, R. R. Kerswell, J. Fluid Mech. 722, 554-595, 2013, doi:10.1017/jfm.2013.122.
"""

import math
from typing import Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float, PyTree, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractObservable, ADMode, Params, SolverMetadata
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import FourierGrid, fourier_derivative, half_spectrum_weights, to_physical
from cfdlab.time.exponential import DiagonalLinearOperator

__all__ = ["Energy2D", "Enstrophy2D", "KolmogorovFlow2D", "VorticityNS2D", "vorticity_advection"]

_AD_MODES: frozenset[ADMode] = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
_CANUTO = "10.1007/978-3-540-30726-6"
_KASSAM = "10.1137/S1064827502410633"
_ORSZAG = "10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2"
_CHANDLER = "10.1017/jfm.2013.122"


def _k2_np(grid: FourierGrid) -> np.ndarray:
    """Return ``|k|^2`` of the rfft2 layout in float64."""
    nx, ny = grid.shape
    lx, ly = grid.lengths()
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, 1.0 / nx) / lx
    ky = 2.0 * np.pi * np.fft.rfftfreq(ny, 1.0 / ny) / ly
    return kx[:, None] ** 2 + ky[None, :] ** 2


def _inv_k2_np(grid: FourierGrid) -> np.ndarray:
    """Return ``1 / |k|^2`` with 0 at ``k = 0``."""
    k2 = _k2_np(grid)
    out = np.zeros_like(k2)
    np.divide(1.0, k2, out=out, where=k2 > 0)
    return out


def _real(dtype: Any) -> Any:
    return jnp.finfo(dtype).dtype


def _check_2d(grid: FourierGrid, dealias: Dealiasing, nu: float) -> None:
    if grid.ndim != 2:
        raise ValueError(f"grid.ndim must be 2, got grid.ndim={grid.ndim}")
    if not nu >= 0.0:
        raise ValueError(f"nu must be >= 0, got nu={nu}")
    dealias.cutoff(grid)


def _streamfunction(s: Complex[Array, "nx my"], grid: FourierGrid) -> Complex[Array, "nx my"]:
    return jnp.asarray(_inv_k2_np(grid), dtype=_real(s.dtype)) * s


def _velocity_hat(s: Complex[Array, "nx my"], grid: FourierGrid) -> tuple[Array, Array]:
    psi = _streamfunction(s, grid)
    return fourier_derivative(psi, grid, (0, 1)), -fourier_derivative(psi, grid, (1, 0))


def vorticity_advection(s: Complex[Array, "nx my"], grid: FourierGrid, dealias: Dealiasing) -> Complex[Array, "nx my"]:
    """Return the spectrum of ``-(u omega_x + v omega_y)`` with the injected dealiasing.

    Parameters
    ----------
    s : Complex array of shape ``(N_x, N_y / 2 + 1)``
        Half spectrum of the vorticity.
    grid : FourierGrid
        The 2D periodic grid.
    dealias : Dealiasing
        Product rule (its mask ``P`` is applied to every factor and to the result).

    Returns
    -------
    Complex array of the shape and dtype of ``s``
        ``-P rfft2(u omega_x + v omega_y)``.

    Raises
    ------
    ValueError
        If the rule is not admissible on ``grid`` or the shape of ``s`` is wrong.

    Notes
    -----
    ``u = psi_y``, ``v = -psi_x``, ``psi_hat = omega_hat / |k|^2``; four inverse transforms
    (``Dealiasing.to_physical_pair``) and one forward transform (``from_physical_product``). For the
    dealiased rules this is the Galerkin truncation of the advection, which conserves
    ``sum |omega_hat|^2`` and ``sum |omega_hat|^2 / |k|^2``.

    References
    ----------
    - C. Canuto et al., Spectral Methods: Fundamentals in Single Domains, Springer, 2006,
      doi:10.1007/978-3-540-30726-6.
    """
    u_hat, v_hat = _velocity_hat(s, grid)
    u = dealias.to_physical_pair(u_hat, grid)
    v = dealias.to_physical_pair(v_hat, grid)
    wx = dealias.to_physical_pair(fourier_derivative(s, grid, (1, 0)), grid)
    wy = dealias.to_physical_pair(fourier_derivative(s, grid, (0, 1)), grid)
    return -dealias.from_physical_product(u * wx + v * wy, grid)


def _advective_dt(s: Complex[Array, "nx my"], grid: FourierGrid, dealias: Dealiasing) -> Scalar:
    kx, ky = (2.0 * np.pi * k / length for k, length in zip(dealias.cutoff(grid), grid.lengths(), strict=True))
    u_hat, v_hat = _velocity_hat(s, grid)
    rate = jnp.max(jnp.abs(to_physical(u_hat, grid))) * kx + jnp.max(jnp.abs(to_physical(v_hat, grid))) * ky
    return 1.0 / rate


def _ops(grid: FourierGrid) -> int:
    return 10 * math.ceil(math.log2(max(grid.shape))) + 20


class VorticityNS2D(AbstractModel[Complex[Array, "nx my"]]):
    """Final. 2D incompressible Navier-Stokes ``omega_t + u . grad omega = nu Lap omega`` in Fourier coefficients.

    Parameters
    ----------
    grid : FourierGrid
        2D periodic grid.
    dealias : Dealiasing
        Product rule of the advection.
    nu : float
        Viscosity ``>= 0``.

    Raises
    ------
    ValueError
        If ``grid.ndim != 2``, ``nu < 0`` or the rule is not admissible on ``grid``.

    Notes
    -----
    ``ds/dt = vorticity_advection(s) - nu |k|^2 s``.

    References
    ----------
    - C. Canuto et al., Spectral Methods: Fundamentals in Single Domains, Springer, 2006,
      doi:10.1007/978-3-540-30726-6.

    Examples
    --------
    >>> import math
    >>> g = FourierGrid(shape=(4, 4), lower=(0.0, 0.0), upper=(2 * math.pi, 2 * math.pi))
    >>> VorticityNS2D(g, Dealiasing("none"), nu=0.1).linear_part().eigenvalues.shape
    (4, 3)
    """

    metadata: ClassVar[SolverMetadata] = SolverMetadata(
        key="spectral.ins2d.vorticity",
        family="spectral",
        equations="ins2d",
        ad_modes=_AD_MODES,
        space_order=None,
        time_order=None,
        invariants=frozenset({"dt_independence"}),
        dtypes_verified=frozenset({"float64"}),
        references=(_CANUTO, _ORSZAG, _KASSAM),
    )
    grid: FourierGrid
    dealias: Dealiasing
    nu: float = eqx.field(static=True)

    def __init__(self, grid: FourierGrid, dealias: Dealiasing, nu: float | int) -> None:
        self.grid = grid
        self.dealias = dealias
        self.nu = float(nu)

    def __check_init__(self) -> None:
        """Validate ``grid.ndim == 2``, ``nu >= 0`` and the rule on the grid."""
        _check_2d(self.grid, self.dealias, self.nu)

    def linear_part(self) -> DiagonalLinearOperator:
        """Return ``L = -nu |k|^2`` (complex, default precision).

        Returns
        -------
        DiagonalLinearOperator
            Eigenvalues of shape ``grid.spectral_shape()``.
        """
        return DiagonalLinearOperator(jnp.asarray(-self.nu * _k2_np(self.grid), dtype=jnp.result_type(complex)))

    def streamfunction(self, s: Complex[Array, "nx my"]) -> Complex[Array, "nx my"]:
        """Return ``psi_hat = omega_hat / |k|^2`` with ``psi_hat_0 = 0`` (``-Lap psi = omega``).

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Streamfunction spectrum.
        """
        return _streamfunction(s, self.grid)

    def velocity(self, s: Complex[Array, "nx my"]) -> Float[Array, "2 nx ny"]:
        """Return the physical velocity ``(u, v) = (psi_y, -psi_x)``.

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.

        Returns
        -------
        Array of shape ``(2, N_x, N_y)``
            Velocity at the nodes, real dtype of ``s``.
        """
        u_hat, v_hat = _velocity_hat(s, self.grid)
        return jnp.stack([to_physical(u_hat, self.grid), to_physical(v_hat, self.grid)])

    def explicit_rhs(self, s: Complex[Array, "nx my"], t: ScalarLike, params: Params) -> Complex[Array, "nx my"]:
        """Return ``vorticity_advection(s)``.

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Advective tendency.
        """
        return vorticity_advection(s, self.grid, self.dealias)

    def implicit_rhs(self, s: Complex[Array, "nx my"], t: ScalarLike, params: Params) -> Complex[Array, "nx my"]:
        """Return ``L s = -nu |k|^2 s`` in the dtype of ``s``.

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.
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

    def max_stable_dt(self, s: Complex[Array, "nx my"], params: Params) -> Scalar:
        """Return the advective bound ``1 / (max|u| kmax_x + max|v| kmax_y)`` of the kept modes.

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.
        params : PyTree
            Unused.

        Returns
        -------
        Scalar
            Time-step bound (``inf`` at rest).
        """
        return _advective_dt(s, self.grid, self.dealias)

    def conserved_totals(self, s: Complex[Array, "nx my"]) -> Float[Array, " 0"]:
        """Return an empty array (no total is claimed; energy and enstrophy are observables).

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.

        Returns
        -------
        Array of shape (0,)
            Empty, real dtype of ``s``.
        """
        return jnp.zeros((0,), dtype=_real(s.dtype))

    def ops_per_step(self) -> int:
        """Return ``10 ceil(log2 N) + 20``, ``N = max N_d`` (dependent chain of one tendency).

        Returns
        -------
        int
            Operation count for round-off tolerances.
        """
        return _ops(self.grid)


class KolmogorovFlow2D(AbstractModel[Complex[Array, "nx my"]]):
    """Final. 2D Navier-Stokes with the Kolmogorov forcing ``f_x = chi sin(kappa y)``, ``kappa = 2 pi kf / L_y``.

    Parameters
    ----------
    grid : FourierGrid
        2D periodic grid.
    dealias : Dealiasing
        Product rule of the advection.
    nu : float
        Viscosity ``> 0``.
    chi : float, optional
        Forcing amplitude (default 1).
    kf : int, optional
        Forcing mode number along ``y`` (default 4), ``1 <= kf <= K_y`` of the dealiasing mask.

    Raises
    ------
    ValueError
        If ``grid.ndim != 2``, ``nu <= 0``, ``kf < 1``, ``kf > K_y`` or the rule is not admissible.

    Notes
    -----
    ``ds/dt = vorticity_advection(s) + F - nu |k|^2 s`` with ``F = rfft2(-chi kappa cos(kappa y))``,
    the curl of the forcing. Laminar state ``omega = -(chi / (nu kappa)) cos(kappa y)``: there
    ``nu Lap omega + curl f = 0`` and the advection vanishes, so it is a steady solution.

    References
    ----------
    - G. J. Chandler, R. R. Kerswell, J. Fluid Mech. 722, 554-595, 2013, doi:10.1017/jfm.2013.122.

    Examples
    --------
    >>> import math
    >>> g = FourierGrid(shape=(16, 16), lower=(0.0, 0.0), upper=(2 * math.pi, 2 * math.pi))
    >>> m = KolmogorovFlow2D(g, Dealiasing("two_thirds"), nu=0.25, kf=2)
    >>> round(float(abs(m.laminar_state()).max()), 6)
    256.0
    """

    metadata: ClassVar[SolverMetadata] = SolverMetadata(
        key="spectral.ins2d.kolmogorov",
        family="spectral",
        equations="ins2d.kolmogorov",
        ad_modes=_AD_MODES,
        space_order=None,
        time_order=None,
        invariants=frozenset({"steady_state"}),
        dtypes_verified=frozenset({"float64"}),
        references=(_CHANDLER, _CANUTO, _KASSAM),
    )
    grid: FourierGrid
    dealias: Dealiasing
    nu: float = eqx.field(static=True)
    chi: float = eqx.field(static=True)
    kf: int = eqx.field(static=True)

    def __init__(
        self, grid: FourierGrid, dealias: Dealiasing, nu: float | int, chi: float | int = 1.0, kf: int = 4
    ) -> None:
        self.grid = grid
        self.dealias = dealias
        self.nu = float(nu)
        self.chi = float(chi)
        self.kf = int(kf)

    def __check_init__(self) -> None:
        """Validate ``grid.ndim == 2``, ``nu > 0`` and ``1 <= kf <= K_y``."""
        _check_2d(self.grid, self.dealias, self.nu)
        if not self.nu > 0.0:
            raise ValueError(f"nu must be > 0 for the Kolmogorov flow, got nu={self.nu}")
        if self.kf < 1:
            raise ValueError(f"kf must be >= 1, got kf={self.kf}")
        ky = self.dealias.cutoff(self.grid)[1]
        if self.kf > ky:
            raise ValueError(f"kf={self.kf} exceeds the kept cutoff kmax={ky} along y")

    def _kappa(self) -> float:
        return 2.0 * math.pi * self.kf / self.grid.lengths()[1]

    def _cos_hat_np(self, amplitude: float) -> np.ndarray:
        """Return ``rfft2(amplitude cos(kappa y))`` in float64 NumPy."""
        nx, ny = self.grid.shape
        y = self.grid.lower[1] + np.arange(ny) * (self.grid.lengths()[1] / ny)
        field = np.broadcast_to(amplitude * np.cos(self._kappa() * y)[None, :], (nx, ny))
        return np.fft.rfft2(field)

    def forcing(self, dtype: Any = None) -> Complex[Array, "nx my"]:
        """Return ``F = rfft2(-chi kappa cos(kappa y))``, the curl of ``f = (chi sin(kappa y), 0)``.

        Parameters
        ----------
        dtype : dtype, optional
            Real or complex dtype; the result has the matching complex dtype (default complex).

        Returns
        -------
        Complex array of shape ``grid.spectral_shape()``
            Forcing spectrum (setup-time float64 NumPy, then cast).
        """
        cdtype = jnp.result_type(complex) if dtype is None else jnp.result_type(dtype, 1j)
        return jnp.asarray(self._cos_hat_np(-self.chi * self._kappa()), dtype=cdtype)

    def laminar_state(self) -> Complex[Array, "nx my"]:
        """Return the laminar vorticity spectrum ``rfft2(-(chi / (nu kappa)) cos(kappa y))``.

        Returns
        -------
        Complex array of shape ``grid.spectral_shape()``
            Steady state, default complex dtype.
        """
        return jnp.asarray(self._cos_hat_np(-self.chi / (self.nu * self._kappa())), dtype=jnp.result_type(complex))

    def linear_part(self) -> DiagonalLinearOperator:
        """Return ``L = -nu |k|^2`` (complex, default precision).

        Returns
        -------
        DiagonalLinearOperator
            Eigenvalues of shape ``grid.spectral_shape()``.
        """
        return DiagonalLinearOperator(jnp.asarray(-self.nu * _k2_np(self.grid), dtype=jnp.result_type(complex)))

    def explicit_rhs(self, s: Complex[Array, "nx my"], t: ScalarLike, params: Params) -> Complex[Array, "nx my"]:
        """Return ``vorticity_advection(s) + F``.

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Advective tendency plus forcing.
        """
        return vorticity_advection(s, self.grid, self.dealias) + self.forcing(s.dtype)

    def implicit_rhs(self, s: Complex[Array, "nx my"], t: ScalarLike, params: Params) -> Complex[Array, "nx my"]:
        """Return ``L s = -nu |k|^2 s`` in the dtype of ``s``.

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.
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

    def max_stable_dt(self, s: Complex[Array, "nx my"], params: Params) -> Scalar:
        """Return the advective bound ``1 / (max|u| kmax_x + max|v| kmax_y)`` of the kept modes.

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.
        params : PyTree
            Unused.

        Returns
        -------
        Scalar
            Time-step bound.
        """
        return _advective_dt(s, self.grid, self.dealias)

    def conserved_totals(self, s: Complex[Array, "nx my"]) -> Float[Array, " 0"]:
        """Return an empty array (the forcing injects energy; nothing is conserved).

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.

        Returns
        -------
        Array of shape (0,)
            Empty, real dtype of ``s``.
        """
        return jnp.zeros((0,), dtype=_real(s.dtype))

    def ops_per_step(self) -> int:
        """Return ``10 ceil(log2 N) + 20``, ``N = max N_d``.

        Returns
        -------
        int
            Operation count for round-off tolerances.
        """
        return _ops(self.grid)


def _weighted_sum(q: Float[Array, "nx my"], grid: FourierGrid) -> Float[Array, ""]:
    w = half_spectrum_weights(grid, q.dtype)
    return jnp.sum(w * q) / float(np.prod(grid.shape)) ** 2


class Energy2D(AbstractObservable):
    """Final. Kinetic energy ``E = 0.5 mean(|u|^2) = 0.5 sum(w |omega_hat|^2 / |k|^2) / prod(N)^2``.

    Parameters
    ----------
    grid : FourierGrid
        2D periodic grid of the vorticity spectrum.

    Notes
    -----
    Parseval with the half-spectrum weights ``w``; the ``k = 0`` term is excluded (zero-mean velocity).
    """

    name: ClassVar[str] = "energy2d"
    units: ClassVar[str] = "1"
    grid: FourierGrid

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, ""]:
        """Return ``E`` of the vorticity spectrum ``s``.

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Scalar array
            Domain-averaged kinetic energy, real dtype of ``s``.
        """
        rd = _real(s.dtype)
        mag = jnp.real(s) ** 2 + jnp.imag(s) ** 2
        return 0.5 * _weighted_sum(jnp.asarray(_inv_k2_np(self.grid), dtype=rd) * mag, self.grid)


class Enstrophy2D(AbstractObservable):
    """Final. Enstrophy ``Z = 0.5 mean(omega^2) = 0.5 sum(w |omega_hat|^2) / prod(N)^2``.

    Parameters
    ----------
    grid : FourierGrid
        2D periodic grid of the vorticity spectrum.
    """

    name: ClassVar[str] = "enstrophy2d"
    units: ClassVar[str] = "1"
    grid: FourierGrid

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, ""]:
        """Return ``Z`` of the vorticity spectrum ``s``.

        Parameters
        ----------
        s : Complex array of shape ``grid.spectral_shape()``
            Vorticity spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Scalar array
            Domain-averaged enstrophy, real dtype of ``s``.
        """
        return 0.5 * _weighted_sum(jnp.real(s) ** 2 + jnp.imag(s) ** 2, self.grid)

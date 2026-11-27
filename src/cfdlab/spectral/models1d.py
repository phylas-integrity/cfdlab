"""Fourier pseudo-spectral 1D models: viscous Burgers and Kuramoto-Sivashinsky (conservative form).

Discretization
    The state is the unnormalized half spectrum ``s = rfft(u)`` of ``u`` on the ``N`` nodes of a 1D
    ``FourierGrid`` (complex, ``N / 2 + 1`` entries). The convective term ``b (u^2 / 2)_x`` is
    ``(b / 2) (i k) product(s, s)`` with the injected ``Dealiasing`` product (2/3 truncation, 3/2
    padding or the aliased plain product) and the Nyquist entry zeroed by the odd derivative. The
    linear part is diagonal: ``-nu k^2`` (Burgers) or ``psi1 k^2 - psi2 k^4`` (Kuramoto-Sivashinsky);
    ``implicit_rhs(s) = L s`` with ``L = linear_part()``, so the Phase 02 ETD steppers apply
    (``cfdlab.time.exponential.check_linear_part`` is round-off).
Design order
    None (spectral): exact Galerkin truncation of the quadratic term for the dealiased rules;
    geometric convergence in ``N`` for analytic solutions.
AD modes
    ``jvp``, ``vjp_unrolled`` and ``vjp_checkpointed`` through ``cfdlab.time.integrate``: pure ``jnp``
    FFTs, static masks and fixed symbols. The grid, the rule and the coefficients are static.
Invariants
    The ``k = 0`` entry of ``explicit_rhs`` is exactly zero (``k_0 = 0``) and ``L_0 = 0``, so the mean
    ``s_0 / N`` (``conserved_totals``) is conserved by ETD and Runge-Kutta steppers to round-off.
Limitations
    Periodic, ``ndim = 1`` only; ``max_stable_dt`` is the advective (Burgers) or the linear forward-Euler
    (Kuramoto-Sivashinsky) bound, a guide rather than a guarantee for a given stepper.

References
----------
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
- G. I. Sivashinsky, Acta Astronaut. 4, 1177-1206, 1977, doi:10.1016/0094-5765(77)90096-0.
- A.-K. Kassam, L. N. Trefethen, SIAM J. Sci. Comput. 26, 1214-1233, 2005, doi:10.1137/S1064827502410633.
- S. A. Orszag, J. Atmos. Sci. 28, 1074, 1971, doi:10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2.
"""

import math
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, ADMode, Params, SolverMetadata
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import FourierGrid, fourier_derivative, to_physical
from cfdlab.time.exponential import DiagonalLinearOperator

__all__ = ["Burgers1D", "KuramotoSivashinsky1D", "conservative_convection"]

_AD_MODES: frozenset[ADMode] = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
_CANUTO = "10.1007/978-3-540-30726-6"
_KASSAM = "10.1137/S1064827502410633"
_ORSZAG = "10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2"
_SIVASHINSKY = "10.1016/0094-5765(77)90096-0"


def _k_np(grid: FourierGrid) -> np.ndarray:
    """Return the float64 wavenumbers ``2 pi n / L`` of the rfft layout (``n = 0..N/2``)."""
    n = grid.shape[0]
    return 2.0 * np.pi * np.fft.rfftfreq(n, 1.0 / n) / grid.lengths()[0]


def _log2(n: int) -> int:
    return math.ceil(math.log2(n))


def _check_1d(grid: FourierGrid, dealias: Dealiasing) -> None:
    if grid.ndim != 1:
        raise ValueError(f"grid.ndim must be 1, got grid.ndim={grid.ndim}")
    dealias.cutoff(grid)


def _complex(sym: np.ndarray) -> DiagonalLinearOperator:
    return DiagonalLinearOperator(jnp.asarray(sym, dtype=jnp.result_type(complex)))


def _advective_dt(s: Complex[Array, " m"], grid: FourierGrid, dealias: Dealiasing) -> Scalar:
    kmax = 2.0 * np.pi * dealias.cutoff(grid)[0] / grid.lengths()[0]
    return 1.0 / (jnp.max(jnp.abs(to_physical(s, grid))) * kmax)


def conservative_convection(
    s: Complex[Array, " m"], grid: FourierGrid, dealias: Dealiasing, b: float
) -> Complex[Array, " m"]:
    """Return the spectrum of ``-b (u^2 / 2)_x`` with the dealiased product.

    Parameters
    ----------
    s : Complex array of shape ``(N / 2 + 1,)``
        Half spectrum of ``u``.
    grid : FourierGrid
        The 1D periodic grid.
    dealias : Dealiasing
        Product rule.
    b : float
        Convection coefficient (static).

    Returns
    -------
    Complex array of the shape and dtype of ``s``
        ``-(b / 2) (i k) product(s, s)``, zero at ``k = 0`` and at the Nyquist index.

    Raises
    ------
    ValueError
        If the rule is not admissible on ``grid`` or the shape of ``s`` is wrong.

    Notes
    -----
    Conservative (divergence) form: ``(u^2)_x`` is the derivative of one dealiased product, so the
    ``k = 0`` entry is ``0 * product_0 = 0`` exactly.

    References
    ----------
    - C. Canuto et al., Spectral Methods: Fundamentals in Single Domains, Springer, 2006, section 3.4,
      doi:10.1007/978-3-540-30726-6.
    """
    return fourier_derivative(dealias.product(s, s, grid), grid, (1,)) * (-0.5 * float(b))


class Burgers1D(AbstractModel[Complex[Array, " m"]]):
    """Final. Viscous Burgers ``u_t + b (u^2 / 2)_x = nu u_xx`` in Fourier coefficients.

    Parameters
    ----------
    grid : FourierGrid
        1D periodic grid of ``N`` nodes.
    dealias : Dealiasing
        Rule of the quadratic product.
    nu : float
        Viscosity ``>= 0``.
    b : float, optional
        Convection coefficient (default 1).

    Raises
    ------
    ValueError
        If ``grid.ndim != 1``, ``nu < 0`` or the rule is not admissible on ``grid``.

    Notes
    -----
    ``ds/dt = -(b/2) (i k) P(s * s) - nu k^2 s``; ``explicit_rhs`` is the first term
    (``conservative_convection``), ``implicit_rhs`` the second (``L = -nu k^2``, Nyquist kept).

    References
    ----------
    - C. Canuto et al., Spectral Methods: Fundamentals in Single Domains, Springer, 2006,
      doi:10.1007/978-3-540-30726-6.

    Examples
    --------
    >>> import math
    >>> g = FourierGrid(shape=(8,), lower=(0.0,), upper=(2 * math.pi,))
    >>> m = Burgers1D(g, Dealiasing("two_thirds"), nu=0.1)
    >>> [float(v) for v in m.linear_part().eigenvalues.real]
    [-0.0, -0.1, -0.4, -0.9, -1.6]
    """

    metadata: ClassVar[SolverMetadata] = SolverMetadata(
        key="spectral.burgers1d",
        family="spectral",
        equations="burgers1d",
        ad_modes=_AD_MODES,
        space_order=None,
        time_order=None,
        invariants=frozenset({"conservation"}),
        dtypes_verified=frozenset({"float64"}),
        references=(_CANUTO, _KASSAM, _ORSZAG),
    )
    grid: FourierGrid
    dealias: Dealiasing
    nu: float = eqx.field(static=True)
    b: float = eqx.field(static=True)

    def __init__(self, grid: FourierGrid, dealias: Dealiasing, nu: float | int, b: float | int = 1.0) -> None:
        self.grid = grid
        self.dealias = dealias
        self.nu = float(nu)
        self.b = float(b)

    def __check_init__(self) -> None:
        """Validate ``grid.ndim == 1``, ``nu >= 0`` and the rule on the grid."""
        _check_1d(self.grid, self.dealias)
        if not self.nu >= 0.0:
            raise ValueError(f"nu must be >= 0, got nu={self.nu}")

    def _symbol(self) -> np.ndarray:
        return -self.nu * _k_np(self.grid) ** 2

    def linear_part(self) -> DiagonalLinearOperator:
        """Return ``L = -nu k^2`` (complex, default precision).

        Returns
        -------
        DiagonalLinearOperator
            Eigenvalues of shape ``(N / 2 + 1,)``.
        """
        return _complex(self._symbol())

    def explicit_rhs(self, s: Complex[Array, " m"], t: ScalarLike, params: Params) -> Complex[Array, " m"]:
        """Return ``-(b/2) (i k) P(s * s)`` (``conservative_convection``).

        Parameters
        ----------
        s : Complex array of shape ``(N / 2 + 1,)``
            Half spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Convective tendency.
        """
        return conservative_convection(s, self.grid, self.dealias, self.b)

    def implicit_rhs(self, s: Complex[Array, " m"], t: ScalarLike, params: Params) -> Complex[Array, " m"]:
        """Return ``L s = -nu k^2 s`` in the dtype of ``s``.

        Parameters
        ----------
        s : Complex array of shape ``(N / 2 + 1,)``
            Half spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Diffusive tendency.
        """
        return jnp.asarray(self._symbol(), dtype=s.dtype) * s

    def max_stable_dt(self, s: Complex[Array, " m"], params: Params) -> Scalar:
        """Return the advective bound ``1 / (max|u| k_max)``, ``k_max = 2 pi K / L`` of the kept modes.

        Parameters
        ----------
        s : Complex array of shape ``(N / 2 + 1,)``
            Half spectrum.
        params : PyTree
            Unused.

        Returns
        -------
        Scalar
            Time-step bound (``inf`` for ``u = 0``).
        """
        return _advective_dt(s, self.grid, self.dealias)

    def conserved_totals(self, s: Complex[Array, " m"]) -> Float[Array, " 1"]:
        """Return ``[mean u] = [Re s_0 / N]``.

        Parameters
        ----------
        s : Complex array of shape ``(N / 2 + 1,)``
            Half spectrum.

        Returns
        -------
        Array of shape (1,)
            Domain mean of ``u``.
        """
        return jnp.real(s[:1]) / float(self.grid.shape[0])

    def ops_per_step(self) -> int:
        """Return ``4 ceil(log2 N) + 10`` (dependent chain of one tendency evaluation).

        Returns
        -------
        int
            Operation count for round-off tolerances.
        """
        return 4 * _log2(self.grid.shape[0]) + 10


class KuramotoSivashinsky1D(AbstractModel[Complex[Array, " m"]]):
    """Final. Kuramoto-Sivashinsky ``u_t + b (u^2/2)_x + psi1 u_xx + psi2 u_xxxx = 0`` in Fourier coefficients.

    Parameters
    ----------
    grid : FourierGrid
        1D periodic grid of ``N`` nodes.
    dealias : Dealiasing
        Rule of the quadratic product.
    b, psi1, psi2 : float, optional
        Convection, anti-diffusion and hyper-diffusion coefficients (default 1 each).

    Raises
    ------
    ValueError
        If ``grid.ndim != 1`` or the rule is not admissible on ``grid``.

    Notes
    -----
    ``ds/dt = -(b/2) (i k) P(s * s) + (psi1 k^2 - psi2 k^4) s`` (conservative form, as Exponax's
    ``KuramotoSivashinskyConservative``); ``L = psi1 k^2 - psi2 k^4`` with the Nyquist entry kept.

    References
    ----------
    - G. I. Sivashinsky, Acta Astronaut. 4, 1177-1206, 1977, doi:10.1016/0094-5765(77)90096-0.
    - A.-K. Kassam, L. N. Trefethen, SIAM J. Sci. Comput. 26, 1214-1233, 2005,
      doi:10.1137/S1064827502410633.

    Examples
    --------
    >>> import math
    >>> g = FourierGrid(shape=(4,), lower=(0.0,), upper=(2 * math.pi,))
    >>> [float(v) for v in KuramotoSivashinsky1D(g, Dealiasing("none")).linear_part().eigenvalues.real]
    [0.0, 0.0, -12.0]
    """

    metadata: ClassVar[SolverMetadata] = SolverMetadata(
        key="spectral.ks1d",
        family="spectral",
        equations="ks1d",
        ad_modes=_AD_MODES,
        space_order=None,
        time_order=None,
        invariants=frozenset({"conservation"}),
        dtypes_verified=frozenset({"float64"}),
        references=(_SIVASHINSKY, _KASSAM, _CANUTO),
    )
    grid: FourierGrid
    dealias: Dealiasing
    b: float = eqx.field(static=True)
    psi1: float = eqx.field(static=True)
    psi2: float = eqx.field(static=True)

    def __init__(
        self,
        grid: FourierGrid,
        dealias: Dealiasing,
        b: float | int = 1.0,
        psi1: float | int = 1.0,
        psi2: float | int = 1.0,
    ) -> None:
        self.grid = grid
        self.dealias = dealias
        self.b = float(b)
        self.psi1 = float(psi1)
        self.psi2 = float(psi2)

    def __check_init__(self) -> None:
        """Validate ``grid.ndim == 1`` and the rule on the grid."""
        _check_1d(self.grid, self.dealias)

    def _symbol(self) -> np.ndarray:
        k = _k_np(self.grid)
        return self.psi1 * k**2 - self.psi2 * k**4

    def linear_part(self) -> DiagonalLinearOperator:
        """Return ``L = psi1 k^2 - psi2 k^4`` (complex, default precision).

        Returns
        -------
        DiagonalLinearOperator
            Eigenvalues of shape ``(N / 2 + 1,)``.
        """
        return _complex(self._symbol())

    def explicit_rhs(self, s: Complex[Array, " m"], t: ScalarLike, params: Params) -> Complex[Array, " m"]:
        """Return ``-(b/2) (i k) P(s * s)`` (``conservative_convection``).

        Parameters
        ----------
        s : Complex array of shape ``(N / 2 + 1,)``
            Half spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Convective tendency.
        """
        return conservative_convection(s, self.grid, self.dealias, self.b)

    def implicit_rhs(self, s: Complex[Array, " m"], t: ScalarLike, params: Params) -> Complex[Array, " m"]:
        """Return ``L s = (psi1 k^2 - psi2 k^4) s`` in the dtype of ``s``.

        Parameters
        ----------
        s : Complex array of shape ``(N / 2 + 1,)``
            Half spectrum.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Linear tendency.
        """
        return jnp.asarray(self._symbol(), dtype=s.dtype) * s

    def max_stable_dt(self, s: Complex[Array, " m"], params: Params) -> Scalar:
        """Return the linear forward-Euler bound ``2 / max_k |psi1 k^2 - psi2 k^4|``.

        Parameters
        ----------
        s : Complex array of shape ``(N / 2 + 1,)``
            Half spectrum (only its real dtype is used).
        params : PyTree
            Unused.

        Returns
        -------
        Scalar
            Time-step bound (``inf`` if the symbol vanishes).
        """
        bound = np.max(np.abs(self._symbol()))
        return jnp.asarray(2.0 / bound if bound > 0 else np.inf, dtype=jnp.real(s).dtype)

    def conserved_totals(self, s: Complex[Array, " m"]) -> Float[Array, " 1"]:
        """Return ``[mean u] = [Re s_0 / N]``.

        Parameters
        ----------
        s : Complex array of shape ``(N / 2 + 1,)``
            Half spectrum.

        Returns
        -------
        Array of shape (1,)
            Domain mean of ``u``.
        """
        return jnp.real(s[:1]) / float(self.grid.shape[0])

    def ops_per_step(self) -> int:
        """Return ``4 ceil(log2 N) + 10`` (dependent chain of one tendency evaluation).

        Returns
        -------
        int
            Operation count for round-off tolerances.
        """
        return 4 * _log2(self.grid.shape[0]) + 10

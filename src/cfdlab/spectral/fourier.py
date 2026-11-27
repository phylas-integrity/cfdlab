"""Periodic Fourier grid, wavenumbers, spectral derivatives, Parseval weights and a Helmholtz solve.

Discretization
    ``N_d`` equispaced periodic nodes ``x_j = lower_d + j L_d / N_d``, ``j = 0..N_d - 1``, per axis
    (``N_d`` even, at least 4). Spectral coefficients are ``jnp.fft.rfftn`` of the physical array
    over its trailing ``ndim`` axes with the default (unnormalized) norm: axes ``0..d-2`` in
    ``fftfreq`` order, the last axis in ``rfftfreq`` order, wavenumbers ``k_d = 2 pi n_d / L_d``.
    Leading axes in front of the grid axes (vector components, batches) are carried along.
Design order
    None (spectral): differentiation is exact for trigonometric polynomials of degree at most
    ``N_d / 2 - 1`` per axis and converges geometrically for analytic periodic data.
AD modes
    Every function is a linear (or, for ``parseval_mean_square``, quadratic) map built from pure
    ``jnp`` FFTs and fixed symbols, so ``jvp``, reverse mode and ``vmap`` are exact. The grid
    carries no array leaves.
Invariants
    Nyquist rule (Trefethen 2000, ch. 3): an odd derivative order zeroes the Nyquist entry of its
    axis, an even order keeps it. Parseval with the half-spectrum weights
    ``mean(u^2) = sum(w |u_hat|^2) / prod(N)^2``. The mean mode ``k = 0`` of any derivative of
    positive order is exactly zero.
Limitations
    Periodic boxes only, ``ndim`` 1..3, even ``N_d >= 4``; the Helmholtz solve needs
    ``sigma > 0`` (no mean-mode gauge). Static configuration (``orders``, ``sigma``, the grid) is
    Python data and is not differentiated.

References
----------
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
- L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.
- J. W. Cooley, J. W. Tukey, Math. Comp. 19, 297-301, 1965, doi:10.1090/S0025-5718-1965-0178586-1.
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Complex, Float, ScalarLike

from cfdlab.core.interfaces import AbstractGrid, AbstractOperator, Field, Location, Params

__all__ = [
    "FourierDerivative",
    "FourierGrid",
    "fourier_derivative",
    "half_spectrum_weights",
    "helmholtz_solve",
    "nyquist_free_mask",
    "parseval_mean_square",
    "to_physical",
    "to_spectral",
    "wavenumbers",
]


class FourierGrid(AbstractGrid):
    """Final. Periodic tensor-product grid for Fourier pseudo-spectral methods.

    Parameters
    ----------
    shape : tuple of int
        Number of nodes ``N_d`` per axis, ``1 <= len(shape) <= 3``, every entry even and at least 4.
    lower, upper : tuple of float
        Period bounds per axis; the period is ``L_d = upper_d - lower_d > 0``.

    Raises
    ------
    ValueError
        If ``ndim`` is not 1..3, the bound lengths differ from ``ndim``, some ``N_d`` is odd or below
        4, a bound is not finite, or ``upper_d <= lower_d``.

    Notes
    -----
    Nodes ``x_j = lower_d + j L_d / N_d``, ``j < N_d`` (the right end is the periodic image of the
    left end); node weights ``prod_d L_d / N_d`` (trapezoidal rule, exact for trigonometric
    polynomials of degree below ``N_d``).

    References
    ----------
    - L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.

    Examples
    --------
    >>> g = FourierGrid(shape=(4,), lower=(0.0,), upper=(2.0,))
    >>> [float(x) for x in g.coordinates("node")[:, 0]]
    [0.0, 0.5, 1.0, 1.5]
    """

    shape: tuple[int, ...] = eqx.field(static=True)
    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)
    halo: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)

    def __init__(self, shape: tuple[int, ...], lower: tuple[float | int, ...], upper: tuple[float | int, ...]) -> None:
        self.shape = tuple(int(n) for n in shape)
        self.lower = tuple(float(x) for x in lower)
        self.upper = tuple(float(x) for x in upper)
        self.halo = 0
        self.ndim = len(self.shape)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not 1 <= self.ndim <= 3:
            raise ValueError(f"ndim must be 1, 2 or 3, got shape={self.shape}")
        if len(self.lower) != self.ndim:
            raise ValueError(f"lower={self.lower} must have length ndim={self.ndim}")
        if len(self.upper) != self.ndim:
            raise ValueError(f"upper={self.upper} must have length ndim={self.ndim}")
        if any(n % 2 or n < 4 for n in self.shape):
            raise ValueError(f"every node count must be even and >= 4, got shape={self.shape}")
        if not all(math.isfinite(x) for x in self.lower):
            raise ValueError(f"lower bounds must be finite, got lower={self.lower}")
        if not all(math.isfinite(x) for x in self.upper):
            raise ValueError(f"upper bounds must be finite, got upper={self.upper}")
        if any(u <= lo for lo, u in zip(self.lower, self.upper, strict=True)):
            raise ValueError(f"upper must exceed lower on every axis, got lower={self.lower}, upper={self.upper}")

    def _check_node(self, location: Location) -> None:
        if location != "node":
            raise ValueError(f"FourierGrid holds 'node' points only, got location {location!r}")

    def lengths(self) -> tuple[float, ...]:
        """Return the periods ``L_d = upper_d - lower_d``.

        Returns
        -------
        tuple of float
            One period per axis.
        """
        return tuple(u - lo for lo, u in zip(self.lower, self.upper, strict=True))

    def spectral_shape(self) -> tuple[int, ...]:
        """Return the ``rfftn`` coefficient shape ``(N_0, ..., N_{d-1} // 2 + 1)``.

        Returns
        -------
        tuple of int
            Shape of the half spectrum.
        """
        return (*self.shape[:-1], self.shape[-1] // 2 + 1)

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return the periodic node coordinates.

        Parameters
        ----------
        location : Location
            Must be ``"node"``.

        Returns
        -------
        Array of shape ``(*shape, ndim)``
            ``lower_d + j L_d / N_d``.

        Raises
        ------
        ValueError
            If ``location`` is not ``"node"``.
        """
        self._check_node(location)
        axes = [
            lo + length * np.arange(n) / n for lo, length, n in zip(self.lower, self.lengths(), self.shape, strict=True)
        ]
        mesh = np.meshgrid(*axes, indexing="ij")
        return jnp.asarray(np.stack(mesh, axis=-1))

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Return the node weights ``prod_d L_d / N_d``.

        Parameters
        ----------
        location : Location
            Must be ``"node"``.

        Returns
        -------
        Array of shape ``shape``
            Equal positive weights summing to the box volume.

        Raises
        ------
        ValueError
            If ``location`` is not ``"node"``.
        """
        self._check_node(location)
        w = float(np.prod([length / n for length, n in zip(self.lengths(), self.shape, strict=True)]))
        return jnp.full(self.shape, w)


def _integer_modes(grid: FourierGrid) -> list[np.ndarray]:
    """Return the signed integer mode numbers ``n_d`` per axis (fftfreq, last axis rfftfreq), float64."""
    out: list[np.ndarray] = []
    for d, n in enumerate(grid.shape):
        freq = np.fft.rfftfreq(n, 1.0 / n) if d == grid.ndim - 1 else np.fft.fftfreq(n, 1.0 / n)
        out.append(np.asarray(freq, dtype=np.float64))
    return out


def _broadcast(v: np.ndarray, d: int, ndim: int) -> np.ndarray:
    shp = [1] * ndim
    shp[d] = v.size
    return v.reshape(shp)


def _real_dtype(dtype: Any) -> Any:
    return jnp.finfo(dtype).dtype


def wavenumbers(grid: FourierGrid, dtype: Any = None) -> tuple[Float[Array, "..."], ...]:
    """Return the broadcastable wavenumbers ``k_d = 2 pi n_d / L_d``.

    Parameters
    ----------
    grid : FourierGrid
        The periodic grid.
    dtype : dtype, optional
        Real dtype of the result (default float of JAX).

    Returns
    -------
    tuple of Array
        ``k_d`` of shape ``(1, ..., M_d, ..., 1)`` with ``M_d = N_d`` (``N_d // 2 + 1`` on the last axis).

    Notes
    -----
    Leading axes use the ``fftfreq`` order ``0, 1, ..., N/2 - 1, -N/2, ..., -1``; the last axis the
    ``rfftfreq`` order ``0, ..., N/2``.

    Examples
    --------
    >>> g = FourierGrid(shape=(4,), lower=(0.0,), upper=(6.283185307179586,))
    >>> [float(k) for k in wavenumbers(g)[0]]
    [0.0, 1.0, 2.0]
    """
    modes = _integer_modes(grid)
    return tuple(
        jnp.asarray(_broadcast(2 * np.pi * m / length, d, grid.ndim), dtype=dtype)
        for d, (m, length) in enumerate(zip(modes, grid.lengths(), strict=True))
    )


def _nyquist_free_np(grid: FourierGrid) -> np.ndarray:
    mask = np.ones(grid.spectral_shape(), dtype=bool)
    for d, (m, n) in enumerate(zip(_integer_modes(grid), grid.shape, strict=True)):
        mask = mask & _broadcast(np.abs(m) <= n // 2 - 1, d, grid.ndim)
    return mask


def nyquist_free_mask(grid: FourierGrid) -> Bool[Array, "..."]:
    """Return the mask of modes with ``|n_d| <= N_d / 2 - 1`` on every axis.

    Parameters
    ----------
    grid : FourierGrid
        The periodic grid.

    Returns
    -------
    Bool array of shape ``grid.spectral_shape()``
        True on the Nyquist-free modes.

    Examples
    --------
    >>> [bool(b) for b in nyquist_free_mask(FourierGrid(shape=(4,), lower=(0.0,), upper=(1.0,)))]
    [True, True, False]
    """
    return jnp.asarray(_nyquist_free_np(grid))


def half_spectrum_weights(grid: FourierGrid, dtype: Any = None) -> Float[Array, "..."]:
    """Return the half-spectrum Parseval weights.

    Parameters
    ----------
    grid : FourierGrid
        The periodic grid.
    dtype : dtype, optional
        Real dtype of the result (default float of JAX).

    Returns
    -------
    Array of shape ``grid.spectral_shape()``
        ``w = 2`` on the last axis except ``w = 1`` at index 0 and at the Nyquist index ``N / 2``.

    Notes
    -----
    ``mean(u^2) = sum(w |u_hat|^2) / prod(N)^2`` for real ``u`` (each interior last-axis mode stands
    for itself and its conjugate partner).
    """
    w = np.full(grid.shape[-1] // 2 + 1, 2.0)
    w[0] = 1.0
    w[-1] = 1.0
    return jnp.asarray(np.broadcast_to(_broadcast(w, grid.ndim - 1, grid.ndim), grid.spectral_shape()), dtype=dtype)


def _axes(grid: FourierGrid) -> tuple[int, ...]:
    return tuple(range(-grid.ndim, 0))


def _check_trailing(shape: tuple[int, ...], expected: tuple[int, ...], what: str) -> None:
    if tuple(shape[len(shape) - len(expected) :]) != expected or len(shape) < len(expected):
        raise ValueError(f"{what} must end with shape {expected}, got {shape}")


def to_spectral(u: Float[Array, "*shape"], grid: FourierGrid) -> Complex[Array, "*spec"]:
    """Return the unnormalized half spectrum ``rfftn(u)`` over the trailing grid axes.

    Parameters
    ----------
    u : Array of shape ``(*lead, *grid.shape)``
        Real physical values at the nodes.
    grid : FourierGrid
        The periodic grid.

    Returns
    -------
    Complex array of shape ``(*lead, *grid.spectral_shape())``
        ``u_hat_n = sum_j u_j exp(-i k_n . x_j)`` (float32 maps to complex64).

    Raises
    ------
    ValueError
        If the trailing shape of ``u`` is not ``grid.shape``.
    """
    _check_trailing(tuple(u.shape), grid.shape, "u")
    return jnp.fft.rfftn(u, axes=_axes(grid))


def to_physical(s: Complex[Array, "*spec"], grid: FourierGrid) -> Float[Array, "*shape"]:
    """Return the physical values ``irfftn(s, s=grid.shape)`` (inverse of ``to_spectral``).

    Parameters
    ----------
    s : Complex array of shape ``(*lead, *grid.spectral_shape())``
        Half spectrum.
    grid : FourierGrid
        The periodic grid.

    Returns
    -------
    Array of shape ``(*lead, *grid.shape)``
        Real values at the nodes (complex64 maps to float32).

    Raises
    ------
    ValueError
        If the trailing shape of ``s`` is not ``grid.spectral_shape()``.
    """
    _check_trailing(tuple(s.shape), grid.spectral_shape(), "s")
    return jnp.fft.irfftn(s, s=grid.shape, axes=_axes(grid))


_I_POWERS = (1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j)


def fourier_derivative(
    s: Complex[Array, "*spec"], grid: FourierGrid, orders: tuple[int, ...]
) -> Complex[Array, "*spec"]:
    """Return the spectrum of ``prod_d d^{m_d} u / dx_d^{m_d}``.

    Parameters
    ----------
    s : Complex array of shape ``(*lead, *grid.spectral_shape())``
        Half spectrum of ``u``.
    grid : FourierGrid
        The periodic grid.
    orders : tuple of int
        Derivative order ``m_d >= 0`` per axis, ``len(orders) == grid.ndim`` (static).

    Returns
    -------
    Complex array of the shape and dtype of ``s``
        ``s * prod_d (i k_d)^{m_d}`` with the Nyquist entry of every odd-order axis set to zero.

    Raises
    ------
    ValueError
        If ``len(orders) != grid.ndim`` or some order is negative.

    Notes
    -----
    The symbol is formed once in float64 NumPy as ``i^M prod_d k_d^{m_d}``, ``M = sum_d m_d``, and
    cast to the dtype of ``s``; the result is one complex multiplication per coefficient.

    References
    ----------
    - L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.
    """
    orders = tuple(int(m) for m in orders)
    if len(orders) != grid.ndim:
        raise ValueError(f"orders={orders} must have length ndim={grid.ndim}")
    if any(m < 0 for m in orders):
        raise ValueError(f"orders={orders} must be >= 0")
    if not any(orders):
        return s
    sym = np.ones(grid.spectral_shape())
    for d, (m, n, length, order) in enumerate(
        zip(_integer_modes(grid), grid.shape, grid.lengths(), orders, strict=True)
    ):
        if order == 0:
            continue
        k = 2 * np.pi * m / length
        if order % 2:
            k = np.where(np.abs(m) == n // 2, 0.0, k)
        sym = sym * _broadcast(k**order, d, grid.ndim)
    symbol = sym * _I_POWERS[sum(orders) % 4]
    return s * jnp.asarray(symbol, dtype=s.dtype)


def parseval_mean_square(s: Complex[Array, "*spec"], grid: FourierGrid) -> Float[Array, ""]:
    """Return ``mean(u^2)`` from the half spectrum, ``sum(w |s|^2) / prod(N)^2``.

    Parameters
    ----------
    s : Complex array of shape ``(*lead, *grid.spectral_shape())``
        Half spectrum of ``u``; leading axes are summed (for a vector field the result is
        ``mean(|u|^2)``).
    grid : FourierGrid
        The periodic grid.

    Returns
    -------
    Scalar array
        Mean square in the real dtype of ``s``.

    Notes
    -----
    Weights of ``half_spectrum_weights``; ``|s|^2`` is formed as ``Re(s)^2 + Im(s)^2`` so the
    derivative is smooth at ``s = 0``.
    """
    w = half_spectrum_weights(grid, _real_dtype(s.dtype))
    total = float(np.prod(grid.shape)) ** 2
    return jnp.sum(w * (jnp.real(s) ** 2 + jnp.imag(s) ** 2)) / total


def helmholtz_solve(f: Float[Array, "*shape"], grid: FourierGrid, sigma: float) -> Float[Array, "*shape"]:
    """Solve ``-Lap u + sigma u = f`` on the periodic box.

    Parameters
    ----------
    f : Array of shape ``(*lead, *grid.shape)``
        Right-hand side at the nodes.
    grid : FourierGrid
        The periodic grid.
    sigma : float
        Positive shift (static).

    Returns
    -------
    Array of the shape and dtype of ``f``
        ``u = irfftn(rfftn(f) / (|k|^2 + sigma))``.

    Raises
    ------
    ValueError
        If ``sigma <= 0`` (the mean mode would be singular).

    Notes
    -----
    Diagonal in Fourier space (Canuto et al. 2006, section 2.1); the Nyquist entries are kept, as
    for every even-order symbol.

    References
    ----------
    - C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in
      Single Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
    """
    sigma = float(sigma)
    if not sigma > 0.0:
        raise ValueError(f"sigma must be > 0, got sigma={sigma}")
    s = to_spectral(f, grid)
    k2 = np.zeros(grid.spectral_shape())
    for d, (m, length) in enumerate(zip(_integer_modes(grid), grid.lengths(), strict=True)):
        k2 = k2 + _broadcast((2 * np.pi * m / length) ** 2, d, grid.ndim)
    denom = jnp.asarray(k2 + sigma, dtype=_real_dtype(s.dtype))
    return to_physical(jax.lax.complex(jnp.real(s) / denom, jnp.imag(s) / denom), grid)


class FourierDerivative(AbstractOperator):
    """Final. ``d^m / dx_axis^m`` of every component of a ``"node"`` Field on a FourierGrid.

    Parameters
    ----------
    grid : FourierGrid
        The periodic grid the fields live on.
    axis : int
        Differentiation axis, ``0 <= axis < grid.ndim`` (static).
    derivative_order : int
        Derivative order ``m >= 0`` (static).

    Attributes
    ----------
    order : None
        Spectral: no algebraic design order.
    stencil_width : None
        Global stencil.

    Raises
    ------
    ValueError
        At construction if ``axis >= grid.ndim`` or ``derivative_order < 0``; at call time if the
        field is not a ``"node"`` field on a FourierGrid of shape ``grid.shape``.

    Notes
    -----
    ``D u = to_physical(fourier_derivative(to_spectral(u)))`` per component, the component axis
    moved in front of the grid axes. Names become ``d{name}/dx{axis}`` (``m = 1``) or
    ``d{m}{name}/dx{axis}{m}`` (``m >= 2``).

    References
    ----------
    - L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.
    """

    grid: FourierGrid
    axis: int = eqx.field(static=True)
    derivative_order: int = eqx.field(static=True)
    order: int | None = eqx.field(static=True, init=False, default=None)
    stencil_width: int | None = eqx.field(static=True, init=False, default=None)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not 0 <= self.axis < self.grid.ndim:
            raise ValueError(f"axis={self.axis} must satisfy 0 <= axis < ndim={self.grid.ndim}")
        if self.derivative_order < 0:
            raise ValueError(f"derivative_order={self.derivative_order} must be >= 0")

    def _name(self, name: str) -> str:
        m = self.derivative_order
        if m == 0:
            return name
        if m == 1:
            return f"d{name}/dx{self.axis}"
        return f"d{m}{name}/dx{self.axis}{m}"

    def __call__(self, u: Field, t: ScalarLike, params: Params) -> Field:
        """Differentiate every component of ``u`` along ``axis``.

        Parameters
        ----------
        u : Field
            ``"node"`` field of data shape ``(*grid.shape, ncomp)``.
        t : Scalar
            Time (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        Field
            Derivative on the same domain and location.

        Raises
        ------
        ValueError
            If ``u`` is not a ``"node"`` field on a FourierGrid of shape ``grid.shape``.
        """
        if u.location != "node":
            raise ValueError(f"FourierDerivative needs location 'node', got {u.location!r}")
        if not isinstance(u.domain, FourierGrid) or u.domain.shape != self.grid.shape:
            raise ValueError(f"FourierDerivative needs a FourierGrid of shape {self.grid.shape}")
        orders = tuple(self.derivative_order if d == self.axis else 0 for d in range(self.grid.ndim))
        comps = jnp.moveaxis(u.data, -1, 0)
        out = to_physical(fourier_derivative(to_spectral(comps, self.grid), self.grid, orders), self.grid)
        return Field(
            data=jnp.moveaxis(out, 0, -1),
            domain=u.domain,
            location=u.location,
            names=tuple(self._name(n) for n in u.names),
        )

"""Dealiased pseudo-spectral products: the 2/3 truncation rule and 3/2 zero padding.

Discretization
    Quadratic products of two real fields given by their unnormalized ``rfftn`` half spectra on a
    ``FourierGrid``. ``none``: Nyquist-free inputs, product on the ``N`` grid points, output masked
    Nyquist-free. ``two_thirds`` (Orszag 1971): inputs and output masked to ``|n_d| <= K_d``, product
    on ``N`` points; with ``3 K_d + 1 <= N_d`` the aliases of products of kept modes land only on
    discarded modes. ``three_halves`` (Patterson and Orszag 1971): Nyquist-free inputs zero-padded to
    ``M_d = 3 N_d / 2`` and scaled by ``prod(M) / prod(N)``, product on ``M`` points, ``rfftn``,
    truncated to ``|n_d| <= N_d / 2 - 1`` and scaled by ``prod(N) / prod(M)``.
Design order
    None (spectral). ``two_thirds`` and ``three_halves`` return the Galerkin truncation of the exact
    convolution of the kept modes (exact in exact arithmetic); ``none`` aliases.
AD modes
    ``product`` is bilinear and the two halves are linear, built from pure ``jnp`` FFTs, static
    masks and static index gathers: ``jvp``, reverse mode and ``vmap`` are exact. No array leaves.
Invariants
    Outputs vanish outside ``mask``; for the dealiased rules the product of band-limited inputs
    equals the truncated convolution ``sum_{p + q = k} a_p b_q / prod(N)`` at round-off.
Limitations
    ``three_halves`` needs ``N_d % 4 == 0`` (even ``M_d``); ``two_thirds`` needs ``3 K_d + 1 <= N_d``.
    The configuration (rule, cutoff, grid) is static.

References
----------
- S. A. Orszag, J. Atmos. Sci. 28, 1074, 1971, doi:10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2.
- G. S. Patterson, S. A. Orszag, Phys. Fluids 14, 2538-2541, 1971, doi:10.1063/1.1693365.
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
"""

from typing import Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Complex, Float

from cfdlab.spectral.fourier import FourierGrid

__all__ = ["Dealiasing"]


def _signed_modes(n: int, last: bool) -> np.ndarray:
    return np.fft.rfftfreq(n, 1.0 / n) if last else np.fft.fftfreq(n, 1.0 / n)


def _axes(grid: FourierGrid) -> tuple[int, ...]:
    return tuple(range(-grid.ndim, 0))


def _check_trailing(shape: tuple[int, ...], expected: tuple[int, ...], what: str) -> None:
    if len(shape) < len(expected) or tuple(shape[len(shape) - len(expected) :]) != expected:
        raise ValueError(f"{what} must end with shape {expected}, got {shape}")


class Dealiasing(eqx.Module):
    """Final, plain. Dealiasing rule for quadratic pseudo-spectral products on a FourierGrid.

    Parameters
    ----------
    rule : {"none", "two_thirds", "three_halves"}
        Product rule (static).
    kmax : int, optional
        Cutoff ``K`` of the ``two_thirds`` rule on every axis (static); default
        ``floor((N_d - 1) / 3)`` per axis.

    Raises
    ------
    ValueError
        At construction if ``kmax`` is given with a rule other than
        ``two_thirds`` or ``kmax < 1``; from ``mask``, ``cutoff`` and the products if
        ``rule == "three_halves"`` and some ``N_d % 4 != 0``, or ``two_thirds`` has
        ``3 K_d + 1 > N_d`` on some axis.

    Notes
    -----
    For inputs with ``|n| <= K`` the product holds modes ``|n| <= 2K``; on ``P`` points a mode ``n``
    aliases to ``n - P sign(n)``. A kept output ``|n| <= K`` is free of aliases when ``P - 2K > K``:
    ``P = N`` with ``3K + 1 <= N`` (2/3 rule) or ``P = M = 3N/2`` with ``K = N/2 - 1`` (3/2 rule).

    References
    ----------
    - S. A. Orszag, J. Atmos. Sci. 28, 1971, doi:10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2.
    - G. S. Patterson, S. A. Orszag, Phys. Fluids 14, 1971, doi:10.1063/1.1693365.

    Examples
    --------
    >>> g = FourierGrid(shape=(16,), lower=(0.0,), upper=(1.0,))
    >>> Dealiasing("two_thirds").cutoff(g), Dealiasing("three_halves").cutoff(g)
    ((5,), (7,))
    """

    rule: Literal["none", "two_thirds", "three_halves"] = eqx.field(static=True)
    kmax: int | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        """Validate the grid-independent static configuration."""
        if self.kmax is not None and self.rule != "two_thirds":
            raise ValueError(f"kmax={self.kmax} is only allowed with rule 'two_thirds', got rule={self.rule!r}")
        if self.kmax is not None and self.kmax < 1:
            raise ValueError(f"kmax={self.kmax} must be >= 1")

    def cutoff(self, grid: FourierGrid) -> tuple[int, ...]:
        """Return the kept cutoff ``K_d`` per axis.

        Parameters
        ----------
        grid : FourierGrid
            The periodic grid.

        Returns
        -------
        tuple of int
            ``kmax`` or ``floor((N_d - 1) / 3)`` for ``two_thirds``; ``N_d / 2 - 1`` otherwise.

        Raises
        ------
        ValueError
            If the rule is not admissible on ``grid`` (see the class).
        """
        if self.rule == "three_halves" and any(n % 4 for n in grid.shape):
            raise ValueError(f"rule 'three_halves' needs every N_d % 4 == 0, got shape={grid.shape}")
        if self.rule != "two_thirds":
            return tuple(n // 2 - 1 for n in grid.shape)
        ks = tuple((n - 1) // 3 if self.kmax is None else int(self.kmax) for n in grid.shape)
        if any(3 * k + 1 > n for k, n in zip(ks, grid.shape, strict=True)):
            raise ValueError(f"two_thirds cutoff kmax={ks} needs 3 kmax + 1 <= N_d, got shape={grid.shape}")
        return ks

    def _mask_np(self, grid: FourierGrid) -> np.ndarray:
        mask = np.ones(grid.spectral_shape(), dtype=bool)
        for d, (n, k) in enumerate(zip(grid.shape, self.cutoff(grid), strict=True)):
            shp = [1] * grid.ndim
            shp[d] = -1
            mask = mask & (np.abs(_signed_modes(n, d == grid.ndim - 1)) <= k).reshape(shp)
        return mask

    def mask(self, grid: FourierGrid) -> Bool[Array, "*spec"]:
        """Return the kept modes of the inputs and of the output.

        Parameters
        ----------
        grid : FourierGrid
            The periodic grid.

        Returns
        -------
        Bool array of shape ``grid.spectral_shape()``
            True where ``|n_d| <= K_d`` on every axis.

        Raises
        ------
        ValueError
            If the rule is not admissible on ``grid`` (see the class).
        """
        return jnp.asarray(self._mask_np(grid))

    def to_physical_pair(self, a: Complex[Array, "*spec"], grid: FourierGrid) -> Float[Array, "*phys"]:
        """Return the masked input on the product grid (``N`` points, or ``M = 3N/2`` for ``three_halves``).

        Parameters
        ----------
        a : Complex array of shape ``(*lead, *grid.spectral_shape())``
            Half spectrum of a factor.
        grid : FourierGrid
            The periodic grid.

        Returns
        -------
        Array of shape ``(*lead, *P)``
            Physical values on ``P = N`` or ``P = M`` points per axis, in the real dtype of ``a``.

        Raises
        ------
        ValueError
            If the rule is not admissible on ``grid`` or the trailing shape of ``a`` is wrong.

        Notes
        -----
        ``three_halves``: the Nyquist-free coefficients are placed at the same signed modes of the
        ``M``-point layout (zeros elsewhere) and scaled by ``prod(M) / prod(N)`` so that the inverse
        transform evaluates the same trigonometric interpolant at ``x_j = lower + j L / M``.
        """
        _check_trailing(tuple(a.shape), grid.spectral_shape(), "a")
        masked = a * jnp.asarray(self._mask_np(grid))
        if self.rule != "three_halves":
            return jnp.fft.irfftn(masked, s=grid.shape, axes=_axes(grid))
        big = tuple(3 * n // 2 for n in grid.shape)
        padded = masked
        for d, (n, m) in enumerate(zip(grid.shape, big, strict=True)):
            padded = _pad_axis(padded, d - grid.ndim, n, m, last=d == grid.ndim - 1)
        ratio = float(np.prod(big)) / float(np.prod(grid.shape))
        return jnp.fft.irfftn(padded * ratio, s=big, axes=_axes(grid))

    def from_physical_product(self, c: Float[Array, "*phys"], grid: FourierGrid) -> Complex[Array, "*spec"]:
        """Return the masked half spectrum of a product formed on the product grid.

        Parameters
        ----------
        c : Array of shape ``(*lead, *P)``
            Product of ``to_physical_pair`` outputs (``P = N``, or ``M`` for ``three_halves``).
        grid : FourierGrid
            The periodic grid.

        Returns
        -------
        Complex array of shape ``(*lead, *grid.spectral_shape())``
            ``rfftn(c)`` truncated to the kept modes (scaled by ``prod(N) / prod(M)`` for
            ``three_halves``), zero outside ``mask``.

        Raises
        ------
        ValueError
            If the rule is not admissible on ``grid`` or the trailing shape of ``c`` is wrong.
        """
        mask = jnp.asarray(self._mask_np(grid))
        if self.rule != "three_halves":
            _check_trailing(tuple(c.shape), grid.shape, "c")
            return jnp.fft.rfftn(c, axes=_axes(grid)) * mask
        big = tuple(3 * n // 2 for n in grid.shape)
        _check_trailing(tuple(c.shape), big, "c")
        s = jnp.fft.rfftn(c, axes=_axes(grid))
        for d, (n, m) in enumerate(zip(grid.shape, big, strict=True)):
            s = _truncate_axis(s, d - grid.ndim, n, m, last=d == grid.ndim - 1)
        ratio = float(np.prod(grid.shape)) / float(np.prod(big))
        return s * ratio * mask

    def product(
        self, a: Complex[Array, "*spec"], b: Complex[Array, "*spec"], grid: FourierGrid
    ) -> Complex[Array, "*spec"]:
        """Return the dealiased half spectrum of the product of two real fields.

        Parameters
        ----------
        a, b : Complex arrays of shape ``(*lead, *grid.spectral_shape())``
            Half spectra of the factors.
        grid : FourierGrid
            The periodic grid.

        Returns
        -------
        Complex array of the shape and dtype of ``a``
            ``from_physical_product(to_physical_pair(a) * to_physical_pair(b))``.

        Raises
        ------
        ValueError
            If the rule is not admissible on ``grid`` or a trailing shape is wrong.

        Notes
        -----
        For the dealiased rules and inputs supported on the mask, the result is
        ``(a * b)_k = sum_{p + q = k} a_p b_q / prod(N)`` for every kept ``k`` (unnormalized
        coefficients are ``prod(N)`` times the Fourier coefficients).
        """
        return self.from_physical_product(self.to_physical_pair(a, grid) * self.to_physical_pair(b, grid), grid)


def _pad_axis(s: Complex[Array, "..."], axis: int, n: int, m: int, last: bool) -> Complex[Array, "..."]:
    """Move the Nyquist-free modes of an ``n``-point layout into an ``m``-point layout (zeros elsewhere)."""
    half = n // 2
    pos = jnp.take(s, np.arange(half), axis=axis)
    zshape = list(s.shape)
    if last:
        zshape[axis] = m // 2 + 1 - half
        return jnp.concatenate([pos, jnp.zeros(zshape, s.dtype)], axis=axis)
    neg = jnp.take(s, np.arange(half + 1, n), axis=axis)
    zshape[axis] = m - n + 1
    return jnp.concatenate([pos, jnp.zeros(zshape, s.dtype), neg], axis=axis)


def _truncate_axis(s: Complex[Array, "..."], axis: int, n: int, m: int, last: bool) -> Complex[Array, "..."]:
    """Inverse of ``_pad_axis``: keep the modes ``|k| <= n/2 - 1`` of an ``m``-point layout, zero Nyquist."""
    half = n // 2
    pos = jnp.take(s, np.arange(half), axis=axis)
    zshape = list(s.shape)
    zshape[axis] = 1
    nyq = jnp.zeros(zshape, s.dtype)
    if last:
        return jnp.concatenate([pos, nyq], axis=axis)
    neg = jnp.take(s, np.arange(m - half + 1, m), axis=axis)
    return jnp.concatenate([pos, nyq, neg], axis=axis)

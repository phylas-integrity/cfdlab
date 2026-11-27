"""Fourier symbols of the Phase 01 finite-difference stencils.

Discretization: a shift-invariant operator ``D`` on spacing ``h`` acts on ``e^{i k x}`` as
``(sigma(theta) / h^d) e^{i k x}`` with ``theta = k h`` and ``d`` the derivative order. Three
routes to ``sigma`` are provided: closed forms (`analytic_symbol`), the exact stencil weights
(`weights_symbol`) and a measurement through ``apply_periodic`` on cosine and sine modes
(`measured_symbol`). Design order: each stencil keeps its own order; the modified wavenumber of
a first derivative is ``kappa = -i sigma`` (exact value ``theta``). AD modes: all symbol
functions are differentiable in ``theta`` in forward and reverse mode. Invariants: central and
compact first-derivative symbols are purely imaginary; upwind symbols satisfy
``Re(-direction * sigma) <= 0``. Limitations: first and second derivatives on uniform periodic
grids only; ``measured_symbol`` needs an even number of cells.

References
----------
- Lele, S. K. (1992). J. Comput. Phys. 103, 16-42. doi:10.1016/0021-9991(92)90324-R
- Vichnevetsky, R. and Bowles, J. B. (1982). Fourier Analysis of Numerical Approximations of
  Hyperbolic Equations. SIAM. doi:10.1137/1.9781611970882
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float, Int

from cfdlab.fd.central import CentralDifference
from cfdlab.fd.compact import CompactDifference
from cfdlab.fd.derivative import Stencil
from cfdlab.grids.uniform import UniformGrid

__all__ = ["analytic_symbol", "measured_symbol", "modified_wavenumber", "weights_symbol"]


def _central_first(order: int, theta: Float[Array, " k"]) -> Complex[Array, " k"]:
    """Closed-form central first-derivative symbol."""
    s1, s2, s3 = jnp.sin(theta), jnp.sin(2 * theta), jnp.sin(3 * theta)
    if order == 2:
        return 1j * s1
    if order == 4:
        return 1j * (8 * s1 - s2) / 6
    return 1j * (45 * s1 - 9 * s2 + s3) / 30


def _central_second(order: int, theta: Float[Array, " k"]) -> Complex[Array, " k"]:
    """Closed-form central second-derivative symbol (real)."""
    c1, c2, c3 = jnp.cos(theta), jnp.cos(2 * theta), jnp.cos(3 * theta)
    if order == 2:
        return -4 * jnp.sin(theta / 2) ** 2 + 0j
    if order == 4:
        return -(c2 - 16 * c1 + 15) / 6 + 0j
    return (2 * c3 - 27 * c2 + 270 * c1 - 245) / 90 + 0j


def _compact(order: int, theta: Float[Array, " k"]) -> Complex[Array, " k"]:
    """Closed-form Lele compact symbol."""
    if order == 4:
        return 1j * (3.0 / 2.0) * jnp.sin(theta) / (1 + 0.5 * jnp.cos(theta))
    num = (14.0 / 9.0) * jnp.sin(theta) + (1.0 / 18.0) * jnp.sin(2 * theta)
    return 1j * num / (1 + (2.0 / 3.0) * jnp.cos(theta))


def _upwind_plus(order: int, theta: Float[Array, " k"]) -> Complex[Array, " k"]:
    """Closed-form upwind symbol for direction +1."""
    c = 1 - jnp.cos(theta)
    if order == 1:
        return c + 1j * jnp.sin(theta)
    return c**2 / 3 + 1j * (8 * jnp.sin(theta) - jnp.sin(2 * theta)) / 6


def analytic_symbol(stencil: Stencil, theta: Float[Array, " k"]) -> Complex[Array, " k"]:
    """Closed-form Fourier symbol ``sigma(theta)`` of a stencil.

    Parameters
    ----------
    stencil : CentralDifference or CompactDifference or UpwindDifference
        Stencil whose symbol is evaluated.
    theta : Array
        Nondimensional wavenumber ``k h``.

    Returns
    -------
    Array
        Complex ``sigma(theta)`` with ``D e^{i k x} = sigma / h^d e^{i k x}``.

    Notes
    -----
    Central 2: ``i sin(theta)``; compact 4: ``i (3/2) sin(theta) / (1 + cos(theta) / 2)``;
    upwind 1 (direction +1): ``(1 - cos(theta)) + i sin(theta)``; direction -1 gives
    ``-conj(sigma_{+1})``. The full table is in the module design contract.
    """
    if isinstance(stencil, CentralDifference):
        if stencil.derivative == 1:
            return _central_first(stencil.order, theta)
        return _central_second(stencil.order, theta)
    if isinstance(stencil, CompactDifference):
        return _compact(stencil.order, theta)
    plus = _upwind_plus(stencil.order, theta)
    return plus if stencil.direction == 1 else -jnp.conj(plus)


def weights_symbol(stencil: Stencil, theta: Float[Array, " k"]) -> Complex[Array, " k"]:
    """Fourier symbol built from the exact stencil weights.

    Parameters
    ----------
    stencil : CentralDifference or CompactDifference or UpwindDifference
        Stencil whose weights are summed.
    theta : Array
        Nondimensional wavenumber ``k h``.

    Returns
    -------
    Array
        ``sum_j w_j e^{i j theta}`` (divided by ``sum_j alpha_j e^{i j theta}`` for compact schemes).

    Notes
    -----
    Weights are for unit spacing, so the result is ``sigma(theta)`` of the symbol convention.
    """
    if isinstance(stencil, CompactDifference):
        offsets, weights = stencil.rhs_offsets, stencil.rhs_weights
    else:
        offsets, weights = stencil.offsets, stencil.weights
    zero = jnp.zeros_like(theta) + 0j
    num = zero
    for j, w in zip(offsets, weights, strict=True):
        num = num + float(w) * jnp.exp(1j * j * theta)
    if isinstance(stencil, CompactDifference):
        den = zero
        for j, w in zip((-1, 0, 1), stencil.lhs, strict=True):
            den = den + float(w) * jnp.exp(1j * j * theta)
        return num / den
    return num


def modified_wavenumber(stencil: Stencil, theta: Float[Array, " k"]) -> Complex[Array, " k"]:
    """Return the modified wavenumber ``kappa(theta) = -i sigma(theta)`` of a first-derivative stencil.

    Parameters
    ----------
    stencil : CentralDifference or CompactDifference or UpwindDifference
        First-derivative stencil.
    theta : Array
        Nondimensional wavenumber ``k h``.

    Returns
    -------
    Array
        Complex ``kappa`` (exact value ``theta``; the imaginary part measures dissipation).

    Raises
    ------
    ValueError
        If ``stencil`` is a second-derivative central stencil.
    """
    if isinstance(stencil, CentralDifference) and stencil.derivative != 1:
        raise ValueError("modified wavenumber is defined for first derivatives only")
    return -1j * analytic_symbol(stencil, theta)


def measured_symbol(stencil: Stencil, n: int) -> tuple[Float[Array, " k"], Complex[Array, " k"]]:
    """Measure the symbol by applying the stencil to cosine and sine modes.

    Parameters
    ----------
    stencil : CentralDifference or CompactDifference or UpwindDifference
        Stencil applied with ``apply_periodic``.
    n : int
        Number of cells of the unit-spacing periodic grid (even, at least 4).

    Returns
    -------
    theta : Array
        ``2 pi m / n`` for ``m = 1 .. n / 2``.
    sigma : Array
        ``(D cos + i D sin)_j e^{-i theta_m j}`` at the ``j`` of largest modulus for each ``m``.

    Raises
    ------
    ValueError
        If ``n`` is odd or smaller than 4.

    Notes
    -----
    For a shift-invariant ``D`` every ``j`` gives the same value up to round-off.
    """
    if n < 4 or n % 2 != 0:
        raise ValueError(f"n must be even and at least 4, got {n}")
    grid = UniformGrid(shape=(n,), lower=(0.0,), upper=(float(n),), halo=stencil.halo)
    m = jnp.arange(1, n // 2 + 1)
    theta = 2.0 * jnp.pi * m / n
    idx = jnp.arange(n)

    def one(mm: Int[Array, ""]) -> Complex[Array, " n"]:
        # reduce the phase m j mod n in integers so cos/sin arguments stay in [0, 2 pi)
        phase = 2.0 * jnp.pi * ((mm * idx) % n) / n
        d_cos = stencil.apply_periodic(jnp.cos(phase), grid)
        d_sin = stencil.apply_periodic(jnp.sin(phase), grid)
        return (d_cos + 1j * d_sin) * jnp.exp(-1j * phase)

    vals = jax.vmap(one)(m)
    pick = jnp.argmax(jnp.abs(vals), axis=1)
    return theta, jnp.take_along_axis(vals, pick[:, None], axis=1)[:, 0]

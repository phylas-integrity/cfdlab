"""Abstract face reconstruction and the piecewise-constant (Godunov) reconstruction.

Discretization
    A reconstruction receives the padded cell averages ``w`` of shape ``(n + 2 g, ncomp)`` with
    ``g = halo`` ghost cells per side and returns ``(w_minus, w_plus)``, each ``(n + 1, ncomp)``: the
    states left and right of the faces ``x_{-1/2}, ..., x_{n-1/2}``. Face ``k`` lies between padded
    cells ``g - 1 + k`` and ``g + k``; ``w_minus`` comes from the cell on the left, ``w_plus`` from the
    cell on the right. Piecewise constant: ``w_minus_{i+1/2} = w_plus_{i-1/2} = w_i``. Reconstructions
    act component-wise and do not know which variables they receive; ``FiniteVolume1D`` passes the
    primitive variables ``(rho, v, p)`` for Euler (docs/decisions/fv.md (i)).

Design order
    1 (exact for constant data).

AD modes
    ``jvp`` and ``vjp``: piecewise constant is a linear copy.

Invariants
    Mirror symmetry: reconstructing the reversed array swaps and reverses ``(w_minus, w_plus)``.

Limitations
    Uniform grids only; the stencil helpers below assume equal cell widths.

References
----------
- Godunov, S. K. (1959), as presented in Toro, E. F. (2009). Riemann Solvers and Numerical Methods
  for Fluid Dynamics, 3rd ed., chapter 6. doi:10.1007/b79761
"""

import abc

import equinox as eqx
from equinox import AbstractVar
from jaxtyping import Array, Float

__all__ = ["AbstractReconstruction", "PiecewiseConstant", "cells", "check_padded"]


def check_padded(w: Float[Array, "m ncomp"], halo: int) -> int:
    """Return the number of interior cells ``n = m - 2 halo`` of the padded array ``w``.

    Parameters
    ----------
    w : array of shape (m, ncomp)
        Padded cell averages.
    halo : int
        Ghost cells per side.

    Returns
    -------
    int
        ``n``, the number of interior cells.

    Raises
    ------
    ValueError
        If ``m < 2 halo + 1`` (fewer than one interior cell).
    """
    m = w.shape[0]
    if m < 2 * halo + 1:
        raise ValueError(f"reconstruction needs at least 2 halo + 1 = {2 * halo + 1} padded cells, got {m}")
    return m - 2 * halo


def cells(w: Float[Array, "m ncomp"], halo: int, k: int) -> Float[Array, "n2 ncomp"]:
    """Return ``w_{j+k}`` for the ``n + 2`` padded cells ``j = halo - 1, ..., halo + n`` next to a face.

    Parameters
    ----------
    w : array of shape (m, ncomp)
        Padded cell averages.
    halo : int
        Ghost cells per side.
    k : int
        Stencil offset, ``|k| <= halo - 1``.

    Returns
    -------
    array of shape (n + 2, ncomp)
        The shifted slice; entry ``j - (halo - 1)`` is ``w[j + k]``.
    """
    n = w.shape[0] - 2 * halo
    start = halo - 1 + k
    return w[start : start + n + 2]


class AbstractReconstruction(eqx.Module):
    """Abstract. Face reconstruction of padded cell averages (face convention of the module docstring).

    ``order`` is the design order of the face values on smooth data and ``halo`` the number of ghost
    cells needed per side.
    """

    order: AbstractVar[int]
    halo: AbstractVar[int]

    @abc.abstractmethod
    def __call__(self, w: Float[Array, "m ncomp"]) -> tuple[Float[Array, "nf ncomp"], Float[Array, "nf ncomp"]]:
        """Return ``(w_minus, w_plus)`` at the ``n + 1`` faces."""


class PiecewiseConstant(AbstractReconstruction):
    """Final. First-order piecewise-constant reconstruction.

    Notes
    -----
    ``w_minus_{i+1/2} = w_i`` and ``w_plus_{i-1/2} = w_i``.

    References
    ----------
    - Toro (2009), chapter 6. doi:10.1007/b79761

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> wm, wp = PiecewiseConstant()(jnp.array([[1.0], [2.0], [4.0]]))
    >>> wm[:, 0].tolist(), wp[:, 0].tolist()
    ([1.0, 2.0], [2.0, 4.0])
    """

    order: int = eqx.field(static=True, init=False, default=1)
    halo: int = eqx.field(static=True, init=False, default=1)

    def __call__(self, w: Float[Array, "m ncomp"]) -> tuple[Float[Array, "nf ncomp"], Float[Array, "nf ncomp"]]:
        """Return ``(w_{-1}, ..., w_{n-1})`` and ``(w_0, ..., w_n)`` (interior indices)."""
        check_padded(w, self.halo)
        c = cells(w, self.halo, 0)
        return c[:-1], c[1:]

"""Regularized delta kernels for immersed-boundary transfer: Peskin 4-point and Roma 3-point.

Discretization: a one-dimensional kernel ``phi(r)`` of the offset ``r = (x - X) / h`` in units of the
grid spacing; the transfer operators (``cfdlab.ibm.transfer``) use the tensor product
``delta_h(x) = prod_d phi(x_d / h_d) / h_d``. ``Peskin4`` (support 4) is Peskin's four-point
function, ``(3 - 2|r| + sqrt(1 + 4|r| - 4 r^2)) / 8`` on ``|r| <= 1`` and
``(5 - 2|r| - sqrt(-7 + 12|r| - 4 r^2)) / 8`` on ``1 <= |r| <= 2``; ``Roma3`` (support 3) is the
three-point function of Roma, Peskin and Berger, ``(1 + sqrt(1 - 3 r^2)) / 3`` on ``|r| <= 1/2`` and
``(5 - 3|r| - sqrt(1 - 3 (1 - |r|)^2)) / 6`` on ``1/2 <= |r| <= 3/2``; both vanish outside.

Design order: not applicable. The kernels are defined by discrete moment conditions over the
integer shifts ``j`` of an offset ``r``: ``sum_j phi(r - j) = 1`` (partition of unity, exact
transfer of constants), ``sum_j (r - j) phi(r - j) = 0`` (exact transfer of linear functions, so
interpolation is second-order accurate for smooth fields), and the constant
``sum_j phi(r - j)^2`` (``3/8`` for ``Peskin4``, ``1/2`` for ``Roma3``), which makes the
interaction ``J S`` of a single marker independent of its sub-cell position. ``Peskin4`` also
splits the partition of unity evenly between even and odd shifts (``1/2`` each), which removes
the decoupling of even and odd grid points; ``Roma3`` does not satisfy it.

AD modes: ``phi`` is ``C^1`` in ``r`` (both kernels have continuous first derivatives, including at
``r = 0``, the interior breakpoint and the support edge); forward and reverse mode are exact. Square
roots are evaluated on the offset clamped to each branch with ``jnp.where`` (not ``jnp.clip``, whose
min/max ties halve the gradient at a breakpoint), so the active branch carries the full derivative at
the breakpoints and no NaN enters a gradient outside the active branch.

Invariants: the moment identities above hold at round-off for every offset; ``phi`` is even and
nonnegative and vanishes for ``|r| >= support / 2``.

Limitations: one-dimensional kernels only (tensor products are formed by the callers); the moment
diagnostic sums over a fixed window of shifts ``|j| <= support``.

References
----------
- Peskin, C. S. (2002). The immersed boundary method. Acta Numerica 11, 479-517.
  doi:10.1017/S0962492902000077
- Roma, A. M., Peskin, C. S. and Berger, M. J. (1999). An adaptive version of the immersed
  boundary method. J. Comput. Phys. 153, 509-534. doi:10.1006/jcph.1999.6293
"""

import abc
from typing import TYPE_CHECKING, ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

# No `from __future__ import annotations`: Equinox detects AbstractClassVar from evaluated annotations only.
if TYPE_CHECKING:
    # pyright cannot see through eqx.AbstractClassVar (pyright#4965); same pattern as cfdlab.core.interfaces
    from typing import ClassVar as AbstractClassVar
else:
    from equinox import AbstractClassVar

__all__ = ["AbstractDeltaKernel", "Peskin4", "Roma3", "kernel_moments"]


class AbstractDeltaKernel(eqx.Module):
    """One-dimensional regularized delta kernel ``phi(r)`` with ``support`` grid points per axis."""

    support: AbstractClassVar[int]

    @abc.abstractmethod
    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Evaluate the kernel.

        Parameters
        ----------
        r : Array of shape ``(*pts,)``
            Offsets in units of the grid spacing.

        Returns
        -------
        Array of shape ``(*pts,)``
            ``phi(r)``, same dtype as ``r``.
        """


class Peskin4(AbstractDeltaKernel):
    r"""Final. Peskin's four-point kernel (Peskin 2002, eq. 6.27).

    Notes
    -----
    .. math::

        \phi(r) = \begin{cases}
        (3 - 2|r| + \sqrt{1 + 4|r| - 4r^2}) / 8, & |r| \le 1 \\
        (5 - 2|r| - \sqrt{-7 + 12|r| - 4r^2}) / 8, & 1 \le |r| \le 2 \\
        0, & |r| \ge 2
        \end{cases}

    References
    ----------
    - Peskin, C. S. (2002). doi:10.1017/S0962492902000077

    Examples
    --------
    >>> float(Peskin4().phi(jnp.asarray(0.0)))
    0.5
    """

    support: ClassVar[int] = 4

    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Evaluate the four-point kernel; see the class Notes for the formula.

        Parameters
        ----------
        r : Array of shape ``(*pts,)``
            Offsets in units of the grid spacing.

        Returns
        -------
        Array of shape ``(*pts,)``
            ``phi(r)``, same dtype as ``r``.
        """
        a = jnp.abs(r)
        a1 = jnp.where(a <= 1.0, a, 1.0)
        a2 = jnp.where(a < 1.0, 1.0, jnp.where(a > 2.0, 2.0, a))
        inner = (3.0 - 2.0 * a1 + jnp.sqrt(1.0 + 4.0 * a1 - 4.0 * a1 * a1)) / 8.0
        outer = (5.0 - 2.0 * a2 - jnp.sqrt(-7.0 + 12.0 * a2 - 4.0 * a2 * a2)) / 8.0
        return jnp.where(a <= 1.0, inner, jnp.where(a < 2.0, outer, jnp.zeros_like(r)))


class Roma3(AbstractDeltaKernel):
    r"""Final. Three-point kernel of Roma, Peskin and Berger (1999).

    Notes
    -----
    .. math::

        \phi(r) = \begin{cases}
        (1 + \sqrt{1 - 3r^2}) / 3, & |r| \le 1/2 \\
        (5 - 3|r| - \sqrt{1 - 3(1 - |r|)^2}) / 6, & 1/2 \le |r| \le 3/2 \\
        0, & |r| \ge 3/2
        \end{cases}

    References
    ----------
    - Roma, A. M., Peskin, C. S. and Berger, M. J. (1999). doi:10.1006/jcph.1999.6293

    Examples
    --------
    >>> float(Roma3().phi(jnp.asarray(0.5)))
    0.5
    """

    support: ClassVar[int] = 3

    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Evaluate the three-point kernel; see the class Notes for the formula.

        Parameters
        ----------
        r : Array of shape ``(*pts,)``
            Offsets in units of the grid spacing.

        Returns
        -------
        Array of shape ``(*pts,)``
            ``phi(r)``, same dtype as ``r``.
        """
        a = jnp.abs(r)
        a1 = jnp.where(a <= 0.5, a, 0.5)
        a2 = jnp.where(a < 0.5, 0.5, jnp.where(a > 1.5, 1.5, a))
        inner = (1.0 + jnp.sqrt(1.0 - 3.0 * a1 * a1)) / 3.0
        outer = (5.0 - 3.0 * a2 - jnp.sqrt(1.0 - 3.0 * (1.0 - a2) ** 2)) / 6.0
        return jnp.where(a <= 0.5, inner, jnp.where(a < 1.5, outer, jnp.zeros_like(r)))


def kernel_moments(kernel: AbstractDeltaKernel, r: Float[Array, " n"]) -> dict[str, Float[Array, " n"]]:
    """Discrete moments of a kernel over the integer shifts of each offset.

    Parameters
    ----------
    kernel : AbstractDeltaKernel
        Kernel to evaluate.
    r : Array of shape ``(n,)``
        Offsets (any real values; the identities are periodic in ``r`` with period 1).

    Returns
    -------
    dict of str to Array of shape ``(n,)``
        ``"sum"``: ``sum_j phi(r - j)``; ``"first"``: ``sum_j (r - j) phi(r - j)``; ``"second"``:
        ``sum_j (r - j)^2 phi(r - j)``; ``"square"``: ``sum_j phi(r - j)^2``; ``"even_minus_half"``:
        ``sum_{j even} phi(r - j) - 1/2``. Same dtype as ``r``.

    Notes
    -----
    The sums run over ``j = -s..s`` with ``s = support``, which contains every nonzero term for
    offsets ``|r| <= support / 2``.
    """
    s = kernel.support
    j = jnp.arange(-s, s + 1).astype(r.dtype)
    z = r[:, None] - j[None, :]
    w = kernel.phi(z)
    even = (jnp.arange(-s, s + 1) % 2 == 0).astype(r.dtype)
    return {
        "sum": jnp.sum(w, axis=1),
        "first": jnp.sum(z * w, axis=1),
        "second": jnp.sum(z * z * w, axis=1),
        "square": jnp.sum(w * w, axis=1),
        "even_minus_half": jnp.sum(even[None, :] * w, axis=1) - 0.5,
    }

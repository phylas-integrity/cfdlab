"""Shen's Chebyshev-Galerkin Dirichlet basis: closed-form matrices, load vector and a two-point solve.

Discretization
    Galerkin method with the basis ``phi_k = T_k - T_{k+2}``, ``k = 0..n-2`` (``m = n - 1``
    functions, each vanishing at ``x = +-1``), in the Chebyshev-weighted inner product
    ``(u, v)_w = int_{-1}^{1} u v (1 - x^2)^{-1/2} dx`` on the reference interval. Data enter as
    values at the ``n + 1`` ascending Gauss-Lobatto nodes ``x_j = -cos(pi j / n)`` of a Phase 01
    ``ChebyshevGrid`` of shape ``(n,)`` on ``[-1, 1]``; the right-hand side is replaced by its
    Gauss-Lobatto interpolant ``I_n f``.
Design order
    None (spectral): exact for solutions of degree ``n`` with ``u(+-1) = 0``; geometric convergence
    for analytic data.
AD modes
    The matrices are setup-time float64 NumPy constants (forward-only, not claimed). ``load`` and
    ``to_chebyshev`` are linear ``jnp`` maps (``jvp``, reverse mode, ``vmap``); ``solve`` goes
    through the injected ``AbstractLinearSolver`` (``vjp_implicit`` with respect to ``f``);
    ``sigma`` is static.
Invariants
    The stiffness matrix is upper triangular with ``a_kj = 0`` for odd ``j - k``; the mass matrix is
    symmetric pentadiagonal with zero first off-diagonals; ``to_chebyshev`` output vanishes at
    ``x = +-1`` exactly in exact arithmetic.
Limitations
    One dimension, reference interval ``[-1, 1]``, homogeneous Dirichlet conditions only; the
    round-off of ``||A^{-1}||`` growth limits ``n`` to a few tens in the tests.

References
----------
- J. Shen, SIAM J. Sci. Comput. 16, 74-87, 1995, doi:10.1137/0916006.
- J. Shen, SIAM J. Sci. Comput. 15, 1489-1505, 1994, doi:10.1137/0915089.
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
"""

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float

from cfdlab.core.interfaces import AbstractLinearSolver
from cfdlab.spectral.chebyshev import chebyshev_coefficients, chebyshev_values

__all__ = ["ShenDirichletBasis"]


def _stiffness_np(n: int) -> np.ndarray:
    m = n - 1
    k, j = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    a = np.where((j > k) & ((j - k) % 2 == 0), 4.0 * np.pi * (k + 1), 0.0)
    a[np.arange(m), np.arange(m)] = 2.0 * np.pi * (np.arange(m) + 1) * (np.arange(m) + 2)
    return a


def _mass_np(n: int) -> np.ndarray:
    m = n - 1
    c = np.ones(m)
    c[0] = 2.0
    b = np.diag(0.5 * np.pi * (c + 1.0))
    off = np.full(m - 2, -0.5 * np.pi)
    return b + np.diag(off, 2) + np.diag(off, -2)


class ShenDirichletBasis(eqx.Module):
    """Final, plain. Shen's Chebyshev-Galerkin basis ``phi_k = T_k - T_{k+2}``, ``k = 0..n-2``.

    Parameters
    ----------
    n : int
        Polynomial degree (static), ``n >= 4``; data live on the ``n + 1`` Gauss-Lobatto nodes.

    Raises
    ------
    ValueError
        If ``n < 4``.

    Notes
    -----
    Closed forms (Shen 1995, Lemma 2.1), ``c_0 = 2`` and ``c_k = 1`` otherwise:

    - stiffness ``a_kj = -(phi_j'', phi_k)_w``: ``a_kk = 2 pi (k + 1)(k + 2)``,
      ``a_kj = 4 pi (k + 1)`` for ``j > k`` with ``j - k`` even, else 0;
    - mass ``b_kj = (phi_j, phi_k)_w``: ``b_kk = (pi / 2)(c_k + 1)``, ``b_{k, k +- 2} = -pi / 2``,
      else 0;
    - load ``(I_n f, phi_k)_w = (pi / 2)(c_k f_k - f_{k+2})`` from the Chebyshev coefficients
      ``f_k`` of the interpolant (``(T_n, T_n)_w = pi / 2`` in the continuous product).

    ``solve`` returns the Gauss-Lobatto values of ``u`` for ``u'' - sigma u = f``, ``u(+-1) = 0``,
    from ``(-A - sigma B) u_hat = load``.

    References
    ----------
    - J. Shen, SIAM J. Sci. Comput. 16, 1995, doi:10.1137/0916006.

    Examples
    --------
    >>> basis = ShenDirichletBasis(4)
    >>> [round(float(v), 4) for v in basis.mass()[0]]
    [4.7124, 0.0, -1.5708]
    """

    n: int = eqx.field(static=True)

    def __init__(self, n: int) -> None:
        self.n = int(n)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.n < 4:
            raise ValueError(f"n={self.n} must be >= 4")

    def stiffness(self, dtype: Any = None) -> Float[Array, "m m"]:
        """Return the stiffness matrix ``a_kj = -(phi_j'', phi_k)_w``.

        Parameters
        ----------
        dtype : dtype, optional
            Floating dtype (default float of JAX).

        Returns
        -------
        Array of shape ``(n - 1, n - 1)``
            Upper triangular closed form of the class Notes.
        """
        return jnp.asarray(_stiffness_np(self.n), dtype=dtype)

    def mass(self, dtype: Any = None) -> Float[Array, "m m"]:
        """Return the mass matrix ``b_kj = (phi_j, phi_k)_w``.

        Parameters
        ----------
        dtype : dtype, optional
            Floating dtype (default float of JAX).

        Returns
        -------
        Array of shape ``(n - 1, n - 1)``
            Symmetric pentadiagonal closed form of the class Notes.
        """
        return jnp.asarray(_mass_np(self.n), dtype=dtype)

    def _check_values(self, f_values: Float[Array, " n1"]) -> None:
        if tuple(f_values.shape) != (self.n + 1,):
            raise ValueError(f"f_values must have shape ({self.n + 1},), got {tuple(f_values.shape)}")

    def load(self, f_values: Float[Array, " n1"]) -> Float[Array, " m"]:
        """Return the load vector ``(I_n f, phi_k)_w``.

        Parameters
        ----------
        f_values : Array of shape ``(n + 1,)``
            Values of ``f`` at the ascending Gauss-Lobatto nodes.

        Returns
        -------
        Array of shape ``(n - 1,)``
            ``(pi / 2)(c_k f_k - f_{k+2})`` in the dtype of ``f_values``.

        Raises
        ------
        ValueError
            If ``f_values`` does not have shape ``(n + 1,)``.
        """
        self._check_values(f_values)
        fk = chebyshev_coefficients(f_values)
        c = np.ones(self.n - 1)
        c[0] = 2.0
        return (0.5 * np.pi) * (fk[:-2] * jnp.asarray(c, dtype=fk.dtype) - fk[2:])

    def to_chebyshev(self, u_hat: Float[Array, " m"]) -> Float[Array, " n1"]:
        """Return the Chebyshev coefficients of ``sum_k u_hat_k phi_k``.

        Parameters
        ----------
        u_hat : Array of shape ``(n - 1,)``
            Shen coefficients.

        Returns
        -------
        Array of shape ``(n + 1,)``
            ``a_k = u_hat_k - u_hat_{k-2}`` (with ``u_hat_{-1} = u_hat_{-2} = u_hat_{n-1} =
            u_hat_n = 0``), in the dtype of ``u_hat``.

        Raises
        ------
        ValueError
            If ``u_hat`` does not have shape ``(n - 1,)``.
        """
        if tuple(u_hat.shape) != (self.n - 1,):
            raise ValueError(f"u_hat must have shape ({self.n - 1},), got {tuple(u_hat.shape)}")
        zeros = jnp.zeros(2, dtype=u_hat.dtype)
        return jnp.concatenate([u_hat, zeros]) - jnp.concatenate([zeros, u_hat])

    def solve(
        self, f_values: Float[Array, " n1"], solver: AbstractLinearSolver, sigma: float = 0.0
    ) -> Float[Array, " n1"]:
        """Solve ``u'' - sigma u = f``, ``u(+-1) = 0``, and return ``u`` at the Gauss-Lobatto nodes.

        Parameters
        ----------
        f_values : Array of shape ``(n + 1,)``
            Values of ``f`` at the ascending Gauss-Lobatto nodes.
        solver : AbstractLinearSolver
            Injected linear solver (for example ``DenseLU``).
        sigma : float
            Non-negative shift (static).

        Returns
        -------
        Array of shape ``(n + 1,)``
            ``u`` at the ascending nodes in the dtype of ``f_values`` (ends zero up to round-off).

        Raises
        ------
        ValueError
            If ``sigma < 0`` or ``f_values`` does not have shape ``(n + 1,)``.

        Notes
        -----
        Galerkin: ``(u'', phi_k)_w - sigma (u, phi_k)_w = (I_n f, phi_k)_w`` with
        ``u = sum_j u_hat_j phi_j`` gives ``(-A - sigma B) u_hat = load``; then ``u`` at the nodes by
        ``to_chebyshev`` and the inverse DCT-I ``chebyshev_values``.
        """
        sigma = float(sigma)
        if sigma < 0.0:
            raise ValueError(f"sigma={sigma} must be >= 0")
        rhs = self.load(f_values)
        matrix = -(_stiffness_np(self.n) + sigma * _mass_np(self.n))
        op = lx.MatrixLinearOperator(jnp.asarray(matrix, dtype=f_values.dtype))
        u_hat = solver.solve(op, rhs).value
        return chebyshev_values(self.to_chebyshev(u_hat))

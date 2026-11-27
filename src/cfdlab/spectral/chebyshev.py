"""Chebyshev collocation: differentiation matrices, DCT-I transforms and a Dirichlet two-point problem.

Discretization
    Gauss-Lobatto nodes of the Phase 01 ``ChebyshevGrid`` in ascending order
    ``x_j = -cos(pi j / N)``, ``j = 0..N``, mapped affinely to ``[lower, upper]``. The first-order
    collocation matrix is ``D_ij = (c_i / c_j) (-1)^{i+j} / (x_i - x_j)`` (``c_0 = c_N = 2``,
    ``c_j = 1`` otherwise) with the differences formed by the trigonometric identity
    ``x_i - x_j = 2 cos(pi (i + j - N) / (2N)) sin(pi (i - j) / (2N))`` (Baltensperger and Trummer
    2003) and the diagonal by the negative-sum rule (Weideman and Reddy 2000), scaled by
    ``2 / (upper - lower)``; order ``m`` is the matrix power ``D^m``. The value/coefficient
    transforms are the DCT-I, computed by one ``rfft`` of the even extension of length ``2N``.
Design order
    None (spectral): exact on polynomials of degree ``N``; geometric convergence for analytic data.
AD modes
    The matrices are setup-time float64 NumPy constants. The transforms and ``ChebyshevDerivative``
    are linear ``jnp`` maps (``jvp``, reverse mode, ``vmap``). ``ChebyshevDirichletProblem.solve``
    goes through the injected ``AbstractLinearSolver`` (``vjp_implicit`` with respect to ``f``);
    the boundary values and ``sigma`` are static.
Invariants
    Rows of ``D`` sum to zero (the negative-sum rule); ``chebyshev_values`` inverts
    ``chebyshev_coefficients`` exactly in exact arithmetic.
Limitations
    The round-off growth of ``D^m`` is ``O(N^{2m})``; tests use ``N <= 64``. Transforms act on the
    reference variable of one axis (1D arrays; batch with ``vmap``). The Dirichlet problem is 1D.

References
----------
- L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.
- J. A. C. Weideman, S. C. Reddy, ACM Trans. Math. Softw. 26, 465-519, 2000, doi:10.1145/365723.365727.
- R. Baltensperger, M. R. Trummer, SIAM J. Sci. Comput. 24, 1465-1487, 2003,
  doi:10.1137/S1064827501388182.
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
"""

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.interfaces import AbstractLinearSolver, AbstractOperator, Field, Params
from cfdlab.grids.chebyshev import ChebyshevGrid

__all__ = [
    "ChebyshevDerivative",
    "ChebyshevDirichletProblem",
    "chebyshev_coefficients",
    "chebyshev_differentiation_matrix",
    "chebyshev_values",
]


def _validate(grid: ChebyshevGrid, axis: int, order: int) -> None:
    if not 1 <= order <= 4:
        raise ValueError(f"order={order} must be in 1..4")
    if not 0 <= axis < grid.ndim:
        raise ValueError(f"axis={axis} must satisfy 0 <= axis < ndim={grid.ndim}")


def _first_order_np(n: int, lower: float, upper: float) -> np.ndarray:
    """Return the float64 first-order collocation matrix on ascending Gauss-Lobatto nodes."""
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    diff = 2.0 * np.cos(np.pi * (i + j - n) / (2 * n)) * np.sin(np.pi * (i - j) / (2 * n))
    c = np.ones(n + 1)
    c[0] = c[n] = 2.0
    sign = np.where((i + j) % 2 == 0, 1.0, -1.0)
    off = i != j
    d = np.zeros((n + 1, n + 1))
    d[off] = (c[i] / c[j] * sign)[off] / diff[off]
    d[np.arange(n + 1), np.arange(n + 1)] = -d.sum(axis=1)
    return d * (2.0 / (upper - lower))


def _matrix_np(grid: ChebyshevGrid, axis: int, order: int) -> np.ndarray:
    _validate(grid, axis, order)
    d = _first_order_np(grid.shape[axis], grid.lower[axis], grid.upper[axis])
    return np.linalg.matrix_power(d, order)


def chebyshev_differentiation_matrix(grid: ChebyshevGrid, axis: int = 0, order: int = 1) -> Float[Array, "n1 n1"]:
    """Return the Chebyshev collocation matrix ``D^order`` along one grid axis.

    Parameters
    ----------
    grid : ChebyshevGrid
        Gauss-Lobatto grid.
    axis : int
        Grid axis (static), ``0 <= axis < grid.ndim``.
    order : int
        Derivative order (static), 1..4.

    Returns
    -------
    Array of shape ``(N + 1, N + 1)``
        ``D^order`` in the default JAX float dtype, ascending node order, mapped interval.

    Raises
    ------
    ValueError
        If ``order`` is not in 1..4 or ``axis >= grid.ndim``.

    Notes
    -----
    ``D_ij = (c_i / c_j) (-1)^{i+j} / (x_i - x_j)``, ``i != j``, ``D_ii = -sum_{j != i} D_ij``,
    times ``2 / (upper - lower)``; ``D^m`` by repeated float64 matrix products.

    References
    ----------
    - J. A. C. Weideman, S. C. Reddy, ACM Trans. Math. Softw. 26, 2000, doi:10.1145/365723.365727.
    - R. Baltensperger, M. R. Trummer, SIAM J. Sci. Comput. 24, 2003, doi:10.1137/S1064827501388182.

    Examples
    --------
    >>> g = ChebyshevGrid(shape=(2,), lower=(-1.0,), upper=(1.0,))
    >>> [float(v) for v in chebyshev_differentiation_matrix(g)[1]]
    [-0.5, 0.0, 0.5]
    """
    return jnp.asarray(_matrix_np(grid, axis, order))


def _even_extension(v: Float[Array, " n1"]) -> Float[Array, " n2"]:
    return jnp.concatenate([v, v[-2:0:-1]])


def chebyshev_coefficients(values: Float[Array, " n1"]) -> Float[Array, " n1"]:
    """Return the Chebyshev coefficients ``a_k`` of the interpolant of values at ascending GL nodes.

    Parameters
    ----------
    values : Array of shape ``(N + 1,)``
        Values at ``x_j = -cos(pi j / N)``.

    Returns
    -------
    Array of shape ``(N + 1,)``
        ``a_k`` with ``u(x) = sum_k a_k T_k(x)`` (reference variable on ``[-1, 1]``), in the dtype
        of ``values``.

    Notes
    -----
    DCT-I: with the values reversed to ``v_j = u(cos(pi j / N))`` and evenly extended to length
    ``2N``, ``a_k = Re(rfft(v_ext))_k / N`` with ``a_0`` and ``a_N`` halved.
    """
    n = values.shape[0] - 1
    w = np.full(n + 1, 1.0 / n)
    w[0] = w[n] = 0.5 / n
    spec = jnp.real(jnp.fft.rfft(_even_extension(values[::-1])))
    return spec * jnp.asarray(w, dtype=values.dtype)


def chebyshev_values(coefficients: Float[Array, " n1"]) -> Float[Array, " n1"]:
    """Return the values of ``sum_k a_k T_k`` at the ascending GL nodes (inverse of the transform).

    Parameters
    ----------
    coefficients : Array of shape ``(N + 1,)``
        Chebyshev coefficients ``a_k``.

    Returns
    -------
    Array of shape ``(N + 1,)``
        Values at ``x_j = -cos(pi j / N)`` in the dtype of ``coefficients``.

    Notes
    -----
    DCT-I: interior coefficients halved, even extension, ``rfft``, real part, reversed to ascending
    order: ``u(cos(pi j / N)) = sum_k a_k cos(pi j k / N)``.
    """
    n = coefficients.shape[0] - 1
    w = np.full(n + 1, 0.5)
    w[0] = w[n] = 1.0
    b = coefficients * jnp.asarray(w, dtype=coefficients.dtype)
    return jnp.real(jnp.fft.rfft(_even_extension(b)))[::-1]


class ChebyshevDerivative(AbstractOperator):
    """Final. ``D^m`` along one axis of every component of a ``"node"`` Field on a ChebyshevGrid.

    Parameters
    ----------
    grid : ChebyshevGrid
        The Gauss-Lobatto grid.
    axis : int
        Differentiation axis (static), ``0 <= axis < grid.ndim``.
    derivative_order : int
        Derivative order ``m`` (static), 1..4.

    Attributes
    ----------
    order : None
        Spectral: no algebraic design order.
    stencil_width : None
        Global stencil.

    Raises
    ------
    ValueError
        At construction if ``axis >= grid.ndim`` or the order is not in 1..4; at call time if the field
        is not a ``"node"`` field on a ChebyshevGrid of shape ``grid.shape``.

    Notes
    -----
    ``(D u)_{..., i, ...} = sum_j (D^m)_{ij} u_{..., j, ...}`` along ``axis``. Names become
    ``d{name}/dx{axis}`` (``m = 1``) or ``d{m}{name}/dx{axis}{m}``.

    References
    ----------
    - L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.
    """

    grid: ChebyshevGrid
    axis: int = eqx.field(static=True)
    derivative_order: int = eqx.field(static=True)
    order: int | None = eqx.field(static=True, init=False, default=None)
    stencil_width: int | None = eqx.field(static=True, init=False, default=None)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        _validate(self.grid, self.axis, self.derivative_order)

    def _name(self, name: str) -> str:
        m = self.derivative_order
        return f"d{name}/dx{self.axis}" if m == 1 else f"d{m}{name}/dx{self.axis}{m}"

    def __call__(self, u: Field, t: ScalarLike, params: Params) -> Field:
        """Differentiate every component of ``u`` along ``axis``.

        Parameters
        ----------
        u : Field
            ``"node"`` field with data of shape ``(*(N_d + 1), ncomp)``.
        t : Scalar
            Time (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        Field
            Derivative on the same domain and location, in the dtype of ``u.data``.

        Raises
        ------
        ValueError
            If ``u`` is not a ``"node"`` field on a ChebyshevGrid of shape ``grid.shape``.
        """
        if u.location != "node":
            raise ValueError(f"ChebyshevDerivative needs location 'node', got {u.location!r}")
        if not isinstance(u.domain, ChebyshevGrid) or u.domain.shape != self.grid.shape:
            raise ValueError(f"ChebyshevDerivative needs a ChebyshevGrid of shape {self.grid.shape}")
        d = jnp.asarray(_matrix_np(self.grid, self.axis, self.derivative_order), dtype=u.data.dtype)
        out = jnp.moveaxis(jnp.tensordot(d, u.data, axes=(1, self.axis)), 0, self.axis)
        return Field(data=out, domain=u.domain, location=u.location, names=tuple(self._name(n) for n in u.names))


class ChebyshevDirichletProblem(eqx.Module):
    """Final. Collocation of ``u'' - sigma u = f`` on interior nodes with ``u(ends) = (g0, g1)``.

    Parameters
    ----------
    grid : ChebyshevGrid
        One-dimensional Gauss-Lobatto grid.
    sigma : float
        Non-negative shift (static).

    Raises
    ------
    ValueError
        If ``grid.ndim != 1`` or ``sigma < 0``.

    Notes
    -----
    With ``L = D^2 - sigma I`` and ``I`` the interior indices, ``L_II u_I = f_I - L_{I,0} g0 - L_{I,N} g1``
    and ``u_0 = g0``, ``u_N = g1``. ``L_II`` is nonsingular for ``sigma >= 0`` (its eigenvalues are real
    and negative; Gottlieb and Orszag 1977).

    References
    ----------
    - L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.
    - D. Gottlieb, S. A. Orszag, Numerical Analysis of Spectral Methods, SIAM, 1977,
      doi:10.1137/1.9781611970425.
    """

    grid: ChebyshevGrid
    sigma: float = eqx.field(static=True, default=0.0)

    def __init__(self, grid: ChebyshevGrid, sigma: float = 0.0) -> None:
        self.grid = grid
        self.sigma = float(sigma)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.grid.ndim != 1:
            raise ValueError(f"ChebyshevDirichletProblem needs grid.ndim == 1, got ndim={self.grid.ndim}")
        if self.sigma < 0.0:
            raise ValueError(f"sigma={self.sigma} must be >= 0")

    def _full_np(self) -> np.ndarray:
        n1 = self.grid.shape[0] + 1
        return _matrix_np(self.grid, 0, 2) - self.sigma * np.eye(n1)

    def operator(self, dtype: Any) -> lx.MatrixLinearOperator:
        """Return the interior block ``(D^2 - sigma I)_II`` as a lineax matrix operator.

        Parameters
        ----------
        dtype : dtype
            Floating dtype of the matrix.

        Returns
        -------
        lineax.MatrixLinearOperator
            Shape ``(N - 1, N - 1)``.
        """
        return lx.MatrixLinearOperator(jnp.asarray(self._full_np()[1:-1, 1:-1], dtype=dtype))

    def solve(
        self, f: Float[Array, " n1"], solver: AbstractLinearSolver, boundary: tuple[float, float] = (0.0, 0.0)
    ) -> Float[Array, " n1"]:
        """Solve the Dirichlet problem and return the values at every node.

        Parameters
        ----------
        f : Array of shape ``(N + 1,)``
            Right-hand side at the nodes (end values unused).
        solver : AbstractLinearSolver
            Injected linear solver (for example ``DenseLU``).
        boundary : tuple of float
            Static boundary values ``(u(lower), u(upper))``.

        Returns
        -------
        Array of shape ``(N + 1,)``
            ``u`` at the ascending nodes, ends equal to ``boundary``, in the dtype of ``f``.
        """
        g0, g1 = float(boundary[0]), float(boundary[1])
        full = self._full_np()
        lift = jnp.asarray(g0 * full[1:-1, 0] + g1 * full[1:-1, -1], dtype=f.dtype)
        interior = solver.solve(self.operator(f.dtype), f[1:-1] - lift).value
        ends = jnp.asarray([g0, g1], dtype=f.dtype)
        return jnp.concatenate([ends[:1], interior, ends[1:]])

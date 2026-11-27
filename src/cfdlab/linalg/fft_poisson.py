# why: partially Unknown jax.numpy / jax.scipy.fft signatures and untyped lineax, see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportMissingTypeStubs=false
"""Direct fast-transform solver for the cell-centered Poisson/Helmholtz operator of ``PoissonProblem``.

Discretization: the order-2 operator ``A = -Lap_h + sigma`` of ``cfdlab.linalg.poisson`` is a tensor
sum of one-dimensional second differences, and each of them is diagonalized exactly by an orthonormal
trigonometric transform chosen by the side kinds of its axis (Schumann and Sweet 1988):

- periodic: discrete Fourier transform, eigenvalue ``(4/h^2) sin^2(pi k / n)``;
- Dirichlet on both sides (``u_g = -u_0``): DST-II, ``(4/h^2) sin^2(pi (k+1) / (2n))``;
- Neumann on both sides (``u_g = u_0``): DCT-II, ``(4/h^2) sin^2(pi k / (2n))``;
- Neumann low and Dirichlet high: DCT-IV, Dirichlet low and Neumann high: DST-IV, both
  ``(4/h^2) sin^2(pi (2k+1) / (4n))``.

The eigenvalues are ``PoissonProblem.eigenvalues`` (tensor sum over axes plus ``sigma``). The solve is
``u = T^{-1} (T b / lambda)`` with ``T`` the product of the per-axis transforms. ``jax.scipy.fft``
0.12 implements DCT type 2 only (measured: types 1, 3 and 4 raise ``NotImplementedError``), so DST-II
is ``flip(dct((-1)^j x))`` with inverse ``(-1)^j idct(flip(X))``, and DCT-IV/DST-IV use one complex
FFT of length ``2n`` with pre- and post-twiddles (Makhoul 1980); every transform is orthonormal.

Design order: exact inverse of the order-2 operator (direct solver, no iteration); the residual
``max |A u - b|`` is at round-off of the summed-term scale ``max(|A| |u| + |b|)``, with
``O(log n)`` operations per entry (Cooley and Tukey 1965; Higham 2002, section 24.1).

AD modes: the solve is a linear map of FFTs and scalings with no loop; forward and reverse mode are
exact, ``vmap`` and ``jit`` are supported.

Invariants: a zero eigenvalue occurs only without Dirichlet sides and with ``sigma == 0`` (it is
exactly ``0.0`` because ``sin(0) == 0``); then ``b`` is projected to zero mean (the compatibility
condition), the zero mode of ``u`` is set to zero, so ``u`` is the zero-mean solution, and the
removed mean is returned. ``FFTPoissonSolver.solve`` then reports ``residual_norm == |mean b|``.

Limitations: ``UniformGrid`` and homogeneous side kinds of ``PoissonProblem`` only; the operator
handed to ``FFTPoissonSolver.solve`` is used only for the residual, the solve always inverts
``self.problem``. Complex intermediates use ``jnp.result_type(b, 1j)``.

References
----------
- Schumann, U. and Sweet, R. A. (1988). Fast Fourier transforms for direct solution of Poisson's
  equation with staggered boundary conditions. J. Comput. Phys. 75, 123-137.
  doi:10.1016/0021-9991(88)90102-7
- Makhoul, J. (1980). A fast cosine transform in one and two dimensions. IEEE Trans. Acoust.,
  Speech, Signal Process. 28, 27-34. doi:10.1109/TASSP.1980.1163351
- Strang, G. (1999). The discrete cosine transform. SIAM Rev. 41, 135-147.
  doi:10.1137/S0036144598336745
- Cooley, J. W. and Tukey, J. W. (1965). An algorithm for the machine calculation of complex Fourier
  series. Math. Comp. 19, 297-301. doi:10.1090/S0025-5718-1965-0178586-1
- Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms, 2nd ed.
  doi:10.1137/1.9780898718027
"""

import math
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
import jax.scipy.fft as jsfft
import lineax as lx
from jaxtyping import Array, Float

from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution, PyTree
from cfdlab.linalg.poisson import PoissonProblem, SideKind

__all__ = ["FFTPoissonSolver", "fft_poisson_solve"]

_Transform = Callable[[Array, int], Array]


def _alternating(n: int, axis: int, ndim: int, dtype: jnp.dtype) -> Array:
    """Return ``(-1)^j`` along ``axis``, shaped for broadcasting against an array of rank ``ndim``."""
    sign = jnp.where(jnp.arange(n) % 2 == 0, 1.0, -1.0).astype(dtype)
    return sign.reshape(tuple(n if q == axis % ndim else 1 for q in range(ndim)))


def _dct2(x: Array, axis: int) -> Array:
    """Orthonormal DCT-II along ``axis``.

    ``X_k = sqrt(2/n) c_k sum_j x_j cos(pi k (2j+1) / (2n))`` with ``c_0 = 1/sqrt 2``, ``c_k = 1`` otherwise.
    """
    return jsfft.dct(x, type=2, axis=axis, norm="ortho")


def _idct2(x: Array, axis: int) -> Array:
    """Inverse (transpose) of ``_dct2`` along ``axis``."""
    return jsfft.idct(x, type=2, axis=axis, norm="ortho")


def _dst2(x: Array, axis: int) -> Array:
    """Orthonormal DST-II along ``axis``.

    ``X_k = sqrt(2/n) d_k sum_j x_j sin(pi (k+1) (2j+1) / (2n))`` with ``d_{n-1} = 1/sqrt 2``, ``d_k = 1`` otherwise.

    Computed as ``flip(dct((-1)^j x))``: ``cos(pi (n-1-k) (2j+1) / (2n)) = (-1)^j sin(pi (k+1) (2j+1) / (2n))``.
    """
    sign = _alternating(x.shape[axis], axis, x.ndim, x.dtype)
    return jnp.flip(_dct2(sign * x, axis), axis=axis)


def _idst2(x: Array, axis: int) -> Array:
    """Inverse (transpose) of ``_dst2`` along ``axis``: ``(-1)^j idct(flip(X))``."""
    sign = _alternating(x.shape[axis], axis, x.ndim, x.dtype)
    return sign * _idct2(jnp.flip(x, axis=axis), axis)


def _fft4(x: Array, axis: int) -> Array:
    """Return ``sqrt(2/n) sum_j x_j exp(-i pi (2j+1) (2k+1) / (4n))``, ``k = 0..n-1``, along ``axis`` (complex).

    ``(2j+1)(2k+1) / (4n) = 2 jk / (2n) + j / (2n) + (2k+1) / (4n)``, so the sum is a length-``2n`` FFT of the
    zero-padded pre-twiddled ``x_j exp(-i pi j / (2n))``, post-multiplied by ``exp(-i pi (2k+1) / (4n))``.
    """
    y = jnp.moveaxis(x, axis, -1)
    n = y.shape[-1]
    cdtype = jnp.result_type(y, 1j)
    j = jnp.arange(n, dtype=y.dtype)
    pre = jnp.exp((-1j * math.pi / (2 * n)) * j).astype(cdtype)
    post = (math.sqrt(2.0 / n) * jnp.exp((-1j * math.pi / (4 * n)) * (2.0 * j + 1.0))).astype(cdtype)
    z = jnp.fft.fft(y.astype(cdtype) * pre, n=2 * n, axis=-1)[..., :n] * post
    return jnp.moveaxis(z, -1, axis)


def _dct4(x: Array, axis: int) -> Array:
    """Orthonormal DCT-IV along ``axis``, its own inverse: ``X_k = sqrt(2/n) sum_j x_j cos(pi (2j+1)(2k+1) / (4n))``."""
    return jnp.real(_fft4(x, axis)).astype(x.dtype)


def _dst4(x: Array, axis: int) -> Array:
    """Orthonormal DST-IV along ``axis``, its own inverse: ``X_k = sqrt(2/n) sum_j x_j sin(pi (2j+1)(2k+1) / (4n))``."""
    return (-jnp.imag(_fft4(x, axis))).astype(x.dtype)


def _real_pair(low: SideKind, high: SideKind) -> tuple[_Transform, _Transform]:
    """Return (forward, inverse) real transforms of a non-periodic axis with side kinds ``(low, high)``."""
    if low == "dirichlet" and high == "dirichlet":
        return _dst2, _idst2
    if low == "neumann" and high == "neumann":
        return _dct2, _idct2
    if low == "neumann":
        return _dct4, _dct4
    return _dst4, _dst4


def _singular(problem: PoissonProblem) -> bool:
    """Return whether ``problem`` has a zero eigenvalue: no Dirichlet side and ``sigma == 0`` (static)."""
    return problem.sigma == 0.0 and all(k != "dirichlet" for pair in problem.kinds for k in pair)


def fft_poisson_solve(
    problem: PoissonProblem, b: Float[Array, "*shape"]
) -> tuple[Float[Array, "*shape"], Float[Array, ""]]:
    """Solve ``(-Lap_h + sigma) u = b`` exactly by fast trigonometric transforms.

    Parameters
    ----------
    problem : PoissonProblem
        Operator, side kinds and grid; ``b`` lives on ``problem.grid.shape`` cells.
    b : Array of shape ``grid.shape``
        Right-hand side (float32 or float64).

    Returns
    -------
    u : Array of shape ``grid.shape``
        Solution, same dtype as ``b``; the zero-mean solution of the projected system if singular.
    removed_mean : Array of shape ()
        ``mean(b)``, which was subtracted from ``b`` before the solve, if the operator is singular
        (no Dirichlet side, ``sigma == 0``); exactly ``0`` otherwise. Same dtype as ``b``.

    Raises
    ------
    ValueError
        If ``b.shape != problem.grid.shape``.

    Notes
    -----
    With ``T = T_0 x ... x T_{D-1}`` the per-axis orthonormal transforms of the module docstring and
    ``Lambda = problem.eigenvalues()``, ``u = T^{-1} [(T b) / Lambda]``. Non-periodic axes are
    transformed first (real arithmetic), periodic axes last by one complex ``fftn``; the eigenvalues
    are real and invariant under ``k -> n - k``, so the result is real up to round-off and its real
    part is returned. In the singular case ``Lambda_0 = 0`` exactly; ``b`` is replaced by
    ``b - mean(b)``, the division uses ``1`` at the zero mode and the zero mode of ``T u`` is set to
    zero, which makes ``mean(u) = 0`` (the zero mode of every transform used is the constant vector).
    """
    grid = problem.grid
    if b.shape != grid.shape:
        raise ValueError(f"b has shape {b.shape}, expected grid.shape {grid.shape}")
    dtype = b.dtype
    lam = problem.eigenvalues().astype(dtype)
    singular = _singular(problem)
    if singular:
        removed = jnp.mean(b)
        b = b - removed
        zero_mode = jnp.zeros(grid.shape, dtype=bool).at[(0,) * grid.ndim].set(True)
        lam = jnp.where(zero_mode, jnp.ones((), dtype), lam)
    else:
        removed = jnp.zeros((), dtype)
        zero_mode = None

    periodic = tuple(d for d, (low, _) in enumerate(problem.kinds) if low == "periodic")
    pairs = {d: _real_pair(low, high) for d, (low, high) in enumerate(problem.kinds) if low != "periodic"}

    x = b
    for d, (fwd, _) in pairs.items():
        x = fwd(x, d)
    if periodic:
        xc = jnp.fft.fftn(x.astype(jnp.result_type(x, 1j)), axes=periodic)
        xc = xc / lam
        if zero_mode is not None:
            xc = jnp.where(zero_mode, jnp.zeros((), xc.dtype), xc)
        x = jnp.real(jnp.fft.ifftn(xc, axes=periodic)).astype(dtype)
    else:
        x = x / lam
        if zero_mode is not None:
            x = jnp.where(zero_mode, jnp.zeros((), dtype), x)
    for d, (_, inv) in reversed(pairs.items()):
        x = inv(x, d)
    return x, removed


class FFTPoissonSolver(AbstractLinearSolver):
    """Final. Direct transform solver for ``problem`` as an ``AbstractLinearSolver``.

    Parameters
    ----------
    problem : PoissonProblem
        The operator this solver inverts (``fft_poisson_solve``).

    Notes
    -----
    ``solve(op, b)`` returns ``LinearSolution(u, num_steps=0, residual_norm=max |b - op.mv(u)|,
    converged=True)`` with ``u`` from ``fft_poisson_solve(problem, b)``. The whole residual norm is under
    ``jax.lax.stop_gradient`` (a non-differentiable diagnostic: no tangent from ``u``, ``op`` or ``b``); for an
    incompatible right-hand side of a singular problem it equals
    ``|mean b|`` (the removed mean). ``op`` must be ``problem.operator(b.dtype)``: the solver inverts
    ``problem``, never ``op``, and uses ``op`` only for the residual; ``solve`` raises ValueError at trace time
    when the input or output structure of ``op`` differs from ``(grid.shape, b.dtype)``. Derivatives flow
    through ``b`` only (``op`` carries no tangent into ``u``). ``x0`` is ignored (direct solver).

    References
    ----------
    - Schumann, U. and Sweet, R. A. (1988). doi:10.1016/0021-9991(88)90102-7
    """

    problem: PoissonProblem

    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution:
        """Solve ``op u = b`` by ``fft_poisson_solve(self.problem, b)``.

        Parameters
        ----------
        op : lineax.AbstractLinearOperator
            Must be ``self.problem.operator(b.dtype)``; used only for the residual norm.
        b : Array of shape ``grid.shape``
            Right-hand side.
        x0 : PyTree, optional
            Ignored.

        Returns
        -------
        LinearSolution
            ``value = u``, ``num_steps = 0`` (int32), ``residual_norm = max |b - op.mv(u)|`` in the
            dtype of ``b`` under ``stop_gradient`` (no tangent), ``converged = True``.

        Raises
        ------
        ValueError
            If ``b.shape != problem.grid.shape``, or if ``op.in_structure()`` or ``op.out_structure()`` is not
            an array structure of shape ``grid.shape`` and dtype ``b.dtype`` (trace time).
        """
        u, _ = fft_poisson_solve(self.problem, b)
        shape, dtype = tuple(self.problem.grid.shape), jnp.dtype(jnp.asarray(b).dtype)
        structures = {
            "in_structure": cast(object, op.in_structure()),
            "out_structure": cast(object, op.out_structure()),
        }
        for name, struct in structures.items():
            got_shape: Any = getattr(struct, "shape", None)
            got_dtype: Any = getattr(struct, "dtype", None)
            if got_shape is None or tuple(got_shape) != shape or jnp.dtype(got_dtype) != dtype:
                raise ValueError(
                    f"FFTPoissonSolver.solve: op.{name}() must have shape {shape} and dtype {dtype} "
                    f"(op = problem.operator(b.dtype)), got shape {got_shape} and dtype {got_dtype}"
                )
        r = cast("Array", b - op.mv(jax.lax.stop_gradient(u)))
        return LinearSolution(
            value=u,
            num_steps=jnp.zeros((), jnp.int32),
            residual_norm=jax.lax.stop_gradient(jnp.max(jnp.abs(r))),
            converged=jnp.ones((), bool),
        )

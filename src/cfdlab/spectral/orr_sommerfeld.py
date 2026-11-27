"""Orr-Sommerfeld eigenvalue problem for plane Poiseuille flow by Chebyshev collocation.

Discretization
    Plane Poiseuille flow ``U = 1 - y^2`` on ``[-1, 1]`` (Orszag 1971, eq. 1; Trefethen 2000,
    Program 40): ``(U - c)(D^2 - alpha^2) v - U'' v = (D^2 - alpha^2)^2 v / (i alpha Re)`` with
    ``v = Dv = 0`` at the walls. Collocation on the ``m = n - 1`` interior nodes of
    ``ChebyshevGrid((n,), (-1,), (1,))``; the clamped condition enters through ``v = (1 - y^2) w``:
    ``D4c = (diag(1 - y^2) D^4 - 8 diag(y) D^3 - 12 D^2) diag(s)`` with ``s_j = 1 / (1 - y_j^2)``
    inside and 0 at the walls, restricted to interior rows and columns. ``L = D2 - alpha^2 I`` and
    ``A = diag(1 - y^2) L + 2 I - (D4c - 2 alpha^2 D2 + alpha^4 I) / (i alpha Re)``; the eigenvalues
    ``c`` of ``A v = c L v`` are ``eigvals(solve(L, A))``. The critical point minimizes, over
    ``alpha``, the Reynolds number at which the largest growth rate ``max Im c`` changes sign.
Design order
    None (spectral): exact on clamped polynomials of degree at most ``n``; eigenvalues converge
    geometrically in ``n``.
AD modes
    Forward-only (not claimed in section 6): non-symmetric ``eig`` and SciPy root finding. The
    matrices are setup-time float64 NumPy constants cast with ``jnp.asarray``.
Invariants
    ``L`` is invertible (negative definite in the continuum), so the pencil has exactly ``n - 1``
    finite eigenvalues and no spurious infinite modes (Dongarra, Straughan and Walker 1996).
Limitations
    ``U = 1 - y^2`` only. The round-off of ``D^4`` grows like ``O(n^8)``; the critical Reynolds
    number is resolved to about 1e-4 relative for ``40 <= n <= 56`` and degrades above. Complex
    eigenvalues need ``jax_enable_x64`` for complex128 (complex64 otherwise).

References
----------
- S. A. Orszag, J. Fluid Mech. 50, 689-703, 1971, doi:10.1017/S0022112071002842.
- L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.
- J. J. Dongarra, B. Straughan, D. W. Walker, Appl. Numer. Math. 22, 399-434, 1996,
  doi:10.1016/S0168-9274(96)00049-9.
"""

import jax.numpy as jnp
import numpy as np
import scipy.optimize
from jaxtyping import Array, Complex, Float

# Private imports: the float64 NumPy setup builders of the two Chebyshev modules (section 2.2 "setup-time NumPy");
# the public functions cast to the default JAX float, which is float32 without jax_enable_x64.
from cfdlab.grids.chebyshev import ChebyshevGrid, _gauss_lobatto_nodes
from cfdlab.spectral.chebyshev import _matrix_np

__all__ = ["critical_point", "max_growth", "orr_sommerfeld_eigenvalues", "orr_sommerfeld_operator"]


def _validate(n: int, alpha: float, re: float) -> None:
    if n < 8:
        raise ValueError(f"n={n} must be at least 8")
    if not alpha > 0.0:
        raise ValueError(f"alpha={alpha} must be positive")
    if not re > 0.0:
        raise ValueError(f"re={re} must be positive")


def _operator_np(n: int, alpha: float, re: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(A, L)`` as complex128 and float64 NumPy arrays on the interior nodes."""
    _validate(n, alpha, re)
    grid = ChebyshevGrid((n,), (-1.0,), (1.0,))
    d2, d3, d4 = (_matrix_np(grid, 0, k) for k in (2, 3, 4))
    y = _gauss_lobatto_nodes(n, -1.0, 1.0)
    s = np.zeros(n + 1)
    s[1:-1] = 1.0 / (1.0 - y[1:-1] ** 2)
    d4c = ((1.0 - y**2)[:, None] * d4 - 8.0 * y[:, None] * d3 - 12.0 * d2) * s[None, :]
    inner = slice(1, n)
    eye = np.eye(n - 1)
    d2i, d4i, yi = d2[inner, inner], d4c[inner, inner], y[inner]
    lap = d2i - alpha**2 * eye
    a = (1.0 - yi**2)[:, None] * lap + 2.0 * eye - (d4i - 2.0 * alpha**2 * d2i + alpha**4 * eye) / (1j * alpha * re)
    return a, lap


def _eigenvalues_np(n: int, alpha: float, re: float) -> np.ndarray:
    """Return the complex128 phase speeds by a float64 NumPy eigensolve (independent of jax_enable_x64 and device)."""
    a, lap = _operator_np(n, alpha, re)
    return np.linalg.eigvals(np.linalg.solve(lap, a))


def orr_sommerfeld_operator(n: int, alpha: float, re: float) -> tuple[Complex[Array, "m m"], Float[Array, "m m"]]:
    """Return the Orr-Sommerfeld pencil ``(A, L)`` on the ``m = n - 1`` interior Chebyshev nodes.

    Parameters
    ----------
    n : int
        Number of Chebyshev intervals (``n + 1`` Gauss-Lobatto nodes), at least 8.
    alpha : float
        Streamwise wavenumber, positive.
    re : float
        Reynolds number based on the centreline velocity and half-width, positive.

    Returns
    -------
    tuple of Arrays of shape ``(n - 1, n - 1)``
        ``A`` (complex) and ``L`` (real) with ``A v = c L v``, in the default JAX dtypes.

    Raises
    ------
    ValueError
        If ``n < 8``, ``alpha <= 0`` or ``re <= 0``.

    Notes
    -----
    ``L = D2 - alpha^2 I``,
    ``A = diag(1 - y^2) L + 2 I - (D4c - 2 alpha^2 D2 + alpha^4 I) / (i alpha Re)``, with the clamped
    fourth-derivative matrix ``D4c = (diag(1 - y^2) D^4 - 8 diag(y) D^3 - 12 D^2) diag(s)``,
    ``s = 1 / (1 - y^2)`` inside and 0 at the walls, restricted to interior rows and columns.

    References
    ----------
    - S. A. Orszag, J. Fluid Mech. 50, 1971, doi:10.1017/S0022112071002842.
    - L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, Program 40, doi:10.1137/1.9780898719598.

    Examples
    --------
    >>> a, lap = orr_sommerfeld_operator(8, 1.0, 100.0)
    >>> a.shape, lap.shape
    ((7, 7), (7, 7))
    """
    a, lap = _operator_np(n, alpha, re)
    return jnp.asarray(a), jnp.asarray(lap)


def orr_sommerfeld_eigenvalues(n: int, alpha: float, re: float) -> Complex[Array, " m"]:
    """Return the ``n - 1`` eigenvalues ``c`` of the Orr-Sommerfeld pencil ``A v = c L v``.

    Parameters
    ----------
    n : int
        Number of Chebyshev intervals, at least 8.
    alpha : float
        Streamwise wavenumber, positive.
    re : float
        Reynolds number, positive.

    Returns
    -------
    Array of shape ``(n - 1,)``
        Complex phase speeds ``c`` (unordered); ``Im c > 0`` is a growing mode.

    Raises
    ------
    ValueError
        If ``n < 8``, ``alpha <= 0`` or ``re <= 0``.

    Notes
    -----
    ``c = eigvals(solve(L, A))``; ``L`` is invertible, so there are no infinite eigenvalues.
    Forward-only (non-symmetric eigenproblem). The eigensolve runs in float64 NumPy (``_eigenvalues_np``), so the
    spectrum does not depend on ``jax_enable_x64`` or on the default device (JAX's non-symmetric ``eig`` is CPU-only);
    the result is then cast to the default JAX complex dtype.

    References
    ----------
    - L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, Program 40, doi:10.1137/1.9780898719598.
    """
    return jnp.asarray(_eigenvalues_np(n, alpha, re))


def max_growth(n: int, alpha: float, re: float) -> float:
    """Return the largest growth rate ``max Im c`` of the Orr-Sommerfeld spectrum (forward-only).

    Parameters
    ----------
    n : int
        Number of Chebyshev intervals, at least 8.
    alpha : float
        Streamwise wavenumber, positive.
    re : float
        Reynolds number, positive.

    Returns
    -------
    float
        ``max_k Im c_k``; positive means linearly unstable. Computed in float64 NumPy, independent of
        ``jax_enable_x64`` and of the default device.

    Raises
    ------
    ValueError
        If ``n < 8``, ``alpha <= 0`` or ``re <= 0``.
    """
    return float(np.max(np.imag(_eigenvalues_np(n, alpha, re))))


def critical_point(
    n: int, *, alpha_bounds: tuple[float, float] = (0.98, 1.06), re_bracket: tuple[float, float] = (5000.0, 7000.0)
) -> tuple[float, float]:
    """Return the critical point ``(alpha_c, Re_c)`` of plane Poiseuille flow (forward-only, SciPy).

    Parameters
    ----------
    n : int
        Number of Chebyshev intervals, at least 8.
    alpha_bounds : tuple of float
        Increasing bounds of the wavenumber search.
    re_bracket : tuple of float
        Increasing, positive Reynolds-number bracket in which the growth rate changes sign for every
        searched ``alpha``.

    Returns
    -------
    tuple of float
        ``(alpha_c, Re_c)``: the minimum over ``alpha`` of the neutral Reynolds number.

    Raises
    ------
    ValueError
        If ``n < 8``, ``alpha_bounds`` or ``re_bracket`` is not increasing (or not positive), or the
        growth rate has no sign change over ``re_bracket`` at a searched ``alpha``.

    Notes
    -----
    For each ``alpha``, ``Re_n(alpha)`` is the root of ``max_growth(n, alpha, .)`` on ``re_bracket``
    by ``scipy.optimize.brentq`` (``xtol = 1e-9``, ``rtol = 4 eps``); then
    ``scipy.optimize.minimize_scalar(method="bounded", xatol=1e-9)`` minimizes ``Re_n`` over
    ``alpha_bounds``.

    References
    ----------
    - S. A. Orszag, J. Fluid Mech. 50, 1971, doi:10.1017/S0022112071002842.
    """
    if n < 8:
        raise ValueError(f"n={n} must be at least 8")
    a_lo, a_hi = (float(v) for v in alpha_bounds)
    r_lo, r_hi = (float(v) for v in re_bracket)
    if not 0.0 < a_lo < a_hi:
        raise ValueError(f"alpha_bounds={alpha_bounds} must be positive and increasing")
    if not 0.0 < r_lo < r_hi:
        raise ValueError(f"re_bracket={re_bracket} must be positive and increasing")
    rtol = np.float64(4.0) * np.finfo(np.float64).eps

    def neutral_re(alpha: float) -> float:
        g_lo, g_hi = max_growth(n, alpha, r_lo), max_growth(n, alpha, r_hi)
        if not g_lo * g_hi < 0.0:
            raise ValueError(
                f"re_bracket={re_bracket}: growth rate has no sign change at alpha={alpha} ({g_lo:.3e}, {g_hi:.3e})"
            )
        root, info = scipy.optimize.brentq(
            lambda re: max_growth(n, alpha, re), r_lo, r_hi, xtol=1e-9, rtol=rtol, full_output=True
        )
        if not info.converged:
            raise RuntimeError(f"brentq did not converge at alpha={alpha}: {info.flag}")
        return float(root)

    res = scipy.optimize.minimize_scalar(neutral_re, bounds=(a_lo, a_hi), method="bounded", options={"xatol": 1e-9})
    alpha_c = float(res.x)
    return alpha_c, neutral_re(alpha_c)

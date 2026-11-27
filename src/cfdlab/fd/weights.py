"""Exact rational finite-difference weights (Fornberg 1988) and an exact linear solve.

Discretization
    Weights `w_j` such that `sum_j w_j u(x_j)` approximates `d^m u / dx^m` at `x0` from point
    values on arbitrary distinct nodes, computed with Fornberg's recursion (Fornberg 1988,
    doi:10.1090/S0025-5718-1988-0935077-0) in `fractions.Fraction` arithmetic. Convenience
    wrappers return the central, staggered (half-integer offsets) and upwind-biased stencils
    used by the Phase 01 operators.

Design order
    The stencil on `n` points is exact for polynomials of degree `<= n - 1`, so the order of a
    derivative of order `m` is `n - m` in general and one higher for symmetric stencils.
    `central_weights(p, m)` has order `p`, `staggered_weights(p, m)` order `p`, and
    `upwind_weights(p, +-1)` order `p`.

AD modes
    Not applicable: the functions are pure Python on exact rationals with static arguments
    (no JAX arrays). Callers convert the weights to Python floats once at apply time, so the
    array dtype is preserved.

Invariants
    Results are exact: the weights reproduce every monomial of degree `< n` to equality in
    `Fraction`; central first-derivative weights are antisymmetric (`D 1 = 0`) and second
    derivative weights symmetric; mirrored upwind weights satisfy `w'_j = -w_{-j}`.

Limitations
    Cost is `O(n^2 m)` Fraction operations; intended for stencils of at most a few tens of
    points. Supported named orders: central 2, 4, 6 (derivative 1 or 2), staggered 2, 4, 6
    (derivative 0 or 1), upwind 1 and 3.
"""

from fractions import Fraction

__all__ = ["central_weights", "fornberg_weights", "solve_rational", "staggered_weights", "upwind_weights"]

_CENTRAL_ORDERS = (2, 4, 6)
_UPWIND_ORDERS = (1, 3)


def fornberg_weights(derivative: int, x0: Fraction, points: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    """Finite-difference weights of one derivative order on arbitrary nodes (exact).

    Parameters
    ----------
    derivative : int
        Derivative order `m >= 0` (0 gives Lagrange interpolation weights).
    x0 : Fraction
        Evaluation point.
    points : tuple of Fraction
        Distinct node coordinates `x_0, ..., x_{n-1}`, with `n >= m + 1`.

    Returns
    -------
    tuple of Fraction
        Weights `w_j` with `d^m u / dx^m (x0) ~ sum_j w_j u(x_j)`, in the order of `points`.

    Raises
    ------
    ValueError
        If `derivative < 0`, there are fewer than `derivative + 1` points, or points repeat.

    Notes
    -----
    Fornberg's recursion builds the weights `c[j][k]` of derivative `k` on the first `i + 1`
    nodes from those on the first `i` nodes. With `a_j = x_j - x0` and
    `prod_i = prod_{j < i} (x_i - x_j)`:

    `c_i^k = (prod_{i-1} / prod_i) (k c_{i-1}^{k-1}(i-1) - a_{i-1} c_{i-1}^k(i-1))`,
    `c_j^k <- (a_i c_j^k - k c_j^{k-1}) / (x_i - x_j)`.

    The weights are exact for polynomials of degree `<= n - 1`.

    References
    ----------
    Fornberg, B. (1988). Generation of finite difference formulas on arbitrarily spaced grids.
    Math. Comp. 51, 699-706. doi:10.1090/S0025-5718-1988-0935077-0
    """
    if derivative < 0:
        raise ValueError(f"derivative must be >= 0, got {derivative}")
    n = len(points)
    if n < derivative + 1:
        raise ValueError(f"derivative {derivative} needs at least {derivative + 1} points, got {n}")
    if len(set(points)) != n:
        raise ValueError(f"points must be distinct, got {points}")
    m = derivative
    c = [[Fraction(0)] * (m + 1) for _ in range(n)]
    c[0][0] = Fraction(1)
    c1 = Fraction(1)
    c4 = points[0] - x0
    for i in range(1, n):
        mn = min(i, m)
        c2 = Fraction(1)
        c5 = c4
        c4 = points[i] - x0
        for j in range(i):
            c3 = points[i] - points[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[i][k] = c1 * (k * c[i - 1][k - 1] - c5 * c[i - 1][k]) / c2
                c[i][0] = -c1 * c5 * c[i - 1][0] / c2
            for k in range(mn, 0, -1):
                c[j][k] = (c4 * c[j][k] - k * c[j][k - 1]) / c3
            c[j][0] = c4 * c[j][0] / c3
        c1 = c2
    return tuple(c[j][m] for j in range(n))


def central_weights(order: int, derivative: int) -> tuple[tuple[int, ...], tuple[Fraction, ...]]:
    """Central-difference stencil on integer offsets `-p/2 .. p/2`.

    Parameters
    ----------
    order : int
        Design order `p`, one of 2, 4, 6.
    derivative : int
        1 or 2.

    Returns
    -------
    offsets : tuple of int
        `(-p/2, ..., p/2)`.
    weights : tuple of Fraction
        Weights for unit spacing; divide by `h**derivative`.

    Raises
    ------
    ValueError
        If `order` is not 2, 4 or 6, or `derivative` is not 1 or 2.

    Notes
    -----
    First derivative `[-1, 0, 1]/2`, `[1, -8, 0, 8, -1]/12`, `[-1, 9, -45, 0, 45, -9, 1]/60`;
    second derivative `[1, -2, 1]`, `[-1, 16, -30, 16, -1]/12`,
    `[2, -27, 270, -490, 270, -27, 2]/180`. Truncation error is `O(h^p)`.

    References
    ----------
    Fornberg, B. (1988). Math. Comp. 51, 699-706. doi:10.1090/S0025-5718-1988-0935077-0
    """
    if order not in _CENTRAL_ORDERS:
        raise ValueError(f"central order must be one of {_CENTRAL_ORDERS}, got {order}")
    if derivative not in (1, 2):
        raise ValueError(f"central derivative must be 1 or 2, got {derivative}")
    m = order // 2
    offsets = tuple(range(-m, m + 1))
    return offsets, fornberg_weights(derivative, Fraction(0), tuple(Fraction(o) for o in offsets))


def staggered_weights(order: int, derivative: int) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Staggered stencil on `p` half-integer offsets, evaluated at offset 0.

    Parameters
    ----------
    order : int
        Design order `p` (number of points), one of 2, 4, 6.
    derivative : int
        0 (midpoint interpolant) or 1 (first derivative).

    Returns
    -------
    offsets : tuple of Fraction
        `(-(p-1)/2, ..., (p-1)/2)`, all odd multiples of 1/2.
    weights : tuple of Fraction
        Weights for unit spacing; divide by `h**derivative`.

    Raises
    ------
    ValueError
        If `order` is not 2, 4 or 6, or `derivative` is not 0 or 1.

    Notes
    -----
    Examples: `p = 2` gives `[-1, 1]` (derivative) and `[1/2, 1/2]` (interpolant); `p = 4`
    gives `[1, -27, 27, -1]/24` and `[-1, 9, 9, -1]/16`. The interpolant is exact for degree
    `p - 1`, the derivative for degree `p`.

    References
    ----------
    Fornberg, B. (1988). Math. Comp. 51, 699-706. doi:10.1090/S0025-5718-1988-0935077-0
    """
    if order not in _CENTRAL_ORDERS:
        raise ValueError(f"staggered order must be one of {_CENTRAL_ORDERS}, got {order}")
    if derivative not in (0, 1):
        raise ValueError(f"staggered derivative must be 0 or 1, got {derivative}")
    m = order // 2
    offsets = tuple(Fraction(2 * k - 1, 2) for k in range(-m + 1, m + 1))
    return offsets, fornberg_weights(derivative, Fraction(0), offsets)


def upwind_weights(order: int, direction: int) -> tuple[tuple[int, ...], tuple[Fraction, ...]]:
    """Upwind-biased first-derivative stencil.

    Parameters
    ----------
    order : int
        1 (offsets `-1, 0`) or 3 (offsets `-2 .. 1`).
    direction : int
        +1 (wind toward +x, bias to lower indices) or -1 (mirror image).

    Returns
    -------
    offsets : tuple of int
        Increasing integer offsets.
    weights : tuple of Fraction
        Weights for unit spacing; divide by `h`.

    Raises
    ------
    ValueError
        If `order` is not 1 or 3, or `direction` is not +1 or -1.

    Notes
    -----
    Direction +1, order 3: `[1/6, -1, 1/2, 1/3]` on offsets `-2..1`. Direction -1 uses
    `w'_j = -w_{-j}`.

    References
    ----------
    Fornberg, B. (1988). Math. Comp. 51, 699-706. doi:10.1090/S0025-5718-1988-0935077-0
    """
    if order not in _UPWIND_ORDERS:
        raise ValueError(f"upwind order must be one of {_UPWIND_ORDERS}, got {order}")
    if direction not in (1, -1):
        raise ValueError(f"upwind direction must be +1 or -1, got {direction}")
    offsets = (-1, 0) if order == 1 else (-2, -1, 0, 1)
    if direction == -1:
        offsets = tuple(-o for o in reversed(offsets))
    return offsets, fornberg_weights(1, Fraction(0), tuple(Fraction(o) for o in offsets))


def solve_rational(a: tuple[tuple[Fraction, ...], ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    """Solve `A x = b` exactly by Gaussian elimination with row pivoting.

    Parameters
    ----------
    a : tuple of tuple of Fraction
        Square matrix, row-major.
    b : tuple of Fraction
        Right-hand side of the same length.

    Returns
    -------
    tuple of Fraction
        The exact solution `x`.

    Raises
    ------
    ValueError
        If the system is empty, `A` is not square, `b` has the wrong length, or `A` is singular.

    Notes
    -----
    Over the rationals no pivot growth or round-off occurs; any nonzero pivot is valid, and
    the first nonzero entry in the column is taken. Inputs are not modified.
    """
    n = len(a)
    if n == 0:
        raise ValueError("system is empty")
    if any(len(row) != n for row in a):
        raise ValueError(f"matrix must be square, got row lengths {[len(r) for r in a]} for {n} rows")
    if len(b) != n:
        raise ValueError(f"right-hand side length {len(b)} does not match matrix size {n}")
    m = [[*row, rhs] for row, rhs in zip(a, b, strict=True)]
    for col in range(n):
        piv = next((r for r in range(col, n) if m[r][col] != 0), None)
        if piv is None:
            raise ValueError("matrix is singular")
        m[col], m[piv] = m[piv], m[col]
        p = m[col][col]
        m[col] = [v / p for v in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0:
                f = m[r][col]
                m[r] = [v - f * w for v, w in zip(m[r], m[col], strict=True)]
    return tuple(m[i][n] for i in range(n))

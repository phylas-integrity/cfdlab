"""Fixed-stencil upwind-biased linear reconstruction of order 1, 3 and 5, and the exact stencil coefficients.

Discretization
    The face value of cell ``i`` at ``x_{i+1/2}`` is that of the degree ``k - 1`` polynomial whose cell
    averages over cells ``i + s, ..., i + s + k - 1`` match the data: ``w_minus_{i+1/2} = sum_q c_q
    w_{i+s+q}``. ``face_coefficients(k, s)`` derives ``c`` in exact ``Fraction`` arithmetic by
    differentiating the Lagrange interpolant of the primitive function at the ``k + 1`` cell edges
    (Shu and Osher 1989). ``UpwindLinear(order)`` uses the centred stencil
    ``s = -(order - 1)/2``: order 3 has ``c = (-1/6, 5/6, 1/3)``, order 5 ``c = (2, -13, 47, 27,
    -3)/60`` (the WENO5 ideal-weight combination). ``w_plus`` mirrors the stencil: ``w_plus_{i-1/2} =
    sum_q c_q w_{i-s-q}``, evaluated in the same order, so mirror symmetry holds bitwise.

Design order
    ``order`` on smooth data (exact for polynomials of degree ``order - 1``).

AD modes
    ``jvp`` and ``vjp``: linear in the data.

Invariants
    Mirror symmetry; coefficients sum to one (consistency).

Limitations
    Not monotone for order 3 and 5 (Godunov's theorem); it is the linear limit of ENO and WENO, the
    subject of the von Neumann test, not a shock-capturing scheme.

References
----------
- Shu, C.-W., and Osher, S. (1989). Efficient implementation of essentially non-oscillatory
  shock-capturing schemes, II. doi:10.1016/0021-9991(89)90222-2
- Jiang, G.-S., and Shu, C.-W. (1996). Efficient implementation of weighted ENO schemes.
  doi:10.1006/jcph.1996.0130
"""

from fractions import Fraction

import equinox as eqx
from jaxtyping import Array, Float

from cfdlab.fv.reconstruction.constant import AbstractReconstruction, cells, check_padded

__all__ = ["UpwindLinear", "face_coefficients"]


def _lagrange_derivative(edges: list[Fraction], idx: int, x: Fraction) -> Fraction:
    """Return ``L_idx'(x)`` of the Lagrange basis polynomial on ``edges``."""
    total = Fraction(0)
    for j, ej in enumerate(edges):
        if j == idx:
            continue
        term = Fraction(1) / (edges[idx] - ej)
        for m, em in enumerate(edges):
            if m not in (idx, j):
                term *= (x - em) / (edges[idx] - em)
        total += term
    return total


def face_coefficients(k: int, s: int) -> tuple[Fraction, ...]:
    """Return the exact coefficients of the right-face value of a ``k``-cell stencil starting at offset ``s``.

    Parameters
    ----------
    k : int
        Number of cells (polynomial degree ``k - 1``), ``k >= 1``.
    s : int
        Offset of the leftmost stencil cell relative to cell ``i``.

    Returns
    -------
    tuple of Fraction
        ``c_q`` with ``p(x_{i+1/2}) = sum_q c_q w_{i+s+q}`` for ``q = 0, ..., k - 1``.

    Raises
    ------
    ValueError
        If ``k < 1``.

    Notes
    -----
    With unit cell width and ``x_i = 0``, the primitive ``P`` interpolates ``P(e_l) = sum_{q<l}
    w_{i+s+q}`` at the edges ``e_l = s - 1/2 + l``, ``l = 0, ..., k``; then ``p = P'`` and
    ``c_q = sum_{l>q} L_l'(1/2)`` (Shu and Osher 1989).

    Examples
    --------
    >>> [str(c) for c in face_coefficients(3, -1)]
    ['-1/6', '5/6', '1/3']
    """
    if k < 1:
        raise ValueError(f"face_coefficients needs k >= 1, got {k}")
    edges = [Fraction(2 * s - 1, 2) + e for e in range(k + 1)]
    half = Fraction(1, 2)
    dl = [_lagrange_derivative(edges, e, half) for e in range(k + 1)]
    return tuple(sum(dl[q + 1 :], Fraction(0)) for q in range(k))


class UpwindLinear(AbstractReconstruction):
    """Final. Fixed upwind-biased linear reconstruction of order 1, 3 or 5.

    Parameters
    ----------
    order : int
        1, 3 or 5; the stencil is cells ``i - (order - 1)/2, ..., i + (order - 1)/2``.

    Raises
    ------
    ValueError
        If ``order not in (1, 3, 5)``.

    Notes
    -----
    ``w_minus_{i+1/2} = sum_q c_q w_{i-(order-1)/2+q}`` with ``c = coefficients()``.

    References
    ----------
    - Shu and Osher (1989). doi:10.1016/0021-9991(89)90222-2

    Examples
    --------
    >>> [str(c) for c in UpwindLinear(3).coefficients()]
    ['-1/6', '5/6', '1/3']
    """

    order: int = eqx.field(static=True)
    halo: int = eqx.field(static=True, init=False)

    def __init__(self, order: int) -> None:
        self.order = order
        self.halo = (order + 1) // 2

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.order not in (1, 3, 5):
            raise ValueError(f"UpwindLinear order must be 1, 3 or 5, got {self.order}")

    def coefficients(self) -> tuple[Fraction, ...]:
        """Return ``c_k`` of ``w_minus_{i+1/2} = sum_k c_k w_{i+k}``, ``k = -(order-1)/2, ..., (order-1)/2``."""
        return face_coefficients(self.order, -(self.order - 1) // 2)

    def __call__(self, w: Float[Array, "m ncomp"]) -> tuple[Float[Array, "nf ncomp"], Float[Array, "nf ncomp"]]:
        """Return ``(w_minus, w_plus)`` of the fixed stencil."""
        check_padded(w, self.halo)
        s = -(self.order - 1) // 2
        coefs = [float(c) for c in self.coefficients()]
        right = coefs[0] * cells(w, self.halo, s)
        left = coefs[0] * cells(w, self.halo, -s)
        for q in range(1, len(coefs)):
            right = right + coefs[q] * cells(w, self.halo, s + q)
            left = left + coefs[q] * cells(w, self.halo, -(s + q))
        return right[:-1], left[1:]

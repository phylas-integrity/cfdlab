"""ENO reconstruction of order 2 and 3 (adaptive stencil chosen by undivided differences).

Discretization
    Per cell and component, the stencil starts as ``{i}`` and grows one cell at a time toward the side
    with the smaller absolute undivided difference of the cell averages (Harten, Engquist, Osher and
    Chakravarthy 1987; Shu and Osher 1989); ties go right. At level ``l`` the stencil ``s, ..., s + l - 1``
    becomes ``s - 1, ...`` if ``|D^l(s - 1)| < |D^l(s)|``, with ``D^l(j)`` the ``l``-th undivided difference
    over cells ``i + j, ..., i + j + l``. One polynomial per cell gives both faces:
    ``w_minus_{i+1/2} = sum_q c(k, s)_q w_{i+s+q}`` and ``w_plus_{i-1/2} = sum_q c(k, s + 1)_q w_{i+s+q}``
    with ``c = face_coefficients`` (exact ``Fraction`` arithmetic; the centred stencil reproduces the
    ``UpwindLinear`` coefficients). Static shapes: every candidate stencil is evaluated and one is
    selected with ``jnp.select``.

Design order
    ``order`` (2 or 3) on smooth data; exact for polynomials of degree ``order - 1``.

AD modes
    ``jvp`` and ``vjp``, piecewise: the stencil choice makes the face value discontinuous in the data.
    Registered ENO rows declare ``jvp`` only (docs/decisions/fv.md (v)).

Invariants
    Mirror symmetry away from ties (a tie goes right in both orientations).

Limitations
    Component-wise; ties are broken to the right, so exactly symmetric data with tied differences are
    not reconstructed mirror-symmetrically.

References
----------
- Harten, A., Engquist, B., Osher, S., and Chakravarthy, S. R. (1987). Uniformly high order accurate
  essentially non-oscillatory schemes, III. doi:10.1016/0021-9991(87)90031-3
- Shu, C.-W., and Osher, S. (1989). Efficient implementation of essentially non-oscillatory
  shock-capturing schemes, II. doi:10.1016/0021-9991(89)90222-2
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.fv.reconstruction.constant import AbstractReconstruction, cells, check_padded
from cfdlab.fv.reconstruction.linear import face_coefficients

__all__ = ["ENO"]


class ENO(AbstractReconstruction):
    """Final. ENO reconstruction of order 2 or 3.

    Parameters
    ----------
    order : int
        2 or 3; ``halo = order``.

    Raises
    ------
    ValueError
        If ``order not in (2, 3)``.

    Notes
    -----
    Stencil selection by undivided differences, ties to the right (module docstring).

    References
    ----------
    - Harten et al. (1987). doi:10.1016/0021-9991(87)90031-3
    - Shu and Osher (1989). doi:10.1016/0021-9991(89)90222-2

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> wm, wp = ENO(2)(jnp.array([[0.0], [0.0], [0.0], [10.0], [10.0]]))
    >>> wm[:, 0].tolist(), wp[:, 0].tolist()
    ([0.0, 0.0], [0.0, 10.0])
    """

    order: int = eqx.field(static=True)
    halo: int = eqx.field(static=True, init=False)

    def __init__(self, order: int) -> None:
        self.order = order
        self.halo = order

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.order not in (2, 3):
            raise ValueError(f"ENO order must be 2 or 3, got {self.order}")

    def __call__(self, w: Float[Array, "m ncomp"]) -> tuple[Float[Array, "nf ncomp"], Float[Array, "nf ncomp"]]:
        """Return ``(w_minus, w_plus)`` of the ENO polynomial of each cell."""
        check_padded(w, self.halo)
        k, g = self.order, self.halo
        c = {j: cells(w, g, j) for j in range(-(k - 1), k)}
        # d[j] = D^l(j), the undivided difference over cells i + j .. i + j + l.
        d = dict(c)
        s = jnp.zeros(c[0].shape, dtype=jnp.int32)
        for level in range(1, k):
            d = {j: d[j + 1] - d[j] for j in range(-(k - 1), k - level)}
            current = list(range(-(level - 1), 1))
            conds = [s == sv for sv in current]
            vl = jnp.select(conds, [d[sv - 1] for sv in current])
            vr = jnp.select(conds, [d[sv] for sv in current])
            s = jnp.where(jnp.abs(vl) < jnp.abs(vr), s - 1, s)
        cands = list(range(-(k - 1), 1))
        rights, lefts = [], []
        for sv in cands:
            cr = [float(x) for x in face_coefficients(k, sv)]
            cl = [float(x) for x in face_coefficients(k, sv + 1)]
            r = cr[0] * c[sv]
            lf = cl[0] * c[sv]
            for q in range(1, k):
                r = r + cr[q] * c[sv + q]
                lf = lf + cl[q] * c[sv + q]
            rights.append(r)
            lefts.append(lf)
        conds = [s == sv for sv in cands]
        right = jnp.select(conds, rights)
        left = jnp.select(conds, lefts)
        return right[:-1], left[1:]

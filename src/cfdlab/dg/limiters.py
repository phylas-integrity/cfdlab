"""TVB minmod slope limiter for nodal DG on the periodic 1D mesh (Cockburn and Shu 1989; Shu 1987).

Discretization
    Component-wise in the conserved variables. Per element ``K`` (length ``h``, GLL nodes ``r_j``): the cell mean
    ``ub_K = mean_weights . u_K``, the face deviations ``a = u_K(r = 1) - ub_K`` and ``b = ub_K - u_K(r = -1)``,
    the neighbour differences ``a2 = ub_{K+1} - ub_K`` and ``a3 = ub_K - ub_{K-1}`` (periodic). The modified
    minmod is ``m~(a1, a2, a3) = a1`` if ``|a1| <= M h^2``, else ``minmod(a1, a2, a3)`` (``s min |a_i|`` when all
    signs equal ``s``, else 0; signs compared with ``jnp.sign``, never by products). A cell is flagged when
    ``m~(a, a2, a3) != a`` or ``m~(b, a2, a3) != b``; flagged cells are replaced by the linear function
    ``ub_K + (x - x_K) minmod(c_1, a2 / h, a3 / h)``, with ``c_1 = (2/h) u_1`` the slope of the Legendre mode-1
    coefficient ``u_1 = (3/2) int_{-1}^{1} u r dr = (3/2) r^T M u_K`` (exact mass matrix ``M``; for ``p >= 2`` this
    equals ``3 sum_j w_j r_j u_j`` with the GLL mean weights ``w``). Unflagged cells are returned unchanged.
Design order
    None by itself. With ``M >= (7/12) sup|u''|`` (derived bound ``|a| <= (7/12) sup|u''| h^2 + O(h^3)`` at smooth
    extrema, contract section 3.15) smooth solutions are untouched and RKDG keeps its order ``p + 1``; ``M = 0`` is
    the TVD (pure minmod) limiter, first order at smooth extrema.
AD modes
    Piecewise linear in ``u`` (``abs``, ``min``, ``sign`` and ``where`` switches): ``jvp`` is exact away from the
    switching set; reverse mode is not declared for the limited DG rows (Phase 03 decision (v) rule).
Invariants
    Cell means are preserved (``sum_j w_j r_j = 0`` for the symmetric GLL weights); unflagged cells are returned
    bitwise (``jnp.where``); dtypes follow the state (float32 stays float32); flags have shape ``(K, ncomp)``.
Limitations
    Periodic uniform 1D meshes (``DGMesh1D``) only; no characteristic limiting (as in Phase 03); limited cells are
    reduced to linear functions (no hierarchical high-order reconstruction, ``# PHASE2:``).

References
----------
- B. Cockburn, C.-W. Shu, TVB Runge-Kutta local projection discontinuous Galerkin finite element method for
  conservation laws II: general framework, Math. Comp. 52 (1989) 411-435, doi:10.1090/S0025-5718-1989-0983311-4.
- C.-W. Shu, TVB uniformly high-order schemes for conservation laws, Math. Comp. 49 (1987) 105-121,
  doi:10.1090/S0025-5718-1987-0890256-5.
- J. S. Hesthaven, T. Warburton, Nodal Discontinuous Galerkin Methods, Springer, 2008, ch. 5,
  doi:10.1007/978-0-387-72067-8.
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from cfdlab.dg.mesh1d import DGMesh1D

__all__ = ["TVBLimiter"]


def _minmod(a1: Array, a2: Array, a3: Array) -> Array:
    """``s min(|a1|, |a2|, |a3|)`` when ``sign(a1) = sign(a2) = sign(a3) = s``, else 0."""
    s = jnp.sign(a1)
    agree = (s == jnp.sign(a2)) & (s == jnp.sign(a3))
    return jnp.where(agree, s * jnp.minimum(jnp.minimum(jnp.abs(a1), jnp.abs(a2)), jnp.abs(a3)), jnp.zeros_like(a1))


class TVBLimiter(eqx.Module):
    """Final, plain. Component-wise TVB minmod limiter with constant ``M`` (Cockburn and Shu 1989).

    Parameters
    ----------
    M : float or int
        TVB constant (``>= 0``, static, stored as float); ``M = 0`` is the TVD minmod limiter.

    Raises
    ------
    ValueError
        If ``M < 0``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> mesh = DGMesh1D(4, 1, 0.0, 1.0)
    >>> s = jnp.asarray([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])[..., None]  # a spike in element 1
    >>> out, flags = TVBLimiter(0.0)(s, mesh)
    >>> flags[:, 0].tolist(), [round(float(v), 12) for v in out[1, :, 0]]
    ([False, True, False, False], [0.5, 0.5])
    """

    M: float | int = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate ``M >= 0``."""
        if not self.M >= 0.0:
            raise ValueError(f"M={self.M} must be non-negative (M = 0 is the TVD minmod limiter)")

    def __call__(
        self, s: Float[Array, "K np1 ncomp"], mesh: DGMesh1D
    ) -> tuple[Float[Array, "K np1 ncomp"], Bool[Array, "K ncomp"]]:
        """Limit the nodal state ``s`` and return it with the per-cell, per-component flags.

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, ncomp)``
            Nodal values per element (element-major, the layout of ``mesh.coordinates("dof")``).
        mesh : DGMesh1D
            Periodic mesh with ``K`` elements of order ``p``.

        Returns
        -------
        limited : Array of shape ``(K, p + 1, ncomp)``
            ``s`` in unflagged cells (bitwise), ``ub_K + (h/2) r_j minmod(c_1, a2/h, a3/h)`` in flagged ones.
        flags : Array of shape ``(K, ncomp)``
            True where the modified minmod changed a face deviation.
        """
        ref = mesh.reference
        h = mesh.h()
        w = ref.mean_weights.astype(s.dtype)
        r = ref.r.astype(s.dtype)
        ub = jnp.einsum("j,kjc->kc", w, s)
        a = s[:, -1, :] - ub
        b = ub - s[:, 0, :]
        a2 = jnp.roll(ub, -1, axis=0) - ub
        a3 = ub - jnp.roll(ub, 1, axis=0)
        bound = self.M * h * h

        def modified(a1: Array) -> Array:
            return jnp.where(jnp.abs(a1) <= bound, a1, _minmod(a1, a2, a3))

        flags = (modified(a) != a) | (modified(b) != b)
        c1 = (3.0 / h) * jnp.einsum("j,jl,elc->ec", r, ref.M.astype(s.dtype), s)  # (2/h) (3/2) r^T M u_K
        slope = _minmod(c1, a2 / h, a3 / h)
        linear = ub[:, None, :] + (0.5 * h) * r[None, :, None] * slope[:, None, :]
        return jnp.where(flags[:, None, :], linear, s), flags

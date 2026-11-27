"""Zhang-Shu positivity-preserving scaling limiter for linear reconstructions in conservative variables.

Discretization
    For each cell ``c`` of a line, with average ``u_bar`` and its two face values (the right state ``w_plus`` of its
    left face and the left state ``w_minus`` of its right face), ``eps_c = min(eps, rho_bar, p(u_bar))``. Density
    step: ``theta_rho = (rho_bar - eps_c)/(rho_bar - min_faces rho)`` where ``min_faces rho < eps_c``, else 1; the
    face densities become ``rho_bar + theta_rho (rho_face - rho_bar)``. Pressure step: for each density-limited face
    value ``q`` with ``p(q) < eps_c``, ``t_q = (p(u_bar) - eps_c)/(p(u_bar) - p(q))``, else 1; ``theta_p = min_q
    t_q`` and every face value becomes ``u_bar + theta_p (q - u_bar)``. A missing face (the left face of the first
    cell, the right face of the last) is replaced by ``u_bar``, which never limits.

Design order
    Not a discretization: the scaling keeps the two-point Gauss-Lobatto decomposition ``u_bar = (u^+_{i-1/2} +
    u^-_{i+1/2})/2`` and changes a face value by ``O(h)`` only where it is inadmissible, so it keeps the order of
    MUSCL on smooth admissible data (it is inactive there).

AD modes
    ``jvp`` and ``vjp``, piecewise: the identity branch where inactive, the scalings where active, a kink at
    activation (``jnp.where`` selections; minima written as ``where`` so ties do not split the gradient).

Invariants
    Inactive cells keep their faces bitwise (``jnp.where(theta < 1, limited, original)``); the cell average of the
    two faces is unchanged; limited faces have ``rho >= eps_c`` and, by concavity of ``p`` in the conservative
    variables, ``p >= eps_c`` up to the round-off of ``p``.

Limitations
    Degenerate floor: if ``rho_bar < eps`` or ``p(u_bar) < eps`` then ``eps_c`` equals that cell value, and any face
    below it (even by round-off) gives ``theta = 0`` (the faces collapse to the average, first order in that cell).
    Positivity of the limited face pressure holds in exact arithmetic; in floating point ``p(q)`` carries the
    round-off ``u (|E| + |m|^2/(2 rho))``, so a floor ``eps_c`` below that round-off is met only up to it. The
    averages ``u_bar`` must be admissible; the bound on the cell averages after a time step needs a positively
    conservative flux and a CFL restriction (measured, not proven, for the rows of this package).

References
----------
- Zhang, X. and Shu, C.-W. (2010). On positivity-preserving high order discontinuous Galerkin schemes for
  compressible Euler equations on rectangular meshes. doi:10.1016/j.jcp.2010.08.016
- Zhang, X. and Shu, C.-W. (2011). Maximum-principle-satisfying and positivity-preserving high-order schemes for
  conservation laws: survey and new developments. doi:10.1098/rspa.2011.0153
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from cfdlab.fv.laws import AbstractGasDynamicsLaw

__all__ = ["ZhangShuLimiter"]

_EPS_MAX = 1e-6


def _min(a: Float[Array, "*pts"], b: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
    """Elementwise minimum written as ``where`` (no tie-split gradient, section 2.1)."""
    return jnp.where(a < b, a, b)


def _scale_toward(
    ubar: Float[Array, "*pts ncomp"], q: Float[Array, "*pts ncomp"], theta: Float[Array, "*pts"]
) -> Float[Array, "*pts ncomp"]:
    """Return ``ubar + theta (q - ubar)`` where ``theta < 1`` and ``q`` bitwise elsewhere."""
    th = theta[..., None]
    return jnp.where(th < 1.0, ubar + th * (q - ubar), q)


def _ratio(num: Float[Array, "*pts"], den: Float[Array, "*pts"], cond: Bool[Array, "*pts"]) -> Float[Array, "*pts"]:
    """Return ``num/den`` where ``cond`` and 1 elsewhere, with a safe denominator in the untaken branch."""
    safe = jnp.where(cond, den, jnp.ones_like(den))
    return jnp.where(cond, num / safe, jnp.ones_like(num))


class ZhangShuLimiter(eqx.Module):
    """Final. Zhang-Shu scaling limiter of the face values of a conservative linear reconstruction.

    Parameters
    ----------
    eps : float
        Positivity floor scale, ``0 < eps <= 1e-6`` (the rows use ``1e-13``).

    Raises
    ------
    ValueError
        If ``eps <= 0`` or ``eps > 1e-6``.

    Notes
    -----
    Per cell, ``eps_c = min(eps, rho_bar, p(u_bar))``; ``theta_rho = (rho_bar - eps_c)/(rho_bar - min rho_face)``
    if ``min rho_face < eps_c``; ``t_q = (p(u_bar) - eps_c)/(p(u_bar) - p(q))`` if ``p(q) < eps_c`` for the
    density-limited faces ``q``, ``theta_p = min_q t_q``; faces ``u_bar + theta_p (q - u_bar)``. Concavity of
    ``p`` for ``rho > 0`` gives ``p(u_bar + t (q - u_bar)) >= (1 - t) p(u_bar) + t p(q) = eps_c`` at ``t = t_q``
    (Zhang and Shu 2010, section 3; Zhang and Shu 2011).

    References
    ----------
    - Zhang and Shu (2010). doi:10.1016/j.jcp.2010.08.016
    - Zhang and Shu (2011). doi:10.1098/rspa.2011.0153

    Examples
    --------
    >>> ZhangShuLimiter(1e-13).eps
    1e-13
    """

    eps: float = eqx.field(static=True)

    def __init__(self, eps: float | int) -> None:
        self.eps = float(eps)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not 0.0 < self.eps <= _EPS_MAX:
            raise ValueError(f"ZhangShuLimiter eps must satisfy 0 < eps <= 1e-6, got {self.eps}")

    def __call__(
        self,
        law: AbstractGasDynamicsLaw,
        w_cells: Float[Array, "n2 ncomp"],
        w_minus: Float[Array, "nf ncomp"],
        w_plus: Float[Array, "nf ncomp"],
    ) -> tuple[Float[Array, "nf ncomp"], Float[Array, "nf ncomp"], Bool[Array, " n2"]]:
        """Limit the face values of one line of cells.

        Parameters
        ----------
        law : AbstractGasDynamicsLaw
            Supplies ``p(u)``.
        w_cells : array of shape ``(n + 2, ncomp)``
            Conservative cell averages of the padded cells ``g - 1 .. g + n`` next to the faces.
        w_minus, w_plus : arrays of shape ``(n + 1, ncomp)``
            Left and right states of the faces ``k = 0..n``; face ``k`` lies between ``w_cells[k]`` and
            ``w_cells[k + 1]``, so cell ``j`` owns ``w_plus[j - 1]`` and ``w_minus[j]``.

        Returns
        -------
        tuple
            Limited ``w_minus`` and ``w_plus`` (same shapes and dtype) and ``active``, shape ``(n + 2,)``,
            ``theta_rho < 1`` or ``theta_p < 1`` per cell.

        Raises
        ------
        ValueError
            If the face arrays do not have one row fewer than ``w_cells`` (trace time).
        """
        n2 = w_cells.shape[0]
        if w_minus.shape != w_plus.shape or w_minus.shape[0] != n2 - 1 or w_minus.shape[1:] != w_cells.shape[1:]:
            raise ValueError(
                f"ZhangShuLimiter needs faces of shape (n + 1, ncomp) for cells (n + 2, ncomp), got "
                f"{w_minus.shape}, {w_plus.shape} for {w_cells.shape}"
            )
        ubar = w_cells
        left = jnp.concatenate([ubar[:1], w_plus], axis=0)  # cell 0 has no left face: u_bar never limits
        right = jnp.concatenate([w_minus, ubar[-1:]], axis=0)  # cell n + 1 has no right face
        rho_bar = ubar[:, 0]
        p_bar = law.pressure(ubar)
        eps_c = _min(_min(jnp.full_like(rho_bar, self.eps), rho_bar), p_bar)

        rho_min = _min(left[:, 0], right[:, 0])
        cond_rho = rho_min < eps_c
        theta_rho = _ratio(rho_bar - eps_c, rho_bar - rho_min, cond_rho)
        th = theta_rho[:, None]

        def density_step(q: Float[Array, "n2 ncomp"]) -> Float[Array, "n2 ncomp"]:
            rho_q = jnp.where(th < 1.0, rho_bar[:, None] + th * (q[:, :1] - rho_bar[:, None]), q[:, :1])
            return jnp.concatenate([rho_q, q[:, 1:]], axis=-1)

        q_l, q_r = density_step(left), density_step(right)
        p_l, p_r = law.pressure(q_l), law.pressure(q_r)
        t_l = _ratio(p_bar - eps_c, p_bar - p_l, p_l < eps_c)
        t_r = _ratio(p_bar - eps_c, p_bar - p_r, p_r < eps_c)
        theta_p = _min(t_l, t_r)
        out_l, out_r = _scale_toward(ubar, q_l, theta_p), _scale_toward(ubar, q_r, theta_p)
        active = (theta_rho < 1.0) | (theta_p < 1.0)
        return out_r[:-1], out_l[1:], active

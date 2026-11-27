"""Lele (1992) compact tridiagonal first-derivative schemes of order 4 and 6 on periodic axes.

Discretization
    The derivative values `f'_i` at the nodes of a uniform periodic axis solve the implicit relation
    `alpha f'_{i-1} + f'_i + alpha f'_{i+1} = a (f_{i+1} - f_{i-1}) / (2h) + b (f_{i+2} - f_{i-2}) / (4h)`
    (Lele 1992, eq. 2.1.1, doi:10.1016/0021-9991(92)90324-R) with `(alpha, a, b) = (1/4, 3/2, 0)` for
    order 4 (Pade) and `(1/3, 14/9, 1/9)` for order 6. The constants are exact `fractions.Fraction`s
    converted to Python floats at apply time, so the array dtype is preserved. The cyclic tridiagonal
    system is solved with the Sherman-Morrison correction (Sherman and Morrison 1950,
    doi:10.1214/aoms/1177729893) around `jax.lax.linalg.tridiagonal_solve`.

Design order
    4 or 6 (Taylor order conditions on odd monomials); the relation is exact for degree `<= p`.

AD modes
    Linear in `u`: forward (`jvp`), reverse (`vjp`) and `vmap` are supported, because
    `tridiagonal_solve` has all three rules (second-order `check_grads` passes in the unit tests).

Invariants
    `D 1 = 0` (the right-hand side is evaluated in the paired antisymmetric form), `D` commutes with
    cyclic shifts, `D^T = -D` to round-off, and the Fourier symbol is Lele's `kappa(theta)`.

Limitations
    Periodic axes only: non-periodic compact closures (Lele section 4) and compact second derivatives are
    out of Phase 01 scope. The axis needs at least `2 * halo + 1` points. Uniform spacing only.
"""

from fractions import Fraction

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid

__all__ = ["CompactDifference"]

# order -> (alpha, a, b) of Lele (1992) eq. 2.1.1
_LELE: dict[int, tuple[Fraction, Fraction, Fraction]] = {
    4: (Fraction(1, 4), Fraction(3, 2), Fraction(0)),
    6: (Fraction(1, 3), Fraction(14, 9), Fraction(1, 9)),
}


def _cyclic_tridiagonal_solve(alpha: float, rhs: Float[Array, "n k"]) -> Float[Array, "n k"]:
    """Solve `(I + alpha (S + S^-1)) x = rhs` along axis 0 with cyclic shifts `S` (Sherman-Morrison)."""
    n = rhs.shape[0]
    dtype = rhs.dtype
    # A = T + u v^T with gamma = -1: u = (gamma, 0, .., 0, alpha), v = (1, 0, .., 0, alpha / gamma).
    # T has diagonal 1 - gamma = 2 at the first and 1 - alpha^2 / gamma = 1 + alpha^2 at the last entry.
    gamma = -1.0
    off = jnp.full((n,), alpha, dtype=dtype).at[0].set(0.0)  # sub-diagonal (entry 0 unused)
    sup = jnp.full((n,), alpha, dtype=dtype).at[n - 1].set(0.0)  # super-diagonal (last entry unused)
    diag = jnp.ones((n,), dtype=dtype).at[0].set(1.0 - gamma).at[n - 1].set(1.0 - alpha * alpha / gamma)
    corner = jnp.zeros((n, 1), dtype=dtype).at[0, 0].set(gamma).at[n - 1, 0].set(alpha)
    sol = jax.lax.linalg.tridiagonal_solve(off, diag, sup, jnp.concatenate([rhs, corner], axis=1))
    y, z = sol[:, :-1], sol[:, -1:]
    ratio = alpha / gamma
    num = y[0] + ratio * y[n - 1]
    den = 1.0 + z[0] + ratio * z[n - 1]
    return y - z * (num / den)


class CompactDifference(eqx.Module):
    """Final. Lele compact first-derivative stencil along one axis.

    Parameters
    ----------
    order : int
        Design order, 4 (Pade) or 6.
    axis : int
        Array axis (and grid axis) the derivative is taken along, non-negative.

    Raises
    ------
    ValueError
        If `order` is not 4 or 6 or `axis` is negative.

    Notes
    -----
    `alpha f'_{i-1} + f'_i + alpha f'_{i+1} = sum_j w_j f_{i+j} / h` with `w = (-a/2, a/2)` on offsets
    `(-1, 1)` and, for order 6, `w = (-b/4, -a/2, a/2, b/4)` on `(-2, -1, 1, 2)`. Truncation error
    `O(h^p)`; the symbol of the first derivative is `kappa(theta) = i sigma` with
    `sigma = i (a sin(theta) + (b/2) sin(2 theta)) / (1 + 2 alpha cos(theta))`.

    References
    ----------
    Lele, S. K. (1992). Compact finite difference schemes with spectral-like resolution.
    J. Comput. Phys. 103, 16-42. doi:10.1016/0021-9991(92)90324-R

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.grids.uniform import UniformGrid
    >>> g = UniformGrid(shape=(4,), lower=(0.0,), upper=(4.0,), halo=1)
    >>> [float(v) for v in CompactDifference(order=4, axis=0).apply_periodic(jnp.array([0.0, 1.0, 0.0, -1.0]), g)]
    [1.5, 0.0, -1.5, 0.0]
    """

    order: int = eqx.field(static=True)
    axis: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.order not in _LELE:
            raise ValueError(f"compact order must be one of {tuple(_LELE)}, got {self.order}")
        if self.axis < 0:
            raise ValueError(f"axis must be >= 0, got {self.axis}")

    @property
    def halo(self) -> int:
        """Right-hand-side halo: 1 (order 4) or 2 (order 6)."""
        return 1 if self.order == 4 else 2

    @property
    def lhs(self) -> tuple[Fraction, Fraction, Fraction]:
        """Left-hand-side tridiagonal coefficients `(alpha, 1, alpha)`."""
        alpha = _LELE[self.order][0]
        return (alpha, Fraction(1), alpha)

    @property
    def rhs_offsets(self) -> tuple[int, ...]:
        """Nonzero right-hand-side offsets, increasing."""
        return (-1, 1) if self.order == 4 else (-2, -1, 1, 2)

    @property
    def rhs_weights(self) -> tuple[Fraction, ...]:
        """Right-hand-side weights on `rhs_offsets` for unit spacing (divide by `h`)."""
        _, a, b = _LELE[self.order]
        if self.order == 4:
            return (-a / 2, a / 2)
        return (-b / 4, -a / 2, a / 2, b / 4)

    def relation_residual(
        self, f_padded: Float[Array, "..."], df_padded: Float[Array, "..."], grid: UniformGrid
    ) -> Float[Array, "..."]:
        """Residual `LHS(f') - RHS(f)` of Lele's relation on the interior.

        Parameters
        ----------
        f_padded, df_padded : Array
            Values and derivative values, both extended by exactly `halo` points on each side along
            `axis`; trailing axes are carried along.
        grid : UniformGrid
            Supplies the spacing `h` along `axis`.

        Returns
        -------
        Array
            Residual with `size - 2 halo` points along `axis`; zero when `df_padded` is the exact
            derivative of a polynomial of degree `<= order` (up to round-off).

        Raises
        ------
        ValueError
            If the shapes differ, `axis` is out of range, or there is no interior point.
        """
        if f_padded.shape != df_padded.shape:
            raise ValueError(f"f_padded shape {f_padded.shape} and df_padded shape {df_padded.shape} must agree")
        if self.axis >= min(f_padded.ndim, grid.ndim):
            raise ValueError(f"axis {self.axis} out of range for ndim {f_padded.ndim} and grid ndim {grid.ndim}")
        m = f_padded.shape[self.axis] - 2 * self.halo
        if m < 1:
            raise ValueError(f"padded size {f_padded.shape[self.axis]} leaves no interior for halo {self.halo}")
        h = grid.spacing[self.axis]
        f = jnp.moveaxis(f_padded, self.axis, 0)
        df = jnp.moveaxis(df_padded, self.axis, 0)
        hh = self.halo
        left, centre, right = (float(c) for c in self.lhs)
        lhs = left * df[hh - 1 : hh - 1 + m] + centre * df[hh : hh + m] + right * df[hh + 1 : hh + 1 + m]
        rhs = sum(float(w) * f[hh + o : hh + o + m] for o, w in zip(self.rhs_offsets, self.rhs_weights, strict=True))
        return jnp.moveaxis(lhs - rhs / h, 0, self.axis)

    def apply_periodic(self, u: Float[Array, "*shape"], grid: UniformGrid | StaggeredGrid) -> Float[Array, "*shape"]:
        """Compact first derivative of `u` along `axis` on a periodic axis.

        Parameters
        ----------
        u : Array
            Data whose leading axes are the grid axes; `u.shape[axis]` equals the grid point count
            along `axis` (`n_d`); trailing axes are carried along.
        grid : UniformGrid or StaggeredGrid
            Supplies the spacing; a `StaggeredGrid` must be periodic along `axis`.

        Returns
        -------
        Array
            `du/dx` with the shape and dtype of `u`.

        Raises
        ------
        ValueError
            If `axis` is out of range, the axis length differs from the grid, the axis has fewer than
            `2 halo + 1` points, or a `StaggeredGrid` axis is not periodic.
        """
        ax = self.axis
        if ax >= min(u.ndim, grid.ndim):
            raise ValueError(f"axis {ax} out of range for u.ndim {u.ndim} and grid ndim {grid.ndim}")
        n = u.shape[ax]
        if n != grid.shape[ax]:
            raise ValueError(f"u has {n} points along axis {ax} but the grid has {grid.shape[ax]}")
        if isinstance(grid, StaggeredGrid) and not grid.periodic[ax]:
            raise ValueError(f"axis {ax} of the StaggeredGrid is not periodic: {grid.periodic}")
        if n < 2 * self.halo + 1:
            raise ValueError(f"compact order {self.order} needs at least {2 * self.halo + 1} points, got {n}")
        h = grid.spacing[ax]
        moved = jnp.moveaxis(u, ax, 0)
        rest = moved.shape[1:]
        flat = moved.reshape(n, -1)
        rhs = jnp.zeros_like(flat)
        for o, w in zip(self.rhs_offsets, self.rhs_weights, strict=True):
            if o > 0:  # paired antisymmetric form: D 1 = 0 exactly
                rhs = rhs + float(w) * (jnp.roll(flat, -o, axis=0) - jnp.roll(flat, o, axis=0))
        sol = _cyclic_tridiagonal_solve(float(self.lhs[0]), rhs / h)
        return jnp.moveaxis(sol.reshape((n, *rest)), 0, ax)

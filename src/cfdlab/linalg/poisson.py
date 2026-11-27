# why: partially Unknown jax.numpy signatures and untyped lineax, see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false, reportMissingTypeStubs=false
"""Matrix-free cell-centered Poisson and Helmholtz operator ``-Lap_h u + sigma u`` on a uniform grid.

Discretization: second-order central second differences, one ``Derivative(CentralDifference(order=2,
axis=d, derivative=2), GhostBC(rules, order=2))`` per axis from Phase 01, summed and negated, on
cell data of shape ``grid.shape``. The order-2 ghost closures are ``u_g = -u_0`` (Dirichlet, wall
value zero) and ``u_g = u_0`` (Neumann, zero flux); periodic sides wrap. Inhomogeneous boundary data
are lifted into the right-hand side by the caller.

Design order: 2 at interior cells; the boundary rows of a cell-centered closure have O(1) truncation
error while the solution error stays O(h^2) (Gustafsson 1975).

AD modes: ``apply`` is linear in ``u`` and ``apply_abs`` is piecewise linear; forward and reverse
mode are exact, ``vmap`` and ``jit`` are supported, and the lineax operator from ``operator`` is
differentiable through ``lineax.linear_solve`` (implicit differentiation) when handed to a solver.

Invariants: symmetric positive semi-definite for every combination of side kinds and ``sigma >= 0``
(positive definite with any Dirichlet side or ``sigma > 0``); constants span the null space of the
pure Neumann or periodic operator with ``sigma = 0``; the spectrum is the analytic tensor sum of
``eigenvalues``; ``apply`` equals the negated Phase 01 ``Derivative`` sum bitwise.

Limitations: ``UniformGrid`` only, homogeneous boundary data, order-2 stencil and closures.
Mixed Dirichlet/Neumann on opposite sides of one axis is allowed; periodic needs both sides.

References
----------
- Schumann, U. and Sweet, R. A. (1988). doi:10.1016/0021-9991(88)90102-7
- Gustafsson, B. (1975). doi:10.1090/S0025-5718-1975-0386296-7
- Golub, G. H. and Van Loan, C. F. (2013). Matrix Computations, 4th ed. doi:10.56021/9781421407944
"""

from typing import Any, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from cfdlab.bc.ghost import Dirichlet, GhostBC, Neumann, Periodic, SideRule
from cfdlab.core.field import make_field
from cfdlab.fd.central import CentralDifference
from cfdlab.fd.derivative import Derivative
from cfdlab.grids.uniform import UniformGrid

__all__ = ["PoissonProblem", "SideKind"]

SideKind: TypeAlias = Literal["dirichlet", "neumann", "periodic"]
"""Boundary kind of one side: homogeneous Dirichlet, homogeneous Neumann or periodic."""


def _zero_data(x: Float[Array, "*face ndim"], t: Any, params: Any) -> Float[Array, "*face 1"]:
    """Homogeneous boundary datum (value or flux) with one component."""
    return jnp.zeros((*x.shape[:-1], 1), dtype=x.dtype)


def _rule(kind: SideKind, *, absolute: bool) -> SideRule:
    """Return the ghost rule of ``kind``; with ``absolute`` Dirichlet is replaced by Neumann (``|u_g| = |u_0|``)."""
    if kind == "periodic":
        return Periodic()
    if kind == "neumann" or absolute:
        return Neumann(_zero_data)
    return Dirichlet(_zero_data)


class PoissonProblem(eqx.Module):
    """Final. Cell-centered Poisson/Helmholtz operator ``-Lap_h u + sigma u`` with homogeneous side kinds.

    Parameters
    ----------
    grid : UniformGrid
        Grid of ``grid.shape`` cells with ``grid.halo >= 1``.
    kinds : tuple of (low, high) pairs
        One pair per axis; each entry ``"dirichlet"``, ``"neumann"`` or ``"periodic"`` (static).
    sigma : float
        Helmholtz shift, ``>= 0`` (static).

    Raises
    ------
    ValueError
        At construction if ``len(kinds) != grid.ndim``, ``"periodic"`` appears on one side of an axis
        only, ``sigma < 0`` or ``grid.halo < 1``.

    Notes
    -----
    ``A u = -sum_d D_d^2 u + sigma u`` with the order-2 second difference ``(u_{i-1} - 2 u_i + u_{i+1}) / h_d^2``
    and ghost values ``u_g = -u_0`` (Dirichlet) or ``u_g = u_0`` (Neumann). ``A`` is symmetric positive
    semi-definite. Per-axis eigenvalues of ``-D^2`` with ``n`` cells, ``k = 0..n-1``:
    ``(4/h^2) sin^2(pi k / n)`` periodic, ``(4/h^2) sin^2(pi (k+1) / (2n))`` Dirichlet on both sides,
    ``(4/h^2) sin^2(pi k / (2n))`` Neumann on both sides, ``(4/h^2) sin^2(pi (2k+1) / (4n))`` Dirichlet
    on one side and Neumann on the other; eigenvalues add over axes, plus ``sigma``.

    References
    ----------
    - Schumann, U. and Sweet, R. A. (1988). doi:10.1016/0021-9991(88)90102-7

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> g = UniformGrid(shape=(4,), lower=(0.0,), upper=(4.0,), halo=1)
    >>> p = PoissonProblem(grid=g, kinds=(("periodic", "periodic"),), sigma=0.0)
    >>> p.apply(jnp.array([0.0, 1.0, 0.0, 0.0])).tolist()
    [-1.0, 2.0, -1.0, 0.0]
    """

    grid: UniformGrid
    kinds: tuple[tuple[SideKind, SideKind], ...] = eqx.field(static=True)
    sigma: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if len(self.kinds) != self.grid.ndim:
            raise ValueError(f"kinds has {len(self.kinds)} entries but the grid has {self.grid.ndim} axes")
        for d, (low, high) in enumerate(self.kinds):
            if (low == "periodic") != (high == "periodic"):
                raise ValueError(f"periodic must appear on both sides of axis {d} or on neither, got {(low, high)!r}")
        if self.sigma < 0.0:
            raise ValueError(f"sigma must be >= 0, got {self.sigma}")
        if self.grid.halo < 1:
            raise ValueError(f"grid.halo must be >= 1, got {self.grid.halo}")

    def _bc(self, *, absolute: bool) -> GhostBC:
        rules = tuple((_rule(lo, absolute=absolute), _rule(hi, absolute=absolute)) for lo, hi in self.kinds)
        return GhostBC(rules=rules, order=2)

    def apply(self, u: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        """Apply ``-Lap_h u + sigma u``.

        Parameters
        ----------
        u : Array of shape ``grid.shape``
            Cell-centered data.

        Returns
        -------
        Array of shape ``grid.shape``
            ``-sum_d D_d^2 u + sigma u``, same dtype as ``u``.

        Raises
        ------
        ValueError
            If ``u.shape != grid.shape``.
        """
        if u.shape != self.grid.shape:
            raise ValueError(f"u has shape {u.shape}, expected grid.shape {self.grid.shape}")
        field = make_field(u[..., None], self.grid, "cell", ("u",))
        bc = self._bc(absolute=False)
        total = None
        for d in range(self.grid.ndim):
            term = Derivative(CentralDifference(order=2, axis=d, derivative=2), bc)(field, 0.0, None).data[..., 0]
            total = term if total is None else total + term
        assert total is not None  # why: ndim >= 1 by UniformGrid validation
        out = -total
        if self.sigma != 0.0:
            out = out + self.sigma * u
        return out

    def apply_abs(self, u: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        """Apply the absolute values of the operator weights to ``|u|`` (summed term magnitudes).

        Parameters
        ----------
        u : Array of shape ``grid.shape``
            Cell-centered data.

        Returns
        -------
        Array of shape ``grid.shape``
            ``sum_d sum_o |w_o| |u_{i+o}| / h_d^2 + sigma |u|`` with ghost values ``|u_g| = |u_0|``; the
            scale of the round-off error of ``apply``: ``|apply(u)| <= apply_abs(u)`` entrywise.

        Raises
        ------
        ValueError
            If ``u.shape != grid.shape``.
        """
        if u.shape != self.grid.shape:
            raise ValueError(f"u has shape {u.shape}, expected grid.shape {self.grid.shape}")
        grid = self.grid
        hh = grid.halo
        field = make_field(jnp.abs(u)[..., None], grid, "cell", ("u",))
        padded = self._bc(absolute=True).pad(field, 0.0, None)
        out = None
        for d in range(grid.ndim):
            stencil = CentralDifference(order=2, axis=d, derivative=2)
            m = stencil.halo
            h2 = float(grid.spacing[d]) ** 2
            for j, w in zip(range(-m, m + 1), stencil.weights, strict=True):
                idx = tuple(
                    slice(hh + j, hh + j + grid.shape[k]) if k == d else slice(hh, hh + grid.shape[k])
                    for k in range(grid.ndim)
                )
                term = abs(float(w)) * padded[idx][..., 0] / h2
                out = term if out is None else out + term
        assert out is not None  # why: ndim >= 1 by UniformGrid validation
        if self.sigma != 0.0:
            out = out + self.sigma * jnp.abs(u)
        return out

    def diagonal(self, dtype: Any = None) -> Float[Array, "*shape"]:
        """Return the diagonal of the matrix of ``apply``.

        Parameters
        ----------
        dtype : dtype, optional
            Floating dtype of the result; ``None`` (default) gives JAX's default float dtype.

        Returns
        -------
        Array of shape ``grid.shape`` and dtype ``dtype``
            ``sum_d [-(w_0 + c_lo [i = 0] w_{-1} + c_hi [i = n_d - 1] w_{+1}) / h_d^2] + sigma`` with ghost
            coefficients ``c = -1`` (Dirichlet), ``+1`` (Neumann), and for a periodic axis with a single
            cell both neighbors are the cell itself.
        """
        grid = self.grid
        total = jnp.zeros(grid.shape, dtype=dtype)
        for d, (low, high) in enumerate(self.kinds):
            n = grid.shape[d]
            h2 = float(grid.spacing[d]) ** 2
            w = [float(x) for x in CentralDifference(order=2, axis=d, derivative=2).weights]  # (w_-1, w_0, w_+1)
            i = jnp.arange(n)
            shape = tuple(n if k == d else 1 for k in range(grid.ndim))
            coef = {"dirichlet": -1.0, "neumann": 1.0, "periodic": 1.0 if n == 1 else 0.0}
            lo = (i == 0).astype(total.dtype) * (w[0] * coef[low])
            hi = (i == n - 1).astype(total.dtype) * (w[2] * coef[high])
            total = total - (w[1] + lo + hi).reshape(shape) / h2
        return total + self.sigma

    def eigenvalues(self, dtype: Any = None) -> Float[Array, "*shape"]:
        """Return the analytic eigenvalues of ``apply``, indexed by the per-axis mode numbers.

        Parameters
        ----------
        dtype : dtype, optional
            Floating dtype of the result; ``None`` (default) gives JAX's default float dtype.

        Returns
        -------
        Array of shape ``grid.shape`` and dtype ``dtype``
            Tensor sum of the per-axis eigenvalues (class Notes) plus ``sigma``; entry ``(k_0, ..., k_{D-1})``
            belongs to the product mode with mode number ``k_d`` on axis ``d`` (not sorted).
        """
        grid = self.grid
        total = jnp.zeros(grid.shape, dtype=dtype)
        for d, (low, high) in enumerate(self.kinds):
            n = grid.shape[d]
            h = float(grid.spacing[d])
            k = jnp.arange(n, dtype=total.dtype)
            if low == "periodic":
                theta = jnp.pi * k / n
            elif low == "dirichlet" and high == "dirichlet":
                theta = jnp.pi * (k + 1.0) / (2.0 * n)
            elif low == "neumann" and high == "neumann":
                theta = jnp.pi * k / (2.0 * n)
            else:
                theta = jnp.pi * (2.0 * k + 1.0) / (4.0 * n)
            shape = tuple(n if q == d else 1 for q in range(grid.ndim))
            total = total + ((4.0 / h**2) * jnp.sin(theta) ** 2).reshape(shape)
        return total + self.sigma

    def operator(self, dtype: Any) -> lx.FunctionLinearOperator:
        """Return ``apply`` as a lineax operator tagged symmetric and positive semi-definite.

        Parameters
        ----------
        dtype : dtype
            Floating dtype of the input structure.

        Returns
        -------
        lineax.FunctionLinearOperator
            Operator on arrays of shape ``grid.shape`` with ``symmetric_tag`` and
            ``positive_semidefinite_tag``.
        """
        structure = jax.ShapeDtypeStruct(self.grid.shape, jnp.dtype(dtype))
        return lx.FunctionLinearOperator(
            self.apply, structure, tags=frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
        )

    def coarsen(self) -> "PoissonProblem":
        """Return the problem on the grid with every ``n_d`` halved (same bounds, halo, kinds, sigma).

        Returns
        -------
        PoissonProblem
            Coarse problem with spacing ``2 h``.

        Raises
        ------
        ValueError
            If any ``n_d`` is odd.
        """
        shape = self.grid.shape
        if any(n % 2 for n in shape):
            raise ValueError(f"cannot coarsen: every entry of grid.shape must be even, got {shape}")
        coarse = UniformGrid(
            shape=tuple(n // 2 for n in shape), lower=self.grid.lower, upper=self.grid.upper, halo=self.grid.halo
        )
        return PoissonProblem(grid=coarse, kinds=self.kinds, sigma=self.sigma)

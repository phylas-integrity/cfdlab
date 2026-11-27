"""Discrete Helmholtz-Hodge projection of MAC face velocities onto the discretely solenoidal fields.

Discretization: on a ``StaggeredGrid`` with MAC divergence ``D`` (faces to cells) and MAC gradient
``G`` (cells to faces, zero on wall faces; ``cfdlab.fd.mac``), the projection is
``P u = u - G phi`` with ``A phi = -D u`` and ``A = -D G``. On every axis ``A`` is exactly the
order-2 cell-centred operator of ``cfdlab.linalg.poisson.PoissonProblem`` on a ``UniformGrid`` twin
with the same cells: periodic axes periodic, wall axes homogeneous Neumann (ghost ``u_g = u_0``),
``sigma = 0`` (``poisson_problem_for``). The pressure solve is injected (``FFTPoissonSolver``,
``MultigridSolver`` or a Krylov solver); this module never builds a solver (Chorin 1968; Harlow and
Welch 1965).

Design order: not applicable. ``P`` is exact for the discrete operators (no truncation error of its
own); the discrete divergence of ``P u`` is the solver residual.

AD modes: ``P`` is linear in ``u``. Forward and reverse mode are exact through the injected solver
(FFT: linear transforms; multigrid: ``jax.lax.custom_linear_solve``; Krylov: the lineax primitive);
``jit`` and ``vmap`` are supported. Diagnostics (``residual_norm``) carry no tangent.

Invariants (in the face inner product ``<a, b>_W = sum_d sum_{unknown faces} (prod_k h_k) a_d b_d``):
``D P u = 0`` to the solver residual; ``P^2 = P``; ``<P u, (I - P) u>_W = 0``;
``<P u, w>_W = <u, P w>_W``; ``P G q = 0``; ``P`` is independent of an additive constant in ``phi``
(gauge). With the face-area weights ``grid.measure("face{d}")`` instead of ``prod h`` the projection
is not self-adjoint on unequal spacings (measured defect 4.8e-2 to 1.0e-1 on a 64 x 64 grid with
``h = (1/64, 0.75/64)``, contract decision 2).

Limitations: uniform spacing only (the ``StaggeredGrid`` limitation). Unknown faces are all faces of
periodic axes and the interior faces of wall axes; the boundary faces of wall axes are data and are
left unchanged, because ``G`` vanishes there. Compatibility of nonzero boundary data (zero net
boundary flux) is the caller's responsibility: the mean of ``-D u`` is removed before the solve
and reported as the residual of the original system (``ProjectionResult.solve.residual_norm``).

References
----------
- Harlow, F. H. and Welch, J. E. (1965). Numerical calculation of time-dependent viscous
  incompressible flow of fluid with free surface. Physics of Fluids 8, 2182. doi:10.1063/1.1761178
- Chorin, A. J. (1968). Numerical solution of the Navier-Stokes equations. Math. Comp. 22, 745-762.
  doi:10.1090/S0025-5718-1968-0242392-2
- Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms, 2nd ed.
  doi:10.1137/1.9780898718027
"""

import math
from typing import Any, TypeAlias, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Scalar

from cfdlab.core.field import make_field
from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution, Location
from cfdlab.fd.mac import mac_divergence, mac_gradient
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.poisson import PoissonProblem, SideKind

__all__ = ["MACProjection", "MACState", "ProjectionResult", "face_weights", "poisson_problem_for"]

MACState: TypeAlias = tuple[Float[Array, "..."], ...]
"""Face velocities, component ``d`` of shape ``point_shape(grid, f"face{d}")`` (no component axis)."""

_FACES: tuple[Location, ...] = ("face0", "face1", "face2")


def _face_shape(grid: StaggeredGrid, d: int) -> tuple[int, ...]:
    """Point shape of ``"face{d}"``: ``n_d`` (periodic) or ``n_d + 1`` (wall) along ``d``, ``n_k`` elsewhere."""
    return tuple(n + (0 if k != d or grid.periodic[d] else 1) for k, n in enumerate(grid.shape))


def poisson_problem_for(grid: StaggeredGrid) -> PoissonProblem:
    """Return the pressure Poisson problem ``A = -D G`` of the MAC projection on ``grid``.

    Parameters
    ----------
    grid : StaggeredGrid
        The staggered grid of the velocity.

    Returns
    -------
    PoissonProblem
        On the ``UniformGrid`` twin (same shape and bounds, halo ``max(grid.halo, 1)``), kinds
        ``("periodic", "periodic")`` on periodic axes and ``("neumann", "neumann")`` on wall axes,
        ``sigma = 0``.

    Notes
    -----
    ``-D G`` with ``G = 0`` on wall faces is the order-2 cell-centred Laplacian with the homogeneous
    Neumann ghost ``u_g = u_0`` (``cfdlab.fd.mac.MACLaplacian``), the ``"neumann"`` closure of
    ``PoissonProblem``.

    Examples
    --------
    >>> g = StaggeredGrid(shape=(4, 3), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, False), halo=1)
    >>> poisson_problem_for(g).kinds
    (('periodic', 'periodic'), ('neumann', 'neumann'))
    """
    twin = UniformGrid(shape=grid.shape, lower=grid.lower, upper=grid.upper, halo=max(grid.halo, 1))
    kinds: tuple[tuple[SideKind, SideKind], ...] = tuple(
        ("periodic", "periodic") if p else ("neumann", "neumann") for p in grid.periodic
    )
    return PoissonProblem(grid=twin, kinds=kinds, sigma=0.0)


def face_weights(grid: StaggeredGrid) -> MACState:
    """Return the weights of the face inner product ``<a, b>_W``.

    Parameters
    ----------
    grid : StaggeredGrid
        The staggered grid.

    Returns
    -------
    tuple of Array
        Component ``d`` of shape ``point_shape(grid, f"face{d}")``: ``prod_k h_k`` on unknown faces and
        ``0`` on the two boundary-face slabs of a wall axis ``d`` (boundary data). Default float dtype.

    Notes
    -----
    The uniform dual-cell volume ``prod_k h_k`` makes ``P = I - G A^{-1} D`` orthogonal and
    self-adjoint, because ``W G = -D^T V`` with ``V = prod_k h_k`` the cell volume on uniform grids.

    Examples
    --------
    >>> g = StaggeredGrid(shape=(2,), lower=(0.0,), upper=(1.0,), periodic=(False,), halo=1)
    >>> face_weights(g)[0].tolist()
    [0.0, 0.5, 0.0]
    """
    w = math.prod(grid.spacing)
    out: list[Float[Array, ...]] = []
    for d in range(grid.ndim):
        a = np.full(_face_shape(grid, d), w, dtype=np.float64)
        if not grid.periodic[d]:
            idx_lo = tuple(0 if k == d else slice(None) for k in range(grid.ndim))
            idx_hi = tuple(-1 if k == d else slice(None) for k in range(grid.ndim))
            a[idx_lo] = 0.0
            a[idx_hi] = 0.0
        out.append(jnp.asarray(a))
    return tuple(out)


class ProjectionResult(eqx.Module):
    """Final. Result of a MAC projection.

    Parameters
    ----------
    velocity : tuple of Array
        The projected face velocity ``P u`` (boundary faces unchanged).
    phi : Array of shape ``grid.shape``
        The potential with ``P u = u - G phi`` (cell centred).
    solve : LinearSolution
        The pressure solve; ``residual_norm`` is ``max |b - A phi|`` for the original right-hand side
        ``b = -D u`` (equal to ``|mean D u|`` up to round-off for an exact solver).
    """

    velocity: MACState
    phi: Float[Array, "*cells"]
    solve: LinearSolution


class MACProjection(eqx.Module):
    """Final. Discrete projection ``P = I - G A^{-1} D`` of MAC face velocities.

    Parameters
    ----------
    grid : StaggeredGrid
        Grid of the face velocities.
    problem : PoissonProblem
        Must equal ``poisson_problem_for(grid)`` in kinds, shape, bounds and ``sigma`` (the halo may differ).
    solver : AbstractLinearSolver
        Injected pressure solver, for example ``FFTPoissonSolver(problem)``, ``MultigridSolver(problem, ...)``
        or a Krylov solver.

    Raises
    ------
    ValueError
        At construction if ``problem`` differs from ``poisson_problem_for(grid)`` (kinds, shape, bounds,
        sigma). From the methods if the number of components differs from ``grid.ndim`` or a component has
        the wrong shape.

    Notes
    -----
    ``b = -D u``, ``phi = solver.solve(A, b - mean(b)).value`` (``A`` is singular: no Dirichlet side),
    ``P u = u - G phi``. ``A = -D G`` is ``problem.apply`` exactly (module docstring).

    References
    ----------
    - Chorin, A. J. (1968). doi:10.1090/S0025-5718-1968-0242392-2

    Examples
    --------
    >>> from cfdlab.linalg.fft_poisson import FFTPoissonSolver
    >>> g = StaggeredGrid(shape=(4,), lower=(0.0,), upper=(1.0,), periodic=(False,), halo=1)
    >>> pb = poisson_problem_for(g)
    >>> proj = MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))
    >>> u = (jnp.array([0.0, 1.0, -2.0, 3.0, 0.0]),)
    >>> [round(float(x), 4) + 0.0 for x in proj(u).velocity[0]]
    [0.0, 0.0, 0.0, 0.0, 0.0]
    """

    grid: StaggeredGrid
    problem: PoissonProblem
    solver: AbstractLinearSolver

    def __check_init__(self) -> None:
        """Validate that ``problem`` is the projection's Poisson problem."""
        ref = poisson_problem_for(self.grid)
        got = self.problem
        same = (
            got.kinds == ref.kinds
            and got.grid.shape == ref.grid.shape
            and got.grid.lower == ref.grid.lower
            and got.grid.upper == ref.grid.upper
            and got.sigma == ref.sigma
        )
        if not same:
            raise ValueError(
                "MACProjection: problem must equal poisson_problem_for(grid) (kinds, shape, bounds, sigma); "
                f"expected kinds={ref.kinds}, shape={ref.grid.shape}, lower={ref.grid.lower}, "
                f"upper={ref.grid.upper}, sigma={ref.sigma}; got kinds={got.kinds}, shape={got.grid.shape}, "
                f"lower={got.grid.lower}, upper={got.grid.upper}, sigma={got.sigma}"
            )

    def _check(self, u: MACState) -> None:
        if len(u) != self.grid.ndim:
            raise ValueError(f"MACProjection: expected {self.grid.ndim} face components, got {len(u)}")
        for d, ud in enumerate(u):
            if tuple(ud.shape) != _face_shape(self.grid, d):
                raise ValueError(
                    f"MACProjection: component {d} has shape {tuple(ud.shape)}, expected {_face_shape(self.grid, d)}"
                )

    def divergence(self, u: MACState) -> Float[Array, "*cells"]:
        """Return the MAC divergence ``D u`` at the cell centres.

        Parameters
        ----------
        u : tuple of Array
            Face velocities, component ``d`` at ``"face{d}"`` (boundary faces included).

        Returns
        -------
        Array of shape ``grid.shape``
            ``sum_d (u_{d,i+1} - u_{d,i}) / h_d``, same dtype as ``u``.

        Raises
        ------
        ValueError
            If the components do not match the grid.
        """
        self._check(u)
        fields = tuple(make_field(ud[..., None], self.grid, _FACES[d], (f"u{d}",)) for d, ud in enumerate(u))
        return mac_divergence(fields).data[..., 0]

    def gradient(self, phi: Float[Array, "*cells"]) -> MACState:
        """Return the MAC gradient ``G phi`` on the faces, zero on the faces of wall axes' boundaries.

        Parameters
        ----------
        phi : Array of shape ``grid.shape``
            Cell-centred scalar.

        Returns
        -------
        tuple of Array
            Component ``d``: ``(phi_i - phi_{i-1}) / h_d`` at ``"face{d}"``, same dtype as ``phi``.

        Raises
        ------
        ValueError
            If ``phi.shape != grid.shape``.
        """
        if tuple(phi.shape) != self.grid.shape:
            raise ValueError(f"MACProjection.gradient: phi has shape {tuple(phi.shape)}, expected {self.grid.shape}")
        grads = mac_gradient(make_field(phi[..., None], self.grid, "cell", ("phi",)))
        return tuple(g.data[..., 0] for g in grads)

    def inner(self, a: MACState, b: MACState) -> Scalar:
        """Return ``<a, b>_W = sum_d sum_{unknown faces} (prod_k h_k) a_d b_d``.

        Parameters
        ----------
        a, b : tuple of Array
            Face fields on the grid.

        Returns
        -------
        Array of shape ()
            The weighted inner product (boundary-data faces have weight zero), dtype of ``a``.

        Raises
        ------
        ValueError
            If the components do not match the grid.
        """
        self._check(a)
        self._check(b)
        terms = [jnp.sum(w.astype(ad.dtype) * ad * bd) for w, ad, bd in zip(face_weights(self.grid), a, b, strict=True)]
        return cast(Scalar, sum(terms[1:], terms[0]))

    def inner_abs(self, a: MACState, b: MACState) -> Scalar:
        """Return ``sum_d sum (prod_k h_k) |a_d b_d|``, the round-off scale of ``inner``.

        Parameters
        ----------
        a, b : tuple of Array
            Face fields on the grid.

        Returns
        -------
        Array of shape ()
            Summed term magnitudes of ``inner(a, b)``, dtype of ``a``.

        Raises
        ------
        ValueError
            If the components do not match the grid.
        """
        self._check(a)
        self._check(b)
        terms = [
            jnp.sum(jnp.abs(w.astype(ad.dtype) * ad * bd))
            for w, ad, bd in zip(face_weights(self.grid), a, b, strict=True)
        ]
        return cast(Scalar, sum(terms[1:], terms[0]))

    def __call__(self, u: MACState, *, x0: Float[Array, "*cells"] | None = None) -> ProjectionResult:
        """Project ``u`` onto the discretely solenoidal face fields.

        Parameters
        ----------
        u : tuple of Array
            Face velocities; boundary faces of wall axes are boundary data and stay unchanged.
        x0 : Array of shape ``grid.shape``, optional
            Initial guess for ``phi``, passed to the solver (ignored by direct solvers).

        Returns
        -------
        ProjectionResult
            ``velocity = u - G phi``, ``phi`` and the solve statistics (module docstring).

        Raises
        ------
        ValueError
            If the components do not match the grid.
        """
        b = -self.divergence(u)
        rhs = b - jnp.mean(b)
        op = self.problem.operator(b.dtype)
        sol = self.solver.solve(op, rhs, x0=x0)
        phi = cast(Float[Array, "*cells"], sol.value)
        grad = self.gradient(phi)
        velocity = tuple(ud - gd for ud, gd in zip(u, grad, strict=True))
        resid: Any = jax.lax.stop_gradient(jnp.max(jnp.abs(b - op.mv(jax.lax.stop_gradient(phi)))))
        solve = LinearSolution(
            value=sol.value, num_steps=sol.num_steps, residual_norm=resid.astype(b.dtype), converged=sol.converged
        )
        return ProjectionResult(velocity=velocity, phi=phi, solve=solve)

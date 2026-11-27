"""Natural-parameter and pseudo-arclength continuation of solution branches of ``F(y, lam) = 0``.

Discretization
    None. ``NaturalContinuation`` solves ``F(y, lam_j) = 0`` for a prescribed sequence ``lam_j`` with an
    injected nonlinear solver, warm-starting each solve from the previous root. ``PseudoArclength`` is
    Keller's pseudo-arclength method (Keller 1977; Allgower and Georg 1990, chapter 2) for vector states:
    an Euler tangent predictor of length ``ds`` in ``z = (y, lam)`` and a corrector by the injected solver
    on the augmented system ``(F(y, lam), t_k . (z - z_k) - ds) = 0``.

Design order
    The tangent predictor is first order in ``ds`` (predictor error ``O(ds^2)``); the corrector converges
    to a point on the curve, so the accuracy of every returned point is that of the injected solver.

AD modes
    Not claimed (forward-only use, design section 8). The loops are ``lax.scan`` over a fixed number of
    steps, so derivatives exist through the injected solver, but they are not tested or supported.

Invariants
    Static shapes: ``NaturalContinuation.trace`` returns the leaves of ``y0`` stacked along a new axis 0
    of length ``len(lambdas)``; ``PseudoArclength.trace`` returns ``n_steps + 1`` points. Every
    pseudo-arclength step satisfies the linear constraint ``t_k . (z_{k+1} - z_k) = ds`` to the round-off
    of the solver's last linear solve, and successive tangents have positive inner product (the
    orientation is kept through simple folds). Output dtypes are those of ``y0`` and ``lam0``.

Limitations
    ``PseudoArclength`` handles one-dimensional states ``y`` of shape ``(n,)`` only, and forms the
    ``n x (n + 1)`` Jacobian ``[F_y, F_lam]`` densely (forward-mode AD) for the tangent, so it is for small
    systems. Simple folds are passed; branch points (where ``[F_y, F_lam]`` loses rank) are not detected
    and the bordered tangent system is singular there. No step-size control: ``ds`` is fixed, and a
    corrector failure is reported only through the injected solver (its ``throw`` flag).

References
----------
- Keller, H. B. (1977). Numerical solution of bifurcation and nonlinear eigenvalue problems. In
  P. H. Rabinowitz (ed.), Applications of Bifurcation Theory, pp. 359-384. Academic Press, New York (no DOI).
- Allgower, E. L. and Georg, K. (1990). Numerical Continuation Methods: An Introduction. Springer.
  doi:10.1007/978-3-642-61257-2
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.core.interfaces import AbstractNonlinearSolver, Params, PyTree

__all__ = ["NaturalContinuation", "PseudoArclength"]


class NaturalContinuation(eqx.Module):
    """Final. Natural-parameter continuation: warm-started roots of ``F(y, lam_j) = 0`` along ``lambdas``.

    Parameters
    ----------
    solver : AbstractNonlinearSolver
        Injected solver of each fixed-``lam`` problem.

    Notes
    -----
    ``y_j = root(F(., lam_j), y_{j-1})`` with ``y_{-1} = y0`` (Allgower and Georg 1990, section 2.1). The
    Jacobian ``F_y`` becomes singular at a fold, where the branch turns back in ``lam``; beyond a fold no
    nearby root exists and natural continuation fails. Use ``PseudoArclength`` to pass folds.

    References
    ----------
    - Allgower, E. L. and Georg, K. (1990). doi:10.1007/978-3-642-61257-2
    """

    solver: AbstractNonlinearSolver

    def trace(
        self,
        fn: Callable[[PyTree, Float[Array, ""], Params], PyTree],
        y0: PyTree,
        lambdas: Float[Array, " n"],
        params: Params,
    ) -> PyTree:
        """Follow the branch through ``lambdas`` by warm-started root solves.

        Parameters
        ----------
        fn : callable
            Residual ``fn(y, lam, params)`` with the structure of ``y``; must capture only static data.
        y0 : PyTree
            Initial guess for the first root.
        lambdas : Array of shape ``(n,)``
            Parameter values, ``n >= 2``.
        params : PyTree
            Further parameters passed to ``fn``.

        Returns
        -------
        PyTree
            Roots with the structure of ``y0``, every leaf stacked along a new axis 0 of length ``n``.

        Raises
        ------
        ValueError
            If ``lambdas`` has fewer than 2 entries.
        """
        if lambdas.shape[0] < 2:
            raise ValueError(f"NaturalContinuation: lambdas needs at least 2 entries, got {lambdas.shape[0]}")

        def residual(y: PyTree, args: tuple[Float[Array, ""], Params]) -> PyTree:
            lam, p = args
            return fn(y, lam, p)

        def body(y: PyTree, lam: Float[Array, ""]) -> tuple[PyTree, PyTree]:
            root = self.solver.root(residual, y, (lam, params))
            return root, root

        _, ys = jax.lax.scan(body, y0, lambdas)
        return ys


def _bordered_tangent(
    fn: Callable[[Float[Array, " n"], Float[Array, ""], Params], Float[Array, " n"]],
    z: Float[Array, " n1"],
    t_prev: Float[Array, " n1"],
    params: Params,
) -> Float[Array, " n1"]:
    """Return the unit tangent at ``z`` from the bordered system ``[F_y, F_lam; t_prev^T] t = e_{n+1}``.

    The solution satisfies ``t . t_prev = 1 > 0`` before normalization, so the orientation of ``t_prev`` is
    kept (Allgower and Georg 1990, section 2.1).
    """
    n = z.shape[0] - 1

    def g(zz: Float[Array, " n1"]) -> Float[Array, " n"]:
        return fn(zz[:n], zz[n], params)

    jac = jax.jacfwd(g)(z)
    a = jnp.concatenate([jac, t_prev[None, :]], axis=0)
    rhs = jnp.zeros_like(z).at[n].set(1)
    t = jnp.linalg.solve(a, rhs)
    return t / jnp.linalg.norm(t)


class PseudoArclength(eqx.Module):
    r"""Final. Keller's pseudo-arclength continuation with a tangent predictor and an injected corrector.

    Parameters
    ----------
    solver : AbstractNonlinearSolver
        Injected solver of the augmented corrector system (and of the initial correction at ``lam0``).
    ds : float
        Pseudo-arclength step, ``> 0`` (static).
    n_steps : int
        Number of continuation steps, ``>= 1`` (static).

    Raises
    ------
    ValueError
        At construction if ``ds <= 0`` or ``n_steps < 1``.

    Notes
    -----
    With ``z = (y, lam)`` and ``H(z) = F(y, lam)`` (``n`` equations, ``n + 1`` unknowns), step ``k`` is

    .. math::

        [H'(z_k); t_{k-1}^T] \tau = e_{n+1},\quad t_k = \tau / \lVert \tau \rVert,

        z^{(0)} = z_k + ds\, t_k,

        H(z_{k+1}) = 0,\quad t_k \cdot (z_{k+1} - z_k) - ds = 0,

    the last system solved by ``solver`` from ``z^{(0)}`` (Keller 1977; Allgower and Georg 1990, ch. 2).
    The point ``z_0 = (y_0^*, lam0)`` is ``y0`` corrected at fixed ``lam0``, and ``t_{-1} = e_{n+1}``, so
    the trace starts in the direction of increasing ``lam``. The augmented Jacobian
    ``[H'(z); t_k^T]`` stays nonsingular at a simple fold, where ``F_y`` alone is singular, so the method
    passes folds that stop natural continuation. Because the constraint is linear in ``z``, every Newton
    iterate after the first satisfies it to the round-off of its linear solve.

    References
    ----------
    - Keller, H. B. (1977). Applications of Bifurcation Theory, Academic Press, pp. 359-384 (no DOI).
    - Allgower, E. L. and Georg, K. (1990). doi:10.1007/978-3-642-61257-2
    """

    solver: AbstractNonlinearSolver
    ds: float = eqx.field(static=True)
    n_steps: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        if not self.ds > 0.0:
            raise ValueError(f"PseudoArclength: ds must be > 0, got {self.ds}")
        if self.n_steps < 1:
            raise ValueError(f"PseudoArclength: n_steps must be >= 1, got {self.n_steps}")

    def trace(
        self,
        fn: Callable[[Float[Array, " n"], Float[Array, ""], Params], Float[Array, " n"]],
        y0: Float[Array, " n"],
        lam0: Float[Array, ""],
        params: Params,
    ) -> tuple[Float[Array, "m n"], Float[Array, " m"]]:
        """Trace ``n_steps`` pseudo-arclength steps from ``(y0, lam0)``.

        Parameters
        ----------
        fn : callable
            Residual ``fn(y, lam, params)`` of shape ``(n,)``; must capture only static data.
        y0 : Array of shape ``(n,)``
            Initial guess, corrected at fixed ``lam0`` to give the first point.
        lam0 : Array of shape ``()``
            Initial parameter value.
        params : PyTree
            Further parameters passed to ``fn``.

        Returns
        -------
        ys : Array of shape ``(n_steps + 1, n)``
            States along the branch (row 0 is the corrected start).
        lams : Array of shape ``(n_steps + 1,)``
            Parameter values along the branch.
        """
        n = y0.shape[0]
        dtype = jnp.result_type(y0, lam0)
        y0 = jnp.asarray(y0, dtype)
        lam0 = jnp.asarray(lam0, dtype)

        def fixed(y: Float[Array, " n"], args: tuple[Float[Array, ""], Params]) -> Float[Array, " n"]:
            lam, p = args
            return fn(y, lam, p)

        y_start = self.solver.root(fixed, y0, (lam0, params))
        z0 = jnp.concatenate([y_start, lam0[None]])

        def augmented(
            z: Float[Array, " n1"], args: tuple[Float[Array, " n1"], Float[Array, " n1"], Params]
        ) -> Float[Array, " n1"]:
            zk, t, p = args
            return jnp.concatenate([fn(z[:n], z[n], p), (jnp.dot(t, z - zk) - self.ds)[None]])

        def body(
            carry: tuple[Float[Array, " n1"], Float[Array, " n1"]], _: None
        ) -> tuple[tuple[Float[Array, " n1"], Float[Array, " n1"]], Float[Array, " n1"]]:
            zk, t_prev = carry
            t = _bordered_tangent(fn, zk, t_prev, params)
            z_next = self.solver.root(augmented, zk + self.ds * t, (zk, t, params))
            return (z_next, t), z_next

        t_init = jnp.zeros_like(z0).at[n].set(1)
        _, zs = jax.lax.scan(body, (z0, t_init), None, length=self.n_steps)
        zs = jnp.concatenate([z0[None, :], zs], axis=0)
        return zs[:, :n], zs[:, n]

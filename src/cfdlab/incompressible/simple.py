"""SIMPLE and SIMPLEC steady solvers for the collocated Rhie-Chow model (2D, periodic).

Discretization: none of its own; the iteration drives ``CollocatedNavierStokes``
(``cfdlab.incompressible.collocated``) to the discrete steady state ``A(F) u + grad_c p = f``,
``div F = 0``, ``F = RC(u, p, d)`` with ``d = 1 / a_P`` from the unrelaxed central coefficient. One iteration
(Patankar and Spalding 1972; contract section 4.8), per unit volume and with ``k = (1 - alpha_u) / alpha_u``:

1. relaxed momentum ``(A(F) + k diag(a_P)) u* = f - grad_c p + k a_P u`` (both components share ``A(F)``);
2. Rhie-Chow fluxes ``F* = RC(u*, p, d)`` with the unrelaxed ``d = 1 / a_P`` (Majumdar 1988);
3. correction coefficient ``d' = alpha_u / a_P`` (SIMPLE) or ``d' = 1 / (a_P / alpha_u + sum_N c_N)``
   (SIMPLEC, van Doormaal and Raithby 1984), ``c_N`` the off-diagonal coefficients of ``A(F)``;
4. pressure correction ``sum_f d'_f (p'_N - p'_P) / h_f^2 = div F*`` with face averages ``d'_f``;
5. ``F = F* - d'_f (p'_N - p'_P) / h_f``, ``u = u* - d' grad_c p'``, ``p <- p + alpha_p p'``.

The body force is ``params["force"]`` (optional; zero if absent): a pair of cell arrays or scalars that
broadcast against ``grid.shape`` (amendment 9: the forced Taylor-Green case supplies its own right-hand side).
The pressure-correction operator of the model is singular (kernel: the constants); the solve uses the
negated operator plus the rank-one term ``c mean(p')`` with ``c`` the mean of its diagonal, which is
symmetric positive definite and returns the zero-mean solution of the zero-mean right-hand side, so ``CG``
and ``DenseLU`` both apply. The stopping residual is the maximum of the unrelaxed momentum residuals and
of ``max |div F|`` after the update.

Design order: not applicable (iterative solver; the fixed point carries the spatial order 2 of the model).

AD modes: none. ``solve`` is a forward-only ``lax.while_loop`` wrapped in a ``jax.custom_jvp`` whose rule
raises ``ValueError("SIMPLE declares ad_modes = {'none'}")``, so ``jax.jvp`` and ``jax.grad`` both raise.

Invariants: the converged state does not depend on ``relax_u`` or ``relax_p`` (decision 5; the difference
vanishes with ``tol``) and carries no pressure checkerboard (the Rhie-Chow correction operator has the
constants as its only kernel). Not a registry row (steppers and SIMPLE are not, contract decision 7).

Limitations: periodic boundaries only (the model's limitation, Q5); ``(relax_u, relax_p) = (0.5, 0.5)``
diverged in the prototype with the unrelaxed coefficient. SIMPLEC with ``relax_u = 1`` divides by
``2 div F`` and is not usable.

References
----------
- Patankar, S. V. and Spalding, D. B. (1972). A calculation procedure for heat, mass and momentum transfer
  in three-dimensional parabolic flows. Int. J. Heat Mass Transfer 15, 1787-1806.
  doi:10.1016/0017-9310(72)90054-3
- van Doormaal, J. P. and Raithby, G. D. (1984). Enhancements of the SIMPLE method for predicting
  incompressible fluid flows. Numerical Heat Transfer 7, 147-163. doi:10.1080/01495728408961817
- Majumdar, S. (1988). Role of underrelaxation in momentum interpolation for calculation of flow with
  nonstaggered grids. Numerical Heat Transfer 13, 125-132. doi:10.1080/10407788808913607
- Rhie, C. M. and Chow, W. L. (1983). doi:10.2514/3.8284
"""

from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float, Int

from cfdlab.core.interfaces import AbstractLinearSolver, Params
from cfdlab.incompressible.collocated import CollocatedNavierStokes, CollocatedState, rhie_chow_flux

__all__ = ["SIMPLE", "SteadyResult"]

CellArray = Float[Array, "nx ny"]


def _roll(a: CellArray, shift: int, axis: int) -> CellArray:
    """Periodic neighbour value ``a[i - shift]`` along ``axis``."""
    return jnp.roll(a, shift, axis=axis)


def _divergence(fe: CellArray, fn: CellArray, hx: float, hy: float) -> CellArray:
    """Per-volume face-flux divergence ``(F_e - F_w) / h_x + (F_n - F_s) / h_y``."""
    return (fe - _roll(fe, 1, 0)) / hx + (fn - _roll(fn, 1, 1)) / hy


def _force(params: Params, like: CellArray) -> tuple[CellArray, CellArray]:
    """``params["force"]`` broadcast to cell arrays in the dtype of ``like`` (zeros if absent)."""
    force = params.get("force") if isinstance(params, dict) else None
    if force is None:
        return jnp.zeros_like(like), jnp.zeros_like(like)
    fx, fy = force
    return (
        jnp.broadcast_to(jnp.asarray(fx).astype(like.dtype), like.shape),
        jnp.broadcast_to(jnp.asarray(fy).astype(like.dtype), like.shape),
    )


def _deflated_pressure_operator(
    model: CollocatedNavierStokes, d_face: tuple[CellArray, CellArray]
) -> lx.AbstractLinearOperator:
    """``-M p + c mean(p)``: symmetric positive definite on cell arrays, ``c`` the mean diagonal of ``-M``."""
    de, dn = d_face
    hx, hy = model.grid.spacing
    m_op = model.pressure_correction_operator(d_face)
    c = jnp.mean((de + _roll(de, 1, 0)) / hx**2 + (dn + _roll(dn, 1, 1)) / hy**2)

    def apply(p: CellArray) -> CellArray:
        return -m_op.mv(p) + c * jnp.mean(p)

    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    return lx.FunctionLinearOperator(apply, m_op.in_structure(), tags=tags)


class SteadyResult(eqx.Module):
    """Final. Result of a steady SIMPLE solve.

    Parameters
    ----------
    state : CollocatedState
        Last iterate ``(u, v, p, F_east, F_north)``.
    iterations : Array of shape (), int
        Iterations taken.
    residual : Array of shape ()
        ``max`` of the unrelaxed momentum residuals and ``max |div F|`` of ``state`` (``stop_gradient``).
    converged : Array of shape (), bool
        ``residual <= tol``.
    """

    state: CollocatedState
    iterations: Int[Array, ""]
    residual: Float[Array, ""]
    converged: Bool[Array, ""]


class SIMPLE(eqx.Module):
    r"""Final. SIMPLE / SIMPLEC steady iteration on ``CollocatedNavierStokes`` (Patankar and Spalding 1972).

    Parameters
    ----------
    variant : {"simple", "simplec"}
        Correction coefficient ``d' = alpha_u / a_P`` or ``1 / (a_P / alpha_u + sum_N c_N)`` (static).
    relax_u, relax_p : float
        Under-relaxation factors in ``(0, 1]`` (static).
    momentum_solver : AbstractLinearSolver
        Solver of the relaxed momentum systems (``GMRES``, ``BiCGStab`` or ``DenseLU``; not symmetric).
    pressure_solver : AbstractLinearSolver
        Solver of the deflated, negated correction system (symmetric positive definite: ``CG`` or ``DenseLU``).
    tol : float
        Stopping tolerance on the residual, ``> 0`` (static).
    max_iter : int
        Iteration cap, ``>= 1`` (static).

    Raises
    ------
    ValueError
        At construction if ``relax_u`` or ``relax_p`` is outside ``(0, 1]``, ``tol <= 0`` or ``max_iter < 1``.

    Notes
    -----
    The relaxed momentum equation (per unit volume, ``k = (1 - alpha_u) / alpha_u``)

    .. math::

        \Big(A(F) + k\,\mathrm{diag}(a_P)\Big) u^* = f - \mathrm{grad}_c p + k\, a_P u

    reduces to the unrelaxed one at a fixed point ``u^* = u``; with the unrelaxed Rhie-Chow coefficient
    ``d = 1/a_P`` the fixed point is therefore independent of both relaxation factors (Majumdar 1988). The
    correction step enforces ``div F = 0`` exactly up to the pressure solve. See the module docstring.

    References
    ----------
    - Patankar, S. V. and Spalding, D. B. (1972). doi:10.1016/0017-9310(72)90054-3
    - van Doormaal, J. P. and Raithby, G. D. (1984). doi:10.1080/01495728408961817
    - Majumdar, S. (1988). doi:10.1080/10407788808913607

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.incompressible.collocated import make_collocated
    >>> from cfdlab.linalg.dense import DenseLU
    >>> m = make_collocated(shape=(4, 4))
    >>> one = jnp.ones((4, 4))
    >>> lu = DenseLU(throw=False)
    >>> s = SIMPLE(variant="simple", relax_u=0.7, relax_p=0.3, momentum_solver=lu, pressure_solver=lu,
    ...            tol=1e-5, max_iter=5)
    >>> bool(s.solve(m, (one, 0 * one, one, one, 0 * one), {"nu": 0.1}).converged)
    True
    """

    variant: Literal["simple", "simplec"] = eqx.field(static=True)
    relax_u: float = eqx.field(static=True)
    relax_p: float = eqx.field(static=True)
    momentum_solver: AbstractLinearSolver
    pressure_solver: AbstractLinearSolver
    tol: float = eqx.field(static=True)
    max_iter: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        for name, val in (("relax_u", self.relax_u), ("relax_p", self.relax_p)):
            if not 0.0 < val <= 1.0:
                raise ValueError(f"{name} must lie in (0, 1], got {val}")
        if not self.tol > 0.0:
            raise ValueError(f"tol must be > 0, got {self.tol}")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")

    def _iterate(
        self, model: CollocatedNavierStokes, s: CollocatedState, params: Params
    ) -> tuple[CollocatedState, Float[Array, ""]]:
        """One SIMPLE/SIMPLEC iteration; returns the new state and its residual."""
        u, v, p, fe, fn = s
        hx, hy = model.grid.spacing
        fx, fy = _force(params, u)
        op, a_p = model.momentum_operator((fe, fn), params)
        d = 1.0 / a_p
        k = (1.0 - self.relax_u) / self.relax_u
        relaxed = op + lx.DiagonalLinearOperator(k * a_p)
        gx, gy = model.central_gradient(p)
        us = self.momentum_solver.solve(relaxed, fx - gx + k * a_p * u, x0=u).value
        vs = self.momentum_solver.solve(relaxed, fy - gy + k * a_p * v, x0=v).value
        fes, fns = rhie_chow_flux(us, vs, p, d, model.grid)
        if self.variant == "simple":
            dp = self.relax_u * d
        else:
            off_sum = op.mv(jnp.ones_like(a_p)) - a_p  # sum_N c_N, the off-diagonal row sums of A(F)
            dp = 1.0 / (a_p / self.relax_u + off_sum)
        de, dn = 0.5 * (dp + _roll(dp, -1, 0)), 0.5 * (dp + _roll(dp, -1, 1))
        div = _divergence(fes, fns, hx, hy)
        rhs = -(div - jnp.mean(div))
        pc = self.pressure_solver.solve(_deflated_pressure_operator(model, (de, dn)), rhs).value
        fe_new = fes - de * (_roll(pc, -1, 0) - pc) / hx
        fn_new = fns - dn * (_roll(pc, -1, 1) - pc) / hy
        gpx, gpy = model.central_gradient(pc)
        new: CollocatedState = (us - dp * gpx, vs - dp * gpy, p + self.relax_p * pc, fe_new, fn_new)
        return new, _residual(model, new, params)

    def solve(self, model: CollocatedNavierStokes, s0: CollocatedState, params: Params) -> SteadyResult:
        """Iterate from ``s0`` until the residual is at most ``tol`` or ``max_iter`` iterations are taken.

        Parameters
        ----------
        model : CollocatedNavierStokes
            Periodic collocated model (assembly hooks).
        s0 : CollocatedState
            Start state ``(u, v, p, F_east, F_north)``, each of shape ``grid.shape``.
        params : PyTree
            ``params["nu"]`` and the optional body force ``params["force"]`` (pair of cell arrays or scalars).

        Returns
        -------
        SteadyResult
            Last iterate, iteration count, residual and convergence flag, in the dtype of ``s0``.

        Raises
        ------
        ValueError
            If an array of ``s0`` is not of shape ``grid.shape`` (model rule), or under ``jax.jvp`` /
            ``jax.grad`` (SIMPLE declares ``ad_modes = {'none'}``).
        """
        model.explicit_rhs(s0, 0.0, params)  # validates the state shapes at trace time (ValueError)
        dtype = s0[0].dtype

        def run(state0: CollocatedState, prm: Params) -> _Carry:
            def cond(c: _Carry) -> Bool[Array, ""]:
                return (c[1] < self.max_iter) & (c[2] > self.tol)

            def body(c: _Carry) -> _Carry:
                new, res = self._iterate(model, c[0], prm)
                return new, c[1] + 1, res

            init: _Carry = (state0, jnp.zeros((), jnp.int32), jnp.asarray(jnp.inf, dtype))
            return jax.lax.while_loop(cond, body, init)

        forward_only = jax.custom_jvp(run)

        def no_jvp(primals: Any, tangents: Any) -> Any:
            del primals, tangents
            raise ValueError("SIMPLE declares ad_modes = {'none'}: forward and reverse mode are not supported")

        forward_only.defjvp(no_jvp)
        state, iterations, residual = forward_only(s0, params)
        residual = jax.lax.stop_gradient(residual)
        return SteadyResult(state=state, iterations=iterations, residual=residual, converged=residual <= self.tol)


_Carry = tuple[CollocatedState, Int[Array, ""], Float[Array, ""]]


def _residual(model: CollocatedNavierStokes, s: CollocatedState, params: Params) -> Float[Array, ""]:
    """``max`` of the unrelaxed steady momentum residuals and of ``|div F|``."""
    u, v, p, fe, fn = s
    hx, hy = model.grid.spacing
    fx, fy = _force(params, u)
    op, _ = model.momentum_operator((fe, fn), params)
    gx, gy = model.central_gradient(p)
    ru = jnp.max(jnp.abs(op.mv(u) + gx - fx))
    rv = jnp.max(jnp.abs(op.mv(v) + gy - fy))
    rc = jnp.max(jnp.abs(_divergence(fe, fn, hx, hy)))
    return jnp.maximum(jnp.maximum(ru, rv), rc)

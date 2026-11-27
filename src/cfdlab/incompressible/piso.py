"""PISO time stepper for the collocated Rhie-Chow model (2D, periodic; Issa 1986).

Discretization: one step from ``t_n`` to ``t_{n+1}`` on ``CollocatedNavierStokes``
(``cfdlab.incompressible.collocated``), per unit volume, with ``beta = 3/2`` (BDF2) or ``beta = 1``
(BDF1, first step):

1. convecting flux ``F_x = 2 F^n - F^{n-1}`` (BDF2) or ``F^n`` (BDF1), ``A(F_x)`` and ``a_P`` from the model;
2. momentum predictor ``(beta/dt + A(F_x)) u* = h - grad_c p^n`` with the history
   ``h = (2 u^n - u^{n-1}/2) / dt`` (BDF2) or ``u^n / dt`` (BDF1); both components share the operator;
3. ``n_correctors`` corrections with ``a_t = beta/dt + a_P`` and ``d = 1/a_t``:
   ``u_hat = H(u*) / a_t`` with ``H(u) = h - (A_t u - a_t u)`` (the off-diagonal part), face values
   ``F_hat = bar(u_hat)``, the full pressure from ``sum_f d_f (p_N - p_P) / h_f^2 = div F_hat``, then
   ``F = F_hat - d_f (p_N - p_P) / h_f`` and ``u* = u_hat - d grad_c p``.

The face update is the Rhie-Chow form: ``F - bar(u*) = bar(d grad_c p) - d_f (p_N - p_P)/h_f``, a compact
pressure difference with the central gradient subtracted, so the pressure operator's kernel is the constants
only and a checkerboard cannot survive (P05-C05). The pressure system is the negated model operator plus
``c mean(p)`` (``c`` the mean diagonal): symmetric positive definite, zero-mean solution, warm-started from
``p^n``; ``CG`` and ``DenseLU`` both apply. After every step ``div F = 0`` up to the pressure solve.

Design order: 2 in space; declared time order 1 (``order = 1``): the momentum predictor is BDF2, but the
corrector splitting error is not cleanly ``O(dt^2)`` in the prototype (contract section 4.9, Q3). With
``dt = h/16`` and ``h/32`` the Taylor-Green errors agree within 10 percent at ``n = 16..64``.

AD modes: forward and reverse through ``cfdlab.time.integrate``: the corrector count is static and every
linear solve is a lineax primitive (implicit differentiation); no ``lax.cond`` on traced values.

Invariants: periodic shift equivariance; discrete face-flux continuity after each step. Not a registry row
(steppers are not, contract decision 7).

Limitations: periodic boundaries only (the model's limitation, Q5); fixed ``dt`` (the BDF2 weights assume
equal steps); no body force.

References
----------
- Issa, R. I. (1986). Solution of the implicitly discretised fluid flow equations by operator-splitting.
  J. Comput. Phys. 62, 40-65. doi:10.1016/0021-9991(86)90099-9
- Rhie, C. M. and Chow, W. L. (1983). doi:10.2514/3.8284
- Ferziger, J. H. and Peric, M. (2002). Computational Methods for Fluid Dynamics, 3rd ed., Springer.
  doi:10.1007/978-3-642-56026-2
"""

from typing import Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float, ScalarLike

from cfdlab.core.interfaces import AbstractLinearSolver, AbstractModel, AbstractTimeStepper, Params
from cfdlab.incompressible.collocated import CollocatedNavierStokes, CollocatedState

__all__ = ["PISO", "PISOState"]

CellArray = Float[Array, "nx ny"]


def _roll(a: CellArray, shift: int, axis: int) -> CellArray:
    """Periodic neighbour value ``a[i - shift]`` along ``axis``."""
    return jnp.roll(a, shift, axis=axis)


def _require_collocated(model: AbstractModel[Any]) -> CollocatedNavierStokes:
    """Return ``model`` if it is a ``CollocatedNavierStokes``; raise ValueError otherwise."""
    if not isinstance(model, CollocatedNavierStokes):
        raise ValueError(f"PISO requires a CollocatedNavierStokes model, got {type(model).__name__}")
    return model


def _pressure_operator(model: CollocatedNavierStokes, d_face: tuple[CellArray, CellArray]) -> lx.AbstractLinearOperator:
    """``-M p + c mean(p)``: symmetric positive definite on cell arrays, ``c`` the mean diagonal of ``-M``."""
    de, dn = d_face
    hx, hy = model.grid.spacing
    m_op = model.pressure_correction_operator(d_face)
    c = jnp.mean((de + _roll(de, 1, 0)) / hx**2 + (dn + _roll(dn, 1, 1)) / hy**2)

    def apply(p: CellArray) -> CellArray:
        return -m_op.mv(p) + c * jnp.mean(p)

    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    return lx.FunctionLinearOperator(apply, m_op.in_structure(), tags=tags)


class PISOState(eqx.Module):
    """Final. Stepper state of ``PISO``.

    Parameters
    ----------
    previous : CollocatedState
        ``s_{n-1}`` (equal to ``s_0`` before the first step): the BDF2 history and the flux extrapolation.
    started : Array of shape (), bool
        False before the first step; the first step is BDF1 with the flux ``F^0``.
    """

    previous: CollocatedState
    started: Bool[Array, ""]


class PISO(AbstractTimeStepper[CollocatedState, PISOState]):
    r"""Final. Pressure-implicit with splitting of operators (Issa 1986) on ``CollocatedNavierStokes``.

    Parameters
    ----------
    momentum_solver : AbstractLinearSolver
        Solver of the momentum predictor ``(beta/dt + A(F_x)) u* = b`` (not symmetric: ``GMRES``,
        ``BiCGStab`` or ``DenseLU``).
    pressure_solver : AbstractLinearSolver
        Solver of the deflated pressure system (symmetric positive definite: ``CG`` or ``DenseLU``),
        warm-started from the current pressure.
    n_correctors : int
        Number of pressure corrections per step, ``>= 1`` (static; 2 in every gated test).

    Raises
    ------
    ValueError
        At construction if ``n_correctors < 1``; in ``init`` and ``step`` if the model is not a
        ``CollocatedNavierStokes``.

    Notes
    -----
    BDF2 predictor with the extrapolated convecting flux (BDF1 on the first step):

    .. math::

        \Big(\tfrac{3}{2 \Delta t} + A(2F^n - F^{n-1})\Big) u^* = \frac{2 u^n - u^{n-1}/2}{\Delta t}
        - \mathrm{grad}_c p^n,

    then per corrector ``u_hat = H(u*)/a_t``, ``div(bar(u_hat) - d_f grad_f p) = 0`` for ``p``,
    ``F = bar(u_hat) - d_f grad_f p`` and ``u* = u_hat - d grad_c p``. ``order = 1`` is the claimed time
    order (contract section 4.9). See the module docstring.

    References
    ----------
    - Issa, R. I. (1986). doi:10.1016/0021-9991(86)90099-9
    - Rhie, C. M. and Chow, W. L. (1983). doi:10.2514/3.8284

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.incompressible.collocated import make_collocated
    >>> from cfdlab.linalg.dense import DenseLU
    >>> m = make_collocated(shape=(4, 4))
    >>> one = jnp.ones((4, 4))
    >>> s = (one, 0 * one, 0 * one, one, 0 * one)
    >>> piso = PISO(momentum_solver=DenseLU(throw=False), pressure_solver=DenseLU(throw=False), n_correctors=2)
    >>> s1, _ = piso.step(m, s, piso.init(m, s, 0.0, 0.1, {"nu": 0.1}), 0.0, 0.1, {"nu": 0.1})
    >>> round(float(s1[0][0, 0]), 12)
    1.0
    """

    order: ClassVar[int] = 1
    momentum_solver: AbstractLinearSolver
    pressure_solver: AbstractLinearSolver
    n_correctors: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        if self.n_correctors < 1:
            raise ValueError(f"n_correctors must be >= 1, got {self.n_correctors}")

    def init(
        self, model: AbstractModel[CollocatedState], s: CollocatedState, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> PISOState:
        """Return ``PISOState(previous=s, started=False)``.

        Parameters
        ----------
        model : CollocatedNavierStokes
            Model being integrated.
        s : CollocatedState
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step (unused).
        params : PyTree
            Physical parameters (unused).

        Returns
        -------
        PISOState
            Start state of the stepper.

        Raises
        ------
        ValueError
            If ``model`` is not a ``CollocatedNavierStokes``.
        """
        _require_collocated(model)
        return PISOState(previous=s, started=jnp.asarray(False))

    def step(
        self,
        model: AbstractModel[CollocatedState],
        s: CollocatedState,
        ss: PISOState,
        t: ScalarLike,
        dt: ScalarLike,
        params: Params,
    ) -> tuple[CollocatedState, PISOState]:
        """Advance one PISO step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : CollocatedNavierStokes
            Periodic collocated model (assembly hooks).
        s : CollocatedState
            ``(u, v, p, F_east, F_north)`` at ``t``.
        ss : PISOState
            ``s_{n-1}`` and the start flag.
        t, dt : ScalarLike
            Current time (unused: autonomous model) and fixed time step.
        params : PyTree
            ``params["nu"]``.

        Returns
        -------
        tuple of (CollocatedState, PISOState)
            State at ``t + dt`` and ``PISOState(previous=s, started=True)``.

        Raises
        ------
        ValueError
            If ``model`` is not a ``CollocatedNavierStokes`` or an array is not of shape ``grid.shape``.
        """
        m = _require_collocated(model)
        m.explicit_rhs(s, t, params)  # validates the state shapes at trace time (ValueError)
        u, v, p, fe, fn = s
        uo, vo, _, feo, fno = ss.previous
        hx, hy = m.grid.spacing
        dt_a = jnp.asarray(dt).astype(u.dtype)
        started = ss.started
        beta = jnp.where(started, 1.5, 1.0).astype(u.dtype)
        hist_u = jnp.where(started, 2.0 * u - 0.5 * uo, u) / dt_a
        hist_v = jnp.where(started, 2.0 * v - 0.5 * vo, v) / dt_a
        flux = (jnp.where(started, 2.0 * fe - feo, fe), jnp.where(started, 2.0 * fn - fno, fn))
        op, a_p = m.momentum_operator(flux, params)
        shift = jnp.broadcast_to(beta / dt_a, a_p.shape)
        a_t = a_p + shift
        op_t = op + lx.DiagonalLinearOperator(shift)
        gx, gy = m.central_gradient(p)
        us = self.momentum_solver.solve(op_t, hist_u - gx, x0=u).value
        vs = self.momentum_solver.solve(op_t, hist_v - gy, x0=v).value
        d = 1.0 / a_t
        de, dn = 0.5 * (d + _roll(d, -1, 0)), 0.5 * (d + _roll(d, -1, 1))
        p_op = _pressure_operator(m, (de, dn))
        fe_new, fn_new = fe, fn
        for _ in range(self.n_correctors):
            u_hat = (hist_u - (op_t.mv(us) - a_t * us)) / a_t
            v_hat = (hist_v - (op_t.mv(vs) - a_t * vs)) / a_t
            fe_hat, fn_hat = 0.5 * (u_hat + _roll(u_hat, -1, 0)), 0.5 * (v_hat + _roll(v_hat, -1, 1))
            div = (fe_hat - _roll(fe_hat, 1, 0)) / hx + (fn_hat - _roll(fn_hat, 1, 1)) / hy
            p = self.pressure_solver.solve(p_op, -(div - jnp.mean(div)), x0=p).value
            fe_new = fe_hat - de * (_roll(p, -1, 0) - p) / hx
            fn_new = fn_hat - dn * (_roll(p, -1, 1) - p) / hy
            gx, gy = m.central_gradient(p)
            us, vs = u_hat - d * gx, v_hat - d * gy
        new: CollocatedState = (us, vs, p, fe_new, fn_new)
        return new, PISOState(previous=s, started=jnp.asarray(True))

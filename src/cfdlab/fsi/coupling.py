"""Interface fixed-point accelerators and the strongly coupled interface solve (Phase 7F, section 3.2).

Discretization: none of its own. A Dirichlet-Neumann step is the fixed point ``x = F(x)`` of the interface
displacement ``x`` (``F`` = fluid solve then structure solve). ``solve_interface`` iterates
``x_{k+1} = update(x_k, F(x_k))`` with an accelerator: ``ConstantRelaxation`` (``x + omega r``, ``omega = 1``
is Gauss-Seidel substitution), ``Aitken`` (dynamic relaxation, Kuttler and Wall 2008) or ``IQNILS`` (interface
quasi-Newton with an inverse Jacobian from a least-squares model, Degroote, Bathe and Vierendeels 2009), with
residual ``r_k = F(x_k) - x_k``. The exit test is ``||r_k||_2 <= atol + rtol ||x_k||_2``; the returned ``x``
is the iterate whose residual passed (no update after the test).

Design order: Gauss-Seidel converges linearly with rate ``rho(F_x)`` (diverges when it exceeds 1, the
added-mass instability); IQN-ILS on an affine map of dimension ``n`` is exact after at most ``n + 1``
updates when ``history >= n`` (the least-squares update spans the Krylov space of the linear residual).

AD modes: ``solve_interface`` is differentiable with respect to ``params`` (and whatever ``fn`` closes over)
in forward and reverse mode by implicit differentiation (``optimistix.ImplicitAdjoint``): one linear solve of
``(I - F_x)^T lambda = g`` with the injected ``adjoint_solver``; the iteration itself (a
``lax.while_loop``) is never unrolled, so there is no unrolled reverse mode. Derivatives with respect to
``x0`` are zero. The accelerators are not differentiated.

Invariants: static shapes (IQN-ILS keeps ``(history, n_if)`` arrays with a validity mask, unused columns
zero); the interface dtype is kept (float32 stays float32); ``ConstantRelaxation(1.0)`` returns ``F(x)``
bitwise; ``n_iter`` counts accelerator updates applied to ``x0`` (0 when ``x0`` already passes, ``max_iter``
when the budget is exhausted); ``residual_norm`` is ``||F(x) - x||_2`` at the returned ``x`` under
``stop_gradient``.

Limitations: history columns from earlier time steps are not reused and no column filtering is done
(``# PHASE2:`` IQN-ILS reuse and filtering); a near-dependent history gives large least-squares
coefficients, bounded only by the cut-off ``rcond = n_if eps``. The Aitken factor is capped at
``omega_max`` in magnitude, not otherwise safeguarded.

References
----------
- Kuttler, U. and Wall, W. A. (2008). Fixed-point fluid-structure interaction solvers with dynamic
  relaxation. Comput. Mech. 43. doi:10.1007/s00466-008-0255-5
- Degroote, J., Bathe, K.-J. and Vierendeels, J. (2009). Performance of a new partitioned procedure versus a
  monolithic procedure in fluid-structure interaction. Comput. Struct. 87. doi:10.1016/j.compstruc.2008.11.013
- Causin, P., Gerbeau, J.-F. and Nobile, F. (2005). Added-mass effect in the design of partitioned
  algorithms for fluid-structure problems. doi:10.1016/j.cma.2004.12.005
"""

import abc
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import optimistix as optx
from jaxtyping import Array, Bool, Float, Int, Scalar

from cfdlab.core.interfaces import AbstractLinearSolver, Params, PyTree
from cfdlab.fsi.base import CouplingSolution, InterfaceVector

__all__ = [
    "COUPLING_ATOL",
    "COUPLING_MAX_ITER",
    "COUPLING_RTOL",
    "IQNILS",
    "AbstractCouplingAccelerator",
    "Aitken",
    "ConstantRelaxation",
    "solve_interface",
]

COUPLING_RTOL = 1e-12
"""Default relative coupling tolerance (a solver setting, Phase 02 amendment 22)."""
COUPLING_ATOL = 1e-14
"""Default absolute coupling tolerance per unit interface scale: pass ``COUPLING_ATOL * scale``."""
COUPLING_MAX_ITER = 100
"""Default coupling iteration budget."""


def _check_omega(omega: float, name: str) -> None:
    if not 0.0 < omega <= 1.0:
        raise ValueError(f"{name}: relaxation factor must lie in (0, 1], got {omega}")


class AbstractCouplingAccelerator(eqx.Module):
    """An update rule ``x_{k+1} = update(x_k, F(x_k))`` of the interface fixed point ``x = F(x)``."""

    @abc.abstractmethod
    def init(self, x0: InterfaceVector, fx0: InterfaceVector) -> PyTree:
        """Return the initial accelerator state (static shapes; only shape and dtype of the inputs are used).

        Parameters
        ----------
        x0 : Array of shape (n_if,)
            First interface iterate.
        fx0 : Array of shape (n_if,)
            An array of the layout of ``F(x0)``.

        Returns
        -------
        PyTree
            Accelerator state with no history.
        """

    @abc.abstractmethod
    def update(self, x: InterfaceVector, fx: InterfaceVector, acc: PyTree) -> tuple[InterfaceVector, PyTree]:
        """Return the next iterate and state from ``x_k`` and ``F(x_k)``.

        Parameters
        ----------
        x : Array of shape (n_if,)
            Current iterate ``x_k``.
        fx : Array of shape (n_if,)
            ``F(x_k)``.
        acc : PyTree
            Accelerator state.

        Returns
        -------
        tuple of (Array of shape (n_if,), PyTree)
            ``x_{k+1}`` and the updated state.
        """


class ConstantRelaxation(AbstractCouplingAccelerator):
    """Final. Constant under-relaxation ``x_{k+1} = x_k + omega (F(x_k) - x_k)``.

    Parameters
    ----------
    omega : float
        Relaxation factor in ``(0, 1]`` (static); ``omega = 1`` is Gauss-Seidel substitution and returns
        ``F(x_k)`` itself.

    Raises
    ------
    ValueError
        If ``omega`` lies outside ``(0, 1]``.
    """

    omega: float = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        _check_omega(self.omega, "ConstantRelaxation.omega")

    def init(self, x0: InterfaceVector, fx0: InterfaceVector) -> PyTree:
        """Return the empty state (constant relaxation keeps no history)."""
        return None

    def update(self, x: InterfaceVector, fx: InterfaceVector, acc: PyTree) -> tuple[InterfaceVector, PyTree]:
        """Return ``x + omega (F(x) - x)`` (``F(x)`` itself for ``omega = 1``)."""
        if self.omega == 1.0:
            return fx, acc
        return x + self.omega * (fx - x), acc


class _AitkenState(eqx.Module):
    r_prev: Float[Array, " n_if"]
    omega: Float[Array, ""]
    has_prev: Bool[Array, ""]


class Aitken(AbstractCouplingAccelerator):
    """Final. Aitken dynamic relaxation (Kuttler and Wall 2008).

    Parameters
    ----------
    omega0 : float
        First relaxation factor, in ``(0, 1]`` (static).
    omega_max : float
        Cap on ``|omega_k|``, ``> 0`` (static), applied by ``jnp.where`` on the sign.

    Raises
    ------
    ValueError
        If ``omega0`` lies outside ``(0, 1]`` or ``omega_max <= 0``.

    Notes
    -----
    ``x_{k+1} = x_k + omega_k r_k`` with ``omega_0 = omega0`` and

    ``omega_k = -omega_{k-1} r_{k-1}^T (r_k - r_{k-1}) / ||r_k - r_{k-1}||_2^2``,

    then ``omega_k <- sign(omega_k) min(|omega_k|, omega_max)``. Equal consecutive residuals keep
    ``omega_{k-1}``.
    """

    omega0: float = eqx.field(static=True, converter=float)
    omega_max: float = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        _check_omega(self.omega0, "Aitken.omega0")
        if not self.omega_max > 0.0:
            raise ValueError(f"Aitken.omega_max must be > 0, got {self.omega_max}")

    def init(self, x0: InterfaceVector, fx0: InterfaceVector) -> PyTree:
        """Return the state with no previous residual and ``omega = omega0``."""
        return _AitkenState(
            r_prev=jnp.zeros_like(x0),
            omega=jnp.asarray(self.omega0, dtype=x0.dtype),
            has_prev=jnp.asarray(False),
        )

    def update(self, x: InterfaceVector, fx: InterfaceVector, acc: PyTree) -> tuple[InterfaceVector, PyTree]:
        """Return ``x + omega_k r_k`` with the Kuttler-Wall factor ``omega_k``."""
        r = fx - x
        dr = r - acc.r_prev
        den = jnp.vdot(dr, dr)
        safe = jnp.where(den > 0, den, jnp.ones_like(den))
        aitken = -acc.omega * (jnp.vdot(acc.r_prev, dr) / safe)
        omega = jnp.where(den > 0, aitken, acc.omega)
        omega = jnp.where(omega > self.omega_max, self.omega_max, omega)
        omega = jnp.where(omega < -self.omega_max, -self.omega_max, omega)
        omega = jnp.where(acc.has_prev, omega, jnp.asarray(self.omega0, dtype=x.dtype))
        return x + omega * r, _AitkenState(r_prev=r, omega=omega, has_prev=jnp.asarray(True))


class _IQNState(eqx.Module):
    v: Float[Array, "history n_if"]
    w: Float[Array, "history n_if"]
    mask: Bool[Array, " history"]
    r_prev: Float[Array, " n_if"]
    fx_prev: Float[Array, " n_if"]
    has_prev: Bool[Array, ""]


class IQNILS(AbstractCouplingAccelerator):
    """Final. Interface quasi-Newton with an inverse Jacobian from a least-squares model (IQN-ILS).

    Parameters
    ----------
    omega0 : float
        Relaxation of the first step (no history), in ``(0, 1]`` (static).
    history : int
        Number of difference columns kept, ``>= 1`` (static capacity; unused columns masked to zero).

    Raises
    ------
    ValueError
        If ``omega0`` lies outside ``(0, 1]`` or ``history < 1``.

    Notes
    -----
    Degroote, Bathe and Vierendeels (2009), section 3: with ``r_k = F(x_k) - x_k``, the columns
    ``V = [r_k - r_{k-1}, ...]`` and ``W = [F(x_k) - F(x_{k-1}), ...]`` (newest first),

    ``c = argmin_c ||V c + r_k||_2`` and ``x_{k+1} = F(x_k) + W c``,

    solved by ``jnp.linalg.lstsq`` (SVD, minimum norm, ``rcond = n_if eps``), so zero columns are inert.
    Without history ``x_1 = x_0 + omega0 r_0``. Columns of earlier time steps are not reused.
    """

    omega0: float = eqx.field(static=True, converter=float)
    history: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        _check_omega(self.omega0, "IQNILS.omega0")
        if self.history < 1:
            raise ValueError(f"IQNILS.history must be >= 1, got {self.history}")

    def init(self, x0: InterfaceVector, fx0: InterfaceVector) -> PyTree:
        """Return the state with an empty (all masked) history."""
        cols = jnp.zeros((self.history, *x0.shape), dtype=x0.dtype)
        return _IQNState(
            v=cols,
            w=cols,
            mask=jnp.zeros((self.history,), dtype=bool),
            r_prev=jnp.zeros_like(x0),
            fx_prev=jnp.zeros_like(fx0),
            has_prev=jnp.asarray(False),
        )

    def update(self, x: InterfaceVector, fx: InterfaceVector, acc: PyTree) -> tuple[InterfaceVector, PyTree]:
        """Return the IQN-ILS iterate ``F(x_k) + W c`` (relaxed step without history)."""
        r = fx - x
        mask = jnp.where(acc.has_prev, jnp.concatenate([jnp.ones((1,), bool), acc.mask[:-1]]), acc.mask)
        v = jnp.where(acc.has_prev, jnp.concatenate([(r - acc.r_prev)[None], acc.v[:-1]]), acc.v)
        w = jnp.where(acc.has_prev, jnp.concatenate([(fx - acc.fx_prev)[None], acc.w[:-1]]), acc.w)
        keep = mask[:, None].astype(x.dtype)
        v, w = v * keep, w * keep
        rcond = x.shape[0] * float(jnp.finfo(x.dtype).eps)
        c = jnp.linalg.lstsq(v.T, -r, rcond=rcond)[0]
        x_new = jnp.where(acc.has_prev, fx + w.T @ c, x + self.omega0 * r)
        state = _IQNState(v=v, w=w, mask=mask, r_prev=r, fx_prev=fx, has_prev=jnp.asarray(True))
        return x_new, state


class _CouplingState(eqx.Module):
    acc: PyTree
    residual_norm: Float[Array, ""]
    converged: Bool[Array, ""]
    nonfinite: Bool[Array, ""]
    n_update: Int[Array, ""]


class _PartitionedFixedPoint(optx.AbstractFixedPointSolver[Any, Any, _CouplingState]):
    """Fixed-point solver whose step evaluates ``F``, tests the exit criterion and calls the accelerator."""

    accelerator: AbstractCouplingAccelerator
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    norm: Callable[[PyTree], Scalar] = optx.two_norm

    def init(self, fn: Any, y: Any, args: Any, options: Any, f_struct: Any, aux_struct: Any, tags: Any) -> Any:
        del fn, args, options, f_struct, aux_struct, tags
        return _CouplingState(
            acc=self.accelerator.init(y, y),
            residual_norm=jnp.asarray(jnp.inf, dtype=y.dtype),
            converged=jnp.asarray(False),
            nonfinite=jnp.asarray(False),
            n_update=jnp.asarray(0),
        )

    def step(self, fn: Any, y: Any, args: Any, options: Any, state: Any, tags: Any) -> Any:
        del options, tags
        fy, aux = fn(y, args)
        rnorm = self.norm(fy - y)
        # amendment 9: an overflowed iterate gives inf <= atol + rtol inf, so finiteness is required too
        finite = jnp.isfinite(rnorm) & jnp.all(jnp.isfinite(y))
        conv = finite & (rnorm <= self.atol + self.rtol * self.norm(y))
        x_new, acc = self.accelerator.update(y, fy, state.acc)
        new_y = jnp.where(conv, y, x_new)
        n_update = state.n_update + jnp.where(conv, 0, 1)
        new_state = _CouplingState(acc=acc, residual_norm=rnorm, converged=conv, nonfinite=~finite, n_update=n_update)
        return new_y, new_state, aux

    def terminate(self, fn: Any, y: Any, args: Any, options: Any, state: Any, tags: Any) -> Any:
        del fn, y, args, options, tags
        result = optx.RESULTS.where(state.nonfinite, optx.RESULTS.nonfinite, optx.RESULTS.successful)
        return state.converged | state.nonfinite, result

    def postprocess(
        self, fn: Any, y: Any, aux: Any, args: Any, options: Any, state: Any, tags: Any, result: Any
    ) -> Any:
        del fn, args, options, state, tags, result
        return y, aux, {}


def _as_lineax(solver: lx.AbstractLinearSolver | AbstractLinearSolver) -> lx.AbstractLinearSolver:
    """Return the lineax form of the adjoint solver (``as_lineax()`` of a cfdlab solver)."""
    if isinstance(solver, lx.AbstractLinearSolver):
        return solver
    to_lineax = getattr(solver, "as_lineax", None)
    if to_lineax is None:
        raise ValueError(f"solve_interface: adjoint_solver {type(solver).__name__} has no as_lineax()")
    out: lx.AbstractLinearSolver = to_lineax()
    return out


@eqx.filter_jit
def _solve(
    fn: Callable[[InterfaceVector, Params], InterfaceVector],
    x0: InterfaceVector,
    params: Params,
    accelerator: AbstractCouplingAccelerator,
    rtol: float,
    atol: float,
    max_iter: int,
    adjoint_solver: lx.AbstractLinearSolver | AbstractLinearSolver,
) -> CouplingSolution:
    solver = _PartitionedFixedPoint(accelerator=accelerator, rtol=rtol, atol=atol)
    sol = optx.fixed_point(
        fn,
        solver,
        x0,
        params,
        max_steps=max_iter,
        adjoint=optx.ImplicitAdjoint(linear_solver=_as_lineax(adjoint_solver)),
        throw=False,
    )
    x = sol.value
    converged = sol.result == optx.RESULTS.successful
    state: _CouplingState = sol.state

    def _recompute() -> Scalar:
        xs = jax.lax.stop_gradient(x)
        return jnp.linalg.norm(fn(xs, jax.lax.stop_gradient(params)) - xs)

    rnorm = jax.lax.cond(converged, lambda: state.residual_norm, _recompute)
    return CouplingSolution(
        x=x,
        n_iter=jax.lax.stop_gradient(state.n_update),
        residual_norm=jax.lax.stop_gradient(rnorm),
        converged=converged,
    )


def solve_interface(
    fn: Callable[[InterfaceVector, Params], InterfaceVector],
    x0: InterfaceVector,
    params: Params,
    accelerator: AbstractCouplingAccelerator,
    *,
    rtol: float,
    atol: float,
    max_iter: int,
    adjoint_solver: lx.AbstractLinearSolver | AbstractLinearSolver,
) -> CouplingSolution:
    """Solve the interface fixed point ``x = fn(x, params)`` with an accelerator (strong coupling).

    Parameters
    ----------
    fn : callable
        Interface map ``F(x, params)`` of one Dirichlet-Neumann pass (fluid then structure); it must
        capture only static data (arrays it depends on go through ``params``).
    x0 : Array of shape (n_if,)
        First iterate (the structure predictor ``x^n + dt v^n``).
    params : PyTree
        Parameters; derivatives flow through them by implicit differentiation.
    accelerator : AbstractCouplingAccelerator
        Update rule of the iteration.
    rtol : float
        Relative tolerance, ``>= 0`` (static).
    atol : float
        Absolute tolerance, ``> 0`` (static); the exit test is ``||F(x) - x||_2 <= atol + rtol ||x||_2``.
    max_iter : int
        Maximum number of ``F`` evaluations (and updates), ``>= 1`` (static).
    adjoint_solver : lineax.AbstractLinearSolver or cfdlab AbstractLinearSolver
        Solver of the implicit-differentiation system ``(I - F_x)^T lambda = g``: a lineax solver, or a
        cfdlab solver with ``as_lineax()`` (``DenseLU``, ``GMRES``, ``BiCGStab``).

    Returns
    -------
    CouplingSolution
        Interface displacement, update count, exit residual and convergence flag.

    Raises
    ------
    ValueError
        If ``rtol < 0``, ``atol <= 0`` or ``max_iter < 1``.

    Notes
    -----
    Wraps a private ``optimistix.AbstractFixedPointSolver`` whose step evaluates ``F(x_k)``, tests
    ``||r_k||_2 <= atol + rtol ||x_k||_2`` (with ``x_k`` and ``||r_k||_2`` finite) and, if the test fails,
    applies ``accelerator.update``; a non-finite ``x_k`` or ``||r_k||_2`` ends the loop with ``converged`` False;
    ``optimistix.fixed_point`` runs it with ``ImplicitAdjoint`` and ``throw=False``, and ``converged`` is
    the solution's result code. ``dx*/dp = (I - F_x)^{-1} F_p`` (implicit function theorem).
    """
    rtol, atol, max_iter = float(rtol), float(atol), int(max_iter)
    if rtol < 0.0:
        raise ValueError(f"solve_interface: rtol must be >= 0, got {rtol}")
    if not atol > 0.0:
        raise ValueError(f"solve_interface: atol must be > 0, got {atol}")
    if max_iter < 1:
        raise ValueError(f"solve_interface: max_iter must be >= 1, got {max_iter}")
    _as_lineax(adjoint_solver)
    return _solve(fn, x0, params, accelerator, rtol, atol, max_iter, adjoint_solver)

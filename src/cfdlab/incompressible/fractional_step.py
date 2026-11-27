"""Fractional-step (projection) time steppers for MAC projection models: Chorin and incremental pressure correction.

Discretization: one step from ``t`` to ``t + dt`` on an ``AbstractProjectionModel`` (``cfdlab.incompressible.base``)
with ``E = explicit_part`` (convection and explicit forcing), ``L_0 = implicit_linear`` (viscous operator with
homogeneous boundary data and implicit linear forcing), ``b = implicit_affine`` (boundary lift and implicit affine
forcing), ``G`` and ``D`` the MAC gradient and divergence and ``P`` the model's projection.

- ``ChorinProjection`` (Chorin 1968; Temam 1969), no pressure in the predictor:
  ``u* = u + dt E(u, t)``, ``(I - dt L_0) u** = u* + dt b(t + dt)``, ``u^{n+1} = P u**``.
- ``IncrementalPressureCorrection`` (van Kan 1986), BDF2 with second-order extrapolation of ``E`` (BDF1 and
  ``E^n`` alone on the first step, ``phi^0 = 0``):
  ``(a0/dt - L_0) u* = (a1 u^n + a2 u^{n-1})/dt + (2 E^n - E^{n-1}) + b(t + dt) - G phi^n``,
  ``psi = (a0/dt) phi_p`` with ``P u* = u* - G phi_p``, ``phi^{n+1} = phi^n + psi`` (minus ``nu D u*`` in the
  rotational form of Guermond, Minev and Shen 2006), ``u^{n+1} = u* - (dt/a0) G psi = P u*``;
  ``(a0, a1, a2) = (3/2, 2, -1/2)`` (BDF2) or ``(1, 1, 0)`` (BDF1).

The implicit systems ``(c I - L_0) x = r`` act on the whole model state (a scalar such as temperature diffuses in
the same solve) and are solved by the injected ``AbstractLinearSolver`` on a lineax ``FunctionLinearOperator``,
tagged symmetric and positive semi-definite exactly when ``model.implicit_is_symmetric()`` (then ``CG`` applies;
otherwise use ``GMRES`` or ``BiCGStab``), warm-started from the current state under ``stop_gradient`` (lineax
does not differentiate its initial guess). ``L_0`` is zero on boundary-data faces, so those faces keep the data
of the current state.

Design order: time order 1 (Chorin) and 2 (IPC); the space order is the model's.

AD modes: forward and reverse through ``cfdlab.time.integrate``: every implicit solve is a lineax primitive (or a
``custom_linear_solve`` of the injected solver) and the BDF1/BDF2 switch is a ``jnp.where`` on the stepper flag
(no Python control flow on traced values).

Invariants: after every step the velocity is discretely solenoidal (``D u^{n+1} = 0`` to the projection solve);
periodic shift equivariance whenever the model has it.

Limitations: fixed ``dt`` (the BDF2 weights assume equal steps); the boundary-data faces of the state are carried
from the input state (time-independent normal boundary data, as in the method-of-lines model); the rotational
form reads ``params["nu"]``; not registry rows (steppers are not, contract decision 7).

References
----------
- Chorin, A. J. (1968). Numerical solution of the Navier-Stokes equations. Math. Comp. 22, 745-762.
  doi:10.1090/S0025-5718-1968-0242392-2
- Temam, R. (1969). Sur l'approximation de la solution des equations de Navier-Stokes par la methode des pas
  fractionnaires (II). Arch. Ration. Mech. Anal. 33, 377-385. doi:10.1007/BF00247696
- van Kan, J. (1986). A second-order accurate pressure-correction scheme for viscous incompressible flow.
  SIAM J. Sci. Stat. Comput. 7, 870-891. doi:10.1137/0907059
- Guermond, J. L., Minev, P. and Shen, J. (2006). An overview of projection methods for incompressible flows.
  Comput. Methods Appl. Mech. Engrg. 195, 6011-6045. doi:10.1016/j.cma.2005.10.010
"""

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float, PyTree, ScalarLike

from cfdlab.core.interfaces import AbstractLinearSolver, AbstractModel, AbstractTimeStepper, Params
from cfdlab.incompressible.base import AbstractProjectionModel
from cfdlab.incompressible.projection import MACState

__all__ = ["ChorinProjection", "IPCState", "IncrementalPressureCorrection"]


def _require_projection_model(model: AbstractModel[Any], name: str) -> AbstractProjectionModel[Any]:
    """Return ``model`` if it is an ``AbstractProjectionModel``; raise ValueError otherwise."""
    if not isinstance(model, AbstractProjectionModel):
        raise ValueError(f"{name} requires an AbstractProjectionModel, got {type(model).__name__}")
    return model


def _dtype(model: AbstractProjectionModel[Any], s: PyTree) -> Any:
    """Floating dtype of the velocity of ``s``."""
    return jnp.result_type(*model.velocity(s))


def _cast(tree: PyTree, like: PyTree) -> PyTree:
    """``tree`` with every leaf cast to the dtype of the matching leaf of ``like``."""
    return jax.tree.map(lambda a, b: jnp.asarray(a).astype(jnp.result_type(b)), tree, like)


def _sub_velocity(model: AbstractProjectionModel[Any], s: PyTree, g: MACState) -> PyTree:
    """``s`` with ``g`` subtracted from its velocity part."""
    u = model.velocity(s)
    return model.with_velocity(s, tuple(ud - gd.astype(ud.dtype) for ud, gd in zip(u, g, strict=True)))


def _implicit_operator(
    model: AbstractProjectionModel[Any], s: PyTree, params: Params, shift: Float[Array, ""]
) -> lx.FunctionLinearOperator:
    """``x -> shift x - implicit_linear(x)`` on the state structure of ``s``, tagged SPD iff symmetric."""

    def apply(x: PyTree) -> PyTree:
        return jax.tree.map(lambda a, la: shift * a - la, x, model.implicit_linear(x, params))

    structure = jax.eval_shape(lambda: s)
    sym = model.implicit_is_symmetric()
    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag}) if sym else frozenset()
    return lx.FunctionLinearOperator(apply, structure, tags=tags)


class ChorinProjection(AbstractTimeStepper[PyTree, None]):
    r"""Final. Non-incremental projection (Chorin 1968; Temam 1969), first order in time.

    Parameters
    ----------
    implicit_solver : AbstractLinearSolver
        Solver of ``(I/dt - implicit_linear) x = rhs`` (``CG`` when ``model.implicit_is_symmetric()``,
        otherwise ``GMRES`` or ``BiCGStab``), warm-started from the current state.

    Raises
    ------
    ValueError
        In ``init`` and ``step`` if the model is not an ``AbstractProjectionModel``; from the solver if ``CG``
        receives the untagged operator of a non-symmetric model.

    Notes
    -----
    .. math::

        u^* = u^n + \Delta t\, E(u^n, t), \quad
        (I - \Delta t L_0) u^{**} = u^* + \Delta t\, b(t + \Delta t), \quad
        u^{n+1} = P u^{**}.

    The solve is written as ``(I/dt - L_0) u** = u^n/dt + E + b``. See the module docstring.

    References
    ----------
    - Chorin, A. J. (1968). doi:10.1090/S0025-5718-1968-0242392-2
    - Temam, R. (1969). doi:10.1007/BF00247696

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.incompressible.mac_model import make_mac
    >>> from cfdlab.linalg.krylov import CG
    >>> m = make_mac(shape=(4, 4))
    >>> s = (jnp.ones((4, 4)), jnp.zeros((4, 4)))
    >>> ch = ChorinProjection(implicit_solver=CG(rtol=1e-10, atol=1e-10))
    >>> s1, _ = ch.step(m, s, ch.init(m, s, 0.0, 0.1, {"nu": 0.1}), 0.0, 0.1, {"nu": 0.1})
    >>> round(float(s1[0][0, 0]), 10)
    1.0
    """

    order: ClassVar[int] = 1
    implicit_solver: AbstractLinearSolver

    def init(self, model: AbstractModel[PyTree], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None`` (no history).

        Parameters
        ----------
        model : AbstractProjectionModel
            Model being integrated.
        s : PyTree
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step (unused).
        params : PyTree
            Physical parameters (unused).

        Returns
        -------
        None
            Chorin keeps no stepper state.

        Raises
        ------
        ValueError
            If ``model`` is not an ``AbstractProjectionModel``.
        """
        _require_projection_model(model, "ChorinProjection")
        return None

    def step(
        self, model: AbstractModel[PyTree], s: PyTree, ss: None, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, None]:
        """Advance one Chorin step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractProjectionModel
            Model supplying the hooks.
        s : PyTree
            State at ``t``.
        ss : None
            Unused stepper state.
        t, dt : ScalarLike
            Current time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, None)
            State at ``t + dt`` with a projected velocity, and ``None``.

        Raises
        ------
        ValueError
            If ``model`` is not an ``AbstractProjectionModel``.
        """
        m = _require_projection_model(model, "ChorinProjection")
        dtype = _dtype(m, s)
        dt_a = jnp.asarray(dt).astype(dtype)
        e = m.explicit_part(s, t, params)
        b = _cast(m.implicit_affine(t + dt, params), s)
        rhs = jax.tree.map(lambda x, ei, bi: x / dt_a + ei + bi, s, e, b)
        op = _implicit_operator(m, s, params, 1.0 / dt_a)
        x = self.implicit_solver.solve(op, rhs, x0=jax.lax.stop_gradient(s)).value
        u = m.projection(m.velocity(x)).velocity
        return m.with_velocity(x, u), None


class IPCState(eqx.Module):
    """Final. Stepper state of ``IncrementalPressureCorrection``.

    Parameters
    ----------
    u_prev : PyTree
        The state ``s^{n-1}`` (equal to ``s^0`` before the first step).
    explicit_prev : PyTree
        ``E^{n-1} = explicit_part(s^{n-1}, t^{n-1})`` (``E(s^0, t_0)`` before the first step).
    phi : Array of shape ``grid.shape``
        The pressure-like potential ``phi^n`` (zero before the first step).
    started : Array of shape (), bool
        False before the first step; the first step is BDF1 with ``E^n`` alone.
    """

    u_prev: PyTree
    explicit_prev: PyTree
    phi: Float[Array, "*cells"]
    started: Bool[Array, ""]


class IncrementalPressureCorrection(AbstractTimeStepper[PyTree, IPCState]):
    r"""Final. Incremental pressure correction, BDF2 (van Kan 1986), second order in time.

    Parameters
    ----------
    implicit_solver : AbstractLinearSolver
        Solver of ``(a0/dt - implicit_linear) u* = rhs`` (``CG`` when ``model.implicit_is_symmetric()``),
        warm-started from the current state.
    rotational : bool
        Static. True: rotational pressure update ``phi^{n+1} = phi^n + psi - nu D u*`` (Timmermans form;
        Guermond, Minev and Shen 2006, reads ``params["nu"]``); False: standard ``phi^{n+1} = phi^n + psi``.

    Raises
    ------
    ValueError
        In ``init`` and ``step`` if the model is not an ``AbstractProjectionModel``.

    Notes
    -----
    .. math::

        \Big(\frac{a_0}{\Delta t} - L_0\Big) u^* = \frac{a_1 u^n + a_2 u^{n-1}}{\Delta t}
        + (2 E^n - E^{n-1}) + b(t + \Delta t) - G \phi^n,

    ``psi = (a0/dt) phi_p`` with ``P u* = u* - G phi_p`` and ``u^{n+1} = u* - (dt/a0) G psi = P u*``;
    ``(a0, a1, a2) = (3/2, 2, -1/2)``, and ``(1, 1, 0)`` with ``E^n`` alone on the first step. See the module
    docstring.

    References
    ----------
    - van Kan, J. (1986). doi:10.1137/0907059
    - Guermond, J. L., Minev, P. and Shen, J. (2006). doi:10.1016/j.cma.2005.10.010

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.incompressible.mac_model import make_mac
    >>> from cfdlab.linalg.krylov import CG
    >>> m = make_mac(shape=(4, 4))
    >>> s = (jnp.ones((4, 4)), jnp.zeros((4, 4)))
    >>> ipc = IncrementalPressureCorrection(implicit_solver=CG(rtol=1e-10, atol=1e-10), rotational=False)
    >>> s1, ss1 = ipc.step(m, s, ipc.init(m, s, 0.0, 0.1, {"nu": 0.1}), 0.0, 0.1, {"nu": 0.1})
    >>> round(float(s1[0][0, 0]), 10), bool(ss1.started)
    (1.0, True)
    """

    order: ClassVar[int] = 2
    implicit_solver: AbstractLinearSolver
    rotational: bool = eqx.field(static=True)

    def init(self, model: AbstractModel[PyTree], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> IPCState:
        """Return ``IPCState(u_prev=s, explicit_prev=E(s, t0), phi=0, started=False)``.

        Parameters
        ----------
        model : AbstractProjectionModel
            Model being integrated.
        s : PyTree
            Initial state.
        t0 : ScalarLike
            Initial time.
        dt : ScalarLike
            Time step (unused).
        params : PyTree
            Physical parameters.

        Returns
        -------
        IPCState
            Start state of the stepper (cell-shaped zero ``phi`` in the velocity dtype).

        Raises
        ------
        ValueError
            If ``model`` is not an ``AbstractProjectionModel``.
        """
        m = _require_projection_model(model, "IncrementalPressureCorrection")
        phi = jnp.zeros(m.grid.shape, _dtype(m, s))
        return IPCState(u_prev=s, explicit_prev=m.explicit_part(s, t0, params), phi=phi, started=jnp.asarray(False))

    def step(
        self, model: AbstractModel[PyTree], s: PyTree, ss: IPCState, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, IPCState]:
        """Advance one IPC step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractProjectionModel
            Model supplying the hooks.
        s : PyTree
            State at ``t``.
        ss : IPCState
            History, pressure and start flag.
        t, dt : ScalarLike
            Current time and fixed time step.
        params : PyTree
            Physical parameters (``params["nu"]`` in the rotational form).

        Returns
        -------
        tuple of (PyTree, IPCState)
            State at ``t + dt`` and the updated stepper state.

        Raises
        ------
        ValueError
            If ``model`` is not an ``AbstractProjectionModel``.
        """
        m = _require_projection_model(model, "IncrementalPressureCorrection")
        dtype = _dtype(m, s)
        dt_a = jnp.asarray(dt).astype(dtype)
        started = ss.started
        a0 = jnp.where(started, 1.5, 1.0).astype(dtype)
        a1 = jnp.where(started, 2.0, 1.0).astype(dtype)
        a2 = jnp.where(started, -0.5, 0.0).astype(dtype)
        e = m.explicit_part(s, t, params)
        e_x = jax.tree.map(lambda en, ep: jnp.where(started, 2.0 * en - ep, en), e, ss.explicit_prev)
        b = _cast(m.implicit_affine(t + dt, params), s)
        rhs = jax.tree.map(lambda x, xp, ei, bi: (a1 * x + a2 * xp) / dt_a + ei + bi, s, ss.u_prev, e_x, b)
        rhs = _sub_velocity(m, rhs, m.projection.gradient(ss.phi))
        op = _implicit_operator(m, s, params, a0 / dt_a)
        x = self.implicit_solver.solve(op, rhs, x0=jax.lax.stop_gradient(s)).value
        u_star = m.velocity(x)
        res = m.projection(u_star)
        phi = ss.phi + (a0 / dt_a) * res.phi.astype(dtype)
        if self.rotational:
            nu = jnp.asarray(params["nu"]).astype(dtype)
            phi = phi - nu * m.projection.divergence(u_star)
        new_ss = IPCState(u_prev=s, explicit_prev=e, phi=phi, started=jnp.asarray(True))
        return m.with_velocity(x, res.velocity), new_ss

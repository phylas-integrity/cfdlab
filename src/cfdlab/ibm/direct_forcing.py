"""Direct-forcing immersed boundary inside SSPRK3 for MAC projection models, and the body-force observable.

Discretization: one SSPRK3 step in Shu-Osher form (Shu and Osher 1988) on an ``AbstractProjectionModel``
(``cfdlab.incompressible.base``) with the direct forcing of Uhlmann (2005) applied in every stage. Stage ``i``
with Shu-Osher weights ``(a_i, b_i, c_i) = (0, 1, 0), (3/4, 1/4, 1), (1/3, 2/3, 1/2)`` and base state ``x_i``
(``x_1 = s^n``):

- predictor ``u~ = a_i u^n + b_i (x_i + dt E(x_i, t + c_i dt))`` with ``E = model.explicit_rhs`` (the projected
  tendency, so the boundary-data and outflow treatment of the model apply);
- ``n_forcing_iterations`` passes of ``F = (U_b - J P u~)/(b_i dt)``, ``u~ += b_i dt S F`` per velocity
  component on its own face set (``cfdlab.ibm.transfer``), with ``P`` the projection of the model: the direct
  forcing of Uhlmann (2005) and the multi-direct passes of Luo et al. (2007) evaluated on the projected predictor,
  a Richardson iteration on ``(J P S) F = (U_b - J P u~)/(b_i dt)`` (the operator of the projection approach of
  Taira and Colonius 2007). Forcing ``J u~`` instead lets the closing projection remove the gradient part of
  ``S F`` and re-open the slip by ``b_i dt |J G phi|``, which does not shrink with ``h`` at fixed CFL (debug
  P05-C08, amendment 22); the stage force
  ``F_i`` is the sum of the passes;
- ``x_{i+1} = with_velocity(u~, P u~)`` (projection of the model).

``marker_force`` returns the step force ``F = F_1/6 + F_2/6 + 2 F_3/3`` per marker: the SSPRK3 quadrature
weights, which are the weights with which the stage forcings enter ``u^{n+1}`` (each stage forcing is scaled by
``b_i`` and by the later convex weights). The force on the body is ``-sum_k F_k Delta V_k`` (steady flow; the
inner-fluid inertia correction is zero at steady state), returned by ``ImmersedForce``. Boundary-data faces of
wall axes never receive forcing.

Design order: declared 1 in time (the forcing is first order at the interface); in space the model's order with
the first-order smearing of the regularized delta at the interface.

AD modes: forward and reverse (``vjp_unrolled``) through the step: the transfer operators are linear in the
values, the iteration count is static, and the projection differentiates through the injected solver; the
force is differentiable in the marker positions (``C^1`` kernels). Contract section 8: unit ``check_grads``
only.

Invariants: on a periodic box the W-weighted momentum change of one step equals ``dt sum_k F_k Delta V_k``
(force conservation of ``S``, momentum conservation of the skew form and of the projection); a uniform flow
equal to the body velocity is a fixed point; with no active marker the step is SSPRK3 on the projected
tendency; ``D u^{n+1} = 0`` to the projection solve.

Limitations: rigid prescribed marker velocity ``U_b`` (time independent, markers fixed); the exact
Lagrangian force solve (CG on ``J P S``, Taira and Colonius 2007) is opt-in through ``force_solver`` (for example
``cfdlab.linalg.krylov.CG`` with ``atol > 0``), optionally with the dense matrix from ``assemble_forcing_matrix``
given as ``forcing_matrix``; ``J P S`` has condition number about 2e4 on the DFG 2D-1 markers and CG needs about
150 projections per stage matrix-free, so without ``force_solver`` the fixed Richardson passes leave a residual slip
that decays with the pass count; the body force omits the inner-fluid inertia term
(exact at steady state only); markers whose stencil crosses a wall raise at run time (``cfdlab.ibm.transfer``);
2D or 3D MAC states as the model allows.

References
----------
- Uhlmann, M. (2005). An immersed boundary method with direct forcing for the simulation of particulate
  flows. J. Comput. Phys. 209, 448-476. doi:10.1016/j.jcp.2005.03.017
- Luo, K., Wang, Z., Fan, J. and Cen, K. (2007). Full-scale solutions to particle-laden flows: multidirect
  forcing and immersed boundary method. Phys. Rev. E 76, 066709. doi:10.1103/PhysRevE.76.066709
- Shu, C.-W. and Osher, S. (1988). Efficient implementation of essentially non-oscillatory shock-capturing
  schemes. J. Comput. Phys. 77, 439-471. doi:10.1016/0021-9991(88)90177-5
- Taira, K. and Colonius, T. (2007). The immersed boundary method: a projection approach. J. Comput. Phys. 225,
  2118-2137. doi:10.1016/j.jcp.2007.03.005
"""

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, PyTree, ScalarLike

from cfdlab.core.interfaces import (
    AbstractLinearSolver,
    AbstractModel,
    AbstractObservable,
    AbstractTimeStepper,
    Field,
    Params,
)
from cfdlab.ibm.kernels import AbstractDeltaKernel
from cfdlab.ibm.transfer import LagrangianBody, interpolate, spread
from cfdlab.incompressible.base import AbstractProjectionModel, MACState

__all__ = ["DirectForcingSSPRK3", "ImmersedForce", "assemble_forcing_matrix"]

_STAGES = ((0.0, 1.0, 0.0), (0.75, 0.25, 1.0), (1.0 / 3.0, 2.0 / 3.0, 0.5))  # Shu-Osher (a, b, c)
_STAGE_WEIGHTS = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)  # SSPRK3 quadrature weights of the stage forces
_FACES = ("face0", "face1", "face2")


def _require_projection_model(model: AbstractModel[Any], name: str) -> AbstractProjectionModel[Any]:
    """Return ``model`` if it is an ``AbstractProjectionModel``; raise ValueError otherwise."""
    if not isinstance(model, AbstractProjectionModel):
        raise ValueError(f"{name} requires an AbstractProjectionModel, got {type(model).__name__}")
    return model


def _zero_boundary(u: MACState, periodic: tuple[bool, ...]) -> MACState:
    """Zero the two boundary-face slabs of the normal component on every wall axis."""
    out: list[Float[Array, ...]] = []
    for d, ud in enumerate(u):
        if periodic[d]:
            out.append(ud)
        else:
            out.append(ud.at[(slice(None),) * d + (0,)].set(0.0).at[(slice(None),) * d + (-1,)].set(0.0))
    return tuple(out)


class DirectForcingSSPRK3(AbstractTimeStepper[PyTree, None]):
    r"""Final. SSPRK3 with (multi-)direct immersed-boundary forcing in every stage (Uhlmann 2005; Luo et al. 2007).

    Parameters
    ----------
    body : LagrangianBody
        Markers, weights ``Delta V_k`` and prescribed velocity ``U_b``.
    kernel : AbstractDeltaKernel
        Regularized delta of the transfer operators.
    n_forcing_iterations : int
        Static. Forcing passes per stage, ``>= 1``; ``1`` is single-pass direct forcing (Uhlmann 2005) on the
        projected predictor. Ignored when ``force_solver`` is given.
    force_solver : AbstractLinearSolver or None, optional
        If given (S1 option b, Taira and Colonius 2007), every stage solves ``(J P S) F = (U_b - J P u~)/(b dt)``
        with it instead of the passes, on the flattened ``(cap * ndim)`` marker space with the identity on
        inactive slots (symmetric positive definite: use ``cfdlab.linalg.krylov.CG`` with ``atol > 0``).
    forcing_matrix : Array of shape (cap * ndim, cap * ndim) or None, optional
        Precomputed ``J P S`` from ``assemble_forcing_matrix`` (fixed markers and grid make it constant); the
        solve then uses this matrix instead of applying ``J P S`` matrix-free. Requires ``force_solver``.

    Raises
    ------
    ValueError
        If ``n_forcing_iterations < 1``, ``forcing_matrix`` is given without ``force_solver`` or with a shape
        other than ``(cap * ndim, cap * ndim)``; in ``init``, ``step`` and ``marker_force`` if the model is not an
        ``AbstractProjectionModel``.

    Notes
    -----
    Stage ``i`` with Shu-Osher weights ``(a_i, b_i)``:

    .. math::

        \tilde u = a_i u^n + b_i (x_i + \Delta t E(x_i)), \quad
        F = \frac{U_b - J P \tilde u}{b_i \Delta t}, \quad \tilde u \leftarrow \tilde u + b_i \Delta t\, S F
        \ (\text{repeated}), \quad x_{i+1} = P \tilde u.

    The step force is ``F_1/6 + F_2/6 + 2 F_3/3``. See the module docstring.

    References
    ----------
    - Uhlmann, M. (2005). doi:10.1016/j.jcp.2005.03.017
    - Luo, K., Wang, Z., Fan, J. and Cen, K. (2007). doi:10.1103/PhysRevE.76.066709
    - Shu, C.-W. and Osher, S. (1988). doi:10.1016/0021-9991(88)90177-5

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.ibm.kernels import Peskin4
    >>> from cfdlab.ibm.transfer import circle_body
    >>> from cfdlab.incompressible.mac_model import make_mac
    >>> m = make_mac(shape=(8, 8), upper=(1.0, 1.0))
    >>> body = circle_body((0.5, 0.5), 0.2, 1.0 / 8, 11, jnp.float32)
    >>> st = DirectForcingSSPRK3(body=body, kernel=Peskin4(), n_forcing_iterations=1)
    >>> s = (jnp.zeros((8, 8)), jnp.zeros((8, 8)))
    >>> s1, _ = st.step(m, s, st.init(m, s, 0.0, 0.01, {"nu": 0.1}), 0.0, 0.01, {"nu": 0.1})
    >>> float(abs(s1[0]).max())
    0.0
    """

    order: ClassVar[int] = 1
    body: LagrangianBody
    kernel: AbstractDeltaKernel
    n_forcing_iterations: int = eqx.field(static=True)
    force_solver: AbstractLinearSolver | None = None
    forcing_matrix: Float[Array, "m m"] | None = None

    def __check_init__(self) -> None:
        """Validate the iteration count and the optional forcing matrix."""
        if self.n_forcing_iterations < 1:
            raise ValueError(f"n_forcing_iterations must be >= 1, got {self.n_forcing_iterations}")
        if self.forcing_matrix is not None:
            if self.force_solver is None:
                raise ValueError("forcing_matrix requires force_solver")
            m = self.body.velocity.size
            if self.forcing_matrix.shape != (m, m):
                raise ValueError(f"forcing_matrix must have shape {(m, m)}, got {self.forcing_matrix.shape}")

    def _interp(self, m: AbstractProjectionModel[Any], u: MACState) -> Float[Array, "cap ndim"]:
        """``J u`` of every component on its own face set, shape ``(cap, ndim)``."""
        cols = [
            interpolate(Field(ud[..., None], m.grid, _FACES[d], ("u",)), self.body, self.kernel)
            for d, ud in enumerate(u)
        ]
        return jnp.stack(cols, axis=-1)

    def _spread(self, m: AbstractProjectionModel[Any], f: Float[Array, "cap ndim"]) -> MACState:
        """``S F`` of every component on its own face set, zero on boundary-data faces."""
        out = tuple(spread(f[:, d], self.body, self.kernel, m.grid, _FACES[d]).data[..., 0] for d in range(f.shape[-1]))
        return _zero_boundary(out, m.grid.periodic)

    def _force_passes(
        self, m: AbstractProjectionModel[Any], u: MACState, bdt: Float[Array, ""]
    ) -> tuple[MACState, Float[Array, "cap ndim"]]:
        """Apply the forcing passes (or the option-b solve) to ``u`` and return it with the stage force."""
        active = self.body.markers.active[:, None]
        ub = self.body.velocity.astype(u[0].dtype)
        if self.force_solver is not None:
            f = self._force_solve(m, u, bdt, self.force_solver)
            return tuple(ud + bdt * sd for ud, sd in zip(u, self._spread(m, f), strict=True)), f
        total = jnp.zeros(ub.shape, u[0].dtype)
        for _ in range(self.n_forcing_iterations):
            # J of the projected predictor: the stage ends with P, so forcing J u~ would let P re-open the slip
            f = jnp.where(active, (ub - self._interp(m, m.projection(u).velocity)) / bdt, jnp.zeros_like(ub))
            total = total + f
            u = tuple(ud + bdt * sd for ud, sd in zip(u, self._spread(m, f), strict=True))
        return u, total

    def _jps(self, m: AbstractProjectionModel[Any], f: Float[Array, "cap ndim"]) -> Float[Array, "cap ndim"]:
        """``J P S f`` on active slots, ``f`` on inactive slots (identity there keeps the operator definite)."""
        active = self.body.markers.active[:, None]
        jps = self._interp(m, m.projection(self._spread(m, jnp.where(active, f, 0.0))).velocity)
        return jnp.where(active, jps, f)

    def _force_solve(
        self, m: AbstractProjectionModel[Any], u: MACState, bdt: Float[Array, ""], solver: AbstractLinearSolver
    ) -> Float[Array, "cap ndim"]:
        """Solve ``(J P S) F = (U_b - J P u~)/(b dt)`` (S1 option b) on the flattened marker space."""
        active = self.body.markers.active[:, None]
        ub = self.body.velocity.astype(u[0].dtype)
        shape = ub.shape
        rhs = jnp.where(active, (ub - self._interp(m, m.projection(u).velocity)) / bdt, 0.0).reshape(-1)
        tags = (lx.symmetric_tag, lx.positive_semidefinite_tag)
        if self.forcing_matrix is not None:
            op: lx.AbstractLinearOperator = lx.MatrixLinearOperator(self.forcing_matrix.astype(rhs.dtype), tags)
        else:
            op = lx.FunctionLinearOperator(
                lambda x: self._jps(m, x.reshape(shape)).reshape(-1), jax.ShapeDtypeStruct(rhs.shape, rhs.dtype), tags
            )
        sol = solver.solve(op, rhs)
        return jnp.where(active, jnp.asarray(sol.value).reshape(shape), 0.0)

    def _advance(
        self, m: AbstractProjectionModel[Any], s: PyTree, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, Float[Array, "cap ndim"]]:
        """One forced SSPRK3 step: the new state and the step force per marker."""
        dtype = jnp.result_type(*m.velocity(s))
        dt_a = jnp.asarray(dt).astype(dtype)
        x = s
        force = jnp.zeros(self.body.velocity.shape, dtype)
        for (a, b, c), w in zip(_STAGES, _STAGE_WEIGHTS, strict=True):
            rhs = m.explicit_rhs(x, t + c * dt_a, params)
            pred = jax.tree.map(lambda s0, xi, ri, a=a, b=b: a * s0 + b * (xi + dt_a * ri), s, x, rhs)
            u, f = self._force_passes(m, m.velocity(pred), b * dt_a)
            force = force + w * f
            x = m.with_velocity(pred, m.projection(u).velocity)
        return x, force

    def init(self, model: AbstractModel[PyTree], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None`` (no stepper state).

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
            The stepper keeps no state.

        Raises
        ------
        ValueError
            If ``model`` is not an ``AbstractProjectionModel``.
        """
        _require_projection_model(model, "DirectForcingSSPRK3")
        return None

    def step(
        self, model: AbstractModel[PyTree], s: PyTree, ss: None, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, None]:
        """Advance one forced SSPRK3 step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractProjectionModel
            Model supplying ``explicit_rhs``, the velocity hooks and the projection.
        s : PyTree
            State at ``t`` (solenoidal velocity).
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
        m = _require_projection_model(model, "DirectForcingSSPRK3")
        return self._advance(m, s, t, dt, params)[0], None

    def marker_force(
        self, model: AbstractProjectionModel[Any], s: PyTree, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> Float[Array, "cap ndim"]:
        """Return the step force ``F_k = F_{1,k}/6 + F_{2,k}/6 + 2 F_{3,k}/3`` of the step from ``s`` at ``t``.

        Parameters
        ----------
        model : AbstractProjectionModel
            Model being integrated.
        s : PyTree
            State at ``t``.
        t, dt : ScalarLike
            Current time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        Array of shape ``(cap, ndim)``
            Force density per marker (zero rows for inactive slots), velocity dtype of ``s``; the force on the
            body is ``-sum_k F_k Delta V_k``.

        Raises
        ------
        ValueError
            If ``model`` is not an ``AbstractProjectionModel``.
        """
        m = _require_projection_model(model, "DirectForcingSSPRK3")
        return self._advance(m, s, t, dt, params)[1]


def assemble_forcing_matrix(stepper: DirectForcingSSPRK3, model: AbstractModel[Any]) -> Float[Array, "m m"]:
    """Return the dense ``J P S`` of ``stepper`` on ``model`` (flattened ``(cap * ndim)`` marker space).

    Parameters
    ----------
    stepper : DirectForcingSSPRK3
        Supplies the body and kernel.
    model : AbstractProjectionModel
        Supplies the grid, the boundary-data faces and the projection ``P``.

    Returns
    -------
    Array of shape (cap * ndim, cap * ndim)
        Column ``j`` is ``J P S e_j`` (identity rows and columns on inactive slots), symmetric positive
        semi-definite for equal marker weights. Built by ``cap * ndim`` applications (one projection each), so it
        pays off when many steps reuse it with fixed markers (``forcing_matrix`` of the stepper).

    Raises
    ------
    ValueError
        If the model is not an ``AbstractProjectionModel``.
    """
    m = _require_projection_model(model, "assemble_forcing_matrix")
    shape = stepper.body.velocity.shape
    n = stepper.body.velocity.size
    eye = jnp.eye(n, dtype=stepper.body.velocity.dtype)
    cols = jax.lax.map(lambda e: stepper._jps(m, e.reshape(shape)).reshape(-1), eye)
    return cols.T


class ImmersedForce(AbstractObservable):
    """Final. Force on the immersed body, ``-sum_k F_k Delta V_k``, from the step force of the stepper (DI).

    Parameters
    ----------
    stepper : DirectForcingSSPRK3
        The direct-forcing stepper (body, kernel, iterations).
    dt : float
        Time step of the forcing (the force depends on it through ``(U_b - J P u~)/(b dt)``).
    model : AbstractProjectionModel
        Model whose state the observable receives (``AbstractObservable.__call__`` has no model argument).

    Notes
    -----
    Steady flow: the inner-fluid inertia correction of Uhlmann (2005) is zero at steady state and omitted.
    Drag and lift coefficients follow as ``2 F / (U^2 D)``.

    References
    ----------
    - Uhlmann, M. (2005). doi:10.1016/j.jcp.2005.03.017
    """

    name: ClassVar[str] = "immersed_force"
    units: ClassVar[str] = "1"
    stepper: DirectForcingSSPRK3
    dt: float
    model: AbstractProjectionModel[Any]

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, " ndim"]:
        """Return the total body force of the step from ``s`` at ``t``.

        Parameters
        ----------
        s : PyTree
            Model state.
        t : ScalarLike
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        Array of shape ``(ndim,)``
            ``-sum_k F_k Delta V_k`` in the velocity dtype of ``s``.
        """
        f = self.stepper.marker_force(self.model, s, t, self.dt, params)
        w = self.stepper.body.weights.astype(f.dtype)[:, None]
        return -jnp.sum(w * f, axis=0)

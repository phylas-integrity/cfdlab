"""Implicit-explicit (IMEX) additive Runge-Kutta steppers: ARS(2,2,2) and ARK3(2)4L[2]SA.

Discretization: ``ds/dt = f_E(s, t) + f_I(s, t)`` with ``f_E = explicit_rhs`` advanced by an explicit
tableau ``(A_E, b_E, c)`` and ``f_I = implicit_rhs`` by a diagonally implicit tableau ``(A_I, b_I, c)``
with the same nodes (the tableaus of cfdlab.time.tableaus). Stage ``i`` forms

    base_i = s + dt sum_{j<i} (aE_ij kE_j + aI_ij kI_j),

and, if ``aI_ii != 0``, solves ``z_i - base_i - aI_ii dt f_I(z_i, t + c_i dt) = 0`` through
cfdlab.time._dirk.solve_stage (``part = "implicit"``, injected ``AbstractNonlinearSolver``, initial
guess ``base_i``) with the stage derivative ``kI_i = (z_i - base_i)/(aI_ii dt)`` from the stage
relation, never a re-evaluation of the stiff ``f_I`` (design section 11, finding 3: re-evaluating
``(sin x - y)/eps`` in the derivatives and the weighted sum put ARS(2,2,2) 4.7e6 eps off the
equilibrium manifold at eps = 1e-12; with the stage relation the deviation is 1.53 eps). If
``aI_ii = 0`` the stage is explicit, ``z_i = base_i`` and ``kI_i = f_I(z_i, t + c_i dt)``. Then
``kE_i = f_E(z_i, t + c_i dt)``. The update is ``s + dt sum_i (bE_i kE_i + bI_i kI_i)``, except for a
globally stiffly accurate pair (both last rows of ``A`` equal to ``b``, as in ARS(2,2,2)), which
returns the last stage ``z_s``: identical in exact arithmetic, without the round-off of the weighted
sum. Stage derivatives that no later stage or the update uses are not evaluated, and coefficients that
are exactly zero in the (static) tableaus are skipped.

Design order: 2 (IMEXARS222, Ascher, Ruuth and Spiteri 1997, section 2.6, ``g = 1 - 1/sqrt(2)``,
``d = 1 - 1/(2g)``) and 3 (IMEXARK3, Kennedy and Carpenter 2003, ARK3(2)4L[2]SA, the printed rational
coefficients with implicit ``a31 = 2746238789719/10658868560708``). Both need the stage solves
converged (exact for ``OneStepNewton`` on stages affine in the unknowns they change).

AD modes: forward (jvp) and reverse (``vjp_unrolled``, ``vjp_checkpointed`` through
cfdlab.time.integrate), each stage solve differentiated by the injected solver (optimistix
``ImplicitAdjoint`` for ``NewtonSolver``, the linear solve for ``OneStepNewton``).

Invariants (claimed): the implicit parts are A- and L-stable (gated by P02-C02); IMEXARS222 is globally
stiffly accurate and asymptotic preserving: on ``x' = -y``, ``y' = x + (sin x - y)/eps`` it stays within
``eps (pi/2 + 1/2)`` of ``y = sin x`` uniformly in ``eps`` (gated by P02-C04). Coefficients are weakly
typed Python floats, so float32 states stay float32; ``t`` and ``dt`` are ``ScalarLike`` and may be
traced. No stepper state (``SState = None``).

Limitations: fixed tableau, no embedded error estimate or step-size control. IMEXARK3 is NOT globally
stiffly accurate (its explicit last row differs from ``b_E``) and is not claimed asymptotic
preserving: measured on the relaxation model above it leaves the manifold by an ``eps``-independent
6.9e-5 at ``N = 64`` steps of ``T = 1`` (6.9e3 eps at eps = 1e-8, 6.9e7 eps at eps = 1e-12; design
section 11, finding 4). There is deliberately no FSAL reuse of ``kI_4`` as the next ``kI_1``: measured,
it reduces the eps -> 0 limit order of ARK3 to 2. On stiff stages ``NewtonSolver`` cannot meet its
Cauchy test (design section 5.1); use ``OneStepNewton`` there. States are arrays or PyTrees of arrays
whose every leaf is a state variable.

References
----------
- Ascher, U. M., Ruuth, S. J. and Spiteri, R. J., 1997, Implicit-explicit Runge-Kutta methods for
  time-dependent partial differential equations, Appl. Numer. Math. 25, 151-167,
  doi:10.1016/S0168-9274(97)00056-1 (ARS(2,2,2), section 2.6).
- Kennedy, C. A. and Carpenter, M. H., 2003, Additive Runge-Kutta schemes for
  convection-diffusion-reaction equations, Appl. Numer. Math. 44, 139-181,
  doi:10.1016/S0168-9274(02)00138-1 (ARK3(2)4L[2]SA, Appendix C).
- Pareschi, L. and Russo, G., 2005, Implicit-explicit Runge-Kutta schemes and applications to
  hyperbolic systems with relaxation, J. Sci. Comput. 25, 129-155, doi:10.1007/s10915-004-4636-4
  (global stiff accuracy and asymptotic preservation).
"""

from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias

from jaxtyping import ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractNonlinearSolver, AbstractTimeStepper, Params
from cfdlab.time._dirk import solve_stage
from cfdlab.time._pytree import lincomb
from cfdlab.time.tableaus import ARK3_EXPLICIT, ARK3_IMPLICIT, ARS222_EXPLICIT, ARS222_IMPLICIT, ButcherTableau

if TYPE_CHECKING:
    # jaxtyping.PyTree is deliberately opaque to static checkers (same pattern as core.interfaces).
    PyTree: TypeAlias = Any
else:
    from jaxtyping import PyTree

__all__ = ["IMEXARK3", "IMEXARS222"]


def _imex_step(
    tab_e: ButcherTableau,
    tab_i: ButcherTableau,
    solver: AbstractNonlinearSolver,
    model: AbstractModel[Any],
    s: PyTree,
    t: ScalarLike,
    dt: ScalarLike,
    params: Params,
) -> PyTree:
    """Return one additive Runge-Kutta step of the pair ``(tab_e, tab_i)`` (module docstring).

    A pair whose last rows of ``a`` both equal ``b`` returns the last stage ``z_s``; otherwise the step is
    ``s + dt sum_i (bE_i kE_i + bI_i kI_i)``. Stage derivatives that nothing uses are not evaluated.
    """
    n = len(tab_e.c)
    stiffly_accurate = tab_e.a[-1] == tab_e.b and tab_i.a[-1] == tab_i.b

    def used(a: tuple[tuple[float, ...], ...], b: tuple[float, ...], i: int) -> bool:
        later = any(a[j][i] != 0.0 for j in range(i + 1, n))
        return later or (not stiffly_accurate and b[i] != 0.0)

    k_e: list[PyTree] = []
    k_i: list[PyTree] = []
    z: PyTree = s
    for i, c_i in enumerate(tab_e.c):
        coeffs: list[ScalarLike] = [1.0]
        trees: list[PyTree] = [s]
        for j in range(i):
            for a_ij, k in ((tab_e.a[i][j], k_e[j]), (tab_i.a[i][j], k_i[j])):
                if a_ij != 0.0:
                    coeffs.append(a_ij * dt)
                    trees.append(k)
        base = s if len(trees) == 1 else lincomb(tuple(coeffs), tuple(trees))
        t_i = t if c_i == 0.0 else t + c_i * dt
        a_ii = tab_i.a[i][i]
        if a_ii == 0.0:
            z = base
            ki = model.implicit_rhs(z, t_i, params) if used(tab_i.a, tab_i.b, i) else None
        else:
            z, ki = solve_stage(solver, model, base, t_i, a_ii * dt, params, "implicit")
        ke = model.explicit_rhs(z, t_i, params) if used(tab_e.a, tab_e.b, i) else None
        k_e.append(ke)
        k_i.append(ki)
    if stiffly_accurate:
        return z
    coeffs = [1.0]
    trees = [s]
    for i in range(n):
        for b_i, k in ((tab_e.b[i], k_e[i]), (tab_i.b[i], k_i[i])):
            if b_i != 0.0:
                coeffs.append(b_i * dt)
                trees.append(k)
    return lincomb(tuple(coeffs), tuple(trees))


class IMEXARS222(AbstractTimeStepper[PyTree, None]):
    """Final. Ascher-Ruuth-Spiteri ARS(2,2,2) IMEX Runge-Kutta, order 2, globally stiffly accurate.

    Parameters
    ----------
    solver : AbstractNonlinearSolver
        Injected solver of the implicit stage equations ``z_i - base_i - g dt implicit_rhs(z_i, t + c_i dt) = 0``.

    Notes
    -----
    ``g = 1 - 1/sqrt(2)``, ``d = 1 - 1/(2g)``, ``c = (0, g, 1)``. Explicit tableau ``a21 = g``,
    ``a31 = d``, ``a32 = 1 - d``, ``b_E = (d, 1 - d, 0)``; implicit tableau ``a22 = g``, ``a32 = 1 - g``,
    ``a33 = g``, ``b_I = (0, 1 - g, g)``. Both last rows equal ``b``, so the step returns ``z_3``. With
    ``explicit_rhs = 0`` the method is Alexander's SDIRK2 (stability function
    ``(1 + (1 - 2g) z)/(1 - g z)^2``, A- and L-stable); with ``implicit_rhs = 0`` it is a two-stage explicit
    RK with ``R(z) = 1 + z + z^2/2``. Asymptotic preserving on relaxation systems whose implicit stage
    relaxes to an equilibrium manifold (design section 10, P02-C04). No ``ValueError`` rule applies
    (design section 2.2).

    References
    ----------
    - Ascher, U. M., Ruuth, S. J. and Spiteri, R. J., 1997, Appl. Numer. Math. 25, 151-167,
      doi:10.1016/S0168-9274(97)00056-1 (section 2.6).
    - Pareschi, L. and Russo, G., 2005, J. Sci. Comput. 25, 129-155, doi:10.1007/s10915-004-4636-4.
    """

    order: ClassVar[int] = 2
    solver: AbstractNonlinearSolver

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: this one-step method keeps no stepper state.

        Parameters
        ----------
        model : AbstractModel
            Model being integrated.
        s : PyTree
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        None
            No stepper state.
        """
        return None

    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: None, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, None]:
        """Advance one ARS(2,2,2) step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            Model being integrated (``explicit_rhs`` explicit, ``implicit_rhs`` implicit).
        s : PyTree
            State at ``t``.
        ss : None
            Stepper state (unused).
        t, dt : ScalarLike
            Current time and time step (may be traced).
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, None)
            State at ``t + dt`` (the last stage ``z_3``) and the (empty) stepper state.
        """
        return _imex_step(ARS222_EXPLICIT, ARS222_IMPLICIT, self.solver, model, s, t, dt, params), None


class IMEXARK3(AbstractTimeStepper[PyTree, None]):
    """Final. Kennedy-Carpenter ARK3(2)4L[2]SA additive Runge-Kutta, order 3 (not asymptotic preserving).

    Parameters
    ----------
    solver : AbstractNonlinearSolver
        Injected solver of the implicit (ESDIRK) stage equations
        ``z_i - base_i - gamma dt implicit_rhs(z_i, t + c_i dt) = 0``, ``i = 2, 3, 4``.

    Notes
    -----
    Four stages, ``gamma = 1767732205903/4055673282236``, ``c = (0, 2 gamma, 3/5, 1)``, shared weights
    ``b_E = b_I = b``; the ESDIRK part is stiffly accurate (L-stable) but the explicit last row differs
    from ``b``, so the update is the weighted sum ``s + dt sum_i b_i (kE_i + kI_i)``. Coefficients are the
    printed rationals of Kennedy and Carpenter (2003, Appendix C). Not globally stiffly accurate, so not
    asymptotic preserving: measured manifold deviation 6.9e-5 at ``N = 64`` on the relaxation model,
    independent of ``eps`` (module docstring). No FSAL reuse of ``kI_4`` (measured: it lowers the
    ``eps -> 0`` limit order to 2). No ``ValueError`` rule applies (design section 2.2).

    References
    ----------
    - Kennedy, C. A. and Carpenter, M. H., 2003, Appl. Numer. Math. 44, 139-181,
      doi:10.1016/S0168-9274(02)00138-1 (Appendix C).
    """

    order: ClassVar[int] = 3
    solver: AbstractNonlinearSolver

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: this one-step method keeps no stepper state.

        Parameters
        ----------
        model : AbstractModel
            Model being integrated.
        s : PyTree
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        None
            No stepper state (no FSAL cache).
        """
        return None

    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: None, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, None]:
        """Advance one ARK3(2)4L[2]SA step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            Model being integrated (``explicit_rhs`` explicit, ``implicit_rhs`` implicit).
        s : PyTree
            State at ``t``.
        ss : None
            Stepper state (unused).
        t, dt : ScalarLike
            Current time and time step (may be traced).
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, None)
            State at ``t + dt`` and the (empty) stepper state.
        """
        return _imex_step(ARK3_EXPLICIT, ARK3_IMPLICIT, self.solver, model, s, t, dt, params), None

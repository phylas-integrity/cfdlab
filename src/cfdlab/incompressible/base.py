"""Abstract parts shared by the marker-and-cell (MAC) incompressible models.

Discretization: none of its own. ``AbstractProjectionModel`` declares the hooks a fractional-step
stepper needs from a MAC model whose velocity is projected by ``P = I - G A^{-1} D``
(``cfdlab.incompressible.projection``): the unprojected explicit part ``-C(u) + f_explicit``, the
homogeneous implicit linear part ``nu L_0 u + f_linear`` and the affine lift of the boundary data.
A final model's ``explicit_rhs`` is ``P(explicit_part + implicit_linear + implicit_affine)`` with zero
tendency on boundary data faces (Orlanski tendency on convective outflow faces), and its
``implicit_rhs`` is zero (docs/design/phase-05.md section 4.1). ``AbstractForcing`` is a body force
``f(u, t)`` on face velocities split as ``f = linear_part(u) + affine_part(t)``.

Design order: not applicable (interfaces and a constant force).

AD modes: ``ConstantBodyForce`` is constant in ``u`` and linear in ``params["force"]``; forward and
reverse mode are exact.

Invariants: abstract/final rule; the abstract classes have no concrete methods.

Limitations: ``ConstantBodyForce`` has no grid, so it fills every face of the given velocity with
the force; the boundary data faces of wall axes are zeroed by the final model (section 2.2).
``affine_part`` therefore returns 0-d arrays per component, which broadcast against face arrays.

References
----------
- Harlow, F. H. and Welch, J. E. (1965). doi:10.1063/1.1761178
- Chorin, A. J. (1968). doi:10.1090/S0025-5718-1968-0242392-2
"""

import abc

import equinox as eqx
import jax.numpy as jnp
from equinox import AbstractVar
from jaxtyping import ScalarLike

from cfdlab.core.interfaces import AbstractModel, Params, State
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.projection import MACProjection, MACState

__all__ = ["AbstractForcing", "AbstractProjectionModel", "ConstantBodyForce", "MACState"]

# MACState is the dimension-generic alias of cfdlab.incompressible.projection (one alias per package).


class AbstractForcing(eqx.Module):
    """A body-force term ``f(u, t)`` on face velocities; linear ones may be treated implicitly.

    ``implicit`` (static field): ``True`` when the term is linear in ``u`` and goes to the implicit
    hooks (``implicit_linear`` and ``implicit_affine``) of the model.
    """

    implicit: AbstractVar[bool]

    @abc.abstractmethod
    def __call__(self, u: MACState, t: ScalarLike, params: Params) -> MACState:
        """Return the force ``f(u, t)``.

        Parameters
        ----------
        u : tuple of arrays
            MAC velocity.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of arrays
            Force per velocity component.
        """

    @abc.abstractmethod
    def linear_part(self, u: MACState, params: Params) -> MACState:
        """Return the homogeneous linear part of the force (zeros if none).

        Parameters
        ----------
        u : tuple of arrays
            MAC velocity.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of arrays
            Linear part, same structure as ``u``.
        """

    @abc.abstractmethod
    def affine_part(self, t: ScalarLike, params: Params) -> MACState:
        """Return ``f(0, t)``, the part of the force independent of ``u``.

        Parameters
        ----------
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of arrays
            Affine part per velocity component.
        """


class AbstractProjectionModel(AbstractModel[State]):
    """A MAC model whose velocity is projected; the hooks fractional-step steppers need.

    ``grid`` is the ``StaggeredGrid`` of the velocity and ``projection`` the injected
    ``MACProjection`` (both abstract attributes implemented as fields by the final model).
    """

    grid: AbstractVar[StaggeredGrid]
    projection: AbstractVar[MACProjection]

    @abc.abstractmethod
    def velocity(self, s: State) -> MACState:
        """Return the MAC velocity part of a state.

        Parameters
        ----------
        s : State
            Model state.

        Returns
        -------
        tuple of arrays
            Face velocity components.
        """

    @abc.abstractmethod
    def with_velocity(self, s: State, u: MACState) -> State:
        """Return ``s`` with its velocity replaced by ``u``.

        Parameters
        ----------
        s : State
            Model state.
        u : tuple of arrays
            New face velocity.

        Returns
        -------
        State
            Updated state.
        """

    @abc.abstractmethod
    def explicit_part(self, s: State, t: ScalarLike, params: Params) -> State:
        """Return the unprojected explicit tendency ``-C(u)`` plus explicit forcing (and scalar advection).

        Parameters
        ----------
        s : State
            Model state.
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        State
            Tendency with the structure of ``s``.
        """

    @abc.abstractmethod
    def implicit_linear(self, s: State, params: Params) -> State:
        """Return ``nu L_0 u`` plus implicit linear forcing (and scalar diffusion), homogeneous boundary data.

        Parameters
        ----------
        s : State
            Model state.
        params : PyTree
            Physical parameters.

        Returns
        -------
        State
            Linear tendency with the structure of ``s``.
        """

    @abc.abstractmethod
    def implicit_affine(self, t: ScalarLike, params: Params) -> State:
        """Return the boundary-data lift of the viscous operator plus implicit affine forcing.

        Parameters
        ----------
        t : Scalar
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        State
            Affine tendency with the structure of a state.
        """

    @abc.abstractmethod
    def implicit_is_symmetric(self) -> bool:
        """Return True iff ``implicit_linear`` is symmetric in ``<., .>_W`` (order-2 closure, no outflow).

        Returns
        -------
        bool
            Whether a symmetric Krylov solver (CG) applies to the implicit solve.
        """


class ConstantBodyForce(AbstractForcing):
    """Final. Constant body force ``f = params["force"]``, one scalar per velocity component.

    Notes
    -----
    ``__call__`` returns ``force[d]`` on every face of component ``d`` (the final model zeroes the
    tendency on boundary data faces), ``linear_part`` returns zeros and ``affine_part`` the force
    as 0-d arrays that broadcast against face arrays. ``implicit`` is ``False``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> f = ConstantBodyForce()
    >>> [float(a[0, 0]) for a in f((jnp.zeros((2, 2)), jnp.zeros((2, 3))), 0.0, {"force": (1.0, -2.0)})]
    [1.0, -2.0]
    """

    implicit: bool = eqx.field(static=True, init=False, default=False)

    def __call__(self, u: MACState, t: ScalarLike, params: Params) -> MACState:
        """Return ``params["force"][d]`` on every face of component ``d``.

        Parameters
        ----------
        u : tuple of arrays
            MAC velocity (shapes and dtype only).
        t : Scalar
            Time (unused).
        params : PyTree
            Must contain ``"force"``, a tuple of scalars of length ``len(u)``.

        Returns
        -------
        tuple of arrays
            Constant arrays shaped like ``u``.

        Raises
        ------
        ValueError
            If ``params["force"]`` does not have one entry per velocity component.
        """
        f0, f1 = _force(params, len(u))
        return (jnp.full_like(u[0], f0), jnp.full_like(u[1], f1))

    def linear_part(self, u: MACState, params: Params) -> MACState:
        """Return zeros shaped like ``u`` (the force has no linear part).

        Parameters
        ----------
        u : tuple of arrays
            MAC velocity.
        params : PyTree
            Physical parameters (unused).

        Returns
        -------
        tuple of arrays
            Zeros shaped like ``u``.
        """
        return (jnp.zeros_like(u[0]), jnp.zeros_like(u[1]))

    def affine_part(self, t: ScalarLike, params: Params) -> MACState:
        """Return the force ``f(0, t) = params["force"]`` as 0-d arrays.

        Parameters
        ----------
        t : Scalar
            Time (unused).
        params : PyTree
            Must contain ``"force"``, a tuple of two scalars.

        Returns
        -------
        tuple of arrays
            One 0-d array per component, broadcasting against face arrays.

        Raises
        ------
        ValueError
            If ``params["force"]`` does not have two entries.
        """
        f0, f1 = _force(params, 2)
        return (jnp.asarray(f0), jnp.asarray(f1))


def _force(params: Params, n: int) -> tuple[ScalarLike, ...]:
    """Return ``params["force"]`` as a tuple of ``n`` scalars."""
    force = tuple(params["force"])
    if len(force) != n:
        raise ValueError(f'params["force"] must have {n} entries (one per velocity component), got {len(force)}')
    return force

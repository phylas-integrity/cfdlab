"""Abstract pointwise interface of the RANS eddy-viscosity closures.

Discretization: none of its own. ``AbstractRANSClosure`` declares the pointwise terms of a transport-equation
eddy-viscosity closure with turbulence variables ``q`` (``names``, e.g. ``("k", "epsilon")``): the eddy
viscosity ``nu_t``, the source ``P - D`` (production minus destruction), the effective diffusivities
``nu + nu_t / sigma``, the gradient cross terms (``c_b2 |grad nu~|^2 / sigma`` for Spalart-Allmaras, the
cross diffusion ``CD_kw`` for k-omega closures) and the homogeneous rates (``d = inf``, ``grad u = 0``).
Closures are not models (docs/design/phase-10.md section 1, decision 1): final ``AbstractModel`` subclasses
compose a closure with a geometry (homogeneous decay, 1D channel) and own the spatial discretization.

Design order: not applicable (interface only).

AD modes: not applicable here; final closures are pointwise and differentiable in ``q`` and in the coefficient
PyTree ``c`` away from the model-defining ``min`` / ``max`` ties listed in section 6 of the contract.

Invariants: abstract/final rule; the abstract class has no concrete methods.

Limitations: pointwise only; the arrays ``q``, ``grad_u_sq``, ``d`` share the trailing point shape ``*pts``
and the leading axis of ``q`` indexes ``names``.

References
----------
- Launder, B. E. and Spalding, D. B. (1974). The numerical computation of turbulent flows.
  doi:10.1016/0045-7825(74)90029-2
- Spalart, P. R. and Allmaras, S. R. (1992). A one-equation turbulence model for aerodynamic flows.
  doi:10.2514/6.1992-439
- Menter, F. R. (1994). Two-equation eddy-viscosity turbulence models for engineering applications.
  doi:10.2514/3.12149
- Wilcox, D. C. (2008). Formulation of the k-w turbulence model revisited. doi:10.2514/1.36541
"""

import abc
from typing import TYPE_CHECKING

import equinox as eqx
from jaxtyping import Array, Float

# No `from __future__ import annotations`: Equinox reads AbstractClassVar from evaluated annotations
# (contract section 2.1).
if TYPE_CHECKING:
    from typing import ClassVar as AbstractClassVar
else:
    from equinox import AbstractClassVar

__all__ = ["AbstractRANSClosure"]


class AbstractRANSClosure(eqx.Module):
    """Pointwise terms of a transport-equation eddy-viscosity closure (abstract; not an ``AbstractModel``).

    ``names`` (class variable): the turbulence variables in the order of the leading axis of ``q``, for
    example ``("k", "epsilon")``, ``("k", "omega")`` or ``("nu_tilde",)``.

    Notes
    -----
    A closure advances ``q`` by ``dq/dt = div(Gamma grad q) + sources + cross_terms`` with
    ``Gamma = diffusivities``; in homogeneous flow (``d = inf``, no mean gradient) this reduces to
    ``dq/dt = homogeneous_rates(q, c)``. ``grad_u_sq`` is ``(dU/dy)^2`` in the channel and 0 in decay; the
    shear rate ``S = sqrt(grad_u_sq)`` is evaluated only by closures whose formula needs ``|S|``.
    """

    names: AbstractClassVar[tuple[str, ...]]

    @abc.abstractmethod
    def default_coefficients(self) -> eqx.Module:
        """Return the published coefficient set as a PyTree of scalar float arrays.

        Returns
        -------
        eqx.Module
            One scalar field per closure constant, named as in the source.
        """

    @abc.abstractmethod
    def eddy_viscosity(
        self,
        q: Float[Array, " nvar *pts"],
        grad_u_sq: Float[Array, "*pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, "*pts"]:
        """Return the eddy viscosity ``nu_t``.

        Parameters
        ----------
        q : Array
            Turbulence variables, leading axis ordered as ``names``.
        grad_u_sq : Array
            Squared mean velocity gradient ``(dU/dy)^2``.
        d : Array
            Wall distance.
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            Coefficient set.

        Returns
        -------
        Array
            ``nu_t`` per point.
        """

    @abc.abstractmethod
    def sources(
        self,
        q: Float[Array, " nvar *pts"],
        grad_u_sq: Float[Array, "*pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return production minus destruction per turbulence variable.

        Parameters
        ----------
        q : Array
            Turbulence variables.
        grad_u_sq : Array
            Squared mean velocity gradient.
        d : Array
            Wall distance.
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            Coefficient set.

        Returns
        -------
        Array
            ``P - D`` per variable and point.
        """

    @abc.abstractmethod
    def diffusivities(
        self,
        q: Float[Array, " nvar *pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return the effective diffusivity ``nu + nu_t / sigma`` per turbulence variable.

        Parameters
        ----------
        q : Array
            Turbulence variables.
        d : Array
            Wall distance.
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            Coefficient set.

        Returns
        -------
        Array
            Diffusivity per variable and point.
        """

    @abc.abstractmethod
    def cross_terms(
        self,
        q: Float[Array, " nvar *pts"],
        dq: Float[Array, " nvar *pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return the gradient cross terms (``c_b2 |grad nu~|^2 / sigma``, ``CD_kw``).

        Parameters
        ----------
        q : Array
            Turbulence variables.
        dq : Array
            Wall-normal derivative of each turbulence variable.
        d : Array
            Wall distance.
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            Coefficient set.

        Returns
        -------
        Array
            Cross term per variable and point (zeros for closures without one).
        """

    @abc.abstractmethod
    def homogeneous_rates(self, q: Float[Array, " nvar"], c: eqx.Module) -> Float[Array, " nvar"]:
        """Return ``dq/dt`` in homogeneous isotropic decay (``d = inf``, ``grad u = 0``).

        Parameters
        ----------
        q : Array
            Turbulence variables at one point.
        c : eqx.Module
            Coefficient set.

        Returns
        -------
        Array
            Rate of each variable, for example ``(-eps, -C_e2 eps^2 / k)`` for k-epsilon.
        """

"""Abstract partitions and records of partitioned fluid-structure coupling (Phase 7F).

Discretization: none of its own. A strongly coupled Dirichlet-Neumann step solves the interface
fixed point ``x = F(x)``, ``F(x) = S(L(x))``: the fluid partition (``AbstractFluidPartition``) is
the Dirichlet problem that moves the interface from ``x^n`` to the iterate ``x`` over the step and
returns the midpoint load ``L^{n+1/2}`` on the structure; the structure partition
(``AbstractStructurePartition``) is the Neumann problem that takes that load and returns the new
structure state, whose interface displacement is ``S(L)``. ``FSIState`` is the coupled state and
``CouplingSolution`` the result of one interface solve (docs/design/phase-7F.md section 3.1).

Conventions: ``I = Float[Array, " n_if"]`` (here ``InterfaceVector``) is the flattened interface
displacement and ``Load`` the interface load in the same layout. The load is the force the fluid
exerts on the structure (pressure times the outward normal of the fluid domain); the fluid
receives ``-L``. Work rates use ``v^{n+1/2} = (x^{n+1} - x^n) / dt``.

Design order: not applicable (interfaces and records).

AD modes: the records are pytrees of arrays, transparent to forward and reverse mode; the modes of
a coupled step are declared by the final partitions and the coupling solver.

Invariants: abstract/final rule; the abstract classes have no concrete methods and the records are
final.

Limitations: the partitions are not checked for consistency with each other (interface size,
layout); a mismatch surfaces as a shape error of the coupling iterate.

References
----------
- Causin, P., Gerbeau, J.-F. and Nobile, F. (2005). Added-mass effect in the design of partitioned
  algorithms for fluid-structure problems. doi:10.1016/j.cma.2004.12.005
"""

import abc
from typing import TypeAlias

import equinox as eqx
from jaxtyping import Array, Bool, Float, Int, Scalar, ScalarLike

from cfdlab.core.interfaces import Params, PyTree

__all__ = [
    "AbstractFluidPartition",
    "AbstractStructurePartition",
    "CouplingSolution",
    "FSIState",
    "InterfaceVector",
    "Load",
]

InterfaceVector: TypeAlias = Float[Array, " n_if"]
Load: TypeAlias = Float[Array, " n_if"]


class FSIState(eqx.Module):
    """Final. The coupled state of a partitioned step.

    Parameters
    ----------
    fluid : PyTree
        Fluid partition state.
    structure : PyTree
        Structure partition state.
    """

    fluid: PyTree
    structure: PyTree


class CouplingSolution(eqx.Module):
    """Final. Result of one interface fixed-point solve ``x = F(x)``.

    Parameters
    ----------
    x : Array of shape (n_if,)
        Converged interface displacement at ``t^{n+1}``.
    n_iter : Array of shape ()
        Coupling iterations taken.
    residual_norm : Array of shape ()
        ``||F(x) - x||_2`` at exit.
    converged : Array of shape ()
        Whether the coupling tolerance was met.
    """

    x: InterfaceVector
    n_iter: Int[Array, ""]
    residual_norm: Float[Array, ""]
    converged: Bool[Array, ""]


class AbstractFluidPartition(eqx.Module):
    """The fluid side of a Dirichlet-Neumann step: interface motion in, interface load out."""

    @abc.abstractmethod
    def solve(
        self, fs: PyTree, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, Load]:
        """Solve the fluid Dirichlet problem with the interface moving from ``x0`` to ``x1``.

        Parameters
        ----------
        fs : PyTree
            Fluid state at ``t^n``.
        x0 : Array of shape (n_if,)
            Interface displacement at ``t^n``.
        x1 : Array of shape (n_if,)
            Interface displacement at ``t^{n+1}`` (the coupling iterate).
        dt : Scalar
            Time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, Array of shape (n_if,))
            Fluid state at ``t^{n+1}`` and the midpoint load ``L^{n+1/2}`` on the structure.
        """

    @abc.abstractmethod
    def interface_work(
        self, fs: PyTree, fs1: PyTree, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike, params: Params
    ) -> Scalar:
        """Return the work done by the fluid on the interface over the step, from fluid quantities only.

        Parameters
        ----------
        fs : PyTree
            Fluid state at ``t^n``.
        fs1 : PyTree
            Fluid state at ``t^{n+1}``.
        x0 : Array of shape (n_if,)
            Interface displacement at ``t^n``.
        x1 : Array of shape (n_if,)
            Interface displacement at ``t^{n+1}``.
        dt : Scalar
            Time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        Scalar
            Work ``W = dt <L^{n+1/2}, v^{n+1/2}>`` with ``v^{n+1/2} = (x1 - x0) / dt``, evaluated from
            the fluid side.
        """

    @abc.abstractmethod
    def ops_per_solve(self) -> int:
        """Return the operation count of one ``solve``, the ``n_ops`` of round-off bounds.

        Returns
        -------
        int
            Approximate floating-point operations per fluid solve.
        """


class AbstractStructurePartition(eqx.Module):
    """The structure side of a Dirichlet-Neumann step: interface load in, interface displacement out."""

    @abc.abstractmethod
    def solve(self, ss: PyTree, load: Load, dt: ScalarLike, params: Params) -> PyTree:
        """Solve the structure Neumann problem under the midpoint interface load.

        Parameters
        ----------
        ss : PyTree
            Structure state at ``t^n``.
        load : Array of shape (n_if,)
            Midpoint load ``L^{n+1/2}`` the fluid exerts on the structure.
        dt : Scalar
            Time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        PyTree
            Structure state at ``t^{n+1}``.
        """

    @abc.abstractmethod
    def interface_displacement(self, ss: PyTree) -> InterfaceVector:
        """Return the interface displacement of a structure state.

        Parameters
        ----------
        ss : PyTree
            Structure state.

        Returns
        -------
        Array of shape (n_if,)
            Flattened interface displacement ``x``.
        """

    @abc.abstractmethod
    def predict(self, ss: PyTree, dt: ScalarLike) -> InterfaceVector:
        """Return the first coupling iterate ``x^n + dt v^n``.

        Parameters
        ----------
        ss : PyTree
            Structure state at ``t^n``.
        dt : Scalar
            Time step.

        Returns
        -------
        Array of shape (n_if,)
            Predicted interface displacement at ``t^{n+1}``.
        """

    @abc.abstractmethod
    def energy(self, ss: PyTree, params: Params) -> Scalar:
        """Return the structure energy (kinetic plus elastic, plus spring where present).

        Parameters
        ----------
        ss : PyTree
            Structure state.
        params : PyTree
            Physical parameters.

        Returns
        -------
        Scalar
            Total structure energy ``E_s``.
        """

    @abc.abstractmethod
    def ops_per_solve(self) -> int:
        """Return the operation count of one ``solve``, the ``n_ops`` of round-off bounds.

        Returns
        -------
        int
            Approximate floating-point operations per structure solve.
        """

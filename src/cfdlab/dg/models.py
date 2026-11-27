"""Registered nodal DG models: one final class per registry row (contract docs/design/phase-07.md section 3.16).

Discretization
    Each model delegates to an injected strong-form operator: ``DGOperator1D`` (periodic ``DGMesh1D``, nodal state
    of shape ``(K, p + 1, ncomp)`` on the GLL nodes, Hesthaven and Warburton 2008, eq. 3.5) or
    ``DGAdvectionOperator2D`` (periodic ``DGTriangleMesh``, state ``(K, np, 1)``, eq. 6.4). The final classes fix
    the registry ``metadata`` and the row's law and flux, which ``__check_init__`` enforces. The limited rows
    apply ``TVBLimiter`` through ``AbstractLimitedModel.limit`` inside ``LimitedSSPRK3`` (Cockburn and Shu 1989).
Design order
    ``space_order``: ``p + 1`` for the upwind rows (4 at p = 3, 3 at p = 2), 3 for the central p = 3 row (central
    DG converges at ``p`` for odd ``p``) and ``p + 1 = 3`` for the limited p = 2 rows on smooth data (the limiter is
    inactive there); ``time_order = 3`` (SSPRK3, Shu and Osher 1988).
AD modes
    Advection rows: ``jvp``, ``vjp_unrolled``, ``vjp_checkpointed`` (pure ``jnp``). Limited rows: ``jvp`` only (the
    TVB minmod and the Rusanov / HLLC wave-speed ``max`` / ``min`` are piecewise linear, Phase 03 decision (v)).
Invariants
    Every row claims ``conservation`` (``conserved_totals = operator.totals``, elementwise conservation of the
    strong form); ``DGAdvectionUpwind1D`` and ``DGAdvectionUpwind2D`` claim ``entropy``: ``total_entropy`` is the
    discrete energy ``(1/2) sum_K J_K u_K^T M u_K``, which the upwind flux dissipates (structural ``EntropyModel``
    protocol; this module does not import ``cfdlab.testing``).
Limitations
    Periodic uniform meshes; 2D is scalar linear advection with the upwind flux only (``# PHASE2:`` 2D Euler DG);
    ``implicit_rhs`` is zero; ``max_stable_dt`` is a CFL-1 guide, not a guarantee for a given stepper.
    ``metadata`` is a class variable, so a row is a class.

References
----------
- J. S. Hesthaven, T. Warburton, Nodal Discontinuous Galerkin Methods, Springer, 2008,
  doi:10.1007/978-0-387-72067-8.
- B. Cockburn, C.-W. Shu, TVB Runge-Kutta local projection discontinuous Galerkin finite element method for
  conservation laws II: general framework, Math. Comp. 52 (1989) 411-435, doi:10.1090/S0025-5718-1989-0983311-4.
- B. Cockburn, C.-W. Shu, The Runge-Kutta discontinuous Galerkin method for conservation laws V: multidimensional
  systems, J. Comput. Phys. 141 (1998) 199-224, doi:10.1006/jcph.1998.5892.
- B. Cockburn, C.-W. Shu, Runge-Kutta discontinuous Galerkin methods for convection-dominated problems,
  J. Sci. Comput. 16 (2001) 173-261, doi:10.1023/A:1012873910884.
- C.-W. Shu, S. Osher, Efficient implementation of essentially non-oscillatory shock-capturing schemes,
  J. Comput. Phys. 77 (1988) 439-471, doi:10.1016/0021-9991(88)90177-5.
"""

import math
from typing import TYPE_CHECKING, ClassVar

import jax.numpy as jnp
from equinox import AbstractVar
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, ADMode, Params, SolverMetadata
from cfdlab.dg.fluxes import CentralFlux
from cfdlab.dg.limiters import TVBLimiter
from cfdlab.dg.operators import DGAdvectionOperator2D, DGOperator1D
from cfdlab.dg.stepping import AbstractLimitedModel
from cfdlab.fv.laws import AbstractConservationLaw, Burgers, Euler1D, LinearAdvection
from cfdlab.fv.riemann.fluxes import HLLC, AbstractNumericalFlux, Rusanov

# No `from __future__ import annotations`: Equinox reads AbstractVar / AbstractClassVar from evaluated
# annotations (contract section 2.1).
if TYPE_CHECKING:
    from typing import ClassVar as AbstractClassVar
else:
    from equinox import AbstractClassVar

__all__ = [
    "DG_MODELS",
    "AbstractDGModel1D",
    "DGAdvectionCentral1D",
    "DGAdvectionUpwind1D",
    "DGAdvectionUpwind2D",
    "DGBurgersRusanovTVB1D",
    "DGEulerHLLCTVB1D",
]

_State1D = Float[Array, "K np1 ncomp"]
_State2D = Float[Array, "K np 1"]

_HW = "10.1007/978-0-387-72067-8"
_SSPRK3 = "10.1016/0021-9991(88)90177-5"
_TVB = ("10.1090/S0025-5718-1989-0983311-4", "10.1006/jcph.1998.5892")
_RUSANOV = ("10.1016/0041-5553(62)90062-9",)
_HLLC = ("10.1007/BF01414629", "10.1137/S1064827593260140", "10.1137/0725021")
_SYSTEMS = ("10.1016/0021-9991(89)90183-6",)  # Cockburn, Lin and Shu 1989 (RKDG III, 1D systems)
_REVERSE: frozenset[ADMode] = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
_FORWARD: frozenset[ADMode] = frozenset({"jvp"})


def _metadata(
    key: str, equations: str, space_order: int, refs: tuple[str, ...], *, reverse: bool, entropy: bool
) -> SolverMetadata:
    """Build the common metadata of the Phase 07 DG rows (contract section 4)."""
    return SolverMetadata(
        key=key,
        family="dg",
        equations=equations,
        ad_modes=_REVERSE if reverse else _FORWARD,
        space_order=space_order,
        time_order=3,
        invariants=frozenset({"conservation", "entropy"} if entropy else {"conservation"}),
        dtypes_verified=frozenset({"float64"}),
        references=tuple(dict.fromkeys((_HW, *refs, _SSPRK3))),
    )


def _ops_per_step(cells: tuple[int, ...], ncomp: int) -> int:
    """Return ``3 K n_loc ncomp (4 n_loc + 20)`` (three stages; contract section 3.16)."""
    k, n_loc = int(cells[0]), int(cells[1])
    return 3 * k * n_loc * ncomp * (4 * n_loc + 20)


class AbstractDGModel1D(AbstractModel[_State1D]):
    """1D nodal DG model delegating every method to an injected ``DGOperator1D``.

    Abstract: ``metadata``, the row's ``row_law`` and ``row_flux`` classes and ``operator`` are fixed by the final
    row classes, which add only the limiter or the entropy methods.

    Parameters
    ----------
    operator : DGOperator1D
        Strong-form operator whose law and flux must be the row's.

    Raises
    ------
    ValueError
        If the operator's law or flux class is not the row's (Phase 03 decision (iii) pattern).

    Notes
    -----
    ``explicit_rhs = operator.rhs``, ``implicit_rhs = 0``, ``conserved_totals = operator.totals``,
    ``max_stable_dt = h / (max |lambda| (2p + 1))`` (CFL number 1), ``ops_per_step = 3 K (p + 1) ncomp
    (4 (p + 1) + 20)``.

    References
    ----------
    - Hesthaven and Warburton (2008), sections 3.2 and 4.8. doi:10.1007/978-0-387-72067-8
    """

    operator: AbstractVar[DGOperator1D]
    row_law: AbstractClassVar[type[AbstractConservationLaw]]
    row_flux: AbstractClassVar[type[AbstractNumericalFlux]]

    def __check_init__(self) -> None:
        """Reject an operator whose law or flux class is not the row's."""
        name = type(self).__name__
        if type(self.operator.law) is not self.row_law:
            got = type(self.operator.law).__name__
            raise ValueError(f"{name}: law {got} is not the row's law {self.row_law.__name__}")
        if type(self.operator.flux) is not self.row_flux:
            got = type(self.operator.flux).__name__
            raise ValueError(f"{name}: flux {got} is not the row's flux {self.row_flux.__name__}")

    def explicit_rhs(self, s: _State1D, t: ScalarLike, params: Params) -> _State1D:
        """Return the strong-form DG right-hand side ``operator.rhs(s)``.

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, ncomp)``
            Nodal state.
        t : ScalarLike
            Time (unused: autonomous).
        params : PyTree
            Unused.

        Returns
        -------
        Array of shape ``(K, p + 1, ncomp)``
            ``-(2/h) Dr f + (2/h) M^{-1} [e_p (f_p - F_R) - e_0 (f_0 - F_L)]``.
        """
        return self.operator.rhs(s)

    def implicit_rhs(self, s: _State1D, t: ScalarLike, params: Params) -> _State1D:
        """Return zeros (no implicit part).

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, ncomp)``
            Nodal state.
        t : ScalarLike
            Time.
        params : PyTree
            Unused.

        Returns
        -------
        Array of shape ``(K, p + 1, ncomp)``
            ``zeros_like(s)``.
        """
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: _State1D, params: Params) -> Scalar:
        """Return ``h / (max_j max_k |lambda_k(u_j)| (2p + 1))`` (CFL number 1).

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, ncomp)``
            Nodal state.
        params : PyTree
            Unused.

        Returns
        -------
        Scalar
            Step bound in the dtype of ``s``.

        Notes
        -----
        The ``1 / (2p + 1)`` factor is the RKDG CFL scaling of Cockburn and Shu (2001),
        doi:10.1023/A:1012873910884.
        """
        p = self.operator.mesh.reference.order
        lam = jnp.max(jnp.abs(self.operator.law.eigenvalues(s)))
        return jnp.asarray(self.operator.mesh.h(), s.dtype) / (lam * (2 * p + 1))

    def conserved_totals(self, s: _State1D) -> Float[Array, " n_cons"]:
        """Return ``sum_K (h/2) w . u_K`` per component.

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, ncomp)``
            Nodal state.

        Returns
        -------
        Array of shape ``(ncomp,)``
            Domain integrals of the conserved variables.
        """
        return self.operator.totals(s)

    def ops_per_step(self) -> int:
        """Return ``3 K (p + 1) ncomp (4 (p + 1) + 20)`` (contract section 3.16)."""
        return _ops_per_step(tuple(self.operator.mesh.cells.shape), self.row_law.ncomp)


class DGAdvectionUpwind1D(AbstractDGModel1D):
    """Final. Linear advection, nodal DG with the upwind (Rusanov, ``S = |a|``) flux; ``EntropyModel``.

    Parameters
    ----------
    operator : DGOperator1D
        Operator with ``LinearAdvection`` and ``Rusanov``.

    Notes
    -----
    ``total_entropy`` is the discrete energy ``E = (1/2) sum_K (h/2) u_K^T M u_K``; the semi-discrete rate is
    ``dE/dt = -(|a|/2) sum_faces [u]^2 <= 0`` (Hesthaven and Warburton 2008, section 4.1).
    """

    metadata: ClassVar[SolverMetadata] = _metadata(
        "dg1d.advection.upwind.p3.ssprk3", "advection1d", 4, _RUSANOV, reverse=True, entropy=True
    )
    row_law: ClassVar[type[AbstractConservationLaw]] = LinearAdvection
    row_flux: ClassVar[type[AbstractNumericalFlux]] = Rusanov
    operator: DGOperator1D

    def total_entropy(self, s: _State1D) -> Float[Array, ""]:
        """Return the discrete energy ``(1/2) sum_K (h/2) u_K^T M u_K``.

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, 1)``
            Nodal state.

        Returns
        -------
        Scalar array
            The energy (the convex entropy ``u^2/2`` integrated with the exact element mass).
        """
        return self.operator.energy(s)

    def entropy_scale(self, s: _State1D) -> Float[Array, ""]:
        """Return the sum of the absolute summands of ``total_entropy`` (round-off scale).

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, 1)``
            Nodal state.

        Returns
        -------
        Scalar array
            ``(1/2) sum_K sum_ij |u_i (h/2) M_ij u_j|``.
        """
        return self.operator.energy_scale(s)


class DGAdvectionCentral1D(AbstractDGModel1D):
    """Final. Linear advection, nodal DG with the central flux ``(f(u_l) + f(u_r))/2`` (energy conserving).

    Parameters
    ----------
    operator : DGOperator1D
        Operator with ``LinearAdvection`` and ``CentralFlux``.
    """

    metadata: ClassVar[SolverMetadata] = _metadata(
        "dg1d.advection.central.p3.ssprk3", "advection1d", 3, (), reverse=True, entropy=False
    )
    row_law: ClassVar[type[AbstractConservationLaw]] = LinearAdvection
    row_flux: ClassVar[type[AbstractNumericalFlux]] = CentralFlux
    operator: DGOperator1D


class DGBurgersRusanovTVB1D(AbstractDGModel1D, AbstractLimitedModel):
    """Final. Burgers, nodal DG with the Rusanov flux and the TVB minmod limiter (RKDG).

    Parameters
    ----------
    operator : DGOperator1D
        Operator with ``Burgers`` and ``Rusanov``.
    limiter : TVBLimiter
        TVB limiter applied by ``limit`` (``LimitedSSPRK3`` stages).
    """

    metadata: ClassVar[SolverMetadata] = _metadata(
        "dg1d.burgers.rusanov.tvb.p2.ssprk3", "burgers1d", 3, (*_TVB, *_RUSANOV), reverse=False, entropy=False
    )
    row_law: ClassVar[type[AbstractConservationLaw]] = Burgers
    row_flux: ClassVar[type[AbstractNumericalFlux]] = Rusanov
    operator: DGOperator1D
    limiter: TVBLimiter

    def limit(self, s: _State1D) -> _State1D:
        """Return ``TVBLimiter(M)(s, mesh)`` without the flags.

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, 1)``
            Nodal state (a Runge-Kutta stage value).

        Returns
        -------
        Array of shape ``(K, p + 1, 1)``
            Limited state; unflagged cells bitwise unchanged.
        """
        return self.limiter(s, self.operator.mesh)[0]


class DGEulerHLLCTVB1D(AbstractDGModel1D, AbstractLimitedModel):
    """Final. 1D Euler, nodal DG with the HLLC flux and component-wise TVB minmod limiting (RKDG).

    Parameters
    ----------
    operator : DGOperator1D
        Operator with ``Euler1D`` and ``HLLC``.
    limiter : TVBLimiter
        TVB limiter applied component-wise in the conservative variables by ``limit``.

    Notes
    -----
    Characteristic limiting (Cockburn, Lin and Shu 1989) is out of scope, as in Phase 03.
    """

    metadata: ClassVar[SolverMetadata] = _metadata(
        "dg1d.euler.hllc.tvb.p2.ssprk3", "euler1d", 3, (*_TVB, *_SYSTEMS, *_HLLC), reverse=False, entropy=False
    )
    row_law: ClassVar[type[AbstractConservationLaw]] = Euler1D
    row_flux: ClassVar[type[AbstractNumericalFlux]] = HLLC
    operator: DGOperator1D
    limiter: TVBLimiter

    def limit(self, s: _State1D) -> _State1D:
        """Return ``TVBLimiter(M)(s, mesh)`` without the flags.

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, 3)``
            Nodal conservative state (a Runge-Kutta stage value).

        Returns
        -------
        Array of shape ``(K, p + 1, 3)``
            Limited state; unflagged cells bitwise unchanged.
        """
        return self.limiter(s, self.operator.mesh)[0]


# PHASE2: 2D Euler DG rows (rotated HLLC from Phase 04) and 2D limiting.
class DGAdvectionUpwind2D(AbstractModel[_State2D]):
    """Final. 2D constant-coefficient advection, nodal DG on triangles with the upwind flux; ``EntropyModel``.

    Parameters
    ----------
    operator : DGAdvectionOperator2D
        Operator with ``theta = 1`` (upwind).

    Raises
    ------
    ValueError
        If ``operator.theta != 1`` (the flux is not the row's upwind flux).

    Notes
    -----
    ``explicit_rhs = operator.rhs``, ``implicit_rhs = 0``, ``conserved_totals = operator.totals``,
    ``max_stable_dt = 2 / (|beta| max_{K,f} Fscale_{K,f} (2p + 1))`` (CFL number 1; with ``Fscale = 2/h`` it is
    the 1D bound), ``ops_per_step = 3 K np (4 np + 20)``. ``total_entropy`` is ``E = (1/2) sum_K J_K u_K^T M u_K``
    with ``dE/dt = -(1/2) sum_faces int |beta.n| [u]^2 <= 0`` (Hesthaven and Warburton 2008, section 6.2).

    References
    ----------
    - Hesthaven and Warburton (2008), eq. 6.4. doi:10.1007/978-0-387-72067-8
    """

    metadata: ClassVar[SolverMetadata] = _metadata(
        "dg2d.advection.upwind.p2.ssprk3", "advection2d", 3, (), reverse=True, entropy=True
    )
    operator: DGAdvectionOperator2D

    def __check_init__(self) -> None:
        """Reject a flux parameter other than the upwind ``theta = 1``."""
        if self.operator.theta != 1.0:
            raise ValueError(f"DGAdvectionUpwind2D: flux theta={self.operator.theta} is not the row's upwind flux (1)")

    def explicit_rhs(self, s: _State2D, t: ScalarLike, params: Params) -> _State2D:
        """Return ``operator.rhs(s) = -beta . grad u + LIFT (Fscale (beta.n u^- - F_n))``.

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state.
        t : ScalarLike
            Time (unused: autonomous).
        params : PyTree
            Unused.

        Returns
        -------
        Array of shape ``(K, np, 1)``
            Semi-discrete right-hand side.
        """
        return self.operator.rhs(s)

    def implicit_rhs(self, s: _State2D, t: ScalarLike, params: Params) -> _State2D:
        """Return zeros (no implicit part).

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state.
        t : ScalarLike
            Time.
        params : PyTree
            Unused.

        Returns
        -------
        Array of shape ``(K, np, 1)``
            ``zeros_like(s)``.
        """
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: _State2D, params: Params) -> Scalar:
        """Return ``2 / (|beta| max Fscale (2p + 1))`` (CFL number 1).

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state (sets the dtype).
        params : PyTree
            Unused.

        Returns
        -------
        Scalar
            Step bound in the dtype of ``s``.
        """
        p = self.operator.mesh.reference.order
        fscale = jnp.max(self.operator.mesh.geometric["Fscale"].astype(s.dtype))
        speed = jnp.asarray(math.hypot(*self.operator.beta), s.dtype)
        return 2.0 / (speed * fscale * (2 * p + 1))

    def conserved_totals(self, s: _State2D) -> Float[Array, " n_cons"]:
        """Return ``sum_K J_K 1^T M u_K``.

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state.

        Returns
        -------
        Array of shape ``(1,)``
            Integral of ``u`` over the domain.
        """
        return self.operator.totals(s)

    def ops_per_step(self) -> int:
        """Return ``3 K np (4 np + 20)``."""
        return _ops_per_step(tuple(self.operator.mesh.cells.shape), 1)

    def total_entropy(self, s: _State2D) -> Float[Array, ""]:
        """Return the discrete energy ``(1/2) sum_K J_K u_K^T M u_K``.

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state.

        Returns
        -------
        Scalar array
            The energy.
        """
        return self.operator.energy(s)

    def entropy_scale(self, s: _State2D) -> Float[Array, ""]:
        """Return the sum of the absolute summands of ``total_entropy``.

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state.

        Returns
        -------
        Scalar array
            ``(1/2) sum_K sum_ij |u_i J_K M_ij u_j|``.
        """
        return self.operator.energy_scale(s)


DG_MODELS: tuple[type[AbstractModel[Float[Array, "..."]]], ...] = (
    DGAdvectionUpwind1D,
    DGAdvectionCentral1D,
    DGBurgersRusanovTVB1D,
    DGEulerHLLCTVB1D,
    DGAdvectionUpwind2D,
)
"""The five registered final classes in registry order (contract section 4)."""

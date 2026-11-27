"""Semi-discrete conservative finite-volume engine on a 1D uniform grid.

Discretization
    Cell averages ``u`` of shape ``(n, ncomp)`` on a 1D ``UniformGrid`` of spacing ``h``. The right-hand
    side is ``du_i/dt = -(F_{i+1/2} - F_{i-1/2}) / h`` with ``F = flux(law, u_minus, u_plus)`` evaluated
    once per face ``x_{-1/2}, ..., x_{n-1/2}``. Steps: pad with the injected ``GhostBC`` (``Periodic`` or
    ``Extrapolate`` sides), map the padded averages to primitive variables if ``variables ==
    "primitive"`` (Euler ``(rho, v, p)``, docs/decisions/fv.md (i)), reconstruct ``(w_minus, w_plus)``
    component-wise, map the face states back to conservative variables, evaluate the numerical flux and
    difference it.

Design order
    That of the injected reconstruction on smooth data (spatial truncation); no time discretization here.

AD modes
    ``jvp`` and ``vjp`` through the composition, piecewise smooth where the reconstruction or flux switches.

Invariants
    Conservation by construction (telescoping): ``h sum_i rhs_i = -(F_{n-1/2} - F_{-1/2})``, zero with
    periodic sides. Consistency of the flux gives free-stream preservation.

Limitations
    1D uniform grids only; boundary sides limited to ``Periodic`` and ``Extrapolate``; primitive
    reconstruction only for systems (``ncomp > 1``). ``FiniteVolume1D`` is not an ``AbstractModel``; the
    registered models of ``cfdlab.fv.models`` delegate to it.

References
----------
- LeVeque, R. J. (2002). Finite Volume Methods for Hyperbolic Problems. Cambridge University Press.
  doi:10.1017/CBO9780511791253
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed.
  doi:10.1007/b79761
"""

from typing import Literal

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, ScalarLike

from cfdlab.bc.ghost import Extrapolate, GhostBC, Periodic
from cfdlab.core.interfaces import AbstractBoundaryCondition, Field, Params
from cfdlab.fv.laws import AbstractConservationLaw
from cfdlab.fv.reconstruction.constant import AbstractReconstruction
from cfdlab.fv.riemann.fluxes import AbstractNumericalFlux
from cfdlab.grids.uniform import UniformGrid

__all__ = ["OPS_PER_FACE", "FiniteVolume1D"]

OPS_PER_FACE: int = 100
"""Flops per face and component per right-hand-side evaluation (contract section 2.2)."""


class FiniteVolume1D(eqx.Module):
    """Final. Semi-discrete finite-volume right-hand side with injected components.

    Parameters
    ----------
    law : AbstractConservationLaw
        The conservation law ``u_t + f(u)_x = 0``.
    reconstruction : AbstractReconstruction
        Face reconstruction; its ``halo`` must equal ``grid.halo``.
    flux : AbstractNumericalFlux
        Numerical flux ``F(law, u_L, u_R)``.
    grid : UniformGrid
        One-dimensional grid.
    bc : AbstractBoundaryCondition
        A ``GhostBC`` whose sides are ``Periodic`` or ``Extrapolate``.
    variables : {"conservative", "primitive"}
        Variables that are reconstructed (static).

    Raises
    ------
    ValueError
        If ``grid.ndim != 1``, ``grid.halo != reconstruction.halo``, ``bc.kind != "ghost"`` (or ``bc`` is
        not a ``GhostBC``), a side rule is neither ``Periodic`` nor ``Extrapolate``, or ``variables ==
        "primitive"`` with a scalar law.

    Notes
    -----
    ``rhs_i = -(F_{i+1/2} - F_{i-1/2}) / h``, ``F_{k} = flux(law, Q^{-1}(w^-_k), Q^{-1}(w^+_k))`` with
    ``(w^-, w^+) = R(Q(pad(u)))``, ``Q`` the primitive map (identity for ``"conservative"``).

    References
    ----------
    - LeVeque (2002), chapter 4. doi:10.1017/CBO9780511791253

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.fv.laws import LinearAdvection
    >>> from cfdlab.fv.reconstruction.constant import PiecewiseConstant
    >>> from cfdlab.fv.riemann.fluxes import Rusanov
    >>> g = UniformGrid(shape=(4,), lower=(0.0,), upper=(1.0,), halo=1)
    >>> bc = GhostBC(rules=((Periodic(), Periodic()),), order=2)
    >>> fv = FiniteVolume1D(LinearAdvection(1.0), PiecewiseConstant(), Rusanov(), g, bc, "conservative")
    >>> fv.rhs(jnp.array([[1.0], [2.0], [4.0], [8.0]]), 0.0, None)[:, 0].tolist()
    [28.0, -4.0, -8.0, -16.0]
    """

    law: AbstractConservationLaw
    reconstruction: AbstractReconstruction
    flux: AbstractNumericalFlux
    grid: UniformGrid
    bc: AbstractBoundaryCondition
    variables: Literal["conservative", "primitive"] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (contract section 2.3)."""
        if self.grid.ndim != 1:
            raise ValueError(f"FiniteVolume1D needs a 1D grid, got grid.ndim={self.grid.ndim}")
        if self.grid.halo != self.reconstruction.halo:
            raise ValueError(
                f"grid.halo={self.grid.halo} must equal reconstruction.halo={self.reconstruction.halo} "
                f"({type(self.reconstruction).__name__})"
            )
        if self.bc.kind != "ghost" or not isinstance(self.bc, GhostBC):
            raise ValueError(f"FiniteVolume1D needs a GhostBC (kind 'ghost'), got {type(self.bc).__name__}")
        for pair in self.bc.rules:
            for rule in pair:
                if not isinstance(rule, Periodic | Extrapolate):
                    raise ValueError(f"side rule must be Periodic or Extrapolate, got {type(rule).__name__}")
        if self.variables == "primitive" and self.law.ncomp == 1:
            raise ValueError(
                f"variables='primitive' needs a system law; {type(self.law).__name__} is scalar "
                "(primitive equals conservative), use 'conservative'"
            )
        if self.variables not in ("conservative", "primitive"):
            raise ValueError(f"variables must be 'conservative' or 'primitive', got {self.variables!r}")

    @property
    def h(self) -> float:
        """Cell width of the grid."""
        return self.grid.spacing[0]

    def face_fluxes(self, u: Float[Array, "n ncomp"], t: ScalarLike, params: Params) -> Float[Array, "n1 ncomp"]:
        """Return the numerical fluxes ``F_{-1/2}, ..., F_{n-1/2}``.

        Parameters
        ----------
        u : array of shape (n, ncomp)
            Cell averages of the conserved variables.
        t : Scalar
            Time passed to the boundary condition.
        params : PyTree
            Parameters passed to the boundary condition.

        Returns
        -------
        array of shape (n + 1, ncomp)
            One flux per face, same dtype as ``u``.
        """
        w = self.bc.pad(Field(data=u, domain=self.grid, location="cell", names=self.law.names), t, params)
        if self.variables == "primitive":
            w = self.law.to_primitive(w)
        w_minus, w_plus = self.reconstruction(w)
        if self.variables == "primitive":
            w_minus, w_plus = self.law.from_primitive(w_minus), self.law.from_primitive(w_plus)
        return self.flux(self.law, w_minus, w_plus)

    def rhs(self, u: Float[Array, "n ncomp"], t: ScalarLike, params: Params) -> Float[Array, "n ncomp"]:
        """Return ``-(F_{i+1/2} - F_{i-1/2}) / h``.

        Parameters
        ----------
        u : array of shape (n, ncomp)
            Cell averages of the conserved variables.
        t : Scalar
            Time.
        params : PyTree
            Parameters passed to the boundary condition.

        Returns
        -------
        array of shape (n, ncomp)
            Semi-discrete time derivative of the cell averages.
        """
        f = self.face_fluxes(u, t, params)
        return -(f[1:] - f[:-1]) * (1.0 / self.h)

    def max_wave_speed(self, u: Float[Array, "n ncomp"]) -> Float[Array, ""]:
        """Return ``max_i max_k |lambda_k(u_i)|``, the spectral radius over the cells.

        Parameters
        ----------
        u : array of shape (n, ncomp)
            Cell averages.

        Returns
        -------
        scalar array
            Largest characteristic speed magnitude.
        """
        return jnp.max(jnp.abs(self.law.eigenvalues(u)))

    def totals(self, u: Float[Array, "n ncomp"]) -> Float[Array, " ncomp"]:
        """Return the conserved totals ``h sum_i u_i`` per component.

        Parameters
        ----------
        u : array of shape (n, ncomp)
            Cell averages.

        Returns
        -------
        array of shape (ncomp,)
            Totals over the interior cells.
        """
        return self.h * jnp.sum(u, axis=0)

    def ops_per_step(self) -> int:
        """Return ``3 (n + 1) ncomp OPS_PER_FACE`` (three SSPRK3 stages, one flux per face and component)."""
        return 3 * (self.grid.shape[0] + 1) * self.law.ncomp * OPS_PER_FACE

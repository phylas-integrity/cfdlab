"""Registered 1D finite-volume models: one final class per registry row.

Discretization
    Each model delegates to an injected ``FiniteVolume1D`` (cell averages ``u`` of shape ``(n, ncomp)``,
    ``du_i/dt = -(F_{i+1/2} - F_{i-1/2}) / h``); the final classes fix only the registry ``metadata`` and the
    ``RowComponents`` (law, reconstruction, limiter, flux, entropy fix, reconstructed variables) that
    ``AbstractFV1DModel.__check_init__`` enforces on the injected scheme. Time integration is SSPRK3 through
    ``cfdlab.time.integrate`` (Shu and Osher 1988).

Design order
    ``space_order`` of each row is the design order of its face reconstruction on smooth data (1, 2, 3 or 5);
    ``time_order = 3``.

AD modes
    Every row declares ``jvp``. Rows with piecewise-constant, van Leer, WENO5-JS or WENO-Z reconstruction also
    declare ``vjp_unrolled`` and ``vjp_checkpointed``; minmod, superbee, MC and ENO rows declare ``jvp`` only
    (contract section 12.1, docs/decisions/fv.md (v)).

Invariants
    Every row claims ``conservation`` and ``translation``; ``BurgersRusanovPC`` and ``EulerRusanovPC`` claim
    ``entropy``; ``EulerRusanovPC``, ``EulerHLLMUSCLMinmod`` and ``EulerHLLCMUSCLSuperbee`` claim
    ``positivity``. Models expose ``positive_parts``, ``total_entropy`` and ``entropy_scale`` for the CATALOG
    checks (``PositivityModel`` and ``EntropyModel`` protocols).

Limitations
    1D uniform grids, ``Periodic`` or ``Extrapolate`` sides only; ``implicit_rhs`` is zero; the row
    parameters (WENO ``eps``, ``q``, Harten ``delta``) are fixed by ``cfdlab.fv.cases.make_model``, not
    checked here. ``metadata`` is a class variable, so a row is a class (one class per row).

References
----------
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed.
  doi:10.1007/b79761
- Shu, C.-W. and Osher, S. (1988). Efficient implementation of essentially non-oscillatory
  shock-capturing schemes. J. Comput. Phys. 77, 439-471. doi:10.1016/0021-9991(88)90177-5
"""

import dataclasses
from typing import TYPE_CHECKING, ClassVar, Literal

import jax.numpy as jnp
from equinox import AbstractVar
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, ADMode, Params, SolverMetadata
from cfdlab.fv.laws import AbstractConservationLaw, Burgers, Euler1D, LinearAdvection
from cfdlab.fv.reconstruction.constant import AbstractReconstruction, PiecewiseConstant
from cfdlab.fv.reconstruction.eno import ENO
from cfdlab.fv.reconstruction.limiters import MC, AbstractLimiter, Minmod, Superbee, VanLeer
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.reconstruction.weno import WENO5JS, WENO5Z
from cfdlab.fv.riemann.fluxes import HLL, HLLC, AbstractNumericalFlux, Roe, Rusanov
from cfdlab.fv.semidiscrete import FiniteVolume1D

# No `from __future__ import annotations`: Equinox reads AbstractVar / AbstractClassVar from evaluated
# annotations (contract section 2.1).
if TYPE_CHECKING:
    from typing import ClassVar as AbstractClassVar
else:
    from equinox import AbstractClassVar

__all__ = [
    "FV1D_MODELS",
    "AbstractFV1DModel",
    "AdvectionRusanovENO3",
    "AdvectionRusanovMUSCLMC",
    "AdvectionRusanovPC",
    "AdvectionRusanovWENO5Z",
    "BurgersHLLWENO5JS",
    "BurgersRoeHartenMUSCLSuperbee",
    "BurgersRusanovPC",
    "EulerHLLCMUSCLSuperbee",
    "EulerHLLCWENO5Z",
    "EulerHLLMUSCLMinmod",
    "EulerRoeHartenMUSCLVanLeer",
    "EulerRusanovPC",
    "RowComponents",
]

_State = Float[Array, "n ncomp"]


@dataclasses.dataclass(frozen=True, slots=True)
class RowComponents:
    """Final. Component specification of one registry row (plain data).

    Parameters
    ----------
    law : type of AbstractConservationLaw
        Conservation law class.
    reconstruction : type of AbstractReconstruction
        Reconstruction class.
    reconstruction_order : int or None
        ``ENO`` / ``UpwindLinear`` order, else None.
    limiter : type of AbstractLimiter or None
        MUSCL limiter class, else None.
    flux : type of AbstractNumericalFlux
        Numerical flux class.
    entropy_fix : {"none", "harten"} or None
        Roe entropy-fix setting; None for other fluxes.
    variables : {"conservative", "primitive"}
        Reconstructed variables.
    """

    law: type[AbstractConservationLaw]
    reconstruction: type[AbstractReconstruction]
    reconstruction_order: int | None
    limiter: type[AbstractLimiter] | None
    flux: type[AbstractNumericalFlux]
    entropy_fix: Literal["none", "harten"] | None
    variables: Literal["conservative", "primitive"]


def _component_mismatches(c: RowComponents, scheme: FiniteVolume1D) -> list[str]:
    """Return a description of every component of ``scheme`` that differs from ``c``."""
    out: list[str] = []
    recon = scheme.reconstruction
    if type(scheme.law) is not c.law:
        out.append(f"law {type(scheme.law).__name__} != {c.law.__name__}")
    if type(recon) is not c.reconstruction:
        out.append(f"reconstruction {type(recon).__name__} != {c.reconstruction.__name__}")
    elif c.reconstruction_order is not None and recon.order != c.reconstruction_order:
        out.append(f"reconstruction order {recon.order} != {c.reconstruction_order}")
    if c.limiter is not None:
        limiter = recon.limiter if isinstance(recon, MUSCL) else None
        if type(limiter) is not c.limiter:
            out.append(f"limiter {type(limiter).__name__} != {c.limiter.__name__}")
    if type(scheme.flux) is not c.flux:
        out.append(f"flux {type(scheme.flux).__name__} != {c.flux.__name__}")
    elif c.entropy_fix is not None:
        fix = scheme.flux.entropy_fix if isinstance(scheme.flux, Roe) else None
        if fix != c.entropy_fix:
            out.append(f"entropy_fix {fix!r} != {c.entropy_fix!r}")
    if scheme.variables != c.variables:
        out.append(f"variables {scheme.variables!r} != {c.variables!r}")
    return out


class AbstractFV1DModel(AbstractModel[_State]):
    """Finite-volume model delegating every method to an injected ``FiniteVolume1D``.

    Abstract: ``metadata``, ``components`` and ``scheme`` are fixed by the final row classes, which add no
    method and override nothing.

    Parameters
    ----------
    scheme : FiniteVolume1D
        Semi-discrete engine whose components must match ``components``.

    Raises
    ------
    ValueError
        If the scheme's law, reconstruction (order, limiter), flux, entropy-fix setting or reconstructed
        variables differ from the row's ``components``.

    Notes
    -----
    ``explicit_rhs = scheme.rhs``, ``implicit_rhs = 0``, ``max_stable_dt = h / max_i max_k |lambda_k(u_i)|``,
    ``conserved_totals = h sum_i u_i``, ``total_entropy = h sum_i eta(u_i)``,
    ``entropy_scale = h sum_i |eta(u_i)|``.

    References
    ----------
    - LeVeque, R. J. (2002). Finite Volume Methods for Hyperbolic Problems. doi:10.1017/CBO9780511791253
    """

    scheme: AbstractVar[FiniteVolume1D]
    components: AbstractClassVar[RowComponents]

    def __check_init__(self) -> None:
        """Reject a scheme whose components differ from the row's ``components``."""
        bad = _component_mismatches(self.components, self.scheme)
        if bad:
            raise ValueError(f"{type(self).__name__}: scheme does not match the row components: {'; '.join(bad)}")

    def explicit_rhs(self, s: _State, t: ScalarLike, params: Params) -> _State:
        """Return the finite-volume right-hand side ``-(F_{i+1/2} - F_{i-1/2}) / h``.

        Parameters
        ----------
        s : array of shape (n, ncomp)
            Cell averages.
        t : Scalar
            Time.
        params : PyTree
            Parameters passed to the boundary condition.

        Returns
        -------
        array of shape (n, ncomp)
            Time derivative of the cell averages.
        """
        return self.scheme.rhs(s, t, params)

    def implicit_rhs(self, s: _State, t: ScalarLike, params: Params) -> _State:
        """Return zeros (no implicit part).

        Parameters
        ----------
        s : array of shape (n, ncomp)
            Cell averages.
        t : Scalar
            Time.
        params : PyTree
            Unused.

        Returns
        -------
        array of shape (n, ncomp)
            ``zeros_like(s)``.
        """
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: _State, params: Params) -> Scalar:
        """Return ``h / max_i max_k |lambda_k(s_i)|`` (CFL number 1).

        Parameters
        ----------
        s : array of shape (n, ncomp)
            Cell averages.
        params : PyTree
            Unused.

        Returns
        -------
        Scalar
            Largest step at unit CFL number.
        """
        return self.scheme.h / self.scheme.max_wave_speed(s)

    def conserved_totals(self, s: _State) -> Float[Array, " n_cons"]:
        """Return ``h sum_i s_i`` per component.

        Parameters
        ----------
        s : array of shape (n, ncomp)
            Cell averages.

        Returns
        -------
        array of shape (ncomp,)
            Conserved totals.
        """
        return self.scheme.totals(s)

    def ops_per_step(self) -> int:
        """Return ``3 (n + 1) ncomp OPS_PER_FACE`` (contract section 2.2)."""
        return self.scheme.ops_per_step()

    def positive_parts(self, s: _State) -> Float[Array, "n npos"]:
        """Return the quantities that must stay positive (Euler ``(rho, p)``; empty for scalar laws).

        Parameters
        ----------
        s : array of shape (n, ncomp)
            Cell averages.

        Returns
        -------
        array of shape (n, npos)
            Positive parts per cell.
        """
        return self.scheme.law.positive_parts(s)

    def total_entropy(self, s: _State) -> Float[Array, ""]:
        """Return ``h sum_i eta(s_i)`` with the law's entropy ``eta``.

        Parameters
        ----------
        s : array of shape (n, ncomp)
            Cell averages.

        Returns
        -------
        scalar array
            Total entropy.
        """
        return self.scheme.h * jnp.sum(self.scheme.law.entropy(s))

    def entropy_scale(self, s: _State) -> Float[Array, ""]:
        """Return ``h sum_i |eta(s_i)|``, the round-off scale of the total entropy.

        Parameters
        ----------
        s : array of shape (n, ncomp)
            Cell averages.

        Returns
        -------
        scalar array
            Summed entropy magnitudes.
        """
        return self.scheme.h * jnp.sum(jnp.abs(self.scheme.law.entropy(s)))


_TORO = "10.1007/b79761"
_SSPRK3 = "10.1016/0021-9991(88)90177-5"
_REFS: dict[str, tuple[str, ...]] = {
    "pc": (),
    "muscl": ("10.1016/0021-9991(79)90145-1",),
    "minmod": ("10.1146/annurev.fl.18.010186.002005",),
    "superbee": ("10.1146/annurev.fl.18.010186.002005",),
    "vanleer": ("10.1016/0021-9991(74)90019-9",),
    "mc": ("10.1016/0021-9991(77)90095-X",),
    "eno": ("10.1016/0021-9991(87)90031-3", "10.1016/0021-9991(89)90222-2"),
    "weno5js": ("10.1006/jcph.1996.0130",),
    "weno5z": ("10.1016/j.jcp.2007.11.038",),
    "rusanov": ("10.1016/0041-5553(62)90062-9",),
    "hll": ("10.1137/1025002", "10.1137/0725021"),
    "hllc": ("10.1007/BF01414629", "10.1137/S1064827593260140", "10.1137/0725021"),
    "roe_harten": ("10.1016/0021-9991(81)90128-5", "10.1016/0021-9991(83)90136-5"),
}
_REVERSE: frozenset[ADMode] = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
_FORWARD: frozenset[ADMode] = frozenset({"jvp"})


def _metadata(
    key: str, equations: str, space_order: int, refs: tuple[str, ...], *, reverse: bool, extra: tuple[str, ...] = ()
) -> SolverMetadata:
    """Build the common metadata of the Phase 03 rows (contract section 9)."""
    dois = (_TORO, *(d for name in refs for d in _REFS[name]), _SSPRK3)
    return SolverMetadata(
        key=key,
        family="fv",
        equations=equations,
        ad_modes=_REVERSE if reverse else _FORWARD,
        space_order=space_order,
        time_order=3,
        invariants=frozenset({"conservation", "translation", *extra}),
        dtypes_verified=frozenset({"float64"}),
        references=tuple(dict.fromkeys(dois)),
    )


def _components(
    law: type[AbstractConservationLaw],
    reconstruction: type[AbstractReconstruction],
    flux: type[AbstractNumericalFlux],
    *,
    order: int | None = None,
    limiter: type[AbstractLimiter] | None = None,
) -> RowComponents:
    """Build row components; Roe rows use the Harten fix, Euler rows reconstruct primitive variables."""
    return RowComponents(
        law=law,
        reconstruction=reconstruction,
        reconstruction_order=order,
        limiter=limiter,
        flux=flux,
        entropy_fix="harten" if flux is Roe else None,
        variables="primitive" if law is Euler1D else "conservative",
    )


class AdvectionRusanovPC(AbstractFV1DModel):
    """Final. Linear advection, piecewise-constant reconstruction, Rusanov flux."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.advection.rusanov.pc.ssprk3", "advection1d", 1, ("pc", "rusanov"), reverse=True
    )
    components: ClassVar[RowComponents] = _components(LinearAdvection, PiecewiseConstant, Rusanov)
    scheme: FiniteVolume1D


class AdvectionRusanovMUSCLMC(AbstractFV1DModel):
    """Final. Linear advection, MUSCL with the MC limiter, Rusanov flux."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.advection.rusanov.muscl_mc.ssprk3", "advection1d", 2, ("muscl", "mc", "rusanov"), reverse=False
    )
    components: ClassVar[RowComponents] = _components(LinearAdvection, MUSCL, Rusanov, limiter=MC)
    scheme: FiniteVolume1D


class AdvectionRusanovENO3(AbstractFV1DModel):
    """Final. Linear advection, third-order ENO, Rusanov flux."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.advection.rusanov.eno3.ssprk3", "advection1d", 3, ("eno", "rusanov"), reverse=False
    )
    components: ClassVar[RowComponents] = _components(LinearAdvection, ENO, Rusanov, order=3)
    scheme: FiniteVolume1D


class AdvectionRusanovWENO5Z(AbstractFV1DModel):
    """Final. Linear advection, WENO-Z, Rusanov flux."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.advection.rusanov.weno5z.ssprk3", "advection1d", 5, ("weno5z", "rusanov"), reverse=True
    )
    components: ClassVar[RowComponents] = _components(LinearAdvection, WENO5Z, Rusanov)
    scheme: FiniteVolume1D


class BurgersRusanovPC(AbstractFV1DModel):
    """Final. Burgers, piecewise-constant reconstruction, Rusanov flux."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.burgers.rusanov.pc.ssprk3", "burgers1d", 1, ("pc", "rusanov"), reverse=True, extra=("entropy",)
    )
    components: ClassVar[RowComponents] = _components(Burgers, PiecewiseConstant, Rusanov)
    scheme: FiniteVolume1D


class BurgersRoeHartenMUSCLSuperbee(AbstractFV1DModel):
    """Final. Burgers, MUSCL with the superbee limiter, Roe flux with the Harten fix."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.burgers.roe_harten.muscl_superbee.ssprk3",
        "burgers1d",
        2,
        ("muscl", "superbee", "roe_harten"),
        reverse=False,
    )
    components: ClassVar[RowComponents] = _components(Burgers, MUSCL, Roe, limiter=Superbee)
    scheme: FiniteVolume1D


class BurgersHLLWENO5JS(AbstractFV1DModel):
    """Final. Burgers, WENO5-JS, HLL flux."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.burgers.hll.weno5js.ssprk3", "burgers1d", 5, ("weno5js", "hll"), reverse=True
    )
    components: ClassVar[RowComponents] = _components(Burgers, WENO5JS, HLL)
    scheme: FiniteVolume1D


class EulerRusanovPC(AbstractFV1DModel):
    """Final. Euler, piecewise-constant reconstruction (primitive), Rusanov flux."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.euler.rusanov.pc.ssprk3", "euler1d", 1, ("pc", "rusanov"), reverse=True, extra=("positivity", "entropy")
    )
    components: ClassVar[RowComponents] = _components(Euler1D, PiecewiseConstant, Rusanov)
    scheme: FiniteVolume1D


class EulerHLLMUSCLMinmod(AbstractFV1DModel):
    """Final. Euler, MUSCL with the minmod limiter (primitive), HLL flux."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.euler.hll.muscl_minmod.ssprk3",
        "euler1d",
        2,
        ("muscl", "minmod", "hll"),
        reverse=False,
        extra=("positivity",),
    )
    components: ClassVar[RowComponents] = _components(Euler1D, MUSCL, HLL, limiter=Minmod)
    scheme: FiniteVolume1D


class EulerHLLCMUSCLSuperbee(AbstractFV1DModel):
    """Final. Euler, MUSCL with the superbee limiter (primitive), HLLC flux."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.euler.hllc.muscl_superbee.ssprk3",
        "euler1d",
        2,
        ("muscl", "superbee", "hllc"),
        reverse=False,
        extra=("positivity",),
    )
    components: ClassVar[RowComponents] = _components(Euler1D, MUSCL, HLLC, limiter=Superbee)
    scheme: FiniteVolume1D


class EulerHLLCWENO5Z(AbstractFV1DModel):
    """Final. Euler, WENO-Z (primitive), HLLC flux."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.euler.hllc.weno5z.ssprk3", "euler1d", 5, ("weno5z", "hllc"), reverse=True
    )
    components: ClassVar[RowComponents] = _components(Euler1D, WENO5Z, HLLC)
    scheme: FiniteVolume1D


class EulerRoeHartenMUSCLVanLeer(AbstractFV1DModel):
    """Final. Euler, MUSCL with the van Leer limiter (primitive), Roe flux with the Harten fix."""

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv1d.euler.roe_harten.muscl_vanleer.ssprk3", "euler1d", 2, ("muscl", "vanleer", "roe_harten"), reverse=True
    )
    components: ClassVar[RowComponents] = _components(Euler1D, MUSCL, Roe, limiter=VanLeer)
    scheme: FiniteVolume1D


FV1D_MODELS: tuple[type[AbstractFV1DModel], ...] = (
    AdvectionRusanovPC,
    AdvectionRusanovMUSCLMC,
    AdvectionRusanovENO3,
    AdvectionRusanovWENO5Z,
    BurgersRusanovPC,
    BurgersRoeHartenMUSCLSuperbee,
    BurgersHLLWENO5JS,
    EulerRusanovPC,
    EulerHLLMUSCLMinmod,
    EulerHLLCMUSCLSuperbee,
    EulerHLLCWENO5Z,
    EulerRoeHartenMUSCLVanLeer,
)
"""The 12 registered final classes in registry order (contract section 9)."""
